import type { GraphicsDevice } from 'playcanvas';
import {
    BLENDEQUATION_ADD,
    BLENDMODE_DST_ALPHA,
    BLENDMODE_ONE,
    BLENDMODE_ONE_MINUS_SRC_ALPHA,
    BLENDMODE_ZERO,
    BUFFER_STATIC,
    BUFFERUSAGE_COPY_DST,
    BUFFERUSAGE_COPY_SRC,
    CULLFACE_NONE,
    FILTER_NEAREST,
    INDEXFORMAT_UINT16,
    PIXELFORMAT_RGBA16F,
    PIXELFORMAT_RGBA32F,
    PRIMITIVE_TRIANGLES,
    SAMPLETYPE_UNFILTERABLE_FLOAT,
    SEMANTIC_POSITION,
    SHADERLANGUAGE_WGSL,
    SHADERSTAGE_COMPUTE,
    SHADERSTAGE_FRAGMENT,
    SHADERSTAGE_VERTEX,
    TEXTUREDIMENSION_2D,
    TYPE_FLOAT32,
    UNIFORMTYPE_UINT,
    UNIFORMTYPE_UVEC4,
    BindGroupFormat,
    BindStorageBufferFormat,
    BindTextureFormat,
    BindUniformBufferFormat,
    BlendState,
    Color,
    Compute,
    ComputeRadixSort,
    DepthState,
    DrawCommands,
    IndexBuffer,
    RenderPass,
    RenderTarget,
    Shader,
    StorageBuffer,
    Texture,
    UniformBufferFormat,
    UniformFormat,
    Vec2,
    VertexBuffer,
    VertexFormat
} from 'playcanvas';

import { colorStride, SH_REST_COUNTS } from '../chunk';
import type { ChunkData, ChunkDataPool, ChunkLayer, ChunkSource, ReadRequest, SHBands } from '../chunk';
import type { CameraBasis, Projection } from '../render/camera';
import { AA_FILTER_COV, MIN_ALPHA, TILE_SIZE } from '../render/config';

import { inputContractWgsl } from './gaussian-input';
import type { GaussianInput, GaussianInputBinding, GaussianInputPart } from './gaussian-input';
import { ERROR_BINS, ERROR_BINS_PER_LSB, accumulateWgsl, errorEstimateWgsl, resolveWgsl } from './shaders/accumulate';
import { constantsChunk } from './shaders/chunks/constants';
import { covariance3D } from './shaders/chunks/covariance-3d';
import { jacobianEquirect } from './shaders/chunks/jacobian-equirect';
import { jacobianOrtho } from './shaders/chunks/jacobian-ortho';
import { jacobianPinhole } from './shaders/chunks/jacobian-pinhole';
import { layerInputWgsl } from './shaders/chunks/layer-input';
import { packRGBA8 } from './shaders/chunks/pack-rgba8';
import { projectionEquirect } from './shaders/chunks/projection-equirect';
import { projectionOrtho } from './shaders/chunks/projection-ortho';
import { projectionPinhole } from './shaders/chunks/projection-pinhole';
import { quatRotation } from './shaders/chunks/quat-rotation';
import { shBand1 } from './shaders/chunks/sh-band-1';
import { shBand2 } from './shaders/chunks/sh-band-2';
import { shBand3 } from './shaders/chunks/sh-band-3';
import { shBand4 } from './shaders/chunks/sh-band-4';
import { depthKeysWgsl } from './shaders/depth-keys';
import { finalizeWgsl } from './shaders/finalize';
import { COMPACT_BLOCK, quadCompactWgsl, quadCountWgsl, quadScanWgsl } from './shaders/quad-compact';
import { QUADS_PER_INSTANCE, quadArgsWgsl, quadDrawWgsl, quadGatherWgsl } from './shaders/quad-draw';
import { quadCacheWords, quadProjectWgsl } from './shaders/quad-project';
import type { QuadCachePrecision } from './shaders/quad-project';
import { uniformsStruct, uniformFormatEntries } from './shaders/uniforms';

/** Floats per gaussian in the source's position and geometric layers. */
const POSITION_F32 = 3;
const GEOMETRIC_F32 = 8;

// Raster entry points the engine keeps off its public GraphicsDevice type, and
// BindGroup, which it does not export: drawing with a raw WGSL shader outside
// an application needs both (the engine's shader preprocessing needs an
// application's program library).
type BindGroupLike = { update(): void; destroy(): void };
type RasterDevice = GraphicsDevice & {
    emptyBindGroup: BindGroupLike & {
        constructor: new (device: GraphicsDevice, format: BindGroupFormat) => BindGroupLike;
    };
    setShader(shader: Shader): void;
    setBindGroup(index: number, bindGroup: BindGroupLike): void;
    getIndirectDrawSlot(count?: number): number;
    getIndirectDispatchSlot(count?: number): number;
    readonly indirectDrawBuffer: StorageBuffer;
    readonly indirectDispatchBuffer: StorageBuffer;
    // the next free indirect slots; the device recycles them at frame end
    _indirectDrawNextIndex: number;
    _indirectDispatchNextIndex: number;
};

/**
 * Thrown by the upload methods when the device reports out-of-memory for
 * the scene's buffers. Callers fall back to a tier that holds less on the
 * GPU.
 */
class ResidentUploadError extends Error {
    constructor(message: string) {
        super(`scene upload failed: ${message}`);
        this.name = 'ResidentUploadError';
    }
}

/**
 * Fixed per-scene configuration of a {@link GpuSceneRasterizer}.
 */
type SceneRasterizerOptions = {
    /**
     * Number of SH bands above DC (0–4) of the rasterizer's own layer input:
     * selects its SH shader variant and sizes the colour layer. Ignored with
     * `input`, whose code evaluates its own colour.
     */
    numSHBands: SHBands;
    /** Camera projection; fixed per instance (specialises the shaders). */
    projection: Projection;
    /** Output image size in pixels. */
    imageWidth: number;
    imageHeight: number;
    /**
     * Largest group (sub-frame) in tiles of `TILE_SIZE` pixels. Images beyond
     * it render as a grid of groups, each projected and drawn on its own; the
     * colour target and the running-state buffers are sized to this.
     */
    groupTilesX: number;
    groupTilesY: number;
    /** Clamp frame-filling splats to the image (see `SIZE_CLAMP_FRAC`); default true. */
    sizeClamp?: boolean;
    /** Draw opacity above 1 as 1 (no over-unity profile). Default false. */
    clampOpacity?: boolean;
    /**
     * The layer input's scene was trained with anti-aliasing: filter each
     * splat with `antiAliasFilterSize` instead of the dilation and scale its
     * opacity by `sqrt(det Σ / det(Σ + filter))` so it draws the unfiltered
     * mass, as the engine does for antialiased resources. Default false. An
     * external `input` flags this per gaussian instead.
     */
    aaCompensation?: boolean;
    /** The filter of anti-aliased gaussians, in pixels². Default `AA_FILTER_COV` (0.1). */
    antiAliasFilterSize?: number;
    /**
     * Order splats by distance from the camera rather than depth along its
     * forward axis (pinhole and ortho; equirect always orders by distance).
     * Default false.
     */
    radialSort?: boolean;
    /**
     * Read the gaussians from caller-owned GPU resources (see
     * {@link GaussianInput}) instead of the source layers the upload methods
     * fill. The parts are supplied later, by `useInput`.
     */
    input?: Pick<GaussianInput, 'wgsl' | 'bindings'>;
    /**
     * Precision of the per-gaussian cache records: `f32` (44 bytes) or `f16`
     * radius, core, colour and opacity (32 bytes). Default `f32`.
     */
    cache?: QuadCachePrecision;
    /** RGBA background, each channel in [0, 1]. */
    bgR: number;
    bgG: number;
    bgB: number;
    bgA: number;
};

/**
 * Camera for one render. The basis rows are (right, down, forward) of the
 * world→camera rotation.
 */
type SceneView = {
    basis: CameraBasis;
    near: number;
    focusDistance: number;
    apertureScale: number;
};

/**
 * The samples of one frame. `views` renders exactly those views and
 * averages them (one view is a plain render). Otherwise the frame is
 * adaptive: `view(stream, k)` is sample `k` of one of two independent
 * streams, which alternate until the 99th-percentile pixel error their
 * disagreement estimates falls to `error` levels (checked at the counts
 * `isCheckpoint` accepts) or `maxSamples` have rendered.
 */
type SamplePlan =
    | { views: SceneView[] }
    | {
          view: (stream: number, k: number) => SceneView;
          error: number;
          maxSamples: number;
          isCheckpoint: (samples: number) => boolean;
      };

/** A rendered frame: its pixels and the most samples any group of it took. */
type RenderedFrame = {
    pixels: Uint8Array;
    samples: number;
    /**
     * Progress frames only: an estimate in [0, 1] of how far the frame has
     * come, never decreasing. A fixed count reports the samples taken; an
     * adaptive frame the larger of its samples against the cap and how far its
     * estimated error has fallen, on a log scale, from the first estimate
     * toward the target. Groups count in equal parts.
     */
    progress?: number;
};

/** Options of one frame's render. */
type RenderOptions = {
    /** Aborts the frame between samples, rejecting with the signal's reason. */
    signal?: AbortSignal;
    /**
     * Receives the frame so far while a frame of several samples renders: the
     * mean of the samples taken, and the groups already finished. The first
     * comes after the first sample, the rest about every `progressInterval`
     * of GPU time. `pixels` is reused: draw or copy it before returning.
     */
    onProgress?: (frame: RenderedFrame) => void;
    /** Milliseconds of GPU time between progress frames; default 250, 0 for every sample. Each costs a resolve and a readback. */
    progressInterval?: number;
};

/**
 * One range of the streamed path: `count` gaussians' layer records in
 * compositing order, as read from the source. The rasterizer releases the
 * buffers once uploaded.
 */
type StreamedRange = {
    count: number;
    position: ChunkData;
    geometric: ChunkData;
    color: ChunkData;
};

/** The scene's order for one view: `order[0..visible)` are the visible gaussians, front to back. */
type SortedOrder = {
    order: Uint32Array;
    visible: number;
};

/** Layers the rasterizer reads. */
type SceneLayer = Extract<ChunkLayer, 'position' | 'geometric' | 'color'>;

/** A depth-key or project compute bound to one input part: its gaussian count and the global index of its first. */
type PartCompute = {
    count: number;
    base: number;
    compute: Compute;
};

/**
 * The 99th-percentile error of an error histogram: the upper edge of the
 * bin where the cumulative count reaches 99% of the pixels.
 *
 * @param histogram - Pixel counts per bin.
 * @returns The error, in 8-bit output levels.
 */
const histogramP99 = (histogram: Uint32Array): number => {
    let total = 0;
    for (let b = 0; b < histogram.length; b++) total += histogram[b];
    const target = 0.99 * total;
    let cumulative = 0;
    for (let b = 0; b < histogram.length; b++) {
        cumulative += histogram[b];
        if (cumulative >= target) return (b + 1) / ERROR_BINS_PER_LSB;
    }
    return histogram.length / ERROR_BINS_PER_LSB;
};

/**
 * Splat rasterizer over gaussians on the GPU: a {@link ChunkSource}'s LOD 0
 * the upload methods hold, or caller-owned resources read in place
 * (`useInput`).
 *
 * Ways to hold the scene, chosen by the caller:
 *
 * - **Resident** (`uploadScene`): the source's three layers are uploaded once
 *   as they are stored, and a render sends only the camera.
 * - **External** (`useInput`): the gaussians stay where the caller keeps
 *   them, in one or more parts (see {@link GaussianInput}); nothing is
 *   uploaded and nothing copied.
 * - **Streamed** (`uploadPositions` or `prepareStreamed`): only the position
 *   layer is resident, or nothing at all, and the caller streams the
 *   gaussians' records per pass in depth order, in ranges the rasterizer
 *   uploads into range-sized buffers. With the positions resident the GPU
 *   sorts and hands the order back (`sortedOrder`); otherwise the caller
 *   sorts. Attribute memory is bounded by the range size.
 *
 * A render, per group (sub-frame) and sample: a projector compute reads
 * every gaussian of a part (or range), culls it against the group, and
 * writes its depth key and, if it survives, a cache record holding its
 * screen centre, inverse 2D covariance, opacity and colour, at its global
 * index → three compaction passes pack the survivors' keys and indices in
 * index order → a stable radix sort orders them front to back (ties by
 * index; streamed ranges arrive sorted and skip it) → one instanced draw
 * blends a quad per survivor into a float colour target, front to back in
 * the running state's transmittance form (rgb += colour × α × T, T ×= 1 − α)
 * → the target is copied into the running state that finalize, accumulate
 * and the adaptive error estimate read. Streamed ranges blend into the same
 * target one after another. The target is RGBA32F where the device can
 * blend it (`float32-blendable`), RGBA16F otherwise.
 *
 * Per gaussian (resident) it holds the cache record (44 bytes, 32 at f16),
 * a depth key, the packed key and index, and the sorter's three ping-pong
 * buffers (12 bytes): 68 bytes, 56 at f16.
 */
class GpuSceneRasterizer {
    private device: GraphicsDevice;
    private options: SceneRasterizerOptions;
    private precision: QuadCachePrecision;
    private cacheWords: number;
    private shaders: Shader[] = [];
    private bgFormats: BindGroupFormat[] = [];
    private computes: Compute[] = [];
    /** Sorts the survivors of a pass, indirectly: their count stays on the GPU. */
    private sorter: ComputeRadixSort;
    /** Sorts the whole scene for `sortedOrder`; separate so neither rebuilds its passes. */
    private depthSort: ComputeRadixSort;
    private maxDispatchDim: number;
    private dispatchSize = new Vec2();
    private colorF32: number;

    private depthKeysShader: Shader;
    private projectShader: Shader;
    private countCompute: Compute;
    private scanCompute: Compute;
    private compactCompute: Compute;
    /** Writes a pass's indirect draw and sort arguments from the survivor count. */
    private argsCompute: Compute;
    private argsShader: Shader;
    private argsFormat: BindGroupFormat;
    private drawCommands: DrawCommands;
    private gatherCompute: Compute;
    private finalizeCompute: Compute;
    private accumulateCompute: Compute;
    private resolveCompute: Compute;
    private errorCompute: Compute;

    // the draw
    private drawShader: Shader;
    private drawFormat: BindGroupFormat;
    /** The draw's constants, see `QuadParams` in quad-draw.ts. */
    private drawParams: StorageBuffer;
    private drawParamsData = new ArrayBuffer(32);
    private drawBindGroup: BindGroupLike;
    private vertexBuffer: VertexBuffer;
    private indexBuffer: IndexBuffer;
    private colorTexture: Texture;
    private renderTarget: RenderTarget;
    /** Clears the target to no colour and full transmittance. */
    private clearPass: RenderPass;
    /** Draws into the target, keeping what is there. */
    private drawPass: RenderPass;
    private blend: BlendState;
    /** The colour target's format: `PIXELFORMAT_RGBA32F`, or `PIXELFORMAT_RGBA16F` where the device cannot blend f32. */
    readonly colorFormat: number;
    // the active group's origin and minimum alpha, set with the uniforms
    private groupOriginX = 0;
    private groupOriginY = 0;
    private minAlpha = MIN_ALPHA;

    // Scene (set by the upload methods or useInput).
    /** Gaussians in the scene. */
    private numSplats = 0;
    /** Rows the per-pass buffers hold: the scene when resident, one range when streamed. */
    private capacity = 0;
    private streamed = false;
    private ready = false;
    /** Depth-key dispatches (streamed with the GPU sort only). */
    private keyParts: PartCompute[] = [];
    /** Project dispatches, one per input part; streamed, one over the range buffers. */
    private projectParts: PartCompute[] = [];
    /** The layers the layer input reads: the scene when resident, the current range when streamed. */
    private positionBuffer: StorageBuffer | null = null;
    private geometricBuffer: StorageBuffer | null = null;
    private colorBuffer: StorageBuffer | null = null;
    /** The scene's positions for the depth keys when streaming with the GPU sort. */
    private scenePositionBuffer: StorageBuffer | null = null;
    private depthKeysBuffer: StorageBuffer | null = null;
    private cacheBuffer: StorageBuffer | null = null;
    /** Depth key per row at its index, the sentinel if dropped. */
    private keysBuffer: StorageBuffer | null = null;
    /** The live keys and their indices packed in index order: the sort's input. */
    private compactKeysBuffer: StorageBuffer | null = null;
    private compactIndicesBuffer: StorageBuffer | null = null;
    private blockOffsetsBuffer: StorageBuffer | null = null;
    private orderReadback = new Uint32Array(0);
    private visibleReadback = new Uint32Array(1);
    private zero = new Uint32Array(1);

    // Per instance.
    private visibleCountBuffer: StorageBuffer;
    /** Survivors of the last compaction. */
    private survivorsBuffer: StorageBuffer;
    private runningStateBuffer: StorageBuffer;
    private outputBuffer: StorageBuffer;
    private accumABuffer: StorageBuffer | null = null;
    private accumBBuffer: StorageBuffer | null = null;
    private histogramBuffer: StorageBuffer;
    private histogramZeros = new Uint32Array(ERROR_BINS);
    private histogramReadback = new Uint32Array(ERROR_BINS);

    /** Pixels per group axis. */
    readonly groupPixelW: number;
    readonly groupPixelH: number;

    constructor(device: GraphicsDevice, options: SceneRasterizerOptions) {
        this.device = device;
        this.options = options;
        this.precision = options.cache ?? 'f32';
        this.cacheWords = quadCacheWords(this.precision);
        this.groupPixelW = options.groupTilesX * TILE_SIZE;
        this.groupPixelH = options.groupTilesY * TILE_SIZE;
        this.maxDispatchDim =
            (device as { limits?: { maxComputeWorkgroupsPerDimension?: number } }).limits
                ?.maxComputeWorkgroupsPerDimension ?? 65535;
        this.sorter = new ComputeRadixSort(device, { indirect: true });
        this.depthSort = new ComputeRadixSort(device);

        const coeffs = SH_REST_COUNTS[options.numSHBands] / 3;
        this.colorF32 = 3 + 3 * coeffs;
        const projection = options.projection;

        const cincludes = new Map<string, string>([
            ['uniformsStruct', uniformsStruct],
            ['constants', constantsChunk],
            ['inputContract', inputContractWgsl],
            ['packRGBA8', packRGBA8],
            ['projectionPinhole', projectionPinhole],
            ['projectionEquirect', projectionEquirect],
            ['projectionOrtho', projectionOrtho],
            ['jacobianPinhole', jacobianPinhole],
            ['jacobianEquirect', jacobianEquirect],
            ['jacobianOrtho', jacobianOrtho],
            ['shBand1', shBand1],
            ['shBand2', shBand2],
            ['shBand3', shBand3],
            ['shBand4', shBand4],
            ['quatRotation', quatRotation],
            ['covariance3D', covariance3D]
        ]);
        const cdefines = new Map<string, string>();
        if (projection === 'equirect') cdefines.set('PROJECTION_EQUIRECT', '');
        if (projection === 'ortho') cdefines.set('PROJECTION_ORTHO', '');
        if (projection === 'equirect' || options.radialSort) cdefines.set('SORT_RADIAL', '');
        if (options.numSHBands >= 1) cdefines.set('SH_BAND_1', '');
        if (options.numSHBands >= 2) cdefines.set('SH_BAND_2', '');
        if (options.numSHBands >= 3) cdefines.set('SH_BAND_3', '');
        if (options.numSHBands >= 4) cdefines.set('SH_BAND_4', '');
        if (options.sizeClamp === false) cdefines.set('NO_SIZE_CLAMP', '');
        if (options.clampOpacity) cdefines.set('CLAMP_OPACITY', '');

        const U = SHADERSTAGE_COMPUTE;
        const ro = (name: string) => new BindStorageBufferFormat(name, U, true);
        const rw = (name: string) => new BindStorageBufferFormat(name, U);
        const mkShader = (
            name: string,
            source: string,
            entries: (BindStorageBufferFormat | BindTextureFormat)[]
        ): Shader => {
            const bgFormat = new BindGroupFormat(device, [new BindUniformBufferFormat('uniforms', U), ...entries]);
            const shader = new Shader(device, {
                name,
                shaderLanguage: SHADERLANGUAGE_WGSL,
                cshader: source,
                // @ts-ignore - compute-only shader definition fields are not in the public Shader types.
                computeUniformBufferFormats: { uniforms: new UniformBufferFormat(device, uniformFormatEntries()) },
                // @ts-ignore
                computeBindGroupFormat: bgFormat,
                // @ts-ignore
                cincludes,
                // @ts-ignore
                cdefines
            });
            this.shaders.push(shader);
            this.bgFormats.push(bgFormat);
            return shader;
        };
        const mk = (name: string, source: string, entries: (BindStorageBufferFormat | BindTextureFormat)[]) => {
            return this.createCompute(mkShader(name, source, entries), name);
        };

        // The input's code and bindings follow the shader's own: the layer
        // input (the source layers the upload methods fill) unless the caller
        // supplies resources of its own.
        const layerInput = {
            wgsl: (first: number) => layerInputWgsl(first, coeffs, !!options.aaCompensation),
            bindings: (): GaussianInputBinding[] => [ro('position'), ro('geometric'), ro('color')]
        };
        const input = options.input ?? layerInput;
        this.depthKeysShader = mkShader('scene-depth-keys', depthKeysWgsl(input.wgsl(3)), [
            rw('sortKeys'),
            rw('visibleCount'),
            ...input.bindings()
        ]);
        this.projectShader = mkShader(
            'scene-project',
            quadProjectWgsl(input.wgsl(3), options.antiAliasFilterSize ?? AA_FILTER_COV, this.precision),
            [rw('cache'), rw('keys'), ...input.bindings()]
        );
        this.countCompute = mk('scene-count', quadCountWgsl(), [ro('keys'), rw('blockOffsets')]);
        this.scanCompute = mk('scene-scan', quadScanWgsl(), [rw('blockOffsets'), rw('total')]);
        this.compactCompute = mk('scene-compact', quadCompactWgsl(), [
            ro('keys'),
            ro('blockOffsets'),
            rw('compactKeys'),
            rw('compactIndices')
        ]);
        // the args pass has its own small uniform block
        this.argsFormat = new BindGroupFormat(device, [
            new BindUniformBufferFormat('uniforms', U),
            ro('survivors'),
            rw('indirectDrawArgs'),
            rw('indirectDispatchArgs')
        ]);
        this.argsShader = new Shader(device, {
            name: 'scene-args',
            shaderLanguage: SHADERLANGUAGE_WGSL,
            cshader: quadArgsWgsl(),
            // @ts-ignore - compute-only shader definition fields are not in the public Shader types.
            computeUniformBufferFormats: {
                uniforms: new UniformBufferFormat(device, [
                    new UniformFormat('drawSlot', UNIFORMTYPE_UINT),
                    new UniformFormat('indexCount', UNIFORMTYPE_UINT),
                    new UniformFormat('sortSlotBase', UNIFORMTYPE_UINT),
                    new UniformFormat('copies', UNIFORMTYPE_UINT),
                    new UniformFormat('sortInfo', UNIFORMTYPE_UVEC4)
                ])
            },
            // @ts-ignore
            computeBindGroupFormat: this.argsFormat
        });
        this.shaders.push(this.argsShader);
        this.argsCompute = this.createCompute(this.argsShader, 'scene-args');
        this.drawCommands = new DrawCommands(device);
        this.gatherCompute = mk('scene-gather', quadGatherWgsl(), [
            new BindTextureFormat('quadColor', U, TEXTUREDIMENSION_2D, SAMPLETYPE_UNFILTERABLE_FLOAT, false),
            rw('runningState')
        ]);
        this.finalizeCompute = mk('scene-finalize', finalizeWgsl(), [ro('runningState'), rw('output')]);
        this.accumulateCompute = mk('scene-accumulate', accumulateWgsl(), [
            ro('runningState'),
            rw('accumA'),
            rw('accumB')
        ]);
        this.resolveCompute = mk('scene-resolve', resolveWgsl(), [ro('accumA'), ro('accumB'), rw('output')]);
        this.errorCompute = mk('scene-error-estimate', errorEstimateWgsl(), [
            ro('accumA'),
            ro('accumB'),
            rw('histogram')
        ]);

        const groupPixels = this.groupPixelW * this.groupPixelH;
        this.visibleCountBuffer = new StorageBuffer(device, 4, BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST);
        this.survivorsBuffer = new StorageBuffer(device, 4, 0);
        this.runningStateBuffer = new StorageBuffer(device, groupPixels * 16, 0);
        this.outputBuffer = new StorageBuffer(device, groupPixels * 4, BUFFERUSAGE_COPY_SRC);
        this.histogramBuffer = new StorageBuffer(device, ERROR_BINS * 4, BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST);
        this.scanCompute.setParameter('total', this.survivorsBuffer);
        this.argsCompute.setParameter('survivors', this.survivorsBuffer);
        this.gatherCompute.setParameter('runningState', this.runningStateBuffer);
        this.finalizeCompute.setParameter('runningState', this.runningStateBuffer);
        this.finalizeCompute.setParameter('output', this.outputBuffer);
        this.accumulateCompute.setParameter('runningState', this.runningStateBuffer);
        this.resolveCompute.setParameter('output', this.outputBuffer);
        this.errorCompute.setParameter('histogram', this.histogramBuffer);

        // The colour target: one group, f32 where the device can blend it.
        const blendable = !!(device as { textureFloatBlendable?: boolean }).textureFloatBlendable;
        this.colorFormat = blendable ? PIXELFORMAT_RGBA32F : PIXELFORMAT_RGBA16F;
        this.colorTexture = new Texture(device, {
            name: 'scene-color',
            width: this.groupPixelW,
            height: this.groupPixelH,
            format: this.colorFormat,
            mipmaps: false,
            minFilter: FILTER_NEAREST,
            magFilter: FILTER_NEAREST
        });
        this.renderTarget = new RenderTarget({ name: 'scene-target', colorBuffer: this.colorTexture, depth: false });
        this.clearPass = new RenderPass(device);
        this.clearPass.name = 'scene-clear';
        this.clearPass.init(this.renderTarget);
        this.clearPass.setClearColor(new Color(0, 0, 0, 1));
        this.drawPass = new RenderPass(device);
        this.drawPass.name = 'scene-draw';
        this.drawPass.init(this.renderTarget);
        this.gatherCompute.setParameter('quadColor', this.colorTexture);

        // front to back in transmittance form, premultiplied source:
        // rgb += src.rgb × T, T ×= 1 − src.a
        this.blend = new BlendState(
            true,
            BLENDEQUATION_ADD,
            BLENDMODE_DST_ALPHA,
            BLENDMODE_ONE,
            BLENDEQUATION_ADD,
            BLENDMODE_ZERO,
            BLENDMODE_ONE_MINUS_SRC_ALPHA
        );

        // The draw: raw WGSL, one bind group (constants, cache, order).
        const VS = SHADERSTAGE_VERTEX;
        this.drawFormat = new BindGroupFormat(device, [
            new BindStorageBufferFormat('sceneDrawParams', VS | SHADERSTAGE_FRAGMENT, true),
            new BindStorageBufferFormat('sceneDrawCache', VS, true),
            new BindStorageBufferFormat('sceneDrawOrder', VS, true),
            new BindStorageBufferFormat('sceneDrawCount', VS, true)
        ]);
        this.drawParams = new StorageBuffer(device, this.drawParamsData.byteLength, BUFFERUSAGE_COPY_DST);
        this.drawBindGroup = new (device as RasterDevice).emptyBindGroup.constructor(device, this.drawFormat);
        const drawSource = quadDrawWgsl(this.precision, projection === 'equirect');
        this.drawShader = new Shader(device, {
            name: 'scene-draw',
            shaderLanguage: SHADERLANGUAGE_WGSL,
            vshader: drawSource,
            fshader: drawSource,
            attributes: { corner: SEMANTIC_POSITION }
        });

        // QUADS_PER_INSTANCE quads per instance: corner xy, quad index in z.
        const vertexFormat = new VertexFormat(device, [
            { semantic: SEMANTIC_POSITION, components: 3, type: TYPE_FLOAT32 }
        ]);
        const corners = new Float32Array(QUADS_PER_INSTANCE * 4 * 3);
        const indices = new Uint16Array(QUADS_PER_INSTANCE * 6);
        const unit = [-1, -1, 1, -1, 1, 1, -1, 1];
        for (let q = 0; q < QUADS_PER_INSTANCE; q++) {
            for (let v = 0; v < 4; v++) {
                corners.set([unit[v * 2], unit[v * 2 + 1], q], (q * 4 + v) * 3);
            }
            indices.set(
                [0, 1, 2, 0, 2, 3].map((x) => q * 4 + x),
                q * 6
            );
        }
        this.vertexBuffer = new VertexBuffer(device, vertexFormat, QUADS_PER_INSTANCE * 4, {
            usage: BUFFER_STATIC,
            data: corners.buffer
        });
        this.indexBuffer = new IndexBuffer(
            device,
            INDEXFORMAT_UINT16,
            QUADS_PER_INSTANCE * 6,
            BUFFER_STATIC,
            indices.buffer
        );
    }

    private createCompute(shader: Shader, name: string): Compute {
        const compute = new Compute(this.device, shader, name);
        this.computes.push(compute);
        return compute;
    }

    /**
     * Hold the whole scene resident: upload the source's LOD 0 layers as
     * stored and allocate the per-gaussian buffers. The allocations run
     * inside an out-of-memory error scope; if the device refuses any of them,
     * everything is released and a {@link ResidentUploadError} is thrown so
     * the caller can fall back to a streamed tier.
     *
     * @param source - The scene.
     * @param pool - Pool for the chunk read buffers.
     */
    async uploadScene(source: ChunkSource, pool: ChunkDataPool): Promise<void> {
        this.checkLayerInput();
        this.releaseScene();
        const device = this.device;
        const n = source.meta.lodCounts[0];
        const cs = colorStride(source.meta.shBands);
        await this.guardAllocation(() => {
            this.positionBuffer = new StorageBuffer(device, Math.max(4, n * POSITION_F32 * 4), BUFFERUSAGE_COPY_DST);
            this.geometricBuffer = new StorageBuffer(device, Math.max(4, n * GEOMETRIC_F32 * 4), BUFFERUSAGE_COPY_DST);
            this.colorBuffer = new StorageBuffer(device, Math.max(4, n * cs), BUFFERUSAGE_COPY_DST);
            this.allocateWorking(n);
        });
        this.numSplats = n;
        this.capacity = n;
        this.streamed = false;

        await readChunks(source, pool, ['position', 'geometric', 'color'], (rowStart, count, data) => {
            this.positionBuffer!.write(
                rowStart * POSITION_F32 * 4,
                new Float32Array(data.position!.data, 0, count * POSITION_F32),
                0,
                count * POSITION_F32
            );
            this.geometricBuffer!.write(
                rowStart * GEOMETRIC_F32 * 4,
                new Float32Array(data.geometric!.data, 0, count * GEOMETRIC_F32),
                0,
                count * GEOMETRIC_F32
            );
            this.colorBuffer!.write(
                rowStart * cs,
                new Float32Array(data.color!.data, 0, count * this.colorF32),
                0,
                count * this.colorF32
            );
        });

        this.setProjectParts([{ count: n, bind: this.bindLayers(this.positionBuffer!) }]);
        this.ready = true;
    }

    /**
     * Stream the scene with the GPU sort: only the position layer is
     * resident, for the depth keys; the gaussians' records arrive per pass in
     * ranges of up to `rangeRows`, in the order `sortedOrder` hands back.
     * Throws {@link ResidentUploadError} on out-of-memory.
     *
     * @param source - The scene.
     * @param pool - Pool for the chunk read buffers.
     * @param rangeRows - Most gaussians per streamed range.
     */
    async uploadPositions(source: ChunkSource, pool: ChunkDataPool, rangeRows: number): Promise<void> {
        this.checkLayerInput();
        this.releaseScene();
        const device = this.device;
        const n = source.meta.lodCounts[0];
        await this.guardAllocation(() => {
            this.scenePositionBuffer = new StorageBuffer(
                device,
                Math.max(4, n * POSITION_F32 * 4),
                BUFFERUSAGE_COPY_DST
            );
            this.allocateDepthSort(n);
            this.allocateRange(rangeRows, source.meta.shBands);
        });
        this.numSplats = n;
        this.capacity = rangeRows;
        this.streamed = true;
        this.orderReadback = new Uint32Array(n);

        await readChunks(source, pool, ['position'], (rowStart, count, data) => {
            this.scenePositionBuffer!.write(
                rowStart * POSITION_F32 * 4,
                new Float32Array(data.position!.data, 0, count * POSITION_F32),
                0,
                count * POSITION_F32
            );
        });

        // The depth keys read the scene's positions (the other layers are
        // bound only to satisfy the layout); the projection reads the range.
        const keys = this.createCompute(this.depthKeysShader, 'scene-depth-keys');
        this.bindLayers(this.scenePositionBuffer!)(keys);
        keys.setParameter('sortKeys', this.depthKeysBuffer);
        keys.setParameter('visibleCount', this.visibleCountBuffer);
        this.keyParts.push({ count: n, base: 0, compute: keys });
        this.setProjectParts([{ count: rangeRows, bind: this.bindLayers(this.positionBuffer!) }]);
        this.ready = true;
    }

    /**
     * Stream the scene with the caller's sort: nothing resident but the
     * range buffers. Throws {@link ResidentUploadError} on out-of-memory.
     *
     * @param numSplats - Gaussians in the scene.
     * @param rangeRows - Most gaussians per streamed range.
     * @param numSHBands - The scene's SH bands, sizing the colour range buffer.
     */
    async prepareStreamed(numSplats: number, rangeRows: number, numSHBands: SHBands): Promise<void> {
        this.checkLayerInput();
        this.releaseScene();
        await this.guardAllocation(() => this.allocateRange(rangeRows, numSHBands));
        this.numSplats = numSplats;
        this.capacity = rangeRows;
        this.streamed = true;
        this.setProjectParts([{ count: rangeRows, bind: this.bindLayers(this.positionBuffer!) }]);
        this.ready = true;
    }

    /**
     * Render from caller-owned GPU resources: allocate the per-gaussian
     * working buffers for the input's parts and bind each part's resources.
     * Nothing is uploaded. The rasterizer must have been constructed with
     * the input's code (`options.input`). Throws {@link ResidentUploadError}
     * on out-of-memory.
     *
     * @param parts - The input's parts.
     */
    async useInput(parts: GaussianInputPart[]): Promise<void> {
        if (!this.options.input) {
            throw new Error('GpuSceneRasterizer: useInput needs options.input');
        }
        this.releaseScene();
        const n = parts.reduce((sum, part) => sum + part.count, 0);
        await this.guardAllocation(() => this.allocateWorking(n));
        this.numSplats = n;
        this.capacity = n;
        this.streamed = false;
        this.setProjectParts(parts);
        this.ready = true;
    }

    /**
     * Render one frame: one view, the mean of fixed views, or an adaptive
     * set of samples (see {@link SamplePlan}). Resident or external scene.
     *
     * @param plan - The frame's samples.
     * @param options - Abort and progress.
     * @returns The frame's RGBA bytes, `imageWidth × imageHeight × 4`, and its sample count.
     */
    render(plan: SamplePlan, options?: RenderOptions): Promise<RenderedFrame> {
        if (!this.ready || this.streamed) {
            throw new Error('GpuSceneRasterizer: uploadScene or useInput before render');
        }
        return this.renderGroups(plan, options, async () => {
            this.clearPass.render();
            this.projectAndCompact(this.numSplats);
            this.drawQuads(true);
        });
    }

    /**
     * Render one frame streaming the gaussians' records per sample.
     * `ranges(view)` yields the view's visible gaussians front to back in
     * ranges of at most the prepared row count, each blended into the target
     * after the last; the next range is requested while the current one
     * draws. For a multi-group image the ranges are requested once per group
     * and sample.
     *
     * @param plan - The frame's samples.
     * @param ranges - Produces a view's depth-sorted ranges.
     * @param options - Abort and progress.
     * @returns The frame's RGBA bytes, `imageWidth × imageHeight × 4`, and its sample count.
     */
    renderStreamed(
        plan: SamplePlan,
        ranges: (view: SceneView) => AsyncIterable<StreamedRange>,
        options?: RenderOptions
    ): Promise<RenderedFrame> {
        if (!this.ready || !this.streamed) {
            throw new Error('GpuSceneRasterizer: uploadPositions or prepareStreamed before renderStreamed');
        }
        return this.renderGroups(plan, options, async (view) => {
            this.clearPass.render();
            const it = ranges(view)[Symbol.asyncIterator]();
            let next = it.next();
            for (;;) {
                const { value: range, done } = await next;
                if (done) break;
                next = it.next();
                this.uploadRange(range);
                this.projectAndCompact(range.count);
                // a range arrives in depth order, and compaction keeps it
                this.drawQuads(false);
            }
        });
    }

    /**
     * Depth sort the scene for the view in the current uniforms and read the
     * order back: `order[0..visible)` are the gaussians in front of the near
     * plane, front to back. Streamed path with resident positions only; call
     * from within a `renderStreamed` range producer.
     *
     * @returns The sorted order and the visible count.
     */
    async sortedOrder(): Promise<SortedOrder> {
        if (!this.scenePositionBuffer) {
            throw new Error('GpuSceneRasterizer: sortedOrder needs uploadPositions');
        }
        if (this.numSplats === 0) return { order: this.orderReadback, visible: 0 };
        this.visibleCountBuffer.write(0, this.zero, 0, 1);
        for (const part of this.keyParts) {
            part.compute.setParameter('chunkSize', part.count);
            part.compute.setParameter('partBase', part.base);
            this.dispatch2D(part.compute, Math.ceil(part.count / 64), 'scene-depth-keys');
        }
        // all 32 key bits (float order is exact), stable with the identity payload
        const sorted = this.depthSort.sort(this.depthKeysBuffer!, this.numSplats, 32, undefined, true, true);
        this.submit();
        const [order, visible] = await Promise.all([
            sorted.read(0, this.numSplats * 4, this.orderReadback, true) as Promise<Uint32Array>,
            this.visibleCountBuffer.read(0, 4, this.visibleReadback, true) as Promise<Uint32Array>
        ]);
        return { order, visible: visible[0] };
    }

    private checkLayerInput(): void {
        if (this.options.input) {
            throw new Error('GpuSceneRasterizer: constructed for an external input; use useInput');
        }
    }

    /**
     * Binds the layer input's three buffers: `position` as given, the other
     * layers from the current layer buffers (the range buffers when
     * streaming, which the depth keys never read).
     *
     * @param position - The buffer bound as the position layer.
     * @returns The bind function of the part.
     */
    private bindLayers(position: StorageBuffer): (compute: Compute) => void {
        return (compute: Compute) => {
            compute.setParameter('position', position);
            compute.setParameter('geometric', this.geometricBuffer);
            compute.setParameter('color', this.colorBuffer);
        };
    }

    /**
     * Replace the input parts: a project compute per part, bound to the
     * part's resources and the per-gaussian buffers.
     *
     * @param parts - The parts, in global index order.
     */
    private setProjectParts(parts: GaussianInputPart[]): void {
        this.destroyParts(this.projectParts);
        let base = 0;
        parts.forEach((part, p) => {
            const compute = this.createCompute(this.projectShader, `scene-project-${p}`);
            part.bind(compute);
            compute.setParameter('cache', this.cacheBuffer);
            compute.setParameter('keys', this.keysBuffer);
            this.projectParts.push({ count: part.count, base, compute });
            base += part.count;
        });
    }

    /**
     * Per-row buffers for `rows` gaussians: cache records, depth keys and the
     * compaction's packed keys and indices; the survivor sort is sized to match.
     *
     * @param rows - Rows the buffers hold.
     */
    private allocateWorking(rows: number): void {
        const device = this.device;
        const bytes = Math.max(4, rows * 4);
        this.cacheBuffer = new StorageBuffer(device, Math.max(4, rows * this.cacheWords * 4), 0);
        this.keysBuffer = new StorageBuffer(device, bytes, 0);
        // the sort borrows the packed keys as one of its ping-pong buffers
        this.compactKeysBuffer = new StorageBuffer(device, bytes, BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST);
        this.compactIndicesBuffer = new StorageBuffer(device, bytes, 0);
        this.blockOffsetsBuffer = new StorageBuffer(device, Math.max(4, Math.ceil(rows / COMPACT_BLOCK) * 4), 0);
        this.sorter.capacity = Math.max(1, rows);
        this.reserveSorter(Math.max(1, rows));
        this.countCompute.setParameter('keys', this.keysBuffer);
        this.countCompute.setParameter('blockOffsets', this.blockOffsetsBuffer);
        this.scanCompute.setParameter('blockOffsets', this.blockOffsetsBuffer);
        this.compactCompute.setParameter('keys', this.keysBuffer);
        this.compactCompute.setParameter('blockOffsets', this.blockOffsetsBuffer);
        this.compactCompute.setParameter('compactKeys', this.compactKeysBuffer);
        this.compactCompute.setParameter('compactIndices', this.compactIndicesBuffer);
    }

    /**
     * Allocates the survivor sorter's buffers now, inside the caller's error
     * scope, rather than on its first sort (which would put an allocation
     * failure outside the out-of-memory fallback). The sorter is indirect, so
     * a throwaway sort would need indirect dispatch slots; instead this runs
     * the two allocation steps the engine's sorters take before dispatching
     * (private engine API, as elsewhere here), with drawQuads's arguments:
     * 32 bits, initial values, last pass skipped, destructive keys. The first
     * real sort then finds its buffers in place.
     *
     * @param rows - Most survivors a sort takes.
     */
    private reserveSorter(rows: number): void {
        const impl = (
            this.sorter as unknown as {
                _impl: {
                    _setDestructiveKeys(destructive: boolean): void;
                    _allocateBuffers(count: number, numBits: number, initialValues: boolean, skipLast: boolean): void;
                };
            }
        )._impl;
        impl._setDestructiveKeys(true);
        impl._allocateBuffers(rows, 32, true, true);
    }

    /**
     * Keys buffer for `n` gaussians and the depth sorter's ping-pong buffers:
     * the sorter allocates on its first sort, so run one on the still-empty
     * keys here, inside the caller's error scope.
     *
     * @param n - Gaussians in the scene.
     */
    private allocateDepthSort(n: number): void {
        // The depth sort borrows this as one of its ping-pong buffers
        // (destructive keys), so it needs the sorter's copy usages.
        this.depthKeysBuffer = new StorageBuffer(
            this.device,
            Math.max(4, n * 4),
            BUFFERUSAGE_COPY_SRC | BUFFERUSAGE_COPY_DST
        );
        if (n > 0) {
            this.depthSort.sort(this.depthKeysBuffer, n, 32, undefined, true, true);
            this.submit();
        }
    }

    /**
     * Range buffers for the streamed path: the three layers and the per-row
     * buffers for `rangeRows` gaussians.
     *
     * @param rangeRows - Most gaussians per range.
     * @param numSHBands - Sizes the colour buffer.
     */
    private allocateRange(rangeRows: number, numSHBands: SHBands): void {
        const device = this.device;
        this.positionBuffer = new StorageBuffer(device, rangeRows * POSITION_F32 * 4, BUFFERUSAGE_COPY_DST);
        this.geometricBuffer = new StorageBuffer(device, rangeRows * GEOMETRIC_F32 * 4, BUFFERUSAGE_COPY_DST);
        this.colorBuffer = new StorageBuffer(device, rangeRows * colorStride(numSHBands), BUFFERUSAGE_COPY_DST);
        this.allocateWorking(rangeRows);
    }

    /**
     * Upload one streamed range into the range buffers.
     *
     * @param range - The range.
     */
    private uploadRange(range: StreamedRange): void {
        const n = range.count;
        if (n > this.capacity) {
            throw new Error(`GpuSceneRasterizer: streamed range of ${n} exceeds the prepared ${this.capacity} rows`);
        }
        this.positionBuffer!.write(0, new Float32Array(range.position.data, 0, n * POSITION_F32), 0, n * POSITION_F32);
        this.geometricBuffer!.write(
            0,
            new Float32Array(range.geometric.data, 0, n * GEOMETRIC_F32),
            0,
            n * GEOMETRIC_F32
        );
        this.colorBuffer!.write(0, new Float32Array(range.color.data, 0, n * this.colorF32), 0, n * this.colorF32);
        range.position.release();
        range.geometric.release();
        range.color.release();
    }

    /**
     * The group loop: per group, render the plan's samples into the running
     * state one after another, then finalize (one view) or accumulate them
     * and pack the mean; read the group back. Samples run inside groups so
     * the accumulators stay group-sized.
     *
     * @param plan - The frame's samples.
     * @param options - The abort signal, checked before every sample, and the progress callback.
     * @param slice - Draws one view into the colour target, in the current uniforms.
     * @returns The frame.
     */
    private async renderGroups(
        plan: SamplePlan,
        options: RenderOptions | undefined,
        slice: (view: SceneView) => Promise<void>
    ): Promise<RenderedFrame> {
        const signal = options?.signal;
        const onProgress = options?.onProgress;
        const progressInterval = options?.progressInterval ?? 250;
        // Progress is paced by samples, not by the clock: recording runs far
        // ahead of the GPU, so a clock read after a submit says little. Each
        // progress readback waits for the GPU, which measures its sample rate;
        // the next progress comes that many samples later, so the queue never
        // holds much more than an interval of work (which also keeps an abort
        // prompt). The first comes after the first sample. Without a progress
        // callback the same checkpoints only wait for the GPU, which lets
        // timers and events (and so an abort) run between samples.
        let progressAt = 1;
        let lastProgressTime = 0;
        let lastProgressSamples = 0;
        const o = this.options;
        const { imageWidth: width, imageHeight: height } = o;
        const imageTilesX = Math.ceil(width / TILE_SIZE);
        const imageTilesY = Math.ceil(height / TILE_SIZE);
        const numGroupsX = Math.ceil(imageTilesX / o.groupTilesX);
        const numGroupsY = Math.ceil(imageTilesY / o.groupTilesY);
        const image = new Uint8Array(width * height * 4);
        const fixed = 'views' in plan;
        if (fixed && plan.views.length === 0) {
            throw new Error('GpuSceneRasterizer: render needs at least one view');
        }
        const single = fixed && plan.views.length === 1;
        if (!single && !this.accumABuffer) {
            // The accumulators are group-sized; allocate them on the first multi-sample frame.
            const bytes = this.groupPixelW * this.groupPixelH * 16;
            this.accumABuffer = new StorageBuffer(this.device, bytes, 0);
            this.accumBBuffer = new StorageBuffer(this.device, bytes, 0);
            for (const c of [this.accumulateCompute, this.resolveCompute, this.errorCompute]) {
                c.setParameter('accumA', this.accumABuffer);
                c.setParameter('accumB', this.accumBBuffer);
            }
        }

        let samples = 0;
        let progress = 0;
        const numGroups = numGroupsX * numGroupsY;
        for (let gy = 0; gy < numGroupsY; gy++) {
            for (let gx = 0; gx < numGroupsX; gx++) {
                const groupIndex = gy * numGroupsX + gx;
                // the adaptive frame's first and latest error estimates
                let firstError = 0;
                let lastError = 0;
                const tilesX = Math.min(o.groupTilesX, imageTilesX - gx * o.groupTilesX);
                const tilesY = Math.min(o.groupTilesY, imageTilesY - gy * o.groupTilesY);
                const counts: [number, number] = [0, 0];
                progressAt = 1;
                lastProgressSamples = 0;

                // Draw one view and copy it into the running state.
                const draw = async (view: SceneView, target: number) => {
                    signal?.throwIfAborted();
                    this.setUniforms(view, gx, gy, tilesX, tilesY, counts, target);
                    await slice(view);
                    this.gatherCompute.setupDispatch(tilesX, tilesY, 1);
                    this.device.computeDispatch([this.gatherCompute], 'scene-gather');
                };
                // Pack the group (the running state, or the accumulators' mean)
                // to RGBA8 and copy it into the image.
                const packGroup = async (pack: Compute) => {
                    pack.setParameter('countA', counts[0]);
                    pack.setParameter('countB', counts[1]);
                    pack.setupDispatch(tilesX, tilesY, 1);
                    this.device.computeDispatch(
                        [pack],
                        pack === this.finalizeCompute ? 'scene-finalize' : 'scene-resolve'
                    );
                    this.submit();
                    const bytes = (await this.outputBuffer.read(
                        0,
                        tilesX * TILE_SIZE * tilesY * TILE_SIZE * 4,
                        null,
                        true
                    )) as Uint8Array;
                    const originX = gx * this.groupPixelW;
                    const originY = gy * this.groupPixelH;
                    const groupW = tilesX * TILE_SIZE;
                    const copyW = Math.min(groupW, width - originX);
                    const copyH = Math.min(tilesY * TILE_SIZE, height - originY);
                    for (let row = 0; row < copyH; row++) {
                        const src = row * groupW * 4;
                        image.set(bytes.subarray(src, src + copyW * 4), ((originY + row) * width + originX) * 4);
                    }
                };
                // Draw one sample and add it to accumulator `target`; at each
                // checkpoint wait for the GPU, handing the mean so far to
                // onProgress if there is one.
                const sample = async (view: SceneView, target: number) => {
                    await draw(view, target);
                    this.accumulateCompute.setupDispatch(tilesX, tilesY, 1);
                    this.device.computeDispatch([this.accumulateCompute], 'scene-accumulate');
                    this.submit();
                    counts[target]++;
                    const taken = counts[0] + counts[1];
                    if (taken >= progressAt) {
                        if (onProgress) {
                            await packGroup(this.resolveCompute);
                        } else {
                            await this.workDone();
                        }
                        const now = performance.now();
                        const rate =
                            lastProgressSamples > 0 && taken > lastProgressSamples
                                ? (taken - lastProgressSamples) / Math.max(1, now - lastProgressTime)
                                : 0;
                        lastProgressTime = now;
                        lastProgressSamples = taken;
                        progressAt = taken + Math.max(1, Math.round(rate * progressInterval));
                        signal?.throwIfAborted();
                        if (!onProgress) return;
                        let groupProgress: number;
                        if (fixed) {
                            groupProgress = taken / plan.views.length;
                        } else {
                            groupProgress = taken / plan.maxSamples;
                            if (firstError > 0) {
                                const span = Math.log(firstError / Math.min(firstError, plan.error));
                                const fallen = Math.log(firstError / Math.max(lastError, 1e-9));
                                groupProgress = Math.max(groupProgress, span > 0 ? fallen / span : 1);
                            }
                        }
                        progress = Math.max(progress, (groupIndex + Math.min(1, groupProgress)) / numGroups);
                        onProgress({ pixels: image, samples: Math.max(samples, taken), progress });
                    }
                };

                let pack = this.resolveCompute;
                if (single) {
                    await draw(plan.views[0], 0);
                    pack = this.finalizeCompute;
                    counts[0] = 1;
                } else if (fixed) {
                    for (const view of plan.views) await sample(view, 0);
                } else {
                    for (let n = 0; n < plan.maxSamples;) {
                        const stream = n & 1;
                        await sample(plan.view(stream, n >> 1), stream);
                        n++;
                        if (n < plan.maxSamples && plan.isCheckpoint(n)) {
                            lastError = await this.estimateError(counts, tilesX, tilesY);
                            if (firstError === 0) firstError = lastError;
                            if (lastError <= plan.error) break;
                        }
                    }
                }
                await packGroup(pack);
                signal?.throwIfAborted();
                samples = Math.max(samples, counts[0] + counts[1]);
            }
        }
        return { pixels: image, samples };
    }

    /**
     * Project `rows` gaussians for the view and group in the current uniforms
     * (every input part, or the current streamed range) and pack the
     * survivors' keys and indices in index order; their count stays on the GPU.
     *
     * @param rows - Rows to project and pack.
     */
    private projectAndCompact(rows: number): void {
        for (const part of this.projectParts) {
            const count = this.streamed ? rows : part.count;
            if (count === 0) continue;
            part.compute.setParameter('chunkSize', count);
            part.compute.setParameter('partBase', part.base);
            this.dispatch2D(part.compute, Math.ceil(count / 64), 'scene-project');
        }
        const blocks = Math.ceil(rows / COMPACT_BLOCK);
        for (const c of [this.countCompute, this.scanCompute, this.compactCompute]) {
            c.setParameter('numSplats', rows);
        }
        this.dispatch2D(this.countCompute, blocks, 'scene-count');
        this.scanCompute.setupDispatch(1, 1, 1);
        this.device.computeDispatch([this.scanCompute], 'scene-scan');
        this.dispatch2D(this.compactCompute, blocks, 'scene-compact');
    }

    /**
     * Blend the quads of the last compaction's survivors into the colour
     * target, front to back, and submit. Their count drives the draw (and
     * the sort) on the GPU: the args pass writes the indirect arguments into
     * slots claimed from the device, which are handed back once the pass is
     * submitted, since the slots only recycle at frame end and the command
     * line has no frames (the editor renders between its frames, where none
     * are claimed).
     *
     * @param sort - Sort the survivors by depth; a streamed range arrives sorted.
     */
    private drawQuads(sort: boolean): void {
        const device = this.device as RasterDevice;
        const drawStart = device._indirectDrawNextIndex;
        const dispatchStart = device._indirectDispatchNextIndex;

        const sortInfo = this.sorter.prepareIndirect();
        const drawSlot = device.getIndirectDrawSlot(1);
        const sortSlotBase = sort ? device.getIndirectDispatchSlot(sortInfo[0]) : 0;
        const args = this.argsCompute;
        args.setParameter('indirectDrawArgs', device.indirectDrawBuffer);
        args.setParameter('indirectDispatchArgs', device.indirectDispatchBuffer);
        args.setParameter('drawSlot', drawSlot);
        args.setParameter('indexCount', QUADS_PER_INSTANCE * 6);
        args.setParameter('sortSlotBase', sortSlotBase);
        args.setParameter('copies', this.options.projection === 'equirect' ? 3 : 1);
        // sorter-owned Uint32Array uploaded as a vec4u; no sort slots when the range arrives sorted
        args.setParameter('sortInfo', (sort ? sortInfo : new Uint32Array(4)) as unknown as Float32Array);
        args.setupDispatch(1, 1, 1);
        device.computeDispatch([args], 'scene-args');

        // stable: depth ties keep index order; the sorted payload is the gaussians' indices
        const order = sort
            ? this.sorter.sortIndirect(
                  this.compactKeysBuffer!,
                  this.capacity,
                  32,
                  sortSlotBase,
                  this.survivorsBuffer,
                  this.compactIndicesBuffer!,
                  true,
                  true
              )
            : this.compactIndicesBuffer!;

        const params = this.drawParamsData;
        new Float32Array(params, 0, 6).set([
            this.options.imageWidth,
            this.groupOriginX,
            this.groupOriginY,
            this.groupPixelW,
            this.groupPixelH,
            this.minAlpha
        ]);
        this.drawParams.write(0, new Uint32Array(params), 0, params.byteLength / 4);
        const scope = device.scope;
        scope.resolve('sceneDrawParams').setValue(this.drawParams);
        scope.resolve('sceneDrawCache').setValue(this.cacheBuffer);
        scope.resolve('sceneDrawOrder').setValue(order);
        scope.resolve('sceneDrawCount').setValue(this.survivorsBuffer);
        this.drawBindGroup.update();

        const commands = this.drawCommands as DrawCommands & { slotIndex: number };
        commands.slotIndex = drawSlot;
        this.drawPass.execute = () => {
            device.setBlendState(this.blend);
            device.setDepthState(DepthState.NODEPTH);
            device.setCullMode(CULLFACE_NONE);
            device.setVertexBuffer(this.vertexBuffer);
            device.setShader(this.drawShader);
            device.setBindGroup(0, this.drawBindGroup);
            device.setBindGroup(1, device.emptyBindGroup);
            device.setBindGroup(2, device.emptyBindGroup);
            device.setBindGroup(3, device.emptyBindGroup);
            device.draw(
                { type: PRIMITIVE_TRIANGLES, base: 0, count: QUADS_PER_INSTANCE * 6, indexed: true },
                this.indexBuffer,
                undefined,
                commands
            );
        };
        this.drawPass.render();
        // submit before the slots are handed back and before the next pass's
        // constants (queue writes) land
        this.submit();
        device._indirectDrawNextIndex = drawStart;
        device._indirectDispatchNextIndex = dispatchStart;
    }

    /**
     * The 99th-percentile pixel error of the active group's adaptive frame,
     * estimated from the disagreement of its two sample streams.
     *
     * @param counts - Samples in accumulators A and B.
     * @param tilesX - Active group width in tiles.
     * @param tilesY - Active group height in tiles.
     * @returns The error, in 8-bit output levels.
     */
    private async estimateError(counts: [number, number], tilesX: number, tilesY: number): Promise<number> {
        this.histogramBuffer.write(0, this.histogramZeros, 0, ERROR_BINS);
        const c = this.errorCompute;
        c.setParameter('countA', counts[0]);
        c.setParameter('countB', counts[1]);
        c.setupDispatch(tilesX, tilesY, 1);
        this.device.computeDispatch([c], 'scene-error-estimate');
        this.submit();
        const histogram = (await this.histogramBuffer.read(
            0,
            ERROR_BINS * 4,
            this.histogramReadback,
            true
        )) as Uint32Array;
        return histogramP99(histogram);
    }

    private dispatch2D(compute: Compute, workgroups: number, name: string): void {
        Compute.calcDispatchSize(Math.max(1, workgroups), this.dispatchSize, this.maxDispatchDim);
        compute.setupDispatch(this.dispatchSize.x, this.dispatchSize.y, 1);
        this.device.computeDispatch([compute], name);
    }

    private setUniforms(
        view: SceneView,
        gx: number,
        gy: number,
        tilesX: number,
        tilesY: number,
        counts: [number, number],
        target: number
    ): void {
        const o = this.options;
        const b = view.basis;
        const originX = gx * this.groupPixelW;
        const originY = gy * this.groupPixelH;
        this.groupOriginX = originX;
        this.groupOriginY = originY;
        // defocused splats spread their opacity thin; faint contributions still add up
        this.minAlpha = o.projection === 'pinhole' && view.apertureScale > 0 ? 0 : MIN_ALPHA;
        const values: Record<string, number> = {
            rightX: b.right.x,
            rightY: b.right.y,
            rightZ: b.right.z,
            _p0: 0,
            downX: b.down.x,
            downY: b.down.y,
            downZ: b.down.z,
            _p1: 0,
            forwardX: b.forward.x,
            forwardY: b.forward.y,
            forwardZ: b.forward.z,
            _p2: 0,
            eyeX: b.eye.x,
            eyeY: b.eye.y,
            eyeZ: b.eye.z,
            _p3: 0,
            focalX: b.focalX,
            focalY: b.focalY,
            near: view.near,
            _p4: 0,
            focusDistance: view.focusDistance,
            apertureScale: view.apertureScale,
            offsetX: b.offsetX ?? 0,
            offsetY: b.offsetY ?? 0,
            imageWidth: o.imageWidth,
            imageHeight: o.imageHeight,
            _p5: 0,
            chunkSize: this.capacity,
            groupPixelMinX: originX,
            groupPixelMinY: originY,
            groupPixelMaxX: originX + tilesX * TILE_SIZE,
            groupPixelMaxY: originY + tilesY * TILE_SIZE,
            groupTilesX: tilesX,
            groupTilesY: tilesY,
            groupPixelOriginX: originX,
            groupPixelOriginY: originY,
            bgR: o.bgR,
            bgG: o.bgG,
            bgB: o.bgB,
            bgA: o.bgA,
            numSplats: this.numSplats,
            rangeStart: 0,
            emitBase: 0,
            countA: counts[0],
            countB: counts[1],
            sampleTarget: target,
            partBase: 0,
            _p9: 0
        };
        const computes = [
            ...this.keyParts.map((part) => part.compute),
            ...this.projectParts.map((part) => part.compute),
            this.countCompute,
            this.scanCompute,
            this.compactCompute,
            this.gatherCompute,
            this.finalizeCompute,
            this.accumulateCompute,
            this.resolveCompute,
            this.errorCompute
        ];
        for (const c of computes) {
            for (const name in values) c.setParameter(name, values[name]);
        }
    }

    /**
     * Run `allocate` inside an out-of-memory error scope, releasing the scene
     * and throwing {@link ResidentUploadError} if the device reports one.
     *
     * @param allocate - Creates the buffers.
     */
    private async guardAllocation(allocate: () => void): Promise<void> {
        const wgpu = (
            this.device as {
                wgpu?: {
                    pushErrorScope?: (f: string) => void;
                    popErrorScope?: () => Promise<{ message: string } | null>;
                };
            }
        ).wgpu;
        wgpu?.pushErrorScope?.('out-of-memory');
        let oom: { message: string } | null | undefined;
        try {
            allocate();
        } finally {
            oom = await wgpu?.popErrorScope?.();
        }
        if (oom) {
            this.releaseScene();
            throw new ResidentUploadError(oom.message);
        }
    }

    // Resolves once the GPU has finished the submitted work (a timer tick on a
    // device without the queue).
    private workDone(): Promise<void> {
        const queue = (this.device as { wgpu?: { queue?: { onSubmittedWorkDone(): Promise<void> } } }).wgpu?.queue;
        return queue ? queue.onSubmittedWorkDone() : new Promise((resolve) => setTimeout(resolve, 0));
    }

    private submit(): void {
        // @ts-ignore - submit() is exposed by WebgpuGraphicsDevice but not on the public GraphicsDevice type.
        const submit = (this.device as { submit?: () => void }).submit;
        if (!submit) {
            throw new Error('GpuSceneRasterizer requires a GraphicsDevice with a submit() method (WebGPU backend).');
        }
        submit.call(this.device);
    }

    private destroyParts(parts: PartCompute[]): void {
        for (const part of parts) {
            part.compute.destroy();
            const k = this.computes.indexOf(part.compute);
            if (k >= 0) this.computes.splice(k, 1);
        }
        parts.length = 0;
    }

    private releaseScene(): void {
        this.destroyParts(this.keyParts);
        this.destroyParts(this.projectParts);
        for (const buffer of [
            this.positionBuffer,
            this.geometricBuffer,
            this.colorBuffer,
            this.scenePositionBuffer,
            this.depthKeysBuffer,
            this.cacheBuffer,
            this.keysBuffer,
            this.compactKeysBuffer,
            this.compactIndicesBuffer,
            this.blockOffsetsBuffer
        ]) {
            buffer?.destroy();
        }
        this.positionBuffer = this.geometricBuffer = this.colorBuffer = this.scenePositionBuffer = null;
        this.depthKeysBuffer = this.cacheBuffer = this.keysBuffer = null;
        this.compactKeysBuffer = this.compactIndicesBuffer = this.blockOffsetsBuffer = null;
        this.orderReadback = new Uint32Array(0);
        this.numSplats = 0;
        this.capacity = 0;
        this.streamed = false;
        this.ready = false;
        // The sorters keep their ping-pong buffers across sorts: fresh ones,
        // so a fallback after a refused allocation never reuses the failed
        // buffers and an unused sorter holds nothing.
        this.sorter.destroy();
        this.sorter = new ComputeRadixSort(this.device, { indirect: true });
        this.depthSort.destroy();
        this.depthSort = new ComputeRadixSort(this.device);
    }

    /** Release all GPU resources. */
    destroy(): void {
        this.releaseScene();
        this.sorter.destroy();
        this.depthSort.destroy();
        this.visibleCountBuffer.destroy();
        this.survivorsBuffer.destroy();
        this.runningStateBuffer.destroy();
        this.outputBuffer.destroy();
        this.accumABuffer?.destroy();
        this.accumBBuffer?.destroy();
        this.histogramBuffer.destroy();
        this.drawBindGroup.destroy();
        this.drawCommands.destroy();
        this.argsFormat.destroy();
        this.drawParams.destroy();
        this.drawShader.destroy();
        this.drawFormat.destroy();
        this.vertexBuffer.destroy();
        this.indexBuffer.destroy();
        this.renderTarget.destroy();
        this.colorTexture.destroy();
        for (const c of this.computes) c.destroy();
        for (const s of this.shaders) s.destroy();
        for (const f of this.bgFormats) f.destroy();
    }
}

/**
 * Read a source's LOD 0 chunk by chunk and hand each to `sink` with its row
 * offset. Buffers are released after the sink returns.
 *
 * @param source - The scene.
 * @param pool - Pool for the read buffers.
 * @param layers - Layers to read.
 * @param sink - Consumes one chunk.
 */
const readChunks = async (
    source: ChunkSource,
    pool: ChunkDataPool,
    layers: SceneLayer[],
    sink: (rowStart: number, count: number, data: Partial<Record<SceneLayer, ChunkData>>) => void
): Promise<void> => {
    const { meta } = source;
    const n = meta.lodCounts[0];
    const chunkSize = meta.chunkSize;
    const numChunks = meta.numChunks[0] ?? 0;
    for (let k = 0; k < numChunks; k++) {
        const count = Math.min(chunkSize, n - k * chunkSize);
        const data: Partial<Record<SceneLayer, ChunkData>> = {};
        const request: ReadRequest = { chunkIndex: k, lod: 0, ...data };
        for (const layer of layers) {
            const cd = pool.acquire(layer, meta.layouts[layer]!, count);
            data[layer] = cd;
            (request as Record<string, unknown>)[layer] = cd;
        }
        await source.read(request);
        sink(k * chunkSize, count, data);
        for (const layer of layers) data[layer]!.release();
    }
};

export {
    GpuSceneRasterizer,
    ResidentUploadError,
    histogramP99,
    type RenderedFrame,
    type RenderOptions,
    type SamplePlan,
    type SceneRasterizerOptions,
    type SceneView,
    type StreamedRange,
    type SortedOrder
};
