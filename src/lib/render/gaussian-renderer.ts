import type { GraphicsDevice } from 'playcanvas';

import type { GaussianInput, GaussianInputPart } from '../gpu/gaussian-input';
import { GpuSceneRasterizer } from '../gpu/gpu-scene-rasterizer';
import type { RenderedFrame, RenderOptions } from '../gpu/gpu-scene-rasterizer';

import type { Projection, RenderCamera } from './camera';
import { samplePlan } from './sampling';
import type { FrameSampling } from './sampling';
import { cameraView, groupTiles } from './scene-renderer';

/** Per-gaussian working bytes of a render: projection record, coverage, scan offset, depth key and sort buffers. */
const WORKING_BYTES_PER_GAUSSIAN = 12 * 4 + 4 + 4 + 4 + 12;

/** Fixed settings of a {@link GaussianRenderer}; the camera varies per frame. */
type GaussianRendererOptions = {
    projection: Projection;
    width: number;
    height: number;
    /** RGBA background, each channel in [0, 1]. */
    background: { r: number; g: number; b: number; a: number };
    /** Clamp frame-filling splats to the image; default true. */
    sizeClamp?: boolean;
    /** Draw opacity above 1 with the over-unity profile; default true (false clamps it to 1). */
    compensation?: boolean;
    /** Screen-space filter, in pixels², of gaussians the input flags anti-aliased; default 0.1. */
    antiAliasFilterSize?: number;
    /** Order splats by distance from the camera instead of depth (pinhole, ortho); default false. */
    radialSort?: boolean;
};

/**
 * Renders gaussians that live in the caller's GPU resources, such as an
 * editor's textures, without copying them: the input's code reads them in
 * place in the depth-key and project passes (see {@link GaussianInput}).
 * Only per-gaussian working buffers are allocated (projection records,
 * coverage, sort keys: about 72 bytes per gaussian) for as long as the
 * renderer is prepared.
 *
 * Construct with the input, `prepare()`, then `renderFrame()` per frame.
 * When the input's parts change (gaussians added or removed, resources
 * replaced), `prepare(parts)` again; the shaders are kept.
 *
 * @example
 * ```ts
 * const renderer = new GaussianRenderer(device, input, { projection: 'pinhole', width, height, background });
 * await renderer.prepare();
 * const { pixels, samples } = await renderer.renderFrame({ camera: () => camera, motion: false, lens: false });
 * renderer.destroy();
 * ```
 */
class GaussianRenderer {
    private raster: GpuSceneRasterizer;
    private input: GaussianInput;
    private options: GaussianRendererOptions;
    private prepared = false;
    private count = 0;

    /**
     * @param device - The device owning the input's resources (WebGPU).
     * @param input - The gaussians.
     * @param options - Fixed render settings.
     */
    constructor(device: GraphicsDevice, input: GaussianInput, options: GaussianRendererOptions) {
        this.input = input;
        this.options = options;
        const { groupTilesX, groupTilesY } = groupTiles(device, options.projection, options.width, options.height);
        const bg = options.background;
        this.raster = new GpuSceneRasterizer(device, {
            numSHBands: 0,
            projection: options.projection,
            imageWidth: options.width,
            imageHeight: options.height,
            groupTilesX,
            groupTilesY,
            sizeClamp: options.sizeClamp,
            clampOpacity: options.compensation === false,
            antiAliasFilterSize: options.antiAliasFilterSize,
            radialSort: options.radialSort,
            input: { wgsl: input.wgsl, bindings: input.bindings },
            bgR: bg.r,
            bgG: bg.g,
            bgB: bg.b,
            bgA: bg.a
        });
    }

    /**
     * Allocate the working buffers for the input's parts and bind their
     * resources. Throws `ResidentUploadError` if the device refuses the
     * allocation.
     *
     * @param parts - Replacement parts; default the input's.
     */
    async prepare(parts: GaussianInputPart[] = this.input.parts): Promise<void> {
        this.prepared = false;
        this.input = { ...this.input, parts };
        await this.raster.useInput(parts);
        this.count = parts.reduce((sum, part) => sum + part.count, 0);
        this.prepared = true;
    }

    /** GPU bytes the renderer holds for the gaussians (its working buffers; the input's own are not counted). */
    get gpuBytes(): number {
        return this.count * WORKING_BYTES_PER_GAUSSIAN;
    }

    /**
     * Render one view.
     *
     * @param camera - Camera in the input's world space; must match the renderer's projection and size.
     * @returns RGBA bytes, `width × height × 4`, rows top-down, straight (not premultiplied) alpha.
     */
    async render(camera: RenderCamera): Promise<Uint8Array> {
        return (await this.renderFrame({ camera: () => camera, motion: false, lens: false })).pixels;
    }

    /**
     * Render one frame sampling the shutter and the lens (see {@link FrameSampling}).
     *
     * @param sampling - The frame's cameras and sampling.
     * @param options - Abort and progress (see {@link RenderOptions}).
     * @returns RGBA bytes (rows top-down, straight alpha) and the samples the frame took.
     */
    renderFrame(sampling: FrameSampling, options?: RenderOptions): Promise<RenderedFrame> {
        if (!this.prepared) {
            throw new Error('GaussianRenderer: prepare before render');
        }
        const { projection, width, height } = this.options;
        return this.raster.render(
            samplePlan(sampling, (camera) => cameraView(camera, projection, width, height)),
            options
        );
    }

    /** Release the renderer's GPU resources (never the input's). */
    destroy(): void {
        this.raster.destroy();
        this.prepared = false;
    }
}

export { GaussianRenderer, type GaussianRendererOptions };
