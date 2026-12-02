import { OPACITY_LINEAR_COLUMN, SH_REST_COUNTS } from '../chunk';
import type { ChunkData, ChunkLayer, ChunkSource, ChunkDataPool } from '../chunk';
import type { FileSystem } from '../io/write';
import { bakeTransform } from '../ops';
import { logger, Transform } from '../utils';
import { opacityToLogit } from '../utils/opacity';

import { plyCommentLines, splatModelComment } from './utils';

const GEOMETRIC_COLS = ['rot_0', 'rot_1', 'rot_2', 'rot_3', 'scale_0', 'scale_1', 'scale_2', 'opacity'];

// the original 3DGS (INRIA) training code's geometric order, as indices into GEOMETRIC_COLS
const INRIA_GEOMETRIC_ORDER = [7, 4, 5, 6, 0, 1, 2, 3];

// the INRIA layout's normal columns, always written as zero
const INRIA_NORMALS = ['nx', 'ny', 'nz'];

const plyType = (uint: boolean): string => (uint ? 'uint' : 'float');

type WritePlyStreamingOptions = {
    filename: string;
    /**
     * Always write the standard `opacity` logit, clamping opacity above 1, even when the
     * source may exceed 1 (which otherwise writes `opacity_linear`). For tools that don't
     * read `opacity_linear`. Default false.
     */
    logitOpacity?: boolean;
    /**
     * Write the column layout of the original 3DGS (INRIA) training code: `x y z`, zero
     * `nx ny nz` normals, `f_dc_*` and `f_rest_*`, `opacity`, `scale_*`, then `rot_*`.
     * Strict importers (e.g. PostShot, Octane) only recognize gaussians in this layout.
     * Implies `logitOpacity`. Default false.
     */
    inriaLayout?: boolean;
};

// One output column: which layer + byte offset to read it from, and whether
// it's a u32 (an `other` extra) rather than f32. A null layer is a column no
// layer feeds (the INRIA layout's normals), left zero.
type OutColumn = { name: string; layer: ChunkLayer | null; layerByteOffset: number; uint: boolean };

// A "run": a maximal span of output columns fed by consecutive words of a single
// layer. Interleaving each run is a straight per-row block copy (see writePlyStreaming).
type LayerRun = { layer: ChunkLayer; srcStart: number; dstStart: number; words: number; srcStrideWords: number };

/**
 * Stream a {@link ChunkSource} out to a binary little-endian PLY file.
 *
 * The source's pending `meta.transform` is baked into `Transform.PLY` space via
 * the shared {@link bakeTransform} op (the streaming analog of `convertToSpace`)
 * — this writer contains no transform logic of its own. It then reads the baked
 * source chunk-by-chunk (reusing pooled buffers) and writes interleaved records
 * in the canonical layer order (position, geometric, color, then `other`
 * extras). Peak working set is one set of layer buffers, independent of scene
 * size.
 *
 * Opacity is written as one property: `opacity_linear` (true opacity, which may
 * exceed 1) when the source's `opacityAboveOne` says it may, else the standard
 * `opacity` logit (see `opacityToLogit`).
 *
 * @param source - The source to write.
 * @param pool - Chunk-data pool for the temporary read buffers; its `chunkSize` must match the source's.
 * @param options - Output options (filename).
 * @param fs - File system to write through.
 */
const writePlyStreaming = async (
    source: ChunkSource,
    pool: ChunkDataPool,
    options: WritePlyStreamingOptions,
    fs: FileSystem
): Promise<void> => {
    // Bake into PLY space up front; from here the writer is transform-agnostic.
    const baked = bakeTransform(source, Transform.PLY);
    const { meta } = baked;
    const N = meta.numGaussians;
    const layers = meta.availableLayers;

    // Build the output column list: canonical layer order (position, geometric,
    // color), or the INRIA layout (position, normals, color, geometric reordered).
    const inria = !!options.inriaLayout;
    const columns: OutColumn[] = [];
    if (layers.has('position')) {
        columns.push(
            { name: 'x', layer: 'position', layerByteOffset: 0, uint: false },
            { name: 'y', layer: 'position', layerByteOffset: 4, uint: false },
            { name: 'z', layer: 'position', layerByteOffset: 8, uint: false }
        );
    }
    if (inria) {
        INRIA_NORMALS.forEach((name) => {
            columns.push({ name, layer: null, layerByteOffset: 0, uint: false });
        });
    }
    const linearOpacity = !!meta.opacityAboveOne && !options.logitOpacity && !inria;
    const pushGeometric = () => {
        if (!layers.has('geometric')) return;
        // 2DGS has no third scale axis: the column was materialized on read to
        // keep the layer uniform, so drop it again here.
        const order = inria ? INRIA_GEOMETRIC_ORDER : GEOMETRIC_COLS.map((_, i) => i);
        order.forEach((i) => {
            const name = GEOMETRIC_COLS[i];
            if (meta.model === '2dgs' && name === 'scale_2') return;
            const column = name === 'opacity' && linearOpacity ? OPACITY_LINEAR_COLUMN : name;
            columns.push({ name: column, layer: 'geometric', layerByteOffset: i * 4, uint: false });
        });
    };
    const pushColor = () => {
        if (!layers.has('color')) return;
        const names = [
            'f_dc_0',
            'f_dc_1',
            'f_dc_2',
            ...Array.from({ length: SH_REST_COUNTS[meta.shBands] }, (_, k) => `f_rest_${k}`)
        ];
        names.forEach((name, i) => {
            columns.push({ name, layer: 'color', layerByteOffset: i * 4, uint: false });
        });
    };
    if (inria) {
        pushColor();
        pushGeometric();
    } else {
        pushGeometric();
        pushColor();
    }
    // the record word holding the `opacity` logit, converted from true opacity per row (-1: none)
    const logitWord = linearOpacity ? -1 : columns.findIndex((c) => c.name === 'opacity');
    let clamped = 0;
    if (layers.has('other')) {
        meta.extraColumns.forEach((e, i) => {
            // the INRIA layout writes its own zero normals, so a source's normals
            // (e.g. read from an INRIA file) would otherwise appear twice
            if (inria && INRIA_NORMALS.includes(e.name)) return;
            columns.push({ name: e.name, layer: 'other', layerByteOffset: i * 4, uint: e.type === 'uint32' });
        });
    }

    const recordStride = columns.length * 4;
    const recordF = recordStride >> 2; // 32-bit words per output record

    // Re-interleave plan. The interleave step is the writer hot path; instead of
    // scattering column-by-column (a per-element type branch + array-of-arrays
    // indirection) we exploit a structural invariant of the layer model:
    //
    //   Within a layer, the source field order (how the reader packed the layer
    //   buffer) is identical to the output column order (both canonical). So each
    //   layer contributes a *contiguous block* of the output record, copied per
    //   row as one straight block move. (The INRIA layout reorders the geometric
    //   layer, which just splits it into a few runs.) And because interleaving only relocates
    //   32-bit words — it never interprets values — we copy as Uint32 regardless
    //   of float/uint column type, so no per-element branch is needed.
    //
    // A "run" captures one such block: copy `words` words per row from the layer
    // buffer (row stride `srcStrideWords`) into the record at word offset `dstStart`.
    // A dropped column (2DGS omits scale_2) splits its layer into two runs rather
    // than breaking the copy: a run ends where the source words stop being
    // consecutive, and each run records where in the layer row it starts.
    // Columns no layer feeds belong to no run: the record buffer starts zeroed
    // and no run ever writes their words, so they stay zero.
    const runs: LayerRun[] = [];
    for (let c = 0; c < columns.length;) {
        const layer = columns[c].layer;
        if (layer === null) {
            c++;
            continue;
        }
        const srcStart = columns[c].layerByteOffset >> 2;
        let e = c;
        while (
            e < columns.length &&
            columns[e].layer === layer &&
            columns[e].layerByteOffset >> 2 === srcStart + (e - c)
        ) {
            e++;
        }
        runs.push({ layer, srcStart, dstStart: c, words: e - c, srcStrideWords: meta.layouts[layer]!.stride >> 2 });
        c = e;
    }

    // Header: the model tag (when any) and the scene's comments, then a single vertex element.
    const modelComment = splatModelComment(meta.model);
    const header = [
        'ply',
        'format binary_little_endian 1.0',
        ...(modelComment ? [`comment ${modelComment}`] : []),
        ...plyCommentLines(meta.comments),
        `element vertex ${N}`,
        ...columns.map((c) => `property ${plyType(c.uint)} ${c.name}`),
        'end_header'
    ];

    const writer = await fs.createWriter(options.filename);
    try {
        await writer.write(new TextEncoder().encode(`${header.join('\n')}\n`));

        const chunkSize = meta.chunkSize;
        const numChunks = meta.numChunks[0] ?? 0;
        const outRecord = new Uint8Array(chunkSize * recordStride);
        const outU32 = new Uint32Array(outRecord.buffer);
        const outF32 = new Float32Array(outRecord.buffer);

        const bar = logger.bar('Writing', numChunks);

        for (let k = 0; k < numChunks; k++) {
            const count = Math.min(chunkSize, N - k * chunkSize);

            // Acquire one buffer per available layer (pool reuses across chunks).
            const acquired: Partial<Record<ChunkLayer, ChunkData>> = {};
            for (const layer of layers) {
                acquired[layer] = pool.acquire(layer, meta.layouts[layer]!, count);
            }

            await baked.read({
                chunkIndex: k,
                position: acquired.position,
                geometric: acquired.geometric,
                color: acquired.color,
                other: acquired.other
            });

            // Re-interleave the (already-baked) chunk into the output record: one
            // contiguous block copy per layer, as raw 32-bit words. Little-endian
            // only, matching the binary PLY format and every supported runtime.
            for (const run of runs) {
                const src = new Uint32Array(acquired[run.layer]!.data);
                const ss = run.srcStrideWords;
                const ds = run.dstStart;
                const w = run.words;
                for (let i = 0; i < count; i++) {
                    const s = i * ss + run.srcStart;
                    const d = i * recordF + ds;
                    for (let j = 0; j < w; j++) outU32[d + j] = src[s + j];
                }
            }
            if (logitWord >= 0) {
                for (let i = 0; i < count; i++) {
                    const a = outF32[i * recordF + logitWord];
                    if (a > 1) clamped++;
                    outF32[i * recordF + logitWord] = opacityToLogit(a);
                }
            }

            await writer.write(outRecord.subarray(0, count * recordStride));

            for (const layer of layers) acquired[layer]!.release();

            bar.tick();
        }

        bar.end();
        if (clamped > 0) {
            logger.warn(`${clamped} gaussians had opacity above 1, clamped to 1 in the standard PLY opacity`);
        }

        await writer.close();
    } catch (err) {
        try {
            await writer.abort();
        } catch {
            // already failing — swallow secondary abort errors
        }
        throw err;
    }
};

export { writePlyStreaming };
