import type { ChunkDataPool, ChunkSource } from './chunk';
import { withComments } from './comments';
import { dataTableToChunkSource, materializeToDataTable } from './compat/data-table';
import { withExtras } from './extras';
import {
    computeSourceStats,
    filterByValueRows,
    filterBoxRows,
    filterNaNRows,
    filterSphereRows,
    filterSource,
    mapSource,
    mortonOrder,
    permuteSource,
    reduceBandsSource
} from './ops';
import { processDataTable } from './process';
import type { ProcessAction, ProcessOptions } from './process';
import { formatSourceInfo, formatSourceStats } from './source-info';
import { fmtCount, logger, Transform } from './utils';
import { withBlindOrigins } from './utils/sog-blind';

/**
 * The `ProcessAction` kinds `processSource` can apply natively on the streaming
 * chunk path. Anything else (decimate, the GPU voxel filters) is applied by
 * {@link processSourceBridged} as a `processDataTable` island.
 */
const SOURCE_ACTION_KINDS: ReadonlySet<ProcessAction['kind']> = new Set([
    'translate',
    'rotate',
    'scale',
    'filterNaN',
    'filterByValue',
    'filterBox',
    'filterSphere',
    'filterBands',
    'mortonOrder',
    'stats',
    'info',
    'param'
]);

/**
 * Apply a sequence of processing actions to a {@link ChunkSource}, the streaming
 * analog of `processDataTable`. Transforms compose lazily onto the pending
 * `meta.transform` (via {@link mapSource}); filters scan the source and return a
 * filtered view (via {@link filterSource}); `stats` streams a one-pass
 * per-LOD accumulation (via {@link computeSourceStats}) — a diagnostic pass
 * that leaves the data unchanged.
 *
 * Supports only the {@link SOURCE_ACTION_KINDS}; throws on any unsupported
 * action rather than silently dropping it ({@link processSourceBridged} owns
 * the `processDataTable` fallback for everything else).
 *
 * @param source - The input source.
 * @param actions - Actions to apply in order.
 * @param pool - Pool for the filter passes' temporary read buffers.
 * @param options - Process options; `sourceFormat` is reported by `info`/`stats`.
 * @returns The processed source (a view chain over `source`).
 */
const processSource = async (
    source: ChunkSource,
    actions: ProcessAction[],
    pool: ChunkDataPool,
    options?: ProcessOptions
): Promise<ChunkSource> => {
    let src = source;

    const applyFilter = (label: string, indices: Uint32Array): ChunkSource => {
        const removed = src.meta.numGaussians - indices.length;
        const delta = removed === 0 ? 'no change' : `removed ${fmtCount(removed)} gaussian${removed === 1 ? '' : 's'}`;
        logger.info(`${label}: ${delta}`);
        return filterSource(src, indices, pool);
    };

    for (const action of actions) {
        switch (action.kind) {
            case 'translate':
                src = mapSource(src, new Transform(action.value));
                break;
            case 'rotate':
                src = mapSource(src, new Transform().fromEulers(action.value.x, action.value.y, action.value.z));
                break;
            case 'scale':
                src = mapSource(src, new Transform(undefined, undefined, action.value));
                break;
            case 'filterNaN':
                src = applyFilter('Filter NaN', await filterNaNRows(src, pool));
                break;
            case 'filterByValue':
                src = applyFilter('Filter by value', await filterByValueRows(src, pool, action));
                break;
            case 'filterBox':
                src = applyFilter('Filter box', await filterBoxRows(src, pool, action));
                break;
            case 'filterSphere':
                src = applyFilter('Filter sphere', await filterSphereRows(src, pool, action));
                break;
            case 'filterBands':
                src = reduceBandsSource(src, action.value, pool);
                break;
            case 'mortonOrder': {
                // Compute a Morton (Z-order) permutation from the raw (unbaked)
                // positions and apply it as a lazy gather view — the chunk-native
                // equivalent of the DataTable path's sortMortonOrder +
                // permuteRowsInPlace, holding only positions resident (12 B/gaussian)
                // rather than materializing every layer. processDataTable defers
                // transforms too, so both paths order on the same raw positions.
                if (src.meta.numLods > 1) {
                    throw new Error('mortonOrder: reorder one LOD at a time — select a single LOD first');
                }
                src = permuteSource(src, await mortonOrder(src, pool));
                break;
            }
            case 'stats':
                // One streaming pass per LOD; no materialization. Reflects the
                // source's current, unbaked values — matching processDataTable
                // for every ordering except a transform-baking filterByValue
                // immediately followed by stats (a rare case).
                logger.output(
                    formatSourceStats(
                        src.meta,
                        await computeSourceStats(src, pool),
                        action.format,
                        options?.sourceFormat
                    )
                );
                break;
            case 'info':
                // Structural metadata only (meta-level) — no materialization; the
                // source passes through unchanged.
                logger.output(formatSourceInfo(src.meta, action.format, options?.sourceFormat));
                break;
            case 'param':
                break; // generator params: no-op here, as in processDataTable
            default:
                throw new Error(`processSource: unsupported action '${action.kind}'`);
        }
    }

    return src;
};

/**
 * Apply an ordered action list to a {@link ChunkSource}, streaming the
 * chunk-native runs and bridging only the DataTable-only runs. Consecutive
 * actions are grouped into maximal same-mode runs (order preserved): a
 * chunk-native run ({@link SOURCE_ACTION_KINDS}) goes through {@link processSource};
 * a DataTable-only run (decimate, the GPU voxel filters, …)
 * materializes once, runs `processDataTable`, and re-bridges to a source via
 * `dataTableToChunkSource`. So the not-yet-chunked ops do their work inline as
 * islands and everything around them keeps streaming.
 *
 * @param source - The input source (consumed; the returned source owns it).
 * @param actions - Actions to apply in order.
 * @param pool - Pool for the chunk-native passes and the bridge's chunk size.
 * @param options - Process options (e.g. `createDevice` for the GPU islands).
 * @returns The processed source.
 */
const processSourceBridged = async (
    source: ChunkSource,
    actions: ProcessAction[],
    pool: ChunkDataPool,
    options?: ProcessOptions
): Promise<ChunkSource> => {
    let src = source;
    let i = 0;
    while (i < actions.length) {
        const chunkNative = SOURCE_ACTION_KINDS.has(actions[i].kind);
        let j = i + 1;
        while (j < actions.length && SOURCE_ACTION_KINDS.has(actions[j].kind) === chunkNative) {
            j++;
        }
        const run = actions.slice(i, j);
        if (chunkNative) {
            src = await processSource(src, run, pool, options);
        } else {
            // DataTable island: materialize the current (streaming) source, apply
            // the run on the table, and re-bridge back to a source to keep going.
            const dt = await materializeToDataTable(src, pool);
            await src.close();
            // the table carries no extras, comments or blind origins; re-attach the scene's
            src = withBlindOrigins(
                withComments(
                    withExtras(
                        dataTableToChunkSource(await processDataTable(dt, run, options), pool.chunkSize),
                        src.meta.extras
                    ),
                    src.meta.comments
                ),
                src.meta.extraColumns
            );
        }
        i = j;
    }
    return src;
};

export { processSource, processSourceBridged, SOURCE_ACTION_KINDS };
