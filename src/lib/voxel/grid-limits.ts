import type { Bounds } from '../data-table';
import { fmtCount, fmtDistance } from '../utils';

/**
 * Largest voxel grid, in 4x4x4 blocks, that voxelization will attempt: 2^32,
 * the most `SparseVoxelGrid` can address with 32-bit block indices. Bigger
 * grids nearly always come from scene bounds stretched by a few distant
 * outlier gaussians. The voxelizer visits the whole grid, occupied or not, so
 * such grids stall or run out of memory partway through voxelizing.
 */
const MAX_VOXEL_GRID_BLOCKS = 2 ** 32;

/**
 * A cap on voxel grid size, checked before voxelizing.
 */
type VoxelGridLimit = {
    /** Whether a grid of `totalBlocks` 4x4x4 blocks is within the limit. */
    fits: (totalBlocks: number) => boolean;

    /** Why a grid of `totalBlocks` blocks is too large, e.g. `exceeding the 4.29B-block voxel grid limit`. */
    reason: (totalBlocks: number) => string;

    /** Remedy offered after a coarser voxel size and cropping, if any. */
    remedy?: string;
};

/**
 * Inputs for `assertVoxelGridFits`.
 */
type VoxelGridCheck = {
    /** Operation name prefixed to the error, e.g. `filterFloaters`. */
    label: string;

    /** Scene bounds the grid covers, reported in the error. */
    sceneBounds: Bounds;

    /** Requested voxel size in world units. */
    voxelResolution: number;

    /** Block-aligned grid bounds, including any padding, for a given voxel size. */
    gridBoundsFor: (voxelResolution: number) => Bounds;

    /** CLI option that sets the voxel size, quoted in the error, e.g. `--voxel-size`. */
    sizeOption: string;

    /** Limit to enforce. Default: at most `MAX_VOXEL_GRID_BLOCKS` blocks. */
    limit?: VoxelGridLimit;
};

const blockCountLimit: VoxelGridLimit = {
    fits: (totalBlocks) => totalBlocks <= MAX_VOXEL_GRID_BLOCKS,
    reason: () => `exceeding the ${fmtCount(MAX_VOXEL_GRID_BLOCKS)}-block voxel grid limit`
};

/**
 * Count the 4x4x4 blocks of a block-aligned voxel grid, rounding exactly as
 * the voxelizer does.
 *
 * @param gridBounds - Block-aligned grid bounds.
 * @param voxelResolution - Size of each voxel in world units.
 * @returns Block counts per axis and in total.
 */
const countGridBlocks = (gridBounds: Bounds, voxelResolution: number) => {
    const blockSize = 4 * voxelResolution;
    const nbx = Math.round((gridBounds.max.x - gridBounds.min.x) / blockSize);
    const nby = Math.round((gridBounds.max.y - gridBounds.min.y) / blockSize);
    const nbz = Math.round((gridBounds.max.z - gridBounds.min.z) / blockSize);
    return { nbx, nby, nbz, total: nbx * nby * nbz };
};

/**
 * Round a positive number up to two significant digits, e.g. 0.7049 -> 0.71.
 *
 * @param value - Positive number to round.
 * @returns The rounded value.
 */
const ceilTwoDigits = (value: number): number => {
    const step = 10 ** (Math.floor(Math.log10(value)) - 1);
    return +(Math.ceil(value / step) * step).toPrecision(2);
};

/**
 * Step a voxel size up about 5% at a time, rounded up to two significant
 * digits, until `fits` holds.
 *
 * @param voxelResolution - Voxel size that does not fit.
 * @param fits - Whether the grid fits at a voxel size.
 * @returns The first size that fits, within about 5% of the smallest that
 * does, or null if none fits within a factor of ~1e42.
 */
const findFittingVoxelSize = (voxelResolution: number, fits: (resolution: number) => boolean): number | null => {
    let size = voxelResolution;
    for (let i = 0; i < 2000; i++) {
        size = ceilTwoDigits(size * 1.05);
        if (!Number.isFinite(size)) break;
        if (fits(size)) return size;
    }
    return null;
};

/**
 * Throw a descriptive error when the voxel grid a scene needs is too large to
 * voxelize. Callers run this before voxelizing, and before creating a GPU
 * device, so an oversized scene fails at once instead of crashing partway
 * through the run. The grid is never coarsened automatically: the error
 * reports the scene extent, grid and voxel size, and suggests a voxel size
 * that fits or cropping the scene instead.
 *
 * @param check - The scene, voxel size and limit to check.
 * @throws If the grid at `check.voxelResolution` exceeds the limit.
 */
const assertVoxelGridFits = (check: VoxelGridCheck): void => {
    const { label, sceneBounds, voxelResolution, gridBoundsFor, sizeOption, limit = blockCountLimit } = check;

    const fitsAt = (resolution: number): boolean => {
        const { nbx, nby, nbz, total } = countGridBlocks(gridBoundsFor(resolution), resolution);
        // A grid with no blocks (e.g. no valid gaussians) has nothing to voxelize.
        return !(nbx > 0 && nby > 0 && nbz > 0) || limit.fits(total);
    };

    if (fitsAt(voxelResolution)) {
        return;
    }

    const { min, max } = sceneBounds;
    if (![min.x, min.y, min.z, max.x, max.y, max.z].every(Number.isFinite)) {
        const fmt = (v: Bounds['min']) => [v.x, v.y, v.z].map((c) => +c.toPrecision(4)).join(', ');
        throw new Error(
            `${label}: scene bounds (${fmt(min)}) - (${fmt(max)}) are not finite, so they cannot be voxelized. ` +
                'Remove gaussians with non-finite positions first (e.g. --filter-nan).'
        );
    }

    const { nbx, nby, nbz, total } = countGridBlocks(gridBoundsFor(voxelResolution), voxelResolution);
    const suggested = findFittingVoxelSize(voxelResolution, fitsAt);
    const coarser =
        suggested === null
            ? `Use a coarser voxel size (${sizeOption})`
            : `Use a voxel size of ${fmtDistance(suggested)} or larger (e.g. ${sizeOption} ${suggested})`;
    const crop = 'crop distant outlier gaussians that stretch the scene bounds (e.g. --filter-box)';
    throw new Error(
        `${label}: scene ${fmtDistance(max.x - min.x)} x ${fmtDistance(max.y - min.y)} x ${fmtDistance(max.z - min.z)} ` +
            `at ${fmtDistance(voxelResolution)} needs a ${nbx * 4} x ${nby * 4} x ${nbz * 4} voxel grid ` +
            `(${fmtCount(total)} blocks), ${limit.reason(total)}. ` +
            (limit.remedy ? `${coarser}, ${crop}, or ${limit.remedy}.` : `${coarser} or ${crop}.`)
    );
};

export { assertVoxelGridFits, MAX_VOXEL_GRID_BLOCKS, type VoxelGridLimit };
