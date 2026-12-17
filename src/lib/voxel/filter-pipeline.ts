import { Column, DataTable, computeGaussianExtents, computeWriteTransform, transformColumns } from '../data-table';
import type { Bounds, GaussianExtentsResult, GaussianColumns } from '../data-table';
import { GpuVoxelization } from '../gpu';
import { GaussianBVH } from '../spatial';
import type { DeviceCreator } from '../types';
import { Transform } from '../utils';

import type { BlockGridParams } from './voxel-query';

/**
 * World-space Gaussians and scene bounds shared by filterCluster and filterFloaters.
 */
type VoxelFilterInput = {
    pcDataTable: DataTable;
    extentsResult: GaussianExtentsResult;
    sceneBounds: Bounds;
};

/**
 * Context produced by the shared voxel filter setup pipeline.
 */
type VoxelFilterContext = VoxelFilterInput & {
    bvh: GaussianBVH;
    gpuVoxelization: GpuVoxelization | null;
};

/**
 * Prepare the input shared by filterCluster and filterFloaters: transform the
 * columns needed for voxelization to world space and compute Gaussian extents
 * and scene bounds. CPU only, so callers can size and check the voxel grid
 * before any GPU work.
 *
 * @param dataTable - Input Gaussian splat data.
 * @returns World-space Gaussians, their extents and the scene bounds.
 */
const prepareVoxelFilterInput = (dataTable: DataTable): VoxelFilterInput => {
    const voxelColumns = [
        'x',
        'y',
        'z',
        'rot_0',
        'rot_1',
        'rot_2',
        'rot_3',
        'scale_0',
        'scale_1',
        'scale_2',
        'opacity'
    ];
    const delta = computeWriteTransform(dataTable.transform, Transform.IDENTITY);
    const cols = transformColumns(dataTable, voxelColumns, delta);

    const missing = voxelColumns.filter((name) => !cols.has(name));
    if (missing.length > 0) {
        throw new Error(`setupVoxelFilter: input DataTable is missing required columns: ${missing.join(', ')}`);
    }

    const pcDataTable = new DataTable(voxelColumns.map((name) => new Column(name, cols.get(name)!)));

    const extentsResult = computeGaussianExtents(pcDataTable);
    const sceneBounds = extentsResult.sceneBounds;

    return { pcDataTable, extentsResult, sceneBounds };
};

/**
 * Set up the common voxelization pipeline used by both filterCluster and filterFloaters.
 *
 * Builds a BVH over the prepared Gaussians, creates a GPU device, and uploads
 * all Gaussians.
 *
 * @param input - Prepared input from `prepareVoxelFilterInput`.
 * @param createDevice - Function to create a GPU device for voxelization.
 * @returns Context containing all shared resources.
 */
const setupVoxelFilter = async (input: VoxelFilterInput, createDevice: DeviceCreator): Promise<VoxelFilterContext> => {
    const { pcDataTable, extentsResult } = input;
    const bvh = new GaussianBVH(pcDataTable, extentsResult.extents);
    const device = await createDevice();

    let gpuVoxelization: GpuVoxelization | null = null;
    try {
        gpuVoxelization = new GpuVoxelization(device);
        gpuVoxelization.uploadAllGaussians(pcDataTable, extentsResult.extents);
    } catch (e) {
        gpuVoxelization?.destroy();
        throw e;
    }

    return { ...input, bvh, gpuVoxelization };
};

/**
 * Build GaussianColumns from a VoxelFilterContext.
 *
 * @param ctx - Voxel filter context.
 * @returns Column arrays for Gaussian evaluation.
 */
const buildGaussianColumns = (ctx: VoxelFilterContext): GaussianColumns => ({
    posX: ctx.pcDataTable.getColumnByName('x').data,
    posY: ctx.pcDataTable.getColumnByName('y').data,
    posZ: ctx.pcDataTable.getColumnByName('z').data,
    rotW: ctx.pcDataTable.getColumnByName('rot_0').data,
    rotX: ctx.pcDataTable.getColumnByName('rot_1').data,
    rotY: ctx.pcDataTable.getColumnByName('rot_2').data,
    rotZ: ctx.pcDataTable.getColumnByName('rot_3').data,
    scaleX: ctx.pcDataTable.getColumnByName('scale_0').data,
    scaleY: ctx.pcDataTable.getColumnByName('scale_1').data,
    scaleZ: ctx.pcDataTable.getColumnByName('scale_2').data,
    opacity: ctx.pcDataTable.getColumnByName('opacity').data,
    extentX: ctx.extentsResult.extents.getColumnByName('extent_x').data,
    extentY: ctx.extentsResult.extents.getColumnByName('extent_y').data,
    extentZ: ctx.extentsResult.extents.getColumnByName('extent_z').data
});

/**
 * Build BlockGridParams from grid bounds and voxel size.
 *
 * @param gridBounds - Block-aligned grid bounds.
 * @param voxelResolution - Size of each voxel in world units.
 * @returns Block grid parameters.
 */
const buildBlockGridParams = (gridBounds: Bounds, voxelResolution: number): BlockGridParams => {
    const blockSize = 4 * voxelResolution;
    const numBlocksX = Math.round((gridBounds.max.x - gridBounds.min.x) / blockSize);
    const numBlocksY = Math.round((gridBounds.max.y - gridBounds.min.y) / blockSize);
    const numBlocksZ = Math.round((gridBounds.max.z - gridBounds.min.z) / blockSize);
    return {
        gridMinX: gridBounds.min.x,
        gridMinY: gridBounds.min.y,
        gridMinZ: gridBounds.min.z,
        blockSize,
        voxelResolution,
        numBlocksX,
        numBlocksY,
        numBlocksZ,
        strideY: numBlocksX,
        strideZ: numBlocksX * numBlocksY
    };
};

export {
    prepareVoxelFilterInput,
    setupVoxelFilter,
    buildGaussianColumns,
    buildBlockGridParams,
    type VoxelFilterContext,
    type VoxelFilterInput
};
