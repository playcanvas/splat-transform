/**
 * Tests for the voxel grid-size check that runs before voxelization, so scenes
 * whose bounds are stretched by distant outliers fail fast with a clear error
 * instead of crashing partway through voxelizing (#253, #275, #295).
 *
 * The check runs before a GPU device is created, so none of these tests need
 * WebGPU: `noDevice` fails the test if the check is skipped, and `probeDevice`
 * rejects with `DeviceRequested` to show a grid that fits got past the check.
 */

import { describe, it } from 'node:test';
import assert from 'node:assert';

import { Vec3 } from 'playcanvas';

import { Column, DataTable, MemoryFileSystem } from '../src/lib/index.js';
import { filterFloaters } from '../src/lib/voxel/filter-floaters.js';
import { assertVoxelGridFits, MAX_VOXEL_GRID_BLOCKS } from '../src/lib/voxel/grid-limits.js';
import { alignGridBounds } from '../src/lib/voxel/voxelize.js';
import { writeVoxel } from '../src/lib/writers/write-voxel.js';

class DeviceRequested extends Error {}

const noDevice = () => assert.fail('the grid check must run before a GPU device is created');

const probeDevice = async () => {
    throw new DeviceRequested('grid check passed');
};

/**
 * Two small, opaque gaussians at positions `a` and `b`.
 *
 * @param {number[]} a - First position.
 * @param {number[]} b - Second position.
 * @returns {DataTable} Gaussians with the columns voxelization needs.
 */
const twoGaussians = (a, b) => {
    const col = (name, v0, v1) => new Column(name, new Float32Array([v0, v1]));
    return new DataTable([
        col('x', a[0], b[0]),
        col('y', a[1], b[1]),
        col('z', a[2], b[2]),
        col('rot_0', 1, 1),
        col('rot_1', 0, 0),
        col('rot_2', 0, 0),
        col('rot_3', 0, 0),
        col('scale_0', -3, -3),
        col('scale_1', -3, -3),
        col('scale_2', -3, -3),
        col('opacity', 5, 5)
    ]);
};

// 2km apart on every axis: a 40000^3-voxel grid at the default 5cm.
const farApart = () => twoGaussians([0, 0, 0], [2000, 2000, 2000]);

// Grid sizes rounded the way fmtCount reports them.
const BLOCK_LIMIT = '4.29B-block voxel grid limit';

const suggestedSize = (err, option) => {
    const match = err.message.match(new RegExp(`${option} ([0-9.e-]+)\\)`));
    assert.ok(match, `error should suggest a size via ${option}: ${err.message}`);
    return Number(match[1]);
};

describe('voxel grid limit', function () {
    describe('assertVoxelGridFits', function () {
        // 0.25 voxels make 1-unit blocks, so the grid is the bounds in blocks.
        const check = (x, y, z) => ({
            label: 'test',
            sceneBounds: { min: new Vec3(0, 0, 0), max: new Vec3(x, y, z) },
            voxelResolution: 0.25,
            gridBoundsFor: (resolution) => alignGridBounds(0, 0, 0, x, y, z, resolution),
            sizeOption: '--size'
        });

        it('accepts a grid of exactly 2^32 blocks', function () {
            assert.strictEqual(MAX_VOXEL_GRID_BLOCKS, 2 ** 32);
            assert.doesNotThrow(() => assertVoxelGridFits(check(65536, 65536, 1)));
        });

        it('rejects a grid over 2^32 blocks with its extent, grid and resolution', function () {
            assert.throws(
                () => assertVoxelGridFits(check(65536, 65536, 2)),
                (err) => {
                    assert.match(
                        err.message,
                        /^test: scene 65\.5km x 65\.5km x 2m at 25cm needs a 262144 x 262144 x 8 voxel grid \(8\.59B blocks\), exceeding the 4\.29B-block voxel grid limit\. /
                    );
                    assert.match(err.message, /--filter-box/);
                    return true;
                }
            );
        });

        it('suggests a voxel size that fits, close to the smallest that does', function () {
            const fitsAt = (size) => {
                try {
                    assertVoxelGridFits({ ...check(65536, 65536, 2), voxelResolution: size });
                    return true;
                } catch {
                    return false;
                }
            };
            let smallest = 0.26;
            while (!fitsAt(smallest)) smallest = +(smallest + 0.01).toFixed(2);

            assert.throws(
                () => assertVoxelGridFits(check(65536, 65536, 2)),
                (err) => {
                    const size = suggestedSize(err, '--size');
                    assert.ok(fitsAt(size), `suggested size ${size} should fit`);
                    assert.ok(size <= smallest * 1.1, `suggested size ${size} should be close to ${smallest}`);
                    assert.match(err.message, /Use a voxel size of [\d.]+cm or larger \(e\.g\. --size [\d.]+\) or crop/);
                    return true;
                }
            );
        });
    });

    describe('filterFloaters', function () {
        it('rejects gaussians kilometres apart before creating a GPU device', async function () {
            await assert.rejects(filterFloaters(farApart(), noDevice), (err) => {
                assert.match(err.message, /^filterFloaters: scene 2km x 2km x 2km at 5cm needs a \d+ x \d+ x \d+ voxel grid/);
                assert.ok(err.message.includes(BLOCK_LIMIT), err.message);
                assert.match(err.message, /--filter-floaters [0-9.]+\)/);
                assert.match(err.message, /--filter-box/);
                return true;
            });
        });

        it('accepts the suggested voxel size', async function () {
            const err = await filterFloaters(farApart(), noDevice).catch((e) => e);
            const size = suggestedSize(err, '--filter-floaters');
            assert.ok(size > 0.05, `suggested size ${size} should be coarser than 5cm`);
            await assert.rejects(filterFloaters(farApart(), probeDevice, size), DeviceRequested);
        });

        it('lets a compact scene through to device creation', async function () {
            await assert.rejects(filterFloaters(twoGaussians([0, 0, 0], [1, 1, 1]), probeDevice), DeviceRequested);
        });

        it('rejects non-finite scene bounds before creating a GPU device', async function () {
            await assert.rejects(filterFloaters(twoGaussians([0, 0, 0], [Infinity, 0, 0]), noDevice), (err) => {
                assert.match(
                    err.message,
                    /^filterFloaters: scene bounds \(-0\.1494, -0\.1494, -0\.1494\) - \(Infinity, 0\.1494, 0\.1494\) are not finite, /
                );
                assert.match(err.message, /--filter-nan/);
                return true;
            });
        });
    });

    describe('writeVoxel', function () {
        const write = (dataTable, createDevice, options = {}) =>
            writeVoxel({ filename: 'scene.voxel.json', dataTable, createDevice, ...options }, new MemoryFileSystem());

        it('rejects gaussians kilometres apart before creating a GPU device', async function () {
            await assert.rejects(write(farApart(), noDevice), (err) => {
                assert.match(err.message, /^writeVoxel: scene 2km x 2km x 2km at 5cm needs a \d+ x \d+ x \d+ voxel grid/);
                assert.ok(err.message.includes(BLOCK_LIMIT), err.message);
                assert.match(err.message, /--voxel-size [0-9.]+\)/);
                assert.match(err.message, /--filter-box/);
                return true;
            });
        });

        // 300m apart at 5cm is ~3.4B blocks: within the 2^32 grid limit, but
        // the dense mutable grids that navigation, fill and collision output
        // need would take ~3.2GiB, over their 1GiB safety limit.
        const midSize = () => twoGaussians([0, 0, 0], [300, 300, 300]);

        it('lets plain voxel output of a grid within 2^32 blocks through to device creation', async function () {
            await assert.rejects(write(midSize(), probeDevice), DeviceRequested);
        });

        it('rejects mutable-grid output over the memory safety limit before creating a GPU device', async function () {
            for (const options of [{ floorFill: true }, { collisionMesh: true }]) {
                await assert.rejects(write(midSize(), noDevice, options), (err) => {
                    assert.match(err.message, /^writeVoxel: scene 300m x 300m x 300m at 5cm needs a /);
                    assert.match(err.message, /exceeding the 1024 MiB safety limit\. /);
                    assert.match(err.message, /--voxel-size [0-9.]+\)/);
                    assert.match(err.message, /or disable navigation, fill, and collision output\.$/);
                    return true;
                });
            }
        });

        it('accepts the suggested voxel size for mutable-grid output', async function () {
            const err = await write(midSize(), noDevice, { floorFill: true }).catch((e) => e);
            const size = suggestedSize(err, '--voxel-size');
            assert.ok(size > 0.05, `suggested size ${size} should be coarser than 5cm`);
            await assert.rejects(
                write(midSize(), probeDevice, { floorFill: true, voxelResolution: size }),
                DeviceRequested
            );
        });
    });
});
