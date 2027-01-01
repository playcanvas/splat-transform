/**
 * UVGS (.npy) import/export tests.
 */

import { describe, it } from 'node:test';
import assert from 'node:assert';

import { decodeNpyFloat32, encodeNpyFloat32 } from '../src/lib/utils/npy.js';
import { assignTopK, equirectPixel, sphericalPixel } from '../src/lib/uvgs/mapping.js';
import {
    getInputFormat,
    getOutputFormat,
    MemoryFileSystem,
    MemoryReadFileSystem,
    createChunkDataPool,
    dataTableToChunkSource,
    readFile,
    readUvgs,
    Transform,
    writeSource,
    writeUvgs
} from '../src/lib/index.js';
import { convertToSpace } from '../src/lib/data-table/index.js';
import { createTestDataTable } from './helpers/test-utils.mjs';

const sourceFromBytes = async (bytes) => {
    const fs = new MemoryReadFileSystem();
    fs.set('scene.npy', bytes);
    return fs.createSource('scene.npy');
};

const packOpacity = (opacity) => {
    if (opacity <= 0) return -20;
    if (opacity >= 1) return 20;
    return -Math.log(1 / opacity - 1);
};

const makeDcMap = () => {
    const H = 2;
    const W = 2;
    const C = 14;
    const K = 1;
    const data = new Float32Array(H * W * C * K);
    // Cell (0,0): one Gaussian. Remaining cells stay zero (empty).
    const g = [
        1, 2, 3,
        Math.log(0.1), Math.log(0.1), Math.log(0.1),
        1, 0, 0, 0,
        packOpacity(0.9),
        0.1, 0.2, 0.3
    ];
    data.set(g, 0);
    return encodeNpyFloat32(data, [H, W, C, K]);
};

describe('npy float32', () => {
    it('round-trips a C-order float32 array', () => {
        const data = new Float32Array([1, 2, 3, 4, 5, 6]);
        const bytes = encodeNpyFloat32(data, [2, 3]);
        const decoded = decodeNpyFloat32(bytes);
        assert.deepStrictEqual(decoded.shape, [2, 3]);
        assert.deepStrictEqual([...decoded.data], [1, 2, 3, 4, 5, 6]);
    });
});

describe('uvgs format detection', () => {
    it('detects .npy as uvgs input and output', () => {
        assert.strictEqual(getInputFormat('scene.npy'), 'uvgs');
        assert.strictEqual(getOutputFormat('scene.npy', {}), 'uvgs');
    });
});

describe('readUvgs', () => {
    it('skips empty UV cells and unpacks attributes', async () => {
        const table = await readUvgs(await sourceFromBytes(makeDcMap()));
        assert.strictEqual(table.numRows, 1);
        assert.strictEqual(table.getColumnByName('x').data[0], 1);
        assert.strictEqual(table.getColumnByName('y').data[0], 2);
        assert.strictEqual(table.getColumnByName('z').data[0], 3);
        assert.ok(Math.abs(table.getColumnByName('opacity').data[0] - packOpacity(0.9)) < 1e-6);
        assert.ok(Math.abs(table.getColumnByName('f_dc_0').data[0] - 0.1) < 1e-6);
    });

    it('rejects a truncated file', async () => {
        const bytes = makeDcMap();
        await assert.rejects(async () => readUvgs(await sourceFromBytes(bytes.subarray(0, 20))));
    });
});

describe('readFile uvgs', () => {
    it('loads a .npy UVGS map', async () => {
        const fs = new MemoryReadFileSystem();
        fs.set('scene.npy', makeDcMap());
        const [source] = await readFile({
            filename: 'scene.npy',
            inputFormat: 'uvgs',
            fileSystem: fs
        });
        assert.strictEqual(source.meta.numGaussians, 1);
        await source.close();
    });
});

describe('uvgs mapping', () => {
    it('maps a +X point with the spherical axis remap', () => {
        const pixel = sphericalPixel(1, 0, 0, 8, 8);
        assert.deepStrictEqual(pixel, { row: 0, col: 4 });
    });

    it('maps the origin-facing +X point with equirectangular projection', () => {
        const pixel = equirectPixel(1, 0, 0, 8, 8);
        assert.deepStrictEqual(pixel, { row: 4, col: 4 });
    });

    it('keeps the highest-opacity Gaussian when K is 1', () => {
        const pixels = [
            { row: 0, col: 0, index: 0, opacity: 0.2 },
            { row: 0, col: 0, index: 1, opacity: 0.9 }
        ];
        const assigned = assignTopK(pixels, 1, 1, 1);
        assert.deepStrictEqual([...assigned], [1]);
    });
});

const rowsByPosition = (table) => {
    const rows = [];
    for (let i = 0; i < table.numRows; i++) {
        rows.push({
            x: table.getColumnByName('x').data[i],
            y: table.getColumnByName('y').data[i],
            z: table.getColumnByName('z').data[i],
            opacity: table.getColumnByName('opacity').data[i],
            f_dc_0: table.getColumnByName('f_dc_0').data[i]
        });
    }
    rows.sort((a, b) => a.x - b.x || a.y - b.y || a.z - b.z);
    return rows;
};

const makePlyTable = (count, { includeSH = false } = {}) => {
    const table = convertToSpace(createTestDataTable(count, { includeSH, shBands: 1 }).clone(), Transform.PLY);
    // Keep Gaussians off the spherical poles/seams so rounding stays in-bounds.
    const x = table.getColumnByName('x').data;
    const y = table.getColumnByName('y').data;
    const z = table.getColumnByName('z').data;
    for (let i = 0; i < count; i++) {
        x[i] = 0.4 + i * 0.3;
        y[i] = 0.2 + i * 0.15;
        z[i] = 0.5 + i * 0.1;
    }
    return table;
};

describe('writeUvgs', () => {
    it('round-trips a small table when K is large enough', async () => {
        const source = makePlyTable(4);
        const fs = new MemoryFileSystem();
        await writeUvgs({ filename: 'out.npy', dataTable: source, size: 32, layers: 32, mapping: 'S' }, fs);
        const back = await readUvgs(await sourceFromBytes(fs.results.get('out.npy')));
        assert.strictEqual(back.numRows, source.numRows);
        const expected = rowsByPosition(source);
        const actual = rowsByPosition(back);
        for (let i = 0; i < expected.length; i++) {
            assert.ok(Math.abs(actual[i].x - expected[i].x) < 1e-5);
            assert.ok(Math.abs(actual[i].y - expected[i].y) < 1e-5);
            assert.ok(Math.abs(actual[i].z - expected[i].z) < 1e-5);
            assert.ok(Math.abs(actual[i].opacity - expected[i].opacity) < 1e-5);
            assert.ok(Math.abs(actual[i].f_dc_0 - expected[i].f_dc_0) < 1e-5);
        }
    });
});

describe('writeSource uvgs', () => {
    it('writes a .npy UVGS map from a source', async () => {
        const sourceTable = makePlyTable(3);
        const source = dataTableToChunkSource(sourceTable);
        const fs = new MemoryFileSystem();
        const pool = createChunkDataPool();
        await writeSource(
            {
                filename: 'out.npy',
                outputFormat: 'uvgs',
                source,
                pool,
                options: { uvgsSize: 32, uvgsLayers: 32, uvgsMapping: 'S' }
            },
            fs
        );
        const rfs = new MemoryReadFileSystem();
        rfs.set('out.npy', fs.results.get('out.npy'));
        const [back] = await readFile({ filename: 'out.npy', inputFormat: 'uvgs', fileSystem: rfs });
        assert.strictEqual(back.meta.numGaussians, 3);
        await back.close();
        source.close();
    });
});

describe('uvgs SH', () => {
    it('preserves f_rest coefficients', async () => {
        const source = makePlyTable(3, { includeSH: true });
        const fs = new MemoryFileSystem();
        await writeUvgs({ filename: 'out.npy', dataTable: source, size: 32, layers: 32, mapping: 'S' }, fs);
        const back = await readUvgs(await sourceFromBytes(fs.results.get('out.npy')));
        assert.ok(back.getColumnByName('f_rest_0'));
        const expected = [...source.getColumnByName('f_rest_0').data].sort((a, b) => a - b);
        const actual = [...back.getColumnByName('f_rest_0').data].sort((a, b) => a - b);
        assert.strictEqual(actual.length, expected.length);
        for (let i = 0; i < expected.length; i++) {
            assert.ok(Math.abs(actual[i] - expected[i]) < 1e-6);
        }
    });
});

