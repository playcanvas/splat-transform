/**
 * Format conversion tests for splat-transform.
 * Tests round-trip conversions and input-only format reading.
 */

import { describe, it, before } from 'node:test';
import assert from 'node:assert';
import { readFile as fsReadFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { Vec3 } from 'playcanvas';

import {
    Column,
    DataTable,
    Transform,
    getInputFormat,
    readFile,
    readCsv,
    readPly,
    readSplat,
    readKsplat,
    readSpz,
    readSog,
    writePly,
    writeCompressedPly,
    writeSog,
    writeSpz,
    writeCsv,
    writeSource,
    MemoryReadFileSystem,
    MemoryFileSystem,
    ZipReadFileSystem,
    WebPCodec
} from '../src/lib/index.js';

import { dataTableToChunkSource, materializeToDataTable } from '../src/lib/compat/data-table.js';
import { decodePlyToDataTable } from '../src/lib/readers/read-ply.js';
import { decodeSplatToDataTable } from '../src/lib/readers/read-splat.js';
import { writeCompressedPlySource } from '../src/lib/writers/write-compressed-ply.js';
import { writeSplatStreaming } from '../src/lib/writers/write-splat-streaming.js';
import { gaussianCloudToDataTable, getSpzModule } from '../src/lib/spz-module.js';
import { createChunkDataPool } from '../src/lib/chunk/index.js';
import { convertToSpace } from '../src/lib/data-table/index.js';

import { compareSummaries, compareDataTables, computeStatsView } from './helpers/summary-compare.mjs';
import { createMinimalTestData, createTestDataTable, encodePlyBinary, assertColumnValue } from './helpers/test-utils.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const fixturesDir = join(__dirname, 'fixtures', 'splat');
WebPCodec.wasmUrl = join(__dirname, '..', 'lib', 'webp.wasm');

const SH_C0 = 0.28209479177387814;
const logit = value => Math.log(value / (1 - value));

/**
 * Creates a ReadSource from a Uint8Array for testing readers.
 */
class BufferReadSource {
    constructor(data) {
        this.data = data instanceof ArrayBuffer ? new Uint8Array(data) : data;
        this.size = this.data.length;
        this.seekable = true;
        this.closed = false;
    }

    read(start = 0, end = this.size) {
        if (this.closed) throw new Error('Source is closed');
        const clampedStart = Math.max(0, Math.min(start, this.size));
        const clampedEnd = Math.max(clampedStart, Math.min(end, this.size));
        return new BufferReadStream(this.data, clampedStart, clampedEnd);
    }

    close() {
        this.closed = true;
    }
}

class BufferReadStream {
    constructor(data, start, end) {
        this.data = data;
        this.offset = start;
        this.end = end;
        this.size = end - start;
        this.bytesRead = 0;
    }

    async pull(target) {
        const remaining = this.end - this.offset;
        if (remaining <= 0) return 0;

        const bytesToCopy = Math.min(target.length, remaining);
        target.set(this.data.subarray(this.offset, this.offset + bytesToCopy));
        this.offset += bytesToCopy;
        this.bytesRead += bytesToCopy;
        return bytesToCopy;
    }

    async readAll() {
        const result = this.data.subarray(this.offset, this.end);
        this.bytesRead += result.length;
        this.offset = this.end;
        return result;
    }
}

const createSpzTestData = ({ shDegree = 0 } = {}) => {
    const dataTable = createTestDataTable(2, {
        includeSH: shDegree > 0 && shDegree <= 3,
        shBands: Math.min(shDegree, 3)
    });
    dataTable.transform = Transform.PLY.clone();

    const rot0 = dataTable.getColumnByName('rot_0').data;
    const rot1 = dataTable.getColumnByName('rot_1').data;
    const rot2 = dataTable.getColumnByName('rot_2').data;
    const rot3 = dataTable.getColumnByName('rot_3').data;

    rot0[1] = Math.cos(Math.PI / 4);
    rot1[1] = 0;
    rot2[1] = 0;
    rot3[1] = Math.sin(Math.PI / 4);

    if (shDegree === 4) {
        for (let i = 0; i < 72; i++) {
            dataTable.columns.push(new Column(`f_rest_${i}`, new Float32Array(dataTable.numRows)));
        }
    }

    return dataTable;
};

const addSpzV4HeaderExtensions = (bytes, extensionBytes) => {
    const headerSize = 32;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const originalTocByteOffset = view.getUint32(16, true);
    const result = new Uint8Array(bytes.length + extensionBytes.length);

    result.set(bytes.subarray(0, headerSize), 0);
    result.set(extensionBytes, headerSize);
    result.set(bytes.subarray(originalTocByteOffset), originalTocByteOffset + extensionBytes.length);

    const resultView = new DataView(result.buffer);
    resultView.setUint8(14, resultView.getUint8(14) | 0x2);
    resultView.setUint32(16, originalTocByteOffset + extensionBytes.length, true);

    return result;
};

const createSpzFixture = async ({ version = 4, shDegree = 0, extensionBytes = null } = {}) => {
    const writeFs = new MemoryFileSystem();
    await writeSpz({
        filename: 'fixture.spz',
        dataTable: createSpzTestData({ shDegree }),
        version
    }, writeFs);

    const bytes = writeFs.results.get('fixture.spz');
    return extensionBytes ? addSpzV4HeaderExtensions(bytes, extensionBytes) : bytes;
};

// readSpz is a lazy ChunkSource; materialize it to a DataTable for these tests.
const readSpzTable = async (source) => {
    const pool = createChunkDataPool();
    return materializeToDataTable(await readSpz(source, pool), pool);
};

describe('PLY Format', () => {
    let testData;
    let plyBytes;
    let expectedSummary;

    before(async () => {
        testData = createMinimalTestData();
        testData.transform = Transform.PLY.clone();
        plyBytes = encodePlyBinary(testData);
        expectedSummary = await computeStatsView(testData);
    });

    it('should read PLY binary data', async () => {
        const source = new BufferReadSource(plyBytes);
        const dataTable = await decodePlyToDataTable(source);

        assert.strictEqual(dataTable.numRows, 16);
        assert.strictEqual(dataTable.numColumns, 14);

        const actualSummary = await computeStatsView(dataTable);
        compareSummaries(actualSummary, expectedSummary, { tolerance: 1e-5 });
    });

    it('should round-trip PLY losslessly', async () => {
        // Write PLY
        const writeFs = new MemoryFileSystem();
        await writePly({
            filename: 'test.ply',
            plyData: {
                comments: [],
                elements: [{ name: 'vertex', dataTable: testData }]
            }
        }, writeFs);

        const writtenPly = writeFs.results.get('test.ply');
        assert(writtenPly, 'PLY file should be written');
        assert(writtenPly.length > 0, 'PLY file should not be empty');

        // Read back
        const source = new BufferReadSource(writtenPly);
        const readBack = await decodePlyToDataTable(source);

        // Compare data tables (should be identical)
        compareDataTables(readBack, testData, 0);
    });

    it('should tolerate trailing/duplicate whitespace in the header', async () => {
        // reuse the binary body from a clean encode, but prepend a deliberately "messy" header:
        // a space-padded vertex count and duplicate spaces between tokens — both of which
        // previously caused 'invalid ply header'.
        const clean = encodePlyBinary(testData);
        const term = 'end_header\n';
        const termIdx = new TextDecoder('ascii').decode(clean).indexOf(term);
        assert(termIdx !== -1, 'end_header terminator not found in encoded PLY');
        const body = clean.subarray(termIdx + term.length);

        const plyType = { float32: 'float', float64: 'double', int8: 'char', uint8: 'uchar', int16: 'short', uint16: 'ushort', int32: 'int', uint32: 'uint' };
        const headerLines = [
            'ply',
            'format binary_little_endian 1.0',
            `element vertex ${testData.numRows}            `,        // trailing padding spaces
            ...testData.columns.map(c => `property  ${plyType[c.dataType]}   ${c.name}`), // duplicate spaces
            'end_header'
        ];
        const header = new TextEncoder().encode(`${headerLines.join('\n')}\n`);
        const messy = new Uint8Array(header.length + body.length);
        messy.set(header, 0);
        messy.set(body, header.length);

        const dataTable = await decodePlyToDataTable(new BufferReadSource(messy));
        assert.strictEqual(dataTable.numRows, testData.numRows);
        assert.strictEqual(dataTable.numColumns, testData.columns.length);
    });
});

describe('Compressed PLY Format', () => {
    let testData;
    let expectedSummary;

    before(async () => {
        testData = createMinimalTestData();
        testData.transform = Transform.PLY.clone();
        expectedSummary = await computeStatsView(testData);
    });

    it('should round-trip Compressed PLY with acceptable loss', async () => {
        // Write Compressed PLY
        const writeFs = new MemoryFileSystem();
        await writeCompressedPly({
            filename: 'test.compressed.ply',
            dataTable: testData
        }, writeFs);

        const writtenPly = writeFs.results.get('test.compressed.ply');
        assert(writtenPly, 'Compressed PLY file should be written');
        assert(writtenPly.length > 0, 'Compressed PLY file should not be empty');

        // Read back via the public reader (readPly detects + decodes compressed)
        const source = new BufferReadSource(writtenPly);
        const pool = createChunkDataPool();
        const readBack = await materializeToDataTable(await readPly(source, pool), pool);

        assert.strictEqual(readBack.numRows, testData.numRows);

        // Compare with tolerance (lossy compression)
        const actualSummary = await computeStatsView(readBack);
        compareSummaries(actualSummary, expectedSummary, { tolerance: 0.1 });
    });

    // Round-trip a single 256-splat chunk through compressed PLY. Rows come back in
    // morton order, so callers compare value multisets rather than row by row.
    const compressedRoundTrip = async (dt) => {
        const writeFs = new MemoryFileSystem();
        await writeCompressedPly({ filename: 'chunk.compressed.ply', dataTable: dt }, writeFs);
        const pool = createChunkDataPool();
        return materializeToDataTable(
            await readPly(new BufferReadSource(writeFs.results.get('chunk.compressed.ply')), pool), pool
        );
    };

    const sorted = values => Array.from(values).sort((a, b) => a - b);

    it('a non-finite value must not corrupt the rest of its 256-splat chunk', async () => {
        const dt = createTestDataTable(256);
        dt.transform = Transform.PLY.clone();
        const expectedX = sorted(dt.getColumnByName('x').data.filter((_, i) => i !== 7));
        const expectedScale = dt.getColumnByName('scale_0').data[0];
        dt.getColumnByName('x').data[7] = NaN;
        dt.getColumnByName('scale_0').data[9] = NaN;
        dt.getColumnByName('f_dc_1').data[11] = NaN;

        const readBack = await compressedRoundTrip(dt);

        // Before the fix all 256 splats decoded as NaN in each of these columns.
        for (const name of ['x', 'scale_0', 'f_dc_1']) {
            const nanCount = Array.from(readBack.getColumnByName(name).data).filter(Number.isNaN).length;
            assert.strictEqual(nanCount, 0, `${name}: ${nanCount} NaN values after round-trip`);
        }

        // The NaN-position splat is hidden rather than drawn at the chunk bounds.
        const opacity = readBack.getColumnByName('opacity').data;
        const hidden = Array.from(opacity.keys()).filter(i => opacity[i] < -10);
        assert.strictEqual(hidden.length, 1, 'exactly the NaN-position splat is hidden');

        // The other splats keep their positions and scales.
        const x = readBack.getColumnByName('x').data;
        const visibleX = sorted(x.filter((_, i) => i !== hidden[0]));
        visibleX.forEach((v, i) => assert(Math.abs(v - expectedX[i]) < 0.01, `x[${i}]: ${v} vs ${expectedX[i]}`));
        assert(readBack.getColumnByName('scale_0').data.every(v => Math.abs(v - expectedScale) < 1e-4));
    });

    it('preserves the lower log-scale clamp for an entirely flat chunk', async () => {
        const dt = createTestDataTable(256);
        dt.transform = Transform.PLY.clone();
        dt.getColumnByName('scale_2').data.fill(-Infinity);

        const values = (await compressedRoundTrip(dt)).getColumnByName('scale_2').data;
        assert.strictEqual(values.length, 256);
        assert(values.every(value => value === -20));
    });

    it('a chunk with no finite scale falls back to the lower log-scale clamp', async () => {
        const dt = createTestDataTable(256);
        dt.transform = Transform.PLY.clone();
        dt.getColumnByName('scale_1').data.fill(NaN);

        const values = (await compressedRoundTrip(dt)).getColumnByName('scale_1').data;
        assert(values.every(value => value === -20));
    });

    it('mixes infinite, NaN and finite log scales in one chunk', async () => {
        const dt = createTestDataTable(256);
        dt.transform = Transform.PLY.clone();
        const scale = dt.getColumnByName('scale_2').data;
        for (let i = 0; i < 256; ++i) {
            scale[i] = i < 32 ? -Infinity : i === 32 ? NaN : -4 + (i % 8) * 0.25;
        }
        const expectedFinite = sorted(scale.filter(Number.isFinite));

        const values = sorted((await compressedRoundTrip(dt)).getColumnByName('scale_2').data);

        // -Infinity saturates at -20, the NaN splat decodes to the chunk minimum (also -20)
        assert(values.slice(0, 33).every(value => value === -20));
        // finite scales keep their precision: the -20..-2.25 range spans 2047 steps
        values.slice(33).forEach((v, i) => assert(Math.abs(v - expectedFinite[i]) < 0.01, `${v} vs ${expectedFinite[i]}`));
    });

    it('writeCompressedPlySource (ChunkSource adapter) == writeCompressedPly byte-for-byte', async () => {
        const dt = createTestDataTable(300, { includeSH: true, shBands: 1 });
        dt.transform = Transform.PLY.clone();

        const legacyFs = new MemoryFileSystem();
        await writeCompressedPly({ filename: 'out.compressed.ply', dataTable: dt }, legacyFs);

        const pool = createChunkDataPool();
        const sourceFs = new MemoryFileSystem();
        await writeCompressedPlySource(dataTableToChunkSource(dt, pool.chunkSize), pool, { filename: 'out.compressed.ply' }, sourceFs);

        const a = legacyFs.results.get('out.compressed.ply');
        const b = sourceFs.results.get('out.compressed.ply');
        assert.ok(a && b, 'both wrote output');
        // The source path carries true opacity, whose logit differs from the table's by f32
        // rounding, which can move the 8-bit opacity at a rounding boundary: compare the decodes,
        // exact except opacity, which may differ by one byte step.
        const decode = async (bytes) => materializeToDataTable(await readPly(new BufferReadSource(bytes), pool), pool);
        const [da, db] = [await decode(a), await decode(b)];
        assert.deepStrictEqual(da.columnNames, db.columnNames);
        for (const name of da.columnNames) {
            const ca = da.getColumnByName(name).data, cb = db.getColumnByName(name).data;
            for (let i = 0; i < ca.length; i++) {
                if (name === 'opacity') {
                    const sa = 1 / (1 + Math.exp(-ca[i])), sb = 1 / (1 + Math.exp(-cb[i]));
                    assert.ok(Math.abs(sa - sb) <= 1 / 255 + 1e-6, `opacity row ${i}: ${sa} vs ${sb}`);
                } else {
                    assert.strictEqual(ca[i], cb[i], `column '${name}' row ${i}`);
                }
            }
        }
    });

    it('gathers a shuffled subset identically to the sequential decode', async () => {
        const dt = createTestDataTable(300, { includeSH: true, shBands: 1 });
        dt.transform = Transform.PLY.clone();
        const writeFs = new MemoryFileSystem();
        await writeCompressedPly({ filename: 'g.compressed.ply', dataTable: dt }, writeFs);
        const bytes = writeFs.results.get('g.compressed.ply');

        const pool = createChunkDataPool({ chunkSize: 64 });
        // Sequential decode (chunk arm) is the oracle.
        const full = await materializeToDataTable(await readPly(new BufferReadSource(bytes), pool), pool);

        // Gather the same rows (indices arm). Both paths share decodeRecord, so a
        // gathered row must bit-equal the sequential row at the same source index
        // (independent of compression loss). Non-ascending, chunk-straddling, repeat.
        const src = await readPly(new BufferReadSource(bytes), pool);
        const order = Uint32Array.from([299, 0, 150, 64, 63, 7, 7, 256]);
        const count = order.length;
        const acq = {};
        for (const layer of ['position', 'geometric', 'color']) {
            acq[layer] = pool.acquire(layer, src.meta.layouts[layer], count);
        }
        await src.read({ indices: order, indexOffset: 0, count, position: acq.position, geometric: acq.geometric, color: acq.color });

        const px = acq.position.field('position');
        const op = acq.geometric.field('opacity');
        const dc = acq.color.field('dc');
        const x = full.getColumnByName('x').data;
        const opF = full.getColumnByName('opacity').data;
        const dc0 = full.getColumnByName('f_dc_0').data;
        for (let j = 0; j < count; j++) {
            const e = order[j];
            assert.strictEqual(px[j * 3], x[e], `x out-row ${j}`);
            assert.ok(Math.abs(op[j] - 1 / (1 + Math.exp(-opF[e]))) < 1e-6, `opacity out-row ${j}`); // true opacity
            assert.strictEqual(dc[j * 3], dc0[e], `f_dc_0 out-row ${j}`);
        }
        for (const layer of ['position', 'geometric', 'color']) acq[layer].release();
        await src.close();
    });
});

describe('SOG Format (Bundled)', () => {
    let testData;
    let expectedSummary;

    before(async () => {
        testData = createMinimalTestData();
        testData.transform = Transform.PLY.clone();
        expectedSummary = await computeStatsView(testData);
    });

    it('should round-trip SOG bundled format with acceptable loss', async () => {
        // Write SOG (bundled = zip file)
        const writeFs = new MemoryFileSystem();
        await writeSog({
            filename: 'test.sog',
            dataTable: testData,
            bundle: true,
            iterations: 5 // Fewer iterations for faster test
            // No GPU device - will use CPU fallback
        }, writeFs);

        const writtenSog = writeFs.results.get('test.sog');
        assert(writtenSog, 'SOG file should be written');
        assert(writtenSog.length > 0, 'SOG file should not be empty');

        // Read back using ZipReadFileSystem
        const readFs = new MemoryReadFileSystem();
        readFs.set('test.sog', writtenSog);
        const source = await readFs.createSource('test.sog');
        const zipFs = new ZipReadFileSystem(source);

        try {
            const readBack = await readSog(zipFs, 'meta.json');

            assert.strictEqual(readBack.numRows, testData.numRows);

            // Compare with higher tolerance (lossy compression)
            const actualSummary = await computeStatsView(readBack);
            compareSummaries(actualSummary, expectedSummary, {
                tolerance: 0.5,
                allowExtraColumns: true
            });
        } finally {
            zipFs.close();
        }
    });
});

describe('SOG Format (Unbundled)', () => {
    let testData;
    let expectedSummary;

    before(async () => {
        testData = createMinimalTestData();
        testData.transform = Transform.PLY.clone();
        expectedSummary = await computeStatsView(testData);
    });

    it('should round-trip SOG unbundled format with acceptable loss', async () => {
        // Write SOG (unbundled = separate files)
        const writeFs = new MemoryFileSystem();
        await writeSog({
            filename: 'meta.json',
            dataTable: testData,
            bundle: false,
            iterations: 5
        }, writeFs);

        // Create a read filesystem with all written files
        // Note: writeSog uses pathe.resolve which creates absolute paths for texture files
        // We need to map these back to relative paths for reading
        const readFs = new MemoryReadFileSystem();
        for (const [name, data] of writeFs.results.entries()) {
            // Extract just the filename for texture files (they're stored with absolute paths)
            const baseName = name.includes('/') ? name.split('/').pop() : name;
            readFs.set(baseName, data);
        }

        // Verify meta.json is present
        assert(readFs.get('meta.json'), 'meta.json should be written');

        // Read back
        const readBack = await readSog(readFs, 'meta.json');

        assert.strictEqual(readBack.numRows, testData.numRows);

        // Compare with higher tolerance (lossy compression)
        const actualSummary = await computeStatsView(readBack);
        compareSummaries(actualSummary, expectedSummary, {
            tolerance: 0.5,
            allowExtraColumns: true
        });
    });
});

describe('SOG Format (V1 Legacy)', () => {
    // Build a tiny synthetic V1 SOG fixture (2 splats, no SH) by encoding the
    // textures with the V1 quantization scheme: linear lerp between per-axis
    // mins/maxs. This mirrors the layout published by older PlayCanvas tools
    // (e.g. https://d8dooaaq2ugo3.cloudfront.net/4e05290d/v1/meta.json) and
    // verifies that readSog still decodes it correctly.
    const buildV1Fixture = async () => {
        const codec = await WebPCodec.create();
        const count = 2;

        // Pick simple ground-truth values that survive quantization.
        const positions = [
            [0.5, -0.25, 1.0],
            [-0.5, 0.25, -1.0]
        ];
        const scales = [
            [Math.log(0.1), Math.log(0.2), Math.log(0.05)],
            [Math.log(0.05), Math.log(0.1), Math.log(0.2)]
        ];
        const colors = [
            [0.2, 0.4, 0.6],
            [-0.2, -0.4, -0.6]
        ];
        const opacities = [1.0, -1.5]; // logit values stored directly in V1

        // Identity quaternion (w largest, mode 0): a=b=c=0 -> bytes 127 with
        // tag 252 (= mode 0). The decoder's unpackQuat call then produces
        // a quat with w ~= 1 and x/y/z ~= 0 (column convention: rot_0 = w).
        const quatBytes = new Uint8Array(2 * 4);
        for (let i = 0; i < count; i++) {
            quatBytes[i * 4 + 0] = 127;
            quatBytes[i * 4 + 1] = 127;
            quatBytes[i * 4 + 2] = 127;
            quatBytes[i * 4 + 3] = 252;
        }

        // Means: per-axis mins/maxs span the actual value range; bytes encode
        // a logTransform'd position (sign(x) * ln(|x|+1)) packed into 16 bits
        // across two textures.
        const logT = v => Math.sign(v) * Math.log(Math.abs(v) + 1);
        const means = {
            mins: [0, 0, 0].map((_, k) => Math.min(logT(positions[0][k]), logT(positions[1][k]))),
            maxs: [0, 0, 0].map((_, k) => Math.max(logT(positions[0][k]), logT(positions[1][k])))
        };
        const meansLo = new Uint8Array(count * 4);
        const meansHi = new Uint8Array(count * 4);
        for (let i = 0; i < count; i++) {
            for (let k = 0; k < 3; k++) {
                const lv = logT(positions[i][k]);
                const span = means.maxs[k] - means.mins[k] || 1;
                const u16 = Math.round(((lv - means.mins[k]) / span) * 65535);
                meansLo[i * 4 + k] = u16 & 0xff;
                meansHi[i * 4 + k] = (u16 >> 8) & 0xff;
            }
            meansLo[i * 4 + 3] = 255;
            meansHi[i * 4 + 3] = 255;
        }

        // Scales: per-axis mins/maxs, single 8-bit lerp.
        const scaleMeta = {
            mins: [0, 0, 0].map((_, k) => Math.min(scales[0][k], scales[1][k])),
            maxs: [0, 0, 0].map((_, k) => Math.max(scales[0][k], scales[1][k]))
        };
        const scaleBytes = new Uint8Array(count * 4);
        for (let i = 0; i < count; i++) {
            for (let k = 0; k < 3; k++) {
                const span = scaleMeta.maxs[k] - scaleMeta.mins[k] || 1;
                scaleBytes[i * 4 + k] = Math.round(((scales[i][k] - scaleMeta.mins[k]) / span) * 255);
            }
            scaleBytes[i * 4 + 3] = 255;
        }

        // sh0: 4-element mins/maxs (rgb + opacity logit), 8-bit lerp per channel.
        const sh0Meta = {
            mins: [
                Math.min(colors[0][0], colors[1][0]),
                Math.min(colors[0][1], colors[1][1]),
                Math.min(colors[0][2], colors[1][2]),
                Math.min(opacities[0], opacities[1])
            ],
            maxs: [
                Math.max(colors[0][0], colors[1][0]),
                Math.max(colors[0][1], colors[1][1]),
                Math.max(colors[0][2], colors[1][2]),
                Math.max(opacities[0], opacities[1])
            ]
        };
        const sh0Bytes = new Uint8Array(count * 4);
        for (let i = 0; i < count; i++) {
            for (let k = 0; k < 3; k++) {
                const span = sh0Meta.maxs[k] - sh0Meta.mins[k] || 1;
                sh0Bytes[i * 4 + k] = Math.round(((colors[i][k] - sh0Meta.mins[k]) / span) * 255);
            }
            const opSpan = sh0Meta.maxs[3] - sh0Meta.mins[3] || 1;
            sh0Bytes[i * 4 + 3] = Math.round(((opacities[i] - sh0Meta.mins[3]) / opSpan) * 255);
        }

        // Encode each texture as a 1-row WebP. Encoder requires a non-zero
        // height; using width=count, height=1 packs all entries on one row.
        const meansLoWebp = codec.encodeLosslessRGBA(meansLo, count, 1);
        const meansHiWebp = codec.encodeLosslessRGBA(meansHi, count, 1);
        const quatsWebp = codec.encodeLosslessRGBA(quatBytes, count, 1);
        const scalesWebp = codec.encodeLosslessRGBA(scaleBytes, count, 1);
        const sh0Webp = codec.encodeLosslessRGBA(sh0Bytes, count, 1);

        const meta = {
            // No `version` field => V1
            means: {
                shape: [count, 3],
                mins: means.mins,
                maxs: means.maxs,
                files: ['means_l.webp', 'means_u.webp']
            },
            scales: {
                shape: [count, 3],
                mins: scaleMeta.mins,
                maxs: scaleMeta.maxs,
                files: ['scales.webp']
            },
            quats: {
                shape: [count, 4],
                files: ['quats.webp']
            },
            sh0: {
                shape: [count, 1, 4],
                mins: sh0Meta.mins,
                maxs: sh0Meta.maxs,
                files: ['sh0.webp']
            }
        };

        const fs = new MemoryReadFileSystem();
        fs.set('meta.json', new TextEncoder().encode(JSON.stringify(meta)));
        fs.set('means_l.webp', meansLoWebp);
        fs.set('means_u.webp', meansHiWebp);
        fs.set('quats.webp', quatsWebp);
        fs.set('scales.webp', scalesWebp);
        fs.set('sh0.webp', sh0Webp);

        return { fs, count, positions, scales, colors, opacities };
    };

    it('should decode V1 meta.json (no version field, mins/maxs lerp)', async () => {
        const { fs, count, positions, scales, colors, opacities } = await buildV1Fixture();

        const dataTable = await readSog(fs, 'meta.json');

        assert.strictEqual(dataTable.numRows, count);
        assert(dataTable.hasColumn('x'));
        assert(dataTable.hasColumn('opacity'));

        const get = name => dataTable.getColumnByName(name).data;
        for (let i = 0; i < count; i++) {
            // Position uses a 16-bit lerp + invLogTransform; tolerance accounts
            // for that quantization round-trip.
            assert(Math.abs(get('x')[i] - positions[i][0]) < 1e-3, `x[${i}]`);
            assert(Math.abs(get('y')[i] - positions[i][1]) < 1e-3, `y[${i}]`);
            assert(Math.abs(get('z')[i] - positions[i][2]) < 1e-3, `z[${i}]`);

            // Scales / colors / opacity use 8-bit lerp; ~1/255 of the span.
            for (let k = 0; k < 3; k++) {
                const sSpan = Math.abs(scales[0][k] - scales[1][k]) + 1e-6;
                assert(Math.abs(get(`scale_${k}`)[i] - scales[i][k]) < sSpan / 200, `scale_${k}[${i}]`);

                const cSpan = Math.abs(colors[0][k] - colors[1][k]) + 1e-6;
                assert(Math.abs(get(`f_dc_${k}`)[i] - colors[i][k]) < cSpan / 200, `f_dc_${k}[${i}]`);
            }
            const oSpan = Math.abs(opacities[0] - opacities[1]) + 1e-6;
            assert(Math.abs(get('opacity')[i] - opacities[i]) < oSpan / 200, `opacity[${i}]`);

            // Quat encoded with mode 0 (w is the max component) and byte 127
            // for x/y/z; byte 127 maps to ~-0.0039 not exactly 0, so the
            // reconstructed w is ~1 and the smallest components are ~-0.003.
            // Engine convention: rot_0 = w, rot_1..3 = x,y,z.
            assert(Math.abs(get('rot_0')[i] - 1) < 5e-3, `rot_0[${i}] = ${get('rot_0')[i]}`);
            assert(Math.abs(get('rot_1')[i]) < 5e-3, `rot_1[${i}]`);
            assert(Math.abs(get('rot_2')[i]) < 5e-3, `rot_2[${i}]`);
            assert(Math.abs(get('rot_3')[i]) < 5e-3, `rot_3[${i}]`);
        }
    });
});

describe('SPLAT Format (Input Only)', () => {
    it('should read .splat file', async () => {
        const splatData = await fsReadFile(join(fixturesDir, 'minimal.splat'));
        const source = new BufferReadSource(splatData);
        const pool = createChunkDataPool();
        const dataTable = await materializeToDataTable(await readSplat(source, pool), pool);

        assert.strictEqual(dataTable.numRows, 4);
        assert.strictEqual(dataTable.numColumns, 14);

        // Verify required columns exist
        const requiredColumns = [
            'x', 'y', 'z',
            'scale_0', 'scale_1', 'scale_2',
            'f_dc_0', 'f_dc_1', 'f_dc_2',
            'opacity',
            'rot_0', 'rot_1', 'rot_2', 'rot_3'
        ];
        for (const col of requiredColumns) {
            assert(dataTable.hasColumn(col), `Missing column: ${col}`);
        }

        // Verify no NaN or Inf values
        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
            // Allow opacity to have Inf (for fully transparent/opaque)
            if (name !== 'opacity') {
                assert.strictEqual(stats.infCount, 0, `${name} has Inf values`);
            }
        }
    });

    it('gathers a shuffled subset identically to the eager decode', async () => {
        const splatData = await fsReadFile(join(fixturesDir, 'minimal.splat'));
        const eager = await decodeSplatToDataTable(new BufferReadSource(splatData));

        const pool = createChunkDataPool();
        const src = await readSplat(new BufferReadSource(splatData), pool);
        // shuffled, with a repeat — sorted source order coalesces a multi-record run.
        const order = Uint32Array.from([3, 0, 2, 1, 0]);
        const count = order.length;
        const acq = {};
        for (const layer of ['position', 'geometric', 'color']) {
            acq[layer] = pool.acquire(layer, src.meta.layouts[layer], count);
        }
        await src.read({ indices: order, indexOffset: 0, count, position: acq.position, geometric: acq.geometric, color: acq.color });

        const px = acq.position.field('position');
        const op = acq.geometric.field('opacity');
        const dc = acq.color.field('dc');
        const x = eager.getColumnByName('x').data;
        const opF = eager.getColumnByName('opacity').data;
        const dc0 = eager.getColumnByName('f_dc_0').data;
        for (let j = 0; j < count; j++) {
            const e = order[j];
            assert.strictEqual(px[j * 3], x[e], `x out-row ${j}`);
            assert.ok(Math.abs(op[j] - 1 / (1 + Math.exp(-opF[e]))) < 1e-6, `opacity out-row ${j}`); // true opacity
            assert.strictEqual(dc[j * 3], dc0[e], `f_dc_0 out-row ${j}`);
        }
        for (const layer of ['position', 'geometric', 'color']) acq[layer].release();
        await src.close();
    });

    it('lazy chunked read matches the eager decode byte-for-byte (multi-chunk)', async () => {
        const splatData = await fsReadFile(join(fixturesDir, 'minimal.splat'));
        const pool = createChunkDataPool({ chunkSize: 2 }); // 4 splats -> 2 chunks (+ short last)
        const lazy = await materializeToDataTable(await readSplat(new BufferReadSource(splatData), pool), pool);
        const eager = await decodeSplatToDataTable(new BufferReadSource(splatData));

        assert.strictEqual(lazy.numRows, eager.numRows);
        assert.deepStrictEqual([...lazy.columnNames].sort(), [...eager.columnNames].sort());
        for (const name of eager.columnNames) {
            const a = lazy.getColumnByName(name).data;
            const b = eager.getColumnByName(name).data;
            for (let i = 0; i < eager.numRows; i++) {
                assertColumnValue(name, a[i], b[i], `column '${name}' row ${i}`);
            }
        }
    });
});

describe('SPLAT Format (Output)', () => {
    it('normalizes rotations before quantizing them', async () => {
        // the same rotation stored at unit length and scaled by 2
        const rots = [[0.8, 0.6, 0, 0], [1.6, 1.2, 0, 0], [-0.4, 0, -0.3, 0]];
        const n = rots.length;
        const col = (name, values) => new Column(name, new Float32Array(values));
        const zeros = new Array(n).fill(0);
        const dt = new DataTable([
            col('x', zeros), col('y', zeros), col('z', zeros),
            col('scale_0', zeros), col('scale_1', zeros), col('scale_2', zeros),
            col('f_dc_0', zeros), col('f_dc_1', zeros), col('f_dc_2', zeros),
            col('opacity', zeros),
            ...[0, 1, 2, 3].map(j => col(`rot_${j}`, rots.map(r => r[j])))
        ]);
        dt.transform = Transform.PLY.clone();

        const pool = createChunkDataPool();
        const writeFs = new MemoryFileSystem();
        await writeSplatStreaming(dataTableToChunkSource(dt, pool.chunkSize), pool, { filename: 'out.splat' }, writeFs);
        const bytes = writeFs.results.get('out.splat');
        assert.strictEqual(bytes.byteLength, n * 32);

        const quat = i => [...bytes.subarray(i * 32 + 28, i * 32 + 32)];
        assert.deepStrictEqual(quat(0), [230, 204, 128, 128]);
        assert.deepStrictEqual(quat(1), quat(0), 'a non-unit quaternion must encode like its unit equivalent');
        assert.deepStrictEqual(quat(2), [25, 128, 51, 128]);
    });
});

describe('KSPLAT Format (Input Only)', () => {
    it('should read .ksplat file (compression mode 0)', async () => {
        const ksplatData = await fsReadFile(join(fixturesDir, 'minimal.ksplat'));
        const source = new BufferReadSource(ksplatData);
        const dataTable = await readKsplat(source);

        assert.strictEqual(dataTable.numRows, 4);

        // Verify required columns exist
        const requiredColumns = [
            'x', 'y', 'z',
            'scale_0', 'scale_1', 'scale_2',
            'f_dc_0', 'f_dc_1', 'f_dc_2',
            'opacity',
            'rot_0', 'rot_1', 'rot_2', 'rot_3'
        ];
        for (const col of requiredColumns) {
            assert(dataTable.hasColumn(col), `Missing column: ${col}`);
        }

        // Verify no NaN values
        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
        }
    });
});

describe('SPZ Format (Input Only)', () => {
    it('readRows gathers arbitrary rows identically to a full read (v4 + SH)', async () => {
        const spzData = await createSpzFixture({ version: 4, shDegree: 2 });
        const full = await readSpzTable(new BufferReadSource(spzData));
        const n = full.numRows;
        assert.ok(n >= 2, 'fixture needs at least 2 rows');

        const pool = createChunkDataPool();
        const src = await readSpz(new BufferReadSource(spzData), pool);

        // shuffled subset spanning the scene
        const order = Uint32Array.from(n > 2 ? [n - 1, 0, (n / 2) | 0] : [n - 1, 0]);
        const count = order.length;
        const acq = {};
        for (const layer of ['position', 'geometric', 'color']) {
            acq[layer] = pool.acquire(layer, src.meta.layouts[layer], count);
        }
        await src.read({ indices: order, indexOffset: 0, count, position: acq.position, geometric: acq.geometric, color: acq.color });

        // readRows shares the per-gaussian decode with read(), so gathered row j
        // must exactly equal the full-decode row order[j].
        const px = acq.position.field('position'); // count×3
        const op = acq.geometric.field('opacity'); // count
        const dc = acq.color.field('dc');           // count×3
        const x = full.getColumnByName('x').data;
        const opF = full.getColumnByName('opacity').data;
        const dc0 = full.getColumnByName('f_dc_0').data;
        for (let j = 0; j < count; j++) {
            const e = order[j];
            assert.strictEqual(px[j * 3], x[e], `x out-row ${j}`);
            assert.ok(Math.abs(op[j] - 1 / (1 + Math.exp(-opF[e]))) < 1e-6, `opacity out-row ${j}`); // true opacity
            assert.strictEqual(dc[j * 3], dc0[e], `f_dc_0 out-row ${j}`);
        }
        for (const layer of ['position', 'geometric', 'color']) acq[layer].release();
        await src.close();
    });

    it('should read .spz v2 fixture file', async () => {
        const spzData = await fsReadFile(join(fixturesDir, 'minimal-v2.spz'));
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);

        assert.strictEqual(dataTable.numRows, 4);

        // Verify required columns exist
        const requiredColumns = [
            'x', 'y', 'z',
            'scale_0', 'scale_1', 'scale_2',
            'f_dc_0', 'f_dc_1', 'f_dc_2',
            'opacity',
            'rot_0', 'rot_1', 'rot_2', 'rot_3'
        ];
        for (const col of requiredColumns) {
            assert(dataTable.hasColumn(col), `Missing column: ${col}`);
        }

        // Verify no NaN values
        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
        }
    });

    it('should read .spz v4 fixture file', async () => {
        const spzData = await fsReadFile(join(fixturesDir, 'minimal-v4.spz'));
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);

        assert.strictEqual(dataTable.numRows, 4);

        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
        }

        const scale0 = dataTable.getColumnByName('scale_0').data;
        const opacity = dataTable.getColumnByName('opacity').data;
        const color0 = dataTable.getColumnByName('f_dc_0').data;
        const color1 = dataTable.getColumnByName('f_dc_1').data;
        const color2 = dataTable.getColumnByName('f_dc_2').data;

        assert(Math.abs(scale0[0] - Math.log(0.1)) < 0.05);
        assert(Math.abs(opacity[0] - logit(0.9)) < 0.08);
        assert(Math.abs(color0[0] - ((1 / 3 - 0.5) / SH_C0)) < 0.04);
        assert(Math.abs(color1[0] - ((1 / 3 - 0.5) / SH_C0)) < 0.04);
        assert(Math.abs(color2[0]) < 0.04);
    });

    it('should read .spz v4 data from a non-zero byteOffset view', async () => {
        const spzData = await fsReadFile(join(fixturesDir, 'minimal-v4.spz'));
        const wrapped = new Uint8Array(spzData.length + 17);
        wrapped.set(spzData, 17);
        const source = new BufferReadSource(wrapped.subarray(17));
        const dataTable = await readSpzTable(source);

        assert.strictEqual(dataTable.numRows, 4);
    });

    it('should read .spz v3 fixture file', async () => {
        const spzData = await fsReadFile(join(fixturesDir, 'minimal-v3.spz'));
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);

        assert.strictEqual(dataTable.numRows, 4);

        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
        }
    });

    it('should read .spz v3 file with correct quaternion decoding', async () => {
        const spzData = await createSpzFixture({ version: 3 });
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);

        assert.strictEqual(dataTable.numRows, 2);

        const requiredColumns = [
            'x', 'y', 'z',
            'scale_0', 'scale_1', 'scale_2',
            'f_dc_0', 'f_dc_1', 'f_dc_2',
            'opacity',
            'rot_0', 'rot_1', 'rot_2', 'rot_3'
        ];
        for (const col of requiredColumns) {
            assert(dataTable.hasColumn(col), `Missing column: ${col}`);
        }

        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
        }

        const rot0 = dataTable.getColumnByName('rot_0').data;
        const rot1 = dataTable.getColumnByName('rot_1').data;
        const rot2 = dataTable.getColumnByName('rot_2').data;
        const rot3 = dataTable.getColumnByName('rot_3').data;

        assert(Math.abs(rot0[0] - 1.0) < 1e-6);
        assert(Math.abs(rot1[0]) < 1e-6);
        assert(Math.abs(rot2[0]) < 1e-6);
        assert(Math.abs(rot3[0]) < 1e-6);

        assert(Math.abs(Math.abs(rot0[1]) - Math.cos(Math.PI / 4)) < 0.01);
        assert(Math.abs(rot1[1]) < 0.01);
        assert(Math.abs(rot2[1]) < 0.01);
        assert(Math.abs(Math.abs(rot3[1]) - Math.sin(Math.PI / 4)) < 0.01);
    });

    it('should read .spz v4 file with shDegree=0', async () => {
        const spzData = await createSpzFixture({ version: 4, shDegree: 0 });
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);

        assert.strictEqual(dataTable.numRows, 2);

        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
        }

        const rot0 = dataTable.getColumnByName('rot_0').data;
        const rot1 = dataTable.getColumnByName('rot_1').data;
        const rot2 = dataTable.getColumnByName('rot_2').data;
        const rot3 = dataTable.getColumnByName('rot_3').data;

        assert(Math.abs(rot0[0] - 1.0) < 1e-6);
        assert(Math.abs(rot1[0]) < 1e-6);
        assert(Math.abs(rot2[0]) < 1e-6);
        assert(Math.abs(rot3[0]) < 1e-6);

        assert(Math.abs(Math.abs(rot0[1]) - Math.cos(Math.PI / 4)) < 0.01);
        assert(Math.abs(rot1[1]) < 0.01);
        assert(Math.abs(rot2[1]) < 0.01);
        assert(Math.abs(Math.abs(rot3[1]) - Math.sin(Math.PI / 4)) < 0.01);
    });

    it('reads .spz v4 files with shDegree=4 as 4 SH bands', async () => {
        const spzData = await createSpzFixture({ version: 4, shDegree: 4 });
        const dataTable = await readSpzTable(new BufferReadSource(spzData));

        assert.strictEqual(dataTable.numRows, 2);
        assert.ok(dataTable.getColumnByName('f_rest_71'), 'has all 72 f_rest columns');
        assert.ok(!dataTable.getColumnByName('f_rest_72'));
    });

    it('should return an empty table for v4 files with mismatched stream count', async () => {
        const spzData = await createSpzFixture({ version: 4, shDegree: 0 });
        spzData[15] = 4;
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);
        assert.strictEqual(dataTable.numRows, 0);
    });

    it('should return an empty table for v4 files with TOC past end of file', async () => {
        const spzData = await createSpzFixture({ version: 4, shDegree: 0 });
        const view = new DataView(spzData.buffer, spzData.byteOffset, spzData.byteLength);
        view.setUint32(16, spzData.length + 100, true);
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);
        assert.strictEqual(dataTable.numRows, 0);
    });

    it('should read .spz v4 file with header extensions', async () => {
        const spzData = await createSpzFixture({
            version: 4,
            shDegree: 0,
            extensionBytes: new Uint8Array([
                0x02, 0x00, 0xBE, 0xAD,
                0x04, 0x00, 0x00, 0x00,
                0xDE, 0xAD, 0xFA, 0xCE
            ])
        });
        const source = new BufferReadSource(spzData);
        const dataTable = await readSpzTable(source);

        assert.strictEqual(dataTable.numRows, 2);

        const summary = await computeStatsView(dataTable);
        for (const [name, stats] of Object.entries(summary.columns)) {
            assert.strictEqual(stats.nanCount, 0, `${name} has NaN values`);
        }
    });
});

describe('SPZ Format (Output)', () => {
    let testData;

    before(() => {
        testData = createMinimalTestData();
        testData.transform = Transform.PLY.clone();
    });

    it('should write .spz and read it back', async () => {
        const writeFs = new MemoryFileSystem();
        await writeSpz({
            filename: 'test.spz',
            dataTable: testData
        }, writeFs);

        const writtenSpz = writeFs.results.get('test.spz');
        assert(writtenSpz, 'SPZ file should be written');
        assert(writtenSpz.length > 0, 'SPZ file should not be empty');

        const header = new DataView(writtenSpz.buffer, writtenSpz.byteOffset, 16);
        assert.strictEqual(header.getUint32(0, true), 0x5053474E);
        assert.strictEqual(header.getUint32(4, true), 4);

        const source = new BufferReadSource(writtenSpz);
        const readBack = await readSpzTable(source);

        assert.strictEqual(readBack.numRows, testData.numRows);
        assert.strictEqual(readBack.transform.equals(Transform.PLY), true);

        const actualSummary = await computeStatsView(readBack);
        const expectedSummary = await computeStatsView(testData);
        compareSummaries(actualSummary, expectedSummary, {
            tolerance: 0.25,
            allowExtraColumns: true
        });
    });

    it('should write legacy SPZ3 when requested', async () => {
        const writeFs = new MemoryFileSystem();
        await writeSpz({
            filename: 'test-v3.spz',
            dataTable: testData,
            version: 3
        }, writeFs);

        const writtenSpz = writeFs.results.get('test-v3.spz');
        assert(writtenSpz, 'SPZ file should be written');
        assert.strictEqual(writtenSpz[0], 0x1f);
        assert.strictEqual(writtenSpz[1], 0x8b);

        const readBack = await readSpzTable(new BufferReadSource(writtenSpz));
        assert.strictEqual(readBack.numRows, testData.numRows);
        assert.strictEqual(readBack.transform.equals(Transform.PLY), true);
    });

    // Write the test scene with its first gaussians moved to `coords` ([x, y, z] each).
    const writeWithPositions = async (coords, version = 4) => {
        const dataTable = testData.clone();
        coords.forEach((coord, row) => {
            ['x', 'y', 'z'].forEach((name, axis) => {
                dataTable.getColumnByName(name).data[row] = coord[axis];
            });
        });
        const writeFs = new MemoryFileSystem();
        await writeSpz({ filename: 'far.spz', dataTable, version }, writeFs);
        return { dataTable, bytes: writeFs.results.get('far.spz') };
    };

    for (const version of [3, 4]) {
        for (const [coords, fractionalBits] of [
            [[[2047.5, -2047.5, 0.25]], 12],
            [[[2048, 0, 0]], 11],
            [[[5000.25, -9000.5, 12.125], [4999.5, -8999.25, -3]], 9],
            [[[-451234.5, 3.25, 5411234]], 0]
        ]) {
            it(`stores coordinates up to ${Math.max(...coords.flat().map(Math.abs))} in SPZ${version}`, async () => {
                const { dataTable, bytes } = await writeWithPositions(coords, version);

                // both this reader and the reference decoder must put every gaussian back
                const spz = await getSpzModule();
                const cloud = await spz.loadSpzFromBuffer(bytes.slice(), { to: spz.CoordinateSystem.UNSPECIFIED });
                const decoded = [await readSpzTable(new BufferReadSource(bytes)), gaussianCloudToDataTable(cloud)];
                for (const table of decoded) {
                    for (const name of ['x', 'y', 'z']) {
                        const expected = dataTable.getColumnByName(name).data;
                        const actual = table.getColumnByName(name).data;
                        for (let i = 0; i < dataTable.numRows; i++) {
                            const error = Math.abs(actual[i] - expected[i]);
                            assert.ok(
                                error <= 0.5 * 2 ** -fractionalBits,
                                `${name}[${i}]: wrote ${expected[i]}, read ${actual[i]}`
                            );
                        }
                    }
                }
            });
        }
    }

    it('keeps the full 12 fractional bits in SPZ when every coordinate fits', async () => {
        const { bytes } = await writeWithPositions([[2047.5, -2047.5, 0.25]]);
        assert.strictEqual(bytes[13], 12);
    });

    it('rejects coordinates that SPZ cannot store', async () => {
        await assert.rejects(writeWithPositions([[1e7, 0, 0]]), /spz cannot store coordinates past ±8388607/);
    });
});

describe('SPZ pure-JS decoder vs @adobe/spz (raw decode)', () => {
    // The migration rests on this: decode each .spz with the pure-JS reader and
    // with the WASM at `to: UNSPECIFIED` (raw — the convention both reader and
    // writer now share) and confirm they agree column-for-column.
    const assertTablesClose = (a, b, tol) => {
        assert.strictEqual(a.numRows, b.numRows, 'row count');
        assert.deepStrictEqual([...a.columnNames].sort(), [...b.columnNames].sort(), 'columns');
        for (const name of a.columnNames) {
            const x = a.getColumnByName(name).data;
            const y = b.getColumnByName(name).data;
            for (let i = 0; i < a.numRows; i++) {
                assert.ok(Math.abs(x[i] - y[i]) <= tol + tol * Math.abs(y[i]), `column '${name}' row ${i}: ${x[i]} vs ${y[i]}`);
            }
        }
    };

    const wasmRawDecode = async (bytes) => {
        const spz = await getSpzModule();
        const buf = (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) ? bytes : bytes.slice();
        const cloud = await spz.loadSpzFromBuffer(buf, { to: spz.CoordinateSystem.UNSPECIFIED });
        return gaussianCloudToDataTable(cloud);
    };

    for (const name of ['minimal-v2.spz', 'minimal-v3.spz', 'minimal-v4.spz']) {
        it(`matches the WASM raw decode: ${name}`, async () => {
            const bytes = new Uint8Array(await fsReadFile(join(fixturesDir, name)));
            const mine = await readSpzTable(new BufferReadSource(bytes));
            assertTablesClose(mine, await wasmRawDecode(bytes), 1e-4);
        });
    }

    it('matches the WASM raw decode for a v4 degree-3 SH fixture', async () => {
        const bytes = await createSpzFixture({ version: 4, shDegree: 3 });
        const mine = await readSpzTable(new BufferReadSource(bytes));
        assertTablesClose(mine, await wasmRawDecode(bytes), 1e-4);
    });
});

describe('CSV Format', () => {
    let testData;

    before(() => {
        testData = createMinimalTestData();
    });

    it('should write valid CSV with header and data rows', async () => {
        const writeFs = new MemoryFileSystem();
        await writeCsv({
            filename: 'test.csv',
            dataTable: testData
        }, writeFs);

        const csvData = writeFs.results.get('test.csv');
        assert(csvData, 'CSV file should be written');

        const csvText = new TextDecoder().decode(csvData);
        const lines = csvText.trim().split('\n');

        // Should have header + data rows
        assert.strictEqual(lines.length, testData.numRows + 1);

        // Check header
        const header = lines[0].split(',');
        assert.deepStrictEqual(header, testData.columnNames);

        // Check first data row has correct number of values
        const firstRow = lines[1].split(',');
        assert.strictEqual(firstRow.length, testData.numColumns);

        // Verify values are valid numbers
        for (const value of firstRow) {
            const num = parseFloat(value);
            assert(!Number.isNaN(num), `Invalid number in CSV: ${value}`);
        }
    });

    it('should preserve an export through import and export', async () => {
        const firstWriteFs = new MemoryFileSystem();
        await writeCsv({ filename: 'first.csv', dataTable: testData }, firstWriteFs);
        const firstCsv = firstWriteFs.results.get('first.csv');
        assert(firstCsv, 'First CSV file should be written');

        const imported = await readCsv(new BufferReadSource(firstCsv));
        assert.strictEqual(imported.transform.equals(Transform.PLY), true);
        compareDataTables(imported, convertToSpace(testData, Transform.PLY), 0);

        const secondWriteFs = new MemoryFileSystem();
        await writeCsv({ filename: 'second.csv', dataTable: imported }, secondWriteFs);
        const secondCsv = secondWriteFs.results.get('second.csv');
        assert(secondCsv, 'Second CSV file should be written');
        assert.deepStrictEqual(secondCsv, firstCsv);
    });

    it('should import CSV through the high-level file reader', async () => {
        const writeFs = new MemoryFileSystem();
        await writeCsv({ filename: 'test.csv', dataTable: testData }, writeFs);
        const csv = writeFs.results.get('test.csv');
        assert(csv);

        const readFs = new MemoryReadFileSystem();
        readFs.set('test.csv', csv);
        assert.strictEqual(getInputFormat('test.csv'), 'csv');

        const [source] = await readFile({
            filename: 'test.csv',
            inputFormat: getInputFormat('test.csv'),
            fileSystem: readFs
        });
        try {
            const pool = createChunkDataPool();
            const imported = await materializeToDataTable(source, pool);
            const expectedSource = dataTableToChunkSource(convertToSpace(testData, Transform.PLY));
            try {
                const expected = await materializeToDataTable(expectedSource, pool);
                assert.strictEqual(imported.transform.equals(Transform.PLY), true);
                compareDataTables(imported, expected, 0);
            } finally {
                await expectedSource.close();
            }
        } finally {
            await source.close();
        }
    });

    it('should keep the pending transform through writeSource and readFile', async () => {
        // A PLY-space source (pending Transform.PLY) plus a translation, as the
        // CLI produces for `in.ply -t 10,0,0 out.csv`.
        const original = testData.clone();
        original.transform = new Transform(new Vec3(10, 0, 0)).mul(Transform.PLY);

        const pool = createChunkDataPool();
        const writeFs = new MemoryFileSystem();
        const originalSource = dataTableToChunkSource(original);
        try {
            await writeSource({ filename: 'scene.csv', outputFormat: 'csv', source: originalSource, pool, options: {} }, writeFs);
        } finally {
            await originalSource.close();
        }

        const readFs = new MemoryReadFileSystem();
        readFs.set('scene.csv', writeFs.results.get('scene.csv'));
        const [source] = await readFile({ filename: 'scene.csv', inputFormat: 'csv', fileSystem: readFs });
        try {
            const imported = await materializeToDataTable(source, pool);
            const expectedSource = dataTableToChunkSource(original);
            try {
                const expected = await materializeToDataTable(expectedSource, pool);
                compareDataTables(
                    convertToSpace(imported, Transform.IDENTITY),
                    convertToSpace(expected, Transform.IDENTITY),
                    1e-5
                );
            } finally {
                await expectedSource.close();
            }
        } finally {
            await source.close();
        }
    });

    it('should parse rows split across arbitrary read boundaries', async () => {
        const bytes = new TextEncoder().encode('a,é\r\n1,2\r\n3,4\r\n\r\n');
        // Deliver one byte per pull so CRLF pairs and the two-byte 'é' straddle reads.
        const trickleSource = {
            size: bytes.length,
            seekable: false,
            read() {
                let offset = 0;
                return {
                    async pull(target) {
                        if (offset >= bytes.length) return 0;
                        target[0] = bytes[offset++];
                        return 1;
                    },
                    close() {}
                };
            },
            close() {}
        };

        const imported = await readCsv(trickleSource);
        assert.deepStrictEqual(imported.columnNames, ['a', 'é']);
        assert.deepStrictEqual(Array.from(imported.getColumnByName('a').data), [1, 3]);
        assert.deepStrictEqual(Array.from(imported.getColumnByName('é').data), [2, 4]);
    });

    it('should grow past the initial row capacity', async () => {
        const rows = 5000;
        let text = 'v\n';
        for (let i = 0; i < rows; i++) text += `${i}\n`;
        const imported = await readCsv(new BufferReadSource(new TextEncoder().encode(text)));
        const values = imported.getColumnByName('v').data;
        assert.strictEqual(values.length, rows);
        assert.strictEqual(values[0], 0);
        assert.strictEqual(values[rows - 1], rows - 1);
    });

    it('should accept opacity_linear in place of opacity', async () => {
        const csv = 'rot_0,rot_1,rot_2,rot_3,scale_0,scale_1,scale_2,opacity_linear\n1,0,0,0,0,0,0,1.5\n';
        const imported = await readCsv(new BufferReadSource(new TextEncoder().encode(csv)));
        assert.strictEqual(imported.getColumnByName('opacity_linear').data[0], 1.5);
    });

    it('should accept every non-finite value emitted by the exporter', async () => {
        const data = new TextEncoder().encode('value\nNaN\nInfinity\n-Infinity\n');
        const imported = await readCsv(new BufferReadSource(data));
        const values = imported.getColumnByName('value').data;

        assert(Number.isNaN(values[0]));
        assert.strictEqual(values[1], Infinity);
        assert.strictEqual(values[2], -Infinity);
    });

    it('should report clear errors for invalid CSV', async () => {
        const invalidCases = [
            ['', /readCsv: invalid CSV: missing header/],
            ['x,,z\n1,2,3\n', /line 1, column 2: empty column name/],
            ['x,y,x\n1,2,3\n', /line 1: duplicate column name 'x'/],
            ['a,b\n1\n', /line 2: expected 2 values, got 1/],
            ['a,b\n1,\n', /line 2, column 'b': empty value/],
            ['a,b\n1,2oops\n', /line 2, column 'b': invalid number '2oops'/],
            ['\na,b\n1,2\n', /missing header/],
            ['a,b\n1,2\n\n3,4\n', /line 3: empty line/],
            [new Uint8Array([0x61, 0x0a, 0xff, 0x0a]), /file is not valid UTF-8/],
            ['x,y\n1,2\n', /line 1: incomplete position columns, missing z/],
            [
                'x,y,z,opacity\n1,2,3,0.5\n',
                /line 1: incomplete rotation\/scale\/opacity columns, missing rot_0, rot_1, rot_2, rot_3, scale_0, scale_1, scale_2$/
            ],
            [
                'rot_0,rot_1,rot_2,scale_0,scale_1,scale_2,opacity\n1,0,0,0,0,0,0\n',
                /line 1: incomplete rotation\/scale\/opacity columns, missing rot_3$/
            ],
            ['f_dc_0,f_dc_1\n0,0\n', /line 1: incomplete color columns, missing f_dc_2/],
            ['x,y,z,f_rest_0\n0,0,0,0\n', /line 1: f_rest_\* columns require f_dc_0, f_dc_1, f_dc_2/],
            [
                `f_dc_0,f_dc_1,f_dc_2,${[0, 1, 2, 3, 5, 6, 7, 8].map((i) => `f_rest_${i}`).join(',')}\n`,
                /line 1: incomplete f_rest columns, missing f_rest_4$/
            ],
            ['f_dc_0,f_dc_1,f_dc_2,f_rest_0\n0,0,0,0\n', /line 1: expected 9, 24, 45, 72 f_rest_\* columns, got 1/],
            // A huge index must fail on the count check, not scan a billion names for gaps.
            ['f_dc_0,f_dc_1,f_dc_2,f_rest_999999999\n0,0,0,0\n', /expected 9, 24, 45, 72 f_rest_\* columns, got 1000000000/]
        ];

        for (const [csv, expected] of invalidCases) {
            const bytes = typeof csv === 'string' ? new TextEncoder().encode(csv) : csv;
            await assert.rejects(readCsv(new BufferReadSource(bytes)), expected);
        }
    });
});

describe('MJS Generator Format (Input Only)', () => {
    it('should read generator script and produce DataTable', async () => {
        // Test the generator directly (can't easily test dynamic import in test)
        const { Generator } = await import('./fixtures/generator.mjs');

        const generator = Generator.create([
            { name: 'width', value: '4' },
            { name: 'height', value: '4' }
        ]);

        assert.strictEqual(generator.count, 16);
        assert.strictEqual(generator.columnNames.length, 14);

        // Create DataTable from generator
        const columns = generator.columnNames.map(name => new Column(name, new Float32Array(generator.count)));
        const row = {};
        for (let i = 0; i < generator.count; i++) {
            generator.getRow(i, row);
            for (const col of columns) {
                col.data[i] = row[col.name];
            }
        }
        const dataTable = new DataTable(columns);

        assert.strictEqual(dataTable.numRows, 16);

        // Verify summary is reasonable
        const summary = await computeStatsView(dataTable);
        assert.strictEqual(summary.rowCount, 16);

        // Positions should span expected range
        assert(summary.columns.x.min < 0, 'x.min should be negative');
        assert(summary.columns.x.max > 0, 'x.max should be positive');
    });
});
