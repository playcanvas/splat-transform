/**
 * The SOG writer (`writeSogSource`, ChunkSource input) and its DataTable adapter
 * (`writeSog`, which wraps the table via the migration shim).
 *
 *  - SH0: the two read paths agree byte-for-byte — decode -> writeSog (DataTable
 *    shim) vs readPly -> writeSogSource (native) — proving the deterministic
 *    machinery (single-pass gather, Morton order, encoding, texel layout, meta).
 *  - SH3: round-trips within tolerance — k-means clustering is non-deterministic
 *    across runs (random init), so the SH path is validated by decode + epsilon,
 *    the same way the existing SOG goldens are.
 */

import assert from 'node:assert';
import { dirname, join } from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import { compareSummaries, computeStatsView } from './helpers/summary-compare.mjs';
import { createTestDataTable, encodePlyBinary } from './helpers/test-utils.mjs';
import { dataTableToChunkSource } from '../src/lib/compat/data-table.js';
import { readFile as readRawFile } from '../src/lib/io/read/index.js';
import {
    Transform, readSog,
    MemoryFileSystem, MemoryReadFileSystem, ZipReadFileSystem, WebPCodec, writeSource
} from '../src/lib/index.js';
import { materializeToDataTable } from '../src/lib/compat/data-table.js';
import { permuteSource } from '../src/lib/ops/index.js';
import { decodePlyToDataTable, readPly } from '../src/lib/readers/read-ply.js';
import { readSogSource } from '../src/lib/readers/read-sog.js';
import { createChunkDataPool } from '../src/lib/chunk/index.js';
import { writeCompressedPly } from '../src/lib/writers/write-compressed-ply.js';
import { shPaletteWeights, writeSog, writeSogSource } from '../src/lib/writers/write-sog.js';

const sourceFromBytes = (bytes) => {
    const rfs = new MemoryReadFileSystem();
    rfs.set('in.ply', bytes);
    return rfs.createSource('in.ply');
};

const assertFilesEqual = (legacyFs, nativeFs) => {
    const lk = [...legacyFs.results.keys()].sort();
    assert.deepStrictEqual([...nativeFs.results.keys()].sort(), lk, 'same set of output files');
    for (const k of lk) {
        const lv = legacyFs.results.get(k);
        const nv = nativeFs.results.get(k);
        assert.ok(
            Buffer.compare(
                Buffer.from(lv.buffer, lv.byteOffset, lv.byteLength),
                Buffer.from(nv.buffer, nv.byteOffset, nv.byteLength)
            ) === 0,
            `bytes differ for ${k}`
        );
    }
};

const __dirname = dirname(fileURLToPath(import.meta.url));
WebPCodec.wasmUrl = join(__dirname, '..', 'lib', 'webp.wasm');

describe('writeSogSource: native SOG from a ChunkSource', () => {

    it('end-to-end: readPly -> writeSogSource == decode -> writeSog (SH0)', async () => {
        const dt = createTestDataTable(300);
        const plyBytes = encodePlyBinary(dt);

        const legacyDt = await decodePlyToDataTable(await sourceFromBytes(plyBytes));
        const legacyFs = new MemoryFileSystem();
        await writeSog({ filename: 'out.sog', dataTable: legacyDt, bundle: false, iterations: 5, logging: 'silent' }, legacyFs);

        const pool = createChunkDataPool();
        const src = await readPly(await sourceFromBytes(plyBytes), pool);
        const nativeFs = new MemoryFileSystem();
        await writeSogSource(src, pool, { filename: 'out.sog', bundle: false, iterations: 5, logging: 'silent' }, nativeFs);

        assertFilesEqual(legacyFs, nativeFs);
    });

    it('reads a small interleaved PLY body once', async () => {
        const plyBytes = encodePlyBinary(createTestDataTable(3000));
        assert.ok(plyBytes.length > 128 * 1024, 'fixture must exceed the header probe');

        const inner = await sourceFromBytes(plyBytes);
        const ranges = [];
        const trackingSource = {
            size: inner.size,
            seekable: inner.seekable,
            read(start = 0, end = inner.size) {
                ranges.push([start, end]);
                return inner.read(start, end);
            },
            close() {
                inner.close();
            }
        };

        const pool = createChunkDataPool();
        const src = await readPly(trackingSource, pool);
        await writeSogSource(src, pool,
            { filename: 'out.sog', bundle: false, iterations: 5, logging: 'silent' },
            new MemoryFileSystem());
        await src.close();

        const bodyReads = ranges.filter(([start]) => start > 0);
        assert.strictEqual(bodyReads.length, 1, `expected one PLY body read, got ${JSON.stringify(bodyReads)}`);
        assert.strictEqual(bodyReads[0][1], plyBytes.length, 'body read must reach end of file');
    });

    it('does not re-read compressed PLY ranges for each SOG layer', async () => {
        const dt = createTestDataTable(300, { includeSH: true, shBands: 3 });
        dt.transform = Transform.PLY.clone();
        const compressedFs = new MemoryFileSystem();
        await writeCompressedPly({ filename: 'in.compressed.ply', dataTable: dt }, compressedFs);
        const plyBytes = compressedFs.results.get('in.compressed.ply');

        const inner = await sourceFromBytes(plyBytes);
        const ranges = [];
        const trackingSource = {
            size: inner.size,
            seekable: inner.seekable,
            read(start = 0, end = inner.size) {
                ranges.push([start, end]);
                return inner.read(start, end);
            },
            close() {
                inner.close();
            }
        };

        const pool = createChunkDataPool();
        const src = await readPly(trackingSource, pool);
        await writeSogSource(src, pool,
            { filename: 'out.sog', bundle: false, iterations: 5, logging: 'silent' },
            new MemoryFileSystem());
        await src.close();

        const bodyReads = ranges.filter(([start]) => start > 0);
        assert.strictEqual(bodyReads.length, 3, `expected bounds, vertex and SH reads, got ${JSON.stringify(bodyReads)}`);
        assert.strictEqual(new Set(bodyReads.map(range => range.join(':'))).size, bodyReads.length,
            `compressed PLY ranges must not be repeated: ${JSON.stringify(bodyReads)}`);
    });

    it('SH3 round-trips within tolerance (k-means is non-deterministic)', async () => {
        const dt = createTestDataTable(5000, { includeSH: true, shBands: 3 });
        dt.transform = Transform.PLY.clone();
        const expected = await computeStatsView(dt);

        const pool = createChunkDataPool();
        const fs = new MemoryFileSystem();
        await writeSogSource(dataTableToChunkSource(dt, pool.chunkSize), pool,
            { filename: 'out.sog', bundle: true, iterations: 5, logging: 'silent' }, fs);

        const rfs = new MemoryReadFileSystem();
        rfs.set('out.sog', fs.results.get('out.sog'));
        const zip = new ZipReadFileSystem(await rfs.createSource('out.sog'));
        const decoded = await readSog(zip, 'meta.json');

        assert.strictEqual(decoded.numRows, dt.numRows);
        compareSummaries(await computeStatsView(decoded), expected, { tolerance: 0.5, allowExtraColumns: true });
    });

    it('multi-band SH processing (e.g. -H 2) completes without hanging', async () => {
        const dt = createTestDataTable(1000, { includeSH: true, shBands: 2 });
        dt.transform = Transform.PLY.clone();

        const pool = createChunkDataPool();
        const fs = new MemoryFileSystem();
        await writeSogSource(dataTableToChunkSource(dt, pool.chunkSize), pool,
            { filename: 'out-h2.sog', bundle: false, iterations: 2, logging: 'silent' }, fs);

        assert.ok(fs.results.get('meta.json'), 'successfully wrote SOG with -H 2');
    });

    it('flat splats (scale_2 = -Infinity, a valid filterNaN survivor) produce a finite codebook', async () => {
        // Regression: one -Infinity pooled into the scales quantizer used to
        // NaN-poison all 256 codebook entries (JSON nulls; readers decode
        // log-scale 0 — unit-sized splats).
        const dt = createTestDataTable(300);
        dt.transform = Transform.PLY.clone();
        const s2 = dt.getColumnByName('scale_2').data;
        let numFlat = 0;
        let finiteMin = Infinity;
        for (let i = 0; i < s2.length; i++) {
            if (i % 10 === 0) {
                s2[i] = -Infinity;
                numFlat++;
            }
        }
        for (const name of ['scale_0', 'scale_1', 'scale_2']) {
            for (const v of dt.getColumnByName(name).data) {
                if (isFinite(v) && v < finiteMin) finiteMin = v;
            }
        }

        const pool = createChunkDataPool();
        const fs = new MemoryFileSystem();
        await writeSogSource(dataTableToChunkSource(dt, pool.chunkSize), pool,
            { filename: 'out.sog', bundle: true, iterations: 5, logging: 'silent' }, fs);

        const rfs = new MemoryReadFileSystem();
        rfs.set('out.sog', fs.results.get('out.sog'));
        const zip = new ZipReadFileSystem(await rfs.createSource('out.sog'));
        const meta = JSON.parse(new TextDecoder().decode(await readRawFile(zip, 'meta.json')));
        assert.ok(meta.scales.codebook.every(v => typeof v === 'number' && isFinite(v)),
            'scales codebook must contain only finite numbers');

        // decode: exactly the flat splats come back below the finite range
        const decoded = await readSog(zip, 'meta.json');
        const out = decoded.getColumnByName('scale_2').data;
        let decodedFlat = 0;
        for (const v of out) {
            assert.ok(isFinite(v), `decoded scale ${v} not finite`);
            if (v <= finiteMin - 10) decodedFlat++;
        }
        assert.strictEqual(decodedFlat, numFlat);
    });
});

describe('readSogSource: native chunked SOG read', () => {
    // Write a SOG, then read it two ways from the SAME bytes: a full sequential
    // read() (via materialize) and a random-access readRows() (via permuteSource).
    // Both share the per-gaussian decode, so gathered row j must EXACTLY equal
    // full row order[j] — k-means non-determinism is at write time, not read.
    it('readRows gathers rows identically to a full read (SH3)', async () => {
        const dt = createTestDataTable(300, { includeSH: true, shBands: 3 });
        dt.transform = Transform.PLY.clone();

        const pool = createChunkDataPool();
        const fs = new MemoryFileSystem();
        await writeSogSource(dataTableToChunkSource(dt, pool.chunkSize), pool,
            { filename: 'out.sog', bundle: true, iterations: 5, logging: 'silent' }, fs);

        const rfs = new MemoryReadFileSystem();
        rfs.set('out.sog', fs.results.get('out.sog'));
        const zip = new ZipReadFileSystem(await rfs.createSource('out.sog'));

        const src = await readSogSource(zip, 'meta.json', pool);
        assert.strictEqual(src.meta.shBands, 3);

        const full = await materializeToDataTable(src, pool);           // via read()
        assert.strictEqual(full.numRows, dt.numRows);

        const order = Uint32Array.from([299, 0, 150, 5, 1, 42]);        // shuffled subset
        const gathered = await materializeToDataTable(permuteSource(src, order), pool); // via readRows()
        assert.strictEqual(gathered.numRows, order.length);

        for (const name of full.columnNames) {
            const e = full.getColumnByName(name).data;
            const g = gathered.getColumnByName(name).data;
            for (let j = 0; j < order.length; j++) {
                assert.strictEqual(g[j], e[order[j]], `column '${name}' out-row ${j}`);
            }
        }
        await src.close();
    });
});

describe('writeSogSource: indices ordering contract', () => {
    it('rejects a sub-length indices (must be a full-length ordering, not a subset filter)', async () => {
        const dt = createTestDataTable(200);
        const pool = createChunkDataPool();
        const src = dataTableToChunkSource(dt, pool.chunkSize);
        await assert.rejects(
            writeSogSource(src, pool,
                { filename: 'out.sog', bundle: false, iterations: 5, logging: 'silent', indices: new Uint32Array(100) },
                new MemoryFileSystem()),
            /full-length ordering|must equal the source's gaussian count/
        );
    });

    it('accepts a full-length ordering (a permutation of all rows)', async () => {
        const dt = createTestDataTable(200);
        const pool = createChunkDataPool();
        const src = dataTableToChunkSource(dt, pool.chunkSize);
        const order = new Uint32Array(dt.numRows);
        for (let i = 0; i < order.length; i++) order[i] = order.length - 1 - i; // reverse permutation
        const fs = new MemoryFileSystem();
        await writeSogSource(src, pool,
            { filename: 'out.sog', bundle: true, iterations: 5, logging: 'silent', indices: order }, fs);
        assert.ok(fs.results.get('out.sog'), 'wrote the bundled sog');
    });
});

// deterministic rng for reproducible data
const mulberry32 = (seed) => {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6D2B79F5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
};

describe('writeSogSource: GPU resources', () => {
    // created in before() so registration never blocks; skips when the
    // environment has no usable WebGPU adapter
    let device = null;
    before(async () => {
        try {
            const { createDevice } = await import('../src/cli/node-device.js');
            device = await createDevice();
        } catch {
            device = null;
        }
    });
    after(() => device?.destroy());

    it('releases every Compute it creates on a cached device', async (t) => {
        if (!device) return t.skip('no WebGPU adapter available');

        // SH bands so the palette k-means runs on the GPU
        const dt = createTestDataTable(4096, { includeSH: true, shBands: 3 });
        const pool = createChunkDataPool();
        const src = await readPly(await sourceFromBytes(encodePlyBinary(dt)), pool);
        const computes = device._computes.size;
        await writeSogSource(src, pool,
            { filename: 'out.sog', bundle: false, iterations: 2, logging: 'silent', createDevice: async () => device },
            new MemoryFileSystem());
        await src.close();
        assert.strictEqual(device._computes.size, computes, 'leaked Compute objects on the device');
    });
    // band-1 SH drawn from 32 prototypes plus a little noise: a loose target needs
    // about one entry per prototype, one below the noise needs far more
    const prototypeTable = () => {
        const count = 8192;
        const dt = createTestDataTable(count, { includeSH: true, shBands: 1 });
        const r = mulberry32(5);
        const prototypes = Array.from({ length: 32 }, () => Array.from({ length: 9 }, () => 2 * r() - 1));
        for (let k = 0; k < 9; k++) {
            const col = dt.getColumnByName(`f_rest_${k}`).data;
            for (let i = 0; i < count; i++) col[i] = prototypes[i % 32][k] + 0.01 * (2 * r() - 1);
        }
        return dt;
    };

    it('sizes the SH palette from the colour error target', async (t) => {
        if (!device) return t.skip('no WebGPU adapter available');

        const dt = prototypeTable();
        const paletteFor = async (colorError) => {
            const pool = createChunkDataPool();
            const src = await readPly(await sourceFromBytes(encodePlyBinary(dt)), pool);
            const fs = new MemoryFileSystem();
            await writeSogSource(src, pool,
                { filename: 'meta.json', bundle: false, iterations: 2, logging: 'silent', colorError, createDevice: async () => device },
                fs);
            await src.close();
            return JSON.parse(new TextDecoder().decode(fs.results.get('meta.json'))).shN.count;
        };

        const loose = await paletteFor(3);
        const tight = await paletteFor(0.05);
        assert.ok(loose >= 32 && loose <= 256, `3-level target wrote ${loose} entries`);
        assert.ok(tight > 2 * loose, `0.05-level target wrote ${tight} entries vs ${loose}`);
    });

    it('passes the colour error target to HTML exports', async (t) => {
        if (!device) return t.skip('no WebGPU adapter available');

        const encoded = encodePlyBinary(prototypeTable());
        // palette size of the SOG embedded in (bundled) or written beside (unbundled) the page
        const paletteFor = async (outputFormat, shColorError) => {
            const pool = createChunkDataPool();
            const source = await readPly(await sourceFromBytes(encoded), pool);
            const fs = new MemoryFileSystem();
            await writeSource({
                filename: 'viewer.html', outputFormat, source, pool,
                options: { iterations: 2, shColorError }, createDevice: async () => device
            }, fs);
            await source.close();
            let sog = fs.results.get('viewer.sog');
            if (outputFormat === 'html-bundle') {
                const html = new TextDecoder().decode(fs.results.get('viewer.html'));
                sog = Buffer.from(html.match(/data:application\/octet-stream;base64,([A-Za-z0-9+/=]+)/)[1], 'base64');
            }
            const rfs = new MemoryReadFileSystem();
            rfs.set('scene.sog', new Uint8Array(sog));
            const zipFs = new ZipReadFileSystem(await rfs.createSource('scene.sog'));
            try {
                return JSON.parse(new TextDecoder().decode(await readRawFile(zipFs, 'meta.json'))).shN.count;
            } finally {
                zipFs.close();
            }
        };

        for (const format of ['html', 'html-bundle']) {
            const loose = await paletteFor(format, 3);
            const tight = await paletteFor(format, 0.05);
            assert.ok(tight > 2 * loose, `${format}: 0.05-level target wrote ${tight} entries vs ${loose}`);
        }
    });
});

describe('shPaletteWeights', () => {
    it('keeps the weight of a flat splat', () => {
        // equally opaque splats whose two largest axes have equal area; the third is flat
        // (log scale -Infinity), which must not turn its area into NaN
        const weights = shPaletteWeights(
            new Float32Array([0.5, 0.5, 0.5]),
            new Float32Array([0, 0, 0]),
            new Float32Array([0, -1, 0]),
            new Float32Array([-1, 0, -Infinity])
        );
        assert.deepStrictEqual(Array.from(weights), [1, 1, 1]);
    });
});

describe('writeSogSource: means quantization', () => {
    // the writer's position encoding: log transform, then a 16-bit lerp between the axis min and max
    const logTransform = (v) => Math.sign(v) * Math.log(Math.abs(v) + 1);
    const invLogTransform = (v) => Math.sign(v) * (Math.exp(Math.abs(v)) - 1);

    for (const version of [2, 3]) {
        it(`v${version} stores each position at the nearest 16-bit step`, async () => {
            const n = 2048;
            const dt = createTestDataTable(n);
            dt.transform = Transform.PLY.clone();
            const rand = mulberry32(7 + version);
            const axes = [[-20, 30], [-0.5, 2], [3, 140]];
            axes.forEach(([lo, hi], a) => {
                const col = dt.getColumnByName(['x', 'y', 'z'][a]).data;
                // both ends of the range first, so the quantization range is known
                col[0] = lo;
                col[1] = hi;
                for (let i = 2; i < n; i++) col[i] = lo + rand() * (hi - lo);
                // values just under and just over a step boundary
                const llo = logTransform(col[0]);
                const lhi = logTransform(col[1]);
                for (let i = 2; i < 66; i++) {
                    const q = Math.floor(rand() * 65534) + (i % 2 ? 0.999 : 0.001);
                    col[i] = invLogTransform(llo + (q / 65535) * (lhi - llo));
                }
            });

            // pass the identity order so the writer keeps row order (no Morton sort)
            const indices = new Uint32Array(n);
            for (let i = 0; i < n; i++) indices[i] = i;
            const pool = createChunkDataPool();
            const fs = new MemoryFileSystem();
            await writeSogSource(dataTableToChunkSource(dt, pool.chunkSize), pool,
                { filename: 'out.sog', bundle: true, iterations: 3, logging: 'silent', version, indices }, fs);

            const rfs = new MemoryReadFileSystem();
            rfs.set('out.sog', fs.results.get('out.sog'));
            const decoded = await readSog(new ZipReadFileSystem(await rfs.createSource('out.sog')), 'meta.json');
            assert.strictEqual(decoded.numRows, n);

            for (const name of ['x', 'y', 'z']) {
                const src = dt.getColumnByName(name).data;
                const out = decoded.getColumnByName(name).data;
                const llo = logTransform(src[0]);
                const lhi = logTransform(src[1]);
                const steps = (v) => (65535 * (logTransform(v) - llo)) / (lhi - llo);
                let maxErr = 0;
                let sumErr = 0;
                for (let i = 0; i < n; i++) {
                    const err = steps(out[i]) - steps(src[i]);
                    maxErr = Math.max(maxErr, Math.abs(err));
                    sumErr += err;
                }
                const meanErr = sumErr / n;
                assert.ok(maxErr <= 0.51, `${name}: max error ${maxErr.toFixed(3)} steps, expected at most half a step`);
                assert.ok(Math.abs(meanErr) < 0.05, `${name}: mean error ${meanErr.toFixed(3)} steps, expected about 0`);
            }
        });
    }
});
