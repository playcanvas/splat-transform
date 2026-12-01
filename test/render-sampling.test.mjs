/**
 * Frame sampling and external GPU input.
 *
 * - The sample sets: fixed counts stratify the shutter and keep the lens
 *   balanced; adaptive streams are deterministic and stay in range.
 * - Adaptive frames stop on their error estimate, deterministically.
 * - `GaussianRenderer` reading gaussians in place from caller-owned buffers,
 *   split over several parts, renders byte-identically to the resident tier.
 */

import assert from 'node:assert';
import { after, before, describe, it } from 'node:test';

import {
    adaptiveSample,
    fixedSamples,
    isCheckpoint,
    qualityError,
    samplePlan
} from '../src/lib/render/sampling.js';
import { aperturePoints } from '../src/lib/render/camera.js';
import { histogramP99 } from '../src/lib/gpu/gpu-scene-rasterizer.js';

let device = null;

before(async () => {
    try {
        const { createDevice } = await import('../src/cli/node-device.js');
        device = await createDevice();
    } catch {
        device = null;
    }
});

after(() => {
    device?.destroy?.();
});

describe('sample sets', () => {
    it('fixed counts stratify the shutter and lay balanced lens groups on adjacent instants', () => {
        for (const n of [1, 2, 3, 8, 15, 32, 33]) {
            const samples = fixedSamples(n, true, true);
            assert.strictEqual(samples.length, n);
            const times = samples.map(s => s[0]);
            times.forEach((t, i) => assert.ok(Math.abs(t - (i + 0.5) / n) < 1e-12, `${n}: time ${i}`));
            // every lens point once
            const points = aperturePoints(n);
            const used = new Set(samples.map(([, x, y]) => {
                for (let p = 0; p < n; p++) {
                    if (points[p * 2] === x && points[p * 2 + 1] === y) return p;
                }
                return -1;
            }));
            assert.strictEqual(used.size, n, `${n}: each lens point once`);
            assert.ok(!used.has(-1));
            // consecutive pairs (after an odd count's leading triple, wherever it lands) cancel
            let sx = 0;
            let sy = 0;
            for (const [, x, y] of samples) {
                sx += x;
                sy += y;
            }
            assert.ok(Math.hypot(sx, sy) < 1e-9, `${n}: lens centred`);
        }
    });

    it('a lens-only fixed set is the aperture set in its own order; a shutter-only one ignores the lens', () => {
        const points = aperturePoints(16);
        fixedSamples(16, false, true).forEach(([t, x, y], i) => {
            assert.strictEqual(t, 0.5);
            assert.strictEqual(x, points[i * 2]);
            assert.strictEqual(y, points[i * 2 + 1]);
        });
        for (const [, x, y] of fixedSamples(5, true, false)) {
            assert.strictEqual(x, 0);
            assert.strictEqual(y, 0);
        }
    });

    it('adaptive streams are deterministic, independent and inside the shutter and the disc', () => {
        for (const stream of [0, 1]) {
            for (let k = 0; k < 256; k++) {
                const [t, x, y] = adaptiveSample(stream, k, true, true);
                assert.deepStrictEqual([t, x, y], adaptiveSample(stream, k, true, true));
                assert.ok(t >= 0 && t < 1);
                assert.ok(Math.hypot(x, y) <= 1 + 1e-12);
            }
        }
        assert.notDeepStrictEqual(adaptiveSample(0, 3, true, true), adaptiveSample(1, 3, true, true));
        // each stream's first 2^m instants hit every 1/2^m stratum once
        for (const stream of [0, 1]) {
            const strata = new Set();
            for (let k = 0; k < 64; k++) strata.add(Math.floor(adaptiveSample(stream, k, true, false)[0] * 64));
            assert.strictEqual(strata.size, 64, `stream ${stream}: stratified`);
        }
        assert.deepStrictEqual(adaptiveSample(0, 9, false, false), [0.5, 0, 0]);
    });

    it('checks at powers of two and their midpoints, from eight samples', () => {
        const checks = [];
        for (let n = 1; n <= 512; n++) if (isCheckpoint(n)) checks.push(n);
        assert.deepStrictEqual(checks, [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]);
    });

    it('maps named qualities and rejects nonsense', () => {
        assert.strictEqual(qualityError(), 1);
        assert.strictEqual(qualityError('draft'), 2);
        assert.strictEqual(qualityError('high'), 0.5);
        assert.strictEqual(qualityError(0.25), 0.25);
        for (const bad of ['best', 0, -1, NaN, Infinity]) assert.throws(() => qualityError(bad));
    });

    it('a frame without motion or lens is one view; samples override quality', () => {
        const views = [];
        const toView = (camera) => {
            views.push(camera);
            return camera;
        };
        const camera = (t, x, y) => ({ t, x, y });
        assert.strictEqual(samplePlan({ camera, motion: false, lens: false, samples: 9 }, toView).views.length, 1);
        assert.strictEqual(samplePlan({ camera, motion: true, lens: false, samples: 9 }, toView).views.length, 9);
        const adaptive = samplePlan({ camera, motion: true, lens: true, quality: 'draft', maxSamples: 40 }, toView);
        assert.strictEqual(adaptive.error, 2);
        assert.strictEqual(adaptive.maxSamples, 40);
        assert.throws(() => samplePlan({ camera, motion: true, lens: false, samples: 0 }, toView));
    });

    it('reads the 99th percentile off an error histogram', () => {
        const h = new Uint32Array(128);
        h[0] = 990;
        h[7] = 10;
        assert.strictEqual(histogramP99(h), 0.25);
        h[0] = 980;
        h[7] = 20;
        assert.strictEqual(histogramP99(h), 2);
    });
});

/**
 * A deterministic scene on a 1/64 grid.
 *
 * @param {number} n - Gaussians.
 * @param {number} seed - PRNG seed.
 * @returns {Promise<{ source: object, pool: object }>} The scene.
 */
const makeScene = async (n, seed) => {
    const { Column, DataTable, dataTableToChunkSource } = await import('../src/lib/index.js');
    const { createChunkDataPool } = await import('../src/lib/chunk/index.js');
    let s = seed >>> 0;
    const rnd = () => {
        s = (s * 1664525 + 1013904223) >>> 0;
        return s / 2 ** 32;
    };
    const grid = (lo, hi) => Math.round((lo + (hi - lo) * rnd()) * 64) / 64;
    const f = () => new Float32Array(n);
    const cols = { x: f(), y: f(), z: f(), rot_0: f(), rot_1: f(), rot_2: f(), rot_3: f(), scale_0: f(), scale_1: f(), scale_2: f(), opacity: f(), f_dc_0: f(), f_dc_1: f(), f_dc_2: f() };
    for (let i = 0; i < n; i++) {
        cols.x[i] = grid(-4, 4);
        cols.y[i] = grid(-4, 4);
        cols.z[i] = grid(-4, 4);
        cols.rot_0[i] = 1;
        cols.rot_1[i] = rnd() - 0.5;
        cols.rot_2[i] = rnd() - 0.5;
        cols.rot_3[i] = rnd() - 0.5;
        for (const k of [0, 1, 2]) {
            cols[`scale_${k}`][i] = -3 + 2.5 * rnd();
            cols[`f_dc_${k}`][i] = -1.5 + 3 * rnd();
        }
        cols.opacity[i] = -2 + 6 * rnd();
    }
    const table = new DataTable(Object.entries(cols).map(([name, data]) => new Column(name, data)));
    return { source: dataTableToChunkSource(table, 4096), pool: createChunkDataPool({ chunkSize: 4096 }) };
};

/**
 * The scene's layers as the rasterizer stores them, contiguous.
 *
 * @param {object} scene - From makeScene.
 * @returns {Promise<{ position: Float32Array, geometric: Float32Array, color: Float32Array, n: number }>} The layers.
 */
const readLayers = async ({ source, pool }) => {
    const { meta } = source;
    const n = meta.lodCounts[0];
    const position = new Float32Array(n * 3);
    const geometric = new Float32Array(n * 8);
    const color = new Float32Array(n * 3);
    for (let k = 0; k < meta.numChunks[0]; k++) {
        const count = Math.min(meta.chunkSize, n - k * meta.chunkSize);
        const data = {};
        for (const layer of ['position', 'geometric', 'color']) data[layer] = pool.acquire(layer, meta.layouts[layer], count);
        await source.read({ chunkIndex: k, lod: 0, ...data });
        const row = k * meta.chunkSize;
        position.set(new Float32Array(data.position.data, 0, count * 3), row * 3);
        geometric.set(new Float32Array(data.geometric.data, 0, count * 8), row * 8);
        color.set(new Float32Array(data.color.data, 0, count * 3), row * 3);
        for (const layer of ['position', 'geometric', 'color']) data[layer].release();
    }
    return { position, geometric, color, n };
};

const background = { r: 0.1, g: 0.2, b: 0.3, a: 1 };

describe('rendering from external GPU input', () => {
    it('reads caller buffers in place, part by part, byte-identical to the resident tier', async (t) => {
        if (!device) return t.skip('no WebGPU adapter available');
        const { BindStorageBufferFormat, SHADERSTAGE_COMPUTE, StorageBuffer, BUFFERUSAGE_COPY_DST, Vec3 } = await import('playcanvas');
        const { GaussianRenderer, SceneRenderer } = await import('../src/lib/render/index.js');
        const { layerInputWgsl } = await import('../src/lib/gpu/shaders/chunks/layer-input.js');

        const scene = await makeScene(20000, 3);
        const layers = await readLayers(scene);
        // three uneven parts, each in its own buffers
        const cuts = [0, 7000, 7001, layers.n];
        const buffers = [];
        const parts = [];
        for (let p = 0; p + 1 < cuts.length; p++) {
            const [a, b] = [cuts[p], cuts[p + 1]];
            const make = (data, stride) => {
                const buffer = new StorageBuffer(device, Math.max(4, (b - a) * stride * 4), BUFFERUSAGE_COPY_DST);
                buffer.write(0, data.subarray(a * stride, b * stride), 0, (b - a) * stride);
                buffers.push(buffer);
                return buffer;
            };
            const pos = make(layers.position, 3);
            const geo = make(layers.geometric, 8);
            const col = make(layers.color, 3);
            parts.push({
                count: b - a,
                bind: (compute) => {
                    compute.setParameter('position', pos);
                    compute.setParameter('geometric', geo);
                    compute.setParameter('color', col);
                }
            });
        }
        const input = {
            wgsl: first => layerInputWgsl(first, 0, false),
            bindings: () => ['position', 'geometric', 'color'].map(name => new BindStorageBufferFormat(name, SHADERSTAGE_COMPUTE, true)),
            parts
        };

        const up = new Vec3(0, 1, 0);
        const pinhole = { position: new Vec3(0, 0, 10), target: new Vec3(0, 0, 0), up, fovY: Math.PI / 3, width: 192, height: 128, near: 0.125, focusDistance: 10 };
        const cameras = [
            pinhole,
            { ...pinhole, projection: 'ortho', fovY: 0, orthoHeight: 5 },
            { ...pinhole, projection: 'equirect', position: new Vec3(0.5, 0.25, 0.75), width: 256, height: 128 }
        ];
        try {
            for (const camera of cameras) {
                const options = { projection: camera.projection ?? 'pinhole', width: camera.width, height: camera.height, background };
                const resident = new SceneRenderer(device, scene.source, scene.pool, { ...options, tier: 'resident' });
                await resident.upload();
                const external = new GaussianRenderer(device, input, options);
                await external.prepare();
                try {
                    const expected = await resident.render(camera);
                    const actual = await external.render(camera);
                    assert.ok(Buffer.from(actual).equals(Buffer.from(expected)), `${options.projection}: external input differs from resident`);
                    // an adaptive motion-blurred frame agrees too
                    const sampling = {
                        camera: (s) => ({ ...camera, position: camera.position.clone().add(new Vec3(s * 0.4, 0, 0)) }),
                        motion: true,
                        lens: false,
                        quality: 'draft',
                        maxSamples: 32
                    };
                    const a = await resident.renderFrame(sampling);
                    const b = await external.renderFrame(sampling);
                    assert.strictEqual(a.samples, b.samples, `${options.projection}: adaptive sample counts`);
                    assert.ok(Buffer.from(a.pixels).equals(Buffer.from(b.pixels)), `${options.projection}: adaptive frames differ`);
                } finally {
                    resident.destroy();
                    external.destroy();
                }
            }
        } finally {
            for (const buffer of buffers) buffer.destroy();
            await scene.source.close();
        }
    });
});

describe('input transforms', () => {
    it('an instance transform renders like gaussians baked into world space', async (t) => {
        if (!device) return t.skip('no WebGPU adapter available');
        const { BindStorageBufferFormat, SHADERSTAGE_COMPUTE, StorageBuffer, BUFFERUSAGE_COPY_DST, Quat, Vec3 } = await import('playcanvas');
        const { Column, DataTable, dataTableToChunkSource } = await import('../src/lib/index.js');
        const { createChunkDataPool } = await import('../src/lib/chunk/index.js');
        const { GaussianRenderer, SceneRenderer } = await import('../src/lib/render/index.js');
        const { layerInputWgsl } = await import('../src/lib/gpu/shaders/chunks/layer-input.js');

        const scene = await makeScene(8000, 9);
        const layers = await readLayers(scene);
        // M = 1.5 · rotation of 30° about Y
        const k = 1.5;
        const q = new Quat().setFromEulerAngles(0, 30, 0);
        const m = [];
        for (const axis of [new Vec3(1, 0, 0), new Vec3(0, 1, 0), new Vec3(0, 0, 1)]) {
            const v = q.transformVector(axis, new Vec3()).mulScalar(k);
            m.push(v.x, v.y, v.z);
        }
        // the baked scene: centres through M, rotations composed, scales times k
        const n = layers.n;
        const cols = {};
        for (const name of ['x', 'y', 'z', 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'scale_0', 'scale_1', 'scale_2', 'opacity', 'f_dc_0', 'f_dc_1', 'f_dc_2']) cols[name] = new Float32Array(n);
        const p = new Vec3();
        const r = new Quat();
        for (let i = 0; i < n; i++) {
            q.transformVector(p.set(layers.position[i * 3], layers.position[i * 3 + 1], layers.position[i * 3 + 2]), p).mulScalar(k);
            cols.x[i] = p.x; cols.y[i] = p.y; cols.z[i] = p.z;
            const g = layers.geometric.subarray(i * 8, i * 8 + 8);
            r.set(g[1], g[2], g[3], g[0]);
            r.mul2(q, r);
            cols.rot_0[i] = r.w; cols.rot_1[i] = r.x; cols.rot_2[i] = r.y; cols.rot_3[i] = r.z;
            for (const a of [0, 1, 2]) cols[`scale_${a}`][i] = g[4 + a] + Math.log(k);
            // the layer stores true opacity; the table wants the logit
            cols.opacity[i] = Math.log(g[7] / (1 - g[7]));
            for (const c of [0, 1, 2]) cols[`f_dc_${c}`][i] = layers.color[i * 3 + c];
        }
        const baked = dataTableToChunkSource(new DataTable(Object.entries(cols).map(([name, data]) => new Column(name, data))), 4096);
        const bakedPool = createChunkDataPool({ chunkSize: 4096 });

        const make = (data, stride) => {
            const buffer = new StorageBuffer(device, data.length * 4, BUFFERUSAGE_COPY_DST);
            buffer.write(0, data, 0, data.length);
            return buffer;
        };
        const buffers = [make(layers.position, 3), make(layers.geometric, 8), make(layers.color, 3)];
        const f = x => (Number.isInteger(x) ? `${x}.0` : `${x}`);
        const matrix = `mat3x3<f32>(vec3<f32>(${m.slice(0, 3).map(f)}), vec3<f32>(${m.slice(3, 6).map(f)}), vec3<f32>(${m.slice(6, 9).map(f)}))`;
        const input = {
            wgsl: first => layerInputWgsl(first, 0, false)
            .replace('fn inputCenter(', 'fn baseCenter(')
            .replace('fn inputGaussian(', 'fn baseGaussian(') + `
const M: mat3x3<f32> = ${matrix};
fn inputCenter(j: u32) -> vec4<f32> {
    let c = baseCenter(j);
    return vec4<f32>(M * c.xyz, c.w);
}
fn inputGaussian(j: u32) -> InputGaussian {
    var g = baseGaussian(j);
    g.center = M * g.center;
    g.transform = M;
    return g;
}`,
            bindings: () => ['position', 'geometric', 'color'].map(name => new BindStorageBufferFormat(name, SHADERSTAGE_COMPUTE, true)),
            parts: [{
                count: n,
                bind: (compute) => {
                    compute.setParameter('position', buffers[0]);
                    compute.setParameter('geometric', buffers[1]);
                    compute.setParameter('color', buffers[2]);
                }
            }]
        };
        const camera = { position: new Vec3(0, 3, 14), target: new Vec3(0, 0, 0), up: new Vec3(0, 1, 0), fovY: Math.PI / 3, width: 192, height: 128, near: 0.125 };
        const options = { projection: 'pinhole', width: 192, height: 128, background };
        const resident = new SceneRenderer(device, baked, bakedPool, { ...options, tier: 'resident' });
        await resident.upload();
        const external = new GaussianRenderer(device, input, options);
        await external.prepare();
        try {
            const a = await resident.render(camera);
            const b = await external.render(camera);
            let se = 0;
            for (let i = 0; i < a.length; i++) se += (a[i] - b[i]) ** 2;
            const psnr = 10 * Math.log10((255 * 255) / (se / a.length));
            assert.ok(psnr > 50, `transformed input vs baked scene: ${psnr.toFixed(1)} dB`);
        } finally {
            resident.destroy();
            external.destroy();
            for (const buffer of buffers) buffer.destroy();
            await baked.close();
            await scene.source.close();
        }
    });
});

describe('adaptive frames', () => {
    it('stop on their error estimate, deterministically, sooner for less blur', async (t) => {
        if (!device) return t.skip('no WebGPU adapter available');
        const { Vec3 } = await import('playcanvas');
        const { SceneRenderer } = await import('../src/lib/render/index.js');
        const scene = await makeScene(20000, 5);
        const base = { position: new Vec3(0, 0, 10), target: new Vec3(0, 0, 0), up: new Vec3(0, 1, 0), fovY: Math.PI / 3, width: 160, height: 120, near: 0.125 };
        const renderer = new SceneRenderer(device, scene.source, scene.pool, { projection: 'pinhole', width: 160, height: 120, background });
        await renderer.upload();
        const moving = (distance) => (s) => ({ ...base, position: base.position.clone().add(new Vec3(s * distance, 0, 0)), target: base.target.clone().add(new Vec3(s * distance, 0, 0)) });
        try {
            const fast = { camera: moving(2), motion: true, lens: false };
            const a = await renderer.renderFrame(fast);
            const b = await renderer.renderFrame(fast);
            assert.strictEqual(a.samples, b.samples);
            assert.ok(Buffer.from(a.pixels).equals(Buffer.from(b.pixels)), 'adaptive frames are deterministic');
            assert.ok(a.samples >= 8 && a.samples <= 512, `${a.samples} samples`);

            const slow = await renderer.renderFrame({ camera: moving(0.02), motion: true, lens: false });
            assert.ok(slow.samples < a.samples, `slow motion took ${slow.samples}, fast ${a.samples}`);
            const draft = await renderer.renderFrame({ ...fast, quality: 'draft' });
            const high = await renderer.renderFrame({ ...fast, quality: 'high' });
            assert.ok(draft.samples <= a.samples && a.samples <= high.samples, `draft ${draft.samples}, normal ${a.samples}, high ${high.samples}`);

            const capped = await renderer.renderFrame({ ...fast, quality: 0.01, maxSamples: 20 });
            assert.strictEqual(capped.samples, 20, 'the cap ends an unconverged frame');

            // one fixed sample is the mid-shutter view, rendered as a plain frame
            const one = await renderer.renderFrame({ ...fast, samples: 1 });
            assert.strictEqual(one.samples, 1);
            assert.ok(Buffer.from(one.pixels).equals(Buffer.from(await renderer.render(moving(2)(0.5)))));

            // an abort ends the frame between samples, and the renderer stays usable
            await assert.rejects(renderer.renderFrame(fast, { signal: AbortSignal.abort() }), { name: 'AbortError' });
            const controller = new AbortController();
            let calls = 0;
            const aborting = { ...fast, camera: (s, x, y) => {
                if (++calls === 3) controller.abort();
                return fast.camera(s, x, y);
            } };
            await assert.rejects(renderer.renderFrame(aborting, { signal: controller.signal }), { name: 'AbortError' });
            assert.ok(calls < a.samples, `aborted after ${calls} of ${a.samples} samples`);
            const again = await renderer.renderFrame(fast);
            assert.ok(Buffer.from(again.pixels).equals(Buffer.from(a.pixels)), 'renders as before after an abort');

            // progress: the mean so far after every sample (no interval), the
            // last one the frame itself, and the frame unchanged by reporting it
            const progress = [];
            const reported = await renderer.renderFrame(fast, {
                onProgress: (frame) => progress.push({ samples: frame.samples, progress: frame.progress, pixels: Buffer.from(frame.pixels) }),
                progressInterval: 0
            });
            assert.deepStrictEqual(progress.map((f) => f.samples), Array.from({ length: a.samples }, (_, i) => i + 1));
            assert.ok(progress.at(-1).pixels.equals(Buffer.from(a.pixels)), 'the last progress frame is the frame');
            assert.ok(Buffer.from(reported.pixels).equals(Buffer.from(a.pixels)), 'reporting progress leaves the frame unchanged');
            assert.ok(!progress[0].pixels.equals(progress.at(-1).pixels), 'the first progress frame is one sample');
            // the estimate stays in [0, 1] and never falls; a fixed count reports its share
            assert.ok(progress.every((f, i) => f.progress >= 0 && f.progress <= 1 && (i === 0 || f.progress >= progress[i - 1].progress)),
                `progress ${progress.map((f) => f.progress.toFixed(2)).join(' ')}`);
            const fixedProgress = [];
            await renderer.renderFrame({ ...fast, samples: 8 }, { onProgress: (frame) => fixedProgress.push(frame.progress), progressInterval: 0 });
            assert.deepStrictEqual(fixedProgress, [1, 2, 3, 4, 5, 6, 7, 8].map((k) => k / 8));

            // a timer's abort ends a fixed frame without a progress callback too
            const timed = new AbortController();
            setTimeout(() => timed.abort(), 0);
            await assert.rejects(renderer.renderFrame({ ...fast, samples: 128 }, { signal: timed.signal }), { name: 'AbortError' });
        } finally {
            renderer.destroy();
            await scene.source.close();
        }
    });
});
