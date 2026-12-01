import type { SamplePlan, SceneView } from '../gpu/gpu-scene-rasterizer';
import { ERROR_BINS_PER_LSB } from '../gpu/shaders/accumulate';
import { mulberry32 } from '../utils/random';

import { aperturePoints } from './camera';
import type { RenderCamera } from './camera';

/**
 * How a frame samples the shutter and the lens. Each sample is one full
 * render at a shutter time `t` and lens point `(x, y)`; the frame is the mean
 * of its samples in linear light.
 *
 * - With `samples`, exactly that many renders: shutter times stratified
 *   across the shutter, lens points spread evenly over the disc in opposite
 *   pairs, and each pair at adjacent times so it still cancels locally. The
 *   output is the same on every run and GPU.
 * - Otherwise adaptive: two independent sample streams alternate, and the
 *   frame stops once their disagreement says the error of their mean is
 *   below `quality` (the 99th-percentile pixel error, in 8-bit output
 *   levels) or `maxSamples` is reached.
 *
 * Without `motion` and `lens` there is nothing to sample and the frame is
 * one render.
 */
type FrameSampling = {
    /**
     * The camera for a sample: `t` in [0, 1) across the shutter (0.5 when
     * `motion` is false), `(x, y)` the lens point in the unit disc ((0, 0)
     * when `lens` is false). Offset a pinhole camera to its lens point with
     * `lensCamera`.
     */
    camera: (t: number, x: number, y: number) => RenderCamera;
    /** Sample the shutter (motion blur). */
    motion: boolean;
    /** Sample the lens (depth of field). */
    lens: boolean;
    /** Render exactly this many samples. Overrides `quality`. */
    samples?: number;
    /**
     * Adaptive target: `'draft'`, `'normal'` or `'high'` (2, 1 and 0.5
     * levels), or the error in levels, at least 0.25 (the estimator's
     * resolution). Default `'normal'`.
     */
    quality?: SamplingQuality | number;
    /** Most samples an adaptive frame renders. Default 512. */
    maxSamples?: number;
};

/** Named adaptive targets. */
type SamplingQuality = 'draft' | 'normal' | 'high';

/** 99th-percentile pixel error, in 8-bit output levels, each named quality stops at. */
const QUALITY_ERROR: Record<SamplingQuality, number> = {
    draft: 2,
    normal: 1,
    high: 0.5
};

/** Default cap on the samples of an adaptive frame. */
const DEFAULT_MAX_SAMPLES = 512;

/** Fewest samples an adaptive frame renders before it may stop: four per stream. */
const MIN_ADAPTIVE_SAMPLES = 8;

/**
 * Sample counts at which an adaptive frame checks its error: powers of two
 * from {@link MIN_ADAPTIVE_SAMPLES} and the midpoints between them, so a
 * frame overshoots what it needs by at most half again.
 *
 * @param n - Samples rendered so far.
 * @returns True when the frame should check its error.
 */
const isCheckpoint = (n: number): boolean => {
    if (n < MIN_ADAPTIVE_SAMPLES) return false;
    const p = 2 ** Math.floor(Math.log2(n));
    return n === p || n === p + p / 2;
};

/**
 * The error target in levels for a quality setting.
 *
 * @param quality - A named quality or a level count.
 * @returns The target, in 8-bit output levels.
 */
const qualityError = (quality: SamplingQuality | number = 'normal'): number => {
    const error = typeof quality === 'number' ? quality : QUALITY_ERROR[quality];
    // the error estimate resolves 1 / ERROR_BINS_PER_LSB levels: a finer target could never be met
    if (!(error >= 1 / ERROR_BINS_PER_LSB) || !Number.isFinite(error)) {
        throw new Error(
            `Invalid sampling quality: ${quality}. Use draft, normal, high or an error of at least ${1 / ERROR_BINS_PER_LSB} levels.`
        );
    }
    return error;
};

// Sobol direction numbers (Joe & Kuo) for the first three dimensions.
const SOBOL_DIRECTIONS: Uint32Array[] = (() => {
    const dims: Uint32Array[] = [];
    const first = new Uint32Array(32);
    for (let k = 0; k < 32; k++) first[k] = 2 ** (31 - k);
    dims.push(first);
    for (const [degree, a, m] of [
        [1, 0, [1]],
        [2, 1, [1, 3]]
    ] as [number, number, number[]][]) {
        const v = new Uint32Array(32);
        for (let k = 0; k < degree; k++) v[k] = (m[k] << (31 - k)) >>> 0;
        for (let k = degree; k < 32; k++) {
            let x = v[k - degree] ^ (v[k - degree] >>> degree);
            for (let j = 1; j < degree; j++) {
                if ((a >>> (degree - 1 - j)) & 1) x ^= v[k - j];
            }
            v[k] = x >>> 0;
        }
        dims.push(v);
    }
    return dims;
})();

/**
 * Point `index` of dimension `dim` of a Sobol sequence, scrambled by an
 * XOR digital shift. A shifted Sobol sequence keeps its stratification at
 * every power-of-two prefix, and independent shifts give independent
 * randomized estimates of the same integral.
 *
 * @param index - Point index.
 * @param dim - Dimension, 0–2.
 * @param shift - The stream's 32-bit shift for this dimension.
 * @returns A value in [0, 1).
 */
const sobol = (index: number, dim: number, shift: number): number => {
    let x = 0;
    const v = SOBOL_DIRECTIONS[dim];
    for (let k = 0, n = index; n > 0; n >>>= 1, k++) {
        if (n & 1) x ^= v[k];
    }
    return ((x ^ shift) >>> 0) / 2 ** 32;
};

/**
 * Shirley–Chiu concentric map of the unit square onto the unit disc: it
 * keeps strata compact, so a well-spread square sequence stays well spread
 * on the lens.
 *
 * @param u - In [0, 1).
 * @param v - In [0, 1).
 * @returns The disc point.
 */
const concentricDisc = (u: number, v: number): [number, number] => {
    const a = 2 * u - 1;
    const b = 2 * v - 1;
    if (a === 0 && b === 0) return [0, 0];
    let r;
    let phi;
    if (Math.abs(a) > Math.abs(b)) {
        r = a;
        phi = (Math.PI / 4) * (b / a);
    } else {
        r = b;
        phi = Math.PI / 2 - (Math.PI / 4) * (a / b);
    }
    return [r * Math.cos(phi), r * Math.sin(phi)];
};

/** Fixed XOR shifts of the two adaptive streams, per dimension: the output is the same on every run. */
const STREAM_SHIFTS: [number, number, number][] = [
    [0x9e3779b9, 0x7f4a7c15, 0x2545f491],
    [0x85ebca6b, 0xc2b2ae35, 0x27d4eb2f]
];

/**
 * Sample `k` of adaptive stream `stream`: its shutter time and lens point.
 * The active dimensions take the first Sobol dimensions in order (time,
 * then the lens's two), so a lens-only frame samples its disc with the
 * best-stratified pair.
 *
 * @param stream - 0 or 1.
 * @param k - Sample index within the stream.
 * @param motion - Sample the shutter.
 * @param lens - Sample the lens.
 * @returns `[t, x, y]`.
 */
const adaptiveSample = (stream: number, k: number, motion: boolean, lens: boolean): [number, number, number] => {
    const shift = STREAM_SHIFTS[stream];
    let dim = 0;
    const t = motion ? sobol(k, dim, shift[dim++]) : 0.5;
    if (!lens) return [t, 0, 0];
    const u = sobol(k, dim, shift[dim++]);
    const v = sobol(k, dim, shift[dim]);
    const [x, y] = concentricDisc(u, v);
    return [t, x, y];
};

/**
 * The `n` samples of a fixed-count frame: shutter times at the centres of
 * `n` equal strata; lens points from {@link aperturePoints}, its opposite
 * pairs (and odd-count triple) shuffled as units with a fixed seed and laid
 * on consecutive times, so time and lens are decorrelated while every
 * group still cancels about the lens centre locally in time.
 *
 * @param n - Sample count.
 * @param motion - Sample the shutter.
 * @param lens - Sample the lens.
 * @returns `[t, x, y]` per sample.
 */
const fixedSamples = (n: number, motion: boolean, lens: boolean): [number, number, number][] => {
    const points = lens ? aperturePoints(n) : null;
    // groups of lens point indices that cancel: the triple, then the pairs
    const groups: number[][] = [];
    const triple = n > 1 && n % 2 !== 0 ? 3 : 0;
    if (triple) groups.push([0, 1, 2]);
    for (let i = triple; i < n; i += 2) groups.push(i + 1 < n ? [i, i + 1] : [i]);
    // deterministic Fisher–Yates shuffle of the groups
    const random = mulberry32(12345);
    for (let i = groups.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [groups[i], groups[j]] = [groups[j], groups[i]];
    }
    const order = groups.flat();
    return Array.from({ length: n }, (_, i) => {
        const t = motion ? (i + 0.5) / n : 0.5;
        if (!points) return [t, 0, 0];
        // a lens-only frame keeps the aperture order
        const p = motion ? order[i] : i;
        return [t, points[p * 2], points[p * 2 + 1]];
    });
};

/**
 * The rasterizer's plan for a frame's sampling.
 *
 * @param sampling - The frame's sampling.
 * @param toView - Converts a sample's camera to a rasterizer view (validating it).
 * @returns The plan.
 * @ignore
 */
const samplePlan = (sampling: FrameSampling, toView: (camera: RenderCamera) => SceneView): SamplePlan => {
    const { camera, motion, lens, samples } = sampling;
    if (!motion && !lens) {
        return { views: [toView(camera(0.5, 0, 0))] };
    }
    if (samples !== undefined) {
        if (!Number.isInteger(samples) || samples < 1) {
            throw new Error(`Invalid samples: ${samples}. Must be a positive integer.`);
        }
        return { views: fixedSamples(samples, motion, lens).map(([t, x, y]) => toView(camera(t, x, y))) };
    }
    const maxSamples = sampling.maxSamples ?? DEFAULT_MAX_SAMPLES;
    if (!Number.isInteger(maxSamples) || maxSamples < 1) {
        throw new Error(`Invalid max-samples: ${maxSamples}. Must be a positive integer.`);
    }
    return {
        view: (stream, k) => {
            const [t, x, y] = adaptiveSample(stream, k, motion, lens);
            return toView(camera(t, x, y));
        },
        error: qualityError(sampling.quality),
        maxSamples
    };
};

export {
    adaptiveSample,
    fixedSamples,
    isCheckpoint,
    qualityError,
    samplePlan,
    DEFAULT_MAX_SAMPLES,
    QUALITY_ERROR,
    type FrameSampling,
    type SamplingQuality
};
