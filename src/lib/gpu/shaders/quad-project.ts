import { SIGMA_CUTOFF } from '../../render/config';
import { OPACITY_MAX, plateauCoreConstants } from '../../utils/opacity';

import { wgslF32 } from './chunks/constants';

/** Cache record precision: f32 throughout, or f16 radius, core, colour and opacity. */
type QuadCachePrecision = 'f32' | 'f16';

/**
 * Words per cache record:
 *
 * - `f32`: centre x, y | inverse covariance A, B, C | bounding radius |
 *   core | opacity | r, g, b (11 words).
 * - `f16`: centre x, y | A, B, C (f32) | radius, core (2 × f16) | r, g
 *   (2 × f16) | b, opacity (2 × f16) (8 words).
 *
 * The centre and inverse covariance stay f32 in both: they place and shape
 * the footprint, and f16 pixel coordinates step by a pixel or more across a
 * large image. A stochastic draw's depth comes from the key buffer.
 *
 * @param precision - Record precision.
 * @returns Words per record.
 */
const quadCacheWords = (precision: QuadCachePrecision): number => (precision === 'f32' ? 11 : 8);

const PLATEAU_CORE = plateauCoreConstants(SIGMA_CUTOFF);

/**
 * WGSL source for the rasterizer's projector: dispatched once per input part
 * (or streamed range) over its gaussians. Reads each through the input
 * contract (see `gaussian-input.ts`), evaluates its view-dependent colour,
 * computes the 2D covariance with the projection's Jacobian, the screen
 * filter, the over-unity core, the optional defocus dilation and the size
 * clamp, and culls it against the active group. Every gaussian writes its
 * depth key at its global index (`partBase + j`), the sentinel `0xFFFFFFFF`
 * if dropped; a survivor also writes its cache record there. The
 * compaction passes then pack the live keys in index order for the sort
 * (see `quad-compact.ts`).
 *
 * Keys sort front to back: camera-space depth for pinhole and ortho, the
 * squared distance for equirect, with the depth-key pass's expressions.
 *
 * Bindings: 0 uniforms; 1 cache (read_write u32); 2 keys (read_write); the
 * input's from 3.
 *
 * @param inputWgsl - The input's WGSL, its bindings starting at binding 3.
 * @param aaFilterCov - Screen-space filter of antialiased gaussians, in pixels².
 * @param precision - Cache record precision.
 * @returns WGSL source.
 */
const quadProjectWgsl = (inputWgsl: string, aaFilterCov: number, precision: QuadCachePrecision) => /* wgsl */ `
#include "uniformsStruct"
#include "constants"
#include "inputContract"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read_write> cache: array<u32>;
@group(0) @binding(2) var<storage, read_write> keys: array<u32>;

${inputWgsl}

const AA_FILTER_COV: f32 = ${wgslF32(aaFilterCov)};
const OPACITY_MAX: f32 = ${wgslF32(OPACITY_MAX)};
const CACHE_WORDS: u32 = ${quadCacheWords(precision)}u;

// Over-unity opacity is drawn with peak 1 as an opaque core of radius core (a fraction of
// SIGMA_CUTOFF) with the plain gaussian's falloff stretched over the rest, so it ends at
// SIGMA_CUTOFF like a plain gaussian; the core draws exactly its mass (see utils/opacity.ts).
fn plateauCore(amp: f32) -> f32 {
    let t = min(amp, OPACITY_MAX) - 1.0;
    return sqrt(${wgslF32(PLATEAU_CORE.r0 * PLATEAU_CORE.r0)} + ${wgslF32(PLATEAU_CORE.q)} * t) - ${wgslF32(PLATEAU_CORE.r0)};
}

// the projection chunks drop a gaussian through this; its key is already the sentinel
fn writeInvalid(idx: u32) {}

// Map an f32 to a u32 that sorts unsigned in the float's numeric order.
fn sortableKey(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(num_workgroups) numWg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    // Dispatches past the per-dimension workgroup limit are tiled in 2-D;
    // linearise them. j is the part-local index, i the global record slot.
    let j = (wgId.y * numWg.x + wgId.x) * 64u + lid.x;
    if (j >= uniforms.chunkSize) { return; }
    let i = uniforms.partBase + j;
    keys[i] = 0xFFFFFFFFu;

    let g = inputGaussian(j);
    if (!g.valid) { return; }

    let posX = g.center.x;
    let posY = g.center.y;
    let posZ = g.center.z;
    let rotW = g.rotation.x;
    let rotX = g.rotation.y;
    let rotY = g.rotation.z;
    let rotZ = g.rotation.w;
    let sx = g.scale.x;
    let sy = g.scale.y;
    let sz = g.scale.z;
    // true opacity A (it may exceed 1); CLAMP_OPACITY draws at most 1
#ifdef CLAMP_OPACITY
    var amp = min(g.opacity, 1.0);
#else
    var amp = g.opacity;
#endif

    // World → camera
    let wx = posX - uniforms.eyeX;
    let wy = posY - uniforms.eyeY;
    let wz = posZ - uniforms.eyeZ;
    let cx = uniforms.rightX * wx + uniforms.rightY * wy + uniforms.rightZ * wz;
    let cy = uniforms.downX * wx + uniforms.downY * wy + uniforms.downZ * wz;
    let cz = uniforms.forwardX * wx + uniforms.forwardY * wy + uniforms.forwardZ * wz;

#ifdef PROJECTION_EQUIRECT
    #include "projectionEquirect"
#else
#ifdef PROJECTION_ORTHO
    #include "projectionOrtho"
#else
    #include "projectionPinhole"
#endif
#endif

    #include "quatRotation"
    // The input's linear map over the rotation: R' = T · U (exact for the identity)
    let tf = g.transform;
    let r00 = tf[0][0] * rot00 + tf[1][0] * rot10 + tf[2][0] * rot20;
    let r01 = tf[0][0] * rot01 + tf[1][0] * rot11 + tf[2][0] * rot21;
    let r02 = tf[0][0] * rot02 + tf[1][0] * rot12 + tf[2][0] * rot22;
    let r10 = tf[0][1] * rot00 + tf[1][1] * rot10 + tf[2][1] * rot20;
    let r11 = tf[0][1] * rot01 + tf[1][1] * rot11 + tf[2][1] * rot21;
    let r12 = tf[0][1] * rot02 + tf[1][1] * rot12 + tf[2][1] * rot22;
    let r20 = tf[0][2] * rot00 + tf[1][2] * rot10 + tf[2][2] * rot20;
    let r21 = tf[0][2] * rot01 + tf[1][2] * rot11 + tf[2][2] * rot21;
    let r22 = tf[0][2] * rot02 + tf[1][2] * rot12 + tf[2][2] * rot22;
    #include "covariance3D"

#ifdef PROJECTION_EQUIRECT
    #include "jacobianEquirect"
#else
#ifdef PROJECTION_ORTHO
    #include "jacobianOrtho"
#else
    #include "jacobianPinhole"
#endif
#endif

    if (g.antialiased) {
        // Trained with anti-aliasing: filtered with the training filter instead of the dilation, and
        // the opacity pays for it, so the drawn mass is the unfiltered gaussian's (the engine's
        // aaFactor, applied before the over-unity profile).
        let detRaw = cov00 * cov11 - cov01 * cov01;
        cov00 = cov00 + AA_FILTER_COV;
        cov11 = cov11 + AA_FILTER_COV;
        amp = amp * sqrt(max(0.0, detRaw) / (cov00 * cov11 - cov01 * cov01));
    } else {
        cov00 = cov00 + AA_DILATION_COV;
        cov11 = cov11 + AA_DILATION_COV;
    }
    // A > 1: draw an opaque core of radius core (0 = plain gaussian).
    var core = 0.0;
    if (amp > 1.0) {
        core = plateauCore(amp);
    }

    // Defocus by covariance dilation, pinhole only (apertureScale 0 elsewhere,
    // and for lens-sampled renders). The opacity is rescaled by the
    // determinant before and after, so the dilated splat keeps its mass.
    let detPreDoF = cov00 * cov11 - cov01 * cov01;
#ifndef PROJECTION_EQUIRECT
#ifndef PROJECTION_ORTHO
    let coc = uniforms.apertureScale * abs(1.0 - uniforms.focusDistance / cz);
    cov00 = cov00 + coc * coc;
    cov11 = cov11 + coc * coc;
#endif
#endif

    // Footprint radius from the larger eigenvalue.
    let detU = cov00 * cov11 - cov01 * cov01;
    if (detU <= 0.0) { return; }
    let mid = 0.5 * (cov00 + cov11);
    let disc = sqrt(max(DISCRIMINANT_FLOOR, mid * mid - detU));
    var radiusRaw = SIGMA_CUTOFF * sqrt(mid + disc);

    // Size clamp: a footprint past SIZE_CLAMP_FRAC of the shorter image edge
    // is scaled down uniformly (covariance × s²) until it fits; aspect,
    // orientation and opacity are untouched. NO_SIZE_CLAMP (measurement
    // renders) draws every splat at its true size.
#ifndef NO_SIZE_CLAMP
    let radiusLimit = SIZE_CLAMP_FRAC * f32(min(uniforms.imageWidth, uniforms.imageHeight));
    if (radiusRaw > radiusLimit) {
        let s = radiusLimit / radiusRaw;
        let s2 = s * s;
        cov00 = cov00 * s2;
        cov01 = cov01 * s2;
        cov11 = cov11 * s2;
        radiusRaw = radiusLimit;
    }
#endif

    let det = cov00 * cov11 - cov01 * cov01;
    if (det <= 0.0) { return; }
    let radius = ceil(radiusRaw);

    // Group cull: drop footprints that miss the active group. Equirect groups
    // span the full width and footprints wrap across the seam, so only rows cull.
#ifndef PROJECTION_EQUIRECT
    if (screenX + radius < f32(uniforms.groupPixelMinX) || screenX - radius >= f32(uniforms.groupPixelMaxX)) {
        return;
    }
#endif
    if (screenY + radius < f32(uniforms.groupPixelMinY) || screenY - radius >= f32(uniforms.groupPixelMaxY)) {
        return;
    }

    let invDet = 1.0 / det;

    // View-dependent colour: along the view ray, which is the camera's
    // forward axis everywhere under the orthographic projection.
#ifdef PROJECTION_ORTHO
    let viewDir = vec3<f32>(uniforms.forwardX, uniforms.forwardY, uniforms.forwardZ);
#else
    let dirLen = max(1e-30, sqrt(wx * wx + wy * wy + wz * wz));
    let viewDir = vec3<f32>(wx / dirLen, wy / dirLen, wz / dirLen);
#endif
    let rgb = max(inputColor(j, viewDir), vec3<f32>(0.0));

    // the over-unity profile peaks at 1 by construction; the defocus rescale is 1 without defocus
    let alpha = select(amp, 1.0, core > 0.0) * sqrt(max(0.0, detPreDoF) / detU);

    let base = i * CACHE_WORDS;
    cache[base + 0u] = bitcast<u32>(screenX);
    cache[base + 1u] = bitcast<u32>(screenY);
    cache[base + 2u] = bitcast<u32>(cov11 * invDet);
    cache[base + 3u] = bitcast<u32>(-cov01 * invDet);
    cache[base + 4u] = bitcast<u32>(cov00 * invDet);
${
    precision === 'f32'
        ? /* wgsl */ `
    cache[base + 5u] = bitcast<u32>(radius);
    cache[base + 6u] = bitcast<u32>(core);
    cache[base + 7u] = bitcast<u32>(alpha);
    cache[base + 8u] = bitcast<u32>(rgb.x);
    cache[base + 9u] = bitcast<u32>(rgb.y);
    cache[base + 10u] = bitcast<u32>(rgb.z);`
        : /* wgsl */ `
    cache[base + 5u] = pack2x16float(vec2<f32>(radius, core));
    cache[base + 6u] = pack2x16float(rgb.xy);
    cache[base + 7u] = pack2x16float(vec2<f32>(rgb.z, alpha));`
}

#ifdef SORT_RADIAL
    // distance from the eye (always for equirect): from the world-space
    // offset, as the depth-key pass and the CPU sort key it, so every tier
    // orders near-equal distances alike
    keys[i] = sortableKey(wx * wx + wy * wy + wz * wz);
#else
    keys[i] = sortableKey(cz);
#endif
}
`;

export { quadCacheWords, quadProjectWgsl, type QuadCachePrecision };
