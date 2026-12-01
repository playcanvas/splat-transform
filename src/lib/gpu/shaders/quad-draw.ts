import { constantsChunk } from './chunks/constants';
import { quadCacheWords } from './quad-project';
import type { QuadCachePrecision } from './quad-project';

/** Quads per draw instance: one instance per splat costs too much per-instance overhead. */
const QUADS_PER_INSTANCE = 128;

/**
 * WGSL for the rasterizer's draw: one quad per surviving gaussian (three for
 * equirect, see below), in the order `order` lists their global indices,
 * front to back. The quad spans the footprint's ellipse at `SIGMA_CUTOFF`,
 * its axes derived from the inverse covariance; the fragment stage evaluates
 * the gaussian at the pixel centre from its offset and the inverse
 * covariance, with the profile's floor at the cut-off, the over-unity core,
 * the opacity cap and the minimum alpha, and outputs premultiplied colour.
 * The pipeline blends it front to back into the transmittance form the
 * running state uses: rgb += src × T, T ×= 1 − alpha.
 *
 * The target holds the active group; `origin` places it in the image.
 *
 * Equirect footprints wrap across the ±180° seam: each gaussian draws
 * copies shifted by ±image width, and a pixel keeps only the copy nearest
 * it (its offset wrapped into ±width / 2), so every pixel evaluates a
 * gaussian once against its nearest copy.
 *
 * Raw WGSL (the engine's preprocessor needs an application's program
 * library): group 0 holds the constants, the cache, the order and the
 * survivor count. The draw is indirect, its instance count written on the
 * GPU from the survivor count (see `quadArgsWgsl`), and the vertex stage
 * drops the quads past it in the last instance.
 *
 * @param precision - Cache record precision.
 * @param equirect - Draw the seam copies.
 * @returns WGSL source with `vertexMain` and `fragmentMain`.
 */
const quadDrawWgsl = (precision: QuadCachePrecision, equirect: boolean) => /* wgsl */ `
${constantsChunk}

struct QuadParams {
    imageWidth: f32,
    originX: f32,
    originY: f32,
    groupWidth: f32,
    groupHeight: f32,
    minAlpha: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> quad: QuadParams;
@group(0) @binding(1) var<storage, read> cache: array<u32>;
@group(0) @binding(2) var<storage, read> order: array<u32>;
// the survivors the compaction counted, on the GPU: nothing reads it back
@group(0) @binding(3) var<storage, read> survivors: array<u32>;

const CACHE_WORDS: u32 = ${quadCacheWords(precision)}u;
const COPIES: u32 = ${equirect ? 3 : 1}u;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) center: vec2<f32>,
    // inverse covariance A, B, C and the bounding radius
    @location(1) @interpolate(flat) conic: vec4<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) core: f32,
    @location(4) @interpolate(flat) copy: f32,
}

@vertex
fn vertexMain(@location(0) corner: vec3<f32>, @builtin(instance_index) instance: u32) -> VertexOutput {
    var out: VertexOutput;
    let k = instance * ${QUADS_PER_INSTANCE}u + u32(corner.z);
    let survivor = k / COPIES;
    if (survivor >= survivors[0]) {
        out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    let base = order[survivor] * CACHE_WORDS;
    let center = vec2<f32>(bitcast<f32>(cache[base]), bitcast<f32>(cache[base + 1u]));
    let conic = vec3<f32>(bitcast<f32>(cache[base + 2u]), bitcast<f32>(cache[base + 3u]), bitcast<f32>(cache[base + 4u]));
${
    precision === 'f32'
        ? /* wgsl */ `
    let radius = bitcast<f32>(cache[base + 5u]);
    let core = bitcast<f32>(cache[base + 6u]);
    let alpha = bitcast<f32>(cache[base + 7u]);
    let rgb = vec3<f32>(bitcast<f32>(cache[base + 8u]), bitcast<f32>(cache[base + 9u]), bitcast<f32>(cache[base + 10u]));`
        : /* wgsl */ `
    let radiusCore = unpack2x16float(cache[base + 5u]);
    let radius = radiusCore.x;
    let core = radiusCore.y;
    let rg = unpack2x16float(cache[base + 6u]);
    let ba = unpack2x16float(cache[base + 7u]);
    let alpha = ba.y;
    let rgb = vec3<f32>(rg, ba.x);`
}

    // The quad: the evaluated ellipse (inverse covariance A, B, C) at
    // SIGMA_CUTOFF along its principal axes. The minor axis comes from the
    // inverse covariance's largest eigenvalue mu1, which rounds well; the
    // major axis from the smallest, mu2 = det / mu1, whose determinant loses
    // about eps * kappa of relative accuracy to cancellation on thin
    // footprints (kappa = mu1 / mu2), so it is widened by that bound. The
    // fragment never evaluates past the bounding square (half side r), so
    // neither half extent needs more than its diagonal.
    let midC = 0.5 * (conic.x + conic.z);
    let halfDiff = 0.5 * (conic.x - conic.z);
    let mu1 = midC + sqrt(halfDiff * halfDiff + conic.y * conic.y);
    let mu2 = max((conic.x * conic.z - conic.y * conic.y) / mu1, 1e-30);
    // the eigenvector of mu1 (the minor axis), from the better conditioned of its two forms
    var minorDir = vec2<f32>(conic.y, mu1 - conic.x);
    let other = vec2<f32>(mu1 - conic.z, conic.y);
    if (dot(other, other) > dot(minorDir, minorDir)) {
        minorDir = other;
    }
    let minorLen = length(minorDir);
    minorDir = select(vec2<f32>(1.0, 0.0), minorDir / minorLen, minorLen > 0.0);
    let majorDir = vec2<f32>(-minorDir.y, minorDir.x);
    let reach = radius * 1.4143;
    let widen = sqrt(1.0 + 1e-6 * (mu1 / mu2));
    let axis1 = majorDir * min(SIGMA_CUTOFF * 1.001 * widen / sqrt(mu2), reach);
    let axis2 = minorDir * min(SIGMA_CUTOFF * 1.001 / sqrt(mu1) + 0.01, reach);

    var copyCenter = center;
    var copy = 0.0;
    if (COPIES > 1u) {
        // copies -1, 0, +1 image widths; skip those whose span misses the image
        copy = f32(k % COPIES) - 1.0;
        copyCenter.x = center.x + copy * quad.imageWidth;
        let extentX = abs(axis1.x) + abs(axis2.x);
        if (copyCenter.x + extentX < 0.0 || copyCenter.x - extentX >= quad.imageWidth) {
            out.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
            return out;
        }
    }

    let pixel = copyCenter + corner.x * axis1 + corner.y * axis2 - vec2<f32>(quad.originX, quad.originY);
    out.position = vec4<f32>(pixel.x / quad.groupWidth * 2.0 - 1.0, 1.0 - pixel.y / quad.groupHeight * 2.0, 0.5, 1.0);
    out.center = center;
    out.conic = vec4<f32>(conic, radius);
    out.color = vec4<f32>(rgb, alpha);
    out.core = core;
    out.copy = copy;
    return out;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
    // the pixel centre in image coordinates
    let px = input.position.x + quad.originX;
    let py = input.position.y + quad.originY;
    var dx = px - input.center.x;
    if (COPIES > 1u) {
        // keep this copy only where it is the pixel's nearest: the offset wrapped into ±width / 2
        let half = quad.imageWidth * 0.5;
        var nearest = 0.0;
        if (dx > half) { nearest = 1.0; } else if (dx < -half) { nearest = -1.0; }
        if (nearest != input.copy) { discard; }
        dx = dx - nearest * quad.imageWidth;
    }
    let dy = py - input.center.y;
    let r = input.conic.w;
    if (abs(dx) > r || abs(dy) > r) { discard; }
    let power = -0.5 * (input.conic.x * dx * dx + 2.0 * input.conic.y * dx * dy + input.conic.z * dy * dy);
    if (power > 0.0) { discard; }
    // Subtract GAUSSIAN_FLOOR so alpha reaches 0 exactly at the cut-off
    // instead of clipping at ~1.1%. Over-unity opacity: an opaque core of
    // radius core (a fraction of SIGMA_CUTOFF), the falloff stretched over the rest.
    var prof = exp(power);
    if (input.core > 0.0) {
        let sh = max(0.0, sqrt(-2.0 * power) - input.core * SIGMA_CUTOFF) / (1.0 - input.core);
        prof = exp(-0.5 * sh * sh);
    }
    let alpha = min(OPACITY_CAP, input.color.a * max(0.0, prof - GAUSSIAN_FLOOR));
    if (alpha <= 0.0 || alpha < quad.minAlpha) {
        discard;
    }
    return vec4<f32>(input.color.rgb * alpha, alpha);
}
`;

/**
 * Copies the colour target (premultiplied colour, transmittance in alpha)
 * into the running state the accumulate and finalize passes read, in the
 * active group's pixel layout.
 *
 * @returns WGSL source for the gather compute shader.
 */
const quadGatherWgsl = () => /* wgsl */ `
#include "uniformsStruct"
#include "constants"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var quadColor: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> runningState: array<vec4<f32>>;

@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    if (wgId.x >= uniforms.groupTilesX || wgId.y >= uniforms.groupTilesY) { return; }
    let x = wgId.x * TILE_SIZE + lid.x;
    let y = wgId.y * TILE_SIZE + lid.y;
    runningState[y * uniforms.groupTilesX * TILE_SIZE + x] = textureLoad(quadColor, vec2<i32>(i32(x), i32(y)), 0);
}
`;

/**
 * Turns the survivor count into the pass's GPU-driven arguments, so a pass
 * never waits on a readback: the indexed draw's instance count, and the
 * workgroup counts of the survivor sort's indirect dispatch slots. The slot
 * layout is `ComputeRadixSort#prepareIndirect`'s: `[slotCount, g0, g1, g2]`,
 * each slot three u32 workgroup counts. Bindings: 0 uniforms (`ArgsUniforms`);
 * 1 survivors (read); 2 indirectDrawArgs; 3 indirectDispatchArgs.
 *
 * @returns WGSL source.
 */
const quadArgsWgsl = () => /* wgsl */ `
struct ArgsUniforms {
    drawSlot: u32,
    indexCount: u32,
    sortSlotBase: u32,
    copies: u32,
    sortInfo: vec4<u32>,
}

struct DrawIndexedIndirectArgs {
    indexCount: u32,
    instanceCount: u32,
    firstIndex: u32,
    baseVertex: i32,
    firstInstance: u32,
}

@group(0) @binding(0) var<uniform> uniforms: ArgsUniforms;
@group(0) @binding(1) var<storage, read> survivors: array<u32>;
@group(0) @binding(2) var<storage, read_write> indirectDrawArgs: array<DrawIndexedIndirectArgs>;
@group(0) @binding(3) var<storage, read_write> indirectDispatchArgs: array<u32>;

fn writeDispatchSlot(slot: u32, count: u32, granularity: u32) {
    indirectDispatchArgs[slot * 3u + 0u] = (count + granularity - 1u) / granularity;
    indirectDispatchArgs[slot * 3u + 1u] = 1u;
    indirectDispatchArgs[slot * 3u + 2u] = 1u;
}

@compute @workgroup_size(1)
fn main() {
    let count = survivors[0];
    indirectDrawArgs[uniforms.drawSlot] = DrawIndexedIndirectArgs(
        uniforms.indexCount,
        (count * uniforms.copies + ${QUADS_PER_INSTANCE}u - 1u) / ${QUADS_PER_INSTANCE}u,
        0u,
        0,
        0u
    );
    let info = uniforms.sortInfo;
    for (var k = 0u; k < info.x; k = k + 1u) {
        writeDispatchSlot(uniforms.sortSlotBase + k, count, info[k + 1u]);
    }
}
`;

export { quadArgsWgsl, quadDrawWgsl, quadGatherWgsl, QUADS_PER_INSTANCE };
