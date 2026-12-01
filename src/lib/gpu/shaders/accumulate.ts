/** Error histogram bins per output level (LSB of the 8-bit output). */
const ERROR_BINS_PER_LSB = 4;

/** Error histogram bins; the last one also counts every larger error. */
const ERROR_BINS = 128;

const srgbWgsl = /* wgsl */ `
fn decodeSRGB(color: vec3<f32>) -> vec3<f32> {
    return select(pow((color + 0.055) / 1.055, vec3<f32>(2.4)), color / 12.92, color <= vec3<f32>(0.04045));
}

fn encodeSRGB(color: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(color, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * color, color <= vec3<f32>(0.0031308));
}
`;

/**
 * Integrates aperture and shutter samples in premultiplied linear light.
 * Each sample reconstructs the splats' gamma-space colours, converts them
 * to linear and adds them into one of two accumulators: the
 * `sampleTarget` uniform picks A or B, and an accumulator that holds no
 * samples yet (`countA` / `countB` of 0) is overwritten instead of added
 * to, so nothing needs clearing between frames. A fixed sample count uses
 * A only; adaptive sampling alternates two independent sample streams so
 * their disagreement estimates the frame's error (see `errorEstimateWgsl`).
 *
 * @returns WGSL source for the accumulate compute shader.
 */
const accumulateWgsl = () => /* wgsl */ `
#include "uniformsStruct"
#include "constants"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> runningState: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> accumA: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> accumB: array<vec4<f32>>;

${srgbWgsl}

@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    if (wgId.x >= uniforms.groupTilesX || wgId.y >= uniforms.groupTilesY) { return; }

    let localPixelX = wgId.x * TILE_SIZE + lid.x;
    let localPixelY = wgId.y * TILE_SIZE + lid.y;
    let groupPixelW = uniforms.groupTilesX * TILE_SIZE;

    let pixelIdx = localPixelY * groupPixelW + localPixelX;
    let state = runningState[pixelIdx];

    let color = state.rgb + state.a * uniforms.bgA * vec3<f32>(uniforms.bgR, uniforms.bgG, uniforms.bgB);
    let alphaOut = (1.0 - state.a) + state.a * uniforms.bgA;
    let straightColor = color / max(alphaOut, 1e-8);
    let slice = vec4<f32>(decodeSRGB(max(straightColor, vec3<f32>(0.0))) * alphaOut, alphaOut);

    if (uniforms.sampleTarget == 0u) {
        accumA[pixelIdx] = select(accumA[pixelIdx], vec4<f32>(0.0), uniforms.countA == 0u) + slice;
    } else {
        accumB[pixelIdx] = select(accumB[pixelIdx], vec4<f32>(0.0), uniforms.countB == 0u) + slice;
    }
}
`;

/**
 * Packs the mean of every accumulated sample, A's `countA` and B's
 * `countB`, to RGBA8: the linear premultiplied mean is encoded once, so
 * highlights above one between samples survive and the frame quantizes
 * once.
 *
 * @returns WGSL source for the resolve compute shader.
 */
const resolveWgsl = () => /* wgsl */ `
#include "uniformsStruct"
#include "constants"
#include "packRGBA8"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> accumA: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> accumB: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

${srgbWgsl}

@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    if (wgId.x >= uniforms.groupTilesX || wgId.y >= uniforms.groupTilesY) { return; }

    let localPixelX = wgId.x * TILE_SIZE + lid.x;
    let localPixelY = wgId.y * TILE_SIZE + lid.y;
    let groupPixelW = uniforms.groupTilesX * TILE_SIZE;
    let pixelIdx = localPixelY * groupPixelW + localPixelX;

    var sum = vec4<f32>(0.0);
    if (uniforms.countA > 0u) { sum = sum + accumA[pixelIdx]; }
    if (uniforms.countB > 0u) { sum = sum + accumB[pixelIdx]; }
    let mean = sum / f32(uniforms.countA + uniforms.countB);
    output[pixelIdx] = packRGBA8(vec4<f32>(encodeSRGB(mean.rgb / max(mean.a, 1e-8)), mean.a));
}
`;

/**
 * Histograms the estimated per-pixel error of an adaptive frame. A and B
 * hold two independent sample streams of the same frame; each pixel's
 * error estimate is half the largest difference between their means over
 * the output channels, measured as the output would show it (sRGB-encoded,
 * premultiplied by alpha) in 8-bit levels. Pixels outside the image are
 * skipped. Bin `k` counts errors in `[k, k + 1) / ERROR_BINS_PER_LSB`
 * levels; the last bin also counts every larger error.
 *
 * @returns WGSL source for the error-estimate compute shader.
 */
const errorEstimateWgsl = () => /* wgsl */ `
#include "uniformsStruct"
#include "constants"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> accumA: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> accumB: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> histogram: array<atomic<u32>>;

${srgbWgsl}

const ERROR_BINS: u32 = ${ERROR_BINS}u;
const ERROR_BINS_PER_LSB: f32 = ${ERROR_BINS_PER_LSB}.0;

// the output a mean would pack to, premultiplied, in 8-bit levels
fn shown(sum: vec4<f32>, count: u32) -> vec4<f32> {
    let mean = sum / f32(count);
    let a = mean.a;
    return vec4<f32>(encodeSRGB(mean.rgb / max(a, 1e-8)) * a, a) * 255.0;
}

@compute @workgroup_size(TILE_SIZE, TILE_SIZE, 1)
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    if (wgId.x >= uniforms.groupTilesX || wgId.y >= uniforms.groupTilesY) { return; }

    let localPixelX = wgId.x * TILE_SIZE + lid.x;
    let localPixelY = wgId.y * TILE_SIZE + lid.y;
    if (uniforms.groupPixelOriginX + localPixelX >= uniforms.imageWidth ||
        uniforms.groupPixelOriginY + localPixelY >= uniforms.imageHeight) { return; }
    let groupPixelW = uniforms.groupTilesX * TILE_SIZE;
    let pixelIdx = localPixelY * groupPixelW + localPixelX;

    let d = abs(shown(accumA[pixelIdx], uniforms.countA) - shown(accumB[pixelIdx], uniforms.countB));
    let error = 0.5 * max(max(d.r, d.g), max(d.b, d.a));
    let bin = min(ERROR_BINS - 1u, u32(error * ERROR_BINS_PER_LSB));
    atomicAdd(&histogram[bin], 1u);
}
`;

export { accumulateWgsl, resolveWgsl, errorEstimateWgsl, ERROR_BINS, ERROR_BINS_PER_LSB };
