/**
 * WGSL helper shared by the depth-key and project passes: maps an f32 to a
 * u32 that sorts unsigned in the float's numeric order (the sign bit of
 * non-negative values flipped, every bit of negative ones).
 */
const sortableKeyWgsl = /* wgsl */ `
fn sortableKey(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
`;

/**
 * Depth sort keys for the scene rasterizer's streamed tier: one thread per
 * gaussian, reading its centre from the resident position layer and
 * writing a u32 key at its index, whose unsigned order is the front-to-back
 * order of the streamed-cpu tier's CPU sort.
 *
 * - pinhole and ortho: camera-space depth `forward · (p − eye)`;
 * - equirect, or a radial sort: distance squared (monotone in the distance).
 *
 * Gaussians behind the near plane get the largest key and sort to the
 * tail; the visible ones are counted into `visibleCount`, so a caller
 * streaming attributes in sorted order can stop at the last visible one.
 * The near tests are the project shader's, so the two agree. A stable radix
 * sort over these keys with identity payload breaks ties by index, exactly
 * as the CPU sort does by row.
 *
 * Bindings: 0 uniforms; 1 sortKeys (read_write), one key per gaussian;
 * 2 visibleCount (read_write), a single u32 the caller zeroes first;
 * 3 position (xyz per gaussian).
 *
 * @returns WGSL source.
 */
const depthKeysWgsl = (): string => /* wgsl */ `
#include "uniformsStruct"
#include "sortableKey"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read_write> sortKeys: array<u32>;
@group(0) @binding(2) var<storage, read_write> visibleCount: atomic<u32>;
@group(0) @binding(3) var<storage, read> position: array<f32>;

var<workgroup> wgVisible: atomic<u32>;

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) numWg: vec3<u32>
) {
    if (lid.x == 0u) { atomicStore(&wgVisible, 0u); }
    workgroupBarrier();

    let j = (wgId.y * numWg.x + wgId.x) * 64u + lid.x;
    if (j < uniforms.chunkSize) {
        // Same expressions as the project shader, so the two agree bit for bit.
        let wx = position[j * 3u] - uniforms.eyeX;
        let wy = position[j * 3u + 1u] - uniforms.eyeY;
        let wz = position[j * 3u + 2u] - uniforms.eyeZ;
        let r2 = wx * wx + wy * wy + wz * wz;

#ifdef PROJECTION_EQUIRECT
        let visible = r2 > uniforms.near * uniforms.near;
#else
        let cz = uniforms.forwardX * wx + uniforms.forwardY * wy + uniforms.forwardZ * wz;
        let visible = cz > uniforms.near;
#endif
#ifdef SORT_RADIAL
        let depth = r2;
#else
        let depth = cz;
#endif

        var key = 0xFFFFFFFFu;
        if (visible) {
            key = sortableKey(depth);
            atomicAdd(&wgVisible, 1u);
        }
        sortKeys[j] = key;
    }

    workgroupBarrier();
    if (lid.x == 0u) {
        let n = atomicLoad(&wgVisible);
        if (n > 0u) { atomicAdd(&visibleCount, n); }
    }
}
`;

export { depthKeysWgsl, sortableKeyWgsl };
