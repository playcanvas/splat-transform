/**
 * Depth sort keys for the scene rasterizer: dispatched once per input part,
 * one thread per gaussian, reading its centre through the input contract
 * (`inputCenter`) and writing a u32 key at its global index
 * `partBase + j`, whose unsigned order is the front-to-back order of the
 * streamed-cpu tier's CPU sort.
 *
 * - pinhole and ortho: camera-space depth `forward · (p − eye)`;
 * - equirect: radial distance squared (monotone in the distance).
 *
 * Gaussians the project shader will invalidate (dropped by the input,
 * behind the near plane, or with a NaN position) get the largest key and
 * sort to the tail; the visible ones are counted into `visibleCount`, so a
 * caller streaming attributes in sorted order can stop at the last visible
 * one. The near tests are the project shader's, so the two agree. A stable
 * radix sort over these keys with identity payload breaks ties by global
 * index, exactly as the CPU sort does by row.
 *
 * Bindings: 0 uniforms; 1 sortKeys (read_write), one key per gaussian;
 * 2 visibleCount (read_write), a single u32 the caller zeroes before the
 * first part; the input's bindings from 3.
 *
 * @param inputWgsl - The input's WGSL, its bindings starting at binding 3.
 * @returns WGSL source.
 */
const depthKeysWgsl = (inputWgsl: string): string => /* wgsl */ `
#include "uniformsStruct"
#include "inputContract"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read_write> sortKeys: array<u32>;
@group(0) @binding(2) var<storage, read_write> visibleCount: atomic<u32>;

${inputWgsl}

var<workgroup> wgVisible: atomic<u32>;

// Map an f32 to a u32 that sorts unsigned in the float's numeric order:
// flip the sign bit of non-negative values, every bit of negative ones.
fn sortableKey(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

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
        let center = inputCenter(j);
        let posX = center.x;
        let posY = center.y;
        let posZ = center.z;
        let wx = posX - uniforms.eyeX;
        let wy = posY - uniforms.eyeY;
        let wz = posZ - uniforms.eyeZ;
        var visible = false;
        var depth = 0.0;

#ifdef PROJECTION_EQUIRECT
        let r2 = wx * wx + wy * wy + wz * wz;
        visible = r2 > uniforms.near * uniforms.near;
        depth = r2;
#else
        let cz = uniforms.forwardX * wx + uniforms.forwardY * wy + uniforms.forwardZ * wz;
        visible = cz > uniforms.near;
        depth = cz;
#endif
#ifdef SORT_RADIAL
        depth = wx * wx + wy * wy + wz * wz;
#endif

        var key = 0xFFFFFFFFu;
        if (visible && center.w > 0.0) {
            key = sortableKey(depth);
            atomicAdd(&wgVisible, 1u);
        }
        sortKeys[uniforms.partBase + j] = key;
    }

    workgroupBarrier();
    if (lid.x == 0u) {
        let n = atomicLoad(&wgVisible);
        if (n > 0u) { atomicAdd(&visibleCount, n); }
    }
}
`;

export { depthKeysWgsl };
