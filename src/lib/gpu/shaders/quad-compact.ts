/**
 * Order-preserving compaction of the quad rasterizer's survivors. The
 * projector writes a depth key for every gaussian at its global index (the
 * sentinel `0xFFFFFFFF` for those it dropped); these passes pack the live
 * keys, with their global indices as the sort payload, into slots in global
 * index order. A stable sort over them then breaks depth ties by index, as
 * the tile rasterizer's sort over every gaussian does, and the result is
 * the same on every run (the projector's per-thread atomics made it depend
 * on scheduling).
 *
 * Three passes over blocks of `COMPACT_BLOCK` gaussians: count the live
 * keys per block, scan the block counts into offsets (one workgroup), then
 * write each live key at its block's offset plus its rank in the block.
 */

/** Gaussians per compaction block: one per thread of a workgroup. */
const COMPACT_BLOCK = 256;

const header = /* wgsl */ `
#include "uniformsStruct"

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

const COMPACT_BLOCK: u32 = ${COMPACT_BLOCK}u;
const INVALID_KEY: u32 = 0xFFFFFFFFu;

fn numBlocks() -> u32 {
    return (uniforms.numSplats + COMPACT_BLOCK - 1u) / COMPACT_BLOCK;
}
`;

/**
 * Live keys per block. Bindings: 0 uniforms; 1 keys (read); 2 blockOffsets
 * (read_write), one count per block.
 *
 * @returns WGSL source.
 */
const quadCountWgsl = () => /* wgsl */ `
${header}
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> blockOffsets: array<u32>;

var<workgroup> live: atomic<u32>;

@compute @workgroup_size(${COMPACT_BLOCK})
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(num_workgroups) numWg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let block = wgId.y * numWg.x + wgId.x;
    if (block >= numBlocks()) { return; }
    if (lid.x == 0u) { atomicStore(&live, 0u); }
    workgroupBarrier();
    let g = block * COMPACT_BLOCK + lid.x;
    if (g < uniforms.numSplats && keys[g] != INVALID_KEY) { atomicAdd(&live, 1u); }
    workgroupBarrier();
    if (lid.x == 0u) { blockOffsets[block] = atomicLoad(&live); }
}
`;

/**
 * Exclusive scan of the block counts into block offsets, in place, by one
 * workgroup; the total goes to `total[0]`. Bindings: 0 uniforms;
 * 1 blockOffsets (read_write); 2 total (read_write).
 *
 * @returns WGSL source.
 */
const quadScanWgsl = () => /* wgsl */ `
${header}
@group(0) @binding(1) var<storage, read_write> blockOffsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> total: array<u32>;

const THREADS: u32 = 256u;
var<workgroup> partial: array<u32, THREADS>;

@compute @workgroup_size(THREADS)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let count = numBlocks();
    let per = (count + THREADS - 1u) / THREADS;
    let start = tid * per;
    var sum = 0u;
    for (var k = 0u; k < per; k = k + 1u) {
        let idx = start + k;
        if (idx < count) { sum = sum + blockOffsets[idx]; }
    }
    partial[tid] = sum;
    workgroupBarrier();
    for (var off = 1u; off < THREADS; off = off << 1u) {
        var t = 0u;
        if (tid >= off) { t = partial[tid - off]; }
        workgroupBarrier();
        partial[tid] = partial[tid] + t;
        workgroupBarrier();
    }
    var run = partial[tid] - sum;
    for (var k = 0u; k < per; k = k + 1u) {
        let idx = start + k;
        if (idx < count) {
            let c = blockOffsets[idx];
            blockOffsets[idx] = run;
            run = run + c;
        }
    }
    if (tid == THREADS - 1u) { total[0] = partial[tid]; }
}
`;

/**
 * Writes each live key and its global index at its block offset plus its
 * rank among the block's live keys. Bindings: 0 uniforms; 1 keys (read);
 * 2 blockOffsets (read); 3 compactKeys (read_write); 4 compactIndices
 * (read_write).
 *
 * @returns WGSL source.
 */
const quadCompactWgsl = () => /* wgsl */ `
${header}
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> blockOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> compactKeys: array<u32>;
@group(0) @binding(4) var<storage, read_write> compactIndices: array<u32>;

var<workgroup> rank: array<u32, COMPACT_BLOCK>;

@compute @workgroup_size(${COMPACT_BLOCK})
fn main(
    @builtin(workgroup_id) wgId: vec3<u32>,
    @builtin(num_workgroups) numWg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let block = wgId.y * numWg.x + wgId.x;
    if (block >= numBlocks()) { return; }
    let tid = lid.x;
    let g = block * COMPACT_BLOCK + tid;
    var key = INVALID_KEY;
    if (g < uniforms.numSplats) { key = keys[g]; }
    let flag = select(0u, 1u, key != INVALID_KEY);
    rank[tid] = flag;
    workgroupBarrier();
    // inclusive scan of the live flags: rank[tid] - 1 is the key's rank in the block
    for (var off = 1u; off < COMPACT_BLOCK; off = off << 1u) {
        var t = 0u;
        if (tid >= off) { t = rank[tid - off]; }
        workgroupBarrier();
        rank[tid] = rank[tid] + t;
        workgroupBarrier();
    }
    if (flag == 1u) {
        let slot = blockOffsets[block] + rank[tid] - 1u;
        compactKeys[slot] = key;
        compactIndices[slot] = g;
    }
}
`;

export { COMPACT_BLOCK, quadCountWgsl, quadScanWgsl, quadCompactWgsl };
