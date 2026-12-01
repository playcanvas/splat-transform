/**
 * The opening of a per-pixel pass's `main` (workgroups of TILE_SIZE²
 * threads over the active group's tiles): returns for workgroups past the
 * group, then defines the thread's pixel in the group, `localPixelX` and
 * `localPixelY`, and its index in group-sized buffers, `pixelIdx`. Included
 * inside `main`, which takes `wgId` and `lid`.
 */
const groupPixel = /* wgsl */ `
    if (wgId.x >= uniforms.groupTilesX || wgId.y >= uniforms.groupTilesY) { return; }
    let localPixelX = wgId.x * TILE_SIZE + lid.x;
    let localPixelY = wgId.y * TILE_SIZE + lid.y;
    let pixelIdx = localPixelY * uniforms.groupTilesX * TILE_SIZE + localPixelX;
`;

export { groupPixel };
