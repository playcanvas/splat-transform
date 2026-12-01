/**
 * Orthographic near-plane cull + parallel screen mapping.
 *
 * Reads:   cx, cy, cz, uniforms.near, uniforms.focalX, uniforms.focalY,
 *          uniforms.imageWidth, uniforms.imageHeight
 * Defines: screenX, screenY
 *
 * `focalX` / `focalY` are pixels per world unit. Splats with cz <= near
 * (or a NaN position) are written invalid and the shader returns; near
 * may be zero or negative, so a camera inside the scene still sees what
 * lies behind its position.
 */
const projectionOrtho = /* wgsl */ `
    if (!(cz > uniforms.near)) { writeInvalid(i); return; }

    let screenX = uniforms.focalX * cx + f32(uniforms.imageWidth) * 0.5 + uniforms.offsetX;
    let screenY = uniforms.focalY * cy + f32(uniforms.imageHeight) * 0.5 + uniforms.offsetY;
`;

export { projectionOrtho };
