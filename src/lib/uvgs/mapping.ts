/**
 * UVGS spherical / equirectangular mapping helpers.
 *
 * Pixel formulas follow the released UVGS mapping functions: spherical uses
 * the axis remap `(x, y, z) → (z, y, x)` and `round`; equirectangular maps
 * lat-lon onto `[0, W-1] × [0, H-1]`.
 */

type UvPixel = {
    row: number;
    col: number;
};

type UvgsHit = {
    row: number;
    col: number;
    index: number;
    opacity: number;
};

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

/**
 * Project a PLY-space point onto a spherical UV map.
 *
 * @param x - PLY x.
 * @param y - PLY y.
 * @param z - PLY z.
 * @param height - Map height in pixels.
 * @param width - Map width in pixels.
 * @returns The pixel, or `null` if rounding lands outside the map.
 */
const sphericalPixel = (x: number, y: number, z: number, height: number, width: number): UvPixel | null => {
    // Reference remap: x = z1, y = y1, z = x1
    const sx = z;
    const sy = y;
    const sz = x;
    const r = Math.sqrt(sx * sx + sy * sy + sz * sz) + 1e-12;
    const theta = Math.atan2(sy, sx);
    const phi = Math.acos(clamp(sz / r, -1, 1));
    const thetaDeg = (theta * 180) / Math.PI + 180;
    const phiDeg = (phi * 180) / Math.PI;
    const col = Math.round((thetaDeg / 360) * width);
    const row = Math.round((phiDeg / 180) * height);
    if (row < 0 || row >= height || col < 0 || col >= width) {
        return null;
    }
    return { row, col };
};

/**
 * Project a PLY-space point onto an equirectangular UV map.
 *
 * @param x - PLY x.
 * @param y - PLY y.
 * @param z - PLY z.
 * @param height - Map height in pixels.
 * @param width - Map width in pixels.
 * @returns The pixel.
 */
const equirectPixel = (x: number, y: number, z: number, height: number, width: number): UvPixel => {
    const r = Math.sqrt(x * x + y * y + z * z) + 1e-12;
    const lon = Math.atan2(y, x);
    const lat = Math.asin(clamp(z / r, -1, 1));
    const u = (lon + Math.PI) / (2 * Math.PI);
    const v = (lat + Math.PI / 2) / Math.PI;
    const col = Math.round(u * (width - 1));
    const row = Math.round(v * (height - 1));
    return { row, col };
};

/**
 * Keep the top-K hits per pixel by opacity.
 *
 * @param hits - Projected Gaussians.
 * @param height - Map height.
 * @param width - Map width.
 * @param layers - K, the number of layers per pixel.
 * @returns `H*W*K` indices, `-1` for empty slots. Layout is row-major, then layer.
 */
const assignTopK = (hits: readonly UvgsHit[], height: number, width: number, layers: number): Int32Array => {
    const buckets: UvgsHit[][] = Array.from({ length: height * width }, (): UvgsHit[] => []);
    for (const hit of hits) {
        if (hit.row < 0 || hit.row >= height || hit.col < 0 || hit.col >= width) continue;
        buckets[hit.row * width + hit.col].push(hit);
    }

    const assigned = new Int32Array(height * width * layers);
    assigned.fill(-1);
    for (let p = 0; p < buckets.length; p++) {
        const group = buckets[p];
        group.sort((a, b) => b.opacity - a.opacity || a.index - b.index);
        const n = Math.min(layers, group.length);
        for (let k = 0; k < n; k++) {
            assigned[p * layers + k] = group[k].index;
        }
    }
    return assigned;
};

export { assignTopK, equirectPixel, sphericalPixel };
export type { UvgsHit, UvPixel };
