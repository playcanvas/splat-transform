import { Vec3 } from 'playcanvas';

/**
 * Camera projection mode for headless splat rendering.
 *
 * - `pinhole` — standard perspective projection with `fovY` as the
 *   vertical field of view. Splats are culled by camera-space `cz <= near`.
 * - `equirect` — full 360° × 180° equirectangular panorama from the
 *   camera position. `fovY` is unused (the projection covers the entire
 *   sphere); `width` must equal `2 × height` (standard 2:1 panorama
 *   aspect). Splats are culled by radial distance `r <= near`.
 * - `ortho` — orthographic (parallel) projection, `orthoHeight` world
 *   units from the image centre to its top edge. `fovY` is unused. Splats
 *   are culled by camera-space `cz <= near`; `near` may be zero or
 *   negative, so a camera inside the scene still sees what is behind it.
 *
 * For both modes the `right`/`down`/`forward` basis derived from
 * `position`, `target`, and `up` defines the orientation. In equirect
 * mode, image-x = 0 maps to azimuth -π (behind the camera, left edge)
 * and image-x = width/2 maps to the forward direction; image-y = 0 is
 * the zenith and image-y = height is the nadir.
 */
type Projection = 'pinhole' | 'equirect' | 'ortho';

/**
 * Parameters describing a camera for headless splat rendering.
 *
 * Convention: PlayCanvas right-handed, Y-up world. Camera-space axes are
 * `right` (image x increases), `down` (image y increases), `forward`
 * (positive depth in front of the camera). The basis is built from a
 * `target - eye` direction plus a world-up vector and assumes the camera
 * looks roughly opposite the world up's perpendicular plane in a
 * PlayCanvas-style scene (so e.g. camera at +Z looking at the origin
 * places world `+X` on the right of the image).
 */
type RenderCamera = {
    /**
     * Projection mode. Defaults to `'pinhole'` if omitted — back-compatible
     * with callers (JS, or TS compiled against the pre-equirect type) that
     * don't know the field exists.
     */
    projection?: Projection;
    /** Camera position in world space. */
    position: Vec3;
    /** Point the camera looks at, in world space. */
    target: Vec3;
    /** World-space up vector (used to define camera roll). */
    up: Vec3;
    /** Vertical field of view in radians. Used only for `pinhole` projection. */
    fovY: number;
    /** Half the image height in world units. Used only for `ortho` projection. */
    orthoHeight?: number;
    /** Output image width in pixels. Equirect requires `width === 2 × height`. */
    width: number;
    /** Output image height in pixels. */
    height: number;
    /** Near clipping distance in world units. For pinhole and ortho, splats with `cz <= near` are culled; for equirect, splats with radial `r <= near`. */
    near: number;
    /** Horizontal shift of the projected image in pixels. Pinhole only. */
    offsetX?: number;
    /** Vertical shift of the projected image in pixels. Pinhole only. */
    offsetY?: number;
    /**
     * Camera-space Z of the focus plane in world units. Pinhole only;
     * ignored for equirect. Used by aperture sampling and by the
     * covariance-dilation approximation when `apertureScale > 0`.
     */
    focusDistance?: number;
    /**
     * Approximate DoF strength as a pixel-space scalar: Gaussian sigma in pixels
     * when `|1 − focusDistance/cz| = 1`. Pinhole only; ignored for
     * equirect. Default `0` disables defocus.
     */
    apertureScale?: number;
};

/**
 * Derived camera basis and intrinsics in the conventions described on
 * RenderCamera. The 3x3 view rotation rows are (right, down, forward); the
 * translation is -R * eye. Focal lengths are in pixel units.
 */
type CameraBasis = {
    /** Eye position (copy of camera.position). */
    eye: Vec3;
    /** Camera-space +X axis in world coords (rightward in image). */
    right: Vec3;
    /** Camera-space +Y axis in world coords (downward in image). */
    down: Vec3;
    /** Camera-space +Z axis in world coords (into the scene). */
    forward: Vec3;
    /** Horizontal focal length in pixels (pixels per world unit for ortho). */
    focalX: number;
    /** Vertical focal length in pixels (pixels per world unit for ortho). */
    focalY: number;
    /** Projection shift in pixels, for off-axis pinhole views. */
    offsetX?: number;
    offsetY?: number;
};

const sub = (a: Vec3, b: Vec3) => new Vec3(a.x - b.x, a.y - b.y, a.z - b.z);
const cross = (a: Vec3, b: Vec3) => new Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
const normalize = (v: Vec3): Vec3 => {
    const len = Math.hypot(v.x, v.y, v.z);
    if (len === 0) return new Vec3(0, 0, 0);
    return new Vec3(v.x / len, v.y / len, v.z / len);
};

const buildCameraBasis = (camera: RenderCamera): CameraBasis => {
    const forward = normalize(sub(camera.target, camera.position));
    if (forward.x === 0 && forward.y === 0 && forward.z === 0) {
        throw new Error('Camera target equals camera position');
    }

    // right = forward × up_world (image x increases to the right).
    // For a PlayCanvas-style camera at +Z looking toward the origin (forward
    // pointing in world -Z), this yields right = world +X, so world +X
    // appears on the right side of the image. The opposite ordering would
    // be correct for a CV-style camera looking down +Z; we choose this one
    // because the renderer always consumes PlayCanvas-identity-space data.
    let right = cross(forward, camera.up);
    if (right.x === 0 && right.y === 0 && right.z === 0) {
        throw new Error('Camera up vector is parallel to view direction');
    }
    right = normalize(right);

    // down = forward × right (image y increases downward)
    const down = cross(forward, right);

    // Pinhole focal lengths (pixels). Equirect ignores these — the
    // equirect shader path derives its scale from imageWidth/Height
    // directly — so we leave them at zero rather than evaluating
    // `tan(fovY/2)`, which is meaningless when the caller has no FOV
    // to provide.
    let focalX = 0;
    let focalY = 0;
    // Default to pinhole when projection is omitted — keeps existing JS
    // callers (no TS type-checking against the new field) working.
    const projection = camera.projection ?? 'pinhole';
    if (projection === 'pinhole') {
        const halfTanY = Math.tan(camera.fovY * 0.5);
        focalY = (camera.height * 0.5) / halfTanY;
        focalX = focalY;
    } else if (projection === 'ortho') {
        if (!(camera.orthoHeight! > 0)) {
            throw new Error(`Invalid orthoHeight: ${camera.orthoHeight}. Must be > 0 for an ortho camera.`);
        }
        focalY = (camera.height * 0.5) / camera.orthoHeight!;
        focalX = focalY;
    }

    return {
        eye: new Vec3(camera.position.x, camera.position.y, camera.position.z),
        right,
        down,
        forward,
        focalX,
        focalY,
        offsetX: camera.offsetX ?? 0,
        offsetY: camera.offsetY ?? 0
    };
};

/**
 * Offset a pinhole camera to a point of its lens: a parallel, off-axis view
 * whose projection shift keeps every point on the focus plane at the same
 * image position, so averaging such views over the lens integrates
 * defocus. `(x, y)` is the point in the unit disc, along the camera's
 * right and down axes; `radius` scales it to the lens radius in scene
 * units.
 *
 * @param camera - Pinhole camera with a positive focusDistance.
 * @param radius - Lens radius in scene units.
 * @param x - Lens point along the camera's right axis, in [-1, 1].
 * @param y - Lens point along the camera's down axis, in [-1, 1].
 * @param basis - The camera's basis, if already built.
 * @returns The offset camera.
 */
const lensCamera = (
    camera: RenderCamera,
    radius: number,
    x: number,
    y: number,
    basis = buildCameraBasis(camera)
): RenderCamera => {
    const ox = x * radius;
    const oy = y * radius;
    const offset = basis.right.clone().mulScalar(ox).add(basis.down.clone().mulScalar(oy));
    return {
        ...camera,
        position: camera.position.clone().add(offset),
        target: camera.target.clone().add(offset),
        offsetX: (camera.offsetX ?? 0) + (basis.focalX * ox) / camera.focusDistance!,
        offsetY: (camera.offsetY ?? 0) + (basis.focalY * oy) / camera.focusDistance!,
        apertureScale: 0
    };
};

/**
 * Points of the unit disc that sample a circular lens evenly: each point
 * takes the midpoint of its share of the disc area along a golden-angle
 * spiral, in opposite pairs, with an equilateral triple first when the
 * count is odd, so the set is centered and has the uniform disc's second
 * moment.
 *
 * @param samples - Positive number of points.
 * @returns `[x0, y0, x1, y1, ...]`, the triple (if any) first, then the pairs.
 * @ignore
 */
const aperturePoints = (samples: number): Float64Array => {
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    const triple = samples > 1 && samples % 2 !== 0 ? 3 : 0;
    const points = new Float64Array(samples * 2);
    for (let i = 0; i < samples; i++) {
        const pair = Math.floor((i - triple) / 2);
        const area = i < triple ? 1.5 : triple + 2 * pair + 1;
        const r = samples === 1 ? 0 : Math.sqrt(area / samples);
        const angle = i < triple ? (i * 2 * Math.PI) / 3 : pair * goldenAngle;
        const sign = i < triple || (i - triple) % 2 === 0 ? 1 : -1;
        points[i * 2] = sign * r * Math.cos(angle);
        points[i * 2 + 1] = sign * r * Math.sin(angle);
    }
    return points;
};

/**
 * Sample a circular lens with parallel, off-axis pinhole views. Projection
 * shifts keep every point on the focus plane at the same image position.
 *
 * @param camera - Pinhole camera with a positive focusDistance.
 * @param radius - Lens radius in scene units.
 * @param samples - Positive number of equally weighted aperture samples.
 * @returns Views to composite separately and average in floating point.
 * @ignore
 */
const buildApertureCameras = (camera: RenderCamera, radius: number, samples: number): RenderCamera[] => {
    const basis = buildCameraBasis(camera);
    const points = aperturePoints(samples);
    return Array.from({ length: samples }, (_, i) =>
        lensCamera(camera, radius, points[i * 2], points[i * 2 + 1], basis)
    );
};

export {
    type Projection,
    type RenderCamera,
    type CameraBasis,
    aperturePoints,
    buildCameraBasis,
    buildApertureCameras,
    lensCamera
};
