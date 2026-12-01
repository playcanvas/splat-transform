import type { BindStorageBufferFormat, BindTextureFormat, Compute } from 'playcanvas';

/**
 * WGSL declarations every input's code can use: the record `inputGaussian`
 * returns. Included ahead of the input's own WGSL.
 *
 * @ignore
 */
const inputContractWgsl = /* wgsl */ `
struct InputGaussian {
    // world-space centre
    center: vec3<f32>,
    // false drops the gaussian (deleted, hidden, or otherwise not drawn)
    valid: bool,
    // rotation quaternion (w, x, y, z); need not be normalized, zero length drops the gaussian
    rotation: vec4<f32>,
    // scale per axis (linear, not log)
    scale: vec3<f32>,
    // linear map applied over the rotated and scaled gaussian: its world
    // covariance is (transform · R · S)(transform · R · S)ᵀ. The identity for
    // gaussians stored in world space; an instance's 3×3 world matrix otherwise,
    // which may scale unevenly or shear
    transform: mat3x3<f32>,
    // true opacity in [0, 1], or above 1 for merged gaussians (drawn with the over-unity profile)
    opacity: f32,
    // trained with anti-aliasing: drawn with the training filter and opacity compensation
    antialiased: bool,
}

const INPUT_IDENTITY: mat3x3<f32> = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
`;

/** A binding an input adds to the rasterizer's depth-key and project shaders. */
type GaussianInputBinding = BindStorageBufferFormat | BindTextureFormat;

/**
 * One part of a {@link GaussianInput}: a run of gaussians that share their
 * GPU resources, such as one layer of an editor scene. The rasterizer keys
 * and projects each part in its own dispatch and composites every part
 * together in one depth order.
 */
type GaussianInputPart = {
    /** Gaussians in this part; local indices run from 0 to `count - 1`. */
    count: number;
    /**
     * Bind this part's resources to a compute created with the input's
     * bindings. Called once per compute, before the first render.
     */
    bind: (compute: Compute) => void;
};

/**
 * Gaussians the rasterizer reads from GPU resources owned by the caller,
 * so nothing is copied: the caller's buffers and textures are bound
 * straight into the depth-key and project shaders.
 *
 * `wgsl(firstBinding)` declares the input's bindings in group 0 from
 * `firstBinding` on, in the order `bindings()` lists them, and defines:
 *
 * - `fn inputCenter(j: u32) -> vec4<f32>`: the world-space centre of local
 *   gaussian `j` of the part being processed, with `w > 0` when it is drawn.
 *   It must agree with `inputGaussian(j).center` and `.valid` bit for bit.
 * - `fn inputGaussian(j: u32) -> InputGaussian`: the gaussian's geometry and
 *   opacity (see the struct above; `INPUT_IDENTITY` is the identity
 *   `transform`).
 * - `fn inputColor(j: u32, dir: vec3<f32>) -> vec3<f32>`: its gamma-space
 *   colour seen along the world-space unit direction `dir` (from the eye to
 *   the gaussian), before clamping: `0.5 + SH_C0 · f_dc` plus the higher
 *   bands for a standard 3DGS scene.
 *
 * Per-part values the functions need (a transform, a texture width) belong
 * in the part's own resources, since every part shares the shader.
 */
type GaussianInput = {
    /** The input's WGSL, with its bindings starting at `firstBinding`. */
    wgsl: (firstBinding: number) => string;
    /** Fresh bind formats for the input's bindings, in binding order (a format can belong to one bind group format only). */
    bindings: () => GaussianInputBinding[];
    /** The gaussians, part by part. */
    parts: GaussianInputPart[];
};

export { inputContractWgsl, type GaussianInput, type GaussianInputBinding, type GaussianInputPart };
