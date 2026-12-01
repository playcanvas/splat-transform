/**
 * The rasterizer's own {@link GaussianInput} code: gaussians held as a
 * source's `position`, `geometric` and `color` layers are stored (3, 8 and
 * 3 + SH floats per gaussian), in storage buffers the scene tiers upload.
 *
 * SH evaluation is selected by the `SH_BAND_n` defines and reads
 * `COEFFS_PER_CHANNEL` coefficients per channel, channel-major.
 *
 * @param firstBinding - Binding of the position layer; geometric and colour follow.
 * @param coeffsPerChannel - Per-channel SH coefficient count (0/3/8/15/24).
 * @param antialiased - The scene was trained with anti-aliasing.
 * @returns WGSL source.
 */
const layerInputWgsl = (firstBinding: number, coeffsPerChannel: number, antialiased: boolean) => /* wgsl */ `
@group(0) @binding(${firstBinding}) var<storage, read> position: array<f32>;
@group(0) @binding(${firstBinding + 1}) var<storage, read> geometric: array<f32>;
@group(0) @binding(${firstBinding + 2}) var<storage, read> color: array<f32>;

const COEFFS_PER_CHANNEL: u32 = ${coeffsPerChannel}u;
const COLOR_STRIDE_F32: u32 = ${3 + 3 * coeffsPerChannel}u;
const LAYER_ANTIALIASED: bool = ${antialiased};

fn attr(c: u32, s: u32) -> f32 {
    if (c < 3u) { return position[s * 3u + c]; }
    if (c < 11u) { return geometric[s * 8u + (c - 3u)]; }
    return color[s * COLOR_STRIDE_F32 + (c - 11u)];
}

fn shc(k: u32, s: u32) -> f32 {
    return color[s * COLOR_STRIDE_F32 + 3u + k];
}

const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2_0: f32 = 1.0925484305920792;
const SH_C2_1: f32 = -1.0925484305920792;
const SH_C2_2: f32 = 0.31539156525252005;
const SH_C2_3: f32 = -1.0925484305920792;
const SH_C2_4: f32 = 0.5462742152960396;
const SH_C3_0: f32 = -0.5900435899266435;
const SH_C3_1: f32 = 2.890611442640554;
const SH_C3_2: f32 = -0.4570457994644658;
const SH_C3_3: f32 = 0.3731763325901154;
const SH_C3_4: f32 = -0.4570457994644658;
const SH_C3_5: f32 = 1.445305721320277;
const SH_C3_6: f32 = -0.5900435899266435;
const SH_C4_0: f32 = 2.5033429417967046;
const SH_C4_1: f32 = -1.7701307697799304;
const SH_C4_2: f32 = 0.9461746957575601;
const SH_C4_3: f32 = -0.6690465435572892;
const SH_C4_4: f32 = 0.10578554691520431;
const SH_C4_5: f32 = -0.6690465435572892;
const SH_C4_6: f32 = 0.47308734787878004;
const SH_C4_7: f32 = -1.7701307697799304;
const SH_C4_8: f32 = 0.6258357354491761;

fn inputCenter(j: u32) -> vec4<f32> {
    return vec4<f32>(position[j * 3u], position[j * 3u + 1u], position[j * 3u + 2u], 1.0);
}

fn inputGaussian(j: u32) -> InputGaussian {
    var g: InputGaussian;
    g.center = vec3<f32>(attr(0u, j), attr(1u, j), attr(2u, j));
    g.valid = true;
    g.rotation = vec4<f32>(attr(3u, j), attr(4u, j), attr(5u, j), attr(6u, j));
    g.scale = vec3<f32>(exp(attr(7u, j)), exp(attr(8u, j)), exp(attr(9u, j)));
    g.transform = INPUT_IDENTITY;
    // the slot holds true opacity A (it may exceed 1)
    g.opacity = attr(10u, j);
    g.antialiased = LAYER_ANTIALIASED;
    return g;
}

fn inputColor(j: u32, dir: vec3<f32>) -> vec3<f32> {
    let s = j;
    let dirX = dir.x;
    let dirY = dir.y;
    let dirZ = dir.z;
    var cR = SH_C0 * attr(11u, s);
    var cG = SH_C0 * attr(12u, s);
    var cB = SH_C0 * attr(13u, s);

#ifdef SH_BAND_1
    #include "shBand1"
#endif
#ifdef SH_BAND_2
    #include "shBand2"
#endif
#ifdef SH_BAND_3
    #include "shBand3"
#endif
#ifdef SH_BAND_4
    #include "shBand4"
#endif

    return vec3<f32>(cR + 0.5, cG + 0.5, cB + 0.5);
}
`;

export { layerInputWgsl };
