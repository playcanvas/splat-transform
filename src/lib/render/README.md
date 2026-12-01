# Rendering: state and remaining work

Notes for the frame renderer (`render/`, `gpu/gpu-scene-rasterizer.ts`, `gpu/gaussian-input.ts`, `writers/write-image.ts`). Written 2026-09-18 at the end of the speed round, updated 2026-09-19 as the depth sort, slice accumulation, encode, source-native upload and streamed tiers landed, rewritten 2026-11-30 for per-part GPU input, the orthographic projection and adaptive sampling, and again the same day when the tile-binned compute rasterizer was replaced by projected quads drawn with hardware blending. The analytic (`erf`) motion blur these notes once described was removed on 2026-09-20 (`e4435fc`; `976380a` is the last commit with it): it composited time-averaged alphas in one depth order, which leaks background and shows sharp copies on fast motion over dense surfaces.

## How a frame renders today

Two renderers share one rasterizer:

- **`SceneRenderer`** renders a `ChunkSource`. The image writer is chunk-native: `writeSource` hands it the source and a pool, nothing is materialized, and the camera is moved into the source's space instead of baking the scene into the camera's.
- **`GaussianRenderer`** renders gaussians that live in the caller's GPU resources, such as an editor's textures, without copying them (see below).

`SceneRenderer` picks one of three tiers at `upload()`, the first that fits the device's storage-binding limit and the caller's budget (`--resident-budget`), falling to the next if the device refuses the allocation:

- **Resident.** The source's LOD 0 layers are uploaded once, as stored (position 12 B, geometric 32 B, colour 12 B plus SH per gaussian): each chunk is a raw copy into three layer buffers, no CPU de-interleave. A render sends only the camera.
- **Streamed, GPU sort.** Only the position layer stays resident. Per pass the GPU sorts every gaussian by depth (`shaders/depth-keys.ts`) and the sorted order comes back to the CPU with the visible count; the visible gaussians' records are then gathered from the source in that order, a pool chunk at a time (`source.read({ indices })`, which the PLY reader coalesces into file-order reads internally), uploaded into range-sized layer buffers, projected, and drawn into the same target as the ranges before them. A range arrives in depth order, so it needs no sort. The next range is gathered while the current one draws. Attribute memory is bounded by the range, so any scene whose positions fit a binding renders.
- **Streamed, CPU sort.** Past that limit the positions live in RAM, the cull and sort run on the CPU (`sortCandidatesByDepth`, with the same tests as the key pass), and the ranges stream as above. Only the range buffers are on the GPU.

A pass on the resident tier (or `GaussianRenderer`), per group and sample (`gpu/gpu-scene-rasterizer.ts`):

1. **Project**, one dispatch per input part (`shaders/quad-project.ts`): each gaussian's 2D covariance (projection Jacobian, screen filter or anti-aliasing compensation, over-unity core, optional defocus dilation, size clamp), culled against the group. Every gaussian writes a depth key at its global index (`partBase + j`), the sentinel if dropped; a survivor also writes a cache record there: screen centre, inverse covariance, bounding radius, core, opacity and colour (44 B; 32 B with `cache: 'f16'`). Keys are camera z for pinhole and ortho, squared distance for equirect, with the depth-key pass's expressions.
2. **Compact** (`shaders/quad-compact.ts`): count the live keys per block of 256, scan the counts in one workgroup, then write each survivor's key and index at its block offset plus its rank. Survivors stay in index order, so the result never depends on thread scheduling.
3. **Sort** the survivors: all 32 key bits, stable, so depth ties break by index exactly as the CPU sort does by row.
4. **Draw** (`shaders/quad-draw.ts`): one instanced draw, a quad per survivor in depth order, into an RGBA32F colour target (RGBA16F where the device lacks `float32-blendable`). The quad spans the evaluated ellipse at 3σ, its axes taken from the inverse covariance with margins for its rounding; the fragment evaluates the gaussian at the pixel centre from its offset and the inverse covariance, exactly as the tile rasterizer did, and the blend composites front to back in transmittance form (rgb += colour × α × T, T ×= 1 − α). Equirect draws each gaussian three times, shifted by ±the image width, and a pixel keeps only its nearest copy, so footprints wrap across the ±180° seam.
5. **Gather** the target into the running state → finalize (one view) or accumulate (several), read back.

Images over 4096² (or the device's texture size) render as a grid of groups, equirect as full-width strips; each group repeats the pass and, when streaming, the gathers. The survivor count never leaves the GPU: a one-thread pass turns it into the sort's indirect dispatch and the draw's instance count.

#### What changed from the tile rasterizer

Until 2026-11-30 the same contract fed a compute rasterizer: depth keys and a sort over every gaussian, a projection record and tile coverage per gaussian, a scan of the coverage, (tile, gaussian) pairs emitted and radix sorted per range, and a per-tile compute pass compositing in f32 with an early stop once T fell below 1e-4. The quad path keeps its arithmetic (same projection, profile, opacity cap, minimum alpha, blending order and accumulation) and drops the pair machinery. Against it, at 1920×1080 on an M4 Max, every pixel of every view tested agrees within one output level: church and Bowes from outside, mid-distance and inside, 32-sample depth of field, 360° panoramas (church 2048×1024, Bowes 4096×2048), a 6000×6000 render split into groups, and the render goldens, which are byte-identical. The one-level differences, on 0.6–2.5% of pixels, are almost all the tile path's early stop; without it the two agreed to 93–106 dB.

|                        | tile        | quad    |
| ---------------------- | ----------- | ------- |
| church, outside        | 21.9 ms     | 20.5 ms |
| church, mid            | 24.3 ms     | 18.9 ms |
| church, inside         | 20.0 ms     | 10.7 ms |
| church, 32-sample DoF  | 643 ms      | 592 ms  |
| Bowes, outside         | 274 ms      | 118 ms  |
| Bowes, mid             | 90 ms       | 79 ms   |
| Bowes, inside          | 30 ms       | 25 ms   |
| Bowes, 32-sample DoF   | 8.7 s       | 3.8 s   |
| working memory, church | 150–176 B/g | 85 B/g  |
| working memory, Bowes  | 120 B/g     | 72 B/g  |

Times are medians of five renders including readback; working memory is the device's allocation beyond the layers, divided by the gaussian count, so it includes the image-sized buffers. Per gaussian the quad path holds 68 B (56 B at f16): the cache record, a depth key, the packed key and index, and the sort's three ping-pong buffers. The f16 cache saves 12 B per gaussian and agrees with the f32 one within a level, differing by one on 2–5% of pixels; its speed was within noise of f32.

### GPU input

Both renderers read gaussians through one contract (`gpu/gaussian-input.ts`): the input supplies WGSL that declares its bindings and defines `inputCenter(j)`, `inputGaussian(j)` (centre, rotation, linear scale, opacity, validity, anti-aliasing flag) and `inputColor(j, dir)` (colour seen along a view direction, so SH evaluation and any per-gaussian colour edit belong to the input). The input is split into parts that share the shader but bind their own resources, one depth-key and one project compute each. `SceneRenderer` uses the built-in layer input (`shaders/chunks/layer-input.ts`) over its uploaded layers; `GaussianRenderer` binds whatever the caller provides, one part per editor layer for example, and allocates only the per-gaussian working buffers (68 B per gaussian, 56 B with the f16 cache).

### Projections

Pinhole, equirect (360°×180°, `width = 2 × height`) and ortho (`orthoHeight` world units from the image centre to its top edge). Ortho takes view-dependent colour along the camera's forward axis and allows a zero or negative near plane, so a camera inside the scene still sees what lies behind its position. Depth of field is pinhole only.

### Sampling: depth of field and motion blur

A frame with depth of field or motion blur is the mean of several complete renders, each at its own shutter instant `t` and lens point `(x, y)`, composited exactly and added into an f32 accumulator on the GPU in premultiplied linear light (`shaders/accumulate.ts`). The frame quantizes once and reads back once. One sample covers both effects, so their costs do not multiply: before 2026-11-30 the writer rendered every aperture sample at every shutter instant, 16 × 32 = 512 passes for a frame with both.

- **Fixed** (`--samples n`): instants at the centres of `n` equal strata; lens points from `aperturePoints` (area-stratified golden spiral, opposite pairs); the pairs shuffled as units with a fixed seed and laid on consecutive instants, so time and lens are decorrelated while each pair still cancels locally in time. Deterministic.
- **Adaptive** (default, `--quality draft|normal|high`): two Sobol streams (time and the lens's two axes, XOR-scrambled differently, the lens through the concentric disc map) alternate into two accumulators. At 8, 12, 16, 24, 32, … samples a histogram pass estimates each pixel's error as half the difference of the two means as the output would show it, and the frame stops once the 99th percentile is under 2, 1 or 0.5 output levels, or at `--max-samples` (512). A static frame is one render; a frame with little blur stops near 8 samples; a fast pan keeps going.

Measured on Bowes Museum (17.5M splats, 1080p, f/2.8, sideways camera move over the full shutter) against a 4096-sample reference, PSNR in dB at equal render counts:

| samples               | product (old) | paired fixed | Sobol | Halton | R3   |
| --------------------- | ------------- | ------------ | ----- | ------ | ---- |
| ~100 px of motion: 16 | 29.2          | 43.3         | 41.7  | 40.8   | 36.3 |
| 32                    | 29.2          | 50.6         | 49.8  | 48.8   | 37.5 |
| 64                    | 35.6          | 55.5         | 52.7  | 52.3   | 44.1 |
| 512                   | 44.5          | —            | —     | —      | —    |
| ~10 px of motion: 16  | 49.2          | 55.3         | 48.5  | 49.3   | 44.9 |
| 32                    | 48.5          | 59.1         | 56.2  | 53.8   | 43.7 |
| 64                    | 58.4          | 61.0         | 57.6  | 55.9   | 50.7 |
| 512                   | 65.1          | —            | —     | —      | —    |

The paired fixed set is the best at a known count, which is why `--samples` uses it; it is not progressive, so adaptive frames use Sobol. Splitting the samples over two streams for the estimate costs about 3 dB against one stream of the same count, and the estimate stayed within about one level of the true 99th-percentile error. Unpaired random lens/time pairing stalled near 53 dB on the small-motion scene: a lens offset correlated with time does not cancel.

`renderFrame` takes an `AbortSignal`, checked before every sample, and an `onProgress` callback that receives the mean of the samples so far (after the first sample, then at most every 250 ms; each costs a resolve and a readback), so an interactive caller can show a frame sharpening and drop it when the view changes.

Camera tracks (`--camera-track`) keep the scene on the GPU across frames and encode each frame on a worker thread (`runEncodeWebp`, shared with the SOG writer) while the next renders, with at most four frames waiting for a thread.

`test/render-resident.test.mjs` renders a 1/64-grid scene through all three tiers and requires byte-exact agreement for static, off-axis, defocus, equirect and ortho (including a camera inside the scene with a negative near plane), with gaussians behind the camera, on the near plane and with a NaN position. `test/render-sampling.test.mjs` requires `GaussianRenderer` over a three-part external input to match the resident tier byte for byte in every projection, and adaptive frames to be deterministic and stop sooner for less blur.

## Where the time goes

A pass is the projection over every gaussian, the compaction, the sort over the survivors and the draw, so a view inside a scene, where most gaussians are culled, costs a fraction of one outside it (see the table above). The aperture size does not change it. A blurred frame costs its sample count times a pass.

Earlier numbers for the tiers, from a script driving `SceneRenderer` directly before the per-part input and the quad path (the streamed tiers' time is the source, which the quad path does not change):

|                         | resident | streamed, GPU sort | streamed, CPU sort |
| ----------------------- | -------- | ------------------ | ------------------ |
| GPU bytes               | 2.24 GB  | 0.61 GB            | 0.12 GB            |
| upload from the PLY     | 0.46 s   | 0.19 s             | 0.22 s             |
| static frame            | 39 ms    | 4.8 s              | 5.0 s              |
| blurred frame, 4 slices | 175 ms   | 19.2 s             | 20.3 s             |

The streamed tiers agree with the resident one: byte-identical with the GPU sort, near-tie swaps only with the CPU sort (89–91 dB). Their time is the source: each pass gathers every visible gaussian's record, about 4 GB for this scene, so they are the fallback for scenes that do not fit, not a fast path.

## Limits today

- Each resident buffer must fit one storage binding (4 GB on Apple silicon, 128 MiB on the WebGPU baseline). The largest per-gaussian buffers are the cache records (44 B) and the colour layer (12 B for SH0, 192 B for SH3), so the resident tier caps SH0 near 97M splats and SH3 near 22M on Apple silicon. `GaussianRenderer` is bound by the cache records alone. The GPU-sort streamed tier needs 12 B per gaussian in one binding (357M on Apple silicon); the CPU-sort tier has no per-scene GPU limit.
- Only LOD 0 renders. A multi-LOD source should be viewed through `selectLod` upstream, which the CLI does for single-scene outputs.
- Equirect groups are never split along X, so the panorama width is capped by the device's texture size (8192 on the WebGPU baseline) and, on a 128 MiB baseline binding, near 4096.
- The draw is a raw WGSL shader with a bind group built from `device.emptyBindGroup`'s constructor, because the engine exports neither `BindGroup` nor a way to process shaders without an application.
- A multi-sample frame holds two group-sized f32 accumulators (16 B per pixel each) besides the running state.
- Every sample repeats the projection and sort, though within one camera-only shutter the order barely changes.
- Motion blur samples the camera only; gaussians that move within the shutter are drawn where they are at the frame's time.

## Remaining work

- **A stochastic draw mode** (opaque, depth tested, no sort) on the same cache: the depth is in the key buffer. Its samples converge to the sorted blend only when averaged in the space blending happens in, which conflicts with averaging depth-of-field and motion samples in linear light, so measure that before using it for reference renders.
- **Reusing the depth order across a frame's samples**: sorting once per frame (or per few samples) would cut the per-sample sort for camera-only motion.
- **Splitting the colour layer per channel** would triple the SH3 resident cap. Not needed for any scene seen so far.
- **Streamed tiers for very large images**: the ranges are gathered once per group, so a multi-group image of a scene too large to be resident gathers the scene once per group.
- **Output formats** (raw, PNG, video), further **camera formats** (COLMAP, transforms.json, nerfstudio camera paths) and **shutter in degrees** are still open from the round's brief.
