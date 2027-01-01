import type { ExperienceSettings } from '@playcanvas/supersplat-viewer/settings';
import type { GraphicsDevice } from 'playcanvas';

import type { CameraTrack } from './render/camera-track';
import type { SogBlindTexture } from './utils/sog-blind';

/**
 * Collision mesh shape generated alongside voxel output.
 *
 * - `smooth` - marching cubes with lossless coplanar merge.
 * - `faces` - direct watertight voxel-boundary faces.
 */
type CollisionMeshShape = 'smooth' | 'faces';

/**
 * Options for read/write operations.
 */
type Options = {
    /** Number of iterations for SOG SH compression (higher = better quality). Default: 10 */
    iterations?: number;

    /**
     * SOG SH palette size target: the visibility-weighted, view-averaged colour error the palette may
     * add, in 8-bit levels. The writer picks the smallest palette that meets it. Default: 5. Ignored when
     * `sogPaletteSize` is set, no GPU is available, or a single SOG's SH data exceeds the search's 2GB GPU
     * budget (these use a fixed palette size).
     */
    shColorError?: number;

    /** Lossless WebP compression effort for image, SOG, HTML and LOD output, 0–9. Omit to use the default WebP encoder. */
    webpEffort?: number;

    /** LOD levels to read from LCC input. Default: all levels. */
    lodSelect?: number[];

    /** Viewer settings JSON for HTML output */
    viewerSettingsJson?: ExperienceSettings;

    /** Whether to generate unbundled HTML output with separate files. Default: false */
    unbundled?: boolean;

    /** Approximate number of Gaussians per LOD chunk (in thousands). Default: 512 */
    lodChunkCount?: number;

    /** Approximate size of an LOD chunk in world units (meters). Default: 16 */
    lodChunkExtent?: number;

    /** Gaussians (in thousands) below which an LOD chunk is not split for exceeding the extent. Default: 8 */
    lodChunkMin?: number;

    /** Gaussians (in thousands) per LOD file, per level from finest; the last value repeats. Default: lodChunkCount */
    lodFileCount?: number[];

    /** SPZ format version to write. Default: 4. */
    spzVersion?: 3 | 4;

    /** UVGS map height and width in pixels. Default: 1024. */
    uvgsSize?: number;

    /** UVGS top-K layers per pixel. Default: 8. */
    uvgsLayers?: number;

    /** UVGS mapping: `'S'` spherical (default) or `'R'` equirectangular. */
    uvgsMapping?: 'S' | 'R';

    /**
     * Write PLY opacity as the standard `opacity` logit even when some gaussian's opacity
     * exceeds 1 (it is clamped to 1), instead of `opacity_linear`, for tools that don't read
     * `opacity_linear`. Default false.
     */
    plyLogitOpacity?: boolean;

    /**
     * Write PLY in the column layout of the original 3DGS (INRIA) training code: `x y z`,
     * zero `nx ny nz` normals, `f_dc_*` and `f_rest_*`, `opacity`, `scale_*`, then `rot_*`.
     * Strict importers (e.g. PostShot, Octane) only recognize gaussians in this layout.
     * Implies `plyLogitOpacity`. Default false.
     */
    plyInriaLayout?: boolean;

    /** SOG format version to write (SOG, SOG bundle and LOD output). Default: 3. HTML output always embeds v2. */
    sogVersion?: 2 | 3;

    /**
     * Per-gaussian SOG blind data (v3 only): source columns packed into blind textures, one entry per texture.
     * Undefined stores the columns read from SOG blind data as they were stored; an empty list stores none.
     */
    sogBlind?: SogBlindTexture[];

    /** JSON to store as the SOG / LOD output's `extras` (application-defined, as in glTF). Default: the source's extras. */
    sogExtras?: unknown;

    /**
     * Fixed SH palette entries for SOG / SOG bundle output. Default: sized by `shColorError`, or where that
     * can't run the gaussian count rounded down to a power of 2, at most 65536. v3 allows up to 262144
     * (24-bit labels); v2 up to 65536. LOD output always uses the default.
     */
    sogPaletteSize?: number;

    /** Size of each voxel in world units for voxel output. Default: 0.05 */
    voxelResolution?: number;

    /** Opacity threshold for solid voxels - voxels below this are considered empty. Default: 0.1 */
    opacityCutoff?: number;

    /** Exterior fill radius in world units. Enables exterior fill when set. Requires navSeed. */
    navExteriorRadius?: number;

    /** Fill each voxel column upward from the bottom until hitting solid. Runs before carve. Default: false */
    floorFill?: boolean;

    /** When `floorFill` is enabled, dilation radius in world units used to identify "interior" XZ columns to patch. Empty XZ areas larger than `2 * floorFillDilation` from any solid column are treated as exterior and left empty. Default: 0 (patch every empty column). */
    floorFillDilation?: number;

    /** Capsule dimensions for carve. Height of 0 disables carve. Requires navSeed. */
    navCapsule?: { height: number; radius: number };

    /** Seed position in world space for exterior fill and carve flood fill. */
    navSeed?: { x: number; y: number; z: number };

    /** When set, a collision mesh (.collision.glb) is generated alongside the voxel output. `true` is equivalent to `smooth`. */
    collisionMesh?: boolean | CollisionMeshShape;

    /** Camera projection for image output: `'pinhole'` (default), `'equirect'` (360°×180° panorama) or `'ortho'`. */
    renderProjection?: 'pinhole' | 'equirect' | 'ortho';

    /** Half the image height in world units for `renderProjection: 'ortho'`. */
    renderOrthoHeight?: number;

    /** Camera position (world space) for image output. Default: (2, 1, -2). */
    renderCameraPosition?: { x: number; y: number; z: number };

    /** Camera look-at target (world space) for image output. Default: (0, 0, 0). */
    renderLookAt?: { x: number; y: number; z: number };

    /** World-space up vector for image output. Default: (0, 1, 0). */
    renderUp?: { x: number; y: number; z: number };

    /** Vertical field of view in degrees for image output. Default: 60. */
    renderFov?: number;

    /** Output image width in pixels. Default: 1280. */
    renderWidth?: number;

    /** Output image height in pixels. Default: 720. */
    renderHeight?: number;

    /** Near clip distance for image output. Default: 0.2. */
    renderNear?: number;

    /** RGBA background (each channel in [0, 1]) for image output. Default: (0, 0, 0, 1). */
    renderBackground?: { r: number; g: number; b: number; a: number };

    /**
     * Aperture as a photographic f-stop (e.g. 2.8, 5.6, 11) for image
     * output. Enables defocus blur / depth-of-field: smaller numbers =
     * stronger blur. Defaults to disabled. Pinhole projection only.
     */
    renderFStop?: number;

    /**
     * Camera-space Z of the focus plane in world units for image output.
     * Defaults to the distance from the camera to the look-at point when
     * `renderFStop` is set. No effect without `renderFStop`. Pinhole
     * projection only.
     */
    renderFocusDistance?: number;

    /**
     * Vertical sensor height in world units. Calibrates `renderFStop`
     * to your world scale. Default `0.024` (35mm full-frame in meters).
     * No effect without `renderFStop`. Pinhole projection only.
     */
    renderSensorSize?: number;

    /**
     * End camera position for motion blur. When set, enables camera
     * motion blur: the renderer averages multiple sub-frames with the
     * camera interpolated between `renderCameraPosition` (shutter open)
     * and `renderCameraEndPosition` (shutter close). Not valid with
     * `renderCameraTrack`, whose motion blur comes from `renderShutter`.
     */
    renderCameraEndPosition?: { x: number; y: number; z: number };

    /**
     * End look-at target for motion blur. Defaults to `renderLookAt`
     * when motion blur is enabled. Only meaningful with
     * `renderCameraEndPosition`.
     */
    renderLookAtEnd?: { x: number; y: number; z: number };

    /**
     * End up vector for motion blur. Defaults to `renderUp` when
     * motion blur is enabled. Only meaningful with
     * `renderCameraEndPosition`.
     */
    renderUpEnd?: { x: number; y: number; z: number };

    /**
     * Shutter fraction in `[0, 1]`. For a start→end camera segment, the
     * portion the frame averages over, centered on the midpoint (standard
     * shutter-angle convention: 1.0 = full motion, 0.5 = 180° shutter);
     * default `0.5`. Along `renderCameraTrack`, setting it enables motion
     * blur over that fraction of the frame interval; default off.
     */
    renderShutter?: number;

    /**
     * Renders averaged per frame under motion blur and/or depth of field,
     * each at its own shutter instant and lens point. Exactly this many when
     * set; otherwise frames sample adaptively to `renderQuality`.
     */
    renderSamples?: number;

    /**
     * Adaptive sampling target: `'draft'`, `'normal'` (default) or `'high'`
     * (2, 1 or 0.5 output levels of estimated 99th-percentile pixel error),
     * or the error in levels. Ignored with `renderSamples`.
     */
    renderQuality?: 'draft' | 'normal' | 'high' | number;

    /** Most samples an adaptive frame renders. Default: 512. */
    renderMaxSamples?: number;

    /**
     * Camera animation to render as a frame sequence (see `loadCameraTrack`).
     * Replaces `renderCameraPosition` / `renderLookAt` / `renderUp` / `renderFov`; the
     * output filename gains a zero-padded frame index before its extension.
     * With `renderShutter` set, each frame is motion-blurred over that
     * fraction of the frame interval.
     */
    renderCameraTrack?: CameraTrack;

    /**
     * Inclusive frame range of `renderCameraTrack` to render. Default: every
     * frame of the track.
     */
    renderFrames?: [number, number];

    /**
     * Most bytes the image writer may hold GPU-resident for the scene.
     * Scenes over it, or that the device refuses to allocate, are streamed
     * from the source on every pass instead. Default: no limit beyond the
     * device's binding limits.
     */
    renderResidentBudget?: number;

    /**
     * Draw opacity above 1 (kept by decimation) with the
     * over-unity plateau profile. Default true; false clamps it to 1, for
     * debugging and A/B comparison.
     */
    renderCompensation?: boolean;

    /**
     * Screen-space filter, in pixels², of scenes trained with anti-aliasing
     * (splat model `antialiased`), used in place of the 0.3 px² dilation.
     * Default 0.1.
     */
    renderAntiAliasFilterSize?: number;
};

/**
 * Parameter passed to MJS generator scripts (see `ReadFileOptions.params`).
 */
type Param = {
    name: string;
    value: string;
};

/**
 * A function that creates a PlayCanvas GraphicsDevice on demand.
 *
 * Used for GPU-accelerated operations such as SOG compression and voxelization.
 * The application is responsible for caching if needed.
 *
 * @returns Promise resolving to a GraphicsDevice instance.
 */
type DeviceCreator = () => Promise<GraphicsDevice>;

export type { CollisionMeshShape, Options, Param, DeviceCreator };
