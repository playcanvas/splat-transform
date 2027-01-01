// ---------------------------------------------------------------------------
// Chunk-source pipeline (the primary API): scenes flow through lazy, chunked
// `ChunkSource`s so resident memory is bounded by chunk size, not scene size.
// ---------------------------------------------------------------------------

// Core contract + pool
export { createChunkDataPool } from './chunk';
export type {
    ChunkSource,
    ChunkSourceMetadata,
    ReadRequest,
    ReadTarget,
    ChunkData,
    ChunkDataPool,
    ChunkLayer,
    SHBands,
    ChunkField,
    ChunkFieldMap,
    LayerLayout,
    ExtraColumn
} from './chunk';

// Structural combinators (lazy views over sources)
export { bakeTransform, concatSource, selectLod, stackLods, sortMortonColumns, sortMortonInterleaved } from './ops';

// How a scene was trained (carried on `ChunkSourceMetadata.model`). The per-format
// spellings of the tag live with their reader/writer.
export { isSplatModel, resolveSplatModel } from './splat-model';
export type { SplatModel } from './splat-model';

// Action processing over a source: `processSource` streams and throws on
// actions that need the DataTable bridge; `processSourceBridged` handles every
// action, materializing only the DataTable-only runs as islands.
export { processSource, processSourceBridged } from './process-source';
export type {
    ProcessAction,
    ProcessOptions,
    Translate,
    Rotate,
    Scale,
    FilterNaN,
    FilterByValue,
    FilterBands,
    FilterBox,
    FilterSphere,
    FilterFloaters,
    FilterCluster,
    Param as ProcessParam,
    Stats,
    Info,
    MortonOrder,
    Decimate
} from './process';

// Chunk-native decimation (--decimate): the frozen pre-3.2 decimator, which
// removes at a uniform rate everywhere; see lib/decimate-uniform/README.md
export { decimateSource } from './decimate-uniform';
export type { DecimateOptions, DecimateSpill } from './decimate-uniform';

// The adaptive decimator (--decimate-adaptive), allocating removal by local error
export { decimateSourceAdaptive } from './decimate';
export type { DecimateAdaptiveOptions, DecimateAdaptiveSpill } from './decimate';

// Statistics
export { computeStats } from './stats';
export type { LodStats, LodStatsData, SourceStats } from './stats';

// High-level read/write
export { readFile, readFileInfo, getInputFormat } from './read';
export type { InputFormat, ReadFileOptions, FileInfo } from './read';
export { writeSource, getOutputFormat } from './write';
export type { OutputFormat, WriteSourceOptions } from './write';
export { writeLodSource } from './writers';
export type { WriteLodSourceOptions } from './writers';

// ---------------------------------------------------------------------------
// DataTable compat (secondary API, for consumers mid-migration): the legacy
// whole-scene table, its processor, and the bridges to/from the chunk-source
// world. Everything here materializes the full scene in memory.
// ---------------------------------------------------------------------------
export { Column, DataTable, combine, sortMortonOrder } from './data-table';
export type { TypedArray, ColumnType, Row } from './data-table';
export { dataTableToChunkSource, materializeToDataTable } from './compat/data-table';
export { processDataTable } from './process';

// Individual readers (advanced use; ply/splat/spz/glb return a `ChunkSource`,
// csv/ksplat/mjs/sog/uvgs return a `DataTable`)
export { readCsv, readGlb, readKsplat, readMjs, readPly, readSog, readSplat, readSpz, readUvgs } from './readers';

// Individual writers (advanced use; DataTable-input compat set)
export {
    writeSog,
    writeSpz,
    writePly,
    writeCompressedPly,
    writeCsv,
    writeHtml,
    writeImage,
    writeGlb,
    writeVoxel,
    writeUvgs
} from './writers';
export type { WriteImageOptions, WriteVoxelOptions, VoxelMetadata, WriteUvgsOptions, UvgsMapping } from './writers';

// Camera animation tracks for multi-frame image output (editor project,
// viewer settings, or a plain frame list)
export { loadCameraTrack } from './render/camera-track';
export type { CameraTrack, TrackPose } from './render/camera-track';

// Frame rendering: a source's gaussians held by the renderer (SceneRenderer),
// or gaussians read in place from the caller's GPU resources (GaussianRenderer),
// with fixed or adaptive shutter and lens sampling
export { GaussianRenderer, QUALITY_ERROR, SceneRenderer, buildCameraBasis, lensCamera } from './render';
export type {
    CameraBasis,
    FrameSampling,
    GaussianInput,
    GaussianInputBinding,
    GaussianInputPart,
    GaussianRendererOptions,
    Projection,
    RenderCamera,
    RenderedFrame,
    RenderOptions,
    SamplingQuality,
    SceneRendererOptions,
    SceneTier
} from './render';

// ---------------------------------------------------------------------------
// Infrastructure
// ---------------------------------------------------------------------------

// Utils
export { fmtBytes, fmtCount, fmtTime, logger, TextRenderer, Transform, WebPCodec } from './utils';
export type { Bar, Group, LogEvent, Logger, MessageKind, Renderer, TextRendererOptions, Verbosity } from './utils';
export type { SogBlindEncoding, SogBlindField, SogBlindTexture } from './utils/sog-blind';

// Worker pool for CPU-heavy tasks
export { WorkerQueue } from './workers';

// File system abstractions
export { ReadStream, BufferedReadStream, MemoryReadFileSystem, UrlReadFileSystem, ZipReadFileSystem } from './io/read';
export type { ReadSource, ReadFileSystem, ProgressCallback, ZipEntry } from './io/read';
export { MemoryFileSystem, ZipFileSystem } from './io/write';
export type { FileSystem, Writer } from './io/write';

// Types
export type { CollisionMeshShape, Options, Param, DeviceCreator } from './types';

// Version
export { version, revision } from './version';
