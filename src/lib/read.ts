import { createChunkDataPool, hasGaussianLayers, orderedLayers } from './chunk';
import type { ChunkLayer, ChunkSource, ChunkSourceMetadata, ExtraColumn, SHBands } from './chunk';
import { dataTableToChunkSource } from './compat/data-table';
import type { ReadFileSystem } from './io/read';
import { ZipReadFileSystem } from './io/read';
import {
    readCsv,
    readGlb,
    readKsplat,
    readMjs,
    readPly,
    readSogSource,
    readSplat,
    readSpz,
    readUvgs,
    statSogSource,
    statSpzSource
} from './readers';
import { readLccSource } from './readers/read-lcc';
import { readLcc2Source } from './readers/read-lcc2';
import { readLodSource } from './readers/read-lod';
import type { SplatModel } from './splat-model';
import type { Options, Param } from './types';

/**
 * Supported input file formats for Gaussian splat data.
 *
 * - `ply` - PLY format (standard 3DGS training output)
 * - `sog` - PlayCanvas SOG format (WebP-compressed)
 * - `lod` - Streamed SOG (`lod-meta.json`) format
 * - `lcc` - XGrids LCC format
 * - `lcc2` - XGrids LCC2 (octree) format
 * - `spz` - Niantic Labs compressed format
 * - `splat` - Antimatter15 splat format
 * - `ksplat` - Kevin Kwok's compressed splat format
 * - `mjs` - JavaScript module generator
 * - `glb` - Binary glTF with KHR_gaussian_splatting extension
 * - `csv` - Numeric comma-separated values produced by splat-transform
 * - `uvgs` - UV Gaussian Splatting maps stored as NumPy `.npy`
 */
type InputFormat = 'mjs' | 'ksplat' | 'splat' | 'sog' | 'ply' | 'spz' | 'lcc' | 'lcc2' | 'lod' | 'glb' | 'csv' | 'uvgs';

/**
 * Determines the input format based on file extension.
 *
 * @param filename - The filename to analyze.
 * @returns The detected input format.
 * @throws Error if the file extension is not recognized.
 *
 * @example
 * ```ts
 * const format = getInputFormat('scene.ply');  // returns 'ply'
 * const format2 = getInputFormat('scene.splat');  // returns 'splat'
 * ```
 */
// Strip a trailing `?...` querystring and/or `#...` fragment from the
// *basename* so that extension sniffing works for URL-shaped inputs:
//   - full URLs:   `https://host/scene.sog?token=...`
//   - CLI splits:  `scene.sog?token=...` (resolveInput passes the bare leaf
//                  + query down to readFile so the initial fetch carries it)
// Only the basename (text after the last `/` or `\`) is considered, so
// POSIX paths containing `?` or `#` in *directory* segments are left
// untouched. Local files literally named with `?`/`#` in the basename are
// an unsupported edge case (the extension would be ambiguous anyway).
const stripQueryAndHash = (filename: string): string => {
    const lastSep = Math.max(filename.lastIndexOf('/'), filename.lastIndexOf('\\'));
    const basenameStart = lastSep + 1;
    const q = filename.slice(basenameStart).search(/[?#]/);
    return q < 0 ? filename : filename.slice(0, basenameStart + q);
};

const getInputFormat = (filename: string): InputFormat => {
    const lowerFilename = stripQueryAndHash(filename).toLowerCase();

    if (lowerFilename.endsWith('.mjs')) {
        return 'mjs';
    } else if (lowerFilename.endsWith('.ksplat')) {
        return 'ksplat';
    } else if (lowerFilename.endsWith('.splat')) {
        return 'splat';
    } else if (lowerFilename.endsWith('lod-meta.json')) {
        return 'lod';
    } else if (lowerFilename.endsWith('.sog') || lowerFilename.endsWith('meta.json')) {
        return 'sog';
    } else if (lowerFilename.endsWith('.ply')) {
        return 'ply';
    } else if (lowerFilename.endsWith('.spz')) {
        return 'spz';
    } else if (lowerFilename.endsWith('.lcc2')) {
        return 'lcc2';
    } else if (lowerFilename.endsWith('.lcc')) {
        return 'lcc';
    } else if (lowerFilename.endsWith('.glb')) {
        return 'glb';
    } else if (lowerFilename.endsWith('.csv')) {
        return 'csv';
    } else if (lowerFilename.endsWith('.npy')) {
        return 'uvgs';
    }

    throw new Error(`Unsupported input file type: ${filename}`);
};

/**
 * Options for reading a Gaussian splat file.
 */
type ReadFileOptions = {
    /** Path to the input file. */
    filename: string;
    /** The format of the input file. */
    inputFormat: InputFormat;
    /** Processing options (e.g. `lodSelect` for LCC inputs). Default: `{}`. */
    options?: Options;
    /** Parameters for generator modules (.mjs files). Default: `[]`. */
    params?: Param[];
    /** File system abstraction for reading files. */
    fileSystem: ReadFileSystem;
};

/**
 * Reads a Gaussian splat file and returns its data as {@link ChunkSource}s
 * (usually one; a Streamed SOG/LCC/LCC2 container yields a single structural multi-LOD source).
 *
 * Readers are chunk-native: `ply`/`splat`/`spz`/`glb`/`lcc`/`lcc2`/`lod` return lazy /
 * streaming sources whose `close()` releases the underlying file(s); whole-blob
 * formats (`sog`/`mjs`/`ksplat`/`csv`/`uvgs`) are decoded up front and returned resident.
 * Callers that need a `DataTable` materialize at their own boundary (and call
 * `source.close()` when done).
 *
 * Per-format progress (decoding bars, multi-payload bars) is emitted directly
 * by each reader through the global {@link logger}; install a renderer via
 * `logger.setRenderer(...)` to consume those events.
 *
 * @param readFileOptions - Options specifying the file to read and how to read it.
 * @returns Promise resolving to an array of chunk sources containing the splat data.
 *
 * @example
 * ```ts
 * import { readFile, getInputFormat, UrlReadFileSystem } from '@playcanvas/splat-transform';
 *
 * const filename = 'scene.ply';
 * const fileSystem = new UrlReadFileSystem('https://example.com/');
 * const sources = await readFile({
 *     filename,
 *     inputFormat: getInputFormat(filename),
 *     fileSystem
 * });
 * ```
 */
const readFile = async (readFileOptions: ReadFileOptions): Promise<ChunkSource[]> => {
    const { filename, inputFormat, options = {}, params = [], fileSystem } = readFileOptions;

    // Whole-blob / multi-source formats: the reader opens and closes its own
    // source(s) internally and returns DataTable(s); wrap each as a resident
    // ChunkSource so readFile uniformly yields sources.
    if (inputFormat === 'mjs') {
        return [dataTableToChunkSource(await readMjs(filename, params))];
    }
    if (inputFormat === 'sog') {
        const lowerFilename = stripQueryAndHash(filename).toLowerCase();
        const pool = createChunkDataPool();
        if (lowerFilename.endsWith('.sog')) {
            // Outer .sog is a ZIP container - mount it and decode chunk-native
            // (textures resident, rows expanded on demand). readSogSource loads and
            // decodes every texture up front, so the zip can close once it returns.
            const source = await fileSystem.createSource(filename);
            const zipFs = new ZipReadFileSystem(source);
            try {
                return [await readSogSource(zipFs, 'meta.json', pool)];
            } finally {
                zipFs.close();
            }
        }
        return [await readSogSource(fileSystem, filename, pool)];
    }
    if (inputFormat === 'lcc') {
        // Native, streaming: one structural multi-LOD source (honors options.lodSelect —
        // single-scene callers pass [0]). Env is fetched separately by the LOD path.
        return [await readLccSource(fileSystem, filename, options, createChunkDataPool())];
    }
    if (inputFormat === 'lcc2') {
        return [await readLcc2Source(fileSystem, filename, options, createChunkDataPool())];
    }
    if (inputFormat === 'lod') {
        return [await readLodSource(fileSystem, filename, options, createChunkDataPool())];
    }

    // Single-source binary formats over a seekable ReadSource. Lazy readers
    // (ply/splat/spz/glb) hand the source's lifetime to the returned ChunkSource —
    // its close() releases it — so the source is NOT closed here on success;
    // ksplat/csv are eager and are done with the source once decoded. On error the
    // source is released (close() is idempotent).
    const source = await fileSystem.createSource(filename);
    const pool = createChunkDataPool();
    try {
        if (inputFormat === 'ply') return [await readPly(source, pool)];
        if (inputFormat === 'splat') return [await readSplat(source, pool)];
        if (inputFormat === 'spz') return [await readSpz(source, pool)];
        if (inputFormat === 'glb') return [await readGlb(source, pool)];
        if (inputFormat === 'csv') {
            const dataTable = await readCsv(source);
            source.close();
            return [dataTableToChunkSource(dataTable)];
        }
        if (inputFormat === 'uvgs') {
            const dataTable = await readUvgs(source);
            source.close();
            return [dataTableToChunkSource(dataTable)];
        }
        if (inputFormat === 'ksplat') {
            const dataTable = await readKsplat(source);
            source.close();
            return [dataTableToChunkSource(dataTable)];
        }
        throw new Error(`Unsupported input format: ${inputFormat}`);
    } catch (e) {
        source.close();
        throw e;
    }
};

/**
 * Header-only structural metadata for a splat file — the lightweight counterpart
 * to a full read, for validating/inspecting a file (e.g. before upload) without
 * decoding its gaussian data. Reports every LOD level.
 *
 * For formats opened via {@link readFile}, integrity (truncation/corruption) is
 * enforced by the readers themselves, which throw on a size mismatch — so a
 * returned `FileInfo` implies a sound file. The `sog` and `spz` header peeks
 * validate the header but not the payload.
 */
type FileInfo = {
    /** Detected input format. */
    format: InputFormat;
    /**
     * Whether the file contains gaussian splat data: the `position`,
     * `geometric` (rotation/scale/opacity), and `color` (DC) layers are all
     * present. `false` for a readable container that isn't a splat — notably
     * a PLY holding a plain point cloud.
     */
    gaussian: boolean;
    /** Gaussian count of the finest LOD (LOD 0). */
    numGaussians: number;
    /** Number of LOD levels (1 for non-LOD formats). */
    numLods: number;
    /** Per-LOD gaussian counts; `lodCounts[0]` equals `numGaussians`. */
    lodCounts: number[];
    /** SH band count present in the file. */
    shBands: SHBands;
    /** Splat model the file is tagged with (`'default'` when untagged). */
    model: SplatModel;
    /** Layers the file exposes, in canonical order. */
    layers: ChunkLayer[];
    /**
     * Extra (non-standard `other`-layer) columns, with their storage type. The
     * standard columns are fully implied by `layers` + `shBands`; only these
     * carry additional information.
     */
    extraColumns: ExtraColumn[];
};

// The subset of ChunkSourceMetadata a FileInfo is built from — satisfied by a
// full ChunkSource.meta as well as the header-only SOG/PLY peeks.
type MetaSummary = Pick<
    ChunkSourceMetadata,
    'numGaussians' | 'numLods' | 'lodCounts' | 'shBands' | 'model' | 'availableLayers' | 'extraColumns'
>;

const buildFileInfo = (format: InputFormat, meta: MetaSummary): FileInfo => ({
    format,
    gaussian: hasGaussianLayers(meta.availableLayers),
    numGaussians: meta.numGaussians,
    numLods: meta.numLods,
    lodCounts: [...meta.lodCounts],
    shBands: meta.shBands,
    model: meta.model,
    layers: orderedLayers(meta.availableLayers),
    extraColumns: [...meta.extraColumns]
});

/**
 * Read a splat file's structural metadata as efficiently as the format allows —
 * from the header alone wherever possible, without decoding gaussian data, and
 * across every LOD level.
 *
 * `sog` is peeked from `meta.json` (no WebP decode) and `spz` from its 16-byte
 * header (no payload decode: gzip-wrapped v1-3 files inflate only enough of the
 * stream to reach the header); every other format opens via {@link readFile}
 * (header-only for the lazy readers; eager for `ksplat`/`mjs`) and reads its
 * `meta`. For those, integrity is enforced by the readers, which throw on a size
 * mismatch, so a returned `FileInfo` implies a structurally sound file; the
 * `sog`/`spz` peeks validate the header but not the payload. A `FileInfo` doesn't
 * imply splat data either: a permissive container (e.g. a point-cloud PLY) reads
 * fine with `gaussian: false`. To test "is this a valid splat", check both: a
 * throw means unreadable, `gaussian` is the data verdict.
 *
 * @param readFileOptions - Same inputs as {@link readFile}.
 * @returns The file's {@link FileInfo}.
 */
const readFileInfo = async (readFileOptions: ReadFileOptions): Promise<FileInfo> => {
    const { filename, inputFormat, fileSystem } = readFileOptions;

    // SOG: header-only meta.json peek (no texture decode). Legacy V1 (no
    // `version`) returns null from the peek and falls through to the full read.
    if (inputFormat === 'sog') {
        const lowerFilename = stripQueryAndHash(filename).toLowerCase();
        if (lowerFilename.endsWith('.sog')) {
            const source = await fileSystem.createSource(filename);
            try {
                const zipFs = new ZipReadFileSystem(source);
                try {
                    const stat = await statSogSource(zipFs, 'meta.json');
                    if (stat) return buildFileInfo('sog', stat);
                } finally {
                    zipFs.close();
                }
            } finally {
                source.close();
            }
        } else {
            const stat = await statSogSource(fileSystem, filename);
            if (stat) return buildFileInfo('sog', stat);
        }
    }

    // SPZ: header-only peek (no decompression of the scene).
    if (inputFormat === 'spz') {
        const source = await fileSystem.createSource(filename);
        try {
            return buildFileInfo('spz', await statSpzSource(source));
        } finally {
            source.close();
        }
    }

    // Every other format (and SOG V1): open via readFile and read its meta,
    // forcing all LOD levels (ignore any caller lodSelect). Lazy readers parse
    // only the header; eager readers include `ksplat`/`mjs`/`csv`. A
    // truncated/corrupt file throws in the reader's guard.
    const [src] = await readFile({ ...readFileOptions, options: { ...readFileOptions.options, lodSelect: [] } });
    try {
        return buildFileInfo(inputFormat, src.meta);
    } finally {
        await src.close();
    }
};

export { readFile, readFileInfo, getInputFormat, type InputFormat, type ReadFileOptions, type FileInfo };
