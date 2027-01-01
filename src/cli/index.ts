import { lstat, mkdir, readFile as pathReadFile, unlink } from 'node:fs/promises';
import { totalmem } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import process, { exit } from 'node:process';
import { parseArgs } from 'node:util';

import type { GraphicsDevice } from 'playcanvas';
import { Vec3 } from 'playcanvas';

import {
    bakeTransform,
    combine,
    concatSource,
    createChunkDataPool,
    dataTableToChunkSource,
    decimateSource,
    decimateSourceAdaptive,
    fmtBytes,
    fmtCount,
    fmtTime,
    getInputFormat,
    getOutputFormat,
    materializeToDataTable,
    processSourceBridged,
    readFile,
    readFileInfo,
    readPly,
    resolveSplatModel,
    revision,
    selectLod,
    stackLods,
    TextRenderer,
    Transform,
    UrlReadFileSystem,
    version,
    WorkerQueue,
    writeLodSource,
    writeSource,
    logger
} from '../lib';
import type {
    DataTable,
    ChunkSource,
    ChunkSourceMetadata,
    ProcessAction,
    FilterFloaters,
    FilterCluster,
    Options as LibOptions,
    CollisionMeshShape,
    ReadFileSystem,
    SogBlindTexture
} from '../lib';
// CLI-only internals (deliberately off the public lib surface): the LOD-path
// level resolver and the container source readers the LOD writer drives
// directly (single-scene callers get these via readFile).
import { resolveComments, withComments } from '../lib/comments';
import { resolveExtras, withExtras } from '../lib/extras';
import { resolveLodLevels } from '../lib/ops';
import { readLccSource, readLccEnvironmentSource } from '../lib/readers/read-lcc';
import { readLcc2Source, readLcc2EnvironmentSource } from '../lib/readers/read-lcc2';
import { readLodSource, readLodEnvironmentSource } from '../lib/readers/read-lod';
import { loadCameraTrack } from '../lib/render/camera-track';
import type { CameraTrack } from '../lib/render/camera-track';
import { formatFileInfo } from '../lib/source-info';
import { combineBlindOrigins, isBlindEncoding, withBlindOrigins } from '../lib/utils/sog-blind';
import { frameFilename } from '../lib/writers/utils';

import { createDevice, enumerateAdapters, getPeakGpuMemory } from './node-device';
import { NodeFileSystem, NodeReadFileSystem } from './node-file-system';

/**
 * CLI-specific options extending library options.
 */
type CliOptions = {
    overwrite: boolean;
    help: boolean;
    version: boolean;
    quiet: boolean;
    verbose: boolean;
    mem: boolean;
    noTty: boolean | undefined;
    listGpus: boolean;
    deviceIdx: number; // -1 = auto, -2 = CPU, 0+ = GPU index
    gpuBackend: string | undefined; // forced Dawn backend; undefined = platform default
    scratchDir: string | undefined; // decimation intermediate location (explicit only, never defaulted)
    memoryBudgetBytes: number; // decimation residency policy ceiling (not an allocation, not user-facing)
} & LibOptions;

const fileExists = async (filename: string) => {
    try {
        await lstat(filename);
        return true;
    } catch (e) {
        if ((e as { code?: string })?.code === 'ENOENT') {
            return false;
        }
        throw e; // real error (permissions, etc)
    }
};

const isHttpUrl = (s: string) => /^https?:\/\//i.test(s);

type ResolvedInput = {
    filename: string;
    fileSystem: ReadFileSystem;
    classifyName: string;
};

// Resolve a CLI input arg into a (filename, fileSystem) pair. http(s):// URLs
// are split into a baseUrl (directory) + leaf filename so multi-file formats
// (SOG meta.json, LCC) can fetch siblings via UrlReadFileSystem's
// `new URL(filename, baseUrl)` resolution. Any querystring/fragment on the
// original URL (e.g. presigned `?token=...`) is preserved on `filename` so
// the initial fetch carries it; `classifyName` is the bare leaf so format
// detection sees only the path.
const resolveInput = (arg: string): ResolvedInput => {
    if (isHttpUrl(arg)) {
        const url = new URL(arg);
        const lastSlash = url.pathname.lastIndexOf('/');
        const leaf = url.pathname.slice(lastSlash + 1);
        if (!leaf) {
            throw new Error(`Input URL must include a filename: ${arg}`);
        }
        const baseUrl = new URL('./', url).href;
        return {
            filename: `${leaf}${url.search}${url.hash}`,
            fileSystem: new UrlReadFileSystem(baseUrl),
            classifyName: leaf
        };
    }
    const resolved = resolve(arg);
    return {
        filename: resolved,
        fileSystem: new NodeReadFileSystem(),
        classifyName: resolved
    };
};

// CLI action list: the library's ProcessAction plus the CLI-only `--tag-lod`
// grouping tag (consumed while assembling the LOD writer's level stack —
// never dispatched as a data operation).
type CliAction = ProcessAction | { kind: 'lod'; value: number };

// `--decimate` and `--decimate-adaptive` both produce a decimate action, so
// which decimator to run rides on the action itself rather than on global
// options — that way it always describes the action actually executed, with no
// dependence on flag ordering or on the "exactly one decimate action" check.
// The extra field is stripped before actions reach the library.
type CliDecimate = Extract<ProcessAction, { kind: 'decimate' }> & { adaptive: boolean };

// Strip the CLI-only lod tags, narrowing back to dispatchable actions.
const stripLodTags = (actions: CliAction[]): ProcessAction[] => {
    return actions.filter((a): a is ProcessAction => a.kind !== 'lod');
};

type File = {
    filename: string;
    processActions: CliAction[];
};

const cliOptionsConfig = {
    // global options
    overwrite: { type: 'boolean', short: 'w', default: false },
    help: { type: 'boolean', short: 'h', default: false },
    version: { type: 'boolean', short: 'v', default: false },
    quiet: { type: 'boolean', short: 'q', default: false },
    verbose: { type: 'boolean', default: false },
    memory: { type: 'boolean', default: false },
    tty: { type: 'boolean' },
    'sh-iterations': { type: 'string', short: 'i', default: '10' },
    'max-workers': { type: 'string' },
    'webp-effort': { type: 'string' },
    'list-gpus': { type: 'boolean', default: false },
    gpu: { type: 'string', short: 'g', default: '-1' },
    'gpu-backend': { type: 'string' },
    'select-lod': { type: 'string', short: 'L', default: '' },
    'viewer-settings': { type: 'string', default: '' },
    'lod-chunk-count': { type: 'string', default: '512' },
    'lod-chunk-extent': { type: 'string', default: '16' },
    'lod-chunk-min': { type: 'string', default: '8' },
    'lod-file-count': { type: 'string', default: '' },
    'spz-version': { type: 'string', default: '4' },
    'uvgs-size': { type: 'string', default: '1024' },
    'uvgs-layers': { type: 'string', default: '8' },
    'uvgs-mapping': { type: 'string', default: 'S' },
    'ply-logit-opacity': { type: 'boolean', default: false },
    'ply-inria': { type: 'boolean', default: false },
    'sog-version': { type: 'string', default: '3' },
    'sog-blind': { type: 'string', multiple: true },
    'sog-extras': { type: 'string' },
    'sh-palette-size': { type: 'string' },
    'sh-color-error': { type: 'string', default: '5' },
    unbundled: { type: 'boolean', default: false },
    // negated as --no-compensation (parseArgs allowNegative)
    compensation: { type: 'boolean' },
    'voxel-size': { type: 'string' },
    'voxel-opacity': { type: 'string' },
    'voxel-external-fill': { type: 'string' },
    'voxel-floor-fill': { type: 'string' },
    'voxel-carve': { type: 'string' },
    'seed-pos': { type: 'string', default: '' },
    'collision-mesh': { type: 'string' },
    projection: { type: 'string' },
    'ortho-height': { type: 'string' },
    'camera-pos': { type: 'string' },
    'camera-target': { type: 'string' },
    'camera-up': { type: 'string' },
    'camera-fov': { type: 'string' },
    resolution: { type: 'string' },
    'camera-near': { type: 'string' },
    'aa-filter-size': { type: 'string' },
    background: { type: 'string' },
    'f-stop': { type: 'string' },
    // removed: rejected with a pointer to --samples
    'dof-samples': { type: 'string' },
    'focus-distance': { type: 'string' },
    'sensor-size': { type: 'string' },
    'camera-pos-end': { type: 'string' },
    'camera-target-end': { type: 'string' },
    'camera-up-end': { type: 'string' },
    shutter: { type: 'string' },
    'motion-samples': { type: 'string' },
    samples: { type: 'string' },
    quality: { type: 'string' },
    'max-samples': { type: 'string' },
    'camera-track': { type: 'string' },
    frames: { type: 'string' },

    'scratch-dir': { type: 'string' },

    // per-file options
    translate: { type: 'string', short: 't', multiple: true },
    rotate: { type: 'string', short: 'r', multiple: true },
    scale: { type: 'string', short: 's', multiple: true },
    'filter-nan': { type: 'boolean', short: 'N', multiple: true },
    'filter-value': { type: 'string', short: 'V', multiple: true },
    'filter-harmonics': { type: 'string', short: 'H', multiple: true },
    'filter-box': { type: 'string', short: 'B', multiple: true },
    'filter-sphere': { type: 'string', short: 'S', multiple: true },
    decimate: { type: 'string', short: 'd', multiple: true },
    'decimate-adaptive': { type: 'string', multiple: true },
    'filter-cluster': { type: 'string', short: 'C', multiple: true },
    'filter-floaters': { type: 'string', short: 'F', multiple: true },
    params: { type: 'string', short: 'p', multiple: true },
    'tag-lod': { type: 'string', short: 'l', multiple: true },
    stats: { type: 'string', multiple: true },
    info: { type: 'string', multiple: true },
    'morton-order': { type: 'boolean', short: 'm', multiple: true }
} as const;

const stringOptionNames = new Set(
    Object.entries(cliOptionsConfig)
        .filter(([, v]) => v.type === 'string')
        .flatMap(([name, v]) => [`--${name}`, ...('short' in v ? [`-${v.short}`] : [])])
);

const isNumericValue = (s: string) => /^-?\d[\d.,e+-]*$/.test(s);
const isCollisionMeshShape = (s: string) => /^(?:smooth|faces)$/i.test(s);
const isTextJsonFormat = (s: string) => /^(?:text|json)$/i.test(s);

// Options that may appear without a value. The predicate gates whether the
// next argv token is consumed as the value; when omitted (or rejected) the
// option is normalized to an empty `--option=` form.
type OptionalValueValidator = (next: string) => boolean;
const optionalValueOptions = new Map<string, OptionalValueValidator>([
    ['--filter-cluster', isNumericValue],
    ['-C', isNumericValue],
    ['--filter-floaters', isNumericValue],
    ['-F', isNumericValue],
    ['--voxel-external-fill', isNumericValue],
    ['--voxel-floor-fill', isNumericValue],
    ['--voxel-carve', isNumericValue],
    ['--collision-mesh', isCollisionMeshShape],
    ['--info', isTextJsonFormat],
    ['--stats', isTextJsonFormat]
]);

const shortToLong = new Map<string, string>(
    Object.entries(cliOptionsConfig)
        .filter(([, v]) => 'short' in v)
        .map(([name, v]) => [`-${(v as { short: string }).short}`, `--${name}`])
);

/**
 * Normalize argv so that all string options use the long `=` form
 * (`--option=value`). This prevents parseArgs from misinterpreting negative
 * numeric values (e.g. `-0.5,0,0`) as flags. Short-form flags are converted
 * to long form because parseArgs only treats `=` as a separator for long
 * options. Optional-value options (e.g. `--filter-cluster`,
 * `--voxel-external-fill`) get an empty `=` when no value is provided.
 *
 * @param args - Raw command-line arguments (process.argv.slice(2)).
 * @returns Normalized argument array.
 */
const normalizeArgv = (args: string[]): string[] => {
    const result: string[] = [];
    for (let i = 0; i < args.length; i++) {
        const arg = args[i];
        const next = args[i + 1];
        const longArg = shortToLong.get(arg) ?? arg;
        const accept = optionalValueOptions.get(arg);
        if (accept) {
            if (next !== undefined && accept(next)) {
                result.push(`${longArg}=${next}`);
                i++;
            } else {
                result.push(`${longArg}=`);
            }
        } else if (stringOptionNames.has(arg) && next !== undefined) {
            result.push(`${longArg}=${next}`);
            i++;
        } else {
            result.push(arg);
        }
    }
    return result;
};

const parseArguments = async () => {
    const { values: v, tokens } = parseArgs({
        args: normalizeArgv(process.argv.slice(2)),
        tokens: true,
        strict: true,
        allowPositionals: true,
        allowNegative: true,
        options: cliOptionsConfig
    });

    const parseNumber = (value: string, min?: number): number => {
        const result = Number(value);
        if (!Number.isFinite(result)) {
            throw new Error(`Invalid number value: ${value}`);
        }
        if (min !== undefined && result < min) {
            throw new Error(`Value must be >= ${min}, got ${value}`);
        }
        return result;
    };

    const parseInteger = (value: string): number => {
        const result = parseNumber(value);
        if (!Number.isInteger(result)) {
            throw new Error(`Invalid integer value: ${value}`);
        }
        return result;
    };

    const parseVec = (value: string, count: number): number[] => {
        const parts = value.split(',').map((p) => parseNumber(p));
        if (parts.length !== count) {
            throw new Error(`Expected ${count} comma-separated values, got ${parts.length}: ${value}`);
        }
        return parts;
    };

    const parseOutputFormat = (value: string, option: string): 'text' | 'json' => {
        const format = value ? value.trim().toLowerCase() : 'text';
        if (format !== 'text' && format !== 'json') {
            throw new Error(`Invalid ${option} format: ${value}. Must be 'text' or 'json'.`);
        }
        return format;
    };

    const parseCollisionMesh = (value: string | undefined): false | CollisionMeshShape => {
        if (value === undefined) return false;
        if (value === '') return 'smooth';
        const normalized = value.toLowerCase();
        if (normalized === 'smooth' || normalized === 'faces') return normalized;
        throw new Error(`Invalid collision mesh shape: ${value}. Expected smooth or faces.`);
    };

    // --sog-blind <field>[,<field>...], field = <column>[:<encoding>[[min,max]]]; the
    // range's comma sits inside brackets, so fields split on top-level commas only
    const parseSogBlind = (value: string): SogBlindTexture => {
        const invalid = (why: string) =>
            new Error(`Invalid sog-blind value: ${value}. ${why} Must be <column>[:<encoding>][,...].`);
        const parts: string[] = [];
        let depth = 0;
        let start = 0;
        for (let i = 0; i < value.length; i++) {
            if (value[i] === '[') depth++;
            else if (value[i] === ']') depth--;
            else if (value[i] === ',' && depth === 0) {
                parts.push(value.slice(start, i));
                start = i + 1;
            }
        }
        parts.push(value.slice(start));
        return parts.map((part) => {
            const m = /^([^:[\],]+)(?::([a-z0-9]+)(?:\[([^,\]]+),([^,\]]+)\])?)?$/.exec(part.trim());
            if (!m) throw invalid(`Malformed field '${part}'.`);
            const [, column, name, min, max] = m;
            let encoding: SogBlindTexture[number]['encoding'];
            if (name !== undefined) {
                if (!isBlindEncoding(name)) {
                    throw invalid(`Unknown encoding '${name}' (u8, u16, u24, u32, f16, f32, unorm8, unorm16).`);
                }
                encoding = name;
            }
            return {
                column,
                ...(encoding !== undefined ? { encoding } : {}),
                ...(min !== undefined ? { range: [parseNumber(min), parseNumber(max)] as [number, number] } : {})
            };
        });
    };

    const parseComparator = (value: string): 'lt' | 'lte' | 'gt' | 'gte' | 'eq' | 'neq' => {
        switch (value) {
            case 'lt':
                return 'lt';
            case 'lte':
                return 'lte';
            case 'gt':
                return 'gt';
            case 'gte':
                return 'gte';
            case 'eq':
                return 'eq';
            case 'neq':
                return 'neq';
            default:
                throw new Error(`Invalid comparator value: ${value}`);
        }
    };

    const files: File[] = [];

    // Parse gpu option - can be a number or "cpu"
    let deviceIdx: number;
    const gpuValue = v.gpu.toLowerCase();
    if (gpuValue === 'cpu') {
        deviceIdx = -2; // -2 indicates CPU mode
    } else {
        deviceIdx = parseInteger(v.gpu);
        if (deviceIdx < -1) {
            throw new Error(`Invalid GPU index: ${deviceIdx}. Must be >= 0 or 'cpu'.`);
        }
    }

    const gpuBackend = v['gpu-backend']?.toLowerCase();
    if (gpuBackend !== undefined && !['vulkan', 'd3d12', 'metal'].includes(gpuBackend)) {
        throw new Error(`Invalid GPU backend: ${v['gpu-backend']}. Must be 'vulkan', 'd3d12' or 'metal'.`);
    }

    // Cap the SOG worker pool (0 = inline/serial). Lower trades speed for peak
    // memory, since each worker holds its own WebP WASM heap.
    if (v['max-workers'] !== undefined) {
        const maxWorkers = parseInteger(v['max-workers']);
        if (maxWorkers < 0) {
            throw new Error(`Invalid max-workers: ${maxWorkers}. Must be >= 0.`);
        }
        WorkerQueue.maxWorkers = maxWorkers;
    }

    const readJsonFile = async (path: string) => {
        const content = await pathReadFile(path, 'utf-8');
        try {
            return JSON.parse(content);
        } catch (e) {
            throw new Error(`Failed to parse viewer settings JSON file: ${path}`);
        }
    };

    const viewerSettingsPath = v['viewer-settings'];

    // Parse voxel processing options
    const voxelSizeStr = v['voxel-size'];
    const voxelOpacityStr = v['voxel-opacity'];
    const externalFillStr = v['voxel-external-fill'];
    const carveStr = v['voxel-carve'];
    const seedPosStr = v['seed-pos'];

    let voxelResolution = 0.05;
    let opacityCutoff = 0.1;
    if (voxelSizeStr) {
        voxelResolution = parseNumber(voxelSizeStr, 0);
    }
    if (voxelOpacityStr) {
        opacityCutoff = parseNumber(voxelOpacityStr, 0);
    }

    let navExteriorRadius: number | undefined;
    if (externalFillStr !== undefined) {
        navExteriorRadius = externalFillStr ? parseNumber(externalFillStr, 0) : 1.6;
    }

    const floorFillStr = v['voxel-floor-fill'];
    let floorFill = false;
    let floorFillDilation = 0;
    if (floorFillStr !== undefined) {
        floorFill = true;
        floorFillDilation = floorFillStr ? parseNumber(floorFillStr, 0) : 1.6;
    }

    let navCapsule: { height: number; radius: number } | undefined;
    if (carveStr !== undefined) {
        if (carveStr) {
            const [height, radius] = parseVec(carveStr, 2);
            if (height < 0 || radius < 0) {
                throw new Error(`Invalid voxel-carve value: ${carveStr}. Height and radius must be >= 0`);
            }
            navCapsule = { height, radius };
        } else {
            navCapsule = { height: 1.6, radius: 0.2 };
        }
    }
    let navSeed: { x: number; y: number; z: number };
    if (seedPosStr) {
        const [x, y, z] = parseVec(seedPosStr, 3);
        navSeed = { x, y, z };
    } else {
        navSeed = { x: 0, y: 0, z: 0 };
    }

    const collisionMesh = parseCollisionMesh(v['collision-mesh']);
    const spzVersion = parseInteger(v['spz-version']);
    if (spzVersion !== 3 && spzVersion !== 4) {
        throw new Error(`Invalid spz-version value: ${v['spz-version']}. Must be 3 or 4.`);
    }
    const uvgsSize = parseInteger(v['uvgs-size']);
    if (!Number.isInteger(uvgsSize) || uvgsSize < 1) {
        throw new Error(`Invalid uvgs-size value: ${v['uvgs-size']}. Must be an integer >= 1.`);
    }
    const uvgsLayers = parseInteger(v['uvgs-layers']);
    if (!Number.isInteger(uvgsLayers) || uvgsLayers < 1) {
        throw new Error(`Invalid uvgs-layers value: ${v['uvgs-layers']}. Must be an integer >= 1.`);
    }
    const uvgsMapping = String(v['uvgs-mapping']).toUpperCase();
    if (uvgsMapping !== 'S' && uvgsMapping !== 'R') {
        throw new Error(`Invalid uvgs-mapping value: ${v['uvgs-mapping']}. Must be S or R.`);
    }
    const sogVersion = parseInteger(v['sog-version']);
    if (sogVersion !== 2 && sogVersion !== 3) {
        throw new Error(`Invalid sog-version value: ${v['sog-version']}. Must be 2 or 3.`);
    }
    const blindValues = v['sog-blind'];
    if (blindValues?.includes('none') && blindValues.length > 1) {
        throw new Error('Invalid sog-blind value: none cannot be combined with fields.');
    }
    const sogBlind = blindValues?.[0] === 'none' ? [] : blindValues?.map(parseSogBlind);

    // Image render options (apply when output is .webp).
    let renderProjection: 'pinhole' | 'equirect' | 'ortho' | undefined;
    if (v.projection !== undefined) {
        if (v.projection !== 'pinhole' && v.projection !== 'equirect' && v.projection !== 'ortho') {
            throw new Error(`Invalid --projection value: ${v.projection}. Must be 'pinhole', 'equirect' or 'ortho'.`);
        }
        renderProjection = v.projection;
    }
    const renderOrthoHeight = v['ortho-height'] !== undefined ? parseNumber(v['ortho-height'], 0) : undefined;
    if (renderOrthoHeight !== undefined && renderOrthoHeight <= 0) {
        throw new Error(`Invalid --ortho-height value: ${v['ortho-height']}. Must be > 0.`);
    }
    let renderCameraPosition: { x: number; y: number; z: number } | undefined;
    if (v['camera-pos'] !== undefined) {
        const [cx, cy, cz] = parseVec(v['camera-pos'], 3);
        renderCameraPosition = { x: cx, y: cy, z: cz };
    }
    let renderLookAt: { x: number; y: number; z: number } | undefined;
    if (v['camera-target'] !== undefined) {
        const [lx, ly, lz] = parseVec(v['camera-target'], 3);
        renderLookAt = { x: lx, y: ly, z: lz };
    }
    let renderUp: { x: number; y: number; z: number } | undefined;
    if (v['camera-up'] !== undefined) {
        const [ux, uy, uz] = parseVec(v['camera-up'], 3);
        renderUp = { x: ux, y: uy, z: uz };
    }
    const renderFov = v['camera-fov'] !== undefined ? parseNumber(v['camera-fov'], 0) : undefined;
    let renderWidth: number | undefined;
    let renderHeight: number | undefined;
    if (v.resolution !== undefined) {
        const m = v.resolution.match(/^(\d+)x(\d+)$/i);
        if (!m) {
            throw new Error(`Invalid resolution: ${v.resolution}. Expected WxH (e.g., 1920x1080).`);
        }
        renderWidth = parseInteger(m[1]);
        renderHeight = parseInteger(m[2]);
    }
    // an orthographic camera may sit inside the scene and clip behind itself
    const renderNear =
        v['camera-near'] !== undefined
            ? parseNumber(v['camera-near'], renderProjection === 'ortho' ? undefined : 0)
            : undefined;
    const renderAntiAliasFilterSize =
        v['aa-filter-size'] !== undefined ? parseNumber(v['aa-filter-size'], 0) : undefined;
    if (renderAntiAliasFilterSize !== undefined && renderAntiAliasFilterSize <= 0) {
        throw new Error(`Invalid --aa-filter-size value: ${v['aa-filter-size']}. Must be > 0.`);
    }
    const renderFStop = v['f-stop'] !== undefined ? parseNumber(v['f-stop'], 0) : undefined;
    if (renderFStop !== undefined && renderFStop <= 0) {
        throw new Error(`Invalid --f-stop value: ${v['f-stop']}. Must be > 0.`);
    }
    for (const removed of ['dof-samples', 'motion-samples'] as const) {
        if (v[removed] !== undefined) {
            throw new Error(
                `--${removed} has been removed: one sample now covers both the shutter and the lens. Use --samples <n> for an exact count, or --quality draft|normal|high (the default, adaptive).`
            );
        }
    }
    // the sample count, quality and cap are range-checked by writeImage, before it starts
    const renderSamples = v.samples !== undefined ? parseInteger(v.samples) : undefined;
    const renderQuality =
        v.quality === undefined || Number.isNaN(Number(v.quality))
            ? (v.quality as 'draft' | 'normal' | 'high' | undefined)
            : Number(v.quality);
    const renderMaxSamples = v['max-samples'] !== undefined ? parseInteger(v['max-samples']) : undefined;
    const renderFocusDistance = v['focus-distance'] !== undefined ? parseNumber(v['focus-distance'], 0) : undefined;
    if (renderFocusDistance !== undefined && renderFocusDistance <= 0) {
        throw new Error(`Invalid --focus-distance value: ${v['focus-distance']}. Must be > 0.`);
    }
    const renderSensorSize = v['sensor-size'] !== undefined ? parseNumber(v['sensor-size'], 0) : undefined;
    if (renderSensorSize !== undefined && renderSensorSize <= 0) {
        throw new Error(`Invalid --sensor-size value: ${v['sensor-size']}. Must be > 0.`);
    }
    let renderCameraEndPosition: { x: number; y: number; z: number } | undefined;
    if (v['camera-pos-end'] !== undefined) {
        const [cx, cy, cz] = parseVec(v['camera-pos-end'], 3);
        renderCameraEndPosition = { x: cx, y: cy, z: cz };
    }
    let renderLookAtEnd: { x: number; y: number; z: number } | undefined;
    if (v['camera-target-end'] !== undefined) {
        const [lx, ly, lz] = parseVec(v['camera-target-end'], 3);
        renderLookAtEnd = { x: lx, y: ly, z: lz };
    }
    let renderUpEnd: { x: number; y: number; z: number } | undefined;
    if (v['camera-up-end'] !== undefined) {
        const [ux, uy, uz] = parseVec(v['camera-up-end'], 3);
        renderUpEnd = { x: ux, y: uy, z: uz };
    }
    const renderShutter = v.shutter !== undefined ? parseNumber(v.shutter) : undefined;
    if (renderShutter !== undefined && (renderShutter < 0 || renderShutter > 1)) {
        throw new Error(`Invalid --shutter value: ${v.shutter}. Must be in [0, 1].`);
    }
    const webpEffort = v['webp-effort'] !== undefined ? parseInteger(v['webp-effort']) : undefined;
    if (webpEffort !== undefined && (webpEffort < 0 || webpEffort > 9)) {
        throw new Error(`Invalid --webp-effort value: ${v['webp-effort']}. Must be in [0, 9].`);
    }
    // Camera animation: an editor project (.ssproj directory or its document.json),
    // viewer settings.json, or a plain frames list. Poses without a fov use --camera-fov,
    // poses without an up vector use --camera-up.
    let renderCameraTrack: CameraTrack | undefined;
    if (v['camera-track'] !== undefined) {
        let trackPath = v['camera-track'];
        if ((await lstat(trackPath).catch((): null => null))?.isDirectory()) {
            trackPath = join(trackPath, 'document.json');
        }
        let trackJson: unknown;
        try {
            trackJson = JSON.parse(await pathReadFile(trackPath, 'utf-8'));
        } catch (e) {
            throw new Error(`Failed to read camera track JSON: ${trackPath} (${(e as Error).message})`);
        }
        renderCameraTrack = loadCameraTrack(trackJson, renderFov ?? 60, renderUp);
    }
    let renderFrames: [number, number] | undefined;
    if (v.frames !== undefined) {
        const m = v.frames.match(/^(\d+)(?:-(\d+))?$/);
        if (!m) {
            throw new Error(`Invalid --frames value: ${v.frames}. Expected a frame or an inclusive range, e.g. 0-47.`);
        }
        renderFrames = [parseInteger(m[1]), parseInteger(m[2] ?? m[1])];
        if (renderFrames[1] < renderFrames[0]) {
            throw new Error(`Invalid --frames value: ${v.frames}. The range end precedes its start.`);
        }
    }
    let renderBackground: { r: number; g: number; b: number; a: number } | undefined;
    if (v.background !== undefined) {
        const parts = v.background.split(',').map((p: string) => parseNumber(p.trim()));
        if (parts.length === 3) parts.push(1);
        if (parts.length !== 4) {
            throw new Error(`Invalid background: ${v.background}. Expected r,g,b or r,g,b,a.`);
        }
        for (let i = 0; i < 4; i++) {
            if (parts[i] < 0 || parts[i] > 1) {
                throw new Error(`Invalid background channel ${i}: ${parts[i]}. Each channel must be in [0, 1].`);
            }
        }
        renderBackground = { r: parts[0], g: parts[1], b: parts[2], a: parts[3] };
    }

    const options: CliOptions = {
        overwrite: v.overwrite,
        help: v.help,
        version: v.version,
        quiet: v.quiet,
        verbose: v.verbose,
        mem: v.memory,
        noTty: v.tty === undefined ? undefined : !v.tty,
        iterations: parseInteger(v['sh-iterations']),
        webpEffort,
        listGpus: v['list-gpus'],
        deviceIdx,
        gpuBackend,
        scratchDir: v['scratch-dir'],
        // Residency policy ceiling for decimation (not an upfront allocation).
        // Half the machine's RAM, capped at 48 GiB — derived here because the
        // library is node-free and cannot read os.totalmem() itself.
        memoryBudgetBytes: Math.min(48 * 2 ** 30, Math.floor(totalmem() / 2)),
        // The image writer's GPU-resident copy of the scene shares RAM with the
        // in-memory table on unified-memory machines, so bound it the same way.
        renderResidentBudget: Math.min(48 * 2 ** 30, Math.floor(totalmem() / 2)),
        renderCompensation: v.compensation !== false,
        renderAntiAliasFilterSize,
        lodSelect: v['select-lod']
            .split(',')
            .filter((v) => !!v)
            .map(parseInteger),
        viewerSettingsJson: viewerSettingsPath && (await readJsonFile(viewerSettingsPath)),
        unbundled: v.unbundled,
        lodChunkCount: parseInteger(v['lod-chunk-count']),
        lodChunkExtent: parseInteger(v['lod-chunk-extent']),
        lodChunkMin: parseInteger(v['lod-chunk-min']),
        lodFileCount: v['lod-file-count']
            .split(',')
            .filter((v) => !!v)
            .map(parseInteger),
        spzVersion: spzVersion as 3 | 4,
        uvgsSize,
        uvgsLayers,
        uvgsMapping: uvgsMapping as 'S' | 'R',
        plyLogitOpacity: v['ply-logit-opacity'],
        plyInriaLayout: v['ply-inria'],
        sogVersion: sogVersion as 2 | 3,
        sogBlind,
        ...(v['sog-extras'] !== undefined ? { sogExtras: await readJsonFile(v['sog-extras']) } : {}),
        ...(v['sh-palette-size'] !== undefined ? { sogPaletteSize: parseInteger(v['sh-palette-size']) } : {}),
        shColorError: parseNumber(v['sh-color-error'], 0.01),
        voxelResolution,
        opacityCutoff,
        navExteriorRadius,
        floorFill,
        floorFillDilation,
        navCapsule,
        navSeed,
        collisionMesh,
        renderProjection,
        renderOrthoHeight,
        renderCameraPosition,
        renderLookAt,
        renderUp,
        renderFov,
        renderWidth,
        renderHeight,
        renderNear,
        renderBackground,
        renderFStop,
        renderFocusDistance,
        renderSensorSize,
        renderCameraEndPosition,
        renderLookAtEnd,
        renderUpEnd,
        renderShutter,
        renderSamples,
        renderQuality,
        renderMaxSamples,
        renderCameraTrack,
        renderFrames
    };

    for (const t of tokens) {
        if (t.kind === 'positional') {
            files.push({
                filename: t.value,
                processActions: []
            });
        } else if (t.kind === 'option' && files.length > 0) {
            const current = files[files.length - 1];
            switch (t.name) {
                case 'translate': {
                    const [x, y, z] = parseVec(t.value, 3);
                    current.processActions.push({
                        kind: 'translate',
                        value: new Vec3(x, y, z)
                    });
                    break;
                }
                case 'rotate': {
                    const [x, y, z] = parseVec(t.value, 3);
                    current.processActions.push({
                        kind: 'rotate',
                        value: new Vec3(x, y, z)
                    });
                    break;
                }
                case 'scale':
                    current.processActions.push({
                        kind: 'scale',
                        value: parseNumber(t.value)
                    });
                    break;
                case 'filter-nan':
                    current.processActions.push({
                        kind: 'filterNaN'
                    });
                    break;
                case 'filter-value': {
                    const parts = t.value.split(',').map((p: string) => p.trim());
                    if (parts.length !== 3) {
                        throw new Error(`Invalid filter-value value: ${t.value}`);
                    }
                    current.processActions.push({
                        kind: 'filterByValue',
                        columnName: parts[0],
                        comparator: parseComparator(parts[1]),
                        value: parseNumber(parts[2])
                    });
                    break;
                }
                case 'filter-harmonics': {
                    const shBands = parseInteger(t.value);
                    if (![0, 1, 2, 3, 4].includes(shBands)) {
                        throw new Error(`Invalid filter-harmonics value: ${t.value}. Must be 0, 1, 2, 3 or 4.`);
                    }
                    current.processActions.push({
                        kind: 'filterBands',
                        value: shBands as 0 | 1 | 2 | 3 | 4
                    });

                    break;
                }
                case 'filter-box': {
                    const parts = t.value.split(',').map((p: string) => p.trim());
                    if (parts.length !== 6) {
                        throw new Error(`Invalid filter-box value: ${t.value}`);
                    }

                    const defaults = [-Infinity, -Infinity, -Infinity, Infinity, Infinity, Infinity];
                    const values: number[] = [];
                    for (let i = 0; i < 6; ++i) {
                        if (parts[i] === '' || parts[i] === '-') {
                            values[i] = defaults[i];
                        } else {
                            values[i] = parseNumber(parts[i]);
                        }
                    }

                    current.processActions.push({
                        kind: 'filterBox',
                        min: new Vec3(values[0], values[1], values[2]),
                        max: new Vec3(values[3], values[4], values[5])
                    });
                    break;
                }
                case 'filter-sphere': {
                    const parts = t.value.split(',').map((p: string) => p.trim());
                    if (parts.length !== 4) {
                        throw new Error(`Invalid filter-sphere value: ${t.value}`);
                    }
                    const values = parts.map((p: string) => parseNumber(p));
                    current.processActions.push({
                        kind: 'filterSphere',
                        center: new Vec3(values[0], values[1], values[2]),
                        radius: values[3]
                    });
                    break;
                }
                case 'params': {
                    const params = t.value.split(',').map((p: string) => p.trim());
                    for (const param of params) {
                        const parts = param.split('=').map((p: string) => p.trim());
                        current.processActions.push({
                            kind: 'param',
                            name: parts[0],
                            value: parts[1] ?? ''
                        });
                    }
                    break;
                }
                case 'tag-lod': {
                    const lod = parseInteger(t.value);
                    if (lod < -1) {
                        throw new Error(`Invalid --tag-lod value: ${t.value}. Must be >= 0, or -1 for environment.`);
                    }
                    current.processActions.push({
                        kind: 'lod',
                        value: lod
                    });
                    break;
                }
                case 'stats':
                    current.processActions.push({
                        kind: 'stats',
                        format: parseOutputFormat(t.value, 'stats')
                    });
                    break;
                case 'info':
                    current.processActions.push({
                        kind: 'info',
                        format: parseOutputFormat(t.value, 'info')
                    });
                    break;
                case 'morton-order':
                    current.processActions.push({
                        kind: 'mortonOrder'
                    });
                    break;
                case 'decimate':
                case 'decimate-adaptive': {
                    const value = t.value.trim();
                    let count: number | null = null;
                    let percent: number | null = null;

                    if (value.endsWith('%')) {
                        // Percentage mode
                        percent = parseNumber(value.slice(0, -1));
                        if (percent < 0 || percent > 100) {
                            throw new Error(`Invalid decimate percentage: ${value}. Must be between 0% and 100%.`);
                        }
                    } else {
                        // Count mode
                        count = parseInteger(value);
                        if (count < 0) {
                            throw new Error(`Invalid decimate count: ${value}. Must be a non-negative integer.`);
                        }
                    }

                    const decimate: CliDecimate = {
                        kind: 'decimate',
                        count,
                        percent,
                        adaptive: t.name === 'decimate-adaptive'
                    };
                    current.processActions.push(decimate);
                    break;
                }
                case 'filter-cluster': {
                    const fcAction: FilterCluster = { kind: 'filterCluster' };
                    if (t.value) {
                        const parts = t.value.split(',').map((p: string) => p.trim());
                        if (parts.length >= 1 && parts[0] !== '') {
                            fcAction.voxelResolution = parseNumber(parts[0]);
                        }
                        if (parts.length >= 2) {
                            fcAction.opacityCutoff = parseNumber(parts[1]);
                        }
                        if (parts.length >= 3) {
                            fcAction.minContribution = parseNumber(parts[2]);
                        }
                    }
                    if (navSeed) {
                        fcAction.seed = new Vec3(navSeed.x, navSeed.y, navSeed.z);
                    }
                    current.processActions.push(fcAction);
                    break;
                }
                case 'filter-floaters': {
                    const ffAction: FilterFloaters = { kind: 'filterFloaters' };
                    if (t.value) {
                        const parts = t.value.split(',').map((p: string) => p.trim());
                        if (parts.length >= 1 && parts[0] !== '') {
                            ffAction.voxelResolution = parseNumber(parts[0]);
                        }
                        if (parts.length >= 2) {
                            ffAction.opacityCutoff = parseNumber(parts[1]);
                        }
                        if (parts.length >= 3) {
                            ffAction.minContribution = parseNumber(parts[2]);
                        }
                    }
                    current.processActions.push(ffAction);
                    break;
                }
            }
        }
    }

    return { files, options };
};

const usage = `
Transform and Filter Gaussian Splats
====================================

USAGE
  splat-transform [GLOBAL] input [ACTIONS]  ...  output [ACTIONS]

  • Input files become the working set; ACTIONS are applied in order.
  • The last file is the output; actions after it modify the final result.
  • Use 'null' as output to discard file output.

SUPPORTED INPUTS
    .ply   .compressed.ply   .sog   .spz   meta.json   lod-meta.json   .ksplat   .splat   .glb   .csv   .npy   .mjs   .lcc   .lcc2

    Input filenames may also be http(s):// URLs (downloaded on demand;
    .mjs generators are local-only).

SUPPORTED OUTPUTS
    .ply   .compressed.ply   .sog   .spz   meta.json   lod-meta.json   .glb   .csv   .npy   .html   .voxel.json   .webp   null

ACTIONS (executed in order; can be repeated)
    -t, --translate        <x,y,z>          Translate Gaussians by (x, y, z)
    -r, --rotate           <x,y,z>          Rotate Gaussians by Euler angles, in degrees
    -s, --scale            <factor>         Uniformly scale Gaussians by factor
    -H, --filter-harmonics <0|1|2|3|4>      Remove spherical harmonic bands > n
    -N, --filter-nan                        Remove Gaussians with NaN values, most Inf values, or a zero-norm rotation
    -B, --filter-box       <x,y,z,X,Y,Z>    Remove Gaussians outside box (min, max corners)
    -S, --filter-sphere    <x,y,z,radius>   Remove Gaussians outside sphere
    -V, --filter-value     <name,cmp,value> Keep Gaussians where <name> <cmp> <value>;
                                              cmp ∈ {lt,lte,gt,gte,eq,neq}
    -d, --decimate         <n|n%>           Simplify at a uniform rate everywhere (default).
                                              Lower memory, and better at depth on uniformly-sized
                                              Gaussians: uniform texture, single objects, snow.
        --decimate-adaptive <n|n%>          Simplify, allocating removal by local error (adaptive).
                                              Much better on mixed-scale content such as skies.
                                              Either must be the final action, with a .ply output
        --scratch-dir      <path>           Directory for intermediate levels when a deep decimation
                                              target exceeds memory. Nothing is written without it
    -F, --filter-floaters  [size,op,min]    Remove Gaussians not contributing to any solid voxel. Default: 0.05,0.1,0.004
    -C, --filter-cluster   [res,op,min]     Keep only the connected cluster at --seed-pos. Default: 1.0,0.999,0.1
    -p, --params           <key=val,...>    Pass parameters to .mjs generator script
    -l, --tag-lod          <n>              Tag the Gaussians with LOD level n (n >= 0, or -1 for environment)
        --stats            [text|json]      Print file info, per-column statistics and the fill/overdraw ratio to stdout. Default: text
        --info             [text|json]      Print structural metadata (format, per-LOD counts, extra columns) to stdout. Default: text
    -m, --morton-order                      Reorder Gaussians by Morton code (Z-order curve)

GENERAL
    -h, --help                              Show this help and exit
    -v, --version                           Show version and exit
    -q, --quiet                             Suppress non-error output
        --verbose                           Show debug-level diagnostics
        --memory                            Show peak memory in progress output
        --tty                               Interactive bar rendering (--no-tty to disable)
    -w, --overwrite                         Overwrite output file if it exists
        --webp-effort      <0-9>            Lossless WebP compression effort for image, SOG, HTML and LOD output.
                                            Higher tries harder to reduce size. Default: libwebp’s default lossless settings.

GPU (used by SOG compression and GPU voxelization: --filter-cluster, --filter-floaters, .voxel.json output)
        --list-gpus                         List available GPU adapters and exit
    -g, --gpu              <n|cpu>          Device for GPU operations: GPU adapter index | 'cpu'
                                              ('cpu' disables GPU and is incompatible with GPU-only features)
        --gpu-backend      <name>           Force the WebGPU backend: vulkan | d3d12 | metal. Default: platform default
                                              (e.g. vulkan works around Dawn D3D12 bugs on Windows)

SOG COMPRESSION (.sog, meta.json, lod-meta.json, .html outputs)
    -i, --sh-iterations    <n>              SH compression iterations with --sh-palette-size (more=better). Default: 10
        --sh-palette-size  <n>              Fixed SH palette entries for .sog / meta.json (more=better, slower). Up to
                                              262144 with SOG v3, 65536 with v2. Default: sized by --sh-color-error
        --sh-color-error   <levels>         SH palette size target: the visibility-weighted colour error (in 8-bit
                                              levels) the palette may add; the smallest palette meeting it is
                                              written, up to 262144 entries with SOG v3, 65536 with v2. Default: 5
        --max-workers      <n>              Worker threads for SOG and image-sequence encoding (0 = inline/serial). Default: 4
        --sog-version      <2|3>            SOG format version to write. 2 is for older viewers: it drops opacity
                                              above 1, blind data and a 4th SH band. Default: 3 (.html always embeds 3)
        --sog-blind        <field>[,...]    Store columns as per-gaussian blind data (v3): one blind texture per flag,
                                              its fields filling 4 bytes (R,G,B,A) in order. field = <col>[:<enc>]
                                              enc: u8 u16 u24 u32 (unsigned integers), f16 f32 (float bits),
                                              unorm8 unorm16 (float in [0,1], or unorm8[min,max]). Default: the
                                              fewest-byte uint that fits. Repeatable, e.g. --sog-blind id
                                              --sog-blind a:unorm8,b:unorm8,depth:f16. Without the flag, columns read
                                              from SOG blind data are stored as they were; --sog-blind none stores none
        --sog-extras       <file.json>      Store this JSON as the output's extras (meta.json / lod-meta.json,
                                              SOG v3 only), application-defined data as in glTF. Default: the input's
                                              extras, if any

SPZ OUTPUT (.spz)
        --spz-version      <3|4>            The SPZ format version to write. Default: 4

UVGS OUTPUT (.npy)
        --uvgs-size        <n>              UV map height and width in pixels. Default: 1024
        --uvgs-layers      <k>              Top-K Gaussians kept per UV pixel. Default: 8
        --uvgs-mapping     <S|R>            Projection: S spherical, R equirectangular. Default: S
                                            Export is lossy: Gaussians that lose the top-K contest are dropped.

PLY OUTPUT (.ply)
        --ply-logit-opacity                 Write the standard opacity logit even when some gaussian's opacity
                                              exceeds 1 (clamped to 1), instead of opacity_linear. For tools that
                                              don't read opacity_linear
        --ply-inria                         Write the original 3DGS (INRIA) column layout: x y z, zero nx ny nz
                                              normals, f_dc/f_rest, opacity, scale, rot. For strict importers
                                              (e.g. PostShot, Octane). Implies --ply-logit-opacity

HTML VIEWER OUTPUT (.html)
        --viewer-settings  <settings.json>  HTML viewer settings JSON file
        --unbundled                         Generate unbundled HTML viewer with separate files

LOD INPUT (lod-meta.json, .lcc, .lcc2)
    -L, --select-lod       <n,n,...>        Comma-separated LOD levels to read from streamed SOG / LCC / LCC2 input

LOD OUTPUT (lod-meta.json)
        --lod-chunk-count  <n>              Approximate number of Gaussians per LOD chunk in K. Default: 512
        --lod-chunk-extent <n>              Approximate size of an LOD chunk in world units (m). Default: 16
        --lod-chunk-min    <n>              Gaussians in K below which a chunk is not split for extent. Default: 8
        --lod-file-count   <n,n,...>        Gaussians in K per LOD file, per level from finest; the last repeats. Default: --lod-chunk-count

VOXEL OUTPUT (.voxel.json)
        --voxel-size       <n>              Voxel size for .voxel.json. Default: 0.05
        --voxel-opacity    <n>              Voxel opacity threshold for .voxel.json. Default: 0.1
        --voxel-external-fill [size]        Fill exterior voxels via boundary flood fill (interior scenes). Default: 1.6
        --voxel-floor-fill [size]           Fill columns upward from bottom (exterior scenes). Default: 1.6
        --voxel-carve [h,r]                 Carve navigable space using capsule flood fill from seed. Default: 1.6,0.2
        --seed-pos         <x,y,z>          Seed position for voxel processing and --filter-cluster. Default: 0,0,0
        --collision-mesh   [smooth|faces]   Generate collision mesh (.collision.glb). Default shape: smooth

IMAGE OUTPUT (.webp) — lossless WebP rendered via GPU rasterizer
        --projection       <pinhole|equirect|ortho>  Camera projection. Default: pinhole.
                                            equirect = 360°×180° panorama from --camera-pos; --camera-fov must be omitted;
                                            --resolution must be 2:1 (default 2048x1024).
                                            ortho = orthographic view sized by --ortho-height; no depth of field.
        --ortho-height     <n>              Half the image height in world units. Required with --projection ortho.
        --camera-pos       <x,y,z>          Camera position in world space. Default: 2,1,-2
        --camera-target    <x,y,z>          Camera target point. Default: 0,0,0
        --camera-up        <x,y,z>          World up vector. Default: 0,1,0
        --camera-fov       <degrees>        Vertical field of view in degrees. Default: 60. Rejected with --projection equirect.
        --resolution       <WxH>            Output resolution, e.g. 1920x1080. Default: 1280x720 (pinhole) or 2048x1024 (equirect)
        --camera-near      <n>              Near clip distance; may be negative with --projection ortho. Default: 0.2 (matches reference 3DGS)
        --background       <r,g,b[,a]>      Background color in [0,1]. Default: 0,0,0,1
        --no-compensation                   Clamp opacity above 1 (from decimation) to 1 and draw every
                                              gaussian at opacity <= 1. For debugging and A/B comparison.
        --aa-filter-size   <px²>            Screen-space filter of scenes trained with anti-aliasing (splat model
                                              antialiased), used in place of the 0.3 px² dilation. Default: 0.1
        --f-stop           <N>              Aperture as a photographic f-stop (e.g. 2.8, 5.6, 11). Enables defocus blur;
                                            smaller = more blur. Pinhole only. Default: disabled (no defocus).
        --focus-distance   <n>              Camera-space Z of the focus plane (world units). Default: distance to --camera-target.
                                            Pinhole only; only meaningful with --f-stop.
        --sensor-size      <n>              Vertical sensor height in world units. Gives --f-stop a physical meaning.
                                            Default: 0.024 (35mm full-frame, world units = meters). Scale to your world:
                                            world unit = decimeter → 0.24, world unit = millimeter → 24.
        --camera-pos-end   <x,y,z>          End camera position. When set, enables camera motion blur: the camera moves
                                            from --camera-pos (shutter open) to --camera-pos-end (shutter close) and the
                                            frame averages renders at instants across the shutter. Default: disabled.
        --camera-target-end <x,y,z>         End camera target. Default: same as --camera-target. Only with --camera-pos-end.
        --camera-up-end    <x,y,z>          End up vector. Default: same as --camera-up. Only with --camera-pos-end.
        --shutter          <0..1>           Fraction of the start→end segment averaged, centered on its midpoint. Default: 0.5.
                                            With --camera-track, fraction of the frame interval averaged around each frame.
                                            Default for tracks: off. 1.0 = full interval; 0.5 = 180° shutter.
        --quality          <draft|normal|high|n>  Adaptive sampling for depth of field and motion blur: render samples
                                            (each at its own shutter instant and lens point) until the estimated
                                            99th-percentile pixel error falls to 2, 1 or 0.5 output levels, or n levels (n >= 0.25).
                                            Default: normal. A frame with little blur stops early, a fast pan keeps going.
        --samples          <n>              Render exactly n samples per blurred frame instead (stratified instants,
                                            evenly spread lens points); the output is the same on every run.
        --max-samples      <n>              Most samples an adaptive frame renders. Default: 512.
        --camera-track     <path>           Render a camera animation as a frame sequence: a supersplat editor project
                                            (.ssproj directory or its document.json), a viewer settings.json with
                                            animTracks, or a JSON { frameRate, frames: [{ position, target, fov, up }] }.
                                            Frames are written as <name>.NNNN.webp. Replaces --camera-pos/--camera-target;
                                            the track's target is the defocus focus point. A frame's up vector tilts the
                                            camera; frames without one use --camera-up. With --shutter, each frame is
                                            motion-blurred over that fraction of the frame interval.
        --frames           <a[-b]>          Inclusive frame range of the track to render. Default: all frames.

EXAMPLES
    # Convert formats
    splat-transform input.ply output.sog

    # Merge files with transforms
    splat-transform -w a.ply -r 0,90,0 b.ply -s 2 merged.sog

    # Generate voxel collision data
    splat-transform input.ply --filter-cluster output.voxel.json

    More examples: https://github.com/playcanvas/splat-transform#examples
`;

const main = async () => {
    const startTime = performance.now();

    // Kernel-tracked peak resident set size in bytes.
    // `process.resourceUsage().maxRSS` is kilobytes on every platform from
    // node 20.3+ (libuv 1.45 normalized macOS, which previously reported
    // bytes — on node 18/macOS this over-reports 1024×).
    // Note: V8 fatal OOM (`FATAL ERROR: Reached heap limit`) and external
    // SIGKILL bypass all JS handlers (uncaughtException, beforeExit, exit),
    // so peak rss cannot be reported in those cases - use an external wrapper
    // such as `/usr/bin/time -l` (macOS) or `/usr/bin/time -v` (Linux).
    const peakCpuMemoryBytes = (): number => process.resourceUsage().maxRSS * 1024;

    // Emit the final timing line plus peak memory usage. Peak GPU memory
    // (engine-tracked VRAM, see node-device.ts) is included only when a GPU
    // device was actually created — CPU-only runs keep the shorter line.
    const reportDone = (failed = false) => {
        const elapsedMs = performance.now() - startTime;
        const verb = failed ? 'failed in' : 'done in';
        const gpu = getPeakGpuMemory();
        const gpuEntry = gpu > 0 ? ` gpu=${fmtBytes(gpu)}` : '';
        const line = `${verb} ${fmtTime(elapsedMs)}  [peak cpu=${fmtBytes(peakCpuMemoryBytes())}${gpuEntry}]`;
        if (failed) {
            logger.error(line);
        } else {
            logger.info(line);
        }
    };

    // Centralised failure exit: emits the error, the final timing/peak-mem
    // line, and terminates with status 1. Used by every non-success exit
    // path (early arg/overwrite checks, the main try/catch, and the
    // top-level uncaught{Exception,Rejection} handlers) so peak rss is
    // always reported on failure - matching the success path. The optional
    // `label` preserves the failure kind/context (e.g. uncaughtException
    // origin) that Node's default crash reporter would have surfaced, since
    // installing the handlers below suppresses it.
    const failExit = (err: unknown, label?: string): never => {
        if (label) {
            logger.error(`${label}:`, err);
        } else {
            logger.error(err);
        }
        reportDone(true);
        exit(1);
    };

    // stderr sink for the renderer. When `noTty` is on, line-buffer so the
    // renderer's partial-line bar sequence (`▸ name [` + `#` ticks +
    // `....] dur\n`) lands as one complete line per bar - what non-
    // interactive log viewers want. Defaults to auto-detection from
    // `stderr.isTTY`; the `--no-tty` / `--tty` flags applied below
    // override either way for backends whose stderr-TTY status doesn't
    // match what the user wants.
    let noTty = !process.stderr.isTTY;
    let lineBuf = '';

    const write = (chunk: string) => {
        if (noTty) {
            lineBuf += chunk;
            const lastNL = lineBuf.lastIndexOf('\n');
            if (lastNL !== -1) {
                process.stderr.write(lineBuf.slice(0, lastNL + 1));
                lineBuf = lineBuf.slice(lastNL + 1);
            }
        } else {
            process.stderr.write(chunk);
        }
    };

    const renderer = new TextRenderer({
        write,
        output: (chunk) => process.stdout.write(chunk),
        getPeakCpuMemory: peakCpuMemoryBytes,
        getPeakGpuMemory
    });
    logger.setRenderer(renderer);

    process.on('uncaughtException', (err, origin) => {
        failExit(err, `uncaughtException (${origin})`);
    });
    process.on('unhandledRejection', (reason) => {
        failExit(reason, 'unhandledRejection');
    });

    // read args
    let files: File[];
    let options: CliOptions;
    try {
        ({ files, options } = await parseArguments());
    } catch (err) {
        failExit(err);
    }

    // Apply post-parse flags. `--no-tty` forces line buffering even on a
    // TTY (for backends that report stderr as a TTY but aren't really);
    // `--tty` forces it off even on a piped stderr. When neither flag is
    // passed, the auto-detected default sticks.
    if (options.noTty !== undefined) {
        noTty = options.noTty;
    }
    renderer.mem = options.mem;

    if (options.quiet) {
        logger.setVerbosity('quiet');
    } else if (options.verbose) {
        logger.setVerbosity('verbose');
    } else {
        logger.setVerbosity('normal');
    }

    logger.info(`splat-transform v${version} (${revision})`);

    // show version and exit
    if (options.version) {
        exit(0);
    }

    // list GPUs and exit
    if (options.listGpus) {
        logger.info('Enumerating available GPU adapters...');
        try {
            const adapters = await enumerateAdapters(options.gpuBackend);
            if (adapters.length === 0) {
                logger.info('No GPU adapters found.');
                logger.info('This could mean:');
                logger.info('  - WebGPU is not available on your system');
                logger.info('  - GPU drivers need to be updated');
                logger.info('  - Your GPU does not support WebGPU');
            } else {
                adapters.forEach((adapter) => {
                    logger.output(`[${adapter.index}] ${adapter.name}`);
                });
                logger.info('Use -g <index> to select a specific GPU adapter.');
            }
        } catch (err) {
            logger.error('Failed to enumerate GPU adapters:', err);
        }
        exit(0);
    }

    // invalid args or show help
    if (files.length < 2 || options.help) {
        // trim leading/trailing whitespace because the renderer appends its
        // own trailing newline (and the literal already starts/ends with one)
        const formattedUsage = usage.trim();
        if (options.help) {
            // help: route to stdout via the pipeable output channel
            logger.output(formattedUsage);
            exit(0);
        }
        // invalid invocation: route usage to stderr as an error
        failExit(formattedUsage);
    }

    const inputArgs = files.slice(0, -1);
    const outputArg = files[files.length - 1];

    if (isHttpUrl(outputArg.filename)) {
        failExit(`Output to a URL is not supported: ${outputArg.filename}`);
    }

    const outputFilename = resolve(outputArg.filename);

    // Check for null output (discard file writing)
    const isNullOutput = outputArg.filename.toLowerCase() === 'null';

    let outputFormat: ReturnType<typeof getOutputFormat> | null = null;

    if (!isNullOutput) {
        outputFormat = getOutputFormat(outputFilename, options);

        if (options.overwrite) {
            // ensure target directory exists when using -w
            await mkdir(dirname(outputFilename), { recursive: true });
        } else {
            // check overwrite before doing any work
            if (await fileExists(outputFilename)) {
                failExit(`File '${outputFilename}' already exists. Use -w option to overwrite.`);
            }

            // a camera track writes one file per frame, not the named output
            if (outputFormat === 'image' && options.renderCameraTrack) {
                const first = options.renderFrames?.[0] ?? 0;
                const last = options.renderFrames?.[1] ?? options.renderCameraTrack.frameCount - 1;
                for (let frame = first; frame <= last; frame++) {
                    const file = frameFilename(outputFilename, frame, last);
                    if (await fileExists(file)) {
                        failExit(`File '${file}' already exists. Use -w option to overwrite.`);
                    }
                }
            }

            // for unbundled HTML, also check for additional files
            if (outputFormat === 'html' && options.unbundled) {
                const outputDir = dirname(outputFilename);
                const baseFilename = basename(outputFilename, '.html');
                const filesToCheck = [
                    join(outputDir, 'index.css'),
                    join(outputDir, 'index.js'),
                    join(outputDir, 'settings.json'),
                    join(outputDir, `${baseFilename}.sog`)
                ];

                for (const file of filesToCheck) {
                    if (await fileExists(file)) {
                        failExit(`File '${file}' already exists. Use -w option to overwrite.`);
                    }
                }
            }
        }
    }

    try {
        // GPU device creator (cached): used by processSourceBridged's DataTable-island
        // ops (decimate / voxel filters) and the GPU writers (image / voxel).
        // deviceIdx: -1 = auto, -2 = CPU, 0+ = specific GPU index
        let cachedDevice: GraphicsDevice | undefined;
        const deviceCreator =
            options.deviceIdx === -2
                ? undefined
                : async () => {
                      if (cachedDevice) {
                          return cachedDevice;
                      }

                      let adapterName: string | undefined;
                      if (options.deviceIdx >= 0) {
                          const adapters = await enumerateAdapters(options.gpuBackend);
                          const adapter = adapters[options.deviceIdx];
                          if (adapter) {
                              adapterName = adapter.name;
                          } else {
                              logger.warn(`GPU adapter index ${options.deviceIdx} not found, using default`);
                          }
                      }

                      cachedDevice = await createDevice(adapterName, options.gpuBackend);
                      return cachedDevice;
                  };

        // A single input has an unambiguous format for --info/--stats to report;
        // with multiple (combined) inputs the format is omitted.
        const soleInputFormat =
            inputArgs.length === 1 ? getInputFormat(resolveInput(inputArgs[0].filename).classifyName) : undefined;
        const processOptions = { createDevice: deviceCreator, sourceFormat: soleInputFormat };

        // declare phase total: one Read phase per input + one Write phase
        const phaseTotal = inputArgs.length + (isNullOutput ? 0 : 1);

        // LODs are overlapping representations of the *same* scene — alternatives,
        // not additive layers. A single-scene WRITER takes exactly one LOD: the
        // finest (LOD 0) by default, or the one --select-lod picks (reject multiple).
        // Selection is applied as a selectLod node right after the reader (below),
        // so the pipeline operates on that single level. `null` output has no
        // writer, so it keeps the full multi-LOD source — `--info`/`--stats`
        // there report every level. lod-meta output keeps every level (path below).
        if (outputFormat !== null && outputFormat !== 'lod' && options.lodSelect.length > 1) {
            throw new Error(
                'Cannot write multiple LOD levels (--select-lod) to a single-scene output; select one level, or output lod-meta.json.'
            );
        }

        // Single-scene pipeline (one chunk-native path for every non-lod output).
        // Each input is read as a ChunkSource; its actions are applied by
        // processSourceBridged (chunk-native runs stream — transforms, filters,
        // band drop, morton reorder; the remaining DataTable-only ops, the GPU
        // voxel filters, bridge inline as islands; decimate is applied terminally
        // below); the inputs are stitched (concatSource when uniform, else a
        // DataTable combine() bridge for mismatched layouts), the output actions
        // applied, and the result written by writeSource (streaming for
        // ply/sog/compressed-ply; materialize-at-the-writer for csv/glb/html/image/
        // voxel/spz). LOD output has its own structural path below; this pipeline
        // also handles null output (processing for side-effects, skipping the
        // write). A --tag-lod tag on single-scene output is rejected after the LOD path.
        const singleSceneActions = [...inputArgs.flatMap((a) => a.processActions), ...outputArg.processActions];

        // v1 decimation is terminal: the merge stream writes straight into the
        // destination, so decimate must be the last action and the output must
        // be plain PLY. Anything else needs two invocations (decimate to PLY,
        // then convert).
        const decimateIdx = singleSceneActions.map((a, i) => (a.kind === 'decimate' ? i : -1)).filter((i) => i >= 0);
        if (decimateIdx.length > 0) {
            const ok =
                decimateIdx.length === 1 &&
                decimateIdx[0] === singleSceneActions.length - 1 &&
                !isNullOutput &&
                outputFormat === 'ply';
            if (!ok) {
                failExit(
                    '--decimate must be the final action and the output must be .ply ' +
                        `(got ${isNullOutput ? 'no output' : `.${outputFormat}`}${decimateIdx[0] !== singleSceneActions.length - 1 || decimateIdx.length > 1 ? ', with actions after decimate' : ''}). ` +
                        'Write a decimated PLY first, then convert in a second invocation.'
                );
            }
        }
        const decimateAction = decimateIdx.length === 1 ? (singleSceneActions[decimateIdx[0]] as CliDecimate) : null;

        // `--info` alone on one input with no output: report through readFileInfo,
        // which reads only the header where the format allows (sog, spz) instead of
        // opening, and for eager readers decoding, the whole file. The output is
        // what the info action prints for the same file.
        const [onlyAction] = singleSceneActions;
        if (
            isNullOutput &&
            inputArgs.length === 1 &&
            singleSceneActions.length === 1 &&
            onlyAction.kind === 'info' &&
            soleInputFormat !== 'mjs'
        ) {
            const { filename: inFile, fileSystem } = resolveInput(inputArgs[0].filename);
            const info = await readFileInfo({
                filename: inFile,
                inputFormat: soleInputFormat,
                options: { ...options, lodSelect: [] },
                params: [],
                fileSystem
            });
            logger.output(formatFileInfo(info, onlyAction.format));
            reportDone();
            exit(0);
        }

        if (isNullOutput || (outputFormat !== 'lod' && singleSceneActions.every((a) => a.kind !== 'lod'))) {
            const pool = createChunkDataPool();

            // Open one input as a full (all-LOD) ChunkSource via readFile — native
            // for ply/splat/spz/sog/lcc/lcc2, eager-bridged for ksplat/mjs, plus URL
            // inputs. LOD selection is a selectLod node below (real single-LOD
            // writers only), so readFile always reads every level. mjs generators
            // need their params + a file:// URL.
            const openInput = async (inputArg: (typeof inputArgs)[number]): Promise<ChunkSource> => {
                const { filename: inFile, fileSystem, classifyName } = resolveInput(inputArg.filename);
                const fmt = getInputFormat(classifyName);
                if (fmt === 'mjs' && isHttpUrl(inputArg.filename)) {
                    throw new Error(`.mjs generator inputs cannot be loaded from a URL: ${inputArg.filename}`);
                }
                const params = inputArg.processActions
                    .filter((a) => a.kind === 'param')
                    .map((p) => {
                        return { name: p.name, value: p.value };
                    });
                const readFilename = fmt === 'mjs' ? `file://${inFile}` : inFile;
                const srcs = await readFile({
                    filename: readFilename,
                    inputFormat: fmt,
                    options: { ...options, lodSelect: [] },
                    params,
                    fileSystem
                });
                return srcs.length === 1 ? srcs[0] : concatSource(srcs, pool);
            };

            // Stitch inputs: uniform layout -> concatSource (transforms unified as
            // combine() does); mixed layout -> bridge through the DataTable combine().
            const combineSources = async (sources: ChunkSource[]): Promise<ChunkSource> => {
                if (sources.length === 1) return sources[0];
                const sig = (m: ChunkSourceMetadata) =>
                    `${m.shBands}|${[...m.availableLayers].sort().join(',')}|${m.extraColumns.map((e) => `${e.name}:${e.type}`).join(',')}`;
                if (sources.every((s) => sig(s.meta) === sig(sources[0].meta))) {
                    const ref = sources[0].meta.transform;
                    const unified = sources.every((s) => s.meta.transform.equals(ref))
                        ? sources
                        : sources.map((s) => bakeTransform(s, Transform.IDENTITY));
                    return concatSource(unified, pool);
                }
                // Mismatched layouts: combine() can union them, concatSource can't.
                // A DataTable carries no model tag, so resolve it here as
                // concatSource would (mixed -> 'default', with a warning).
                const model = resolveSplatModel(sources.map((s) => s.meta.model));
                if (sources.some((s) => s.meta.model !== model)) {
                    const seen = [...new Set(sources.map((s) => s.meta.model))].join(', ');
                    logger.warn(`mixed splat models (${seen}); writing the result as '${model}'`);
                }
                const dts: DataTable[] = [];
                for (const s of sources) {
                    dts.push(await materializeToDataTable(s, pool));
                    await s.close();
                }
                const combined = dataTableToChunkSource(combine(dts), pool.chunkSize, undefined, model);
                // a DataTable carries no blind origins: merge the inputs' by column name
                const extraColumns = combineBlindOrigins(
                    sources.map((s) => s.meta.extraColumns),
                    combined.meta.extraColumns
                );
                return withComments(
                    withExtras(withBlindOrigins(combined, extraColumns), resolveExtras(sources)),
                    resolveComments(sources)
                );
            };

            const phase = logger.group(`Output ${outputArg.filename}`, { index: phaseTotal, total: phaseTotal });

            // A real single-LOD writer collapses each multi-LOD input to the
            // selected level (finest by default) via a selectLod node, so
            // transforms operate on one LOD; null output keeps every level (so an
            // --info/--stats action there reports the whole source). `--tag-lod`
            // actions are lod-meta grouping metadata (never data ops), so strip them.
            const selectSingleLod = outputFormat !== null;
            const processed: ChunkSource[] = [];
            for (const inputArg of inputArgs) {
                let src = await openInput(inputArg);
                if (selectSingleLod && src.meta.numLods > 1) {
                    const level = resolveLodLevels(options.lodSelect, src.meta.numLods)[0] ?? 0;
                    src = selectLod(src, level);
                }
                const actions = stripLodTags(inputArg.processActions).filter((a) => a.kind !== 'decimate');
                processed.push(await processSourceBridged(src, actions, pool, processOptions));
            }

            let combined = await combineSources(processed);
            combined = await processSourceBridged(
                combined,
                stripLodTags(outputArg.processActions).filter((a) => a.kind !== 'decimate'),
                pool,
                processOptions
            );

            if (combined.meta.numGaussians === 0) {
                throw new Error('No Gaussians to write');
            }

            if (decimateAction) {
                const n = combined.meta.numGaussians;
                const keepCount =
                    decimateAction.count !== null
                        ? Math.min(decimateAction.count, n)
                        : Math.round((n * (decimateAction.percent ?? 100)) / 100);
                if (keepCount < 1) {
                    failExit(`--decimate target resolves to ${keepCount} gaussians; must keep at least 1`);
                }
                // Explicit only: a deep target that exceeds the memory budget fails
                // rather than writing intermediates somewhere the user did not name.
                const spill = options.scratchDir
                    ? {
                          writeFs: new NodeFileSystem(),
                          readFs: new NodeReadFileSystem(),
                          scratchDir: options.scratchDir,
                          remove: (path: string) => unlink(path)
                      }
                    : undefined;
                combined = decimateAction.adaptive
                    ? await decimateSourceAdaptive(combined, pool, {
                          targetCount: keepCount,
                          createDevice: deviceCreator,
                          memoryBudgetBytes: options.memoryBudgetBytes,
                          spill
                      })
                    : await decimateSource(combined, pool, {
                          targetCount: keepCount,
                          createDevice: deviceCreator,
                          memoryBudgetBytes: options.memoryBudgetBytes,
                          spill
                      });
            }

            logger.info(`${fmtCount(combined.meta.numGaussians)} gaussians · ${combined.meta.shBands} SH bands`);
            if (outputFormat !== null) {
                // null output: process for side-effects (e.g. --stats), skip the write
                await writeSource(
                    {
                        filename: outputFilename,
                        outputFormat,
                        source: combined,
                        pool,
                        options,
                        createDevice: deviceCreator
                    },
                    new NodeFileSystem()
                );
            }

            await combined.close();
            phase.end();
            reportDone();
            exit(0);
        }

        // LOD-meta output: keep every level, structurally separate — LODs are
        // overlapping surfaces and are NEVER combined. Levels come from a single
        // streamed-SOG/lcc/lcc2 intrinsic LODs, or from PLY inputs tagged with --tag-lod (env = -1,
        // untagged = level 0). Each level (and the env) is processed independently
        // via processSourceBridged, the levels are stacked, and writeLodSource
        // streams them. With no actions this matches the previous streaming-LOD
        // output byte-for-byte.
        if (!isNullOutput && outputFormat === 'lod') {
            const pool = createChunkDataPool();
            const single =
                inputArgs.length === 1 && !isHttpUrl(inputArgs[0].filename)
                    ? getInputFormat(resolveInput(inputArgs[0].filename).classifyName)
                    : null;

            let perLevel: ChunkSource[] = [];
            let envSource: ChunkSource | null = null;
            let container: ChunkSource | null = null; // shared intrinsic multi-LOD parent
            let inputActions: CliAction[] = [];

            if (single === 'lcc' || single === 'lcc2' || single === 'lod') {
                // Intrinsic multi-LOD: view each level with selectLod (shared parent);
                // env fetched separately. The input's own actions apply per level.
                const { filename: inFile, fileSystem } = resolveInput(inputArgs[0].filename);
                const multi =
                    single === 'lcc2'
                        ? await readLcc2Source(fileSystem, inFile, { ...options, lodSelect: [] }, pool)
                        : single === 'lod'
                          ? await readLodSource(fileSystem, inFile, { ...options, lodSelect: [] }, pool)
                          : await readLccSource(fileSystem, inFile, { ...options, lodSelect: [] }, pool);
                container = multi;
                envSource =
                    single === 'lcc2'
                        ? await readLcc2EnvironmentSource(fileSystem, inFile, pool)
                        : single === 'lod'
                          ? await readLodEnvironmentSource(fileSystem, inFile, pool)
                          : await readLccEnvironmentSource(fileSystem, inFile, pool);
                // --select-lod picks which levels go into the lod-meta (default all).
                perLevel = resolveLodLevels(options.lodSelect, multi.meta.numLods).map((lvl) => selectLod(multi, lvl));
                inputActions = inputArgs[0].processActions;
            } else {
                // PLY inputs grouped by --tag-lod tag (env = -1, untagged = level 0);
                // each input's own actions applied before grouping.
                const tagged = inputArgs.map((a) => {
                    const ply =
                        !isHttpUrl(a.filename) && getInputFormat(resolveInput(a.filename).classifyName) === 'ply';
                    const lods = a.processActions.filter((act) => act.kind === 'lod');
                    const tag = lods.length > 0 ? (lods[lods.length - 1] as { value: number }).value : 0;
                    const rest = stripLodTags(a.processActions);
                    return { arg: a, ply, tag, rest };
                });
                if (!tagged.every((t) => t.ply)) {
                    throw new Error(
                        'lod-meta.json output requires a single streamed-SOG/LCC/LCC2 input, or local PLY input(s) (optionally --tag-lod tagged).'
                    );
                }
                const opened = await Promise.all(
                    tagged.map(async (t) => {
                        const { filename: inFile, fileSystem } = resolveInput(t.arg.filename);
                        const src = await processSourceBridged(
                            await readPly(await fileSystem.createSource(inFile), pool),
                            t.rest,
                            pool,
                            processOptions
                        );
                        return { src, tag: t.tag };
                    })
                );
                const mains = opened.filter((o) => o.tag >= 0);
                if (mains.length === 0) {
                    throw new Error('No Gaussians to write');
                }
                const mainTags = [...new Set(mains.map((m) => m.tag))].sort((a, b) => a - b);
                perLevel = mainTags.map((tag) => {
                    const group = mains.filter((m) => m.tag === tag).map((m) => m.src);
                    return group.length === 1 ? group[0] : concatSource(group, pool);
                });
                const envs = opened.filter((o) => o.tag === -1).map((o) => o.src);
                envSource = envs.length === 0 ? null : envs.length === 1 ? envs[0] : concatSource(envs, pool);
            }

            // Output (and single-input) actions apply PER LEVEL and to the env —
            // never across levels.
            const perLevelActions = stripLodTags([...inputActions, ...outputArg.processActions]);
            if (perLevelActions.length > 0) {
                perLevel = await Promise.all(
                    perLevel.map((s) => processSourceBridged(s, perLevelActions, pool, processOptions))
                );
                if (envSource) envSource = await processSourceBridged(envSource, perLevelActions, pool, processOptions);
            }

            // Levels must share a coordinate space before stacking (stackLods
            // validates and the LOD writer bakes one delta over all levels), so
            // bake to identity when per-input actions left transforms diverged.
            if (perLevel.length > 1) {
                const refTransform = perLevel[0].meta.transform;
                if (!perLevel.every((s) => s.meta.transform.equals(refTransform))) {
                    perLevel = perLevel.map((s) => bakeTransform(s, Transform.IDENTITY));
                }
            }
            const mainSource = perLevel.length === 1 ? perLevel[0] : stackLods(perLevel);
            const total = mainSource.meta.lodCounts.reduce((a, c) => a + c, 0);
            if (total === 0) {
                throw new Error('No Gaussians to write');
            }

            const phase = logger.group(`Output ${outputArg.filename}`, { index: phaseTotal, total: phaseTotal });
            logger.info(
                `${fmtCount(total)} gaussians · ${mainSource.meta.shBands} SH bands · ${mainSource.meta.numLods} LODs (streaming LOD)`
            );
            await writeLodSource(
                {
                    filename: outputFilename,
                    mainSource,
                    envSource,
                    iterations: options.iterations,
                    colorError: options.shColorError,
                    webpEffort: options.webpEffort,
                    createDevice: deviceCreator,
                    sogVersion: options.sogVersion,
                    sogBlind: options.sogBlind,
                    extras: options.sogExtras,
                    chunkCount: options.lodChunkCount,
                    chunkExtent: options.lodChunkExtent,
                    chunkMin: options.lodChunkMin,
                    fileCounts: options.lodFileCount
                },
                new NodeFileSystem()
            );

            await mainSource.close();
            if (container) await container.close();
            if (envSource) await envSource.close();
            phase.end();
            reportDone();
            exit(0);
        }

        // Anything reaching here is a single-scene (non-lod) output carrying --tag-lod
        // *tags*: tags build lod-meta.json levels and don't apply to single-scene
        // output. (Tag-free non-lod conversions and null output ran the single-scene
        // pipeline above; lod-meta output ran the LOD path.)
        throw new Error(
            '--tag-lod tags apply to lod-meta.json output; for single-scene output choose a level with --select-lod (-L).'
        );
    } catch (err) {
        failExit(err);
    }

    reportDone();

    // something in webgpu seems to keep the process alive after returning
    // from main so force exit
    exit(0);
};

export { main };
