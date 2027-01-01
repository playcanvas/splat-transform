import { basename } from 'pathe';

import { SH_REST_COUNTS } from '../chunk';
import type { SHBands } from '../chunk';
import type { DataTable } from '../data-table';
import { convertToSpace } from '../data-table';
import type { FileSystem } from '../io/write';
import { logger, Transform } from '../utils';
import { encodeNpyFloat32 } from '../utils/npy';
import { assignTopK, equirectPixel, sphericalPixel } from '../uvgs/mapping';
import type { UvgsHit } from '../uvgs/mapping';

import { logWrittenFile } from './utils';

const DC_CHANNELS = 14;

type UvgsMapping = 'S' | 'R';

type WriteUvgsOptions = {
    filename: string;
    dataTable: DataTable;
    /** UV map height and width. Default: 1024. */
    size?: number;
    /** Top-K layers per pixel. Default: 8. */
    layers?: number;
    /** `S` spherical (default) or `R` equirectangular. */
    mapping?: UvgsMapping;
};

const writeError = (message: string): Error => new Error(`writeUvgs: ${message}`);

const restCount = (dataTable: DataTable): number => {
    let n = 0;
    while (dataTable.getColumnByName(`f_rest_${n}`)) n++;
    return n;
};

const bandsForRest = (rest: number): SHBands => {
    const entry = (Object.entries(SH_REST_COUNTS) as [string, number][]).find(([, count]) => count === rest);
    if (!entry) {
        throw writeError(`unrecognized f_rest count ${rest}`);
    }
    return Number(entry[0]) as SHBands;
};

const requireColumn = (dataTable: DataTable, name: string): Float32Array => {
    const col = dataTable.getColumnByName(name);
    if (!col) {
        throw writeError(`missing column '${name}'`);
    }
    return col.data as Float32Array;
};

/**
 * Writes a Gaussian splat table as a UVGS NumPy `.npy` map.
 *
 * The table is converted to PLY space, then each Gaussian is projected onto
 * a UV grid. Each pixel keeps the top-K Gaussians by opacity; others are
 * dropped. Empty cells are zeros. Output shape is `(H, W, C, K)`.
 *
 * @param options - Filename, table, and optional map size / layers / mapping.
 * @param fs - File system for writing the output file.
 * @ignore
 */
const writeUvgs = async (options: WriteUvgsOptions, fs: FileSystem): Promise<void> => {
    const size = options.size ?? 1024;
    const layers = options.layers ?? 8;
    const mapping = options.mapping ?? 'S';
    if (!Number.isInteger(size) || size < 1) {
        throw writeError(`invalid size ${size}`);
    }
    if (!Number.isInteger(layers) || layers < 1) {
        throw writeError(`invalid layers ${layers}`);
    }
    if (mapping !== 'S' && mapping !== 'R') {
        throw writeError(`invalid mapping '${mapping}'`);
    }

    const dataTable = convertToSpace(options.dataTable, Transform.PLY);
    const rest = restCount(dataTable);
    bandsForRest(rest);
    const channels = DC_CHANNELS + rest;

    const x = requireColumn(dataTable, 'x');
    const y = requireColumn(dataTable, 'y');
    const z = requireColumn(dataTable, 'z');
    const scale0 = requireColumn(dataTable, 'scale_0');
    const scale1 = requireColumn(dataTable, 'scale_1');
    const scale2 = requireColumn(dataTable, 'scale_2');
    const rot0 = requireColumn(dataTable, 'rot_0');
    const rot1 = requireColumn(dataTable, 'rot_1');
    const rot2 = requireColumn(dataTable, 'rot_2');
    const rot3 = requireColumn(dataTable, 'rot_3');
    const opacity = requireColumn(dataTable, 'opacity');
    const dc0 = requireColumn(dataTable, 'f_dc_0');
    const dc1 = requireColumn(dataTable, 'f_dc_1');
    const dc2 = requireColumn(dataTable, 'f_dc_2');
    const restCols = Array.from({ length: rest }, (_, i) => requireColumn(dataTable, `f_rest_${i}`));

    logger.warn('UVGS export keeps the top-K Gaussians per UV pixel; some Gaussians may be dropped');

    const hits: UvgsHit[] = [];
    for (let i = 0; i < dataTable.numRows; i++) {
        const pixel =
            mapping === 'S'
                ? sphericalPixel(x[i], y[i], z[i], size, size)
                : equirectPixel(x[i], y[i], z[i], size, size);
        if (!pixel) continue;
        hits.push({ row: pixel.row, col: pixel.col, index: i, opacity: opacity[i] });
    }

    const assigned = assignTopK(hits, size, size, layers);
    const data = new Float32Array(size * size * channels * layers);

    const writeCell = (row: number, col: number, k: number, index: number) => {
        const base = (row * size + col) * channels * layers;
        const put = (c: number, v: number) => {
            data[base + c * layers + k] = v;
        };
        put(0, x[index]);
        put(1, y[index]);
        put(2, z[index]);
        put(3, scale0[index]);
        put(4, scale1[index]);
        put(5, scale2[index]);
        put(6, rot0[index]);
        put(7, rot1[index]);
        put(8, rot2[index]);
        put(9, rot3[index]);
        put(10, opacity[index]);
        put(11, dc0[index]);
        put(12, dc1[index]);
        put(13, dc2[index]);
        for (let r = 0; r < rest; r++) {
            put(14 + r, restCols[r][index]);
        }
    };

    for (let row = 0; row < size; row++) {
        for (let col = 0; col < size; col++) {
            for (let k = 0; k < layers; k++) {
                const index = assigned[(row * size + col) * layers + k];
                if (index >= 0) {
                    writeCell(row, col, k, index);
                }
            }
        }
    }

    const writingGroup = logger.group('Writing');
    const writer = await fs.createWriter(options.filename);
    await writer.write(encodeNpyFloat32(data, [size, size, channels, layers]));
    await writer.close();
    logWrittenFile(basename(options.filename), writer.bytesWritten);
    writingGroup.end();
};

export { writeUvgs };
export type { UvgsMapping, WriteUvgsOptions };
