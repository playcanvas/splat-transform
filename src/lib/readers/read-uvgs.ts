import { SH_REST_COUNTS } from '../chunk';
import type { SHBands } from '../chunk';
import { Column, DataTable } from '../data-table';
import type { ReadSource } from '../io/read';
import { Transform } from '../utils';
import { decodeNpyFloat32 } from '../utils/npy';

const DC_CHANNELS = 14;

const REST_TO_BANDS: Readonly<Record<number, SHBands>> = {
    0: 0,
    [SH_REST_COUNTS[1]]: 1,
    [SH_REST_COUNTS[2]]: 2,
    [SH_REST_COUNTS[3]]: 3,
    [SH_REST_COUNTS[4]]: 4
};

const uvgsError = (message: string): Error => new Error(`readUvgs: ${message}`);

const isValidChannels = (c: number): boolean => REST_TO_BANDS[c - DC_CHANNELS] !== undefined;

type UvgsLayout = {
    height: number;
    width: number;
    channels: number;
    layers: number;
    /** `hwck` is `(H, W, C, K)`; `hwkc` is `(H, W, K, C)`; `hwc` is `(H, W, C)`. */
    layout: 'hwc' | 'hwck' | 'hwkc';
};

const interpretShape = (shape: number[]): UvgsLayout => {
    if (shape.length === 3) {
        const [height, width, channels] = shape;
        if (!isValidChannels(channels)) {
            throw uvgsError(`unsupported channel count ${channels}`);
        }
        return { height, width, channels, layers: 1, layout: 'hwc' };
    }
    if (shape.length !== 4) {
        throw uvgsError(`expected rank 3 or 4, got ${shape.length}`);
    }

    const [height, width, a, b] = shape;
    const aOk = isValidChannels(a);
    const bOk = isValidChannels(b);
    if (aOk && !bOk) {
        return { height, width, channels: a, layers: b, layout: 'hwck' };
    }
    if (bOk && !aOk) {
        return { height, width, channels: b, layers: a, layout: 'hwkc' };
    }
    if (aOk && bOk) {
        // Ambiguous K == C; prefer the mapping-script layout (H, W, C, K).
        return { height, width, channels: a, layers: b, layout: 'hwck' };
    }
    throw uvgsError(`unsupported UVGS shape (${shape.join(', ')})`);
};

const channelNames = (channels: number): string[] => {
    const names = [
        'x',
        'y',
        'z',
        'scale_0',
        'scale_1',
        'scale_2',
        'rot_0',
        'rot_1',
        'rot_2',
        'rot_3',
        'opacity',
        'f_dc_0',
        'f_dc_1',
        'f_dc_2'
    ];
    for (let i = 0; i < channels - DC_CHANNELS; i++) {
        names.push(`f_rest_${i}`);
    }
    return names;
};

const cellOffset = (layout: UvgsLayout, h: number, w: number, k: number): number => {
    const { width, channels, layers } = layout;
    if (layout.layout === 'hwc') {
        return (h * width + w) * channels;
    }
    if (layout.layout === 'hwck') {
        return (h * width + w) * channels * layers + k;
    }
    return ((h * width + w) * layers + k) * channels;
};

const readChannel = (data: Float32Array, layout: UvgsLayout, h: number, w: number, k: number, c: number): number => {
    if (layout.layout === 'hwck') {
        // (H, W, C, K): channel stride is K
        return data[cellOffset(layout, h, w, 0) + c * layout.layers + k];
    }
    return data[cellOffset(layout, h, w, k) + c];
};

/**
 * Reads a UVGS NumPy `.npy` map into a data table.
 *
 * Empty (all-zero) UV cells are skipped. Values are PLY-space attributes
 * (log scale, logit opacity), so the returned table carries `Transform.PLY`.
 *
 * @param source - Source containing the `.npy` bytes. The caller owns and closes it.
 * @returns A data table of the non-empty Gaussians.
 * @throws If the file is not a supported float32 UVGS map.
 * @ignore
 */
const readUvgs = async (source: ReadSource): Promise<DataTable> => {
    const bytes = await source.read().readAll();
    const { shape, data } = decodeNpyFloat32(bytes);
    const layout = interpretShape(shape);
    const { height, width, channels, layers } = layout;
    if (height < 1 || width < 1 || layers < 1) {
        throw uvgsError(`invalid map size ${height}x${width}x${layers}`);
    }

    const names = channelNames(channels);
    const rows: number[][] = names.map((): number[] => []);

    for (let h = 0; h < height; h++) {
        for (let w = 0; w < width; w++) {
            for (let k = 0; k < layers; k++) {
                let empty = true;
                const values = new Array<number>(channels);
                for (let c = 0; c < channels; c++) {
                    const v = readChannel(data, layout, h, w, k, c);
                    values[c] = v;
                    if (v !== 0) empty = false;
                }
                if (empty) continue;
                for (let c = 0; c < channels; c++) {
                    rows[c].push(values[c]);
                }
            }
        }
    }

    const columns = names.map((name, i) => new Column(name, new Float32Array(rows[i])));
    return new DataTable(columns, Transform.PLY);
};

export { readUvgs };
export type { UvgsLayout };
