import { basename } from 'pathe';

import { withOpacityLogit } from '../data-table';
import type { DataTable } from '../data-table';
import { writeFile } from '../io/write';
import type { FileSystem } from '../io/write';
import type { SplatModel } from '../splat-model';
import { dataTableToGaussianCloud, getSpzModule, makeSpzPackOptions } from '../spz-module';
import { logger } from '../utils';

import { logWrittenFile } from './utils';

type WriteSpzOptions = {
    filename: string;
    dataTable: DataTable;
    model?: SplatModel;
    version?: 3 | 4;
};

// SPZ stores positions as 24-bit fixed point. The encoder always uses 12
// fractional bits, so a coordinate past ±2048 wraps around to the other side of
// the scene. Readers take the number of fractional bits from the header, so a
// larger scene can be stored by using fewer of them.
const ENCODER_FRACTIONAL_BITS = 12;
const MAX_FIXED_POSITION = 0x7fffff;
const FRACTIONAL_BITS_OFFSET = 13; // u8, same offset in every header version

const fitsFixedPosition = (coord: number, fractionalBits: number): boolean =>
    Math.round(Math.abs(coord) * 2 ** fractionalBits) <= MAX_FIXED_POSITION;

/**
 * Find the most fractional bits (at most the encoder's 12) that hold every
 * finite position, and count the gaussians that don't fit in the encoder's 12.
 *
 * @param positions - Interleaved xyz positions.
 * @returns The fractional bits and the number of gaussians past the 12-bit range.
 * @ignore
 */
const choosePositionPrecision = (positions: Float32Array): { fractionalBits: number; numFar: number } => {
    let extent = 0;
    let numFar = 0;
    for (let i = 0; i < positions.length; i += 3) {
        let far = false;
        for (let j = i; j < i + 3; j++) {
            if (!Number.isFinite(positions[j])) continue;
            extent = Math.max(extent, Math.abs(positions[j]));
            far ||= !fitsFixedPosition(positions[j], ENCODER_FRACTIONAL_BITS);
        }
        if (far) numFar++;
    }

    let fractionalBits = ENCODER_FRACTIONAL_BITS;
    while (!fitsFixedPosition(extent, fractionalBits)) {
        if (fractionalBits === 0) {
            throw new Error(
                `spz cannot store coordinates past ±${MAX_FIXED_POSITION} (found ${extent}); filter out distant gaussians first`
            );
        }
        fractionalBits--;
    }
    return { fractionalBits, numFar };
};

const pipeBytes = async (data: Uint8Array, transform: CompressionStream | DecompressionStream): Promise<Uint8Array> => {
    const stream = new Blob([data as Uint8Array<ArrayBuffer>]).stream().pipeThrough(transform);
    return new Uint8Array(await new Response(stream).arrayBuffer());
};

// Set the header's fractional bits. v4 headers are plaintext; a v3 file is one
// gzip stream, so it is unpacked and packed again.
const setFractionalBits = async (bytes: Uint8Array, version: 3 | 4, fractionalBits: number): Promise<Uint8Array> => {
    const raw = version === 4 ? bytes : await pipeBytes(bytes, new DecompressionStream('gzip'));
    raw[FRACTIONAL_BITS_OFFSET] = fractionalBits;
    return version === 4 ? raw : pipeBytes(raw, new CompressionStream('gzip'));
};

/**
 * Writes Gaussian splat data to a bundled SPZ file using the official SPZ
 * WebAssembly backend. Scenes that extend past ±2048 are stored with coarser
 * positions, so that they still fit the format's 24-bit coordinates.
 *
 * @param options - Options including filename and dataTable.
 * @param fs - File system for writing the output file.
 * @ignore
 */
const writeSpz = async (options: WriteSpzOptions, fs: FileSystem) => {
    const { filename, dataTable, model = 'default', version = 4 } = options;
    const writingGroup = logger.group('Writing');

    // SPZ's header has an antialiased bit but no 2DGS state. The third scale
    // still encodes: SPZ's quantized log-scale range saturates at its floor, so
    // the flat axis survives as the smallest scale the format can express.
    if (model === '2dgs') {
        logger.warn('spz cannot represent a 2dgs scene; writing it as ordinary gaussians with a minimal third scale');
    }

    const spz = await getSpzModule();
    const packOptions = await makeSpzPackOptions({ version });
    const cloud = dataTableToGaussianCloud(withOpacityLogit(dataTable), model);

    const { fractionalBits, numFar } = choosePositionPrecision(cloud.positions);
    const rescale = fractionalBits !== ENCODER_FRACTIONAL_BITS;
    if (rescale) {
        logger.warn(
            `${numFar} of ${cloud.numPoints} gaussians are past ±2048, so spz positions are rounded to ${2 ** -fractionalBits} units instead of ${2 ** -ENCODER_FRACTIONAL_BITS}; if they are outliers, filter them out to keep full precision`
        );
        // a power of two, so this only changes the float's exponent
        const scale = 2 ** (fractionalBits - ENCODER_FRACTIONAL_BITS);
        for (let i = 0; i < cloud.positions.length; i++) cloud.positions[i] *= scale;
    }

    let bytes = spz.saveSpzToBuffer(cloud, packOptions);

    if (version === 4) {
        if (!(bytes[0] === 0x4e && bytes[1] === 0x47 && bytes[2] === 0x53 && bytes[3] === 0x50)) {
            throw new Error('SPZ writer requested version 4 but the backend did not emit an NGSP header');
        }
    } else if (!(bytes[0] === 0x1f && bytes[1] === 0x8b)) {
        throw new Error('SPZ writer requested a legacy version but the backend did not emit gzip-compressed output');
    }

    if (rescale) bytes = await setFractionalBits(bytes, version, fractionalBits);

    await writeFile(fs, filename, bytes);

    logWrittenFile(basename(filename), bytes.byteLength);
    writingGroup.end();
};

export { writeSpz };
