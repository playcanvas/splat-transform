/**
 * Minimal NumPy `.npy` codec for little-endian float32 C-order arrays.
 *
 * UVGS maps are stored as this subset of the NumPy format. Other dtypes,
 * Fortran order, and object arrays are rejected.
 */

const MAGIC = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59]; // \x93NUMPY
const ALIGN = 64;

const npyError = (message: string): Error => new Error(`npy: ${message}`);

const product = (shape: readonly number[]): number => {
    let n = 1;
    for (const d of shape) {
        if (!Number.isInteger(d) || d < 0) {
            throw npyError(`invalid dimension ${d}`);
        }
        n *= d;
    }
    return n;
};

const parseHeader = (header: string): { descr: string; fortran: boolean; shape: number[] } => {
    const descrMatch = header.match(/'descr'\s*:\s*'([^']+)'/);
    const fortranMatch = header.match(/'fortran_order'\s*:\s*(True|False)/);
    const shapeMatch = header.match(/'shape'\s*:\s*\(([^)]*)\)/);
    if (!descrMatch || !fortranMatch || !shapeMatch) {
        throw npyError('invalid header');
    }
    const shapeBody = shapeMatch[1].trim();
    const shape =
        shapeBody.length === 0
            ? []
            : shapeBody
                  .split(',')
                  .map((s) => s.trim())
                  .filter((s) => s.length > 0)
                  .map((s) => Number(s));
    return { descr: descrMatch[1], fortran: fortranMatch[1] === 'True', shape };
};

/**
 * Encode a C-order float32 array as a NumPy v1.0 `.npy` file.
 *
 * @param data - Packed C-order values. Length must equal the product of `shape`.
 * @param shape - Array dimensions.
 * @returns The `.npy` file bytes.
 */
const encodeNpyFloat32 = (data: Float32Array, shape: readonly number[]): Uint8Array => {
    const count = product(shape);
    if (data.length !== count) {
        throw npyError(`data length ${data.length} does not match shape product ${count}`);
    }

    const shapeLit = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
    let header = `{'descr': '<f4', 'fortran_order': False, 'shape': ${shapeLit}, }`;
    const prefix = 10; // magic(6) + version(2) + header_len(2)
    const unpadded = prefix + header.length + 1; // + newline
    const pad = (ALIGN - (unpadded % ALIGN)) % ALIGN;
    header = `${header}${' '.repeat(pad)}\n`;

    const headerBytes = new TextEncoder().encode(header);
    const out = new Uint8Array(prefix + headerBytes.length + data.byteLength);
    out.set(MAGIC, 0);
    out[6] = 1;
    out[7] = 0;
    out[8] = headerBytes.length & 0xff;
    out[9] = (headerBytes.length >> 8) & 0xff;
    out.set(headerBytes, prefix);
    out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), prefix + headerBytes.length);
    return out;
};

/**
 * Decode a NumPy `.npy` file holding a little-endian float32 C-order array.
 *
 * @param bytes - The `.npy` file bytes.
 * @returns The array shape and packed values.
 * @throws If the file is not a supported float32 C-order `.npy`.
 */
const decodeNpyFloat32 = (bytes: Uint8Array): { shape: number[]; data: Float32Array } => {
    if (bytes.length < 10) {
        throw npyError('truncated header');
    }
    for (let i = 0; i < MAGIC.length; i++) {
        if (bytes[i] !== MAGIC[i]) {
            throw npyError('missing NumPy magic');
        }
    }
    const major = bytes[6];
    const minor = bytes[7];
    if (!((major === 1 && minor === 0) || major === 2 || major === 3)) {
        throw npyError(`unsupported version ${major}.${minor}`);
    }

    let headerLen: number;
    let dataOffset: number;
    if (major === 1) {
        headerLen = bytes[8] | (bytes[9] << 8);
        dataOffset = 10 + headerLen;
    } else {
        if (bytes.length < 12) {
            throw npyError('truncated header');
        }
        headerLen = bytes[8] | (bytes[9] << 8) | (bytes[10] << 16) | (bytes[11] << 24);
        dataOffset = 12 + headerLen;
    }
    if (dataOffset > bytes.length) {
        throw npyError('truncated header');
    }

    const header = new TextDecoder('latin1').decode(bytes.subarray(major === 1 ? 10 : 12, dataOffset));
    const { descr, fortran, shape } = parseHeader(header);
    if (fortran) {
        throw npyError('Fortran-order arrays are not supported');
    }
    if (descr !== '<f4' && descr !== '|f4' && descr !== '=f4') {
        throw npyError(`unsupported dtype '${descr}'`);
    }

    const count = product(shape);
    const payload = bytes.subarray(dataOffset);
    if (payload.byteLength < count * 4) {
        throw npyError('truncated payload');
    }

    const data = new Float32Array(count);
    const view = new DataView(payload.buffer, payload.byteOffset, count * 4);
    for (let i = 0; i < count; i++) {
        data[i] = view.getFloat32(i * 4, true);
    }
    return { shape, data };
};

export { decodeNpyFloat32, encodeNpyFloat32 };
