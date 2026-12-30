/**
 * Tests for combine() with tables of different spherical-harmonic band counts.
 *
 * `f_rest_*` is channel-major, so which coefficient an index holds depends on
 * the table's own band count.
 */

import assert from 'node:assert';
import { describe, it } from 'node:test';

import {
    Column,
    combine,
    createChunkDataPool,
    DataTable,
    materializeToDataTable,
    MemoryFileSystem,
    MemoryReadFileSystem,
    readPly,
    readSpz,
    Transform,
    writePly,
    writeSpz
} from '../src/lib/index.js';
import { convertToSpace, keepSHBands } from '../src/lib/data-table/index.js';

import { createTestDataTable } from './helpers/test-utils.mjs';

const COEFFS = [0, 3, 8, 15, 24]; // per channel, by band count
class FloatSubclass extends Float32Array {}

const names = (count) => Array.from({ length: count }, (_, i) => `f_rest_${i}`);
const isRest = (column) => column.name.startsWith('f_rest_');
const constant = (name, Type, numRows, value) => new Column(name, new Type(numRows).fill(value));

// Every coefficient holds a value naming its row, channel and position.
const coefficient = (row, channel, k) => row * 1000 + channel * 100 + k + 1;

const table = (bands, firstRow, numRows = 2, Type = Float32Array) => {
    const rows = Array.from({ length: numRows }, (_, i) => firstRow + i);
    const rest = names(COEFFS[bands] * 3).map((name, i) => {
        const channel = Math.floor(i / COEFFS[bands]);
        return new Column(name, Type.from(rows, (row) => coefficient(row, channel, i % COEFFS[bands])));
    });
    return new DataTable([new Column('x', new Float32Array(rows)), ...rest, constant('opacity', Float32Array, numRows, 0)]);
};

const contents = (columns) => columns.map(({ name, data }) => [name, data.constructor.name, Array.from(data)]);

// What matching every column by name and type gives, as combine() did before it knew about SH.
const matchedByNameAndType = (tables) => {
    const numRows = tables.reduce((sum, t) => sum + t.numRows, 0);
    const result = [];
    const find = ({ name, dataType }) => result.find((c) => c.name === name && c.dataType === dataType);
    tables.forEach((t, i) => {
        for (const column of t.columns) {
            // a name repeated in the first input is repeated in the result
            if (i === 0 || !find(column)) result.push(new Column(column.name, new column.data.constructor(numRows)));
        }
    });
    let offset = 0;
    for (const t of tables) {
        for (const column of t.columns) find(column).data.set(column.data, offset);
        offset += t.numRows;
    }
    return result;
};
const assertUnchanged = (tables, message) => {
    assert.deepStrictEqual(contents(combine(tables).columns), contents(matchedByNameAndType(tables)), message);
};

// Coefficients per channel if the table's f_rest_* columns are one plain Float32Array set, else NaN.
const plainCoeffs = (dataTable) => {
    const rest = dataTable.columns.filter(isRest);
    const found = new Set(rest.map((c) => c.name));
    const plain = COEFFS.includes(rest.length / 3) && names(rest.length).every((name) => found.has(name));
    return plain && rest.every((c) => c.data.constructor === Float32Array) ? rest.length / 3 : NaN;
};

// Checks a result against its inputs, whichever of the two ways they have to be combined.
const assertCombined = (tables, message) => {
    const coeffs = tables.map(plainCoeffs);
    if (coeffs.some(Number.isNaN) || new Set(coeffs.filter((n) => n > 0)).size < 2) {
        assertUnchanged(tables, message);
        return false;
    }
    const result = combine(tables);
    const most = Math.max(...coeffs);
    assert.deepStrictEqual(result.columns.filter(isRest).map((c) => c.name).sort(), names(most * 3).sort(), message);
    names(most * 3).forEach((name, i) => {
        const expected = tables.flatMap((t, j) => {
            const source = `f_rest_${Math.floor(i / most) * coeffs[j] + (i % most)}`;
            return Array.from(i % most < coeffs[j] ? t.getColumnByName(source).data : new Float32Array(t.numRows));
        });
        assert.deepStrictEqual(Array.from(result.getColumnByName(name).data), expected, `${message} ${name}`);
    });
    const others = tables.map((t) => new DataTable(t.columns.filter((c) => !isRest(c))));
    assert.deepStrictEqual(
        contents(result.columns.filter((c) => !isRest(c))),
        contents(matchedByNameAndType(others)),
        message
    );
    return true;
};

describe('combine with different SH band counts', () => {
    for (const bands of [[1, 3], [3, 1], [2, 3], [3, 2], [1, 4], [4, 1], [2, 4, 1], [0, 1, 3], [3, 0, 1]]) {
        it(`keeps every coefficient in its channel and position (SH${bands.join(' + SH')})`, () => {
            const tables = bands.map((b, i) => table(b, 1 + i * 2));
            const before = tables.map((t) => contents(t.columns));
            assert.ok(assertCombined(tables));
            assert.deepStrictEqual(tables.map((t) => contents(t.columns)), before, 'inputs are untouched');
        });
    }

    it('handles tables without rows', () => {
        assert.ok(assertCombined([table(1, 1, 0), table(3, 1)]));
        assert.ok(assertCombined([table(1, 1), table(3, 1, 0)]));
    });

    it('rotates each table by its own bands when the transforms differ', () => {
        const low = table(1, 1);
        low.transform = new Transform().fromEulers(0, 90, 0);
        const rotated = convertToSpace(low, Transform.IDENTITY);
        const result = combine([low, table(3, 3)]);
        for (let i = 0; i < 9; i++) {
            const column = result.getColumnByName(`f_rest_${Math.floor(i / 3) * 15 + (i % 3)}`);
            assert.deepStrictEqual(column.data.slice(0, 2), rotated.getColumnByName(`f_rest_${i}`).data);
        }
    });

    const pool = createChunkDataPool();
    const formats = {
        PLY: [
            (dataTable, fs) =>
                writePly(
                    { filename: 'scene', plyData: { comments: [], elements: [{ name: 'vertex', dataTable }] } },
                    fs
                ),
            readPly
        ],
        SPZ: [(dataTable, fs) => writeSpz({ filename: 'scene', dataTable }, fs), readSpz]
    };
    for (const [format, [write, read]] of Object.entries(formats)) {
        for (const bands of [[1, 3], [3, 1]]) {
            it(`reads back from ${format} (SH${bands.join(' + SH')})`, async () => {
                // multiples of 1/8 below 1, which SPZ stores exactly
                const value = (row, channel, k) => (((row * 5 + channel * 3 + k) % 15) - 7) / 8;
                const inputs = bands.map((b, i) => {
                    const splats = createTestDataTable(2, { includeSH: true, shBands: b });
                    splats.transform = Transform.PLY.clone();
                    splats.columns.filter(isRest).forEach(({ data }, j) => {
                        const channel = Math.floor(j / COEFFS[b]);
                        data.set([0, 1].map((r) => value(i * 2 + r, channel, j % COEFFS[b])));
                    });
                    return splats;
                });
                const writeFs = new MemoryFileSystem();
                await write(combine(inputs), writeFs);
                const readFs = new MemoryReadFileSystem();
                readFs.set('scene', writeFs.results.get('scene'));
                const source = await read(await readFs.createSource('scene'), pool);
                const result = convertToSpace(await materializeToDataTable(source, pool), Transform.PLY);
                for (let i = 0; i < 45; i++) {
                    const k = i % 15;
                    const expected = [0, 1, 2, 3].map((row) =>
                        k < COEFFS[bands[row >> 1]] ? value(row, Math.floor(i / 15), k) : 0
                    );
                    const actual = result.getColumnByName(`f_rest_${i}`).data;
                    // + 0 because a stored zero may read back as -0
                    assert.deepStrictEqual(Array.from(actual, (v) => v + 0), expected.map((v) => v + 0), `f_rest_${i}`);
                }
            });
        }
    }
});

describe('combine matches f_rest_* by name and type', () => {
    const bothOrders = (first, second) => {
        for (const tables of [[first, second], [second, first], [table(1, 9), first, second]]) assertUnchanged(tables);
    };

    it('when the band counts are equal', () => {
        for (const bands of [0, 1, 2, 3, 4]) assertUnchanged([table(bands, 1), table(bands, 3), table(0, 5)]);
        const reversed = table(1, 1);
        reversed.columns.reverse();
        assertUnchanged([reversed, table(1, 3)]);
    });

    for (const Type of [Float64Array, Int16Array, Uint32Array]) {
        it(`when an input has ${Type.name} coefficients`, () => {
            bothOrders(table(1, 1, 2, Type), table(1, 3));
            bothOrders(table(1, 1, 2, Type), table(3, 3));
        });
    }

    it('when integer user columns have all nine SH1 names', () => {
        const user = table(0, 1);
        for (const name of names(9)) user.addColumn(constant(name, Uint8Array, 2, 17));
        bothOrders(user, table(3, 3));
    });

    it('when an input has a typed array subclass', () => {
        bothOrders(table(1, 1, 2, FloatSubclass), table(3, 3));
        // converting between transforms replaces the subclass, which must not change the outcome
        const low = table(1, 1, 2, FloatSubclass);
        low.transform = new Transform().fromEulers(0, 90, 0);
        const inputs = [low, table(3, 3)];
        const converted = inputs.map((t) => convertToSpace(t, Transform.IDENTITY));
        assert.deepStrictEqual(contents(combine(inputs).columns), contents(matchedByNameAndType(converted)));
    });

    const irregular = {
        'a single one': ['f_rest_3'],
        'a gap': names(9).filter((name) => name !== 'f_rest_4'),
        'nine with a gap': names(10).filter((name) => name !== 'f_rest_4'),
        'ten': names(10),
        '73': names(73),
        'a repeated name': [...names(9), 'f_rest_3'],
        'a name without a number': [...names(9), 'f_rest_quality']
    };
    for (const [label, extraNames] of Object.entries(irregular)) {
        it(`when an input has ${label}`, () => {
            const user = table(0, 1);
            extraNames.forEach((name, i) => user.addColumn(constant(name, Float32Array, 2, -i - 1)));
            bothOrders(user, table(3, 3));
        });
    }
});

it('combine follows one of the two rules at every step of random sequences', () => {
    let state = 1;
    const random = (n) => {
        state = (state * 48271) % 2147483647;
        return state % n;
    };
    const create = () => {
        // unusual inputs are rare, since a result made from one stays unusual
        const Type = random(12) ? Float32Array : [Float64Array, Uint8Array, FloatSubclass][random(3)];
        const dataTable = table(random(5), 1 + random(30), random(3), Type);
        if (random(12) === 0) {
            const name = ['f_rest_0', 'f_rest_3', 'f_rest_9', 'f_rest_24', 'f_rest_quality', 'tag'][random(6)];
            dataTable.addColumn(constant(name, [Float32Array, Uint32Array][random(2)], dataTable.numRows, 17));
        }
        if (random(4) === 0) dataTable.columns.reverse();
        return dataTable;
    };
    const counts = { moved: 0, unchanged: 0 };
    for (let sequence = 0; sequence < 300; sequence++) {
        let current = create();
        for (let step = 0; step < 4; step++) {
            if (random(4) === 0) current = keepSHBands(current, random(4));
            const tables = [current, ...Array.from({ length: 1 + random(2) }, create)];
            if (random(2)) tables.reverse();
            const moved = assertCombined(tables, `sequence ${sequence} step ${step}`);
            counts[moved ? 'moved' : 'unchanged']++;
            current = combine(tables);
        }
    }
    assert.ok(counts.moved > 100 && counts.unchanged > 100, JSON.stringify(counts));
});
