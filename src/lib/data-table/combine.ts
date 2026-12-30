import { OPACITY_LINEAR_COLUMN } from '../chunk';
import { logger, Transform } from '../utils';

import type { TypedArray } from './data-table';
import { Column, DataTable } from './data-table';
import { getSHBands } from './sh-bands';
import { convertToSpace } from './transform';

const isSHRest = (column: Column) => column.name.startsWith('f_rest_');

/**
 * SH coefficients per channel of a table, 0 if it has no `f_rest_*` column. Null if its `f_rest_*`
 * columns are anything but the plain Float32Array columns of one band count.
 */
const getSHCoeffs = (dataTable: DataTable): number | null => {
    const rest = dataTable.columns.filter(isSHRest);
    const coeffs = [0, 3, 8, 15, 24][getSHBands(dataTable)];
    return rest.length === coeffs * 3 && rest.every(({ data }) => data.constructor === Float32Array) ? coeffs : null;
};

/** The table with its SH at the channel-major positions of a higher band count, missing bands zero. */
const widenSH = (dataTable: DataTable, from: number, to: number): DataTable => {
    const zeros = new Float32Array(dataTable.numRows);
    const rest = Array.from({ length: to * 3 }, (_, i) => {
        const k = i % to;
        const source = `f_rest_${Math.floor(i / to) * from + k}`;
        return new Column(`f_rest_${i}`, k < from ? dataTable.getColumnByName(source)!.data : zeros);
    });
    const columns = dataTable.columns.filter((column) => !isSHRest(column));
    columns.splice(dataTable.columns.findIndex(isSHRest), 0, ...rest);
    return new DataTable(columns, dataTable.transform);
};

/**
 * Combines multiple DataTables into a single DataTable.
 *
 * Merges rows from all input tables. Columns are matched by name and type;
 * columns that don't exist in all tables will have undefined values for
 * rows from tables lacking that column, except `opacity_linear`, which is
 * filled from those rows' `opacity` (`sigmoid(opacity)`, what its absence means).
 *
 * SH coefficients keep their channel and position when tables have different band
 * counts, and missing bands are zero. This applies only if the `f_rest_*` columns of
 * every table that has any are Float32Array and exactly those of 1, 2, 3 or 4 bands.
 *
 * If tables have differing source transforms, all data is first converted
 * to engine coordinate space (identity transform) before combining.
 *
 * @param dataTables - Array of DataTables to combine.
 * @returns A new DataTable containing all rows from all input tables.
 *
 * @example
 * ```ts
 * const combined = combine([tableA, tableB, tableC]);
 * console.log(combined.numRows); // tableA.numRows + tableB.numRows + tableC.numRows
 * ```
 */
const combine = (dataTables: DataTable[]): DataTable => {
    if (dataTables.length === 1) {
        return dataTables[0];
    }

    // Check if all transforms match the first table's transform
    const refTransform = dataTables[0].transform;
    const allMatch = dataTables.every((dt) => dt.transform.equals(refTransform));

    let tables = dataTables;
    let resultTransform = refTransform;

    if (!allMatch) {
        logger.warn('Combining DataTables with different source transforms; converting to engine space.');
        tables = dataTables.map((dt) => convertToSpace(dt, Transform.IDENTITY));
        resultTransform = Transform.IDENTITY;
    }

    // f_rest_* positions depend on the band count, so move them all to those of the highest one
    const coeffs = dataTables.map(getSHCoeffs);
    if (!coeffs.includes(null)) {
        const most = coeffs.reduce((a, b) => Math.max(a, b));
        tables = tables.map((dt, i) => (coeffs[i] && coeffs[i] < most ? widenSH(dt, coeffs[i], most) : dt));
    }

    const findMatchingColumn = (columns: Column[], column: Column) => {
        for (let i = 0; i < columns.length; ++i) {
            if (columns[i].name === column.name && columns[i].dataType === column.dataType) {
                return columns[i];
            }
        }
        return null;
    };

    // make unique list of columns where name and type must match
    const columns = tables[0].columns.slice();
    for (let i = 1; i < tables.length; ++i) {
        const dataTable = tables[i];
        for (let j = 0; j < dataTable.columns.length; ++j) {
            if (!findMatchingColumn(columns, dataTable.columns[j])) {
                columns.push(dataTable.columns[j]);
            }
        }
    }

    // count total number of rows
    const totalRows = tables.reduce((sum, dataTable) => sum + dataTable.numRows, 0);

    // construct output dataTable
    const resultColumns = columns.map((column) => {
        const constructor = column.data.constructor as new (length: number) => TypedArray;
        return new Column(column.name, new constructor(totalRows));
    });
    const result = new DataTable(resultColumns, resultTransform);

    // copy data
    let rowOffset = 0;
    for (let i = 0; i < tables.length; ++i) {
        const dataTable = tables[i];

        for (let j = 0; j < dataTable.columns.length; ++j) {
            const column = dataTable.columns[j];
            const targetColumn = findMatchingColumn(result.columns, column);
            targetColumn.data.set(column.data, rowOffset);
        }

        rowOffset += dataTable.numRows;
    }

    // opacity_linear's absence means sigmoid(opacity), not the zero a missing column is left at
    const linear = result.getColumnByName(OPACITY_LINEAR_COLUMN)?.data;
    if (linear) {
        let start = 0;
        for (const dataTable of tables) {
            const opacity = dataTable.getColumnByName('opacity')?.data;
            if (!dataTable.hasColumn(OPACITY_LINEAR_COLUMN) && opacity) {
                for (let r = 0; r < dataTable.numRows; r++) linear[start + r] = 1 / (1 + Math.exp(-opacity[r]));
            }
            start += dataTable.numRows;
        }
    }

    return result;
};

export { combine };
