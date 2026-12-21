import assert from 'node:assert/strict';
import fs from 'node:fs';
import { it } from 'node:test';

import { getGpuSelectionWarning } from '../src/cli/gpu-selection.ts';

const amd = { vendor: 'amd', description: 'AMD Radeon Graphics' };

it('reports the actual auto-selected GPU when Linux sees an NVIDIA device outside WebGPU', (t) => {
    t.mock.method(fs, 'readdirSync', (path) => {
        assert.equal(path, '/proc/driver/nvidia/gpus');
        return ['0000:01:00.0'];
    });
    const message = getGpuSelectionWarning(amd, undefined, 'linux');
    assert.match(message, /AMD Radeon Graphics/);
    assert.match(message, /NVIDIA/);
    assert.match(message, /--list-gpus/);
    assert.match(message, /Vulkan/);
});

it('skips the driver probe for explicit selections, NVIDIA, unknown vendors and non-Linux hosts', (t) => {
    const probe = t.mock.method(fs, 'readdirSync', () => ['0000:01:00.0']);
    assert.equal(getGpuSelectionWarning(amd, 'AMD Radeon Graphics', 'linux'), undefined);
    assert.equal(getGpuSelectionWarning({ vendor: 'nvidia' }, undefined, 'linux'), undefined);
    assert.equal(getGpuSelectionWarning({ vendor: 'NVIDIA Corporation' }, undefined, 'linux'), undefined);
    assert.equal(getGpuSelectionWarning({ vendor: '' }, undefined, 'linux'), undefined);
    assert.equal(getGpuSelectionWarning(undefined, undefined, 'linux'), undefined);
    assert.equal(getGpuSelectionWarning(amd, undefined, 'darwin'), undefined);
    assert.equal(probe.mock.callCount(), 0);
});

it('stays silent if the NVIDIA driver directory is empty or inaccessible', (t) => {
    const probe = t.mock.method(fs, 'readdirSync', () => []);
    assert.equal(getGpuSelectionWarning(amd, undefined, 'linux'), undefined);
    probe.mock.mockImplementation(() => {
        throw new Error('permission denied');
    });
    assert.equal(getGpuSelectionWarning(amd, undefined, 'linux'), undefined);
});
