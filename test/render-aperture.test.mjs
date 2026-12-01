import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { Vec3 } from 'playcanvas';

import { aperturePoints, buildCameraBasis, lensCamera } from '../src/lib/render/camera.js';
import { writeImage } from '../src/lib/writers/write-image.js';

// the lens views a fixed lens-only frame renders (see sampling.ts)
const buildApertureCameras = (camera, radius, samples) => {
    const points = aperturePoints(samples);
    return Array.from({ length: samples }, (_, i) => lensCamera(camera, radius, points[i * 2], points[i * 2 + 1]));
};

const project = (camera, point) => {
    const b = buildCameraBasis(camera);
    const p = point.clone().sub(b.eye);
    return [
        b.focalX * p.dot(b.right) / p.dot(b.forward) + camera.width / 2 + b.offsetX,
        b.focalY * p.dot(b.down) / p.dot(b.forward) + camera.height / 2 + b.offsetY
    ];
};

describe('aperture cameras', () => {
    it('rejects invalid sampling settings and ortho depth of field before creating a device', async () => {
        const options = { createDevice: () => assert.fail('validation must run before device creation') };
        for (const samples of [0, -1, 1.5, NaN, Infinity]) {
            await assert.rejects(writeImage({ ...options, fStop: 1, samples }, null), /samples must be a positive integer/);
            await assert.rejects(writeImage({ ...options, fStop: 1, maxSamples: samples }, null), /max-samples must be a positive integer/);
        }
        for (const quality of ['best', 0, -1, NaN]) {
            await assert.rejects(writeImage({ ...options, fStop: 1, quality }, null), /Invalid sampling quality/);
        }
        await assert.rejects(writeImage({ ...options, projection: 'ortho', orthoHeight: 1, fStop: 2 }, null), /not valid with --projection ortho/);
        await assert.rejects(writeImage({ ...options, projection: 'ortho' }, null), /positive --ortho-height/);
    });

    const camera = {
        position: new Vec3(2, 3, 5), target: new Vec3(-1, 0, 0), up: new Vec3(0, 1, 0),
        width: 800, height: 600, fovY: Math.PI / 3, near: 0.1, focusDistance: 4
    };

    it('keeps the entire focus plane aligned for a rotated camera', () => {
        const b = buildCameraBasis(camera);
        const views = buildApertureCameras(camera, 0.2, 32);
        for (const [x, y] of [[0, 0], [-1, 0.5], [1.5, -1]]) {
            const point = camera.position.clone().add(b.forward.clone().mulScalar(4))
            .add(b.right.clone().mulScalar(x)).add(b.down.clone().mulScalar(y));
            const expected = project(camera, point);
            for (const view of views) {
                const actual = project(view, point);
                assert.ok(Math.abs(actual[0] - expected[0]) < 1e-10);
                assert.ok(Math.abs(actual[1] - expected[1]) < 1e-10);
                assert.equal(view.apertureScale, 0);
            }
        }
    });

    it('keeps odd aperture samples off center without reducing the disk second moment', () => {
        const radius = 0.2;
        for (const count of [3, 5, 17, 31, 33]) {
            const views = buildApertureCameras(camera, radius, count);
            const mean = new Vec3();
            let radiusSquared = 0;
            for (const view of views) {
                const offset = view.position.clone().sub(camera.position);
                assert.ok(offset.length() > 1e-12, `${count}: no pinhole contribution`);
                mean.add(offset);
                radiusSquared += offset.lengthSq();
            }
            assert.ok(mean.length() < 1e-12, `${count}: centered lens`);
            assert.ok(Math.abs(radiusSquared / count - radius * radius / 2) < 1e-12, `${count}: uniform disk second moment`);
        }
    });

    it('samples a centered disk and produces the expected defocus displacement', () => {
        const b = buildCameraBasis(camera);
        const point = camera.position.clone().add(b.forward.clone().mulScalar(2));
        const base = project(camera, point);
        for (const count of [1, 2, 3, 5, 16, 31, 32, 33, 64]) {
            const mean = new Vec3();
            const views = buildApertureCameras(camera, 0.2, count);
            assert.equal(views.length, count);
            for (const view of views) {
                const offset = view.position.clone().sub(camera.position);
                mean.add(offset);
                assert.ok(offset.length() <= 0.2 + 1e-12);
                assert.ok(Math.abs(offset.dot(b.forward)) < 1e-12);
                const actual = project(view, point);
                assert.ok(Math.abs(actual[0] - base[0] - b.focalX * offset.dot(b.right) * (1 / 4 - 1 / 2)) < 1e-10);
                assert.ok(Math.abs(actual[1] - base[1] - b.focalY * offset.dot(b.down) * (1 / 4 - 1 / 2)) < 1e-10);
            }
            assert.ok(mean.length() < 1e-12);
        }
    });
});
