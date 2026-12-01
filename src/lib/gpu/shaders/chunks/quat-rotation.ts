/**
 * Quaternion → 3×3 rotation matrix, with early-out on zero-length quat.
 *
 * Reads:   rotW, rotX, rotY, rotZ (raw input quat components from the
 *          splat decode)
 * Defines: rot00..rot22 (rotation matrix entries, row-major)
 * Returns: early via writeInvalid + return if the quaternion has zero
 *          length (degenerate splat)
 *
 * Normalises the quaternion first so the rotation matrix is orthonormal
 * even if the upstream data stored an unnormalised quat.
 */
const quatRotation = /* wgsl */ `
    let qlen2 = rotW * rotW + rotX * rotX + rotY * rotY + rotZ * rotZ;
    if (qlen2 == 0.0) { writeInvalid(i); return; }
    let invQ = inverseSqrt(qlen2);
    let qw = rotW * invQ;
    let qx = rotX * invQ;
    let qy = rotY * invQ;
    let qz = rotZ * invQ;

    let xx = qx * qx; let yy = qy * qy; let zz = qz * qz;
    let xy = qx * qy; let xzq = qx * qz; let yz = qy * qz;
    let wxq = qw * qx; let wy_ = qw * qy; let wzq = qw * qz;
    let rot00 = 1.0 - 2.0 * (yy + zz);
    let rot01 = 2.0 * (xy - wzq);
    let rot02 = 2.0 * (xzq + wy_);
    let rot10 = 2.0 * (xy + wzq);
    let rot11 = 1.0 - 2.0 * (xx + zz);
    let rot12 = 2.0 * (yz - wxq);
    let rot20 = 2.0 * (xzq - wy_);
    let rot21 = 2.0 * (yz + wxq);
    let rot22 = 1.0 - 2.0 * (xx + yy);
`;

export { quatRotation };
