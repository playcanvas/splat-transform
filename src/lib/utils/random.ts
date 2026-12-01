/**
 * Mulberry32: a small, fast, seeded PRNG.
 *
 * @param seed - 32-bit seed.
 * @returns A function returning the next value in [0, 1).
 */
const mulberry32 = (seed: number) => {
    return () => {
        let t = (seed += 0x6d2b79f5);
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
};

export { mulberry32 };
