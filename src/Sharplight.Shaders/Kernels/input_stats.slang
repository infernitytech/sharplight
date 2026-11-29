// Product input statistics (llama-imatrix's importance matrix, MatMulInputStatistics): per input column the sum of the squared
// activations and their sum, with the rows counted, accumulated into a weight's device buffer across runs.
// One thread per column walks the rows in order (as the CPU's MatMulInputStatsOp and llama-imatrix do), so only the activations
// differ from the CPU's sums. No atomics: a thread owns its column of every expert slice.
// Macros: K (columns), X_STRIDE (elements between rows of x), MIN_ROWS (plain products of fewer rows add nothing),
//         EXPERTS (slices; 0 = plain matmul), SLOTS (ids per token), X_PER_SLOT (1: x has a row per (token, slot), 0: per token),
//         IDS_STRIDE (elements between tokens of ids).
#include "common.slang"

struct InputStatsParams
{
    float* x;
    int* ids;
    float* sq;       // [EXPERTS or 1, K] sums of squares, then [.., K] sums, then u32 counts
    uint rows;       // tokens (rows of x for a plain matmul, rows of ids for an expert product)
};

[shader("compute")]
[numthreads(64, 1, 1)]
void input_stats(uint3 dtid : SV_DispatchThreadID, uniform InputStatsParams p)
{
    uint j = dtid.x;
    if (j >= K) return;
#if EXPERTS == 0
    if (p.rows < MIN_ROWS) return;
    float s2 = p.sq[j];
    float s1 = p.sq[K + j];
    for (uint r = 0; r < p.rows; r++)
    {
        float v = p.x[(uint64_t)r * X_STRIDE + j];
        s2 += v * v;
        s1 += v;
    }
    p.sq[j] = s2;
    p.sq[K + j] = s1;
    if (j == 0)
    {
        uint* counts = (uint*)(p.sq + 2 * K);
        counts[0] += p.rows;
    }
#else
    uint* counts = (uint*)(p.sq + 2 * (uint64_t)EXPERTS * K);
    // Slot by slot, each slot's tokens in order (llama-imatrix walks MUL_MAT_ID's ids this way).
    for (uint s = 0; s < SLOTS; s++)
    {
        for (uint t = 0; t < p.rows; t++)
        {
            int e = p.ids[(uint64_t)t * IDS_STRIDE + s];
            if (e < 0 || e >= EXPERTS) continue;
            uint64_t row = X_PER_SLOT ? (uint64_t)t * SLOTS + s : (uint64_t)t;
            float v = p.x[row * X_STRIDE + j];
            uint64_t at = (uint64_t)e * K + j;
            p.sq[at] += v * v;
            p.sq[(uint64_t)EXPERTS * K + at] += v;
            if (j == 0)
            {
                counts[e] += 1;
            }
        }
    }
#endif
}
