// The recurrence of one LSTM direction (Lstm, see StandardOps.Lstm): one workgroup walks the time steps; every thread of the first 256 owns
// hidden units j = lane, lane + 256, ... and computes their four gate pre-activations from the shared hidden state of the previous step.
// gates: [T, 4H] f32 (input projection and bias, gate order input, forget, cell, output); w: the recurrent weights transposed, [H, 4H]
// (wt[k, g * H + j] = W[g * H + j, k]; the lowering transposes them, #1858), so the threads of a step read adjacent addresses; y: [T, H] f32.
// Macros: H, REVERSE, PER (units per thread, ceil(H / 256)), WF16 (w is f16, else f32), KS (K split: 256 x KS threads, slice s of 256
// sums k in [s * ceil(H / KS), ...) and the first slice adds the others' partial sums; default 1), SPANS (spans: [S, 2] i32, first row and
// row count of each sequence of a packed signal; workgroup s runs sequence s from a zero state; without it one workgroup runs all T rows).
#include "common.slang"

#ifdef KERNEL_LSTM
struct LstmParams
{
    float* gates;
#if WF16
    half* w;
#else
    float* w;
#endif
    float* y;
#if SPANS
    int* spans;
#endif
    uint T;
};

#ifndef KS
#define KS 1
#endif
#define LSTM_THREADS (256 * KS)
#define KC ((H + KS - 1) / KS)

groupshared float hs[H];
groupshared float cs[H];
#if KS > 1
groupshared float4 part[KS - 1][256];
#endif

float sigmoid_(float v)
{
    return 1.0 / (1.0 + exp(-v));
}

[shader("compute")]
[numthreads(LSTM_THREADS, 1, 1)]
void lstm(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform LstmParams p)
{
    uint tid = gtid.x;
    uint lane = tid % 256;
    uint slice = tid / 256;
#if SPANS
    // The span bounds the step loop around the barriers: SL_UNIFORM for WGSL's uniformity analysis (#2146).
    uint first = uint(SL_UNIFORM(p.spans[gid.x * 2]));
    uint steps = uint(SL_UNIFORM(p.spans[gid.x * 2 + 1]));
    first = min(first, p.T);
    steps = min(steps, p.T - first);
#else
    uint first = 0;
    uint steps = p.T;
#endif
    for (uint j = tid; j < H; j += LSTM_THREADS)
    {
        hs[j] = 0.0;
        cs[j] = 0.0;
    }
    GroupMemoryBarrierWithGroupSync();
    uint k0 = slice * KC;
    for (uint s = 0; s < steps; s++)
    {
        uint t = first + (REVERSE ? steps - 1 - s : s);
        float next[PER];
        for (uint q = 0; q < PER; q++)
        {
            uint j = lane + q * 256;
            next[q] = 0.0;
            float4 z = float4(0.0);
            if (j < H)
            {
                for (uint kk = 0; kk < KC; kk++)
                {
                    uint k = k0 + kk;
#if H % KS != 0
                    if (k >= H)
                    {
                        break;
                    }
#endif
                    float h = hs[k];
                    uint64_t row = uint64_t(k) * 4 * H + j;
                    z.x += float(p.w[row]) * h;
                    z.y += float(p.w[row + H]) * h;
                    z.z += float(p.w[row + 2 * H]) * h;
                    z.w += float(p.w[row + 3 * H]) * h;
                }
            }
#if KS > 1
            if (slice > 0)
            {
                part[slice - 1][lane] = z;
            }
            GroupMemoryBarrierWithGroupSync();
#endif
            if (slice == 0 && j < H)
            {
#if KS > 1
                for (uint r = 0; r < KS - 1; r++)
                {
                    z += part[r][lane];
                }
#endif
                z.x += p.gates[uint64_t(t) * 4 * H + j];
                z.y += p.gates[uint64_t(t) * 4 * H + H + j];
                z.z += p.gates[uint64_t(t) * 4 * H + 2 * H + j];
                z.w += p.gates[uint64_t(t) * 4 * H + 3 * H + j];
                float c = sigmoid_(z.y) * cs[j] + sigmoid_(z.x) * tanh(z.z);
                cs[j] = c;
                next[q] = sigmoid_(z.w) * tanh(c);
            }
#if KS > 1
            GroupMemoryBarrierWithGroupSync();
#endif
        }
        GroupMemoryBarrierWithGroupSync();
        if (slice == 0)
        {
            for (uint q = 0; q < PER; q++)
            {
                uint j = lane + q * 256;
                if (j < H)
                {
                    hs[j] = next[q];
                    p.y[uint64_t(t) * H + j] = next[q];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif
