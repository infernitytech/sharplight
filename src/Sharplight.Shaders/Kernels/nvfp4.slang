// NVFP4 fake quantization (RoundNvfp4): one thread per group of 16 consecutive values (the input is dense f32, the output dense f32
// of the same shape). Rounding math in nvfp4_common.slang.
// Macros: none (the element count is the runtime scalar `count`).
#include "common.slang"
#include "nvfp4_common.slang"

struct Params
{
    float* x;
    float* y;
    uint count;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uniform Params p)
{
    uint g = dtid.x;
    if (g >= p.count / 16)
    {
        return;
    }

    float* xg = p.x + uint64_t(g) * 16;
    float* yg = p.y + uint64_t(g) * 16;
    float v[16];
    float amax = 0.0;
    [unroll]
    for (int i = 0; i < 16; i++)
    {
        v[i] = xg[i];
        amax = max(amax, abs(v[i]));
    }

    float scale = nvfp4_scale(amax);
    [unroll]
    for (int i = 0; i < 16; i++)
    {
        yg[i] = nvfp4_value(v[i], scale);
    }
}
