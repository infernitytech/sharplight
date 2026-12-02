#pragma once
#include "conv_epilogue.slang"
// The scaled channels-last output form (YS, conv_epilogue.slang) of the one-output-per-thread kernels conv_splitk_reduce and
// conv_dw (conv.slang) and pool (spatial.slang); YS_O channels. Workgroups of YS_PX pixels x YS_C channels (16 x 16 where YS_O
// allows, else 32 x 8; the macro YS_C overrides), one output per thread (each subgroup along the pixels of its channels, so the loads and y's stores
// coalesce). Workgroup wg covers batch item n, channels cg * YS_C.. and pixels r0.. (pixel tiles fastest); thread t computes
// channel cg * YS_C + t / YS_PX at pixel r0 + t % YS_PX and leaves its value in sYs, then ys_pack packs the tile: one thread per
// 8-channel item and pixel (#542, #566), the two items of a pixel fill a 32-byte sector of ys.
#ifndef YS_C
#if YS_O % 16 == 0
#define YS_C 16
#else
#define YS_C 8
#endif
#endif
#if YS_C != 8 && YS_C != 16 || YS_O % YS_C != 0
#error "conv_ys: YS_C is 8 or 16 and divides the channels"
#endif
#define YS_PX (256 / YS_C)
#ifndef YS_PS
#define YS_PS (YS_O / 8)
#endif
groupshared float sYs[YS_C][YS_PX + 1];

struct YsTile
{
    uint n;
    uint cg;
    uint r0;
};

YsTile ys_tile(uint wg, uint hw)
{
    uint tiles = (hw + YS_PX - 1) / YS_PX;
    YsTile tile;
    tile.r0 = (wg % tiles) * YS_PX;
    tile.cg = (wg / tiles) % (YS_O / YS_C);
    tile.n = wg / (tiles * (YS_O / YS_C));
    return tile;
}

// Call from every thread of the workgroup after it stored its value at sYs[t / YS_PX][t % YS_PX] (batch: the launch's batch items).
void ys_pack(uint t, YsTile tile, uint hw, uint batch, uint4* ys YS_PARAM_E)
{
    GroupMemoryBarrierWithGroupSync();
    if (t < YS_PX * YS_C / 8)
    {
        uint px = t % YS_PX;
        uint h = t / YS_PX;
        uint r = tile.r0 + px;
        if (r < hw && tile.n < batch)
        {
            float v[8];
            [ForceUnroll]
            for (uint j = 0; j < 8; j++)
            {
                v[j] = sYs[h * 8 + j][px];
            }
            uint4 packed;
            uint e = conv_scaled_item(v, packed);
            uint o8 = tile.cg * (YS_C / 8) + h;
            STORE16A(ys + (uint64_t(tile.n) * hw + r) * YS_PS + o8, packed);
#if YS_PLAIN
#elif defined(YS_EN)
            ye[uint64_t(tile.n) * YS_EN + uint64_t(o8) * hw + r] = uint8_t(e);
#else
            ye[(uint64_t(tile.n) * (YS_O / 8) + o8) * hw + r] = uint8_t(e);
#endif
        }
    }
}
