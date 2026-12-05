using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The device size of <see cref="WeightRepack.Nvfp4GsPlanar"/> (#1269): each 128-row group of NVFP4_GS rows takes 128 · (K/2 + K/16 + 4)
/// bytes (codes, scale plane, the rows' g) instead of the source's 128 · K/64 · 40, whose g repeats in every 64-value block; the other
/// layouts keep the source's size. Host-only (no device).
/// </summary>
public sealed class PlanarFp4WeightTests
{
    [Fact]
    public void GsGroupsDropTheRepeatedScale()
    {
        const long K = 4096;
        Assert.Equal(128 * (K / 64 * 40), WeightRepacker.RowBytes(WeightRepack.Nvfp4GsPlanar, K));
        Assert.Equal(128 * (K / 2 + K / 16 + 4), WeightRepacker.RepackedRowBytes(WeightRepack.Nvfp4GsPlanar, K));
        Assert.Equal(WeightRepacker.RowBytes(WeightRepack.Nvfp4Planar, K), WeightRepacker.RepackedRowBytes(WeightRepack.Nvfp4Planar, K));
        Assert.Equal(WeightRepacker.RowBytes(WeightRepack.Q8_0Split, K), WeightRepacker.RepackedRowBytes(WeightRepack.Q8_0Split, K));
        // A [12288, 4096] matrix (Qwen3-8B's gate / up): 9.8 % smaller.
        long source = 12288 * DataType.NVFP4_GS.ByteSize(K);
        long device = WeightRepacker.RepackedBytes(WeightRepack.Nvfp4GsPlanar, K, source);
        Assert.Equal(12288 / 128 * 128 * (K / 2 + K / 16 + 4), device);
        Assert.InRange(1 - (double)device / source, 0.09, 0.10);
        Assert.Equal(source, WeightRepacker.RepackedBytes(WeightRepack.None, K, source));
        Assert.Throws<ArgumentException>(() => WeightRepacker.RepackedBytes(WeightRepack.Nvfp4GsPlanar, K, source + 40));
    }

    [Fact]
    public void DeviceRowsBytesUsesTheGroupStride()
    {
        const long K = 1280;
        Assert.Equal(3 * 128 * (K / 2 + K / 16 + 4), WeightRepacker.DeviceRowsBytes(ShaderTypes.NVFP4P_GS, K, 384));
        Assert.Equal(384 * ShaderTypes.NVFP4P.ByteSize(K), WeightRepacker.DeviceRowsBytes(ShaderTypes.NVFP4P, K, 384));
        Assert.Equal(7 * DataType.NVFP4_GS.ByteSize(K), WeightRepacker.DeviceRowsBytes(DataType.NVFP4_GS, K, 7));
        Assert.Throws<ArgumentException>(() => WeightRepacker.DeviceRowsBytes(ShaderTypes.NVFP4P_GS, K, 64));
    }

    [Fact]
    public void GsRepackPlacesCodesScalesAndRowScales()
    {
        const int K = 512;
        const int Groups = 2;
        const int Rows = Groups * 128;
        const int Blocks = K / 64;
        var src = new byte[Rows * Blocks * 40];
        var random = new Random(3);
        random.NextBytes(src);
        for (int row = 0; row < Rows; row++)
        {
            // g is the same in every block of a row.
            var g = BitConverter.GetBytes(0.25f + row);
            for (int b = 0; b < Blocks; b++)
            {
                g.CopyTo(src, (row * Blocks + b) * 40);
            }
        }

        long groupBytes = WeightRepacker.RepackedRowBytes(WeightRepack.Nvfp4GsPlanar, K);
        var dst = new byte[Groups * groupBytes];
        WeightRepacker.Apply(WeightRepack.Nvfp4GsPlanar, K, src, dst);
        for (int row = 0; row < Rows; row++)
        {
            int group = row / 128, r = row % 128;
            long baseOffset = group * groupBytes;
            Assert.Equal(0.25f + row, BitConverter.ToSingle(dst, (int)(baseOffset + 128 * (K / 2 + K / 16) + r * 4)));
            for (int b = 0; b < Blocks; b++)
            {
                int blk = (row * Blocks + b) * 40;
                Assert.Equal(src.AsSpan(blk + 8, 32), dst.AsSpan((int)(baseOffset + r * (K / 2) + b * 32), 32));
                for (int s = 0; s < 4; s++)
                {
                    int sub = b * 4 + s;
                    Assert.Equal(src[blk + 4 + s], dst[baseOffset + 128 * (K / 2) + sub / 8 * 1024 + r * 8 + sub % 8]);
                }
            }
        }

        Assert.Throws<ArgumentException>(() => WeightRepacker.Apply(WeightRepack.Nvfp4GsPlanar, K, src, new byte[src.Length]));
    }
}
