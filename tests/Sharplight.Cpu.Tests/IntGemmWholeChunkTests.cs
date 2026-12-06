using System.Runtime.InteropServices;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// The whole-chunk tile of int8 products (#1802, <see cref="IntGemm.Panels.WholeChunk"/>): Q8_0 weights of block scale 1 times
/// <see cref="IntGemm.PackDynamic"/> codes summed in int32 over each <see cref="IntGemm.KC"/> chunk give the exact integer products — the
/// same floats as the per-32-value form — at the extremes of the codes (all ±127 weights against ±127 / -128 activations, sums up to
/// 992 · 127 · 127 &lt; 2^24), over a full and a partial chunk, full and edge tiles. The tile kind is fixed per process: run under
/// <c>SHARPLIGHT_CPU_ISA=v128</c> and with <c>SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1</c> too.
/// </summary>
public unsafe class IntGemmWholeChunkTests
{
    private const int K = 992;   // 512 + 480: a full and a partial chunk

    [Theory]
    [InlineData(4, false)]
    [InlineData(3, true)]
    public void Sums_the_chunk_exactly(int rows, bool edgeColumns)
    {
        Assert.SkipUnless(IntGemm.Enabled, "no integer GEMM tile on this tier");
        int nr = IntGemm.NR;
        int cols = edgeColumns ? nr - 3 : nr;
        var rng = new Random(1802);

        // Weight codes: column 0 all +127 (with an all-+127 activation row the largest sum), the rest ±127 / random.
        var w = new sbyte[nr * K];
        for (int j = 0; j < cols; j++)
        {
            for (int c = 0; c < K; c++)
            {
                w[j * K + c] = j == 0 ? (sbyte)127 : j % 2 == 1 ? (sbyte)(rng.Next(2) == 0 ? -127 : 127) : (sbyte)rng.Next(-127, 128);
            }
        }

        // Activations with scale 1 and zero point 128 give codes x (clamped to [-128, 127]); -128 only where the tile multiplies it exactly.
        int lowest = IntGemm.ExactProducts ? -128 : -127;
        var x = new float[IntGemm.MR * K];
        for (int i = 0; i < rows; i++)
        {
            for (int c = 0; c < K; c++)
            {
                x[i * K + c] = i == 0 ? 127f : i == 1 ? (rng.Next(2) == 0 ? lowest : 127) : rng.Next(lowest, 128);
            }
        }

        long rowBytes = K / 32 * 34;
        var blocks = new byte[nr * rowBytes];
        ushort one = BitConverter.HalfToUInt16Bits((Half)1f);
        for (int j = 0; j < nr; j++)
        {
            for (int b = 0; b < K / 32; b++)
            {
                long o = j * rowBytes + b * 34;
                blocks[o] = (byte)one;
                blocks[o + 1] = (byte)(one >> 8);
                for (int i = 0; i < 32; i++)
                {
                    blocks[o + 2 + i] = (byte)w[j * K + b * 32 + i];
                }
            }
        }

        int group = IntGemm.GroupOf(WeightFormat.Q8_0);
        bool signs = IntGemm.NeedsSigns(false);
        var layout = IntGemm.LayoutOf(WeightFormat.Q8_0, group, signs);
        long groupTile = IntGemm.ATileBytes(K, group);
        long chunkTile = IntGemm.ATileBytes(K, IntGemm.KC);
        byte* aGroup = (byte*)NativeMemory.AlignedAlloc((nuint)groupTile, 64);
        byte* aChunk = (byte*)NativeMemory.AlignedAlloc((nuint)chunkTile, 64);
        byte* scratch = (byte*)NativeMemory.AlignedAlloc((nuint)Math.Max(IntGemm.PackDynamicScratchBytes(K), IntGemm.PackBScratchBytes(IntGemm.KC)), 64);
        byte* chunk = (byte*)NativeMemory.AlignedAlloc((nuint)IntGemm.BChunkBytes(IntGemm.KC, group, signs), 64);
        var byGroup = new float[IntGemm.MR * nr];
        var byChunk = new float[IntGemm.MR * nr];
        try
        {
            fixed (float* px = x)
            fixed (byte* pw = blocks)
            fixed (float* cg = byGroup, cc = byChunk)
            {
                float** xr = stackalloc float*[IntGemm.MR];
                for (int i = 0; i < IntGemm.MR; i++)
                {
                    xr[i] = px + i * K;
                }

                IntGemm.PackDynamic(xr, rows, K, group, 1f, 128f, aGroup, scratch);
                IntGemm.PackDynamic(xr, rows, K, IntGemm.KC, 1f, 128f, aChunk, scratch);
                for (int kb = 0; kb < K; kb += IntGemm.KC)
                {
                    int kc = Math.Min(IntGemm.KC, K - kb);
                    IntGemm.PackB(WeightFormat.Q8_0, pw, rowBytes, cols, kb, kc, group, signs, chunk, scratch);
                    IntGemm.TileEdge(new IntGemm.Panels(aGroup, K, kb, chunk, kc, group, signs, layout), cg, nr, kb > 0, rows, cols);
                    IntGemm.TileEdge(IntGemm.Panels.WholeChunk(aChunk, K, kb, chunk, kc, group, signs, layout), cc, nr, kb > 0, rows, cols);
                }
            }
        }
        finally
        {
            NativeMemory.AlignedFree(aGroup);
            NativeMemory.AlignedFree(aChunk);
            NativeMemory.AlignedFree(scratch);
            NativeMemory.AlignedFree(chunk);
        }

        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                long sum = 0;
                for (int c = 0; c < K; c++)
                {
                    sum += (long)x[i * K + c] * w[j * K + c];
                }

                Assert.Equal((float)sum, byChunk[i * nr + j]);
                Assert.Equal(byGroup[i * nr + j], byChunk[i * nr + j]);
            }
        }

        Assert.Equal(127f * 127f * K, byChunk[0]);
    }
}
