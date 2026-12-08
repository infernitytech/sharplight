namespace Sharplight.Cpu.Tests;

/// <summary>
/// The native AMX kernels (#2036, <see cref="AmxGemm"/>, <c>native/sharplight_cpu/src/amx.c</c>): exact int32 sums over all of K for int8, f32
/// sums of the bf16 products for bf16, edge rows / columns, K tails and column ranges. Skipped where the library or AMX is missing (everything
/// but Xeon 4th gen and later on Linux; the int8 case runs the scalar form of the kernel there, <see cref="AmxReferenceScope"/>). In the
/// non-parallel collection because that scope sets process-wide statics.
/// </summary>
[Collection(CpuThreadsCollection.Name)]
public class AmxGemmTests
{
    /// <summary>The int8 kernel against a scalar int32 reference, nothing written outside the column range or past the rows.</summary>
    [Theory]
    [InlineData(1, 1, 64, 0, 1)]
    [InlineData(17, 33, 96, 0, 33)]
    [InlineData(40, 70, 160, 32, 64)]
    [InlineData(70, 45, 1024, 32, 45)]
    public unsafe void Int8_sums_are_exact_int32_over_all_of_k(int m, int n, int k, int n0, int n1)
    {
        using var amxReference = AmxReferenceScope.Begin();
        Assert.SkipUnless(AmxGemm.Int8Available, $"AMX int8 kernel unavailable: {AmxGemm.UnavailableReason}");
        var rng = new Random(2036);
        var a = new sbyte[m * k];
        var w = new sbyte[n * k];
        rng.NextBytes(MemoryMarshalBytes(a));
        rng.NextBytes(MemoryMarshalBytes(w));
        var pa = new sbyte[AmxGemm.PackedBytesS8(m, k)];
        var pb = new sbyte[AmxGemm.PackedBytesS8(n, k)];
        int ldc = n + 3;
        var c = new float[(m + 1) * ldc];
        Array.Fill(c, -1.5f);
        fixed (sbyte* ap = a, wp = w, pap = pa, pbp = pb)
        {
            fixed (float* cp = c)
            {
                for (int i = 0; i < m; i++)
                {
                    AmxGemm.PackRowS8(ap + i * k, i, k, pap);
                }

                AmxGemm.PackBS8(wp, k, n, k, pbp);
                AmxGemm.GemmS8(pap, m, k, pbp, n0, n1, cp, ldc);
            }
        }

        for (int i = 0; i <= m; i++)
        {
            for (int j = 0; j < ldc; j++)
            {
                float expected = -1.5f;
                if (i < m && j >= n0 && j < n1)
                {
                    int sum = 0;
                    for (int q = 0; q < k; q++)
                    {
                        sum += a[i * k + q] * w[j * k + q];
                    }

                    expected = sum;
                }

                Assert.True(c[i * ldc + j] == expected, $"c[{i}, {j}] = {c[i * ldc + j]}, expected {expected}");
            }
        }
    }

    /// <summary>
    /// The bf16 kernel against a double reference of the bf16-rounded operands (<see cref="Sharplight.Tensors.BFloat16"/>'s rounding), with
    /// f32 and bf16 weights packing to the same bytes.
    /// </summary>
    [Theory]
    [InlineData(1, 1, 32, 0, 1)]
    [InlineData(33, 40, 48, 0, 40)]
    [InlineData(64, 96, 512, 32, 96)]
    public unsafe void Bf16_sums_match_a_reference_of_the_rounded_operands(int m, int n, int k, int n0, int n1)
    {
        Assert.SkipUnless(AmxGemm.Bf16Available, $"AMX bf16 kernel unavailable: {AmxGemm.UnavailableReason}");
        var a = Kit.Rand(m * k, 2038);
        var w = Kit.Rand(n * k, 2039);
        var w16 = w.Select(v => Sharplight.Tensors.BFloat16.FromFloat(v)).ToArray();
        var pa = new ushort[AmxGemm.PackedBytesBf16(m, k) / 2];
        var pb = new ushort[AmxGemm.PackedBytesBf16(n, k) / 2];
        var pb16 = new ushort[pb.Length];
        int ldc = n + 1;
        var c = new float[(m + 1) * ldc];
        Array.Fill(c, -1.5f);
        fixed (float* ap = a, wp = w, cp = c)
        {
            fixed (ushort* w16p = w16, pap = pa, pbp = pb, pb16p = pb16)
            {
                AmxGemm.PackABf16(ap, k, m, k, pap);
                AmxGemm.PackBBf16(wp, k, n, k, pbp);
                AmxGemm.PackBBf16(w16p, k, n, k, pb16p);
                AmxGemm.GemmBf16(pap, m, k, pbp, n0, n1, cp, ldc);
            }
        }

        Assert.True(pb.AsSpan().SequenceEqual(pb16), "f32 and bf16 weights pack differently");
        for (int i = 0; i <= m; i++)
        {
            for (int j = 0; j < ldc; j++)
            {
                double expected = -1.5;
                double magnitude = 0;
                if (i < m && j >= n0 && j < n1)
                {
                    expected = 0;
                    for (int q = 0; q < k; q++)
                    {
                        double product = (double)Sharplight.Tensors.BFloat16.ToFloat(w16[j * k + q])
                            * Sharplight.Tensors.BFloat16.ToFloat(Sharplight.Tensors.BFloat16.FromFloat(a[i * k + q]));
                        expected += product;
                        magnitude += Math.Abs(product);
                    }
                }

                Assert.True(Math.Abs(c[i * ldc + j] - expected) <= 4e-5 * (magnitude + 1), $"c[{i}, {j}] = {c[i * ldc + j]}, expected {expected}");
            }
        }
    }

    private static Span<byte> MemoryMarshalBytes(sbyte[] values) => System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan());
}
