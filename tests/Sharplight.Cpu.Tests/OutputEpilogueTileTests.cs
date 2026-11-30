using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="OutputEpilogue.ApplyTile"/> (#368: a GEMM's stored tile in one call, SiLU as one loop over the block) gives the bits of
/// <see cref="OutputEpilogue.Apply"/> per row, for every epilogue shape the matmul fusion builds (column bias, residual, SiLU and other
/// activations), tile widths that are not a vector multiple and tiles that start inside an output row. Run under
/// <c>SHARPLIGHT_CPU_ISA=v128</c> and <c>scalar</c> as well.
/// </summary>
public unsafe class OutputEpilogueTileTests
{
    /// <summary>(column bias, residual, activation or -1) of the fused epilogues.</summary>
    public static TheoryData<bool, bool, int> Shapes => new()
    {
        { false, false, (int)UnaryKind.Silu },
        { true, false, (int)UnaryKind.Silu },
        { false, true, (int)UnaryKind.Silu },
        { true, true, (int)UnaryKind.Silu },
        { true, false, -1 },
        { false, true, (int)UnaryKind.Relu },
        { true, false, (int)UnaryKind.GeluTanh },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void TileMatchesPerRowApply(bool bias, bool residual, int activation)
    {
        const int rows = 9;
        const int n = 53;
        var rng = new Random(368);
        float[] Random(int count)
        {
            var a = new float[count];
            for (int i = 0; i < count; i++)
            {
                a[i] = (float)((rng.NextDouble() * 24) - 12);
            }

            return a;
        }

        var y0 = Random(rows * n);
        var b = Random(n);
        var r = Random(rows * n);
        fixed (float* pb = b, pr = r)
        {
            var epilogue = new OutputEpilogue
            {
                ColumnBias = bias ? Ref(pb, n, [n]) : null,
                Columns = n,
                Residual = residual ? Ref(pr, rows * n, [rows, n]) : null,
                Activation = activation < 0 ? null : (UnaryKind)activation,
            };

            foreach (var (r0, rs, c0, cs) in new[] { (0, 4, 0, 8), (4, 4, 8, 16), (1, 3, 3, 5), (0, rows, 0, n), (8, 1, 37, 16), (2, 5, 49, 4) })
            {
                var expected = (float[])y0.Clone();
                var actual = (float[])y0.Clone();
                fixed (float* pe = expected, pa = actual)
                {
                    for (int i = r0; i < r0 + rs; i++)
                    {
                        epilogue.Apply(pe + (i * n) + c0, (i * n) + c0, cs);
                    }

                    epilogue.ApplyTile(pa + (r0 * n) + c0, n, (r0 * n) + c0, rs, cs);
                }

                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                        $"tile rows [{r0}, +{rs}) cols [{c0}, +{cs}), element {i}: {actual[i]} vs {expected[i]}");
                }
            }
        }
    }

    private static TRef Ref(float* p, long length, long[] dims) => new()
    {
        Type = DataType.F32,
        Dims = dims,
        Strides = dims.Length == 1 ? [1] : [dims[1], 1],
        Buf = new Buf { Bytes = length * 4, Ptr = (byte*)p },
        P = (byte*)p,
    };
}
