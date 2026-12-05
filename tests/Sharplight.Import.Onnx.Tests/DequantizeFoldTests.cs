using System.Runtime.InteropServices;
using Xunit;

namespace Sharplight.Import.Onnx.Tests;

/// <summary>
/// Folding a weight's <c>DequantizeLinear</c> (#1743): 8-bit values with f32 scales are dequantized when read, to the same f32 values as the
/// eager fold, and keep their int8 codes through transposes and renames, so a product's weight becomes Core's <c>ScaledCodesWeightSource</c>.
/// </summary>
public class DequantizeFoldTests
{
    private const int K = 96;
    private const int N = 64;

    private static byte[] Quantized(int seed)
    {
        var bytes = new byte[K * N];
        new Random(seed).NextBytes(bytes);
        return bytes;
    }

    private static float[] Scales(int n) => [.. Enumerable.Range(0, n).Select(i => 0.0017f * (i + 1) + 1e-7f * i * i)];

    /// <summary>(q - z[c]) · s[c] in double, rounded to f32 (the eager fold), for x [K, N] quantized along axis 1.</summary>
    private static float[] Expected(byte[] q, bool signed, float[] s, long[]? z)
    {
        var r = new float[q.Length];
        for (int i = 0; i < q.Length; i++)
        {
            int c = s.Length == 1 ? 0 : i % N;
            double v = signed ? (sbyte)q[i] : q[i];
            r[i] = (float)((v - (z is null ? 0 : z[z.Length == 1 ? 0 : c])) * (double)s[c]);
        }

        return r;
    }

    private static float[] Floats(OnnxConst c) => MemoryMarshal.Cast<byte, float>(c.Bytes()).ToArray();

    public static TheoryData<int, int, long> Cases() => new()
    {
        { OnnxType.Int8, N, 0 },
        { OnnxType.Int8, 1, 0 },
        { OnnxType.UInt8, N, 128 },
        { OnnxType.UInt8, N, 3 },   // zero points that leave int8: values only
        { OnnxType.Int8, N, -5 },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void LazyDequantizationGivesTheEagerValuesAndKeepsTheCodes(int type, int scales, long zeroPoint)
    {
        var q = Quantized(type + scales);
        var s = Scales(scales);
        var x = OnnxConst.FromBytes(type, [K, N], q);
        long[] z = [.. Enumerable.Repeat(zeroPoint, scales)];
        var zp = OnnxConst.FromInts(type, [scales], z);

        var y = OnnxFold.Dequantize(x, OnnxConst.FromFloats(OnnxType.Float, [scales], [.. s.Select(v => (double)v)]), zp, 1);

        Assert.Equal(Expected(q, type == OnnxType.Int8, s, z), Floats(y));
        bool coded = zeroPoint == (type == OnnxType.Int8 ? 0 : 128);
        Assert.Equal(coded, y.ScaledCodes is not null);

        // A rename (the fold names its outputs) and the transpose of a MatMul's B keep the codes, now along rows.
        var t = y.Reshaped(y.Dims, "w").Transposed([1, 0]);
        var expectedT = new float[K * N];
        var values = Floats(y);
        for (int i = 0; i < K; i++)
        {
            for (int j = 0; j < N; j++)
            {
                expectedT[j * K + i] = values[i * N + j];
            }
        }

        Assert.Equal(expectedT, Floats(t));
        if (coded)
        {
            var rowScales = t.ScaledCodes!.RowScales(N)!;
            var codes = t.ScaledCodes.Codes.Bytes();
            var fromCodes = new float[K * N];
            for (int i = 0; i < fromCodes.Length; i++)
            {
                fromCodes[i] = (float)((sbyte)codes[i] * (double)rowScales[i / K]);
            }

            Assert.Equal(expectedT, fromCodes);
        }
    }

    [Fact]
    public void ProductWeightOfADequantizedInitializerIsCoded()
    {
        var q = Quantized(5);
        var s = Scales(N);
        var model = new TestModel().Input("x", "N", K).Output("y", "N", N)
            .InitRaw(TestModel.TensorProto("wq", OnnxType.Int8, [K, N], q))
            .InitF32("ws", [N], s)
            .Node("DequantizeLinear", ["wq", "ws"], ["w"], TestModel.Attr("axis", 1))
            .Node("MatMul", ["x", "w"], ["y"]);

        var def = model.Build();

        var product = Assert.Single(def.Graph("main").Nodes, n => n.Op.Name == "MatMul");
        var weight = product.Inputs[1].Weight!;
        // Core's ScaledCodesWeightSource (internal there): the optimizer's int8 products read its codes.
        Assert.Equal("ScaledCodesWeightSource", weight.Source.GetType().Name);
        var bytes = new byte[weight.Source.ByteLength];
        weight.Source.Read(0, bytes);
        var values = MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        var expected = Expected(q, true, s, null);
        for (int j = 0; j < N; j++)
        {
            for (int i = 0; i < K; i++)
            {
                Assert.Equal(expected[i * N + j], values[j * K + i]);
            }
        }
    }
}
