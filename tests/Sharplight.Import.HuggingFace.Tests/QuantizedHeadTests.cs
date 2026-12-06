using System.Buffers.Binary;
using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// #1314: the 16-bit output head of a quantized checkpoint is stored as Q8_0 (<see cref="HuggingFaceImportOptions.QuantizeOutputHead"/>),
/// and symmetric compressed-tensors integer weights carry <c>WeightInfo.SymmetricZero</c>.
/// </summary>
public sealed class QuantizedHeadTests : IDisposable
{
    private const int Rows = 8;
    private const int Columns = 64;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "sharplight-quantized-head-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    [Theory]
    [InlineData("lm_head.weight")]
    [InlineData("token_embedding.weight")]
    public void QuantizedCheckpointHeadBecomesQ8_0(string headName)
    {
        float[] values = Values(Rows * Columns, 5);
        var weights = new Dictionary<string, WeightInfo>
        {
            [headName] = Bf16(headName, values),
            ["layers.0.mlp.down.weight"] = WeightInfo.Derived("layers.0.mlp.down.weight", DataType.Q4_0, new Shape(Rows, Columns), () => new byte[DataType.Q4_0.ByteSize(Rows * Columns)]),
        };
        if (headName == "lm_head.weight")
        {
            weights["token_embedding.weight"] = Bf16("token_embedding.weight", values);
        }

        var result = HfQuantizedHead.Apply(weights, new HuggingFaceImportOptions());
        var head = result[headName];
        Assert.Equal(DataType.Q8_0, head.Type);
        Assert.Equal(new Shape(Rows, Columns), head.Shape);
        byte[] bytes = head.ReadArray();
        for (int i = 0; i < values.Length; i++)
        {
            int o = i / 32 * 34;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.AsSpan(o));
            float decoded = d * (sbyte)bytes[o + 2 + i % 32];
            float bf16 = Bf16Value(values[i]);
            // half a step, plus the f16 rounding of d over up to 127 steps (llama.cpp quantizes with the f32 d)
            Assert.True(Math.Abs(decoded - bf16) <= d * (0.5f + 127f / 2048f) + 1e-6f, $"value {i}: {decoded} vs {bf16} (d {d})");
        }

        if (headName == "lm_head.weight")
        {
            Assert.Equal(DataType.BF16, result["token_embedding.weight"].Type);
        }
    }

    [Fact]
    public void HeadStaysWithoutQuantizedWeightsOrWhenDisabled()
    {
        float[] values = Values(Rows * Columns, 6);
        var plain = new Dictionary<string, WeightInfo>
        {
            ["lm_head.weight"] = Bf16("lm_head.weight", values),
            ["layers.0.mlp.down.weight"] = Bf16("layers.0.mlp.down.weight", values),
        };
        Assert.Equal(DataType.BF16, HfQuantizedHead.Apply(plain, new HuggingFaceImportOptions())["lm_head.weight"].Type);

        var quantized = new Dictionary<string, WeightInfo>(plain)
        {
            ["layers.0.mlp.down.weight"] = WeightInfo.Derived("layers.0.mlp.down.weight", DataType.Q4_0, new Shape(Rows, Columns), () => new byte[DataType.Q4_0.ByteSize(Rows * Columns)]),
        };
        if (Runtime.ProcessOverrides.QuantizedOutputHead is null)
        {
            Assert.Equal(DataType.BF16, HfQuantizedHead.Apply(quantized, new HuggingFaceImportOptions { QuantizeOutputHead = false })["lm_head.weight"].Type);
        }
    }

    [Fact]
    public void Q8_0MatchesTheReferenceQuantizer()
    {
        float[] x = [.. Enumerable.Range(0, 32).Select(i => (i - 16) * 0.25f)];
        byte[] block = new byte[34];
        HfQuantizedHead.QuantizeQ8_0(x, block);
        // amax 4, d = 4 / 127; q = round(x * 127 / 4) away from zero: -16 * 0.25 → -127, 0.5 * 127 / 4 = 15.875 → 16
        Assert.Equal((Half)(4f / 127f), BinaryPrimitives.ReadHalfLittleEndian(block));
        Assert.Equal(-127, (sbyte)block[2]);
        Assert.Equal(16, (sbyte)block[2 + 18]);
        Assert.Equal(0, (sbyte)block[2 + 16]);

        Array.Clear(block);
        HfQuantizedHead.QuantizeQ8_0(new float[32], block);
        Assert.All(block, b => Assert.Equal(0, b));
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void CompressedTensorsSymmetricZeroFollowsTheZeroPointTensor(bool zeroPoint, bool expected)
    {
        Directory.CreateDirectory(_directory);
        var rng = new Random(9);
        byte[] packed = new byte[Rows * Columns / 8 * 4];
        rng.NextBytes(packed);
        byte[] scales = [.. Enumerable.Range(0, Rows * Columns / 32).SelectMany(_ => BitConverter.GetBytes((Half)0.25f))];
        var writer = new SafetensorsWriter()
            .Add("layer.weight_packed", "I32", [Rows, Columns / 8], packed)
            .Add("layer.weight_scale", "F16", [Rows, Columns / 32], scales);
        if (zeroPoint)
        {
            writer.Add("layer.weight_zero_point", "I32", [Rows / 8, Columns / 32], new byte[Columns / 32 * 4]);
        }

        string path = Path.Combine(_directory, "model.safetensors");
        writer.Write(path);
        using var settings = JsonDocument.Parse("""{"config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "int", "group_size": 32}}}}""");
        using var file = SafetensorsFile.Open(path);
        var layout = Assert.Single(HfCompressedIntLayouts.Find(settings.RootElement, file.Tensors, []));
        Assert.Equal(expected, layout.SymmetricZero);
        // Integer zero points either way (#1387: the CUDA int8 GEMM folds them into signed codes).
        Assert.True(layout.IntegerZero);
        Assert.Equal(DataType.Q4Z_G32, HfIntegerWeights.TargetType(layout));
    }

    private static WeightInfo Bf16(string name, float[] values)
    {
        byte[] bytes = new byte[values.Length * 2];
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(2 * i), (ushort)(BitConverter.SingleToInt32Bits(values[i]) >> 16));
        }

        return WeightInfo.Derived(name, DataType.BF16, new Shape(values.Length / Columns, Columns), () => bytes);
    }

    private static float Bf16Value(float v) => BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(v) & unchecked((int)0xFFFF0000));

    private static float[] Values(int n, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1) * 0.05f)];
    }
}
