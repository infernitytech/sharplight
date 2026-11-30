using System.Buffers.Binary;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// The torchao tensor layouts on synthetic parts: the nibble order of the tile-packed int4 format (as torch's
/// <c>_convert_weight_to_int4pack</c> writes it on CUDA), the choice between quantized and BF16 targets, the descriptions in the
/// safetensors metadata of renamed models, and what is refused. <see cref="QuantizedFormatsImportTests"/> covers torchao's own checkpoints.
/// </summary>
public sealed class TorchAoLayoutTests : IDisposable
{
    private const string Tile = """{"_type": "Int4TilePackedTo4dTensor", "_data": {"block_size": [1, 128], "shape": [5, 256]}}""";

    private readonly string _path = Path.Combine(Path.GetTempPath(), "sharplight-torchao-" + Guid.NewGuid().ToString("N") + ".safetensors");
    private SafetensorsFile? _file;

    public void Dispose()
    {
        _file?.Dispose();
        File.Delete(_path);
    }

    [Fact]
    public void TilePackedNibbleOrder()
    {
        // Word 5 (lane 1, word 1) of tile row 0, tile 1, and word 0 of lane 4 (row 1) of tile 0.
        byte[] data = new byte[8 * 32 * 4 * 4];
        BitConverter.GetBytes(0x87654321u).CopyTo(data, (128 + 5) * 4);
        BitConverter.GetBytes(0xFEDCBA98u).CopyTo(data, 16 * 4);
        var layout = Assert.Single(Find(TileWeight("layer", "layer", Tile, data, zero: 0.5f)));

        Assert.Equal((5L, 256L, 128L), (layout.Rows, layout.Columns, layout.GroupSize));
        byte[] codes = Row(layout, 0);
        int[] columns = [34, 42, 50, 58, 35, 43, 51, 59];
        Assert.Equal([1, 2, 3, 4, 5, 6, 7, 8], columns.Select(k => (int)codes[128 + k]));
        Assert.Equal(36, codes.Sum(c => c));
        codes = Row(layout, 1);
        columns = [0, 8, 16, 24, 1, 9, 17, 25];
        Assert.Equal([8, 9, 10, 11, 12, 13, 14, 15], columns.Select(k => (int)codes[k]));
    }

    [Theory]
    [InlineData(0f, "q4z_g128")]           // symmetric: the zero point 8
    [InlineData(0.5f, "q4_1")]             // 0.5 - 8 * 0.25 is an f16 value
    [InlineData(0.000244140625f, "q4_1")]  // 2^-12 - 2 is not: rounded to f16 (#522)
    [InlineData(1e6f, "bf16")]             // 1e6 - 2 exceeds the f16 range
    public void BlockTypeFollowsTheZeros(float zero, string type)
    {
        var tensors = Open(TileWeight("layer", "layer", Tile, new byte[8 * 32 * 4 * 4], zero));
        Assert.Equal(DataType.Get(type), HfIntegerWeights.Resolve(Config(), tensors)["layer.weight"].Type);
    }

    [Fact]
    public void InexactBiasesAreRoundedToHalf()
    {
        // Bias zero - 8 * scale = 2^-12 - 2, which f16 rounds to -2: every q4_1 block holds d = 0.25, m = -2.
        var tensors = Open(TileWeight("layer", "layer", Tile, new byte[8 * 32 * 4 * 4], 0.000244140625f));
        byte[] blocks = HfIntegerWeights.Resolve(Config(), tensors)["layer.weight"].ToWeightInfo().ReadAll();
        Assert.Equal(5 * 256 / 32 * 20, blocks.Length);
        for (int b = 0; b < blocks.Length; b += 20)
        {
            Assert.Equal((Half)0.25f, BinaryPrimitives.ReadHalfLittleEndian(blocks.AsSpan(b)));
            Assert.Equal((Half)(-2f), BinaryPrimitives.ReadHalfLittleEndian(blocks.AsSpan(b + 2)));
        }
    }

    [Fact]
    public void PreScaleDecodesToDense()
    {
        var tensors = Open(TileWeight("layer", "layer", Tile, new byte[8 * 32 * 4 * 4], 0.5f)
            .AddBF16("layer._weight_act_pre_scale", [256], [.. Enumerable.Range(0, 256).Select(k => k == 3 ? 4f : 1f)]));
        var resolved = HfIntegerWeights.Resolve(Config(), tensors);
        Assert.Equal("layer.weight", Assert.Single(resolved).Key);
        float[] values = HfTransforms.DecodeF32(resolved["layer.weight"].ToWeightInfo());
        Assert.Equal((-1.5f, -6f), (values[2], values[3]));   // (0 - 8) * 0.25 + 0.5, times 1 and 4
    }

    [Fact]
    public void DescriptionsOfRenamedModels()
    {
        // Gemma 3: the language and the vision tower both end in layers.0.q_proj.weight; the shared components decide.
        var writer = TileWeight("language_model.model.layers.0.q_proj", "model.language_model.layers.0.q_proj", Tile, new byte[8 * 32 * 4 * 4], 0.5f)
            .Metadata("model.vision_tower.encoder.layers.0.q_proj.weight", Tile.Replace("5, 256", "8, 256", StringComparison.Ordinal))
            .Metadata("model.language_model.layers.10.q_proj.weight", Tile.Replace("5, 256", "7, 256", StringComparison.Ordinal))
            .Metadata("model.language_model.norm.weight", """{"_type": "Tensor"}""");
        Assert.Equal(5, Assert.Single(Find(writer)).Rows);
    }

    [Fact]
    public void PlainInt4LowNibbleFirst()
    {
        byte[] data = new byte[2 * 64];
        data[64] = 0x7F;   // row 1: -1, then 7
        var layout = Assert.Single(Find(new SafetensorsWriter()
            .Add("layer._weight_qdata", "I8", [2, 64], data)
            .AddBF16("layer._weight_scale", [4, 2], [1, 2, 3, 4, 5, 6, 7, 8])
            .AddBF16("layer._weight_zero_point", [4, 2], [0, 0, 0, 0, 0, 0, 0, 0.5f])));
        float[] scales = new float[4];
        float[] zeros = new float[4];
        byte[] codes = new byte[128];
        layout.DecodeRow(1, codes, scales, zeros);
        Assert.Equal((7, 15, 8), (codes[0], codes[1], codes[2]));
        Assert.Equal([2f, 4f, 6f, 8f], scales);
        Assert.Equal([0f, 0f, 0f, 0.5f], zeros);
        Assert.True(layout.Affine);
    }

    [Fact]
    public void CodesOutsideTheTargetTypeAreRefused()
    {
        byte[] data = new byte[32];
        data[0] = 8;
        var layout = Assert.Single(Find(new SafetensorsWriter()
            .Add("layer._weight_qdata", "I8", [1, 32], data)
            .AddBF16("layer._weight_scale", [1, 1], [1])
            .Add("layer._weight_zero_point", "I8", [1, 1], [0])
            .Metadata("layer.weight", """{"_type": "IntxUnpackedToInt8Tensor", "_data": {"target_dtype": {"_type": "torch.dtype", "_data": "int4"}}}""")));
        Assert.Throws<InvalidDataException>(() => Row(layout, 0));
    }

    [Fact]
    public void OpaqueInt4IsRefused()
    {
        var writer = new SafetensorsWriter()
            .Add("layer._weight_qdata", "U8", [32, 64], new byte[32 * 64])
            .AddBF16("layer._weight_scale_and_zero", [1, 32, 2], new float[64]);
        Assert.Contains("opaque int4", Assert.Throws<NotSupportedException>(() => Find(writer)).Message, StringComparison.Ordinal);
    }

    /// <summary>A tile-packed weight of 5 x 256 (padded to 8 x 256 here; the reader takes the padding from the parts), scale 0.25.</summary>
    private static SafetensorsWriter TileWeight(string stem, string described, string description, byte[] tileRow, float zero)
        => new SafetensorsWriter()
            .Add(stem + "._weight_qdata", "I32", [1, 2, 32, 4], [.. tileRow.Take(2 * 32 * 4 * 4)])
            .AddBF16(stem + "._weight_scale_and_zero", [2, 8, 2], [.. Enumerable.Range(0, 16).SelectMany(_ => new[] { 0.25f, zero })])
            .Metadata(described + ".weight", description);

    private static byte[] Row(HfIntegerLayout layout, long row)
    {
        byte[] codes = new byte[layout.Columns];
        layout.DecodeRow(row, codes, new float[layout.Groups], new float[layout.Groups]);
        return codes;
    }

    private List<HfIntegerLayout> Find(SafetensorsWriter writer) => HfTorchAoLayouts.Find(Open(writer), []);

    private IReadOnlyDictionary<string, SafetensorsTensor> Open(SafetensorsWriter writer)
    {
        writer.Write(_path);
        _file = SafetensorsFile.Open(_path);
        return _file.Tensors;
    }

    private static HfConfig Config() => HfConfig.Parse("""{"model_type": "llama", "quantization_config": {"quant_method": "torchao"}}""", Path.GetTempPath());
}
