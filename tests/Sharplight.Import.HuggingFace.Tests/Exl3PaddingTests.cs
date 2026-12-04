using System.Numerics;
using System.Runtime.InteropServices;
using Sharplight.Import.Safetensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// EXL3 modules padded to multiples of 128 (exllamav3 <c>Linear.pad_to</c>): the real widths found for the padded modules of released
/// checkpoints, and synthetic modules whose trimmed dense weights must equal a plain scalar decode (the arithmetic
/// <see cref="Exl3ImportTests"/> pins to exllamav3) cut to the real dimensions, at every bitrate and codebook.
/// </summary>
public sealed class Exl3PaddingTests : IDisposable
{
    private const string GptOss = """{"hidden_size": 2880, "intermediate_size": 2880, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 64, "vocab_size": 201088}""";
    private const string Mellum = """{"hidden_size": 3072, "intermediate_size": 8256, "num_attention_heads": 24, "num_key_value_heads": 24, "head_dim": 128, "vocab_size": 98304}""";
    private const string Olmo = """{"hidden_size": 5120, "intermediate_size": 27648, "num_attention_heads": 40, "num_key_value_heads": 8, "vocab_size": 100278}""";
    private const string Gemma4 = """{"text_config": {"hidden_size": 2816, "intermediate_size": 2112, "moe_intermediate_size": 704, "num_attention_heads": 16, "num_key_value_heads": 8, "num_global_key_value_heads": 2, "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144}}""";
    private const string Dots = """{"hidden_size": 4096, "intermediate_size": 10944, "moe_intermediate_size": 1408, "n_shared_experts": 2, "num_attention_heads": 32, "num_key_value_heads": 32, "vocab_size": 152064}""";
    private const string GlmDsa = """{"hidden_size": 6144, "intermediate_size": 12288, "moe_intermediate_size": 2048, "num_attention_heads": 64, "num_key_value_heads": 64, "q_lora_rank": 2048, "kv_lora_rank": 512, "qk_rope_head_dim": 64, "qk_nope_head_dim": 192, "v_head_dim": 256, "vocab_size": 154880}""";
    private const string Inkling = """{"text_config": {"hidden_size": 2304, "intermediate_size": 1152, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 201024, "unpadded_vocab_size": 200058}}""";
    private const string Muse = """{"text_config": {"hidden_size": 6656, "intermediate_size": 19968, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128, "vocab_size": 202048}}""";
    private const string Lfm = """{"hidden_size": 2048, "intermediate_size": 7168, "moe_intermediate_size": 1792, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128000}""";

    private readonly string _directory = Directory.CreateTempSubdirectory("sharplight-exl3-").FullName;

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    /// <summary>Stored shapes of released checkpoints (their quantization_config.json) and the shapes of the original models.</summary>
    [Theory]
    [InlineData(GptOss, "lm_head", 201088, 2944, 201088, 2880)]
    [InlineData(GptOss, "model.layers.0.self_attn.q_proj", 4096, 2944, 4096, 2880)]
    [InlineData(GptOss, "model.layers.0.self_attn.k_proj", 512, 2944, 512, 2880)]
    [InlineData(GptOss, "model.layers.0.self_attn.o_proj", 2944, 4096, 2880, 4096)]
    [InlineData(GptOss, "model.layers.0.mlp.experts.3.down_proj", 2944, 2944, 2880, 2880)]
    [InlineData(Mellum, "model.layers.0.mlp.gate_proj", 8320, 3072, 8256, 3072)]
    [InlineData(Mellum, "model.layers.0.mlp.down_proj", 3072, 8320, 3072, 8256)]
    [InlineData(Olmo, "lm_head", 100352, 5120, 100278, 5120)]
    [InlineData(Gemma4, "model.language_model.layers.0.mlp.up_proj", 2176, 2816, 2112, 2816)]
    [InlineData(Gemma4, "model.language_model.layers.0.experts.7.down_proj", 2816, 768, 2816, 704)]
    [InlineData(Gemma4, "model.language_model.layers.5.self_attn.q_proj", 8192, 2816, 8192, 2816)]
    [InlineData(Gemma4, "model.language_model.layers.5.self_attn.k_proj", 1024, 2816, 1024, 2816)]
    [InlineData(Dots, "model.layers.0.mlp.gate_proj", 11008, 4096, 10944, 4096)]
    [InlineData(Dots, "model.layers.3.mlp.shared_experts.down_proj", 4096, 2816, 4096, 2816)]
    [InlineData(GlmDsa, "model.layers.0.self_attn.kv_a_proj_with_mqa", 640, 6144, 576, 6144)]
    [InlineData(GlmDsa, "model.layers.0.self_attn.q_b_proj", 16384, 2048, 16384, 2048)]
    [InlineData(Inkling, "model.llm.unembed", 201088, 2304, 201024, 2304)]
    [InlineData(Inkling, "model.llm.layers.0.attn.wr_du", 384, 2304, 384, 2304)]
    [InlineData(Muse, "lm_head", 202112, 6656, 202048, 6656)]
    [InlineData(Muse, "model.language_model.layers.0.self_attn.gate_proj", 4096, 6656, 4096, 6656)]
    [InlineData(Lfm, "model.layers.0.conv.in_proj", 6144, 2048, 6144, 2048)]
    public void RealWidthsAreFoundInTheConfig(string json, string module, long outputs, long inputs, long realOutputs, long realInputs)
    {
        using var config = HfConfig.Parse(json, "");
        Assert.Equal((realOutputs, realInputs), new HfExl3Padding(config).Trim(module, outputs, inputs));
    }

    [Fact]
    public void SeveralWidthsThatPadAlikeAreRejected()
    {
        using var config = HfConfig.Parse("""{"hidden_size": 256, "intermediate_size": 1000, "moe_intermediate_size": 1010}""", "");
        var e = Assert.Throws<NotSupportedException>(() => new HfExl3Padding(config).Trim("model.layers.0.mlp.gate_proj", 1024, 256));
        Assert.Contains("1000, 1010", e.Message, StringComparison.Ordinal);
    }

    /// <summary>A module [1024, 256] padded from [1000, 200], at every bitrate, with a padded bias and an unquantized padded module.</summary>
    [Theory]
    [InlineData(16, "")]
    [InlineData(32, "mcg")]
    [InlineData(48, "")]
    [InlineData(64, "mul1")]
    [InlineData(80, "mcg")]
    [InlineData(96, "")]
    [InlineData(112, "")]
    [InlineData(128, "mul1")]
    [InlineData(24, "mul1")]
    [InlineData(40, "mul1")]
    [InlineData(56, "mul1")]
    public void TrimmedWeightsEqualTheScalarDecode(int words, string codebook)
    {
        const int outputs = 1000;
        const int inputs = 200;
        const int n = 1024;
        const int k = 256;
        var rng = new Random(words);
        var trellis = new byte[k / 16 * (n / 16) * words * 2];
        rng.NextBytes(trellis);
        // Scales from subnormal products to overflowing ones.
        var suh = Enumerable.Range(0, k).Select(i => (Half)((rng.Next(2) * 2 - 1) * (i % 16 == 3 ? 6e-5f : 0.5f + rng.NextSingle()))).ToArray();
        var svh = Enumerable.Range(0, n).Select(i => (Half)((rng.Next(2) * 2 - 1) * (i % 64 == 5 ? 60000f : i % 64 == 6 ? 0.001f : 0.01f + rng.NextSingle()))).ToArray();
        var bias = Enumerable.Range(0, n).Select(i => (Half)(i < outputs ? i : 0)).ToArray();
        var writer = new SafetensorsWriter()
            .Add("model.layers.0.mlp.gate_proj.trellis", "I16", [k / 16, n / 16, words], trellis)
            .Add("model.layers.0.mlp.gate_proj.suh", "F16", [k], Bytes(suh))
            .Add("model.layers.0.mlp.gate_proj.svh", "F16", [n], Bytes(svh))
            .Add("model.layers.0.mlp.gate_proj.bias", "F16", [n], Bytes(bias))
            // A module left unquantized is stored padded as well; a router is not a padded projection.
            .AddF32("model.layers.1.mlp.down_proj.weight", [256, 1024], [.. Enumerable.Range(0, 256 * 1024).Select(i => (float)i)])
            .AddF32("model.layers.0.mlp.router.weight", [256, 200], new float[256 * 200]);
        if (codebook.Length > 0)
        {
            writer.Add("model.layers.0.mlp.gate_proj." + codebook, "I32", [], new byte[4]);
        }

        writer.Write(Path.Combine(_directory, "model.safetensors"));
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"hidden_size": 200, "intermediate_size": 1000}""");
        using (var config = HfConfig.Load(_directory))
        using (var checkpoint = SafetensorsCheckpoint.Open(_directory))
        {
            var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
            var weight = resolved["model.layers.0.mlp.gate_proj.weight"];
            Assert.Equal([outputs, inputs], weight.Shape);
            var expected = ScalarDecode(MemoryMarshal.Cast<byte, ushort>(trellis).ToArray(), k, n, words, codebook, suh, svh);
            var actual = MemoryMarshal.Cast<byte, ushort>(Read(weight)).ToArray();
            var wanted = new ushort[outputs * inputs];
            for (int row = 0; row < outputs; row++)
            {
                for (int column = 0; column < inputs; column++)
                {
                    wanted[row * inputs + column] = BitConverter.HalfToUInt16Bits(expected[column * n + row]);
                }
            }

            Assert.Equal(wanted, actual);

            var trimmedBias = resolved["model.layers.0.mlp.gate_proj.bias"];
            Assert.Equal([outputs], trimmedBias.Shape);
            Assert.Equal(Bytes(bias)[..(outputs * 2)], Read(trimmedBias));

            var dense = resolved["model.layers.1.mlp.down_proj.weight"];
            Assert.Equal([200, 1000], dense.Shape);
            var values = MemoryMarshal.Cast<byte, float>(Read(dense));
            Assert.Equal(199f * 1024 + 999, values[^1]);
            Assert.Equal(1024f, values[1000]);
            Assert.Equal([256, 200], resolved["model.layers.0.mlp.router.weight"].Shape);
        }
    }

    /// <summary>
    /// An MLP of 1000 features cut into three slices (exllamav3 <c>MLP.intermediate_split_size</c>: 256, 256 and 488, padded to 512) over a
    /// hidden size of 200 padded to 256: gate / up join by rows, down by columns, each slice trimmed on its own.
    /// </summary>
    [Fact]
    public void SlicedModulesAreJoined()
    {
        int[] stored = [256, 256, 512];
        int[] real = [256, 256, 488];
        var rng = new Random(7);
        var writer = new SafetensorsWriter();
        for (int i = 0; i < 3; i++)
        {
            foreach (var (name, k, n) in new[] { ("up_proj", 256, stored[i]), ("down_proj", stored[i], 256) })
            {
                string module = $"model.layers.0.mlp.{name}.slice.{i}";
                var trellis = new byte[k / 16 * (n / 16) * 32 * 2];
                rng.NextBytes(trellis);
                writer.Add(module + ".trellis", "I16", [k / 16, n / 16, 32], trellis)
                    .Add(module + ".suh", "F16", [k], Bytes([.. Enumerable.Range(0, k).Select(_ => (Half)(0.5f + rng.NextSingle()))]))
                    .Add(module + ".svh", "F16", [n], Bytes([.. Enumerable.Range(0, n).Select(_ => (Half)(0.01f + rng.NextSingle()))]));
            }
        }

        writer.Write(Path.Combine(_directory, "model.safetensors"));
        File.WriteAllText(Path.Combine(_directory, "config.json"), """{"hidden_size": 200, "intermediate_size": 1000}""");
        using var config = HfConfig.Load(_directory);
        using var checkpoint = SafetensorsCheckpoint.Open(_directory);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        Assert.DoesNotContain(resolved.Keys, name => name.Contains(".slice.", StringComparison.Ordinal));
        var up = Read(resolved["model.layers.0.mlp.up_proj.weight"]);
        var down = Read(resolved["model.layers.0.mlp.down_proj.weight"]);
        Assert.Equal([1000, 200], resolved["model.layers.0.mlp.up_proj.weight"].Shape);
        Assert.Equal([200, 1000], resolved["model.layers.0.mlp.down_proj.weight"].Shape);
        int start = 0;
        for (int i = 0; i < 3; i++)
        {
            var upSlice = HfExl3Weights.CreateDecoder($"model.layers.0.mlp.up_proj.slice.{i}", checkpoint.Tensors);
            var downSlice = HfExl3Weights.CreateDecoder($"model.layers.0.mlp.down_proj.slice.{i}", checkpoint.Tensors);
            var row = new byte[stored[i] * 2];
            for (int n = 0; n < real[i]; n++)
            {
                upSlice.DecodeRow(n, row.AsSpan(0, 512));
                Assert.True(row.AsSpan(0, 400).SequenceEqual(up.AsSpan((start + n) * 400, 400)), $"up slice {i} row {n}");
            }

            for (int n = 0; n < 200; n++)
            {
                downSlice.DecodeRow(n, row);
                Assert.True(row.AsSpan(0, real[i] * 2).SequenceEqual(down.AsSpan(n * 2000 + start * 2, real[i] * 2)), $"down slice {i} row {n}");
            }

            start += real[i];
        }
    }

    /// <summary>
    /// Cuts of padded checkpoints made with tools/truncate-hf-remote.py (DanyDA/Mellum-4b-base 6.0 bpw: MLP 8256 -> 8320, 3INST;
    /// turboderp/gpt-oss-120b 2.00 bpw without its head: hidden size 2880 -> 2944 and padded biases, MUL1): every module has its real
    /// shape, and its weight and bias are the corner of the padded ones. Skips when the cuts are absent.
    /// </summary>
    [Theory]
    [InlineData("Mellum-4b-base-exl3-6.0bpw-cut", "model.layers.0.mlp.down_proj", 3072, 8256)]
    [InlineData("Mellum-4b-base-exl3-6.0bpw-cut", "model.layers.0.mlp.gate_proj", 8256, 3072)]
    [InlineData("gpt-oss-120b-exl3-2.00bpw-cut", "model.layers.0.self_attn.q_proj", 4096, 2880)]
    [InlineData("gpt-oss-120b-exl3-2.00bpw-cut", "model.layers.0.self_attn.o_proj", 2880, 4096)]
    [InlineData("gpt-oss-120b-exl3-2.00bpw-cut", "model.layers.0.mlp.experts.3.down_proj", 2880, 2880)]
    public void PaddedCheckpointsAreTrimmed(string name, string module, int outputs, int inputs)
    {
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/quant/exl3", name);
        if (!File.Exists(Path.Combine(dir, "model.safetensors")))
        {
            Assert.Skip("checkpoint not present");
        }

        using var config = HfConfig.Load(dir);
        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        var weight = resolved[module + ".weight"];
        Assert.Equal([outputs, inputs], weight.Shape);
        var actual = Read(weight);
        var padded = HfExl3Weights.CreateDecoder(module, checkpoint.Tensors);
        Assert.True(padded.Width > outputs || padded.Height > inputs);
        var row = new byte[padded.Height * 2];
        for (int n = 0; n < outputs; n++)
        {
            padded.DecodeRow(n, row);
            Assert.True(row.AsSpan(0, inputs * 2).SequenceEqual(actual.AsSpan(n * inputs * 2, inputs * 2)), $"row {n}");
        }

        if (checkpoint.Tensors.TryGetValue(module + ".bias", out var bias))
        {
            var values = Read(bias);
            Assert.Equal(values[..(outputs * 2)], Read(resolved[module + ".bias"]));
            // The dropped tail is exllamav3's zero padding.
            Assert.All(values[(outputs * 2)..], value => Assert.Equal(0, value));
        }
    }

    /// <summary>Reads a weight in pieces that split rows.</summary>
    private static byte[] Read(SafetensorsTensor tensor)
    {
        var source = tensor.ToWeightInfo().Source;
        var bytes = new byte[source.ByteLength];
        for (int offset = 0; offset < bytes.Length; offset += 77777)
        {
            source.Read(offset, bytes.AsSpan(offset, Math.Min(77777, bytes.Length - offset)));
        }

        return bytes;
    }

    private static byte[] Bytes(Half[] values) => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();

    /// <summary>W [K, N] of a module, one value and one FMA at a time.</summary>
    private static Half[] ScalarDecode(ushort[] trellis, int k, int n, int words, string codebook, Half[] suh, Half[] svh)
    {
        const int h = HfExl3Decoder.HadamardSize;
        var rotated = new float[k * n];
        for (int tile = 0; tile < k / 16 * (n / 16); tile++)
        {
            // The tile's bits, most significant bit of each little-endian uint32 first.
            var bits = new int[words * 16];
            for (int i = 0; i < bits.Length; i++)
            {
                uint word = trellis[tile * words + i / 32 * 2] | (uint)trellis[tile * words + i / 32 * 2 + 1] << 16;
                bits[i] = (int)(word >> (31 - i % 32)) & 1;
            }

            int end = 0;
            for (int t = 0; t < 256; t++)
            {
                end += words % 16 == 0 ? words / 16 : words / 16 + (t & 1);
                uint state = 0;
                for (int i = end - 16; i < end; i++)
                {
                    state = state << 1 | (uint)bits[(i + bits.Length) % bits.Length];
                }

                // tensor_core_perm: groups of eight positions fill 2 rows 8 apart x 2 columns 8 apart.
                int r = t / 8 % 4 * 2 + (t % 8 % 4) switch { 0 => 0, 1 => 1, 2 => 8, _ => 9 };
                int c = t / 32 + (t % 8 < 4 ? 0 : 8);
                rotated[(tile / (n / 16) * 16 + r) * n + tile % (n / 16) * 16 + c] = (float)Codebook(codebook, state);
            }
        }

        var left = new float[k * n];
        for (int row = 0; row < k; row++)
        {
            for (int column = 0; column < n; column++)
            {
                float sum = 0;
                for (int i = 0; i < h; i++)
                {
                    sum = MathF.FusedMultiplyAdd(Hadamard(row % h, i), rotated[(row / h * h + i) * n + column], sum);
                }

                left[row * n + column] = (float)(Half)((float)(Half)sum * (float)suh[row]);
            }
        }

        var weight = new Half[k * n];
        for (int row = 0; row < k; row++)
        {
            for (int column = 0; column < n; column++)
            {
                float sum = 0;
                for (int i = 0; i < h; i++)
                {
                    sum = MathF.FusedMultiplyAdd(Hadamard(column % h, i), left[row * n + column / h * h + i], sum);
                }

                weight[row * n + column] = (Half)((float)(Half)sum * (float)svh[column]);
            }
        }

        return weight;
    }

    private static float Hadamard(int i, int j) => (BitOperations.PopCount((uint)(i & j)) & 1) != 0 ? -(float)(1 / Math.Sqrt(128)) : (float)(1 / Math.Sqrt(128));

    private static Half Codebook(string codebook, uint state)
    {
        if (codebook == "mul1")
        {
            uint y = state * 0x83DCD12Du;
            uint sum = (y & 0xFF) + (y >> 8 & 0xFF) + (y >> 16 & 0xFF) + (y >> 24) + 0x6400u;
            return (Half)((double)BitConverter.UInt16BitsToHalf((ushort)sum) * (double)BitConverter.UInt16BitsToHalf(0x1EEE) + (double)BitConverter.UInt16BitsToHalf(0xC931));
        }

        uint x = ((codebook == "mcg" ? state * 0xCBAC1FEDu : state * 89226354u + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        return (Half)((float)BitConverter.UInt16BitsToHalf((ushort)x) + (float)BitConverter.UInt16BitsToHalf((ushort)(x >> 16)));
    }
}
