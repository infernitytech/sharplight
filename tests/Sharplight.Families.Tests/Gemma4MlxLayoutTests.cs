using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Cpu;
using Sharplight.Import.HuggingFace;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Families.Tests;

/// <summary>
/// Gemma 4 in mlx-vlm's layout (#2280; the mlx-community conversions such as <c>gemma-4-e4b-it-4bit</c> and <c>gemma-4-26b-a4b-it-4bit</c>): <c>language_model.model.*</c>,
/// <c>vision_tower.*</c>, <c>audio_tower.*</c>, <c>embed_vision.*</c>, <c>embed_audio.*</c> at the top level, MLX affine 4-bit text weights and the
/// towers' clippable linears (<c>X.linear.weight</c> plus scalar <c>input_min</c> / <c>input_max</c> / <c>output_min</c> / <c>output_max</c>). The tiny
/// random Gemma 4 VL and MoE checkpoints are written twice: in that layout (text linears, the router, the token embedding and the output head quantized,
/// group 32, an audio tower added, the MoE experts as SwitchGLU gate / up / down stacks) and in transformers' layout with the same weights
/// dequantized to f32. Both must import to the same canonical weights and give the
/// same logits on the CPU. Skips without the fixtures in <c>~/models/hf</c>.
/// </summary>
public sealed partial class Gemma4MlxLayoutTests : IDisposable
{
    private const int Group = 32;

    private static readonly string s_models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf");

    private readonly string _root = Path.Combine(Path.GetTempPath(), "sharplight-gemma4-mlx-" + Guid.NewGuid().ToString("N"));

    [GeneratedRegex(@"^(lm_head|model\.(language_model\.)?(embed_tokens|layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj|router\.proj)))\.weight$")]
    private static partial Regex Quantized();

    public void Dispose()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [Theory]
    [InlineData("tiny-random-gemma4-vl")]
    [InlineData("tiny-random-gemma4-moe")]
    public void MlxLayout_ImportsAndMatchesTheTransformersLayout(string fixture)
    {
        string source = Path.Combine(s_models, fixture);
        Assert.SkipUnless(File.Exists(Path.Combine(source, "model.safetensors")), $"{source} not present");
        string mlx = Path.Combine(_root, "mlx");
        string hf = Path.Combine(_root, "hf");
        Write(source, mlx, hf);

        var expected = HuggingFaceImporter.Open(hf);
        var actual = HuggingFaceImporter.Open(mlx);
        // The experts: transformers' fused gate_up stack, mlx-vlm's SwitchGLU gate and up stacks.
        static string Fused(string name) => name.EndsWith(".mlp.experts.gate.weight", StringComparison.Ordinal) || name.EndsWith(".mlp.experts.up.weight", StringComparison.Ordinal)
            ? name[..name.LastIndexOf(".experts.", StringComparison.Ordinal)] + ".experts.gate_up.weight"
            : name;
        Assert.Equal(expected.Weights.Keys.Order(StringComparer.Ordinal), actual.Weights.Keys.Select(Fused).Distinct().Order(StringComparer.Ordinal));
        Assert.DoesNotContain(actual.Weights.Keys, k => k.Contains("audio", StringComparison.Ordinal));
        if (actual.Weights.ContainsKey("vision.layers.0.attention.q.weight"))
        {
            Assert.Contains("vision.layers.0.attention.q.input_min", actual.Weights.Keys);
            Assert.Contains("vision.layers.0.attention.q.output_max", actual.Weights.Keys);
        }

        int quantized = 0;
        foreach (var (name, weight) in actual.Weights)
        {
            if (weight.Type == DataType.Q4_1)
            {
                quantized++;
                continue;
            }

            Assert.True(weight.ReadArray().AsSpan().SequenceEqual(expected.Weights[name].ReadArray()), $"{name} differs");
        }

        Assert.True(quantized > 4 * 7, $"{quantized} Q4_1 weights");

        int[] ids = [2, 818, 5279, 529, 7001, 563, 236764, 1534, 9, 4000, 120, 77];
        float[] reference = Logits(hf, ids);
        float[] logits = Logits(mlx, ids);
        float spread = reference.Max() - reference.Min();
        double worst = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(logits[i] - reference[i]) / spread);
        }

        Assert.True(worst < 1e-3, $"logits differ by {worst:P3} of the spread");
    }

    /// <summary>The logits of every prompt position, on the CPU with f32 activations.</summary>
    private static float[] Logits(string directory, int[] ids)
    {
        IExecutionProvider provider = new CpuProvider();
        var slot = new DeviceSlot { Device = provider.OpenDevice(provider.GetDevices()[0]) };
        try
        {
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
            {
                ModelPath = directory,
                Devices = [slot], ContextLength = 64, MaxBatchTokens = 16, DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot },
            }));
            using var session = model.CreateSession(WellKnown.DecodeGraph);
            var all = new List<float>();
            foreach (int id in ids)
            {
                all.AddRange(session.Process([id]));
            }

            return [.. all];
        }
        finally
        {
            slot.Device.Dispose();
        }
    }

    /// <summary>Writes the mlx-vlm layout to <paramref name="mlx"/> and transformers' layout with the same (dequantized) weights to <paramref name="hf"/>.</summary>
    private static void Write(string source, string mlx, string hf)
    {
        Directory.CreateDirectory(mlx);
        Directory.CreateDirectory(hf);
        foreach (string file in Directory.EnumerateFiles(source).Where(f => !f.EndsWith(".safetensors", StringComparison.Ordinal)))
        {
            File.Copy(file, Path.Combine(hf, Path.GetFileName(file)));
            if (Path.GetFileName(file) != "config.json")
            {
                File.Copy(file, Path.Combine(mlx, Path.GetFileName(file)));
            }
        }

        var config = JsonNode.Parse(File.ReadAllText(Path.Combine(source, "config.json")))!.AsObject();
        config["quantization"] = new JsonObject { ["group_size"] = Group, ["bits"] = 4, ["mode"] = "affine" };
        File.WriteAllText(Path.Combine(mlx, "config.json"), config.ToJsonString());

        var tensors = ReadSafetensors(Path.Combine(source, "model.safetensors"));
        bool composite = tensors.Any(t => t.Name.StartsWith("model.language_model.", StringComparison.Ordinal));
        var mlxTensors = new List<(string, string, long[], byte[])>();
        var hfTensors = new List<(string, string, long[], byte[])>();
        foreach (var (name, dtype, shape, data) in tensors)
        {
            string mlxName = MlxName(name, composite);
            if (name.EndsWith(".experts.gate_up_proj", StringComparison.Ordinal) || name.EndsWith(".experts.down_proj", StringComparison.Ordinal))
            {
                // mlx-vlm's SwitchGLU: the fused [E, 2I, H] stack as gate [E, I, H] and up [E, I, H], each quantized.
                string stem = mlxName[..mlxName.LastIndexOf(".experts.", StringComparison.Ordinal)] + ".experts.switch_glu.";
                var values = MemoryMarshal.Cast<byte, float>(data);
                var dequantized = new float[values.Length];
                if (name.EndsWith(".down_proj", StringComparison.Ordinal))
                {
                    AddQuantized(mlxTensors, stem + "down_proj", shape, values, dequantized);
                }
                else
                {
                    long experts = shape[0];
                    long half = shape[1] / 2;
                    long rowBlock = half * shape[2];
                    long[] part = [experts, half, shape[2]];
                    foreach (var (proj, offset) in (ReadOnlySpan<(string, long)>)[("gate_proj", 0L), ("up_proj", rowBlock)])
                    {
                        var split = new float[experts * rowBlock];
                        for (long e = 0; e < experts; e++)
                        {
                            values.Slice((int)(e * 2 * rowBlock + offset), (int)rowBlock).CopyTo(split.AsSpan((int)(e * rowBlock)));
                        }

                        var back = new float[split.Length];
                        AddQuantized(mlxTensors, stem + proj, part, split, back);
                        for (long e = 0; e < experts; e++)
                        {
                            back.AsSpan((int)(e * rowBlock), (int)rowBlock).CopyTo(dequantized.AsSpan((int)(e * 2 * rowBlock + offset)));
                        }
                    }
                }

                hfTensors.Add((name, "F32", shape, MemoryMarshal.AsBytes(dequantized.AsSpan()).ToArray()));
                continue;
            }

            if (Quantized().IsMatch(name))
            {
                Assert.Equal("F32", dtype);
                var dequantized = new float[data.Length / 4];
                AddQuantized(mlxTensors, mlxName[..^".weight".Length], shape, MemoryMarshal.Cast<byte, float>(data), dequantized);
                hfTensors.Add((name, "F32", shape, MemoryMarshal.AsBytes(dequantized.AsSpan()).ToArray()));
                continue;
            }

            mlxTensors.Add((mlxName, dtype, shape, data));
            hfTensors.Add((name, dtype, shape, data));
            if (name == "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight")
            {
                // The clip ranges of a clippable linear (vision_config.use_clipped_linears), scalars as mlx-community stores them.
                string stem = name[..^".linear.weight".Length];
                foreach (var (bound, value) in (ReadOnlySpan<(string, float)>)[("input_min", -1.5f), ("input_max", 1.5f), ("output_min", -2f), ("output_max", 2f)])
                {
                    byte[] bf16 = BitConverter.GetBytes(BFloat16.FromFloat(value));
                    mlxTensors.Add((MlxName(stem, composite) + "." + bound, "BF16", [], bf16));
                    hfTensors.Add((stem + "." + bound, "BF16", [], bf16));
                }
            }
        }

        if (composite)
        {
            // An audio tower (not imported; a text or image load must not fail on it) with a clippable linear, and its projection.
            mlxTensors.Add(("audio_tower.layers.0.self_attn.q_proj.linear.weight", "F32", [32, 32], new byte[32 * 32 * 4]));
            mlxTensors.Add(("audio_tower.layers.0.self_attn.q_proj.input_max", "BF16", [], BitConverter.GetBytes(BFloat16.FromFloat(1f))));
            mlxTensors.Add(("embed_audio.embedding_projection.weight", "F32", [64, 32], new byte[64 * 32 * 4]));
        }

        WriteSafetensors(Path.Combine(mlx, "model.safetensors"), mlxTensors);
        WriteSafetensors(Path.Combine(hf, "model.safetensors"), hfTensors);
    }

    /// <summary>Adds <paramref name="stem"/>'s MLX 4-bit <c>weight</c> / <c>scales</c> / <c>biases</c> and writes the values they stand for to <paramref name="dequantized"/>.</summary>
    private static void AddQuantized(List<(string, string, long[], byte[])> tensors, string stem, long[] shape, ReadOnlySpan<float> values, Span<float> dequantized)
    {
        long columns = shape[^1];
        var (codes, scales, biases, back) = Quantize(values, columns);
        back.CopyTo(dequantized);
        tensors.Add((stem + ".weight", "U32", [.. shape[..^1], columns / 8], codes));
        tensors.Add((stem + ".scales", "BF16", [.. shape[..^1], columns / Group], scales));
        tensors.Add((stem + ".biases", "BF16", [.. shape[..^1], columns / Group], biases));
    }

    /// <summary>mlx-vlm's name of a transformers Gemma 4 tensor (text-only checkpoints keep mlx-lm's <c>model.*</c>, the same as transformers').</summary>
    private static string MlxName(string name, bool composite)
        => name.StartsWith("model.language_model.", StringComparison.Ordinal) ? "language_model.model." + name["model.language_model.".Length..]
        : name.StartsWith("lm_head.", StringComparison.Ordinal) && composite ? "language_model." + name
        : name.StartsWith("model.vision_tower.", StringComparison.Ordinal) || name.StartsWith("model.embed_vision.", StringComparison.Ordinal) ? name["model.".Length..]
        : name;

    /// <summary>MLX affine 4-bit quantization (<c>mx.quantize</c>'s layout): codes as a little-endian bit stream, BF16 scales and biases per group.</summary>
    private static (byte[] Codes, byte[] Scales, byte[] Biases, float[] Dequantized) Quantize(ReadOnlySpan<float> values, long columns)
    {
        int rows = (int)(values.Length / columns);
        int groups = (int)(columns / Group);
        byte[] codes = new byte[values.Length / 2];
        byte[] scales = new byte[rows * groups * 2];
        byte[] biases = new byte[rows * groups * 2];
        float[] dequantized = new float[values.Length];
        for (int g = 0; g < rows * groups; g++)
        {
            var group = values.Slice(g * Group, Group);
            float min = float.MaxValue;
            float max = float.MinValue;
            foreach (float v in group)
            {
                min = Math.Min(min, v);
                max = Math.Max(max, v);
            }

            ushort scaleBits = BFloat16.FromFloat(Math.Max((max - min) / 15f, 1e-4f));
            ushort biasBits = BFloat16.FromFloat(min);
            float scale = BFloat16.ToFloat(scaleBits);
            float bias = BFloat16.ToFloat(biasBits);
            BinaryPrimitives.WriteUInt16LittleEndian(scales.AsSpan(g * 2), scaleBits);
            BinaryPrimitives.WriteUInt16LittleEndian(biases.AsSpan(g * 2), biasBits);
            for (int j = 0; j < Group; j++)
            {
                int index = g * Group + j;
                int code = Math.Clamp((int)MathF.Round((group[j] - bias) / scale), 0, 15);
                codes[index / 2] |= (byte)(code << (index % 2 * 4));
                dequantized[index] = scale * code + bias;
            }
        }

        return (codes, scales, biases, dequantized);
    }

    private static List<(string Name, string DType, long[] Shape, byte[] Data)> ReadSafetensors(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        int headerLength = checked((int)BinaryPrimitives.ReadUInt64LittleEndian(bytes));
        using var header = JsonDocument.Parse(bytes.AsMemory(8, headerLength));
        var result = new List<(string, string, long[], byte[])>();
        foreach (var entry in header.RootElement.EnumerateObject().Where(e => e.Name != "__metadata__"))
        {
            var offsets = entry.Value.GetProperty("data_offsets");
            int begin = checked(8 + headerLength + (int)offsets[0].GetInt64());
            int end = checked(8 + headerLength + (int)offsets[1].GetInt64());
            result.Add((entry.Name, entry.Value.GetProperty("dtype").GetString()!,
                [.. entry.Value.GetProperty("shape").EnumerateArray().Select(d => d.GetInt64())], bytes[begin..end]));
        }

        return result;
    }

    private static void WriteSafetensors(string path, List<(string Name, string DType, long[] Shape, byte[] Data)> tensors)
    {
        var header = new JsonObject();
        long offset = 0;
        foreach (var (name, dtype, shape, data) in tensors)
        {
            header[name] = new JsonObject
            {
                ["dtype"] = dtype,
                ["shape"] = new JsonArray([.. shape.Select(d => (JsonNode)d)]),
                ["data_offsets"] = new JsonArray(offset, offset + data.Length),
            };
            offset += data.Length;
        }

        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString());
        using var stream = File.Create(path);
        stream.Write(BitConverter.GetBytes((ulong)json.Length));
        stream.Write(json);
        foreach (var tensor in tensors)
        {
            stream.Write(tensor.Data);
        }
    }
}
