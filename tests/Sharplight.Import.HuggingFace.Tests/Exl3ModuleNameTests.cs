using System.Runtime.InteropServices;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// EXL3 checkpoints whose modules exllamav3 names differently from the original checkpoint (#419): it splits fused expert banks into
/// per-expert <c>experts.{e}.{gate,up,down}_proj</c> modules (gpt-oss with a bias each, Gemma 4 26B-A4B). Cuts made with
/// tools/truncate-hf-remote.py (one layer, four experts, 1024 embedding rows, no head; CLAUDE.md, EXL3); skips when they are absent.
/// </summary>
public sealed class Exl3ModuleNameTests
{
    private static readonly string s_root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/quant/exl3");

    /// <summary>
    /// turboderp/gpt-oss-120b-exl3 2.00bpw: the per-expert modules and their padded biases become the canonical expert banks
    /// [E, out, in] and F32 biases [E, out], each expert's rows the trimmed module (and bias) of the checkpoint.
    /// </summary>
    [Fact]
    public void GptOssPerExpertModulesAndBiasesAreStacked()
    {
        string dir = Path.Combine(s_root, "gpt-oss-120b-exl3-2.00bpw-cut");
        if (!File.Exists(Path.Combine(dir, "model.safetensors")))
        {
            Assert.Skip("checkpoint not present");
        }

        var model = HuggingFaceImporter.Open(dir);
        using var config = HfConfig.Load(dir);
        using var checkpoint = SafetensorsCheckpoint.Open(dir);
        var resolved = HfExl3Weights.Resolve(config, checkpoint.Tensors);
        foreach (string kind in new[] { "gate", "up", "down" })
        {
            var weight = model.Weights[$"layers.0.mlp.experts.{kind}.weight"];
            Assert.Equal(new Shape([4, 2880, 2880]), weight.Shape);
            var bias = model.Weights[$"layers.0.mlp.experts.{kind}.bias"];
            Assert.Equal(DataType.F32, bias.Type);
            Assert.Equal(new Shape([4, 2880]), bias.Shape);
            var biases = MemoryMarshal.Cast<byte, float>(Read(bias));
            for (int expert = 0; expert < 4; expert++)
            {
                string module = $"model.layers.0.mlp.experts.{expert}.{kind}_proj";
                var stored = MemoryMarshal.Cast<byte, Half>(Read(resolved[module + ".bias"].ToWeightInfo()));
                Assert.Equal(2880, stored.Length);
                for (int i = 0; i < 2880; i++)
                {
                    Assert.Equal((float)stored[i], biases[expert * 2880 + i]);
                }
            }

            // The last expert's rows are its own decoded module.
            var last = Read(resolved[$"model.layers.0.mlp.experts.3.{kind}_proj.weight"].ToWeightInfo());
            var all = Read(weight);
            Assert.True(all.AsSpan(3 * last.Length).SequenceEqual(last));
        }

        Assert.DoesNotContain(model.Weights.Keys, name => name.Contains("_proj", StringComparison.Ordinal));
    }

    /// <summary>turboderp/gemma-4-26B-A4B-it-exl3 2.10bpw: per-expert modules (MoE width 704 padded to 768) next to the dense MLP.</summary>
    [Fact]
    public void Gemma4PerExpertModulesAreStacked()
    {
        string dir = Path.Combine(s_root, "gemma-4-26B-A4B-it-exl3-2.10bpw-cut");
        if (!File.Exists(Path.Combine(dir, "model.safetensors")))
        {
            Assert.Skip("checkpoint not present");
        }

        var model = HuggingFaceImporter.Open(dir);
        Assert.Equal(new Shape([4, 704, 2816]), model.Weights["layers.0.mlp.experts.gate.weight"].Shape);
        Assert.Equal(new Shape([4, 704, 2816]), model.Weights["layers.0.mlp.experts.up.weight"].Shape);
        Assert.Equal(new Shape([4, 2816, 704]), model.Weights["layers.0.mlp.experts.down.weight"].Shape);
        Assert.Equal(new Shape([2112, 2816]), model.Weights["layers.0.mlp.gate.weight"].Shape);
        Assert.DoesNotContain(model.Weights.Keys, name => name.Contains("_proj", StringComparison.Ordinal));
    }

    private static byte[] Read(WeightInfo weight)
    {
        var bytes = new byte[weight.Source.ByteLength];
        weight.Source.Read(0, bytes);
        return bytes;
    }
}
