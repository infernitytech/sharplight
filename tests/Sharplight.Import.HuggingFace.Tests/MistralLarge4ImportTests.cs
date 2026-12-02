using System.Collections;
using Sharplight.Import.Gguf;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Mistral Large 4 targets (#877): transformers' <c>mistral_large4</c> checkpoint and the release's layout (config.json naming Mistral's native
/// <c>consolidated*.safetensors</c>, block-FP8 weights with <c>qscale_weight</c>, the drafter's <c>mtp_dspark.*</c> tensors beside the target's)
/// import into the canonical <c>latent_decoder</c> description of llama.cpp's own <c>--mistral-format</c> conversion of the same weights.
/// </summary>
public sealed class MistralLarge4ImportTests
{
    /// <summary>
    /// The tiny checkpoints of <c>tools/mk_tiny_mistral_large4_hf.py</c> (NoPE layers, a shared latent cache, shared indexer layers, SSMax, LeRoPE
    /// under YaRN, FP8 blocks): the same <c>latent_decoder.*</c> hyper-parameters and the same weights as the GGUF, bit for bit (the learned rope
    /// frequencies to an ulp of torch's f32 exp).
    /// </summary>
    [Theory]
    [InlineData("tiny-random-mistral-large4-hf")]
    [InlineData("tiny-random-mistral-large4")]
    public void TinyTarget_MatchesItsGguf(string folder)
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string dir = Path.Combine(home, "models/hf", folder);
        string gguf = Path.Combine(home, "models/gguf/tiny-random-mistral-large4-native-f32.gguf");
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "config.json")) && File.Exists(gguf), $"{dir} or {gguf} not present (tools/mk_tiny_mistral_large4_hf.py)");
        var hf = HuggingFaceImporter.Open(dir);
        using var _hf = new Owned(hf);
        var gg = GgufImporter.Open(gguf);
        using var _gg = new Owned(gg);
        Assert.Equal("latent_decoder", hf.Architecture);
        Assert.Equal(gg.Architecture, hf.Architecture);
        var hm = hf.Metadata.Where(e => e.Key.StartsWith("latent_decoder.", StringComparison.Ordinal)).ToDictionary();
        var gm = gg.Metadata.Where(e => e.Key.StartsWith("latent_decoder.", StringComparison.Ordinal)).ToDictionary();
        Assert.Equal(gm.Keys.Order(), hm.Keys.Order());
        foreach (var (key, value) in gm)
        {
            Assert.True(value is IEnumerable a && hm[key] is IEnumerable b and not string ? a.Cast<object>().SequenceEqual(b.Cast<object>()) : Equals(value, hm[key]),
                $"{key}: gguf {value}, hf {hm[key]}");
        }

        Assert.Equal(gg.Weights.Keys.Order(), hf.Weights.Keys.Order());
        foreach (var (name, g) in gg.Weights)
        {
            var h = hf.Weights[name];
            Assert.Equal(g.Shape.ToString(), h.Shape.ToString());
            var gv = HfTransforms.DecodeF32(g);
            var hv = HfTransforms.DecodeF32(h);
            if (name == "rope.freq_factors")
            {
                // exp(−alpha): llama.cpp's converter stores torch's f32 exp, which is not correctly rounded (an ulp off for some values); the
                // importer rounds the double exp.
                Assert.All(Enumerable.Range(0, gv.Length), i => Assert.True(Math.Abs(gv[i] - hv[i]) <= 1e-6 * Math.Abs(gv[i]), $"{name}[{i}]: {gv[i]} vs {hv[i]}"));
                continue;
            }

            Assert.True(gv.AsSpan().SequenceEqual(hv), $"{name} differs");
        }

        if (folder == "tiny-random-mistral-large4")
        {
            // The release form keeps its FP8 weights block-quantized.
            Assert.Equal(DataType.F8E4M3_B32, hf.Weights["layers.1.attention.q.weight"].Type);
            Assert.Equal(DataType.F8E4M3_B32, hf.Weights["layers.1.mlp.experts.gate.weight"].Type);
        }
    }

    private sealed class Owned(ModelSource source) : IDisposable
    {
        public void Dispose()
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }
}
