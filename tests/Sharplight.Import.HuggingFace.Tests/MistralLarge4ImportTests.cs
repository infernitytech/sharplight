using System.Collections;
using Sharplight.Import.Gguf;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Mistral Large 4 targets (#877): transformers' <c>mistral_large4</c> checkpoint and the release's layout (config.json naming Mistral's native
/// <c>consolidated*.safetensors</c>, block-FP8 weights with <c>qscale_weight</c>, the drafter's <c>mtp_dspark.*</c> tensors beside the target's)
/// import into the canonical <c>latent_decoder</c> description of llama.cpp's own <c>--mistral-format</c> conversion of the same weights, and their
/// Pixtral tower (#927) into the canonical tower of its <c>--mistral-format --mmproj</c> conversion (<c>PixtralModel</c>).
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
        CheckAgainstGguf(dir, gguf, blockFp8: folder == "tiny-random-mistral-large4");
    }

    /// <summary>
    /// The release form without its config.json (#928): params.json (no <c>mtp.dspark</c>) + the consolidated shards import as the target, into the
    /// GGUF's canonical description and the very metadata the config.json form gives.
    /// </summary>
    [Fact]
    public void TinyTarget_FromParamsJsonAlone_MatchesItsGguf()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string release = Path.Combine(home, "models/hf/tiny-random-mistral-large4");
        string gguf = Path.Combine(home, "models/gguf/tiny-random-mistral-large4-native-f32.gguf");
        Assert.SkipUnless(File.Exists(Path.Combine(release, "params.json")) && File.Exists(gguf), $"{release} or {gguf} not present (tools/mk_tiny_mistral_large4_hf.py)");
        string dir = Path.Combine(Path.GetTempPath(), $"sharplight-mistral-large4-params-{Environment.ProcessId}", "tiny-random-mistral-large4");
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var file in Directory.EnumerateFiles(release).Where(f => Path.GetFileName(f) != "config.json"))
            {
                File.CreateSymbolicLink(Path.Combine(dir, Path.GetFileName(file)), file);
            }

            var importer = new HuggingFaceImporter();
            Assert.True(importer.CanOpen(dir));
            Assert.True(importer.CanOpen(Path.Combine(dir, "params.json")));
            CheckAgainstGguf(dir, gguf, blockFp8: true);

            // Everything but the source path equals the config.json form's import, tokenizer and chat template included.
            var fromParams = HuggingFaceImporter.Open(Path.Combine(dir, "params.json"));
            using var _p = new Owned(fromParams);
            var fromConfig = HuggingFaceImporter.Open(release);
            using var _c = new Owned(fromConfig);
            Assert.Equal(fromConfig.Metadata.Keys.Order(), fromParams.Metadata.Keys.Order());
            foreach (var (key, value) in fromConfig.Metadata)
            {
                var other = fromParams.Metadata[key];
                Assert.True(value is IEnumerable a and not string && other is IEnumerable b and not string ? a.Cast<object>().SequenceEqual(b.Cast<object>()) : Equals(value, other),
                    $"{key}: config.json {value}, params.json {other}");
            }

            Assert.Equal(fromConfig.Weights.Keys.Order(), fromParams.Weights.Keys.Order());
            Assert.All(fromConfig.Weights, e => Assert.Equal(e.Value.Type, fromParams.Weights[e.Key].Type));
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(dir)!, recursive: true);
        }
    }

    /// <summary>A params.json without <c>dsa</c> / <c>moe</c> (no Mistral Large 4) and without <c>mtp.dspark</c> is still refused.</summary>
    [Fact]
    public void OtherParamsJsonWithoutDrafter_IsRejected()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"sharplight-mistral-params-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            File.WriteAllText(Path.Combine(dir, "params.json"), """{"dim": 64, "n_layers": 2, "n_heads": 4, "hidden_dim": 96, "norm_eps": 1e-5, "vocab_size": 512}""");
            File.WriteAllBytes(Path.Combine(dir, "consolidated.safetensors"), [8, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'}', 32, 32, 32, 32, 32, 32]);
            Assert.Throws<UnsupportedArchitectureException>(() => HuggingFaceImporter.Open(dir));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void CheckAgainstGguf(string dir, string gguf, bool blockFp8)
    {
        // the GGUF keeps the checkpoint's 16-bit head; compare it unquantized (#1314)
        var hf = HuggingFaceImporter.Open(dir, new HuggingFaceImportOptions { QuantizeOutputHead = false });
        using var _hf = new Owned(hf);
        var gg = GgufImporter.Open(gguf);
        using var _gg = new Owned(gg);
        Assert.Equal("latent_decoder", hf.Architecture);
        Assert.Equal(gg.Architecture, hf.Architecture);
        var hm = hf.Metadata.Where(e => e.Key.StartsWith("latent_decoder.", StringComparison.Ordinal) && !e.Key.StartsWith("latent_decoder.vision.", StringComparison.Ordinal))
            .ToDictionary();
        var gm = gg.Metadata.Where(e => e.Key.StartsWith("latent_decoder.", StringComparison.Ordinal)).ToDictionary();
        Assert.Equal(gm.Keys.Order(), hm.Keys.Order());
        foreach (var (key, value) in gm)
        {
            Assert.True(value is IEnumerable a && hm[key] is IEnumerable b and not string ? a.Cast<object>().SequenceEqual(b.Cast<object>()) : Equals(value, hm[key]),
                $"{key}: gguf {value}, hf {hm[key]}");
        }

        // The text model's weights are the GGUF's, the tower's (vision.*) the mmproj's.
        string mmprojPath = Path.Combine(Path.GetDirectoryName(gguf)!, "mmproj-" + Path.GetFileName(gguf));
        Assert.SkipUnless(File.Exists(mmprojPath), $"{mmprojPath} not present (tools/mk_tiny_mistral_large4_hf.py)");
        var mmproj = GgufImporter.Open(mmprojPath);
        using var _mm = new Owned(mmproj);
        Assert.Equal(gg.Weights.Keys.Concat(mmproj.Weights.Keys).Order(), hf.Weights.Keys.Order());
        CheckTower(hf, mmproj);
        foreach (var (name, g) in gg.Weights.Concat(mmproj.Weights))
        {
            var h = hf.Weights[name];
            Assert.Equal(g.Shape.ToString(), h.Shape.ToString());
            var gv = WeightValues.ReadFloats(g);
            var hv = WeightValues.ReadFloats(h);
            if (name == "rope.freq_factors")
            {
                // exp(−alpha): llama.cpp's converter stores torch's f32 exp, which is not correctly rounded (an ulp off for some values); the
                // importer rounds the double exp.
                Assert.All(Enumerable.Range(0, gv.Length), i => Assert.True(Math.Abs(gv[i] - hv[i]) <= 1e-6 * Math.Abs(gv[i]), $"{name}[{i}]: {gv[i]} vs {hv[i]}"));
                continue;
            }

            Assert.True(gv.AsSpan().SequenceEqual(hv), $"{name} differs");
        }

        if (blockFp8)
        {
            // The release form keeps its FP8 weights block-quantized.
            Assert.Equal(DataType.F8E4M3_B32, hf.Weights["layers.1.attention.q.weight"].Type);
            Assert.Equal(DataType.F8E4M3_B32, hf.Weights["layers.1.mlp.experts.gate.weight"].Type);
        }
    }

    // Keys of the preprocessing that differ by design: llama.cpp's mmproj path smart-resizes within 8..1024 merged tokens, transformers' processor
    // (and the HF import, #132) shrinks the longer side to the longest edge.
    private static readonly HashSet<string> s_resizeKeys = ["resize.mode", "resize.longest_edge", "min_pixels", "max_pixels", "min_tokens", "max_tokens", "resize.filter"];

    /// <summary>
    /// The HF tower's <c>latent_decoder.vision.*</c> keys are the mmproj's (<c>decoder.vision.*</c>: llama.cpp's pixtral projector is shared with
    /// Mistral 3) except the resize rule.
    /// </summary>
    private static void CheckTower(ModelSource hf, ModelSource mmproj)
    {
        Assert.Equal("decoder", mmproj.Architecture);
        var hm = hf.Metadata.Where(e => e.Key.StartsWith("latent_decoder.vision.", StringComparison.Ordinal))
            .ToDictionary(e => e.Key["latent_decoder.vision.".Length..], e => e.Value);
        var gm = mmproj.Metadata.Where(e => e.Key.StartsWith("decoder.vision.", StringComparison.Ordinal))
            .ToDictionary(e => e.Key["decoder.vision.".Length..], e => e.Value);
        Assert.NotEmpty(hm);
        // Without merger.norm_eps the projector norm takes the tower's (VisionParameters), which the HF import states explicitly.
        gm.TryAdd("merger.norm_eps", gm["norm_eps"]);
        var keys = gm.Keys.Union(hm.Keys).Where(k => !s_resizeKeys.Contains(k)).Order().ToList();
        var differences = keys.Where(k => !(gm.TryGetValue(k, out var g) && hm.TryGetValue(k, out var h)
            && (g is IEnumerable a and not string && h is IEnumerable b and not string ? a.Cast<object>().SequenceEqual(b.Cast<object>()) : Equals(g, h))))
            .Select(k => $"{k}: mmproj {Show(gm.GetValueOrDefault(k))}, hf {Show(hm.GetValueOrDefault(k))}").ToList();
        Assert.True(differences.Count == 0, string.Join("; ", differences));
        Assert.Equal("longest_edge", hm["resize.mode"]);
        Assert.Equal(32, hm["resize.longest_edge"]);
    }

    private static string Show(object? value) => value is IEnumerable e and not string ? "[" + string.Join(", ", e.Cast<object>()) + "]" : value?.ToString() ?? "(none)";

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
