using Sharplight.Architectures;
using Sharplight.Llm;
using Sharplight.Import.Gguf;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Gemma 4 E2B / E4B's mmproj layout (issue #1335) on a tiny synthetic <c>gemma4v</c> file: clamp scalars next to every linear
/// (<c>v.blk.N.{attn_q,...,ffn_down}.{input,output}_{min,max}</c>, Gemma 3n's clippable linears, llama.cpp's gemma4v <c>build_mm</c>), no
/// <c>v.std_bias</c> / <c>v.std_scale</c> and a <c>gemma4a</c> audio half, mapped to the conformer's <c>audio.*</c> weights since #1337 (an audio half
/// of another projector type is left out). The real file is compared with llama.cpp in docs/benchmarks.md (#1335) and Gemma4E4bAudioTests (#1337).
/// </summary>
public sealed class Gemma4ClippableLinearTests : IDisposable
{
    private const int Hidden = 32;
    private const int Heads = 2;
    private const int Ffn = 64;
    private const int Out = 24;
    private const int Positions = 96;
    private static readonly string[] s_linears = ["attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "slvision-g4clamp-" + Guid.NewGuid().ToString("N")[..8]);

    public Gemma4ClippableLinearTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, true);
        }
        catch (IOException)
        {
            // Best effort: a leftover temp directory does not fail the test.
        }
    }

    [Fact]
    public void Clamps_are_imported_and_standardization_is_left_out()
    {
        var clamps = Clamps(-1f, 1f, -1f, 1f);
        clamps["mm.input_projection.output_max"] = 1f;
        var src = GgufImporter.Open(Write("clamped", clamps));
        using var _ = new Owned(src);
        var p = VisionParameters.FromMetadata(src.Metadata, src.Architecture + ".vision.")!;
        Assert.Equal("decoder", src.Architecture);
        Assert.False(p.Standardize);
        foreach (var (gguf, canonical) in new[] { ("attn_q", "attention.q"), ("attn_out", "attention.o"), ("ffn_gate", "mlp.gate"), ("ffn_down", "mlp.down") })
        {
            foreach (var bound in new[] { "input_min", "input_max", "output_min", "output_max" })
            {
                Assert.True(src.Weights.ContainsKey($"vision.layers.0.{canonical}.{bound}"), $"{gguf}.{bound}");
            }
        }

        Assert.True(src.Weights.ContainsKey("vision.merger.out.output_max"));
        Assert.DoesNotContain(src.Weights.Keys, k => k.StartsWith("a.", StringComparison.Ordinal) || k.StartsWith("mm.", StringComparison.Ordinal)
            || k.Contains("std_", StringComparison.Ordinal));

        // The gemma4a half (#1337): the conformer's keys and weights, clamp bounds and the depthwise kernel as Conv1d's [C, 1, K] included.
        string a = src.Architecture + ".audio.";
        Assert.Equal(AudioTowerParameters.Gemma4Conformer, src.Metadata[a + "tower"]);
        Assert.Equal((1, 8, 2, 128), ((int)src.Metadata[a + "layer_count"], (int)src.Metadata[a + "hidden_size"], (int)src.Metadata[a + "head_count"], (int)src.Metadata[a + "mel_bins"]));
        Assert.Equal("<|audio|>", src.Metadata[a + "chat.marker"]);
        foreach (var name in new[] { "audio.layers.0.mlp.up.weight", "audio.layers.0.mlp.up.input_max", "audio.layers.0.conv.norm.weight", "audio.layers.0.conv.depthwise_norm.weight", "audio.conv.0.weight", "audio.projector.weight" })
        {
            Assert.True(src.Weights.ContainsKey(name), name);
        }

        Assert.Equal(new Shape(8, 1, 5), src.Weights["audio.layers.0.conv.depthwise.weight"].Shape);
    }

    [Fact]
    public void Audio_half_of_another_projector_is_left_out()
    {
        var src = GgufImporter.Open(Write("other-audio", [], audioProjector: "qwen2a"));
        using var _ = new Owned(src);
        Assert.DoesNotContain(src.Weights.Keys, k => k.StartsWith("audio.", StringComparison.Ordinal) || k.StartsWith("a.", StringComparison.Ordinal));
        Assert.False(src.Metadata.ContainsKey(src.Architecture + ".audio.tower"));
    }

    [Fact]
    public void Clamps_bound_the_linears_of_the_tower()
    {
        var rng = new Random(1335);
        var pixels = new byte[40 * 30 * 3];
        rng.NextBytes(pixels);
        var image = new RgbImage(40, 30, pixels);

        var plain = Encode(Write("plain", []), image);
        // Bounds no value reaches leave the embeddings as they are (up to rounding: the clamps change which ops fuse).
        var loose = Encode(Write("loose", Clamps(-1e30f, 1e30f, -1e30f, 1e30f)), image);
        Assert.Equal(plain.Length, loose.Length);
        Assert.True(plain.Zip(loose).Max(t => MathF.Abs(t.First - t.Second)) < 1e-5f);

        // A bound on the projection's output: every embedding lies within it (the unclamped ones do not).
        var bounded = Encode(Write("bounded", new Dictionary<string, float> { ["mm.input_projection.output_min"] = -0.05f, ["mm.input_projection.output_max"] = 0.05f }), image);
        Assert.Contains(plain, v => MathF.Abs(v) > 0.05f);
        Assert.All(bounded, v => Assert.InRange(v, -0.05f, 0.05f));
        Assert.True(plain.Zip(bounded).Max(t => MathF.Abs(Math.Clamp(t.First, -0.05f, 0.05f) - t.Second)) < 1e-6f);

        // Tight bounds inside the blocks change the embeddings.
        var tight = Encode(Write("tight", Clamps(-0.1f, 0.1f, -0.2f, 0.2f)), image);
        Assert.Equal(plain.Length, tight.Length);
        Assert.True(plain.Zip(tight).Max(t => MathF.Abs(t.First - t.Second)) > 1e-3f);
        Assert.All(tight, v => Assert.True(float.IsFinite(v)));
    }

    private static Dictionary<string, float> Clamps(float inMin, float inMax, float outMin, float outMax)
    {
        var d = new Dictionary<string, float>(StringComparer.Ordinal);
        foreach (var l in s_linears)
        {
            d[$"v.blk.0.{l}.input_min"] = inMin;
            d[$"v.blk.0.{l}.input_max"] = inMax;
            d[$"v.blk.0.{l}.output_min"] = outMin;
            d[$"v.blk.0.{l}.output_max"] = outMax;
        }

        return d;
    }

    private static float[] Encode(string path, RgbImage image)
    {
        var src = GgufImporter.Open(path);
        using var _ = new Owned(src);
        var p = VisionParameters.FromMetadata(src.Metadata, src.Architecture + ".vision.")!;
        var properties = new Dictionary<string, object>(StringComparer.Ordinal);
        p.WriteProperties(properties);
        var def = new ModelDefinition
        {
            Architecture = src.Architecture, Weights = src.Weights, Properties = properties,
            Graphs = new Dictionary<string, Graph.ComputeGraph> { [WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(p, src.Weight) },
        };
        using var vision = VisionEncoder.Create(def, [Env.Cpu()], cancellationToken: TestContext.Current.CancellationToken);
        return vision.EncodeToArray(vision.Preprocess(image));
    }

    /// <summary>A one-block gemma4v mmproj with the same random weights every time, the given clamp scalars and a few tensors of a gemma4a audio half.</summary>
    private string Write(string name, Dictionary<string, float> clamps, string audioProjector = "gemma4a")
    {
        var rng = new Random(1335);
        float[] Rand(int n, float scale, float offset = 0f) => Enumerable.Range(0, n).Select(_ => offset + scale * (float)(rng.NextDouble() * 2 - 1)).ToArray();
        int headDim = Hidden / Heads;
        var w = new GgufWriter()
            .AddMetadata("general.architecture", "clip").AddMetadata("general.type", "mmproj")
            .AddMetadata("clip.has_vision_encoder", true).AddMetadata("clip.has_audio_encoder", true)
            .AddMetadata("clip.vision.projector_type", "gemma4v").AddMetadata("clip.audio.projector_type", audioProjector)
            .AddMetadata("clip.vision.block_count", 1u).AddMetadata("clip.vision.embedding_length", (uint)Hidden)
            .AddMetadata("clip.vision.feed_forward_length", (uint)Ffn).AddMetadata("clip.vision.attention.head_count", (uint)Heads)
            .AddMetadata("clip.vision.attention.layer_norm_epsilon", 1e-6f).AddMetadata("clip.vision.patch_size", 4u)
            .AddMetadata("clip.vision.image_size", 224u).AddMetadata("clip.vision.projection_dim", (uint)Out)
            .AddMetadata("clip.vision.image_mean", new[] { 0f, 0f, 0f }).AddMetadata("clip.vision.image_std", new[] { 1f, 1f, 1f })
            .AddMetadata("clip.audio.embedding_length", 8u).AddMetadata("clip.audio.projection_dim", (uint)Out)
            .AddMetadata("clip.audio.block_count", 1u).AddMetadata("clip.audio.num_mel_bins", 128u).AddMetadata("clip.audio.attention.head_count", 2u)
            .AddTensor("v.patch_embd.weight", DataType.F32, Bytes(Rand(Hidden * 3 * 4 * 4, 0.3f)), [Hidden, 3, 4, 4])
            .AddTensor("v.position_embd.weight", DataType.F32, Bytes(Rand(2 * Positions * Hidden, 0.3f)), [2, Positions, Hidden]);
        const string blk = "v.blk.0.";
        foreach (var norm in new[] { "ln1", "ln2", "attn_post_norm", "ffn_post_norm" })
        {
            w.AddTensor(blk + norm + ".weight", DataType.F32, Bytes(Rand(Hidden, 0.2f, 1f)), [Hidden]);
        }

        w.AddTensor(blk + "attn_q_norm.weight", DataType.F32, Bytes(Rand(headDim, 0.2f, 1f)), [headDim]);
        w.AddTensor(blk + "attn_k_norm.weight", DataType.F32, Bytes(Rand(headDim, 0.2f, 1f)), [headDim]);
        foreach (var l in new[] { "attn_q", "attn_k", "attn_v", "attn_out" })
        {
            w.AddTensor(blk + l + ".weight", DataType.F32, Bytes(Rand(Hidden * Hidden, 0.3f)), [Hidden, Hidden]);
        }

        w.AddTensor(blk + "ffn_gate.weight", DataType.F32, Bytes(Rand(Ffn * Hidden, 0.3f)), [Ffn, Hidden]);
        w.AddTensor(blk + "ffn_up.weight", DataType.F32, Bytes(Rand(Ffn * Hidden, 0.3f)), [Ffn, Hidden]);
        w.AddTensor(blk + "ffn_down.weight", DataType.F32, Bytes(Rand(Hidden * Ffn, 0.3f)), [Hidden, Ffn]);
        w.AddTensor("mm.input_projection.weight", DataType.F32, Bytes(Rand(Out * Hidden, 0.5f)), [Out, Hidden]);
        // The gemma4a conformer's tensors (a few of its 751), clamps included; the convolution module's two norms swapped as llama.cpp's converter writes them.
        w.AddTensor("a.blk.0.ffn_up.weight", DataType.F32, Bytes(Rand(16 * 8, 0.1f)), [16, 8]);
        w.AddTensor("a.blk.0.ffn_up.input_max", DataType.F32, Bytes([1f]), [1]);
        w.AddTensor("a.blk.0.conv_norm.weight", DataType.F32, Bytes(Rand(8, 0.1f, 1f)), [8]);
        w.AddTensor("a.blk.0.norm_conv.weight", DataType.F32, Bytes(Rand(8, 0.1f, 1f)), [8]);
        w.AddTensor("a.blk.0.conv_dw.weight", DataType.F32, Bytes(Rand(8 * 5, 0.1f)), [8, 5]);
        w.AddTensor("a.conv1d.0.weight", DataType.F32, Bytes(Rand(8 * 9, 0.1f)), [8, 1, 3, 3]);
        w.AddTensor("mm.a.input_projection.weight", DataType.F32, Bytes(Rand(Out * 8, 0.1f)), [Out, 8]);
        foreach (var (tensor, value) in clamps.OrderBy(c => c.Key, StringComparer.Ordinal))
        {
            w.AddTensor(tensor, DataType.F32, Bytes([value]), [1]);
        }

        string path = Path.Combine(_dir, $"mmproj-{name}.gguf");
        w.Write(path);
        return path;
    }

    private sealed class Owned(ModelSource source) : IDisposable
    {
        public void Dispose()
        {
            foreach (var owned in source.OwnedResources)
            {
                owned.Dispose();
            }
        }
    }

    private static byte[] Bytes(float[] d)
    {
        var b = new byte[d.Length * 4];
        Buffer.BlockCopy(d, 0, b, 0, b.Length);
        return b;
    }
}
