using Sharplight.Architectures;
using Sharplight.Llm;
using Sharplight.Import.Gguf;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vision.Tests;

/// <summary>
/// A tiny synthetic <c>gemma4uv</c> mmproj (Gemma 4 unified, issue #867: no transformer blocks; patch_size 2 times the pooling kernel 3 = 6-pixel
/// patches) through the importer, the tower graph and the CPU, against a float64 port of llama.cpp's clip_graph_gemma4uv on the tower's own patch
/// rows: LayerNorm (eps 1e-5) → patch embedding with bias → LayerNorm → x / y position tables → LayerNorm → weightless RMS norm (the file's eps) →
/// input projection. The audio projector of the file is ignored. The real file is checked in <see cref="Gemma4UnifiedVisionTests"/>.
/// </summary>
public sealed class Gemma4UnifiedTowerTests : IDisposable
{
    private const int Hidden = 8;
    private const int Out = 12;
    private const int Positions = 24;
    private const int PatchDim = 3 * 6 * 6;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "slvision-g4u-" + Guid.NewGuid().ToString("N")[..8]);

    public Gemma4UnifiedTowerTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, true);
        }
        catch (IOException)
        {
        }
    }

    [Fact]
    public void Tiny_gemma4uv_tower_matches_the_reference()
    {
        var rng = new Random(867);
        float[] Rand(int n, float scale, float offset = 0f) => Enumerable.Range(0, n).Select(_ => offset + scale * (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var norm1W = Rand(PatchDim, 0.3f, 1f);
        var norm1B = Rand(PatchDim, 0.1f);
        var embed = Rand(Hidden * PatchDim, 0.2f);   // [Hidden, PatchDim]
        var embedB = Rand(Hidden, 0.1f);
        var norm2W = Rand(Hidden, 0.3f, 1f);
        var norm2B = Rand(Hidden, 0.1f);
        var table = Rand(2 * Positions * Hidden, 0.5f);   // [2, Positions, Hidden]: x then y
        var norm3W = Rand(Hidden, 0.3f, 1f);
        var norm3B = Rand(Hidden, 0.1f);
        var proj = Rand(Out * Hidden, 0.4f);   // [Out, Hidden]
        string path = Path.Combine(_dir, "mmproj-gemma4uv.gguf");
        new GgufWriter()
            .AddMetadata("general.architecture", "clip").AddMetadata("general.type", "mmproj")
            .AddMetadata("clip.has_vision_encoder", true).AddMetadata("clip.has_audio_encoder", true)
            .AddMetadata("clip.vision.projector_type", "gemma4uv").AddMetadata("clip.audio.projector_type", "gemma4ua")
            .AddMetadata("clip.vision.block_count", 0u).AddMetadata("clip.vision.embedding_length", (uint)Hidden)
            .AddMetadata("clip.vision.feed_forward_length", 0u).AddMetadata("clip.vision.attention.head_count", 0u)
            .AddMetadata("clip.vision.attention.layer_norm_epsilon", 1e-6f).AddMetadata("clip.vision.patch_size", 2u)
            .AddMetadata("clip.vision.image_size", 224u).AddMetadata("clip.vision.projection_dim", (uint)Out)
            .AddMetadata("clip.vision.image_mean", new[] { 0f, 0f, 0f }).AddMetadata("clip.vision.image_std", new[] { 1f, 1f, 1f })
            .AddMetadata("clip.audio.embedding_length", 4u).AddMetadata("clip.audio.projection_dim", (uint)Out)
            .AddTensor("v.patch_embd.weight", DataType.F32, Bytes(embed), [Hidden, PatchDim])
            .AddTensor("v.patch_embd.bias", DataType.F32, Bytes(embedB), [Hidden])
            .AddTensor("v.patch_norm.1.weight", DataType.F32, Bytes(norm1W), [PatchDim])
            .AddTensor("v.patch_norm.1.bias", DataType.F32, Bytes(norm1B), [PatchDim])
            .AddTensor("v.patch_norm.2.weight", DataType.F32, Bytes(norm2W), [Hidden])
            .AddTensor("v.patch_norm.2.bias", DataType.F32, Bytes(norm2B), [Hidden])
            .AddTensor("v.position_embd.weight", DataType.F32, Bytes(table), [2, Positions, Hidden])
            .AddTensor("v.patch_norm.3.weight", DataType.F32, Bytes(norm3W), [Hidden])
            .AddTensor("v.patch_norm.3.bias", DataType.F32, Bytes(norm3B), [Hidden])
            .AddTensor("mm.input_projection.weight", DataType.F32, Bytes(proj), [Out, Hidden])
            .AddTensor("mm.a.input_projection.weight", DataType.F32, Bytes(Rand(Out * 4, 0.4f)), [Out, 4])
            .Write(path);

        var src = GgufImporter.Open(path);
        try
        {
            var p = VisionParameters.FromMetadata(src.Metadata, src.Architecture + ".vision.")!;
            Assert.Equal("decoder", src.Architecture);
            Assert.Equal((6, 1, 0, PatchDim), (p.PatchSize, p.SpatialMergeSize, p.LayerCount, p.PatchDim));
            Assert.Equal(VisionParameters.FitBudgetResize, p.ResizeMode);
            Assert.Equal(280L * 36, p.MaxPixels);
            Assert.Equal(VisionParameters.SlidingBidirectionalImageAttention, p.ImageAttention);
            Assert.Equal(("<|image|>", "<|image>", "<image|>"), (p.ImageToken, p.ImageBeginToken, p.ImageEndToken));
            Assert.DoesNotContain(src.Weights.Keys, k => k.Contains("unused", StringComparison.Ordinal) || k.StartsWith("mm.", StringComparison.Ordinal));

            var properties = new Dictionary<string, object>(StringComparer.Ordinal);
            p.WriteProperties(properties);
            var def = new ModelDefinition
            {
                Architecture = src.Architecture, Weights = src.Weights, Properties = properties,
                Graphs = new Dictionary<string, Graph.ComputeGraph> { [WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(p, src.Weight) },
            };
            using var vision = VisionEncoder.Create(def, [Env.Cpu()], cancellationToken: TestContext.Current.CancellationToken);
            var pixels = new byte[40 * 25 * 3];
            for (int i = 0; i < pixels.Length; i++)
            {
                pixels[i] = (byte)rng.Next(256);
            }

            var pre = vision.Preprocess(new RgbImage(40, 25, pixels));
            Assert.True(pre.GridWidth <= Positions && pre.GridHeight <= Positions && pre.TokenCount == pre.GridWidth * pre.GridHeight);
            Assert.True(pre.TokenCount is > 200 and <= 280, $"{pre.GridWidth}x{pre.GridHeight}");
            var actual = vision.EncodeToArray(pre);

            var expected = new float[pre.TokenCount * Out];
            for (int t = 0; t < pre.TokenCount; t++)
            {
                var x = LayerNorm(pre.Patches.AsSpan(t * PatchDim, PatchDim).ToArray().Select(v => (double)v).ToArray(), norm1W, norm1B);
                var h = new double[Hidden];
                for (int o = 0; o < Hidden; o++)
                {
                    h[o] = embedB[o];
                    for (int i = 0; i < PatchDim; i++)
                    {
                        h[o] += embed[o * PatchDim + i] * x[i];
                    }
                }

                h = LayerNorm(h, norm2W, norm2B);
                int col = t % pre.GridWidth;
                int row = t / pre.GridWidth;
                for (int o = 0; o < Hidden; o++)
                {
                    h[o] += table[col * Hidden + o] + table[(Positions + row) * Hidden + o];
                }

                h = LayerNorm(h, norm3W, norm3B);
                double ms = h.Sum(v => v * v) / Hidden;
                for (int o = 0; o < Out; o++)
                {
                    double y = 0;
                    for (int i = 0; i < Hidden; i++)
                    {
                        y += proj[o * Hidden + i] * h[i] / Math.Sqrt(ms + 1e-6);
                    }

                    expected[t * Out + o] = (float)y;
                }
            }

            var (maxAbs, _, rms) = Env.Compare(actual, expected);
            Assert.True(rms < 1e-5, $"relative rms {rms}, max |diff| {maxAbs}");
        }
        finally
        {
            foreach (var owned in src.OwnedResources)
            {
                owned.Dispose();
            }
        }
    }

    private static double[] LayerNorm(double[] x, float[] w, float[] b)
    {
        double mean = x.Average();
        double variance = x.Sum(v => (v - mean) * (v - mean)) / x.Length;
        return x.Select((v, i) => (v - mean) / Math.Sqrt(variance + 1e-5) * w[i] + b[i]).ToArray();
    }

    private static byte[] Bytes(float[] v)
    {
        var b = new byte[v.Length * 4];
        Buffer.BlockCopy(v, 0, b, 0, b.Length);
        return b;
    }
}
