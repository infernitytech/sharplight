using Sharplight.Architectures;
using Sharplight.Imaging;
using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Models;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The Llama 4 Scout vision tower (ggml-org's <c>mmproj-Llama-4-Scout-17B-16E-Instruct-f16.gguf</c>, 34 layers) against transformers' Llama4VisionModel
/// and projector in float32 on the mmproj's own weights (llama4_reference.py; reference-moon-*.json next to the mmproj in
/// <c>~/models/gguf/Llama-4-Scout-17B-16E-Instruct/</c>, docs/model-support.md section 7), the real images through Llama4ImageProcessor's tiling.
/// moon-336x336.png is one tile that needs no resize, so both sides see the same pixels and the embeddings are compared as a whole.
/// moon-644x476.png is a 2×2 canvas (black padding) plus the global view (5 × 144 rows): the tiles' pixels are identical, the global view's resize
/// differs from torchvision's by one 8-bit step at a few pixels, and the tower amplifies such differences in a few rows (a padding row of the last
/// tile moves by 1 % between transformers' own float32 and float64 runs; fed the engine's pixels, transformers matches the engine to a median of
/// 7e-6 per row), so that case checks the median row (2e-3). The untiled case checks the median row (2e-3) and the relative rms of the whole,
/// 2e-3 on the CPU (measured 5e-5) and 2e-2 on a GPU, whose float16 matmuls accumulate over the 34 layers. The GPU's rms is dominated by its few
/// amplified rows and moves with any change of the f32 summation order: Vulkan on the RTX PRO 6000 went 7.0e-3 -> 1.03e-2 (median row 7.4e-4 ->
/// 8.4e-4, worst row 7.0e-2 -> 9.3e-2) when #791 split K deeper for batches ending in a part-filled 128-row tile (577 rows = 4 tiles + 65; #1681),
/// CUDA on the RTX 5090 measures 7.95e-3 (median 7.1e-4). Only the tower is built, straight from the mmproj source (the release's text GGUF is ~65 GB).
/// </summary>
public class Llama4VisionTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string Dir = Path.Combine(Home, "models/gguf/Llama-4-Scout-17B-16E-Instruct");

    [Theory]
    [InlineData("336x336", false)]
    [InlineData("336x336", true)]
    [InlineData("644x476", false)]
    [InlineData("644x476", true)]
    public void Scout_tower_matches_transformers_on_the_mmproj_weights(string size, bool gpu)
    {
        string mmproj = Path.Combine(Dir, "mmproj-Llama-4-Scout-17B-16E-Instruct-f16.gguf");
        string png = Path.Combine(Dir, $"moon-{size}.png");
        string refPath = Path.Combine(Dir, $"reference-moon-{size}.json");
        Assert.SkipUnless(File.Exists(mmproj) && File.Exists(png) && File.Exists(refPath), $"Llama 4 Scout mmproj, moon-{size}.png or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        var src = GgufImporter.Open(mmproj);
        try
        {
            var p = VisionParameters.FromMetadata(src.Metadata, src.Architecture + ".vision.")!;
            var properties = new Dictionary<string, object>(StringComparer.Ordinal);
            p.WriteProperties(properties);
            var def = new ModelDefinition
            {
                Architecture = src.Architecture, Weights = src.Weights, Properties = properties,
                Graphs = new Dictionary<string, Graph.ComputeGraph> { [WellKnown.VisionEncodeGraph] = VisionTowerGraph.Build(p, src.Weight) },
            };
            using var vision = VisionEncoder.Create(def, [slot!], cancellationToken: TestContext.Current.CancellationToken);
            Check(vision, png, refPath, $"{size} ({(gpu ? "Vulkan" : "CPU")})", gpu ? 2e-2 : 2e-3);
        }
        finally
        {
            foreach (var owned in src.OwnedResources)
            {
                owned.Dispose();
            }
        }
    }

    private static void Check(VisionEncoder vision, string png, string refPath, string label, double tolerance)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(refPath));
        var r = doc.RootElement;
        var image = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal(r.GetProperty("tile_columns").GetInt32(), image.TileColumns);
        Assert.Equal(r.GetProperty("tile_rows").GetInt32(), image.TileRows);
        Assert.Equal(r.GetProperty("image_tokens").GetInt32(), image.TokenCount);
        var embeddings = vision.EncodeToArray(image);
        var expected = r.GetProperty("embeddings").EnumerateArray().Select(e => e.GetSingle()).ToArray();
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        int width = vision.Parameters.OutHiddenSize;
        var rows = Enumerable.Range(0, image.TokenCount).Select(t =>
        {
            double d = 0;
            double e = 0;
            for (int i = t * width; i < (t + 1) * width; i++)
            {
                d += (embeddings[i] - expected[i]) * (double)(embeddings[i] - expected[i]);
                e += expected[i] * (double)expected[i];
            }

            return Math.Sqrt(d / e);
        }).Order().ToArray();
        double median = rows[rows.Length / 2];
        Console.Error.WriteLine($"Llama 4 Scout tower {label}: embeddings max |diff| {maxAbs:E2}, relative rms {rms:E2}, median row {median:E2}, worst row {rows[^1]:E2}");
        Assert.True(median < 2e-3, $"median row relative rms {median}");
        if (image.TileColumns == 0)
        {
            Assert.True(rms < tolerance, $"embeddings relative rms {rms}");
        }
    }
}
