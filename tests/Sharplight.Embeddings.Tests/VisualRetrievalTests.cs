using Sharplight.Imaging;
using Sharplight.Llm.Embeddings;
using Sharplight.Vision;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Visual late interaction (ColPali, ColQwen2) against transformers (Fixtures/visual-*.json from
/// Fixtures/make_visual_retrieval_reference.py, CPU f32): identical token ids of queries and pages, per-vector cosine, MaxSim scores of every
/// query against every page. Skipped when a model is missing.
/// </summary>
/// <remarks>
/// Two effects bound the page rows (blank patches have almost no signal of their own): ColPali's bicubic resize differs from torchvision's by one
/// level in a few hundred pixels (min cosine 0.995; 0.99999 on the page that needs no resize), and the default F16 products of the GPUs move single
/// rows (min cosine 0.25 on ColQwen2; torch in bf16 moves 120 of 649 rows of that page below 0.99). With F32 products the GPUs match like the CPU.
/// </remarks>
public class VisualRetrievalTests
{
    private const string ColPali = "colpali-v1.3-hf";
    private const string ColQwen2 = "colqwen2-v1.0-hf";

    public static TheoryData<string, string, string> Models => new()
    {
        { ColPali, "hf", "cpu" }, { ColPali, "hf", "vulkan" }, { ColPali, "hf", "vulkan-f32" }, { ColPali, "slm", "vulkan" },
        { ColQwen2, "hf", "cpu" }, { ColQwen2, "hf", "vulkan" }, { ColQwen2, "hf", "vulkan-f32" }, { ColQwen2, "slm", "vulkan" },
    };

    private static ImageInput Page(int index)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", $"visual-page-{index}.png");
        return PngCodec.Read(path);
    }

    [Theory, MemberData(nameof(Models))]
    public async Task PagesAndQueriesMatchTheReference(string model, string format, string device)
    {
        Env.Init();
        string path = Env.Hf(model);
        Env.RequireModel(path);
        var slot = Env.Device(device == "cpu" ? "cpu" : "vulkan");
        var reference = Env.Reference("visual-" + model);
        var ct = TestContext.Current.CancellationToken;
        string? package = null;
        try
        {
            if (format == "slm")
            {
                package = Path.Combine(Path.GetTempPath(), $"sharplight-visual-{model}-{Guid.NewGuid():N}.slm");
                TestHost.Converter.Convert(path, package);
                path = package;
            }

            var (loaded, client) = TestHost.Load<IMultiVectorEmbedder>(path, slot, maxBatchTokens: 2400, strictProducts: device == "vulkan-f32");
            using var modelScope = loaded;
            using var clientScope = client;
            var m = Assert.IsAssignableFrom<IVisualDocumentEmbedder>(client);
            Assert.DoesNotContain(Sharplight.Models.WellKnown.DecodeGraph, loaded.Definition.Graphs.Keys);
            var queries = reference.GetProperty("queries").EnumerateArray().Select(t => t.GetString()!).ToList();
            var q = await m.EmbedQueriesAsync(queries, cancellationToken: ct);
            var p = await m.EmbedImagesAsync([Page(0), Page(1), Page(2), Page(3)], ct);

            var (queryCos, _, _) = Compare(q.Embeddings, reference.GetProperty("query_tokens"), reference.GetProperty("query_vectors"), 1, "query");
            var (pageCos, meanCos, unresizedCos) = Compare(p.Embeddings, reference.GetProperty("page_tokens"), reference.GetProperty("page_vectors"),
                reference.GetProperty("row_step").GetInt32(), "page");
            var scores = reference.GetProperty("scores").EnumerateArray().Select(Env.Floats).ToList();
            double maxScoreError = 0;
            for (int i = 0; i < queries.Count; i++)
            {
                var actual = p.Embeddings.Select(e => LateInteraction.MaxSim(q.Embeddings[i], e)).ToArray();
                maxScoreError = Math.Max(maxScoreError, actual.Zip(scores[i], (a, b) => Math.Abs((double)a - b)).Max());
                Assert.Equal(i, Array.IndexOf(actual, actual.Max()));   // page i answers query i
            }

            // Passes of one page and of several pages give the same vectors.
            var alone = await m.EmbedImagesAsync([Page(1)], ct);
            double aloneCos = Enumerable.Range(0, alone.Embeddings[0].Count).Min(t => Env.Cosine(alone.Embeddings[0].Vector(t), p.Embeddings[1].Vector(t)));

            string summary = $"minCos query={queryCos:F6} page={pageCos:F6} unresized={unresizedCos:F6} meanCos page={meanCos:F6} alone={aloneCos:F6} maxScoreErr={maxScoreError:F5}";
            Env.Summary[$"visual {model} {format} {device}"] = summary;
            TestContext.Current.TestOutputHelper?.WriteLine(summary);
            bool half = device == "vulkan";
            Assert.True(queryCos > 0.999, $"query min cosine {queryCos:F6}");
            Assert.True(meanCos > (half ? 0.98 : 0.999), $"page mean cosine {meanCos:F6}");
            Assert.True(maxScoreError < (half ? 0.1 : 0.01), $"max MaxSim error {maxScoreError:F5}");
            if (!half)
            {
                Assert.True(pageCos > 0.99, $"page min cosine {pageCos:F6}");
                Assert.True(unresizedCos > 0.999, $"page without resize: min cosine {unresizedCos:F6}");
                Assert.True(aloneCos > 0.999, $"one page alone: min cosine {aloneCos:F6}");
            }
        }
        finally
        {
            if (package is not null && File.Exists(package))
            {
                File.Delete(package);
            }
        }
    }

    // Minimum and mean cosine of all compared rows, and the minimum of the last item's rows (the page that needs no resize).
    private static (double Min, double Mean, double LastMin) Compare(IReadOnlyList<MultiVectorEmbedding> actual, System.Text.Json.JsonElement tokens,
        System.Text.Json.JsonElement vectors, int step, string what)
    {
        var refTokens = tokens.EnumerateArray().Select(Env.Ints).ToList();
        var refVectors = vectors.EnumerateArray().Select(e => e.EnumerateArray().Select(Env.Floats).ToList()).ToList();
        Assert.Equal(refTokens.Count, actual.Count);
        var cosines = new List<double>();
        double lastMin = 1;
        for (int i = 0; i < actual.Count; i++)
        {
            Assert.True(actual[i].TokenIds.SequenceEqual(refTokens[i]), $"{what} {i}: tokens [{string.Join(",", actual[i].TokenIds)}] vs [{string.Join(",", refTokens[i])}]");
            Assert.Equal(refTokens[i].Length, actual[i].Count);
            var item = refVectors[i].Select((v, k) => Env.Cosine(actual[i].Vector(k * step), v)).ToList();
            cosines.AddRange(item);
            lastMin = item.Min();
        }

        return (cosines.Min(), cosines.Average(), lastMin);
    }
}
