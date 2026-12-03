using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Visual late interaction (ColPali, ColQwen2, ColQwen2.5, ColModernVBERT, ColQwen3 with its DeepStack tower, the qwen3_vl-typed
/// ColQwen3 retrievers) against transformers / sentence-transformers (Fixtures/visual-*.json from
/// Fixtures/make_visual_retrieval_reference.py, CPU f32): identical token ids of queries and pages, per-vector cosine, MaxSim scores of every
/// query against every page. Skipped when a model is missing.
/// </summary>
/// <remarks>
/// Two effects bound the page rows (blank patches have almost no signal of their own): ColPali's bicubic resize differs from torchvision's by one
/// level in a few hundred pixels (min cosine 0.995; 0.99999 on the page that needs no resize), and the default F16 products of the GPUs move single
/// rows (min cosine 0.25 on ColQwen2; torch in bf16 moves 120 of 649 rows of that page below 0.99). With F32 products the GPUs match like the CPU.
/// ColQwen2.5 has one row of the first page that hinges on the resampler: transformers itself moves it to cosine 0.49 when given the page
/// pre-resized by PIL's bicubic filter instead of resizing it (torchvision), so F32 runs allow that one row below 0.99 and bound the mean of the rest.
/// </remarks>
public class VisualRetrievalTests
{
    private const string ColPali = "colpali-v1.3-hf";
    private const string ColQwen2 = "colqwen2-v1.0-hf";
    private const string ColQwen25 = "colqwen2.5-v0.2-hf";
    private const string ColModernVBert = "colmodernvbert-hf";
    // TomoroAI's remote-code colqwen3 (Qwen3-VL-4B: DeepStack blocks added after the first three decoder layers).
    private const string ColQwen3 = "tomoro-colqwen3-embed-4b";
    // qwen3_vl-typed retrievers (#571): colpali-engine's ColQwen3 and two sentence-transformers MultiVectorEncoders (prompts from their chat templates).
    private const string ColQwen3Engine = "colqwen3-v0.2";
    private const string SauerkrautColQwen3 = "SauerkrautLM-ColQwen3-2b-v0.1";
    private const string ColQwen3VlEmbedding = "ColQwen3-VL-Embedding-2B-vdr";
    // The release (sentence-transformers layout); colmodernvbert-hf is the same weights in transformers' layout and has the references.
    private const string ColModernVBertMerged = "colmodernvbert-merged";

    // Compared page rows that may fall below 0.99 with F32 products: the rows that hinge on the resampler (see the remarks).
    private static int ResamplerRows(string model) => model == ColQwen25 ? 1 : 0;

    public static TheoryData<string, string, string> Models => new()
    {
        { ColPali, "hf", "cpu" }, { ColPali, "hf", "vulkan" }, { ColPali, "hf", "vulkan-f32" }, { ColPali, "slm", "vulkan" },
        { ColQwen2, "hf", "cpu" }, { ColQwen2, "hf", "vulkan" }, { ColQwen2, "hf", "vulkan-f32" }, { ColQwen2, "slm", "vulkan" },
        { ColQwen25, "hf", "cpu" }, { ColQwen25, "hf", "vulkan" }, { ColQwen25, "hf", "vulkan-f32" }, { ColQwen25, "slm", "vulkan" },
        { ColModernVBert, "hf", "cpu" }, { ColModernVBertMerged, "hf", "cpu" }, { ColModernVBertMerged, "slm", "cpu" },
        { ColModernVBertMerged, "hf", "vulkan" }, { ColModernVBertMerged, "hf", "vulkan-f32" }, { ColModernVBertMerged, "slm", "vulkan" },
        { ColQwen3, "hf", "cpu" }, { ColQwen3, "hf", "vulkan" }, { ColQwen3, "hf", "vulkan-f32" }, { ColQwen3, "slm", "vulkan" },
        { ColQwen3Engine, "hf", "cpu" }, { ColQwen3Engine, "hf", "vulkan" }, { ColQwen3Engine, "hf", "vulkan-f32" }, { ColQwen3Engine, "slm", "vulkan" },
        { SauerkrautColQwen3, "hf", "cpu" }, { SauerkrautColQwen3, "hf", "vulkan" }, { SauerkrautColQwen3, "hf", "vulkan-f32" }, { SauerkrautColQwen3, "slm", "vulkan" },
        { ColQwen3VlEmbedding, "hf", "cpu" }, { ColQwen3VlEmbedding, "hf", "vulkan" }, { ColQwen3VlEmbedding, "hf", "vulkan-f32" }, { ColQwen3VlEmbedding, "slm", "vulkan" },
    };

    private static RgbImage Page(int index)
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
        var reference = Env.Reference("visual-" + (model == ColModernVBertMerged ? ColModernVBert : model));
        var ct = TestContext.Current.CancellationToken;
        string? package = null;
        try
        {
            if (format == "slm")
            {
                package = Path.Combine(Path.GetTempPath(), $"sharplight-visual-{model}-{Guid.NewGuid():N}.slm");
                TestHost.Packages.Convert(path, package, cancellationToken: TestContext.Current.CancellationToken);
                path = package;
            }

            var (loaded, client) = TestHost.Load<IMultiVectorEmbedder>(path, slot, maxBatchTokens: 2400, strictProducts: device == "vulkan-f32");
            using var modelScope = loaded;
            using var clientScope = client;
            var m = Assert.IsAssignableFrom<IVisualDocumentEmbedder>(client);
            Assert.DoesNotContain(Sharplight.Models.WellKnown.DecodeGraph, loaded.Definition.Graphs.Keys);
            var queries = reference.GetProperty("queries").EnumerateArray().Select(t => t.GetString()!).ToList();
            var q = await m.EmbedAsync(queries, new MultiVectorEmbeddingOptions { InputType = EmbeddingInputType.Query }, ct);
            var p = await m.EmbedImagesAsync([Page(0), Page(1), Page(2), Page(3)], ct);

            var (queryCos, _, _, _) = Compare(q.Embeddings, reference.GetProperty("query_tokens"), reference.GetProperty("query_vectors"), 1, "query");
            var (pageCos, meanCos, pageMins, pageRows) = Compare(p.Embeddings, reference.GetProperty("page_tokens"), reference.GetProperty("page_vectors"),
                reference.GetProperty("row_step").GetInt32(), "page");
            if (reference.TryGetProperty("document_tokens", out var documentTokens))
            {
                // Text documents that are not encoded like queries.
                var d = await m.EmbedAsync(queries, cancellationToken: ct);
                var (documentCos, _, _, _) = Compare(d.Embeddings, documentTokens, reference.GetProperty("document_vectors"), 1, "document");
                Assert.True(documentCos > 0.999, $"text document min cosine {documentCos:F6}");
            }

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

            double unresizedCos = pageMins[^1];
            var outliers = pageRows.Where(c => c < 0.99).ToList();
            double restMean = pageRows.Where(c => c >= 0.99).DefaultIfEmpty(0).Average();
            string summary = $"minCos query={queryCos:F6} page={pageCos:F6} ({string.Join(" ", pageMins.Select(c => c.ToString("F4")))}) unresized={unresizedCos:F6} meanCos page={meanCos:F6} (without rows < 0.99: {restMean:F6}, {outliers.Count} rows) alone={aloneCos:F6} maxScoreErr={maxScoreError:F5}";
            Env.Summary[$"visual {model} {format} {device}"] = summary;
            TestContext.Current.TestOutputHelper?.WriteLine(summary);
            bool half = device == "vulkan";
            Assert.True(queryCos > 0.999, $"query min cosine {queryCos:F6}");
            Assert.True(half ? meanCos > 0.98 : restMean > 0.999, $"page mean cosine {meanCos:F6} ({restMean:F6} without the rows below 0.99)");
            Assert.True(maxScoreError < (half ? 0.1 : 0.01), $"max MaxSim error {maxScoreError:F5}");
            if (!half)
            {
                Assert.True(outliers.Count <= ResamplerRows(model), $"page min cosine {pageCos:F6}: {outliers.Count} rows below 0.99");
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

    // Minimum and mean cosine of all compared rows, the minimum of each item's rows (the last page needs no resize) and every row's cosine.
    private static (double Min, double Mean, double[] ItemMin, List<double> All) Compare(IReadOnlyList<MultiVectorEmbedding> actual, System.Text.Json.JsonElement tokens,
        System.Text.Json.JsonElement vectors, int step, string what)
    {
        var refTokens = tokens.EnumerateArray().Select(Env.Ints).ToList();
        var refVectors = vectors.EnumerateArray().Select(e => e.EnumerateArray().Select(Env.Floats).ToList()).ToList();
        Assert.Equal(refTokens.Count, actual.Count);
        var cosines = new List<double>();
        var itemMin = new double[actual.Count];
        for (int i = 0; i < actual.Count; i++)
        {
            Assert.True(actual[i].TokenIds.SequenceEqual(refTokens[i]), $"{what} {i}: tokens [{string.Join(",", actual[i].TokenIds)}] vs [{string.Join(",", refTokens[i])}]");
            Assert.Equal(refTokens[i].Length, actual[i].Count);
            var item = refVectors[i].Select((v, k) => Env.Cosine(actual[i].Vector(k * step), v)).ToList();
            cosines.AddRange(item);
            itemMin[i] = item.Min();
        }

        return (cosines.Min(), cosines.Average(), itemMin, cosines);
    }
}
