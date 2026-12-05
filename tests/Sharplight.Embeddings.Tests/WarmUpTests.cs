using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Classification;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Embedders, rerankers, classifiers and visual document embedders (#1522: the image path) prepared at load (#1468, <see cref="TaskLoadOptions.WarmUp"/>): <see cref="TaskClientProvider.CreateAsync{TClient}"/>
/// runs one tiny input through the client, so the first request compiles nothing (the model's <see cref="TaskModel.LoadStatistics"/> stay as
/// the preparation left them). Loads its own models (not <see cref="LoadedModels"/>): the test is about a fresh client.
/// </summary>
public sealed class WarmUpTests
{
    /// <summary>The model kinds, their checkpoints and devices.</summary>
    public static TheoryData<string, string, string> Cases() => new()
    {
        { "embed", "bge-small-en-v1.5", "cpu" },
        { "embed", "bge-small-en-v1.5", "vulkan" },
        { "rerank", "bge-reranker-base", "cpu" },
        { "rerank", "bge-reranker-base", "vulkan" },
        { "sparse", "splade-cocondenser-ensembledistil", "cpu" },
        { "multivector", "answerai-colbert-small-v1", "cpu" },
        { "classify", "roberta-base-go_emotions", "cpu" },
        { "classify", "roberta-base-go_emotions", "vulkan" },
        { "visual", "colmodernvbert-merged", "cpu" },
        { "visual", "colmodernvbert-merged", "vulkan" },
        { "visual", "colqwen2-v1.0-hf", "vulkan" },
    };

    /// <summary>The first request after a prepared load adds no compile work to the model's load statistics.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task FirstRequestCompilesNothing(string kind, string name, string device)
    {
        string path = Env.Hf(name);
        Env.RequireModel(path);
        var options = new TaskLoadOptions { ModelPath = path, Devices = [Env.Device(device)] };
        EncoderLoadDefaults.Apply(options);
        if (kind == "visual")
        {
            // A whole page per batch, as VisualRetrievalTests.
            options.MaxBatchTokens = 2400;
        }

        using var model = await TaskModel.LoadAsync(TestHost.Loader, options, TestContext.Current.CancellationToken);
        var provider = TestHost.Services.GetRequiredService<TaskClientProvider>();
        var ct = TestContext.Current.CancellationToken;
        string[] texts = ["What is the capital of France?", "Paris is the capital and largest city of France, on the Seine."];
        var stopwatch = Stopwatch.StartNew();
        (ITaskClient client, Func<Task> request) = kind switch
        {
            "embed" => Wrap(await provider.CreateAsync<ITextEmbedder>(model, ct), c => c.EmbedAsync(texts, null, ct)),
            "rerank" => Wrap(await provider.CreateAsync<ITextReranker>(model, ct), c => c.RerankAsync(texts[0], [texts[1], "Berlin is in Germany."], null, ct)),
            "sparse" => Wrap(await provider.CreateAsync<ISparseEmbedder>(model, ct), c => c.EmbedAsync(texts, null, ct)),
            "multivector" => Wrap(await provider.CreateAsync<IMultiVectorEmbedder>(model, ct), c => c.EmbedAsync(texts, null, ct)),
            "classify" => Wrap(await provider.CreateAsync<ITextClassifier>(model, ct), c => c.ClassifyAsync(texts, null, ct)),
            // The image path (#1522): the vision encoder is compiled and run by the preparation, not by the first page.
            "visual" => Wrap((IVisualDocumentEmbedder)await provider.CreateAsync<IMultiVectorEmbedder>(model, ct), async c =>
            {
                using var page = await c.EmbedImagesAsync([Sharplight.Imaging.PngCodec.Read(Path.Combine(AppContext.BaseDirectory, "Fixtures", "visual-page-0.png"))], ct);
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
        using var owned = client;
        var prepareTime = stopwatch.Elapsed;
        var prepared = model.LoadStatistics;
        stopwatch.Restart();
        await request();
        var firstTime = stopwatch.Elapsed;
        var after = model.LoadStatistics;
        stopwatch.Restart();
        await request();
        var warmTime = stopwatch.Elapsed;

        TestContext.Current.TestOutputHelper?.WriteLine(
            $"{kind} {name} {device}: create + prepare {prepareTime.TotalMilliseconds:F0} ms, first request {firstTime.TotalMilliseconds:F1} ms, warm {warmTime.TotalMilliseconds:F1} ms; prepared {prepared}");
        Assert.Equal(prepared.Code, after.Code);
        Assert.Equal(prepared.TimeOf(LoadStage.Compiling), after.TimeOf(LoadStage.Compiling));
        Assert.Equal(prepared.TimeOf(LoadStage.DeviceCompiling), after.TimeOf(LoadStage.DeviceCompiling));
    }

    private static (ITaskClient Client, Func<Task> Request) Wrap<TClient>(TClient client, Func<TClient, Task> request)
        where TClient : ITaskClient
        => (client, () => request(client));
}
