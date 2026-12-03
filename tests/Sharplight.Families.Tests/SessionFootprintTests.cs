using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// The footprint of a single-sequence session (<see cref="LlmModel.EstimateSessionFootprint"/>, what <see cref="M:Sharplight.Llm.LlmModel.EstimateFootprint(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Boolean,System.Nullable{System.Int32},System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/>
/// gives for one slot) on the tiny random Gemma 4 GGUF (<c>gguf/tiny-random-gemma4-vl-f32.gguf</c>, artifact
/// <c>models/tiny-gemma4-vl-assets-issue-104.tar.gz</c>: 8-key windows on every other layer, a 262,144-token vocabulary): the window layers'
/// caches are the session's rings, the activation bound counts one logits row (the session binds R = 1) instead of a prompt batch's, and a
/// session compiled on the CPU holds no more than the estimate.
/// </summary>
public class SessionFootprintTests
{
    private const int Context = 1024;
    private const int Batch = 64;

    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    [Fact]
    public void OneSlotEstimate_IsTheSessionsFootprint()
    {
        string path = Path.Combine(Models, "gguf/tiny-random-gemma4-vl-f32.gguf");
        Assert.SkipUnless(File.Exists(path), $"{path} not present");
        using var device = WindowKvParityTests.OpenDevice(gpu: false);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader,
            new LlmLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = device }], ContextLength = Context, MaxBatchTokens = Batch }, cancellationToken: TestContext.Current.CancellationToken));
        var decode = model.Definition.Graph(WellKnown.DecodeGraph);
        long vocab = model.Tokenizer.VocabSize;

        var estimate = model.EstimateFootprint();
        Assert.Equal(estimate, LlmModel.EstimateSessionFootprint(decode, Context, Batch));

        // Rings for the window layers: less state than a row per position in every cache.
        var plain = LlmModel.EstimateSessionFootprint(decode, Context, Batch, windowKv: false);
        Assert.True(estimate.StateBytes < plain.StateBytes, $"window rings {estimate.StateBytes} against full caches {plain.StateBytes}");

        // One logits row: the bound at a batch's rows has the other rows' f32 logits on top (their output buffer; #1153).
        var batchRows = PlacementPlanner.Estimate(decode, new CompileOptions
        {
            MaxTokens = Batch,
            ContextLength = Context,
            SymbolBounds = new Dictionary<string, long> { ["R"] = Batch },
        });
        long logits = (Batch - 1) * vocab * sizeof(float);
        Assert.True(estimate.ActivationBytes <= batchRows.ActivationBytes - logits,
            $"activations {estimate.ActivationBytes} against {batchRows.ActivationBytes} at {Batch} logits rows");

        using var session = model.CreateSession();
        var rng = new Random(5);
        session.Process([.. Enumerable.Range(0, Batch + 9).Select(_ => rng.Next(10, 1000))]);
        long held = session.Compiled.ResidentMemoryBytes;
        Assert.True(held <= estimate.Total, $"the session holds {held} bytes, the estimate is {estimate.Total}");
    }
}
