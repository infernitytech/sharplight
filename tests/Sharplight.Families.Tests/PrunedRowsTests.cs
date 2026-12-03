using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Families.Tests;

/// <summary>
/// Decode graphs that compute only the output rows in their last layers (#1317, <see cref="InputRole.PrunedRows"/>): a tiny Gemma 4 whose last two
/// layers read the KV caches of earlier layers (the tiny random Gemma 4 GGUF with <c>gemma4.attention.shared_kv_layers</c> = 2, sliding window 8)
/// gives the logits and greedy tokens of the graph built without pruning (<c>SHARPLIGHT_PRUNE_ROWS=0</c>), in sessions of several passes and in
/// batched steps of several sequences mixing prompt chunks and decode rows (also when the batch decoder captures every row's hidden states, which
/// computes every row). GPU cases as <see cref="WindowKvParityTests"/>.
/// </summary>
public class PrunedRowsTests
{
    private static readonly string Source = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "tiny-random-gemma4-vl-f32.gguf");
    private static readonly Lazy<string> s_fixture = new(WriteFixture);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Session_PrunedPasses_GiveTheUnprunedLogits(bool gpu)
    {
        Assert.SkipUnless(File.Exists(Source), $"{Source} not present");
        using var device = WindowKvParityTests.OpenDevice(gpu);
        using var model = Load(device);
        using var unpruned = Load(device, prune: false);
        var rng = new Random(3);
        int vocab = Math.Min(1000, model.Tokenizer.VocabSize);
        int[] prompt = [.. Enumerable.Range(0, 41).Select(_ => rng.Next(10, vocab))];   // three passes of up to 16 rows, past the window of 8

        using var pruned = model.CreateSession();
        using var all = unpruned.CreateSession();
        var expected = (float[])all.Process(prompt).Clone();
        var actual = pruned.Process(prompt);
        Assert.Equal(expected.Length, actual.Length);
        AssertClose(expected, actual, gpu);
        for (int i = 0; i < 12; i++)
        {
            int next = ArgMax(expected);
            expected = (float[])all.Process([next]).Clone();
            actual = pruned.Process([next]);
            AssertClose(expected, actual, gpu);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task BatchDecoder_PrunedSteps_GiveTheUnprunedTokens(bool gpu)
    {
        Assert.SkipUnless(File.Exists(Source), $"{Source} not present");
        var ct = TestContext.Current.CancellationToken;
        var rng = new Random(5);
        using var device = WindowKvParityTests.OpenDevice(gpu);
        using var model = Load(device);
        int vocab = Math.Min(1000, model.Tokenizer.VocabSize);
        int[][] prompts = [.. new[] { 23, 9, 40, 5, 17 }.Select(n => Enumerable.Range(0, n).Select(_ => rng.Next(10, vocab)).ToArray())];

        int[][] expected;
        using (var unpruned = Load(device, prune: false))
        using (var engine = new InferenceEngine(unpruned.CreateBatchDecoder(slots: 3), unpruned.Tokenizer, new EngineOptions { PrefixCache = false, PrefillChunk = 8 }))
        {
            expected = await Task.WhenAll(prompts.Select(p => Generate(engine, p, ct)));
        }

        // The decoder computing only the output rows, and the same decoder capturing every row's hidden states (every row in every layer).
        foreach (bool capture in new[] { false, true })
        {
            var decoder = (MultiSequenceDecoder)model.CreateBatchDecoder(slots: 3);
            decoder.CaptureHiddenStates = capture;
            using var pruned = new InferenceEngine(decoder, model.Tokenizer, new EngineOptions { PrefixCache = false, PrefillChunk = 8 });
            var actual = await Task.WhenAll(prompts.Select(p => Generate(pruned, p, ct)));
            for (int i = 0; i < prompts.Length; i++)
            {
                Assert.Equal(expected[i], actual[i]);
            }
        }
    }

    [Fact]
    public void PrunedRows_AreEachRunsSuffixFromItsFirstOutputRow()
    {
        // Runs (slot, first row, rows, first position): a prompt chunk without output rows, a prompt end, two decode rows.
        int[] runs = [0, 0, 6, 10, 1, 6, 5, 0, 2, 11, 1, 7, 3, 12, 1, 40];
        int[] outputs = [10, 11, 12];
        var (rows, outs, sequenceRuns) = PrunedRowInputs.Plan(runs, 4, outputs, allRows: false, bucket: 0);
        Assert.Equal([10, 11, 12], rows);
        Assert.Equal([0, 1, 2], outs);
        Assert.Equal([0, 0, 0, 16, 1, 0, 1, 4, 2, 1, 1, 7, 3, 2, 1, 40], sequenceRuns);

        // A bucket of 8 rows starts the suffixes earlier, the last run first.
        (rows, outs, sequenceRuns) = PrunedRowInputs.Plan(runs, 4, outputs, allRows: false, bucket: 8);
        Assert.Equal([5, 6, 7, 8, 9, 10, 11, 12], rows);
        Assert.Equal([5, 6, 7], outs);
        Assert.Equal([0, 0, 1, 15, 1, 1, 5, 0, 2, 6, 1, 7, 3, 7, 1, 40], sequenceRuns);

        (rows, outs, _) = PrunedRowInputs.Plan(runs, 4, outputs, allRows: true, bucket: 0);
        Assert.Equal(Enumerable.Range(0, 13), rows);
        Assert.Equal([10, 11, 12], outs);
    }

    // The model with the decode graph computing only the output rows in its KV-shared layers, or (prune false) every row.
    private static LlmModel Load(IComputeDevice device, bool prune = true)
    {
        FeatureToggles.Set("SHARPLIGHT_PRUNE_ROWS", prune ? null : "0");
        try
        {
            var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
            {
                ModelPath = s_fixture.Value, Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = 16,
            }));
            Assert.Equal(prune, model.Definition.Graphs[WellKnown.DecodeGraph].TryInput(InputRole.PrunedRows) is not null);
            return model;
        }
        finally
        {
            FeatureToggles.Set("SHARPLIGHT_PRUNE_ROWS", null);
        }
    }

    private static async Task<int[]> Generate(InferenceEngine engine, int[] prompt, CancellationToken ct)
    {
        var r = await engine.Submit(new GenerationRequest
        {
            PromptTokens = prompt, MaxTokens = 24, StopAtEog = false, Logprobs = true, Sampling = SamplingOptions.Greedy,
        }, ct).CompleteAsync(ct);
        Assert.Null(r.Failure);
        return [.. r.Logprobs.Select(l => l.Id)];
    }

    private static void AssertClose(float[] expected, float[] actual, bool gpu)
    {
        float max = 0, scale = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            max = Math.Max(max, Math.Abs(expected[i] - actual[i]));
            scale = Math.Max(scale, Math.Abs(expected[i]));
        }

        Assert.True(max <= (gpu ? 2e-2f : 1e-4f) * Math.Max(1f, scale), $"logits differ by {max} (largest {scale})");
        Assert.Equal(ArgMax(expected), ArgMax(actual));
    }

    private static int ArgMax(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++)
        {
            if (v[i] > v[best])
            {
                best = i;
            }
        }

        return best;
    }

    // The tiny random Gemma 4 (4 layers: sliding, full, sliding, full) with its last two layers reading the KV caches of the first two.
    private static string WriteFixture()
    {
        string path = Path.Combine(Path.GetTempPath(), $"tiny-random-gemma4-shared-kv-{Environment.ProcessId}.gguf");
        using var file = GgufFile.Open(Source);
        var writer = new GgufWriter();
        foreach (var (key, value) in file.Metadata)
        {
            if (key is not ("gguf.alignment" or "general.alignment"))
            {
                writer.AddMetadata(key, value);
            }
        }

        writer.AddMetadata("gemma4.attention.shared_kv_layers", 2u);
        using var stream = File.OpenRead(Source);
        foreach (var t in file.Tensors)
        {
            var data = new byte[t.ByteSize];
            stream.Position = t.Offset;
            stream.ReadExactly(data);
            writer.AddTensorNe(t.Name, t.GgmlType, t.DataType, data, t.Ne);
        }

        writer.Write(path);
        return path;
    }
}
