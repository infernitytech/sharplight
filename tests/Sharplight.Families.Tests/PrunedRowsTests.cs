using Sharplight.Import.Gguf;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Families.Tests;

/// <summary>
/// Decode graphs that compute only the output rows in their last layers (#1317, <see cref="InputRole.PrunedRows"/>): a tiny Gemma 4 whose last two
/// layers read the KV caches of earlier layers (the tiny random Gemma 4 GGUF with <c>gemma4.attention.shared_kv_layers</c> = 2, sliding window 8)
/// gives the logits and greedy tokens of the graph built without pruning (<c>SHARPLIGHT_PRUNE_ROWS=0</c>), in sessions of several passes and in
/// batched steps of several sequences mixing prompt chunks and decode rows (also when the batch decoder captures every row's hidden states, which
/// computes every row). GPU cases as <see cref="WindowKvParityTests"/>.
/// The multimodal graph prunes too (#1326; its mmproj next to the GGUF): image prompts, whose image rows see each other in the sliding-window
/// layers (<see cref="InputRole.AttentionLookahead"/>, in the pruned layers <see cref="InputRole.PrunedAttentionLookahead"/>), give the unpruned
/// logits in sessions and batched steps, also with every row computed (hidden states captured: the pruned rows then include image rows that
/// look ahead).
/// </summary>
public class PrunedRowsTests
{
    private static readonly string Source = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "tiny-random-gemma4-vl-f32.gguf");
    private static readonly string Projector = Path.Combine(Path.GetDirectoryName(Source)!, "mmproj-tiny-random-gemma4-vl-f32.gguf");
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

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void Session_ImagePrompt_GivesTheUnprunedLogits(bool gpu, bool captureHidden)
    {
        Assert.SkipUnless(File.Exists(Source) && File.Exists(Projector), $"{Source} or its mmproj not present");
        using var device = WindowKvParityTests.OpenDevice(gpu);
        using var model = Load(device, projector: true);
        using var unpruned = Load(device, prune: false, projector: true);
        var (prompt, embeddings) = ImagePrompt(model);
        Assert.Contains(prompt.ImageIndex, i => i >= 0);
        Assert.True(prompt.Length <= 16, "the prompt fits one pass, so the captured hidden states hold the image rows");

        using var pruned = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        using var all = unpruned.CreateSession(WellKnown.DecodeMultimodalGraph);
        Assert.True(pruned.BidirectionalImageRows);
        pruned.CaptureHidden = captureHidden;
        all.CaptureHidden = captureHidden;
        var expected = (float[])all.Process(prompt, [embeddings]).Clone();
        var actual = pruned.Process(prompt, [embeddings]);
        AssertClose(expected, actual, gpu);
        if (captureHidden)
        {
            AssertClose(all.LastHidden.ToArray(), pruned.LastHidden.ToArray(), gpu, argMax: false);
        }

        for (int i = 0; i < 8; i++)
        {
            int next = ArgMax(expected);
            expected = (float[])all.Process([next]).Clone();
            actual = pruned.Process([next]);
            AssertClose(expected, actual, gpu);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void BatchDecoder_ImagePrompt_GivesTheUnprunedLogits(bool gpu, bool captureHidden)
    {
        Assert.SkipUnless(File.Exists(Source) && File.Exists(Projector), $"{Source} or its mmproj not present");
        using var device = WindowKvParityTests.OpenDevice(gpu);
        using var model = Load(device, projector: true);
        using var unpruned = Load(device, prune: false, projector: true);
        var (prompt, embeddings) = ImagePrompt(model);
        int imageStart = Array.IndexOf(prompt.ImageIndex, 0);
        int imageRows = prompt.ImageIndex.Count(i => i == 0);
        var other = model.Tokenizer.Encode("The capital of France is", addSpecial: true, parseSpecial: false);
        var expected = Run(unpruned);
        var actual = Run(model);
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            AssertClose(expected[i], actual[i], gpu, argMax: !captureHidden || i != 2);
        }

        // Steps: the text before the image next to a text sequence, then the rest of the image prompt (image rows looking ahead) next to the text
        // sequence's next row, then decode rows of both.
        List<float[]> Run(LlmModel m)
        {
            using var decoder = (MultiSequenceDecoder)m.CreateBatchDecoder(slots: 2, mediaInput: true);
            Assert.True(decoder.BidirectionalMediaRows);
            decoder.CaptureHiddenStates = captureHidden;
            int width = decoder.EmbeddingWidth;
            var results = new List<float[]>();
            int first = Math.Min(3, imageStart);
            decoder.Step([new SequenceInput(0, prompt.Tokens.AsMemory(0, first), WantLogits: false), new SequenceInput(1, other.AsMemory(0, other.Length - 1), WantLogits: false)]);
            var rest = new SequenceInput(0, prompt.Tokens.AsMemory(first))
            {
                Embeddings = [new EmbeddingRun(imageStart - first, embeddings.AsMemory(0, imageRows * width))],
            };
            var logits = decoder.Step([rest, new SequenceInput(1, new[] { other[^1] })]);
            results.Add(logits[0].ToArray());
            results.Add(logits[1].ToArray());
            if (captureHidden)
            {
                // Every row computed: the image rows' hidden states depend on the rows they see ahead in the pruned layers.
                results.Add(decoder.HiddenStates(0, prompt.Length - first).ToArray());
            }

            int[] next = [ArgMax(results[0]), ArgMax(results[1])];
            for (int i = 0; i < 4; i++)
            {
                logits = decoder.Step([new SequenceInput(0, new[] { next[0] }), new SequenceInput(1, new[] { next[1] })]);
                results.Add(logits[0].ToArray());
                results.Add(logits[1].ToArray());
                next = [ArgMax(results[^2]), ArgMax(results[^1])];
            }

            return results;
        }
    }

    [Fact]
    public void PrunedLookahead_SelectsThePrunedRowsEntries()
    {
        // Runs (slot, first row, rows, first position): a prompt whose last 4 rows are an image (rows 2-5), a decode row.
        int[] runs = [0, 0, 6, 0, 1, 6, 1, 9];
        int[] lookahead = [0, 0, 3, 2, 1, 0, 0];
        // Output rows only: the prompt's last row and the decode row, neither looks ahead: one ignored entry (the plain kernels).
        Assert.Equal([0], PrunedRowInputs.PrunedLookahead(runs, 2, [5, 6], lookahead, allRows: false, bucket: 0));
        // A bucket of 4 rows reaches into the image: its rows keep their entries, which reach rows of the pruned suffix only.
        Assert.Equal([2, 1, 0, 0], PrunedRowInputs.PrunedLookahead(runs, 2, [5, 6], lookahead, allRows: false, bucket: 4));
        Assert.Equal(lookahead, PrunedRowInputs.PrunedLookahead(runs, 2, [5, 6], lookahead, allRows: true, bucket: 0));
        // A pass without lookahead entries.
        Assert.Equal([0], PrunedRowInputs.PrunedLookahead(runs, 2, [5, 6], [], allRows: true, bucket: 0));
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

    // The model with the decode graphs computing only the output rows in their KV-shared layers, or (prune false) every row; with its mmproj
    // (projector) the multimodal graph too.
    private static LlmModel Load(IComputeDevice device, bool prune = true, bool projector = false)
    {
        FeatureToggles.Set("SHARPLIGHT_PRUNE_ROWS", prune ? null : "0");
        try
        {
            var options = new LlmLoadOptions
            {
                ModelPath = s_fixture.Value, Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = 16,
                ImageTokens = new ImageTokenLimits(null, 64),
            };
            if (projector)
            {
                options.Auxiliary[AuxiliaryRoles.Mmproj] = Projector;
            }

            var model = new LlmModel(TaskModel.Load(TestHost.Loader, options));
            Assert.Equal(prune, model.Definition.Graphs[WellKnown.DecodeGraph].TryInput(InputRole.PrunedRows) is not null);
            if (projector)
            {
                var multimodal = model.Definition.Graphs[WellKnown.DecodeMultimodalGraph];
                Assert.Equal(prune, multimodal.TryInput(InputRole.PrunedRows) is not null);
                Assert.Equal(prune, multimodal.TryInput(InputRole.PrunedAttentionLookahead) is not null);
            }

            return model;
        }
        finally
        {
            FeatureToggles.Set("SHARPLIGHT_PRUNE_ROWS", null);
        }
    }

    // A prompt of text, one image (a smooth synthetic picture) and more text, and the image's embeddings.
    private static (MultimodalPrompt Prompt, float[] Embeddings) ImagePrompt(LlmModel model)
    {
        using var vision = model.CreateVisionEncoder();
        const int Width = 96, Height = 96;
        var pixels = new float[Width * Height * 3];
        for (int i = 0; i < pixels.Length; i++)
        {
            pixels[i] = (float)Math.Sin(0.031 * (i / 3 % Width) + 0.017 * (i % 3 + 1) * (i / 3 / Width) + 0.5 * (i % 3));
        }

        var image = vision.Preprocessor.Patchify(pixels, Width, Height);
        var embeddings = vision.EncodeToArray(image);
        var ids = model.Tokenizer.Encode("Look at this " + vision.Parameters.ImageToken + " and describe it", addSpecial: true, parseSpecial: true);
        Assert.True(model.Architectures.TryFindMultimodal(model.Definition.Architecture, out var multimodal));
        var prompt = multimodal.Assemble(new MultimodalContext(model.Definition, t => Single(model, t)), ids, [image], 0);
        return (prompt, embeddings);
    }

    private static int? Single(LlmModel model, string text)
    {
        var ids = model.Tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
        return ids.Length == 1 ? ids[0] : null;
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

    private static void AssertClose(float[] expected, float[] actual, bool gpu, bool argMax = true)
    {
        Assert.Equal(expected.Length, actual.Length);
        float max = 0, scale = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            max = Math.Max(max, Math.Abs(expected[i] - actual[i]));
            scale = Math.Max(scale, Math.Abs(expected[i]));
        }

        Assert.True(max <= (gpu ? 2e-2f : 1e-4f) * Math.Max(1f, scale), $"values differ by {max} (largest {scale})");
        if (argMax)
        {
            Assert.Equal(ArgMax(expected), ArgMax(actual));
        }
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
