using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Recurrent-state rollback (speculative verification on models with recurrent layers), checked at the batch-decoder level on tiny
/// random models covering every recurrent op: a decoder compiled with rollback rows feeds a pending token plus random drafts as one
/// speculative input, keeps a random prefix (<see cref="IBatchDecoder.Truncate"/>), and continues; a decoder without speculation
/// is fed only the kept tokens, one at a time. The logits of every kept position and of the continuation must agree.
/// </summary>
public class RecurrentRollbackTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private const int DraftTokens = 3;
    private const int Rounds = 12;

    /// <summary>Tiny models with recurrent layers: path below ~/models and the recurrent ops they use.</summary>
    public static TheoryData<string, string> Models => new()
    {
        { "hf/tiny-random-qwen3.5-mtp", "GatedDeltaRule, CausalConv1d" },
        { "gguf/tiny-random-plamo2-f32.gguf", "SelectiveScan, CausalConv1d" },
        { "hf/tiny-random-MambaForCausalLM", "SelectiveScan (Mamba-1), CausalConv1d" },
        { "hf/tiny-random-granite-4.0-h", "SelectiveScan (Mamba-2), CausalConv1d" },
        { "gguf/tiny-random-arwkv7-f32.gguf", "Wkv7, CausalConv1d (token shift)" },
        { "gguf/tiny-random-rwkv6qwen2-f32.gguf", "Wkv6, CausalConv1d (token shift)" },
        { "hf/tiny-random-lfm2", "CausalConv1d (short conv)" },
        { "hf/tiny-random-evo", "ModalScan (StripedHyena long convolution), CausalConv1d (short filter), attention" },
        { "hf/tiny-random-evo2", "ModalScan (HCL), CausalConv1d (short filter, 7- and 128-tap HCS / HCM filters), attention" },
        { "hf/tiny-random-kimi-linear-f32", "GatedDeltaRule (per-channel decay), CausalConv1d" },
        { "hf/tiny-random-kimi-k3-f32", "GatedDeltaRule (bounded per-channel decay), CausalConv1d, attention residuals" },
        { "hf/tiny-random-kimi-k31-f32", "GatedDeltaRule (bounded per-channel decay), CausalConv1d, attention residuals, sparse indexer" },
        { "hf/tiny-random-kimi-k31-shared-f32", "GatedDeltaRule (bounded per-channel decay), CausalConv1d, attention residuals, shared indexer selection" },
        { "hf/tiny-random-minimax", "GatedDeltaRule (additive rule, time-invariant decay)" },
        { "gguf/tiny-random-zaya1-skip-f32.gguf", "CausalConv1d (ZAYA1 CCA: q/k windows, delayed values), skip expert" },
        { "hf/tiny-random-raon1-mini", "GatedDeltaRule (Raon delta attention: write gate, bounded decay), CausalConv1d, Raon_mHC streams" },
        { "gguf/tiny-random-raon1-nano-f32.gguf", "GatedDeltaRule (fused Raon delta attention), CausalConv1d, Raon_mHC streams, per-layer embeddings" },
        { "hf/tiny-random-gigachat4", "GatedDeltaRule (GigaChat4 Gated DeltaNet: grouped value heads, scalar decay), CausalConv1d, MLA with a top-4 indexer" },
        { "gguf/tiny-random-gigachat4-f32.gguf", "GatedDeltaRule (GigaChat4 Gated DeltaNet, ai-sage layout), CausalConv1d, MLA with a top-4 indexer" },
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void Cpu_RolledBackState_Matches_NonSpeculativeDecoding(string path, string ops) => Run(path, ops, vulkan: false);

    [Theory]
    [MemberData(nameof(Models))]
    public void Vulkan_RolledBackState_Matches_NonSpeculativeDecoding(string path, string ops) => Run(path, ops, vulkan: true);

    /// <summary>
    /// The same with the delta rule's state in 16 bits (rounded after every token row, also when replaying committed rows), on
    /// the CPU and on Vulkan.
    /// </summary>
    [Theory]
    [InlineData(false, "bf16")]
    [InlineData(true, "bf16")]
    [InlineData(true, "f16")]
    public void RolledBack16BitDeltaState_Matches_NonSpeculativeDecoding(bool vulkan, string stateType)
        => Run("hf/tiny-random-qwen3.5-mtp", "GatedDeltaRule, CausalConv1d", vulkan, DataType.Get(stateType));

    /// <summary>The selective scan's and the RWKV recurrences' state in bf16 (rounded after every token, also when replaying), CPU and Vulkan.</summary>
    [Theory]
    [InlineData("gguf/tiny-random-plamo2-f32.gguf", "SelectiveScan, CausalConv1d", false)]
    [InlineData("gguf/tiny-random-plamo2-f32.gguf", "SelectiveScan, CausalConv1d", true)]
    [InlineData("hf/tiny-random-MambaForCausalLM", "SelectiveScan (Mamba-1), CausalConv1d", true)]
    [InlineData("hf/tiny-random-granite-4.0-h", "SelectiveScan (Mamba-2), CausalConv1d", true)]
    [InlineData("gguf/tiny-random-arwkv7-f32.gguf", "Wkv7, CausalConv1d (token shift)", false)]
    [InlineData("gguf/tiny-random-arwkv7-f32.gguf", "Wkv7, CausalConv1d (token shift)", true)]
    [InlineData("gguf/tiny-random-rwkv6qwen2-f32.gguf", "Wkv6, CausalConv1d (token shift)", true)]
    public void RolledBack16BitScanState_Matches_NonSpeculativeDecoding(string path, string ops, bool vulkan)
        => Run(path, ops, vulkan, DataType.BF16);

    private static void Run(string relativePath, string ops, bool vulkan, DataType? recurrentStateType = null)
    {
        string path = Path.Combine(Home, "models", relativePath);
        Assert.SkipUnless(File.Exists(path) || Directory.Exists(path), $"{path} not present");
        // Batched and single-row passes differ by f32 noise upstream; a 16-bit state turns that into occasional 1-ULP (2^-8) flips
        // (tiny-random-arwkv7 on the CPU: up to 2.2e-3 of the logit scale).
        float tolerance = recurrentStateType is null ? 2e-3f : 5e-3f;
        using var device = OpenDevice(vulkan);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = 64, DeviceSampling = false,
            DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot }, RecurrentStateType = recurrentStateType,
        }));
        using var speculative = model.CreateBatchDecoder(2, maxLogitsRows: 2 * (DraftTokens + 1), draftTokens: DraftTokens);
        using var reference = model.CreateBatchDecoder(2, maxLogitsRows: 2);
        Assert.False(speculative.CanTruncate, $"{relativePath} should have recurrent state ({ops})");
        Assert.Equal(DraftTokens + 1, speculative.MaxSpeculativeRows);

        int vocab = speculative.VocabSize;
        var rng = new Random(7);
        int[] prompt = [.. Enumerable.Range(0, 9).Select(_ => rng.Next(1, Math.Min(vocab, 1000)))];
        // Slot 1 runs a second, shorter sequence alongside, so runs of two slots share each step.
        int[] prompt1 = [.. prompt.Take(5).Reverse()];
        var spec = speculative.Step([new SequenceInput(0, prompt), new SequenceInput(1, prompt1)]);
        var refOut = reference.Step([new SequenceInput(0, prompt), new SequenceInput(1, prompt1)]);
        AssertClose(refOut[0].Span, spec[0].Span, "prompt", tolerance);
        AssertClose(refOut[1].Span, spec[1].Span, "prompt, slot 1", tolerance);
        int pending = LogitsMath.ArgMax(spec[0].Span);
        int maxKeepSeen = 0;
        for (int round = 0; round < Rounds; round++)
        {
            // Pending token plus drafts: the first draft is right (the greedy continuation) every other round, the rest random.
            int[] input = new int[DraftTokens + 1];
            input[0] = pending;
            for (int j = 1; j < input.Length; j++)
            {
                input[j] = rng.Next(1, Math.Min(vocab, 1000));
            }

            if (round % 2 == 0)
            {
                input[1] = LogitsMath.ArgMax(ReferenceNext(model, prompt, input[0]));
            }

            int before = speculative.Length(0);
            int[] other = [rng.Next(1, Math.Min(vocab, 1000))];
            var rows = speculative.Step([new SequenceInput(0, input, true, input.Length, Speculative: true), new SequenceInput(1, other)]);
            int keep = round == Rounds - 1 ? input.Length : 1 + rng.Next(input.Length);
            maxKeepSeen = Math.Max(maxKeepSeen, keep);
            var logits = rows[0].ToArray();
            var otherLogits = rows[1].ToArray();
            speculative.Truncate(0, before + keep);
            Assert.Equal(before + keep, speculative.Length(0));

            // Reference: the kept tokens one at a time; slot 1 advances once per round on both decoders.
            for (int j = 0; j < keep; j++)
            {
                var r = reference.Step(j == 0 ? [new SequenceInput(0, new[] { input[j] }), new SequenceInput(1, other)] : [new SequenceInput(0, new[] { input[j] })]);
                AssertClose(r[0].Span, logits.AsSpan(j * vocab, vocab), $"round {round}, kept row {j} of {keep}", tolerance);
                if (j == 0)
                {
                    AssertClose(r[1].Span, otherLogits, $"round {round}, slot 1", tolerance);
                }
            }

            prompt = [.. prompt, .. input.Take(keep)];

            pending = LogitsMath.ArgMax(logits.AsSpan((keep - 1) * vocab, vocab));
        }

        // The state after the last (fully kept) round continues exactly like the reference.
        var next = speculative.Step([new SequenceInput(0, new[] { pending })]);
        var expected = reference.Step([new SequenceInput(0, new[] { pending })]);
        AssertClose(expected[0].Span, next[0].Span, "continuation", tolerance);
        Assert.True(maxKeepSeen > 1);

        // A round keeping part of its rows, then a run long enough for the prefill kernels (chunked delta rule, token-parallel
        // conv1d): the replay of the kept rows must precede them.
        pending = LogitsMath.ArgMax(next[0].Span);
        int[] partial = [pending, .. Enumerable.Range(0, DraftTokens).Select(_ => rng.Next(1, Math.Min(vocab, 1000)))];
        int length = speculative.Length(0);
        var partialRows = speculative.Step([new SequenceInput(0, partial, true, partial.Length, Speculative: true)]).ToArray()[0].ToArray();
        const int Kept = 2;
        speculative.Truncate(0, length + Kept);
        var keptRef = reference.Step([new SequenceInput(0, partial[..Kept])]);
        AssertClose(keptRef[0].Span, partialRows.AsSpan((Kept - 1) * vocab, vocab), "partial round", tolerance);
        int[] longRun = [LogitsMath.ArgMax(keptRef[0].Span), .. Enumerable.Range(0, 63).Select(_ => rng.Next(1, Math.Min(vocab, 1000)))];
        var longSpec = speculative.Step([new SequenceInput(0, longRun)]);
        var longRef = reference.Step([new SequenceInput(0, longRun)]);
        AssertClose(longRef[0].Span, longSpec[0].Span, "long run after a rollback", tolerance);
    }

    /// <summary>Greedy logits after <paramref name="context"/> plus <paramref name="token"/>, from a fresh single-sequence session.</summary>
    private static float[] ReferenceNext(LlmModel model, int[] context, int token)
    {
        using var session = model.CreateSession();
        session.Process(context);
        return session.Process([token]).ToArray();
    }

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, string what, float tolerance)
    {
        float scale = 1e-6f;
        float worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }

        Assert.True(worst <= tolerance * scale, $"{what}: max |diff| {worst} at logit scale {scale}");
    }

    private static IComputeDevice OpenDevice(bool vulkan)
    {
        if (!vulkan)
        {
            var cpu = new CpuProvider();
            return cpu.OpenDevice(cpu.GetDevices()[0]);
        }

        // The GPU variant runs on Vulkan, or on CUDA with SHARPLIGHT_TEST_PROVIDER=cuda (hosts without a working Vulkan ICD).
        IExecutionProvider p = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == CudaProvider.ProviderName
            ? new CudaProvider()
            : new VulkanProvider();
        Assert.SkipUnless(p.CheckAvailability().IsAvailable, $"{p.Name} is not available");
        var devs = p.GetDevices();
        var dev = devs.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devs.FirstOrDefault();
        Assert.SkipWhen(dev is null, $"no {p.Name} device");
        return p.OpenDevice(dev!);
    }
}
