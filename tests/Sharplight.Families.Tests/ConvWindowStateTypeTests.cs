using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Families.Tests;

/// <summary>
/// Convolution windows in 16 bits outside the gated delta rule layers (#2407, #2455): with <see cref="TaskLoadOptions.RecurrentStateType"/> bf16 / f16
/// the windows of Mamba-2 (Granite-4.0-H), Mamba-1, PLaMo-2 and short-convolution (LFM2) layers and of block-residual decoders (Inkling 2)
/// are declared in that type, a prompt gives
/// the same logits in one pass and token by token (the window holds rounded inputs and every tap reads rounded inputs, so the split does not
/// matter), and the logits stay near the f32 window's. Tiny random models below <c>~/models</c>; GPU cases as <see cref="TestDevices.OpenDevice"/>.
/// </summary>
public class ConvWindowStateTypeTests(ITestOutputHelper output)
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    // Differences relative to the f32 run's logit spread. Split: one pass against token by token with the same 16-bit states (f32 noise
    // upstream of a rounding, occasionally flipped by one 16-bit step). Reduced: 16-bit windows and scan states against f32 ones.
    private const double SplitTolerance = 1e-2;
    private const double ReducedTolerance = 5e-2;

    // Logits at or below this are masked vocabulary rows, not part of the spread.
    private const float MaskedLogit = -1e30f;

    [Theory]
    [InlineData("hf/tiny-random-granite-4.0-h", "bf16", false)]
    [InlineData("hf/tiny-random-granite-4.0-h", "bf16", true)]
    [InlineData("hf/tiny-random-granite-4.0-h", "f16", true)]
    [InlineData("hf/tiny-random-MambaForCausalLM", "bf16", false)]
    [InlineData("hf/tiny-random-MambaForCausalLM", "bf16", true)]
    [InlineData("hf/tiny-random-lfm2", "bf16", false)]
    [InlineData("hf/tiny-random-lfm2", "bf16", true)]
    [InlineData("hf/tiny-random-lfm2", "f16", true)]
    [InlineData("gguf/tiny-random-plamo2-f32.gguf", "bf16", false)]
    [InlineData("gguf/tiny-random-plamo2-f32.gguf", "bf16", true)]
    // #2455: the block-residual decoder (Inkling 2: key / value windows with static and per-token taps, the attention and MLP output
    // windows; the loop model has them per pass).
    [InlineData("hf/tiny-random-inkling2", "bf16", false)]
    [InlineData("hf/tiny-random-inkling2", "bf16", true)]
    [InlineData("hf/tiny-random-inkling2", "f16", true)]
    [InlineData("hf/tiny-random-inkling2-small", "bf16", false)]
    [InlineData("hf/tiny-random-inkling2-small", "bf16", true)]
    public void SixteenBitWindows_AreDeclared_SplitInvariant_AndNearF32(string checkpoint, string stateType, bool gpu)
    {
        string path = Path.Combine(Home, "models", checkpoint);
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.HasWeights(path), $"{path} not present");
        var type = DataType.Get(stateType);
        using var device = TestDevices.OpenDevice(gpu);
        using var reference = Load(path, device, DataType.F32);
        using var reduced = Load(path, device, type);

        var windows = reduced.Definition.States.Where(IsConvWindow).ToList();
        Assert.NotEmpty(windows);
        Assert.All(windows, s => Assert.Equal(type, s.Type));
        Assert.All(reference.Definition.States.Where(IsConvWindow), s => Assert.Equal(DataType.F32, s.Type));

        var rng = new Random(11);
        int vocab = Math.Min(1000, reduced.Tokenizer.VocabSize);
        int[] prompt = [.. Enumerable.Range(0, 40).Select(_ => rng.Next(1, vocab))];
        float[] expected = Whole(reference, prompt);
        float[] whole = Whole(reduced, prompt);
        float[] stepped = Stepped(reduced, prompt);
        // The spread of the logits a model can pick: padded vocabulary rows are masked with a large negative value (Inkling 2).
        double spread = expected.Max() - expected.Where(v => v > MaskedLogit).Min();
        double split = MaxDifference(whole, stepped) / spread;
        double fromF32 = Math.Max(MaxDifference(expected, whole), MaxDifference(expected, stepped)) / spread;
        if (checkpoint.Contains("inkling2", StringComparison.Ordinal))
        {
            // A random router picks 2 of 8 experts by near-ties: a rounding anywhere flips some prompts' experts and moves their logits by
            // 0.1-0.8 of the spread (#2455: 13 of 60 prompts of 1-40 tokens on tiny-random-inkling2 with bf16 windows), most others by less
            // than 2e-2. The median over prompts is taken as the windows' own difference (docs/benchmarks/2455.md §2455.2).
            fromF32 = Median([.. Enumerable.Range(0, 15).Select(seed =>
            {
                var r = new Random(seed);
                int[] short12 = [.. Enumerable.Range(0, 12).Select(_ => r.Next(1, vocab))];
                float[] f32 = Whole(reference, short12);
                return MaxDifference(f32, Whole(reduced, short12)) / (f32.Max() - f32.Where(v => v > MaskedLogit).Min());
            })]);
        }

        double splitF32 = MaxDifference(expected, Stepped(reference, prompt)) / spread;
        output.WriteLine($"{checkpoint} {stateType} on {device.Info.Name}: {windows.Count} windows, one pass vs token by token {split:E2} (f32 windows {splitF32:E2}), vs f32 {fromF32:E2} of the logit spread");
        Assert.True(split <= SplitTolerance, $"one pass and token by token differ by {split:E2} of the logit spread");
        Assert.True(fromF32 <= ReducedTolerance, $"{stateType} states differ from f32 by {fromF32:E2} of the logit spread");
    }

    /// <summary>
    /// StripedHyena (Evo 1 / Evo 2) keeps f32 short-filter and FIR windows under a 16-bit recurrent state type (#2455, docs/benchmarks/2455.md:
    /// the rounding would reach every prefill row of a DNA model for a gain in many-row decode steps only).
    /// </summary>
    [Theory]
    [InlineData("hf/tiny-random-evo")]
    [InlineData("hf/tiny-random-evo2")]
    public void StripedHyenaWindows_StayF32(string checkpoint)
    {
        string path = Path.Combine(Home, "models", checkpoint);
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.HasWeights(path), $"{path} not present");
        using var device = TestDevices.OpenDevice(false);
        using var model = Load(path, device, DataType.BF16);
        var windows = model.Definition.States.Where(s => IsConvWindow(s) || s.Name.EndsWith(".fir_state", StringComparison.Ordinal)).ToList();
        Assert.NotEmpty(windows);
        Assert.All(windows, s => Assert.Equal(DataType.F32, s.Type));
    }

    /// <summary>
    /// <see cref="PerformanceOptions.Bf16ConvWindows"/> (#2415, owner decision Q104): true gives bf16 windows beside f32 scan / delta-rule states at
    /// Strict, false f32 windows beside a bf16 state; the logits stay near the all-f32 load's and one pass equals token by token.
    /// </summary>
    [Theory]
    [InlineData("hf/Qwen3.5-0.8B", false)]
    [InlineData("hf/Qwen3.5-0.8B", true)]
    [InlineData("hf/tiny-random-granite-4.0-h", false)]
    [InlineData("hf/granite-4.0-h-350m", true)]
    public void Bf16ConvWindows_SetsTheWindowsApartFromTheState(string checkpoint, bool gpu)
    {
        Assert.SkipWhen(FeatureToggles.Peek("SHARPLIGHT_RECURRENT_STATE") is { Length: > 0 } || FeatureToggles.Peek("SHARPLIGHT_CONV_WINDOW_BF16") is { Length: > 0 },
            "a process-wide toggle overrides the state / window types");
        string path = Path.Combine(Home, "models", checkpoint);
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.HasWeights(path), $"{path} not present");
        using var device = TestDevices.OpenDevice(gpu);
        using var reference = Load(path, device, DataType.F32);
        using var windows16 = Load(path, device, DataType.F32, bf16ConvWindows: true);
        using var state16 = Load(path, device, DataType.BF16, bf16ConvWindows: false);

        Assert.NotEmpty(windows16.Definition.States.Where(IsConvWindow));
        Assert.All(windows16.Definition.States.Where(IsConvWindow), s => Assert.Equal(DataType.BF16, s.Type));
        Assert.All(windows16.Definition.States.Where(IsScanState), s => Assert.Equal(DataType.F32, s.Type));
        Assert.All(state16.Definition.States.Where(IsConvWindow), s => Assert.Equal(DataType.F32, s.Type));
        Assert.NotEmpty(state16.Definition.States.Where(IsScanState));
        Assert.All(state16.Definition.States.Where(IsScanState), s => Assert.Equal(DataType.BF16, s.Type));

        var rng = new Random(5);
        int vocab = Math.Min(1000, windows16.Tokenizer.VocabSize);
        int[] prompt = [.. Enumerable.Range(0, 40).Select(_ => rng.Next(1, vocab))];
        float[] expected = Whole(reference, prompt);
        double spread = expected.Max() - expected.Where(v => v > MaskedLogit).Min();
        float[] whole = Whole(windows16, prompt);
        double split = MaxDifference(whole, Stepped(windows16, prompt)) / spread;
        double fromF32 = MaxDifference(expected, whole) / spread;
        output.WriteLine($"{checkpoint} on {device.Info.Name}: bf16 windows, f32 state: one pass vs token by token {split:E2}, vs f32 {fromF32:E2} of the logit spread");
        Assert.True(split <= SplitTolerance, $"one pass and token by token differ by {split:E2} of the logit spread");
        Assert.True(fromF32 <= ReducedTolerance, $"bf16 windows differ from f32 by {fromF32:E2} of the logit spread");
    }

    private static bool IsConvWindow(StateDefinition state)
        => state.Kind == StateKind.Recurrent && state.Name.EndsWith("conv_state", StringComparison.Ordinal);

    private static bool IsScanState(StateDefinition state)
        => state.Kind == StateKind.Recurrent && state.Name.EndsWith("ssm_state", StringComparison.Ordinal);

    private static LlmModel Load(string path, IComputeDevice device, DataType stateType, bool? bf16ConvWindows = null) => new(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
    {
        ModelPath = path,
        Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 64, RecurrentStateType = stateType,
        Performance = new PerformanceOptions { Bf16ConvWindows = bf16ConvWindows },
    }));

    private static float[] Whole(LlmModel model, int[] prompt)
    {
        using var session = model.CreateSession(WellKnown.DecodeGraph);
        return [.. session.Process(prompt)];
    }

    private static float[] Stepped(LlmModel model, int[] prompt)
    {
        using var session = model.CreateSession(WellKnown.DecodeGraph);
        float[] last = [];
        // A 7-row pass first, then single rows: the window is carried across passes of both kinds.
        last = session.Process(prompt.AsSpan(0, 7));
        for (int i = 7; i < prompt.Length; i++)
        {
            last = session.Process(prompt.AsSpan(i, 1));
        }

        return [.. last];
    }

    private static double Median(double[] values)
    {
        Array.Sort(values);
        return values[values.Length / 2];
    }

    private static double MaxDifference(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] > MaskedLogit || b[i] > MaskedLogit)
            {
                worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
            }
        }

        return worst;
    }
}
