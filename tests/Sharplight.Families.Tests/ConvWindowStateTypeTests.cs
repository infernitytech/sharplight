using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Families.Tests;

/// <summary>
/// Convolution windows in 16 bits outside the gated delta rule layers (#2407): with <see cref="TaskLoadOptions.RecurrentStateType"/> bf16 / f16
/// the windows of Mamba-2 (Granite-4.0-H), Mamba-1, PLaMo-2 and short-convolution (LFM2) layers are declared in that type, a prompt gives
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
        double spread = expected.Max() - expected.Min();
        double split = MaxDifference(whole, stepped) / spread;
        double fromF32 = Math.Max(MaxDifference(expected, whole), MaxDifference(expected, stepped)) / spread;
        output.WriteLine($"{checkpoint} {stateType} on {device.Info.Name}: {windows.Count} windows, one pass vs token by token {split:E2}, vs f32 {fromF32:E2} of the logit spread");
        Assert.True(split <= SplitTolerance, $"one pass and token by token differ by {split:E2} of the logit spread");
        Assert.True(fromF32 <= ReducedTolerance, $"{stateType} states differ from f32 by {fromF32:E2} of the logit spread");
    }

    private static bool IsConvWindow(StateDefinition state)
        => state.Kind == StateKind.Recurrent && state.Name.EndsWith("conv_state", StringComparison.Ordinal);

    private static LlmModel Load(string path, IComputeDevice device, DataType stateType) => new(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
    {
        ModelPath = path,
        Devices = [new DeviceSlot { Device = device }], ContextLength = 128, MaxBatchTokens = 64, RecurrentStateType = stateType,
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

    private static double MaxDifference(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        }

        return worst;
    }
}
