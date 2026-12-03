using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// The chunked SSD form of the Mamba-2 selective scan (#114) and the chunked RWKV-7 recurrence (#161) at model level: a prompt
/// prefilled in one step (its Mamba-2 / Wkv7 layers take the chunked kernels, runs of at least 64 / 128 rows, 160 for Wkv7 on CUDA before compute capability 9.0) against the same prompt fed in
/// 16-row steps (the token-by-token kernels), on a Mamba-2 hybrid or an RWKV-7; next to it a short run of another slot in the same step (the multi-sequence form serving both kernels at once), and the
/// next decode step of both. GPU cases run on Vulkan, or on CUDA with <c>SHARPLIGHT_TEST_PROVIDER=cuda</c>. Large: with
/// <c>SHARPLIGHT_TEST_LARGE=1</c> when the file is present.
/// </summary>
public class ChunkedScanModelTests(ITestOutputHelper output)
{
    private const int PromptRows = 200;
    private const int StepRows = 16;

    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    // Tolerance: max |logit diff| relative to the largest logit (dense models). The 16-row reference also batches the GEMMs and
    // attention differently. granite-4.0-h-tiny (MoE) is checked on the top-1 token only (tolerance 0): any perturbation, even the
    // reference's own batching with the token-by-token scan in both runs, can flip a routed expert of a row and move its logits by
    // ~0.4. The tiny random checkpoints (the kernels run, but their scan barely reaches the logits) cover the lowering paths.
    [InlineData("hf/tiny-random-granite-4.0-h", false, 2e-3f)]
    [InlineData("hf/tiny-random-falcon-h1", false, 2e-3f)]
    [InlineData("hf/granite-4.0-h-350m", false, 2e-3f)]
    [InlineData("gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf", true, 0f)]
    // RWKV-7 (#161): the chunked Wkv7 form (wkv7_chunked.slang, head size 64) against the token-by-token wkv7 kernel. On the Q4_K_M
    // release the batching alone moves the logits by 0.32 at scale 49 (both runs token by token, SHARPLIGHT_WKV_CHUNK=0, CUDA); with
    // the chunked form the difference is 0.16, so the tolerance is the batching's.
    [InlineData("gguf/tiny-random-arwkv7-f32.gguf", false, 2e-3f)]
    [InlineData("gguf/rwkv7-g1h-1.5b/rwkv7-g1h-1.5b-20260710-ctx10240.i1-Q4_K_M.gguf", true, 1e-2f)]
    public void PrefillMatchesTokenByTokenScan(string relativePath, bool large, float tolerance)
    {
        string path = Path.Combine(Home, "models", relativePath);
        Assert.SkipUnless(File.Exists(path) || Directory.Exists(path), $"{path} not present");
        Assert.SkipWhen(large && Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_LARGE") is null, "large model: set SHARPLIGHT_TEST_LARGE=1 to run it");
        using var device = OpenDevice();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 256, DeviceSampling = false,
            DisabledFeatures = new HashSet<string> { DeviceFeatures.IntDot },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var decoder = model.CreateBatchDecoder(2);
        using var reference = model.CreateBatchDecoder(1);

        int vocab = Math.Min(decoder.VocabSize, 1000);
        var rng = new Random(5);
        int[] prompt = [.. Enumerable.Range(0, PromptRows).Select(_ => rng.Next(1, vocab))];
        int[] other = [.. Enumerable.Range(0, 7).Select(_ => rng.Next(1, vocab))];

        float[] expected = [];
        for (int r = 0; r < PromptRows; r += StepRows)
        {
            expected = reference.Step([new SequenceInput(0, prompt[r..Math.Min(PromptRows, r + StepRows)])]).ToArray()[0].ToArray();
        }

        var chunked = decoder.Step([new SequenceInput(0, prompt), new SequenceInput(1, other)]).Select(m => m.ToArray()).ToArray();
        AssertClose(expected, chunked[0], $"{relativePath}: prompt in one step vs {StepRows}-row steps", tolerance);

        int next = LogitsMath.ArgMax(expected);
        var refNext = reference.Step([new SequenceInput(0, new[] { next })]).ToArray()[0].ToArray();
        var both = decoder.Step([new SequenceInput(0, new[] { next }), new SequenceInput(1, new[] { next })]).ToArray()[0].ToArray();
        AssertClose(refNext, both, $"{relativePath}: next token", tolerance);
        Assert.Equal(LogitsMath.ArgMax(refNext), LogitsMath.ArgMax(both));
    }

    private void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, string what, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        float scale = 1e-6f;
        float worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            scale = Math.Max(scale, Math.Abs(expected[i]));
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]));
        }

        output.WriteLine($"{what}: max |diff| {worst} at logit scale {scale}");
        if (tolerance == 0)
        {
            Assert.Equal(LogitsMath.ArgMax(expected), LogitsMath.ArgMax(actual));
            return;
        }

        Assert.True(worst <= tolerance * scale, $"{what}: max |diff| {worst} at logit scale {scale}");
    }

    private static IComputeDevice OpenDevice()
    {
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
