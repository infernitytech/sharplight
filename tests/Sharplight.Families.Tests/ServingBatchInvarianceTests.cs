using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Tests;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Serving batch invariance (#1453, <see cref="LlmLoadOptions.BatchInvariant"/>): a sequence's logits must not depend on what else runs in
/// the same step. One multi-sequence decoder prefills slot 0's 12-token prompt alone and then again in one step with other slots' prompts
/// (12 + 2s tokens), and decodes one row of slot 0 alone and next to the other slots' rows (prompts prefilled in steps of their own).
/// Without the option the prompt step's attention form followed the step (split-K decoding for 12 rows alone, flash attention for 26 rows
/// together; the decode key splits followed the step's rows) and so did the row norm's reduction order above the SM count: Qwen3-8B-FP4 moved
/// by 2.84 (2 sequences) / 1.55 (16). What is left are matmul forms chosen by the row count: the Q8_0 output head (the f32 matvec for one row,
/// the integer-dot matvec for 2-8, the int8 GEMM above; 2-4e-3, #1471), and for Qwen3-8B-FP8 its FP8 products (the skinny GEMM below 9 rows,
/// E4M3 activations above; 0.3-0.5, #1472), so the FP8 checkpoint is not checked here yet. Skips when the checkpoint is absent.
/// </summary>
public class ServingBatchInvarianceTests(ITestOutputHelper output)
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>
    /// Checkpoints (folder names under <c>~/models/hfsnap</c> or <c>~/models/hf</c>), the sequence counts of the shared steps and the largest
    /// logit difference allowed (the output head's row forms).
    /// </summary>
    public static TheoryData<string, int, double> Cases() => new()
    {
        { "Qwen3-8B-FP4", 2, 1e-2 },
        { "Qwen3-8B-FP4", 5, 1e-2 },
        { "Qwen3-8B-FP4", 16, 1e-2 },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void SequenceLogits_DoNotDependOnTheStep(string checkpoint, int sequences, double tolerance)
    {
        string? path = new[] { "hfsnap", "hf" }.Select(d => Path.Combine(Home, "models", d, checkpoint)).FirstOrDefault(ModelFiles.HasWeights);
        if (path is null)
        {
            Assert.Skip($"{checkpoint} not present");
        }

        IExecutionProvider provider = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() == VulkanProvider.ProviderName
            ? new VulkanProvider()
            : new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, $"{provider.Name} is not available");
        var devices = provider.GetDevices();
        var info = devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices[0];
        using var device = provider.OpenDevice(info);
        var ct = TestContext.Current.CancellationToken;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = path,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = 256,
            MaxBatchTokens = 512,
            DeviceSampling = false,
            BatchInvariant = true,
        }, cancellationToken: ct));
        var rng = new Random(5);
        int[][] prompts = [.. Enumerable.Range(0, sequences).Select(s => Enumerable.Range(0, 12 + 2 * s).Select(_ => rng.Next(100, 20000)).ToArray())];
        int[] next = [.. Enumerable.Range(0, sequences).Select(_ => rng.Next(100, 20000))];
        using var decoder = model.CreateBatchDecoder(sequences, null, null, null, null, 0, null, false, singleSlotSession: false);

        void ResetAll()
        {
            for (int s = 0; s < sequences; s++)
            {
                decoder.Reset(s);
            }
        }

        // Slot 0's prompt alone, then its decode row alone.
        ResetAll();
        float[] promptAlone = decoder.Step([new SequenceInput(0, prompts[0])])[0].ToArray();
        float[] decodeAlone = decoder.Step([new SequenceInput(0, next.AsMemory(0, 1))])[0].ToArray();

        // All prompts in one step.
        ResetAll();
        float[] promptShared = decoder.Step([.. Enumerable.Range(0, sequences).Select(s => new SequenceInput(s, prompts[s]))])[0].ToArray();

        // Prompts in steps of their own, then one decode step of every slot.
        ResetAll();
        for (int s = 0; s < sequences; s++)
        {
            decoder.Step([new SequenceInput(s, prompts[s])]);
        }

        float[] decodeShared = decoder.Step([.. Enumerable.Range(0, sequences).Select(s => new SequenceInput(s, next.AsMemory(s, 1)))])[0].ToArray();

        static double MaxDiff(float[] a, float[] b)
        {
            double d = 0;
            for (int i = 0; i < a.Length; i++)
            {
                d = Math.Max(d, Math.Abs(a[i] - b[i]));
            }

            return d;
        }

        double prompt = MaxDiff(promptAlone, promptShared), decode = MaxDiff(decodeAlone, decodeShared);
        output.WriteLine($"{checkpoint}, {sequences} sequences: prompt step max |d| {prompt:G3}, decode step max |d| {decode:G3}");
        Assert.InRange(prompt, 0, tolerance);
        Assert.InRange(decode, 0, tolerance);
    }
}
