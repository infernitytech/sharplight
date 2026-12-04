using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A warm decode step on the CPU provider allocates (almost) no managed memory on the calling thread (#1525): the parallel loops reuse their
/// thread jobs, symbolic dimensions evaluate without closures, outputs are read without shape arrays and
/// <see cref="CompiledModel"/> runs without LINQ. Before, one SmolLM2-135M step allocated 417-555 KB (one job with its counter array per
/// parallel loop). Real model (skipped when the file is missing).
/// </summary>
[Collection("RealModel")]
public class CpuDecodeAllocationTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf");
    private static readonly int[] s_prompt = [504, 3575, 282, 4649, 314];

    [Theory]
    [InlineData(1, true)]
    [InlineData(1, false)]
    [InlineData(4, false)]
    public void Warm_decode_steps_allocate_almost_nothing(int slots, bool singleSlotSession)
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        var cpu = TestHost.Providers.Discover().First(x => x.Provider.Name == "cpu").Provider;
        using var device = cpu.OpenDevice(TestHost.DefaultDevice(cpu)!);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader,
            new LlmLoadOptions { ModelPath = ModelPath, Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = 32 }, TestContext.Current.CancellationToken));
        using var decoder = model.CreateBatchDecoder(slots, 256, null, null, null, 0, null, false, singleSlotSession: singleSlotSession);
        var inputs = new SequenceInput[slots];
        var next = new int[slots][];
        for (int s = 0; s < slots; s++)
        {
            inputs[s] = new SequenceInput(s, s_prompt);
            next[s] = new int[1];
        }

        void Step()
        {
            var logits = decoder.Step(inputs);
            for (int s = 0; s < slots; s++)
            {
                var row = logits[s].Span;
                int best = 0;
                for (int k = 1; k < row.Length; k++)
                {
                    if (row[k] > row[best])
                    {
                        best = k;
                    }
                }

                next[s][0] = best;
                inputs[s] = new SequenceInput(s, next[s]);
            }
        }

        for (int i = 0; i < 5; i++)
        {
            Step();
        }

        const int Steps = 20;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < Steps; i++)
        {
            Step();
        }

        long perStep = (GC.GetAllocatedBytesForCurrentThread() - before) / Steps;
        TestContext.Current.TestOutputHelper?.WriteLine($"{slots} slot(s), single-slot session {singleSlotSession}: {perStep:N0} B per warm decode step");
        Assert.True(perStep < 4096, $"a warm CPU decode step allocated {perStep:N0} B (417-555 KB before #1525)");
    }
}
