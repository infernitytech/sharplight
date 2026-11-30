namespace Sharplight.Distributed.Tests;

/// <summary>
/// Two decoders (micro-batches) over one worker: their segments run on lanes of their own (<c>SegmentWorkerOptions.ConcurrentSegments</c>),
/// so steps sent from two threads at once execute side by side and give what each decoder gives alone.
/// </summary>
public class ConcurrentSegmentsTests
{
    private static readonly string[] Prompts = ["The capital of France is", "Once upon a time, in a small village,"];

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TwoDecodersOverOneWorkerMatchOneDevice(bool concurrent)
    {
        string path = TestModels.Require(TestModels.SmolLm);
        const int count = 8;
        var expected = new int[Prompts.Length][];
        var reference = new float[Prompts.Length][][];
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        using (var decoder = single.CreateBatchDecoder(1, 256))
        {
            for (int i = 0; i < Prompts.Length; i++)
            {
                (expected[i], reference[i]) = TestModels.Greedy(decoder, single, Prompts[i], count);
            }
        }

        using var worker = TestModels.StartWorker(path, o => o.ConcurrentSegments = concurrent);
        using var provider = new RemoteProvider(TestModels.Options(worker));
        var remote = provider.OpenAll();
        try
        {
            using var model = TestModels.Load(path, remote);
            var decoders = Prompts.Select(_ => model.CreateBatchDecoder(1, 256)).ToArray();
            try
            {
                var results = new (int[] Tokens, float[][] Logits)[Prompts.Length];
                using var start = new Barrier(Prompts.Length);
                var threads = Enumerable.Range(0, Prompts.Length).Select(i => new Thread(() =>
                {
                    start.SignalAndWait();
                    results[i] = TestModels.Greedy(decoders[i], model, Prompts[i], count);
                })).ToArray();
                foreach (var thread in threads)
                {
                    thread.Start();
                }

                foreach (var thread in threads)
                {
                    thread.Join();
                }

                for (int i = 0; i < Prompts.Length; i++)
                {
                    Assert.Equal(expected[i], results[i].Tokens);
                    float difference = TestModels.MaxDifference(reference[i], results[i].Logits);
                    Assert.True(difference < 1e-3f, $"decoder {i}: logits differ by {difference}");
                }

                Assert.Equal(1, worker.Connections);
            }
            finally
            {
                foreach (var decoder in decoders)
                {
                    decoder.Dispose();
                }
            }
        }
        finally
        {
            foreach (var device in remote)
            {
                device.Dispose();
            }
        }
    }
}
