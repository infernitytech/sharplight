using System.Diagnostics;
using Sharplight.Distributed.Transport;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// Pipeline-parallel generation with every link (coordinator to workers, worker to worker) on the RDMA transport over the in-process fabric:
/// the same tokens and logits as one CPU device, and a killed worker fails the next step promptly.
/// </summary>
[Collection("Workers")]
public class RdmaPipelineTests
{
    private const string Prompt = "The capital of France is";

    private static RdmaSegmentTransport Transport() => new(new RdmaSegmentTransportOptions { SlotBytes = 16 << 10 }, new FakeRdmaProvider());

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void TwoRemoteStagesOverRdmaMatchOneDevice(bool peerForwarding)
    {
        string path = TestModels.Require(TestModels.SmolLm);
        float[][] reference;
        int[] expected;
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        using (var decoder = single.CreateBatchDecoder(1, 256))
        {
            (expected, reference) = TestModels.Greedy(decoder, single, Prompt, 8);
        }

        using var w1 = TestModels.StartWorker(path, o => o.Transport = Transport());
        using var w2 = TestModels.StartWorker(path, o => o.Transport = Transport());
        var options = TestModels.Options(w1, w2);
        options.PeerForwarding = peerForwarding;
        options.Transport = Transport();
        using var provider = new RemoteExecutionProvider(options);
        var remote = provider.OpenAll();
        try
        {
            using var local = TestModels.Cpu();
            using var split = TestModels.Load(path, [local, .. remote]);
            using var decoder = split.CreateBatchDecoder(1, 256);
            var (tokens, logits) = TestModels.Greedy(decoder, split, Prompt, 8);
            Assert.Equal(expected, tokens);
            Assert.True(TestModels.MaxDifference(reference, logits) < 1e-3f, $"logits differ by {TestModels.MaxDifference(reference, logits)}");
            Assert.All(remote, d => Assert.True(d.Statistics.Executions > 0));
        }
        finally
        {
            foreach (var device in remote)
            {
                device.Dispose();
            }
        }
    }

    [Fact]
    public void KilledWorkerFailsTheNextStepPromptly()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        var w1 = TestModels.StartWorker(path, o => o.Transport = Transport());
        using var w2 = TestModels.StartWorker(path, o => o.Transport = Transport());
        var options = TestModels.Options(w1, w2);
        options.Transport = Transport();
        using var provider = new RemoteExecutionProvider(options);
        var remote = provider.OpenAll();
        try
        {
            using var local = TestModels.Cpu();
            using var split = TestModels.Load(path, [local, .. remote]);
            using var decoder = split.CreateBatchDecoder(1, 256);
            TestModels.Greedy(decoder, split, Prompt, 3);
            w1.Dispose();
            var watch = Stopwatch.StartNew();
            Assert.Throws<SegmentWorkerException>(() => TestModels.Greedy(decoder, split, Prompt, 3));
            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(10), $"the failure took {watch.Elapsed}");
        }
        finally
        {
            foreach (var device in remote)
            {
                device.Dispose();
            }
        }

        SpinWait.SpinUntil(() => w2.Connections == 0, TimeSpan.FromSeconds(5));
        Assert.Equal(0, w2.Connections);
    }

    [Fact]
    public async Task FailedHandshakeDoesNotStopTheWorker()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        using var worker = TestModels.StartWorker(path, o => o.Transport = Transport());
        var withoutRdma = new RdmaSegmentTransport(new RdmaSegmentTransportOptions(), new FakeRdmaProvider(available: false));
        await Assert.ThrowsAsync<IOException>(() => withoutRdma.ConnectAsync(worker.Endpoint, TestContext.Current.CancellationToken));
        using var connection = await Transport().ConnectAsync(worker.Endpoint, TestContext.Current.CancellationToken);
        Assert.IsType<RdmaSegmentConnection>(connection);
    }
}
