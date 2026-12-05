using System.Diagnostics;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// Pipeline-parallel generation over segment workers on loopback (in this process, CPU devices): the tokens and logits equal a single
/// CPU run; worker failures fail the next step promptly and cleanly.
/// </summary>
[Collection("Workers")]
public class RemotePipelineTests
{
    private const string Prompt = "The capital of France is";

    public static TheoryData<string, bool> Models => new()
    {
        { "smollm", true },
        { "smollm", false },
        { "deepseek", true },
        { "hybrid", true },
    };

    private static string PathOf(string model) => model switch
    {
        "smollm" => TestModels.SmolLm,
        "deepseek" => TestModels.TinyDeepSeek,
        _ => TestModels.TinyHybrid,
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void LocalAndTwoRemoteStagesMatchOneDevice(string model, bool peerForwarding)
    {
        string path = TestModels.Require(PathOf(model));
        float[][] reference;
        int[] expected;
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        using (var decoder = single.CreateBatchDecoder(1, 256))
        {
            (expected, reference) = TestModels.Greedy(decoder, single, Prompt, 8);
        }

        using var w1 = TestModels.StartWorker(path);
        using var w2 = TestModels.StartWorker(path);
        var options = TestModels.Options(w1, w2);
        options.PeerForwarding = peerForwarding;
        using var provider = new RemoteProvider(options);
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
            Assert.Equal(1, w1.Connections);
        }
        finally
        {
            foreach (var device in remote)
            {
                device.Dispose();
            }
        }
    }

    [Theory]
    [InlineData(BoundaryPrecision.Float16, true)]
    [InlineData(BoundaryPrecision.Float16, false)]
    [InlineData(BoundaryPrecision.BFloat16, true)]
    public void NarrowBoundaryValuesHalveTheBytesAndStayClose(BoundaryPrecision precision, bool peerForwarding)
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

        using var w1 = TestModels.StartWorker(path);
        using var w2 = TestModels.StartWorker(path);
        long[] Run(BoundaryPrecision boundary, out int[] tokens, out float[][] logits)
        {
            var options = TestModels.Options(w1, w2);
            options.PeerForwarding = peerForwarding;
            options.BoundaryPrecision = boundary;
            using var provider = new RemoteProvider(options);
            var remote = provider.OpenAll();
            try
            {
                using var local = TestModels.Cpu();
                using var split = TestModels.Load(path, [local, .. remote]);
                using var decoder = split.CreateBatchDecoder(1, 256);
                foreach (var device in remote)
                {
                    device.ResetStatistics();
                }

                (tokens, logits) = TestModels.Greedy(decoder, split, Prompt, 8);
                return [.. remote.Select(d => d.Statistics.BytesSent + d.Statistics.BytesReceived)];
            }
            finally
            {
                foreach (var device in remote)
                {
                    device.Dispose();
                }
            }
        }

        var wide = Run(BoundaryPrecision.Float32, out var wideTokens, out _);
        var narrow = Run(precision, out var tokens, out var logits);
        Assert.Equal(expected, wideTokens);
        // Greedy decoding of a confident prompt is robust to 16-bit activations between the stages. The logits move by up to ~1.3
        // (of ~20): SmolLM2's residual stream carries values in the hundreds, whose 16-bit rounding the last stage's norm passes on.
        Assert.Equal(expected, tokens);
        float difference = TestModels.MaxDifference(reference, logits);
        Assert.True(difference > 0 && difference < 3f, $"logits differ by {difference}");
        // The first worker's traffic is the hidden rows in and out: it carries about half the bytes.
        Assert.True(narrow[0] < wide[0] * 0.6, $"{narrow[0]} bytes vs {wide[0]} in f32");
    }

    [Fact]
    public void AllStagesRemoteWithSeveralSequences()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        int[] expected;
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        using (var decoder = single.CreateBatchDecoder(4, 256))
        {
            expected = TestModels.Greedy(decoder, single, Prompt, 6, slot: 2).Tokens;
        }

        using var w1 = TestModels.StartWorker(path);
        using var w2 = TestModels.StartWorker(path);
        using var provider = new RemoteProvider(TestModels.Options(w1, w2));
        var remote = provider.OpenAll();
        try
        {
            using var split = TestModels.Load(path, remote);
            using var decoder = split.CreateBatchDecoder(4, 256);
            Assert.Equal(expected, TestModels.Greedy(decoder, split, Prompt, 6, slot: 2).Tokens);
            Assert.Equal(expected, TestModels.Greedy(decoder, split, Prompt, 6, slot: 0).Tokens);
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
    public void SessionGeneratesTheSameText()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        var options = new TextGenerationOptions { MaxTokens = 10, Sampling = SamplingOptions.Greedy };
        string expected;
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        using (var session = single.CreateSession())
        {
            expected = string.Concat(new Generator(session, single.Tokenizer).Generate(Prompt, options).Select(t => t.Text));
        }

        using var worker = TestModels.StartWorker(path);
        using var provider = new RemoteProvider(TestModels.Options(worker));
        var remote = provider.OpenAll();
        try
        {
            using var local = TestModels.Cpu();
            using var split = TestModels.Load(path, [local, .. remote]);
            using var session = split.CreateSession();
            Assert.Equal(expected, string.Concat(new Generator(session, split.Tokenizer).Generate(Prompt, options).Select(t => t.Text)));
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
        var w1 = TestModels.StartWorker(path);
        using var w2 = TestModels.StartWorker(path);
        using var provider = new RemoteProvider(TestModels.Options(w1, w2));
        var remote = provider.OpenAll();
        try
        {
            using var local = TestModels.Cpu();
            using var split = TestModels.Load(path, [local, .. remote]);
            using var decoder = split.CreateBatchDecoder(1, 256);
            TestModels.Greedy(decoder, split, Prompt, 3);
            w1.Dispose();
            var watch = Stopwatch.StartNew();
            var error = Assert.Throws<SegmentWorkerException>(() => TestModels.Greedy(decoder, split, Prompt, 3));
            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(10), $"the failure took {watch.Elapsed}");
            Assert.Contains(w1.Endpoint.ToString(), error.Message + error.Worker);
            // The pipeline stays failed: the next step fails at once instead of waiting.
            watch.Restart();
            Assert.Throws<SegmentWorkerException>(() => TestModels.Greedy(decoder, split, Prompt, 1));
            Assert.True(watch.Elapsed < TimeSpan.FromSeconds(1));
        }
        finally
        {
            foreach (var device in remote)
            {
                device.Dispose();
            }
        }

        // The surviving worker released the failed pipeline's segments with the connection.
        SpinWait.SpinUntil(() => w2.Connections == 0, TimeSpan.FromSeconds(5));
        Assert.Equal(0, w2.Connections);
    }

    [Fact]
    public void WorkersResolveTheCoordinatorsSplitWeights()
    {
        // A coordinator device with a largest weight buffer (Vulkan without sparse binding) splits every larger weight into row ranges before
        // placement (WeightSplitting, #747), the remote stages' included: SmolLM2's gate / up / down [1536, 576] Q8_0 (940 KB) into two pieces,
        // the tied embedding table into ~50. The workers read the pieces by name from their own copy of the model (#1529).
        string path = TestModels.Require(TestModels.SmolLm);
        float[][] reference;
        int[] expected;
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        using (var decoder = single.CreateBatchDecoder(1, 256))
        {
            (expected, reference) = TestModels.Greedy(decoder, single, Prompt, 8);
        }

        using var w1 = TestModels.StartWorker(path);
        using var w2 = TestModels.StartWorker(path);
        using var provider = new RemoteProvider(TestModels.Options(w1, w2));
        var remote = provider.OpenAll();
        try
        {
            using var local = new LargestBufferDevice(TestModels.Cpu(), 600_000);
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
    public void CoordinatorSplitsWeightsForAWorkersLargestBuffer()
    {
        // The reverse of #1529 (#1561): the worker's device has a largest weight buffer (a phone's Vulkan without sparse binding), the
        // coordinator's own device none. The worker reports the limit in its hello and the remote device returns it, so the coordinator's
        // placement sees it: its graph splits SmolLM2's larger weights into row ranges the worker resolves, and the automatic rows per pass
        // are bounded by the worker's buffer too (LlmModel). The worker's device refuses any weight that does not fit, as the real one would.
        string path = TestModels.Require(TestModels.SmolLm);
        float[][] reference;
        int[] expected;
        using (var cpu = TestModels.Cpu())
        using (var single = TestModels.Load(path, [cpu]))
        using (var decoder = single.CreateBatchDecoder(1, 256))
        {
            (expected, reference) = TestModels.Greedy(decoder, single, Prompt, 8);
        }

        const long largest = 600_000;
        using var worker = TestModels.StartWorker(path, o => o.Devices = [new DeviceSlot { Device = new LargestBufferDevice(TestModels.Cpu(), largest, enforce: true), MemoryLimit = TestModels.MemoryLimit }]);
        using var provider = new RemoteProvider(TestModels.Options(worker));
        var remote = provider.OpenAll();
        try
        {
            Assert.Equal(largest, Assert.Single(remote).LargestWeightBuffer);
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

    /// <summary>
    /// A device whose weight buffers hold at most <paramref name="largest"/> bytes (otherwise the wrapped one); with <paramref name="enforce"/>
    /// it refuses to compile a segment holding a larger weight.
    /// </summary>
    private sealed class LargestBufferDevice(IComputeDevice inner, long largest, bool enforce = false) : IComputeDevice
    {
        public DeviceInfo Info => inner.Info;

        public long AvailableMemory => inner.AvailableMemory;

        public long LargestWeightBuffer => largest;

        public OpSupport Supports(Graph.Node node) => inner.Supports(node);

        public ICompiledSegment Compile(GraphSegment segment, CompileOptions options)
        {
            if (enforce && segment.Weights.Select(v => v.Weight).FirstOrDefault(w => w is not null && w.ByteSize > largest) is { } oversized)
            {
                throw new InvalidOperationException($"weight {oversized} ({oversized.ByteSize} B) exceeds the largest buffer ({largest} B)");
            }

            return inner.Compile(segment, options);
        }

        public void Dispose() => inner.Dispose();
    }

    [Fact]
    public void WorkerWithAnotherModelIsRefused()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        string other = TestModels.Require(TestModels.TinyDeepSeek);
        using var worker = TestModels.StartWorker(other);
        using var provider = new RemoteProvider(TestModels.Options(worker));
        var remote = provider.OpenAll();
        try
        {
            using var local = TestModels.Cpu();
            var error = Assert.Throws<SegmentWorkerException>(() =>
            {
                using var split = TestModels.Load(path, [local, .. remote]);
                using var decoder = split.CreateBatchDecoder(1, 256);
            });
            Assert.Contains("model", error.Message, StringComparison.OrdinalIgnoreCase);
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
    public void WorkerWithChangedWeightsIsRefused()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        var definition = TestModels.Loader.Build(TestModels.Loader.Open(path));
        // The same model with one stored weight of the last layer altered (a different revision or a damaged copy). Weights the importer
        // derives (permuted q/k projections) are checked by metadata only unless WeightVerification.Full.
        var victim = definition.Weights["layers.29.mlp.down.weight"];
        var data = victim.ReadArray();
        data[0] ^= 0xFF;
        var weights = new Dictionary<string, WeightInfo>(definition.Weights)
        {
            [victim.Name] = new WeightInfo { Name = victim.Name, Type = victim.Type, Shape = victim.Shape, Source = new MemoryWeightSource(data), InputOrder = victim.InputOrder },
        };
        var altered = new ModelDefinition
        {
            Architecture = definition.Architecture,
            Name = definition.Name,
            Weights = weights,
            Graphs = definition.Graphs,
            States = definition.States,
            Properties = definition.Properties,
            SourceMetadata = definition.SourceMetadata,
        };
        using var worker = TestModels.StartWorker(path, definition: altered);
        using var provider = new RemoteProvider(TestModels.Options(worker));
        var remote = provider.OpenAll();
        try
        {
            using var local = TestModels.Cpu();
            var error = Assert.Throws<SegmentWorkerException>(() =>
            {
                using var split = TestModels.Load(path, [local, .. remote]);
                using var decoder = split.CreateBatchDecoder(1, 256);
            });
            Assert.Contains("differ", error.Message, StringComparison.OrdinalIgnoreCase);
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
    public void PlacementWeightsWorkersByFreeMemory()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        // Two workers whose CPU devices are capped at 3 GiB and 1 GiB: the larger takes about three times the layers.
        using var big = TestModels.StartWorker(path, o => o.Devices = [new DeviceSlot { Device = TestModels.Cpu(), MemoryLimit = 3L << 30 }]);
        using var small = TestModels.StartWorker(path, o => o.Devices = [new DeviceSlot { Device = TestModels.Cpu(), MemoryLimit = 1L << 30 }]);
        using var provider = new RemoteProvider(TestModels.Options(big, small));
        var remote = provider.OpenAll();
        try
        {
            Assert.InRange(remote[0].GetMemoryInfo().Available, 2.5 * (1L << 30), 3L << 30);
            var graph = TestModels.Loader.Build(TestModels.Loader.Open(path)).Graph(WellKnown.DecodeGraph);
            var plan = PlacementPlanner.Plan(graph, new PlacementOptions
            {
                Devices = [.. remote.Select(d => new DeviceSlot { Device = d })],
                DeviceReserveBytes = 0,
                Compile = new CompileOptions { MaxTokens = 32, ContextLength = 256 },
            });
            double ratio = (double)plan.BytesPerSlot[0] / plan.BytesPerSlot[1];
            Assert.InRange(ratio, 2.0, 4.5);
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
