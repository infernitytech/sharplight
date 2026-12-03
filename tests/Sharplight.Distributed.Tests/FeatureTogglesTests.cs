using Sharplight.Distributed.Protocol;
using Sharplight.Distributed.Transport;
using Sharplight.Distributed.Worker;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// A coordinator's feature toggles on their way to a worker. Toggles are process-wide and coordinator and worker share this process, so each
/// end is tested against the protocol, and no other test runs meanwhile (every coordinator would send the toggles set here).
/// </summary>
[Collection("FeatureToggles")]
public class FeatureTogglesTests
{
    private static string NewName() => "SHARPLIGHT_TEST_" + Guid.NewGuid().ToString("N").ToUpperInvariant();

    [Fact]
    public void CodecKeepsMachineLocalTogglesAtHome()
    {
        var toggles = new Dictionary<string, string> { ["no_dual"] = "1", ["DUMP_KERNELS"] = "/tmp/x", ["SHARPLIGHT_VK_DEVICES"] = "1", ["GEMM_MACROS"] = "A=1" };
        Assert.Equal(["SHARPLIGHT_GEMM_MACROS", "SHARPLIGHT_NO_DUAL"], FeatureTogglesCodec.Shared(toggles).Keys.Order(StringComparer.Ordinal));
        var w = new PayloadWriter();
        FeatureTogglesCodec.Write(w, toggles);
        var read = FeatureTogglesCodec.Read(new PayloadReader(w.WrittenSpan.ToArray()));
        Assert.Equal(2, read.Count);
        Assert.Equal("A=1", read["SHARPLIGHT_GEMM_MACROS"]);
    }

    [Fact]
    public async Task OpeningADeviceSendsTheToggles()
    {
        string first = NewName();
        var transport = new TcpSegmentTransport();
        using var listener = transport.Listen(new SegmentEndpoint("127.0.0.1", 0));
        var received = new List<Dictionary<string, string>>();
        var worker = Task.Run(async () =>
        {
            using var connection = await listener.AcceptAsync(CancellationToken.None);
            connection.Receive();
            var ack = new PayloadWriter().UInt32(SegmentProtocol.Magic).Int32(SegmentProtocol.Version);
            Info().Write(ack);
            connection.Send(FrameKind.HelloAck, 0, ack.WrittenSpan);
            while (true)
            {
                var frame = connection.Receive();
                if (frame.Kind == FrameKind.Ping)
                {
                    connection.Send(FrameKind.Pong, frame.RequestId, []);
                }
                else if (frame.Kind == FrameKind.FeatureToggles)
                {
                    received.Add(FeatureTogglesCodec.Read(new PayloadReader(frame.Payload)));
                    connection.Send(FrameKind.Ack, frame.RequestId, []);
                }
                else if (frame.Kind == FrameKind.MemoryRequest)
                {
                    connection.Send(FrameKind.MemoryReply, frame.RequestId, new PayloadWriter().Int32(0).WrittenSpan);
                    return;
                }
            }
        }, TestContext.Current.CancellationToken);
        try
        {
            using var provider = new RemoteProvider(new RemoteSegmentOptions { Workers = [listener.LocalEndpoint.ToString()] });
            var device = Assert.Single(provider.GetDevices());
            FeatureToggles.Set(first, "1");
            FeatureToggles.Set("EXPERT_TRACE", "");
            using var remote = (RemoteComputeDevice)provider.OpenDevice(device);
            Assert.Equal("1", Assert.Single(received)[first]);
            Assert.DoesNotContain("SHARPLIGHT_EXPERT_TRACE", received[0].Keys);
            Assert.Equal(0, remote.GetMemoryInfo().Total);
            await worker;
        }
        finally
        {
            FeatureToggles.Set(first, null);
            FeatureToggles.Set("EXPERT_TRACE", null);
        }
    }

    [Fact]
    public async Task AToggleSetLaterIsSentOnce()
    {
        string first = NewName();
        string second = NewName();
        using var worker = StartWorker();
        using var connection = await WorkerConnection.OpenAsync(new TcpSegmentTransport(), worker.Endpoint, new RemoteSegmentOptions(), TestContext.Current.CancellationToken);
        try
        {
            connection.SendFeatureToggles(TestContext.Current.CancellationToken);
            long idle = connection.BytesSent;
            FeatureToggles.Set(first, "1");
            connection.SendFeatureToggles(TestContext.Current.CancellationToken);
            long sent = connection.BytesSent;
            Assert.True(sent > idle + first.Length);
            FeatureToggles.Set(second, "2");
            connection.SendFeatureToggles(TestContext.Current.CancellationToken);
            Assert.InRange(connection.BytesSent - sent, second.Length, (2 * second.Length) - 1);
        }
        finally
        {
            FeatureToggles.Set(first, null);
            FeatureToggles.Set(second, null);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AWorkerAppliesTogglesUnlessItIgnoresThem(bool accept)
    {
        string name = NewName();
        using var worker = StartWorker(accept);
        using var connection = await WorkerConnection.OpenAsync(new TcpSegmentTransport(), worker.Endpoint, new RemoteSegmentOptions(), TestContext.Current.CancellationToken);
        try
        {
            Send(connection, name, "1");
            Assert.Equal(accept ? "1" : null, FeatureToggles.Peek(name));
        }
        finally
        {
            FeatureToggles.Set(name, null);
        }
    }

    [Fact]
    public async Task AWorkerRefusesAToggleItAlreadyReadDifferently()
    {
        string name = NewName();
        Assert.Null(FeatureToggles.Read(name));
        using var worker = StartWorker();
        using var connection = await WorkerConnection.OpenAsync(new TcpSegmentTransport(), worker.Endpoint, new RemoteSegmentOptions(), TestContext.Current.CancellationToken);
        var error = Assert.Throws<SegmentWorkerException>(() => Send(connection, name, "1"));
        Assert.True(error.WorkerAlive);
        Assert.Contains(name, error.Message, StringComparison.Ordinal);
        Assert.Null(connection.Fault);
        Assert.Null(FeatureToggles.Peek(name));
    }

    private static void Send(WorkerConnection connection, string name, string value)
    {
        var w = new PayloadWriter();
        FeatureTogglesCodec.Write(w, new Dictionary<string, string> { [name] = value });
        Assert.Equal(FrameKind.Ack, connection.Call(FrameKind.FeatureToggles, w.WrittenSpan, TimeSpan.FromSeconds(30)).Kind);
    }

    private static SegmentWorker StartWorker(bool accept = true)
    {
        var model = new ModelDefinition
        {
            Architecture = "none",
            Name = "empty",
            Weights = new Dictionary<string, WeightInfo>(),
            Graphs = new Dictionary<string, ComputeGraph>(),
        };
        return TestModels.StartWorker("", options => options.AcceptFeatureToggles = accept, model);
    }

    private static SegmentWorkerInfo Info() => new()
    {
        Name = "fake",
        InstanceId = "x",
        ModelName = "m",
        Architecture = "a",
        Version = "0",
        Devices = [new SegmentWorkerDevice("cpu", "cpu", DeviceKind.Cpu, 1L << 30, 1L << 30, false)],
        Features = new HashSet<string>(),
    };
}
