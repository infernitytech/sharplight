using System.Globalization;
using Sharplight.Distributed.Protocol;
using Sharplight.Distributed.Transport;
using Sharplight.Distributed.Worker;
using Sharplight.Tests;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// Buffer ownership of the segment protocol (#1516, docs/api/buffers.md): received payloads, request and reply writers, forwarded values and
/// the peer mailbox rent from the connection's <see cref="BufferPool"/> and give everything back once a message is consumed; one segment
/// step's send + receive over loopback TCP allocates no payload-sized arrays.
/// </summary>
[Collection("Workers")]
public class BufferOwnershipTests
{
    private static readonly SegmentEndpoint Loopback = new("127.0.0.1", 0);

    private static async Task<(ISegmentConnection Client, ISegmentConnection Server)> PairAsync(ISegmentTransport transport)
    {
        using var listener = transport.Listen(Loopback);
        var accept = listener.AcceptAsync(TestContext.Current.CancellationToken);
        var client = await transport.ConnectAsync(listener.LocalEndpoint, TestContext.Current.CancellationToken);
        return (client, await accept);
    }

    [Fact]
    public async Task TcpFramesGoBackToThePool()
    {
        var pool = new CountingBufferPool();
        var (client, server) = await PairAsync(new TcpSegmentTransport(new TcpSegmentTransportOptions { BufferPool = pool }));
        using (client)
        using (server)
        {
            Assert.Same(pool, server.Pool);
            foreach (int size in (int[])[0, 1, 4096, 300 << 10])
            {
                var payload = new byte[size];
                Random.Shared.NextBytes(payload);
                var send = Task.Run(() => client.Send(FrameKind.Execute, (uint)size, payload), TestContext.Current.CancellationToken);
                using (var frame = server.Receive())
                {
                    await send;
                    Assert.True(frame.Payload.Span.SequenceEqual(payload));
                    Assert.Equal(size > 0 ? 1 : 0, pool.Outstanding);
                }

                Assert.Equal(0, pool.Outstanding);
            }
        }

        Assert.True(pool.Rented > 0);
        Assert.Equal(0, pool.Outstanding);
    }

    [Fact]
    public async Task RdmaFramesGoBackToThePool()
    {
        var pool = new CountingBufferPool();
        var options = new RdmaSegmentTransportOptions { SlotBytes = 4096, SendSlots = 4, ReceiveSlots = 8 };
        options.Bootstrap.BufferPool = pool;
        var (client, server) = await PairAsync(new RdmaSegmentTransport(options, new FakeRdmaProvider(true)));
        using (client)
        using (server)
        {
            Assert.IsType<RdmaSegmentConnection>(server);
            foreach (int size in (int[])[0, 100, 3 * 4096 + 7])
            {
                var payload = new byte[size];
                Random.Shared.NextBytes(payload);
                var send = Task.Run(() => client.Send(FrameKind.Execute, 1, payload), TestContext.Current.CancellationToken);
                using (var frame = server.Receive())
                {
                    await send;
                    Assert.True(frame.Payload.Span.SequenceEqual(payload));
                }

                Assert.Equal(0, pool.Outstanding);
            }
        }

        Assert.Equal(0, pool.Outstanding);
    }

    [Fact]
    public void PayloadWritersGoBackToThePool()
    {
        var pool = new CountingBufferPool();
        using (var w = new PayloadWriter(16, pool))
        {
            w.Int32(1).Bytes(new byte[5000]).String("x");
            Assert.Equal(1, pool.Outstanding);
        }

        Assert.Equal(0, pool.Outstanding);
        Assert.True(pool.Rented >= 2, "the writer grew through the pool");
    }

    [Fact]
    public void MailboxReturnsDroppedAndTakenValues()
    {
        var pool = new CountingBufferPool();
        var mailbox = new PeerMailbox();
        long tag = mailbox.Register();
        PooledBuffer<byte> Value(byte fill)
        {
            var buffer = pool.Rent<byte>(64);
            buffer.Span.Fill(fill);
            return buffer;
        }

        var stale = Value(1);
        mailbox.Post(tag, 0, stale.Memory, stale, null, null);
        var current = Value(2);
        mailbox.Post(tag, 1, current.Memory, current, null, null);
        var unknown = Value(3);
        mailbox.Post(tag + 100, 1, unknown.Memory, unknown, null, null);
        Assert.True(unknown.IsDisposed, "a value for an unknown tag is dropped");
        using (var taken = mailbox.Take(tag, 1, TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken))
        {
            Assert.True(stale.IsDisposed, "the value of an earlier execution is dropped");
            Assert.Equal(2, taken.Data.Span[0]);
        }

        Assert.True(current.IsDisposed);
        var queued = Value(4);
        mailbox.Post(tag, 2, queued.Memory, queued, null, null);
        mailbox.Unregister(tag);
        Assert.True(queued.IsDisposed, "unregistering drops the queued values");
        Assert.Equal(0, pool.Outstanding);
    }

    /// <summary>A whole pipeline over two workers (peer forwarding on): every frame, writer and forwarded value is back in the pools afterwards.</summary>
    [Fact]
    public void PipelineReturnsEveryBufferToThePools()
    {
        string path = TestModels.Require(TestModels.SmolLm);
        var workerPool = new CountingBufferPool();
        var coordinatorPool = new CountingBufferPool();
        static ISegmentTransport Tcp(BufferPool pool) => new TcpSegmentTransport(new TcpSegmentTransportOptions { BufferPool = pool });
        int[] tokens;
        using (var w1 = TestModels.StartWorker(path, o => o.Transport = Tcp(workerPool)))
        using (var w2 = TestModels.StartWorker(path, o => o.Transport = Tcp(workerPool)))
        {
            var options = TestModels.Options(w1, w2);
            options.PeerForwarding = true;
            options.Transport = Tcp(coordinatorPool);
            using var provider = new RemoteProvider(options);
            var remote = provider.OpenAll();
            try
            {
                using var local = TestModels.Cpu();
                using var split = TestModels.Load(path, [local, .. remote]);
                using var decoder = split.CreateBatchDecoder(1, 256);
                (tokens, _) = TestModels.Greedy(decoder, split, "The capital of France is", 4);
            }
            finally
            {
                foreach (var device in remote)
                {
                    device.Dispose();
                }
            }
        }

        Assert.Equal(4, tokens.Length);
        Assert.True(workerPool.Rented > 0 && coordinatorPool.Rented > 0);
        // The workers' lane threads and the coordinator's reader end shortly after the connections close.
        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(10);
        while ((workerPool.Outstanding > 0 || coordinatorPool.Outstanding > 0) && DateTime.UtcNow < deadline)
        {
            Thread.Sleep(50);
        }

        Assert.Equal(0, coordinatorPool.Outstanding);
        Assert.Equal(0, workerPool.Outstanding);
    }

    /// <summary>
    /// One decode step of a segment as the protocol runs it — the coordinator's Execute request with a 576-float activation, the worker's
    /// receive and parse, its ExecuteReply with the 576-float output, the coordinator's receive and read — over loopback TCP on one thread.
    /// Before #1516 every received frame was a new payload-sized array (about 2.4 KB per frame here); now it is a pooled buffer, so the
    /// step allocates only the small per-message objects (two buffer owners and two readers).
    /// </summary>
    [Fact]
    public async Task OneSegmentStepAllocatesNoPayloadArrays()
    {
        var (client, server) = await PairAsync(new TcpSegmentTransport());
        using (client)
        using (server)
        {
            using var request = new PayloadWriter(4096) { Reused = true };
            using var reply = new PayloadWriter(4096) { Reused = true };
            var activation = new byte[576 * sizeof(float)];
            Random.Shared.NextBytes(activation);
            var received = new byte[activation.Length];
            var output = new byte[activation.Length];
            var symbols = new Dictionary<string, long>(StringComparer.Ordinal) { ["n"] = 1 };
            var scalars = new Dictionary<string, long>(StringComparer.Ordinal);
            var workerSymbols = new Dictionary<string, long>(StringComparer.Ordinal);

            void Step()
            {
                request.Clear();
                request.UInt32(1).Int64(60_000).Map(symbols).Map(scalars).Int32(1).Int32(0).Int32(1).Int32(0).Bytes(activation);
                client.Send(FrameKind.Execute, 1, request.WrittenSpan);
                using (var frame = server.Receive())
                {
                    var r = new PayloadReader(frame.Payload);
                    r.UInt32();
                    r.Int64();
                    workerSymbols.Clear();
                    r.Map(workerSymbols);
                    r.Map(workerSymbols);
                    int returned = r.Count();
                    for (int i = 0; i < returned; i++)
                    {
                        r.Int32();
                    }

                    int inputs = r.Count();
                    for (int i = 0; i < inputs; i++)
                    {
                        r.Int32();
                        r.Bytes().Span.CopyTo(received);
                    }
                }

                reply.Clear();
                reply.Double(0).Double(0).Map(scalars).Int32(1).Int32(0);
                received.CopyTo(reply.Block(received.Length));
                server.Send(FrameKind.ExecuteReply, 1, reply.WrittenSpan);
                using (var frame = client.Receive())
                {
                    var r = new PayloadReader(frame.Payload);
                    r.Double();
                    r.Double();
                    r.Map(workerSymbols);
                    int count = r.Count();
                    for (int i = 0; i < count; i++)
                    {
                        r.Int32();
                        r.Bytes().Span.CopyTo(output);
                    }
                }
            }

            for (int i = 0; i < 200; i++)
            {
                Step();
            }

            const int Steps = 1000;
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < Steps; i++)
            {
                Step();
            }

            double perStep = (GC.GetAllocatedBytesForCurrentThread() - before) / (double)Steps;
            TestContext.Current.SendDiagnosticMessage(string.Create(CultureInfo.InvariantCulture,
                $"one segment step (Execute {activation.Length} B + ExecuteReply {activation.Length} B over loopback TCP): {perStep:F1} B allocated per step"));
            Assert.Equal(activation, output);
            Assert.True(perStep < 512, $"{perStep:F1} B allocated per step; a payload-sized array is {activation.Length} B");
        }
    }
}
