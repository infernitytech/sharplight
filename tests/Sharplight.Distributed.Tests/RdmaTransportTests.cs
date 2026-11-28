using System.Diagnostics;
using System.Net.Security;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using Sharplight.Distributed.Transport;

namespace Sharplight.Distributed.Tests;

/// <summary>
/// The RDMA transport on an in-process fabric (<see cref="FakeRdmaProvider"/>) over a loopback TCP bootstrap: framing across slots, ordering,
/// back pressure, close and failure semantics, TCP fallback and TLS. <see cref="RealDeviceCarriesFrames"/> runs on real verbs devices only.
/// </summary>
public class RdmaTransportTests
{
    private static readonly SegmentEndpoint Loopback = new("127.0.0.1", 0);

    private static RdmaSegmentTransport Fake(Action<RdmaSegmentTransportOptions>? configure = null, bool available = true)
    {
        var options = new RdmaSegmentTransportOptions { SlotBytes = 4096, SendSlots = 4, ReceiveSlots = 8 };
        configure?.Invoke(options);
        return new RdmaSegmentTransport(options, new FakeRdmaProvider(available));
    }

    private static async Task<(ISegmentConnection Client, ISegmentConnection Server)> PairAsync(RdmaSegmentTransport server, RdmaSegmentTransport client)
    {
        using var listener = server.Listen(Loopback);
        var accept = listener.AcceptAsync(TestContext.Current.CancellationToken);
        var connection = await client.ConnectAsync(listener.LocalEndpoint, TestContext.Current.CancellationToken);
        return (connection, await accept);
    }

    [Fact]
    public async Task FramesTravelBothWaysAcrossSlots()
    {
        var transport = Fake();
        var (client, server) = await PairAsync(transport, transport);
        using var c = client;
        using var s = server;
        Assert.IsType<RdmaSegmentConnection>(client);
        // Sizes around the slot boundaries: header only, one full slot, one byte over, many slots.
        foreach (int size in (int[])[0, 1, 4096 - 12, 4096 - 11, 4096, 3 * 4096, (8 << 20) + 5])
        {
            var payload = new byte[size];
            Random.Shared.NextBytes(payload);
            // A frame larger than the receive slots completes only while the other end receives (as a frame larger than the TCP
            // buffers does): send from another thread.
            var send = Task.Run(() => client.Send(FrameKind.Execute, (uint)size, payload), TestContext.Current.CancellationToken);
            var frame = server.Receive();
            await send;
            Assert.Equal(FrameKind.Execute, frame.Kind);
            Assert.Equal((uint)size, frame.RequestId);
            Assert.True(frame.Payload.Span.SequenceEqual(payload), $"payload of {size} bytes differs");
        }

        server.Send(FrameKind.Pong, 7, [1, 2, 3]);
        var reply = client.Receive();
        Assert.Equal(FrameKind.Pong, reply.Kind);
        Assert.Equal(new byte[] { 1, 2, 3 }, reply.Payload.ToArray());
    }

    [Fact]
    public async Task SmallerPeerSlotsBoundTheMessages()
    {
        var (client, server) = await PairAsync(Fake(o => o.SlotBytes = 1024), Fake(o => o.SlotBytes = 8192));
        using var c = client;
        using var s = server;
        var payload = new byte[10_000];
        Random.Shared.NextBytes(payload);
        client.Send(FrameKind.Execute, 1, payload); // 10 messages fit the peer's 8 receive slots plus the 4 send slots in flight
        Assert.True(server.Receive().Payload.Span.SequenceEqual(payload));
        Assert.Equal(10, ((RdmaSegmentConnection)client).MessagesSent); // 1024-byte messages: (10000 + 12) / 1024 rounded up
        server.Send(FrameKind.Execute, 2, payload);
        Assert.True(client.Receive().Payload.Span.SequenceEqual(payload));
    }

    [Fact]
    public async Task ConcurrentSendersKeepFramesWhole()
    {
        var transport = Fake(o => o.ReceiveSlots = 2);
        var (client, server) = await PairAsync(transport, transport);
        using var c = client;
        using var s = server;
        const int Threads = 4;
        const int PerThread = 100;
        var senders = Enumerable.Range(0, Threads).Select(t => Task.Run(() =>
        {
            var random = new Random(t);
            for (int i = 0; i < PerThread; i++)
            {
                uint id = (uint)((t * PerThread) + i);
                var payload = new byte[random.Next(0, 20_000)];
                payload.AsSpan().Fill((byte)id);
                client.Send(FrameKind.Execute, id, payload);
            }
        })).ToArray();
        var seen = new HashSet<uint>();
        var lastPerThread = new int[Threads];
        Array.Fill(lastPerThread, -1);
        for (int n = 0; n < Threads * PerThread; n++)
        {
            var frame = server.Receive();
            Assert.True(frame.Payload.Span.IndexOfAnyExcept((byte)frame.RequestId) < 0, $"frame {frame.RequestId} mixed with another");
            Assert.True(seen.Add(frame.RequestId));
            int thread = (int)frame.RequestId / PerThread;
            int index = (int)frame.RequestId % PerThread;
            Assert.True(index > lastPerThread[thread], "frames of one sender arrived out of order");
            lastPerThread[thread] = index;
        }

        await Task.WhenAll(senders);
    }

    [Fact]
    public async Task SlowReceiverAppliesBackPressure()
    {
        var transport = Fake(o =>
        {
            o.SendSlots = 2;
            o.ReceiveSlots = 2;
        });
        var (client, server) = await PairAsync(transport, transport);
        using var c = client;
        using var s = server;
        var payload = new byte[5 * 4096];
        Random.Shared.NextBytes(payload);
        var sender = Task.Run(() =>
        {
            for (uint i = 0; i < 20; i++)
            {
                client.Send(FrameKind.Execute, i, payload);
            }
        }, TestContext.Current.CancellationToken);
        for (uint i = 0; i < 20; i++)
        {
            Thread.Sleep(2);
            var frame = server.Receive();
            Assert.Equal(i, frame.RequestId);
            Assert.True(frame.Payload.Span.SequenceEqual(payload));
        }

        await sender;
    }

    [Fact]
    public async Task ClosedConnectionFailsTheReceiver()
    {
        var transport = Fake();
        var (client, server) = await PairAsync(transport, transport);
        using var s = server;
        client.Send(FrameKind.Execute, 1, new byte[10_000]);
        client.Send(FrameKind.Ping, 2, []);
        client.Dispose();
        // What was sent before the close arrives first.
        Assert.Equal(1u, server.Receive().RequestId);
        Assert.Equal(2u, server.Receive().RequestId);
        var watch = Stopwatch.StartNew();
        Assert.Throws<IOException>(() => server.Receive());
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(2), $"took {watch.Elapsed}");
        Assert.Throws<IOException>(() => server.Send(FrameKind.Pong, 3, []));
    }

    [Fact]
    public async Task CloseWakesABlockedReceiver()
    {
        var transport = Fake();
        var (client, server) = await PairAsync(transport, transport);
        using var c = client;
        var receiver = Task.Run(() => Assert.Throws<IOException>(() => server.Receive()));
        await Task.Delay(200, TestContext.Current.CancellationToken);
        var watch = Stopwatch.StartNew();
        server.Dispose();
        await receiver.WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(2));

        // The peer's receiver fails too.
        Assert.Throws<IOException>(() => client.Receive());
    }

    [Fact]
    public async Task OversizedFramesBreakTheConnection()
    {
        var (client, server) = await PairAsync(Fake(o => o.Bootstrap.MaxFrameBytes = 1024), Fake());
        using var c = client;
        using var s = server;
        client.Send(FrameKind.Execute, 1, new byte[4096]);
        Assert.Throws<IOException>(() => server.Receive());
        Assert.Throws<IOException>(() => server.Receive());
    }

    [Fact]
    public async Task WithoutRdmaTheConnectionFailsUnlessFallbackIsAllowed()
    {
        await Assert.ThrowsAsync<IOException>(() => PairAsync(Fake(), Fake(available: false)));

        var (client, server) = await PairAsync(Fake(o => o.AllowTcpFallback = true), Fake(o => o.AllowTcpFallback = true, available: false));
        using var c = client;
        using var s = server;
        Assert.IsType<StreamSegmentConnection>(client);
        Assert.IsType<StreamSegmentConnection>(server);
        client.Send(FrameKind.Execute, 5, [4, 5, 6]);
        Assert.Equal(new byte[] { 4, 5, 6 }, server.Receive().Payload.ToArray());
    }

    [Fact]
    public async Task TcpWorkerIsNotMistakenForRdma()
    {
        var tcp = new TcpSegmentTransport();
        using var listener = tcp.Listen(Loopback);
        var accept = listener.AcceptAsync(TestContext.Current.CancellationToken);
        var client = Fake(o => o.Bootstrap.ConnectTimeout = TimeSpan.FromSeconds(3));
        var connect = client.ConnectAsync(listener.LocalEndpoint, TestContext.Current.CancellationToken);
        using var server = await accept;
        // The TCP worker reads the bootstrap hello as a malformed frame and drops the connection.
        Assert.Throws<IOException>(() => server.Receive());
        server.Dispose();
        await Assert.ThrowsAsync<IOException>(() => connect);
    }

    [Fact]
    public async Task MutualTlsAuthenticatesTheBootstrap()
    {
        using var serverCertificate = SelfSigned("CN=worker");
        using var clientCertificate = SelfSigned("CN=coordinator");
        string? seenClient = null;
        var server = Fake(o => o.Bootstrap.ServerTls = new SslServerAuthenticationOptions
        {
            ServerCertificate = serverCertificate,
            ClientCertificateRequired = true,
            RemoteCertificateValidationCallback = (_, certificate, _, _) =>
            {
                seenClient = certificate?.Subject;
                return certificate?.Subject == "CN=coordinator";
            },
        });
        var client = Fake(o => o.Bootstrap.ClientTls = _ => new SslClientAuthenticationOptions
        {
            TargetHost = "worker",
            ClientCertificates = [clientCertificate],
            RemoteCertificateValidationCallback = (_, certificate, _, _) => certificate?.Subject == "CN=worker",
        });
        var (connection, accepted) = await PairAsync(server, client);
        using var c = connection;
        using var a = accepted;
        connection.Send(FrameKind.Hello, 3, [9, 8, 7]);
        Assert.Equal(new byte[] { 9, 8, 7 }, accepted.Receive().Payload.ToArray());
        Assert.Equal("CN=coordinator", seenClient);
    }

    [Fact]
    public void SupportProbeDoesNotThrow()
    {
        // On machines without rdma-core or an RDMA adapter this reports why; it must never throw.
        bool supported = RdmaSegmentTransport.IsSupported(null, out string? reason);
        Assert.True(supported || !string.IsNullOrEmpty(reason));
        TestContext.Current.SendDiagnosticMessage(supported ? "RDMA device available" : $"no RDMA: {reason}");
    }

    /// <summary>The verbs path on real hardware (InfiniBand, RoCE, or Soft-RoCE: <c>rdma link add rxe0 type rxe netdev eth0</c>), over loopback.</summary>
    [Fact]
    public async Task RealDeviceCarriesFrames()
    {
        Assert.SkipUnless(RdmaSegmentTransport.IsSupported(null, out string? reason), $"no RDMA device: {reason}");
        string host = Environment.GetEnvironmentVariable("SHARPLIGHT_RDMA_TEST_HOST") ?? "127.0.0.1";
        var transport = new RdmaSegmentTransport(new RdmaSegmentTransportOptions { SlotBytes = 64 << 10 });
        using var listener = transport.Listen(new SegmentEndpoint(host, 0));
        var accept = listener.AcceptAsync(TestContext.Current.CancellationToken);
        using var client = await transport.ConnectAsync(listener.LocalEndpoint, TestContext.Current.CancellationToken);
        using var server = await accept;
        Assert.IsType<RdmaSegmentConnection>(client);
        foreach (int size in (int[])[0, 100, (64 << 10) - 12, (64 << 10) + 1, 16 << 20])
        {
            var payload = new byte[size];
            Random.Shared.NextBytes(payload);
            var send = Task.Run(() => client.Send(FrameKind.Execute, (uint)size, payload), TestContext.Current.CancellationToken);
            var frame = server.Receive();
            await send;
            Assert.Equal((uint)size, frame.RequestId);
            Assert.True(frame.Payload.Span.SequenceEqual(payload));
            var reply = Task.Run(() => server.Send(FrameKind.ExecuteReply, (uint)size, payload), TestContext.Current.CancellationToken);
            Assert.True(client.Receive().Payload.Span.SequenceEqual(payload));
            await reply;
        }

        var watch = Stopwatch.StartNew();
        for (int i = 0; i < 1000; i++)
        {
            client.Send(FrameKind.Ping, 1, new byte[64]);
            server.Receive();
            server.Send(FrameKind.Pong, 1, new byte[64]);
            client.Receive();
        }

        TestContext.Current.SendDiagnosticMessage($"RDMA round trip (64 bytes): {watch.Elapsed.TotalMicroseconds / 1000:F1} us");
        client.Dispose();
        Assert.Throws<IOException>(() => server.Receive());
    }

    private static X509Certificate2 SelfSigned(string subject)
    {
        using var key = ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var request = new CertificateRequest(subject, key, HashAlgorithmName.SHA256);
        using var certificate = request.CreateSelfSigned(DateTimeOffset.UtcNow.AddMinutes(-5), DateTimeOffset.UtcNow.AddHours(1));
        return X509CertificateLoader.LoadPkcs12(certificate.Export(X509ContentType.Pfx), null);
    }
}
