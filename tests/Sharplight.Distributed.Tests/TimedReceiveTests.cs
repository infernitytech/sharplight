using Sharplight.Distributed.Transport;

namespace Sharplight.Distributed.Tests;

/// <summary><see cref="TimedReceive"/> (#386): handshake reads with a time limit that block no thread-pool thread.</summary>
public sealed class TimedReceiveTests
{
    [Fact]
    public void Silent_peer_times_out_and_the_connection_is_closed()
    {
        using var connection = new SilentConnection();
        Assert.Throws<TimeoutException>(() => TimedReceive.Receive(connection, TimeSpan.FromMilliseconds(200)));
        Assert.True(connection.Disposed);
    }

    [Fact]
    public async Task Async_receive_reads_on_a_thread_of_its_own()
    {
        using var connection = new SilentConnection { Answer = new Frame(FrameKind.HelloAck, 7, new byte[] { 1, 2 }) };
        var frame = await TimedReceive.ReceiveAsync(connection, TimeSpan.FromSeconds(10));
        Assert.Equal(FrameKind.HelloAck, frame.Kind);
        Assert.False(connection.ReadOnPool);
        Assert.False(connection.Disposed);
    }

    [Fact]
    public async Task Async_receive_times_out()
    {
        using var connection = new SilentConnection();
        await Assert.ThrowsAsync<TimeoutException>(() => TimedReceive.ReceiveAsync(connection, TimeSpan.FromMilliseconds(200)));
    }

    /// <summary>Blocks in <see cref="Receive"/> until disposed, unless it has an answer.</summary>
    private sealed class SilentConnection : ISegmentConnection
    {
        private readonly ManualResetEventSlim _closed = new();

        public Frame? Answer { get; init; }

        public bool Disposed => _closed.IsSet;

        public bool ReadOnPool { get; private set; }

        public string RemoteName => "silent";

        public BufferPool Pool => BufferPool.Shared;

        public void Send(FrameKind kind, uint requestId, ReadOnlySpan<byte> payload)
        {
        }

        public Frame Receive()
        {
            ReadOnPool = Thread.CurrentThread.IsThreadPoolThread;
            if (Answer is { } answer)
            {
                return answer;
            }

            _closed.Wait();
            throw new IOException("closed");
        }

        public void Dispose() => _closed.Set();
    }
}
