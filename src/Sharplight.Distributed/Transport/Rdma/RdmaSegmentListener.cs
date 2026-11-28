namespace Sharplight.Distributed.Transport;

/// <summary>A listening TCP bootstrap socket of <see cref="RdmaSegmentTransport"/>.</summary>
internal sealed class RdmaSegmentListener(RdmaSegmentTransport transport, TcpSegmentListener tcp) : ISegmentListener
{
    public SegmentEndpoint LocalEndpoint => tcp.LocalEndpoint;

    public async Task<ISegmentConnection> AcceptAsync(CancellationToken cancellationToken)
    {
        var socket = await tcp.AcceptSocketAsync(cancellationToken).ConfigureAwait(false);
        return await transport.AcceptedAsync(socket, cancellationToken).ConfigureAwait(false);
    }

    public void Dispose() => tcp.Dispose();
}
