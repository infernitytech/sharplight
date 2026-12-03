namespace Sharplight.Hub.DependencyInjection;

/// <summary>The <see cref="HttpClient"/> that <see cref="HubClient"/> and <see cref="FileDownloader"/> share; disposed with the container.</summary>
internal sealed class HubHttpClient : IDisposable
{
    /// <summary>The shared client (<see cref="HubClientOptions.CreateHttpClient"/>).</summary>
    public HttpClient Client { get; } = HubClientOptions.CreateHttpClient();

    /// <summary>Disposes the client.</summary>
    public void Dispose() => Client.Dispose();
}
