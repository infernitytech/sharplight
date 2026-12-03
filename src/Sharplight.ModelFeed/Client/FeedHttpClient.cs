namespace Sharplight.ModelFeed.Client;

/// <summary>The <see cref="HttpClient"/> of the feed client registered by <c>AddModelFeedClient</c>, owned (and disposed) by the container.</summary>
internal sealed class FeedHttpClient : IDisposable
{
    /// <summary>The client; no overall timeout, since package files are large (the transport's reads are cancellable).</summary>
    public HttpClient Http { get; } = new() { Timeout = Timeout.InfiniteTimeSpan };

    /// <inheritdoc />
    public void Dispose() => Http.Dispose();
}
