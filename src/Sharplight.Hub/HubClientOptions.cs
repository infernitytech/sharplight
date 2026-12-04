namespace Sharplight.Hub;

/// <summary>Connection settings shared by <see cref="HubClient"/> and <see cref="FileDownloader"/>.</summary>
public sealed class HubClientOptions
{
    /// <summary>Environment variable read by <see cref="FromEnvironment"/> for the access token.</summary>
    public const string TokenVariable = "HF_TOKEN";

    /// <summary>Environment variable read by <see cref="FromEnvironment"/> for another Hub endpoint (a mirror).</summary>
    public const string EndpointVariable = "HF_ENDPOINT";

    /// <summary>
    /// Feature toggle (<c>Sharplight.Runtime.FeatureToggles</c>: environment variable or set from code) that overrides
    /// <see cref="DownloadConnections"/> for the whole process: a positive number, 1 downloads every file over a single connection.
    /// </summary>
    public const string DownloadConnectionsVariable = "SHARPLIGHT_DOWNLOAD_CONNECTIONS";

    /// <summary>Default of <see cref="DownloadConnections"/>.</summary>
    public const int DefaultDownloadConnections = 16;

    /// <summary>Default of <see cref="DownloadSegmentSize"/>: 64 MiB.</summary>
    public const long DefaultDownloadSegmentSize = 64L << 20;

    /// <summary>The public Hugging Face Hub.</summary>
    public static readonly Uri DefaultEndpoint = new("https://huggingface.co");

    /// <summary>Base address of the Hub.</summary>
    public Uri Endpoint { get; set; } = DefaultEndpoint;

    /// <summary>
    /// Access token for private and gated repositories, sent as a bearer token to <see cref="Endpoint"/> only (redirects to the
    /// download CDN drop it). Never logged.
    /// </summary>
    public string? Token { get; set; }

    /// <summary>User-Agent sent with every request; generic, without user or machine data.</summary>
    public string UserAgent { get; set; } = "sharplight/0.1";

    /// <summary>Timeout of a metadata request (search, file listing, small files).</summary>
    public TimeSpan RequestTimeout { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>A download attempt that receives no bytes for this long is abandoned and retried.</summary>
    public TimeSpan StallTimeout { get; set; } = TimeSpan.FromSeconds(60);

    /// <summary>Retry behaviour for transient failures.</summary>
    public RetryOptions Retry { get; set; } = new();

    /// <summary>
    /// Concurrent HTTP range requests per file larger than <see cref="DownloadSegmentSize"/>. The Hub's CDN serves one connection
    /// at a few MB/s but many in parallel at the line rate; 1 downloads every file over a single connection. The toggle
    /// <see cref="DownloadConnectionsVariable"/> overrides it.
    /// </summary>
    public int DownloadConnections { get; set; } = DefaultDownloadConnections;

    /// <summary>
    /// Size of the segments a large file is downloaded in (each one range request, resumed per segment after an interruption).
    /// Files up to this size are downloaded over a single connection.
    /// </summary>
    public long DownloadSegmentSize { get; set; } = DefaultDownloadSegmentSize;

    /// <summary>Options with the token from <c>HF_TOKEN</c> and the endpoint from <c>HF_ENDPOINT</c> when they are set.</summary>
    public static HubClientOptions FromEnvironment()
    {
        var token = Environment.GetEnvironmentVariable(TokenVariable);
        var endpoint = Environment.GetEnvironmentVariable(EndpointVariable);
        return new HubClientOptions
        {
            Token = string.IsNullOrWhiteSpace(token) ? null : token.Trim(),
            Endpoint = Uri.TryCreate(endpoint, UriKind.Absolute, out var uri) ? uri : DefaultEndpoint,
        };
    }

    /// <summary>The connections per file in effect: the <see cref="DownloadConnectionsVariable"/> toggle, else <see cref="DownloadConnections"/> (at least 1).</summary>
    internal int EffectiveDownloadConnections()
    {
        return Sharplight.Runtime.FeatureToggles.ReadInt(DownloadConnectionsVariable) is > 0 and var connections ? connections : Math.Max(1, DownloadConnections);
    }

    /// <summary>
    /// Creates an <see cref="HttpClient"/> suited to large downloads: no overall timeout (the stall and request timeouts
    /// apply instead), no transparent decompression (byte ranges must address the stored bytes), redirects followed.
    /// </summary>
    public static HttpClient CreateHttpClient()
    {
        var handler = new SocketsHttpHandler
        {
            AutomaticDecompression = System.Net.DecompressionMethods.None,
            ConnectTimeout = TimeSpan.FromSeconds(30),
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            AllowAutoRedirect = true,
        };
        return new HttpClient(handler) { Timeout = Timeout.InfiniteTimeSpan };
    }
}
