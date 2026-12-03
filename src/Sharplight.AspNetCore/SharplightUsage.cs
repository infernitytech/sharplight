namespace Sharplight.AspNetCore;

/// <summary>What one API request used, reported to the <see cref="IUsageObserver"/>s after its response is complete.</summary>
public sealed record SharplightUsage
{
    /// <summary>The operation, a short stable name (<see cref="SharplightApiNames"/>: <c>openai.chat.completions</c>, <c>anthropic.messages</c>, <c>openai.embeddings</c>, ...).</summary>
    public required string Api { get; init; }

    /// <summary>The route pattern of the endpoint, with its group prefix (e.g. <c>/e/{endpoint}/v1/chat/completions</c>).</summary>
    public string Route { get; init; } = "";

    /// <summary>The model name the client used (the alias), or null when the request failed before a model was chosen.</summary>
    public string? Model { get; init; }

    /// <summary>The request's isolation scope.</summary>
    public string? Scope { get; init; }

    /// <summary>The request's principal.</summary>
    public string? Principal { get; init; }

    /// <summary>The request's context (null when authentication failed).</summary>
    public SharplightRequestContext? Context { get; init; }

    /// <summary>Input tokens (prompt, or the embedded / scored texts).</summary>
    public long InputTokens { get; init; }

    /// <summary>Input tokens served from the prefix cache.</summary>
    public long CachedInputTokens { get; init; }

    /// <summary>Generated tokens (all choices).</summary>
    public long OutputTokens { get; init; }

    /// <summary>
    /// Seconds of audio the request brought in (speech requests, #1038): the uploaded recording of <c>/v1/audio/transcriptions</c>, <c>/translations</c> and
    /// <c>POST /v1/audio/conversation</c>, the client's audio of a live transcription or conversation WebSocket (reported when the socket ends). Speech requests
    /// report no tokens; audio is its own unit so usage records, quotas and billing can price it separately.
    /// </summary>
    public double InputAudioSeconds { get; init; }

    /// <summary>
    /// Seconds of audio the request generated: the speech of <c>/v1/audio/speech</c> (and the spoken answers of <c>/v1/chat/completions</c> with <c>audio</c>), the
    /// model's reply of <c>/v1/audio/conversation</c> (a WebSocket's at its end).
    /// </summary>
    public double OutputAudioSeconds { get; init; }

    /// <summary>
    /// Seconds of <see cref="InputAudioSeconds"/> plus <see cref="OutputAudioSeconds"/> a live session already reported to the request's <see cref="ILiveAudioBudget"/> while
    /// it ran (#1177); 0 without one. An observer that adds audio to the same quota adds only the rest.
    /// </summary>
    public double MeteredAudioSeconds { get; init; }

    /// <summary>The response was streamed.</summary>
    public bool Streaming { get; init; }

    /// <summary>
    /// The HTTP status of the response (a stream that failed after it started reports 200; an accepted WebSocket reports 200, over HTTP/1.1 as over HTTP/2, not the
    /// upgrade's 101).
    /// </summary>
    public int StatusCode { get; init; }

    /// <summary>Time from the request reaching the endpoint to the end of the response.</summary>
    public TimeSpan Duration { get; init; }

    /// <summary>Time to the first generated token of a streamed response, or null.</summary>
    public TimeSpan? TimeToFirstToken { get; init; }
}
