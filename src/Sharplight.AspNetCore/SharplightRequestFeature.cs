using System.Diagnostics;
using Microsoft.AspNetCore.Http;
using Sharplight.Llm.Serving;

namespace Sharplight.AspNetCore;

/// <summary>Per-request state of the Sharplight pipeline: the resolved context, the endpoint options, the usage so far and admission handles.</summary>
internal sealed class SharplightRequestFeature(SharplightRequestContext context, SharplightEndpointOptions endpoint)
{
    private readonly long _started = Stopwatch.GetTimestamp();
    private readonly List<IAsyncDisposable> _handles = [];
    private long _firstToken;
    private long _inputAudioTicks;
    private long _outputAudioTicks;
    private long _meteredAudioTicks;

    public SharplightRequestContext Context { get; } = context;
    public SharplightEndpointOptions Endpoint { get; } = endpoint;
    public IRequestAdmission? Admission { get; init; }

    /// <summary>The audio quota a live session reports to (<see cref="ILiveAudioBudget"/>), set by the admission hook.</summary>
    public ILiveAudioBudget? AudioBudget { get; set; }

    /// <summary>The model name the request asked for (or the default alias), noted before the body is parsed.</summary>
    public string? RequestedModel { get; set; }

    /// <summary>The model name the client used, once known.</summary>
    public string? Model { get; set; }

    public long InputTokens { get; private set; }
    public long CachedInputTokens { get; private set; }
    public long OutputTokens { get; private set; }
    public bool Streaming { get; private set; }

    /// <summary>Audio the request brought in so far (speech requests).</summary>
    public TimeSpan InputAudio => TimeSpan.FromTicks(Interlocked.Read(ref _inputAudioTicks));

    /// <summary>Audio the request generated so far (speech requests).</summary>
    public TimeSpan OutputAudio => TimeSpan.FromTicks(Interlocked.Read(ref _outputAudioTicks));

    /// <summary>Audio reported to <see cref="AudioBudget"/> so far.</summary>
    public TimeSpan MeteredAudio => TimeSpan.FromTicks(Interlocked.Read(ref _meteredAudioTicks));

    public TimeSpan Elapsed => Stopwatch.GetElapsedTime(_started);

    public TimeSpan? TimeToFirstToken => _firstToken == 0 ? null : Stopwatch.GetElapsedTime(_started, _firstToken);

    public static SharplightRequestFeature? Of(HttpContext http) => http.Features.Get<SharplightRequestFeature>();

    /// <summary>Adds the usage of a finished generation (prompt once per request, completions of every choice).</summary>
    public void AddUsage(GenerationUsage usage)
    {
        InputTokens = Math.Max(InputTokens, usage.PromptTokens);
        CachedInputTokens = Math.Max(CachedInputTokens, usage.CachedTokens);
        OutputTokens += usage.CompletionTokens;
    }

    /// <summary>Adds input tokens of a non-generative request (embedding, rerank).</summary>
    public void AddInput(long tokens) => InputTokens += tokens;

    /// <summary>Adds audio the request brought in (thread safe: a WebSocket's receive loop adds while its model sends).</summary>
    public void AddInputAudio(TimeSpan duration)
    {
        if (duration > TimeSpan.Zero)
        {
            Interlocked.Add(ref _inputAudioTicks, duration.Ticks);
        }
    }

    /// <summary>Adds audio the request generated (thread safe).</summary>
    public void AddOutputAudio(TimeSpan duration)
    {
        if (duration > TimeSpan.Zero)
        {
            Interlocked.Add(ref _outputAudioTicks, duration.Ticks);
        }
    }

    /// <summary>
    /// Reports the audio used since the last call to <see cref="AudioBudget"/> (a live session, about once a second).
    /// </summary>
    /// <returns><see langword="false"/> when the budget is used up.</returns>
    public bool MeterAudio()
    {
        if (AudioBudget is not { } budget)
        {
            return true;
        }

        var used = Interlocked.Read(ref _inputAudioTicks) + Interlocked.Read(ref _outputAudioTicks);
        var delta = used - Interlocked.Read(ref _meteredAudioTicks);
        if (delta <= 0)
        {
            return true;
        }

        Interlocked.Add(ref _meteredAudioTicks, delta);
        return budget.TryConsume(TimeSpan.FromTicks(delta));
    }

    /// <summary>Records the first streamed token (idempotent).</summary>
    public void MarkFirstToken()
    {
        Streaming = true;
        if (_firstToken == 0)
        {
            _firstToken = Stopwatch.GetTimestamp();
        }
    }

    public void MarkStreaming() => Streaming = true;

    public void Hold(IAsyncDisposable handle) => _handles.Add(handle);

    public async ValueTask ReleaseAsync()
    {
        foreach (var handle in _handles)
        {
            await handle.DisposeAsync();
        }

        _handles.Clear();
    }
}
