using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sharplight.AspNetCore;

/// <summary>
/// The settings of an OpenAI Realtime transcription session (<see cref="RealtimeTranscriptionApi"/>), from the query and <c>session.update</c> /
/// <c>transcription_session.update</c> events in OpenAI's GA shape (<c>session.audio.input.format / transcription / turn_detection</c>) or its beta shape
/// (<c>input_audio_format</c>, <c>input_audio_transcription</c>, <c>turn_detection</c>), plus Sharplight's live settings (<c>update_interval</c>, ...).
/// </summary>
internal sealed record RealtimeTranscriptionSettings
{
    /// <summary>OpenAI's default input: 24 kHz 16-bit PCM.</summary>
    public const int DefaultRate = 24000;

    /// <summary>The transcription model the session names (<c>transcription.model</c>), or <see langword="null"/>.</summary>
    public string? Model { get; init; }

    /// <summary>Language, prompt and live settings of the recognizer (partial results off unless asked for: OpenAI's events have no replaceable text).</summary>
    public LiveTranscriptionApi.LiveSettings Live { get; init; } = LiveTranscriptionApi.LiveSettings.Default with
    {
        Live = LiveTranscriptionApi.LiveSettings.Default.Live with { PartialResults = false },
    };

    /// <summary>The client's sample format.</summary>
    public AudioConversationApi.PcmFormat Format { get; init; } = AudioConversationApi.PcmFormat.Pcm16;

    /// <summary>The client's sample rate.</summary>
    public int Rate { get; init; } = DefaultRate;

    /// <summary>Server-side turn detection, or <see langword="null"/>: the client commits each turn (<c>input_audio_buffer.commit</c>).</summary>
    public RealtimeTurnDetection? TurnDetection { get; init; } = RealtimeTurnDetection.Default;

    /// <summary>These settings with the query's.</summary>
    public RealtimeTranscriptionSettings WithQuery(Func<string, string?> get)
    {
        var settings = this with { Live = Live.With(get) };
        if (get("input_audio_format") is { Length: > 0 } format)
        {
            settings = settings.WithFormat(format);
        }

        if (AudioConversationApi.Int(get("input_sample_rate"), "input_sample_rate") is { } rate)
        {
            settings = rate > 0 ? settings with { Rate = rate } : throw ApiException.BadRequest("'input_sample_rate' must be positive.", "input_sample_rate");
        }

        if (get("turn_detection") is { } detection)
        {
            settings = settings with
            {
                TurnDetection = detection is "" or "none" or "null" ? null : settings.Detection(JsonDocument.Parse(new JsonObject { ["type"] = detection }.ToJsonString()).RootElement),
            };
        }

        // Sharplight's extension (#1786): the voice activity model of server turn detection.
        if (get("vad_model") is { } vadModel && settings.TurnDetection is { } turns)
        {
            settings = settings with { TurnDetection = turns with { Model = string.IsNullOrWhiteSpace(vadModel) ? null : vadModel } };
        }

        return settings;
    }

    /// <summary>These settings with a <c>session</c> object's (either shape); fields it does not have stay.</summary>
    public RealtimeTranscriptionSettings WithSession(JsonElement session)
    {
        if (session.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest("'session' must be an object.", "session");
        }

        if (Get(session, "type") is { ValueKind: JsonValueKind.String } type && type.GetString() is not "transcription")
        {
            throw ApiException.BadRequest($"Only transcription sessions are served here (session type '{type.GetString()}'); use /v1/audio/conversation for spoken conversations.",
                "session.type");
        }

        var settings = this;
        var input = Get(session, "audio") is { ValueKind: JsonValueKind.Object } audio && Get(audio, "input") is { ValueKind: JsonValueKind.Object } i ? i : (JsonElement?)null;

        // Format: GA {type: audio/pcm | audio/pcmu | audio/pcma, rate}, beta "pcm16" | "g711_ulaw" | "g711_alaw" (Sharplight also takes "float32").
        if (input is { } ga && Get(ga, "format") is { ValueKind: JsonValueKind.Object } gaFormat)
        {
            settings = Get(gaFormat, "type")?.GetString() switch
            {
                null or "audio/pcm" => settings with
                {
                    Format = AudioConversationApi.PcmFormat.Pcm16,
                    Rate = Get(gaFormat, "rate") is { ValueKind: JsonValueKind.Number } r && r.TryGetInt32(out int rate) && rate > 0
                        ? rate
                        : Get(gaFormat, "rate") is null ? DefaultRate : throw ApiException.BadRequest("'format.rate' must be a positive integer.", "session.audio.input.format.rate"),
                },
                "audio/pcmu" => settings with { Format = AudioConversationApi.PcmFormat.Mulaw, Rate = 8000 },
                "audio/pcma" => settings with { Format = AudioConversationApi.PcmFormat.Alaw, Rate = 8000 },
                var other => throw ApiException.BadRequest($"Unknown input format '{other}' (audio/pcm, audio/pcmu or audio/pcma).", "session.audio.input.format.type"),
            };
        }
        else if (Get(session, "input_audio_format") is { ValueKind: JsonValueKind.String } betaFormat)
        {
            settings = settings.WithFormat(betaFormat.GetString()!);
        }

        if (Get(session, "input_sample_rate") is { ValueKind: JsonValueKind.Number } sampleRate)
        {
            settings = sampleRate.TryGetInt32(out int rate) && rate > 0
                ? settings with { Rate = rate }
                : throw ApiException.BadRequest("'input_sample_rate' must be a positive integer.", "input_sample_rate");
        }

        // Transcription: GA audio.input.transcription, beta input_audio_transcription.
        var transcription = input is { } gi && Get(gi, "transcription") is { } t ? t : Get(session, "input_audio_transcription");
        if (transcription is { ValueKind: JsonValueKind.Object } tr)
        {
            if (Get(tr, "model") is { ValueKind: JsonValueKind.String } model)
            {
                settings = settings with { Model = string.IsNullOrWhiteSpace(model.GetString()) ? null : model.GetString() };
            }

            settings = settings with { Live = settings.Live.With(name => name is "language" or "prompt" ? Text(Get(tr, name)) : null) };
        }

        // Turn detection: GA audio.input.turn_detection, beta turn_detection; null = the client commits.
        var detection = input is { } di && Get(di, "turn_detection") is { } d ? d : Get(session, "turn_detection");
        if (detection is { } td)
        {
            settings = settings with { TurnDetection = td.ValueKind == JsonValueKind.Null ? null : settings.Detection(td) };
        }

        // Sharplight's live settings at the session's top level.
        return settings with { Live = settings.Live.With(name => name is "language" or "prompt" ? null : Text(Get(session, name))) };
    }

    /// <summary>The <c>session</c> object of <c>session.created</c> / <c>.updated</c> in OpenAI's GA shape, or its beta shape (<c>transcription_session.*</c>).</summary>
    public JsonObject Describe(string id, string? model, bool beta)
    {
        JsonNode transcription = new JsonObject { ["model"] = model, ["language"] = Live.Language, ["prompt"] = Live.Prompt ?? "" };
        JsonNode? detection = TurnDetection is { } td
            ? new JsonObject
            {
                ["type"] = td.Type,
                ["threshold"] = td.Threshold,
                ["prefix_padding_ms"] = (int)td.PrefixPadding.TotalMilliseconds,
                ["silence_duration_ms"] = (int)td.SilenceDuration.TotalMilliseconds,
                ["model"] = td.Model,
            }
            : null;
        var extensions = Live.Describe();
        extensions.Remove("language");
        extensions.Remove("prompt");
        extensions["input_sample_rate"] = Rate;
        JsonObject session;
        if (beta)
        {
            session = new JsonObject
            {
                ["id"] = id,
                ["object"] = "realtime.transcription_session",
                ["input_audio_format"] = FormatName(Format),
                ["input_audio_transcription"] = transcription,
                ["turn_detection"] = detection,
                ["input_audio_noise_reduction"] = null,
                ["include"] = null,
            };
        }
        else
        {
            JsonObject format = Format switch
            {
                AudioConversationApi.PcmFormat.Mulaw => new() { ["type"] = "audio/pcmu" },
                AudioConversationApi.PcmFormat.Alaw => new() { ["type"] = "audio/pcma" },
                AudioConversationApi.PcmFormat.Float32 => new() { ["type"] = "audio/float32", ["rate"] = Rate },
                _ => new() { ["type"] = "audio/pcm", ["rate"] = Rate },
            };
            session = new JsonObject
            {
                ["id"] = id,
                ["object"] = "realtime.transcription_session",
                ["type"] = "transcription",
                ["audio"] = new JsonObject
                {
                    ["input"] = new JsonObject { ["format"] = format, ["transcription"] = transcription, ["turn_detection"] = detection, ["noise_reduction"] = null },
                },
                ["include"] = null,
            };
        }

        session["sharplight"] = extensions;
        return session;
    }

    private static string FormatName(AudioConversationApi.PcmFormat format) => format switch
    {
        AudioConversationApi.PcmFormat.Mulaw => "g711_ulaw",
        AudioConversationApi.PcmFormat.Alaw => "g711_alaw",
        AudioConversationApi.PcmFormat.Float32 => "float32",
        _ => "pcm16",
    };

    private RealtimeTranscriptionSettings WithFormat(string name)
    {
        var format = AudioConversationApi.Format(name, "input_audio_format");
        return this with { Format = format, Rate = format is AudioConversationApi.PcmFormat.Mulaw or AudioConversationApi.PcmFormat.Alaw ? 8000 : Rate };
    }

    private RealtimeTurnDetection Detection(JsonElement detection)
    {
        if (detection.ValueKind != JsonValueKind.Object)
        {
            throw ApiException.BadRequest("'turn_detection' must be an object or null.", "turn_detection");
        }

        var type = Get(detection, "type")?.GetString() ?? "server_vad";
        if (type is not ("server_vad" or "semantic_vad"))
        {
            throw ApiException.BadRequest($"Unknown turn detection '{type}' (server_vad, semantic_vad or null).", "turn_detection.type");
        }

        var current = TurnDetection ?? RealtimeTurnDetection.Default;
        float threshold = Get(detection, "threshold") is { ValueKind: JsonValueKind.Number } th ? th.GetSingle() : current.Threshold;
        if (threshold is < 0f or > 1f)
        {
            throw ApiException.BadRequest("'turn_detection.threshold' must be between 0 and 1.", "turn_detection.threshold");
        }

        // Sharplight's extension (#1786): "model" names the voice activity model; null or "" = the server's choice.
        string? model = Get(detection, "model") switch
        {
            null => current.Model,
            { ValueKind: JsonValueKind.Null } => null,
            { ValueKind: JsonValueKind.String } name => string.IsNullOrWhiteSpace(name.GetString()) ? null : name.GetString(),
            _ => throw ApiException.BadRequest("'turn_detection.model' must be a string or null.", "turn_detection.model"),
        };

        return new RealtimeTurnDetection(type, threshold, Milliseconds(detection, "prefix_padding_ms", current.PrefixPadding, 0, 10_000),
            Milliseconds(detection, "silence_duration_ms", current.SilenceDuration, 10, 60_000), model);
    }

    private static TimeSpan Milliseconds(JsonElement parent, string name, TimeSpan fallback, int min, int max)
    {
        if (Get(parent, name) is not { ValueKind: JsonValueKind.Number } value)
        {
            return fallback;
        }

        return value.TryGetInt32(out int ms) && ms >= min && ms <= max
            ? TimeSpan.FromMilliseconds(ms)
            : throw ApiException.BadRequest($"'turn_detection.{name}' must be an integer between {min} and {max}.", $"turn_detection.{name}");
    }

    private static JsonElement? Get(JsonElement parent, string name)
        => parent.ValueKind == JsonValueKind.Object && parent.TryGetProperty(name, out var value) ? value : null;

    // A setting's value as the query string would carry it; null when absent.
    private static string? Text(JsonElement? value) => value?.ValueKind switch
    {
        null or JsonValueKind.Undefined => null,
        JsonValueKind.String => value.Value.GetString(),
        JsonValueKind.Number => value.Value.GetRawText(),
        JsonValueKind.True => "true",
        JsonValueKind.False => "false",
        JsonValueKind.Null => "",
        _ => throw new FormatException("Settings must be strings, numbers or booleans."),
    };
}
