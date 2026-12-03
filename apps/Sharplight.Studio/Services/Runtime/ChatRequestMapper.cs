using System.Text;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>Turns the app's chat input into engine requests.</summary>
internal static class ChatRequestMapper
{
    /// <summary>Requests from the app are charged to this tenant, which tells them apart from API requests in the statistics.</summary>
    public const string StudioTenant = "sharplight-studio";

    /// <summary>The engine request for a conversation (a message's images come before its text, its recordings after it).</summary>
    public static ChatRequest ToChatRequest(ChatInput input, bool reasoningTemplate)
    {
        return new ChatRequest
        {
            Messages = [.. input.Messages.Select(ToTurn)],
            Sampling = ToSamplingParams(input.Sampling),
            MaxTokens = Math.Max(0, input.Sampling.MaxTokens),
            Reasoning = reasoningTemplate ? (input.EnableThinking ? ChatReasoning.On : ChatReasoning.Off) : null,
            Tenant = StudioTenant,
        };
    }

    /// <summary>The engine's sampling parameters.</summary>
    public static SamplingOptions ToSamplingParams(SamplingSettings sampling)
    {
        return new SamplingOptions
        {
            Temperature = (float)sampling.Temperature,
            TopP = (float)sampling.TopP,
            TopK = sampling.TopK,
            MinP = (float)sampling.MinP,
            RepetitionPenalty = (float)sampling.RepetitionPenalty,
            Seed = sampling.Seed,
        };
    }

    /// <summary>
    /// A message as a chat turn: text only, or image and video parts, then the text, then audio parts (<see cref="ChatPart.FromAudio"/>): MiniCPM-o's
    /// <c>chat</c> layout of a question about a recording, which the engine was checked against (#777).
    /// </summary>
    internal static ChatTurn ToTurn(ChatInputMessage message)
    {
        if (message.Images.Count == 0 && message.Audio.Count == 0 && message.Video.Count == 0)
        {
            return new ChatTurn(RoleName(message.Role), message.Text, Reasoning: message.Reasoning);
        }

        var parts = message.Images.Select(image => ChatPart.FromImage(new ImageData(image.Data, image.MediaType, null)))
            .Concat(message.Video.Select(video => ChatPart.FromVideo(new VideoData(video.Data, video.MediaType))))
            .Append(ChatPart.FromText(message.Text))
            .Concat(message.Audio.Select(audio => ChatPart.FromAudio(new AudioData(audio.Data, audio.Format)))).ToList();
        return new ChatTurn(RoleName(message.Role), Parts: parts, Reasoning: message.Reasoning);
    }

    /// <summary>The media type of a video file by its extension (<c>video/mp4</c>, ...), or null for an unknown one.</summary>
    public static string? VideoMediaType(string path)
    {
        return Path.GetExtension(path).ToLowerInvariant() switch
        {
            ".mp4" => "video/mp4",
            ".webm" => "video/webm",
            ".mov" => "video/quicktime",
            ".mkv" => "video/x-matroska",
            _ => null,
        };
    }

    /// <summary>Decodes an image part of a chat request (PNG, JPEG and the other formats the app accepts) to RGB pixels.</summary>
    public static Vision.RgbImage DecodeImage(ImageData image)
    {
        if (image.Bytes.IsEmpty)
        {
            throw new ArgumentException("The image has no inline data.", nameof(image));
        }

        var decoded = StbImageSharp.ImageResult.FromMemory(image.Bytes.ToArray(), StbImageSharp.ColorComponents.RedGreenBlue);
        return new Vision.RgbImage(decoded.Width, decoded.Height, decoded.Data);
    }

    /// <summary>Statistics from the engine's usage and timings.</summary>
    public static MessageStats ToStats(GenerationUsage usage, GenerationTimings? timings, FinishReason? finish)
    {
        var t = timings ?? default;
        return new MessageStats
        {
            PromptTokens = usage.PromptTokens,
            CachedTokens = usage.CachedTokens,
            CompletionTokens = usage.CompletionTokens,
            QueueMs = t.QueueWait.TotalMilliseconds,
            PrefillMs = t.Prefill.TotalMilliseconds,
            DecodeMs = t.Decode.TotalMilliseconds,
            TotalMs = t.Total.TotalMilliseconds,
            DraftTokens = t.DraftTokens,
            AcceptedDraftTokens = t.AcceptedDraftTokens,
            Finish = FinishName(finish),
        };
    }

    /// <summary>Statistics of a request the engine reported as finished.</summary>
    public static MessageStats ToStats(FinishedRequest finished)
    {
        var stats = ToStats(finished.Usage, finished.Timings, null);
        return stats with { Finish = finished.Finish.ToString().ToLowerInvariant() };
    }

    /// <summary>The lower-case finish reason (<c>stop</c>, <c>length</c>, ...).</summary>
    public static string FinishName(FinishReason? finish)
    {
        return finish switch
        {
            null => "stop",
            FinishReason.ToolCalls => "tool_calls",
            var reason => reason.Value.ToString().ToLowerInvariant(),
        };
    }

    /// <summary>The chat template role name.</summary>
    public static string RoleName(ChatRole role)
    {
        return role switch
        {
            ChatRole.System => "system",
            ChatRole.Assistant => "assistant",
            _ => "user",
        };
    }

    /// <summary>Tool call text as shown in the chat: <c>name(arguments)</c>.</summary>
    public static string FormatToolCall(string name, string arguments)
    {
        return new StringBuilder().Append(name).Append('(').Append(arguments).Append(')').ToString();
    }
}
