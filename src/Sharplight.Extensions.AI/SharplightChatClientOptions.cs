using Microsoft.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Vision;

namespace Sharplight.Extensions.AI;

/// <summary>
/// Configuration of a <see cref="SharplightChatClient"/>: the defaults for options a call leaves out (sampling, output tokens, reasoning),
/// tool-call parsers, image decoding and extra chat-template variables. The shared settings have the same names as on
/// <see cref="ServingChatClientOptions"/>. Instances are plain mutable bags; set the properties before handing the object to the client
/// (the client reads them per request and does not copy the collections).
/// </summary>
public sealed class SharplightChatClientOptions
{
    /// <summary>Model id reported in responses (default: the backend's <see cref="ITextGenerationBackend.ModelName"/>).</summary>
    public string? ModelId { get; set; }

    /// <summary>Sampling parameters a call's <see cref="ChatOptions"/> leave out.</summary>
    public SamplingOptions DefaultSampling { get; set; } = new();

    /// <summary>
    /// Generated tokens when a call names no <see cref="ChatOptions.MaxOutputTokens"/> (default 1024; clamped to the remaining context).
    /// Unlike <see cref="ServingChatClientOptions.DefaultMaxOutputTokens"/>, there is no "up to the context" value: at least one token is generated.
    /// </summary>
    public int DefaultMaxOutputTokens { get; set; } = 1024;

    /// <summary>
    /// Thinking when a call sets no <see cref="ChatOptions.Reasoning"/> (nor <see cref="ServingChatClient.ReasoningModelDefaultProperty"/>);
    /// null (the default) = off: this client passes only on / off to the chat template (<c>enable_thinking</c>), and without any reasoning option
    /// it passes off. Reasoning text is returned as <see cref="TextReasoningContent"/>.
    /// </summary>
    public ChatReasoning? DefaultReasoning { get; set; }

    /// <summary>
    /// Parsers of the tool-call blocks in the model output, or null or empty (the default) for the built-in choice: Gemma 4's parser for a Gemma 4
    /// chat template, otherwise Hermes / Qwen3 JSON and then Qwen3.5 / Qwen3-Coder XML (both inside <c>&lt;tool_call&gt;</c> /
    /// <c>&lt;/tool_call&gt;</c>). With a list, a block opens and closes with the first parser's <see cref="IToolCallParser.StartMarker"/> /
    /// <see cref="IToolCallParser.EndMarker"/>, and every parser with those same markers is tried on it in list order (the first that
    /// recognizes the block wins); parsers with other markers are not used.
    /// </summary>
    public IList<IToolCallParser>? ToolCallParsers { get; set; }

    /// <summary>
    /// Decodes the image files of image contents (PNG, JPEG, ...) to RGB. Null (the default): the package carries no codecs, so a client
    /// registered with <c>AddSharplightChatClient</c> uses the container's <see cref="Sharplight.Runtime.IImageDecoder"/>
    /// (<c>services.AddImageCodecs()</c> of <c>Sharplight.ImageCodecs</c>, part of <c>services.AddSharplight()</c>), and without one only PNG
    /// images are read (other formats throw <see cref="NotSupportedException"/>). By hand, e.g.
    /// <c>content => ImageCodec.Decode(content.Data.Span)</c> or <c>content => decoder.DecodeRgb(content.Data.Span)</c>. The client disposes
    /// the decoded images when the request ends (pooled pixels return to their pool; an image over the caller's memory is unaffected).
    /// </summary>
    public Func<DataContent, RgbImage>? ImageDecoder { get; set; }

    /// <summary>Extra variables passed to the chat template for every request.</summary>
    public IDictionary<string, object?> TemplateVariables { get; set; } = new Dictionary<string, object?>();

    /// <summary>
    /// Whether a JSON <see cref="ChatOptions.ResponseFormat"/> appends its instruction (<see cref="Sharplight.Llm.Structured.OutputFormat.PromptHint"/>)
    /// to the system prompt (per call <see cref="ServingChatClient.ResponseFormatHintProperty"/>); null (the default) = true. This client does not
    /// constrain decoding, so the instruction is all that asks for JSON here; <see cref="ServingChatClient"/> enforces the format by grammar.
    /// </summary>
    public bool? ResponseFormatHint { get; set; }
}
