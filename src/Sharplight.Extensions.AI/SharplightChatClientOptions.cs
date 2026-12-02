using Microsoft.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Vision;

namespace Sharplight.Extensions.AI;

/// <summary>
/// Configuration of a <see cref="SharplightChatClient"/>: default sampling, reasoning mode, tool-call markers and parsers,
/// image decoding and extra chat-template variables. Instances are plain mutable bags; set the properties before handing the
/// object to the client (the client reads them per request and does not copy the collections).
/// </summary>
public sealed class SharplightChatClientOptions
{
    /// <summary>Sampling used when the request's <see cref="ChatOptions"/> don't override a value.</summary>
    public SamplingOptions Sampling { get; set; } = new();
    /// <summary>Default for <see cref="ChatOptions.MaxOutputTokens"/> (clamped to the remaining context).</summary>
    public int DefaultMaxOutputTokens { get; set; } = 1024;
    /// <summary>
    /// Passes <c>enable_thinking</c> to the chat template (models with a reasoning mode, e.g. Qwen3/3.5). Per request override:
    /// <c>ChatOptions.AdditionalProperties["enable_thinking"]</c>. Reasoning text is returned as <see cref="TextReasoningContent"/>.
    /// </summary>
    public bool EnableThinking { get; set; }
    /// <summary>Overrides the model name reported in responses (defaults to the model definition's name).</summary>
    public string? ModelName { get; set; }
    internal const string DefaultToolCallStart = "<tool_call>";
    internal const string DefaultToolCallEnd = "</tool_call>";

    /// <summary>
    /// Text that opens a tool call in the model output (the model's tool-call tag). While both markers keep their defaults, a Gemma 4 chat
    /// template switches the client to <c>&lt;|tool_call&gt;</c> / <c>&lt;tool_call|&gt;</c> and <see cref="Gemma4ToolCallParser"/>.
    /// </summary>
    public string ToolCallStart { get; set; } = DefaultToolCallStart;
    /// <summary>Text that closes a tool call in the model output.</summary>
    public string ToolCallEnd { get; set; } = DefaultToolCallEnd;
    /// <summary>Parsers tried in order on the text of each tool call block; the first that recognizes the block wins. Defaults: Hermes/Qwen3 JSON and Qwen3.5 / Qwen3-Coder XML.</summary>
    public IList<IToolCallParser> ToolCallParsers { get; set; } = [new JsonToolCallParser(), new XmlToolCallParser()];
    /// <summary>Decodes image bytes (PNG/JPEG/...) to RGB. Default uses StbImageSharp.</summary>
    public Func<DataContent, ImageInput> ImageDecoder { get; set; } = ImageDecoding.DecodeWithStb;
    /// <summary>Extra variables passed to the chat template for every request.</summary>
    public IDictionary<string, object?> TemplateVariables { get; set; } = new Dictionary<string, object?>();
    /// <summary>
    /// Whether a JSON <see cref="ChatOptions.ResponseFormat"/> appends its instruction (<see cref="Sharplight.Llm.Structured.OutputFormat.PromptHint"/>)
    /// to the system prompt (default true; per request <see cref="ServingChatClient.ResponseFormatHintProperty"/>). This client does not
    /// constrain decoding, so the instruction is all that asks for JSON here; <see cref="ServingChatClient"/> enforces the format by grammar.
    /// </summary>
    public bool ResponseFormatHint { get; set; } = true;
}
