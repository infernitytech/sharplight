using Sharplight.Llm.Structured;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// A chat completion request for <see cref="ModelService.Submit(ChatRequest, CancellationToken)"/>: the conversation, optional tools and the
/// generation settings (shared ones on <see cref="GenerationRequestBase"/>). The messages are rendered with the model's chat template.
/// </summary>
public sealed record ChatRequest : GenerationRequestBase
{
    /// <summary>The conversation so far, oldest first.</summary>
    public required IReadOnlyList<ChatTurn> Messages { get; init; }
    /// <summary>Functions the model may call; ignored when <see cref="ToolChoice"/> is <see cref="ToolChoice.None"/>.</summary>
    public IReadOnlyList<ToolSpec> Tools { get; init; } = [];
    /// <summary>Whether and which tools the model should use (<see cref="ToolChoice.Auto"/> by default).</summary>
    public ToolChoice ToolChoice { get; init; } = ToolChoice.Auto;
    /// <summary>0 = as many as fit into the context.</summary>
    public int MaxTokens { get; init; }
    /// <summary>Number of independent completions (each is its own engine request sharing the prompt prefix).</summary>
    public int N { get; init; } = 1;
    /// <summary>
    /// Thinking on or off and the reasoning effort (OpenAI <c>reasoning_effort</c>, the template's <c>enable_thinking</c>); null = the model's
    /// default. The chat template gets <c>enable_thinking</c> from it, and models that steer by effort (<see cref="GenerationRequest.ReasoningEffort"/>,
    /// Raon-1) get its effort (<c>none</c> when thinking is off).
    /// </summary>
    public ChatReasoning? Reasoning { get; init; }
    /// <summary>
    /// Structure the answer must have, enforced with constrained decoding (OpenAI <c>response_format</c>; <see cref="OutputFormat.JsonObject"/> is
    /// JSON mode). A reasoning block before it stays free; with tools the model may answer in this format or call a tool. Whether a JSON format
    /// also adds its instruction to the system prompt is <see cref="OutputFormat.AddsPromptHint"/> (null = <see cref="ModelServiceOptions.ResponseFormatHint"/>).
    /// </summary>
    public OutputFormat? ResponseFormat { get; init; }
    /// <summary>
    /// Extra variables for the chat template (<c>chat_template_kwargs</c>). <c>enable_thinking</c> is not one of them: thinking is
    /// <see cref="Reasoning"/>, which overrides it.
    /// </summary>
    public IReadOnlyDictionary<string, object?>? TemplateContext { get; init; }
    /// <summary>
    /// Continue the last message, an unfinished <c>assistant</c> answer, instead of opening a new turn after it (#2281; vLLM's and HF transformers'
    /// <c>continue_final_message</c>): the prompt ends with that message's text (<see cref="Templating.ChatTemplate.RenderContinuation"/>), and the
    /// output is the text that follows it. Needs an assistant message with text last.
    /// </summary>
    public bool ContinueFinalMessage { get; init; }
    /// <summary>
    /// Speak the answer in the model's own voice (#1058): an answer from the service's <see cref="ModelServiceOptions.SpeechOutput"/>
    /// (<see cref="IChatSpeechOutput.BeginAnswerAsync"/>), whose <see cref="ChatSpokenAnswer.ReadAudioAsync"/> yields the audio. Needs <see cref="N"/> = 1.
    /// </summary>
    public ChatSpokenAnswer? Speech { get; init; }
}
