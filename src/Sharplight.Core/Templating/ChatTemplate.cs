namespace Sharplight.Templating;

/// <summary>
/// A Hugging Face style chat template (the <c>tokenizer.chat_template</c> GGUF/HF field). Uses the HF Jinja settings:
/// <c>trim_blocks</c> and <c>lstrip_blocks</c> on, <c>tojson</c> with <c>ensure_ascii=False</c>.
/// </summary>
public sealed partial class ChatTemplate
{
    private readonly JinjaTemplate _template;
    private readonly string? _bos;
    private readonly string? _eos;
    private readonly Lazy<bool> _takesImageParts;
    private readonly Lazy<bool> _takesMidConversationSystem;
    private readonly bool _readsToolsOfSystemMessage;

    /// <summary>Compiles <paramref name="source"/>.</summary>
    /// <param name="source">Jinja template text.</param>
    /// <param name="bosToken">Text exposed to the template as <c>bos_token</c>, or null.</param>
    /// <param name="eosToken">Text exposed to the template as <c>eos_token</c>, or null.</param>
    /// <exception cref="TemplateSyntaxException">The template does not parse.</exception>
    public ChatTemplate(string source, string? bosToken, string? eosToken)
        : this(source, bosToken, eosToken, null)
    {
    }

    /// <summary>Compiles <paramref name="source"/> in <paramref name="environment"/>.</summary>
    /// <param name="source">Jinja template text.</param>
    /// <param name="bosToken">Text exposed to the template as <c>bos_token</c>, or null.</param>
    /// <param name="eosToken">Text exposed to the template as <c>eos_token</c>, or null.</param>
    /// <param name="environment">Environment to compile in; defaults to <see cref="CreateDefaultEnvironment"/>.</param>
    /// <exception cref="TemplateSyntaxException">The template does not parse.</exception>
    internal ChatTemplate(string source, string? bosToken, string? eosToken, JinjaEnvironment? environment)
    {
        Environment = environment ?? CreateDefaultEnvironment();
        _template = Environment.Compile(source);
        _bos = bosToken;
        _eos = eosToken;
        _takesImageParts = new Lazy<bool>(ProbeImageParts);
        _takesMidConversationSystem = new Lazy<bool>(ProbeMidConversationSystem);
        _readsToolsOfSystemMessage = ToolsOfMessageRx().IsMatch(source) && !TopLevelToolsRx().IsMatch(source);
    }

    /// <summary>A template that reads tool declarations from a message (<c>message['tools']</c>, Phi-4-mini), not from <c>tools</c>.</summary>
    [System.Text.RegularExpressions.GeneratedRegex(@"message\s*(\[\s*['""]tools['""]\s*\]|\.tools\b)|['""]tools['""]\s+in\s+message\b")]
    private static partial System.Text.RegularExpressions.Regex ToolsOfMessageRx();

    /// <summary>A template that reads the <c>tools</c> variable (<c>tools</c> not preceded by a dot, a quote or a word character).</summary>
    [System.Text.RegularExpressions.GeneratedRegex(@"(?<![\w.'""\[])tools\b(?!['""])")]
    private static partial System.Text.RegularExpressions.Regex TopLevelToolsRx();

    /// <summary>
    /// Whether the template renders image parts of a message's content list (Qwen-VL, Gemma 3, Mistral 3, ...). False for templates that
    /// only take string content (plain chatml concatenates <c>message.content</c> and fails on a list), print the list as is, or keep only the
    /// text parts: give such templates the image placeholder inside the text instead (<see cref="ChatMessage.FlattenParts"/>), as
    /// llama.cpp's server and mtmd-cli do with their media marker. Found once by rendering a probe message with and without an image part.
    /// </summary>
    public bool TakesImageParts => _takesImageParts.Value;

    private bool ProbeImageParts()
    {
        const string probe = "Sharplight probe 7f3c";
        string plain;
        try
        {
            plain = Render([new ChatMessage("user", probe)], addGenerationPrompt: true);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            // A template that cannot render a single user message gives no answer; keep the parts (the behaviour without the probe).
            return true;
        }

        string withImage;
        try
        {
            withImage = Render([new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText(probe)])], addGenerationPrompt: true);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return false;
        }

        return withImage != plain && withImage.Contains(probe, StringComparison.Ordinal)
            && !withImage.Contains("'type'", StringComparison.Ordinal) && !withImage.Contains("\"type\"", StringComparison.Ordinal);
    }

    /// <summary>
    /// Whether the template renders a <c>system</c> message after the first user message (chatml, Qwen, Llama 3: as a system turn in place).
    /// False for templates that raise on it (Gemma's and Mistral's role alternation checks) or drop it (templates that read only
    /// <c>messages[0]</c> as the system prompt): give such templates one leading system message instead
    /// (<see cref="ChatMessage.FoldSystemMessages"/>). Found once by rendering a probe conversation user / assistant / system / user
    /// (a system message where alternation checks expect a user one).
    /// </summary>
    public bool TakesMidConversationSystem => _takesMidConversationSystem.Value;

    private bool ProbeMidConversationSystem()
    {
        const string probe = "Sharplight system probe 4b1d";
        try
        {
            string text = Render(
                [new ChatMessage("user", "Sharplight probe 1"), new ChatMessage("assistant", "Sharplight probe 2"), new ChatMessage("system", probe), new ChatMessage("user", "Sharplight probe 3")],
                addGenerationPrompt: true);
            return text.Contains(probe, StringComparison.Ordinal);
        }
        catch (Exception e) when (e is not OutOfMemoryException)
        {
            return false;
        }
    }

    /// <summary>The environment the template was compiled in; use it to register custom filters and tests.</summary>
    internal JinjaEnvironment Environment { get; }

    /// <summary>Environment with the HF settings (trim_blocks=True, lstrip_blocks=True).</summary>
    internal static JinjaEnvironment CreateDefaultEnvironment() => new() { TrimBlocks = true, LstripBlocks = true };

    /// <summary>
    /// Renders the prompt. Template variables: <c>messages</c>, <c>add_generation_prompt</c>, <c>bos_token</c>, <c>eos_token</c>,
    /// <c>tools</c> (none when null) and everything in <paramref name="extraContext"/> (e.g. <c>enable_thinking</c>).
    /// </summary>
    public string Render(
        IReadOnlyList<ChatMessage> messages,
        bool addGenerationPrompt,
        IReadOnlyDictionary<string, object?>? extraContext = null,
        IReadOnlyList<ToolDefinition>? tools = null)
    {
        var ctx = new Dictionary<string, object?>
        {
            ["bos_token"] = _bos ?? "",
            ["eos_token"] = _eos ?? "",
            ["add_generation_prompt"] = addGenerationPrompt,
        };
        var msgs = new List<object?>(messages.Count);
        foreach (var m in messages)
        {
            msgs.Add(m.ToValue());
        }

        ctx["messages"] = msgs;
        if (tools is { Count: > 0 })
        {
            var tl = new List<object?>(tools.Count);
            foreach (var t in tools)
            {
                tl.Add(t.ToValue());
            }

            ctx["tools"] = tl;
            if (_readsToolsOfSystemMessage)
            {
                AttachToolsToSystemMessage(msgs, tl);
            }
        }
        else
        {
            ctx["tools"] = null;
        }

        if (extraContext != null)
        {
            foreach (var kv in extraContext)
            {
                ctx[kv.Key] = kv.Value;
            }
        }

        return _template.Render(ctx);
    }

    /// <summary>
    /// For templates that declare tools from the system message's <c>tools</c> field instead of the <c>tools</c> variable (Phi-4-mini:
    /// <c>&lt;|tool|&gt;{{ message['tools'] }}&lt;|/tool|&gt;</c>, #2811): the function declarations as a JSON list on the first system message
    /// (as the model card's example passes them), a system message with empty content in front when there is none.
    /// </summary>
    private static void AttachToolsToSystemMessage(List<object?> msgs, List<object?> tools)
    {
        var functions = new List<object?>(tools.Count);
        foreach (var t in tools)
        {
            functions.Add(t is JinjaDict d && d.TryGetValue("function", out var fn) ? fn : t);
        }

        string json = JinjaJson.Dumps(functions);
        foreach (var m in msgs)
        {
            if (m is JinjaDict d && d.TryGetValue("role", out var role) && role is "system")
            {
                d["tools"] = json;
                return;
            }
        }

        msgs.Insert(0, new JinjaDict { ["role"] = "system", ["content"] = "", ["tools"] = json });
    }

    /// <summary>
    /// Renders the prompt so that the model continues the last message, an unfinished assistant answer (#2281; HF transformers'
    /// <c>continue_final_message=True</c>, vLLM's <c>continue_final_message</c>): the template runs with <c>add_generation_prompt</c> off and the text
    /// is cut after the last occurrence of the final message's text, which drops the end-of-turn token(s) the template wrote after it. The final
    /// message's trailing whitespace stays when the template kept it, else the cut is after its trimmed text (templates that strip contents).
    /// Whatever the template writes in front of an assistant answer stays: reasoning templates (Qwen3) put an answer after a closed (empty, or
    /// the message's <see cref="ChatMessage.ReasoningContent"/>) <c>&lt;think&gt;</c> block, so the continuation is answer text, not reasoning.
    /// </summary>
    /// <param name="messages">The conversation; the last message must be an <c>assistant</c> message with text (its last text part when it has parts).</param>
    /// <param name="extraContext">As in <see cref="Render"/>.</param>
    /// <param name="tools">As in <see cref="Render"/>.</param>
    /// <returns>The prompt, ending with the final message's text.</returns>
    /// <exception cref="ArgumentException">The last message is not an assistant message, or it has no text.</exception>
    /// <exception cref="InvalidOperationException">The template does not render the final message's text (it rewrites or drops it).</exception>
    public string RenderContinuation(
        IReadOnlyList<ChatMessage> messages,
        IReadOnlyDictionary<string, object?>? extraContext = null,
        IReadOnlyList<ToolDefinition>? tools = null)
    {
        ArgumentNullException.ThrowIfNull(messages);
        string final = FinalText(messages);
        string rendered = Render(messages, addGenerationPrompt: false, extraContext, tools);
        return CutAfter(rendered, final);
    }

    /// <summary>The text a continuation goes after: the final message's content, or its last text part (as HF transformers does).</summary>
    private static string FinalText(IReadOnlyList<ChatMessage> messages)
    {
        if (messages.Count == 0 || messages[^1].Role != "assistant")
        {
            throw new ArgumentException("Continuing the final message needs an assistant message last.", nameof(messages));
        }

        var last = messages[^1];
        string? text = last.Parts is null ? last.Content : last.Parts.LastOrDefault(p => p.Type == "text")?.Text;
        if (string.IsNullOrWhiteSpace(text))
        {
            throw new ArgumentException("Continuing the final message needs text in it.", nameof(messages));
        }

        return text;
    }

    /// <summary>The rendered text up to the end of the last occurrence of <paramref name="final"/> (whole, else trimmed).</summary>
    internal static string CutAfter(string rendered, string final)
    {
        string trimmed = final.Trim();
        int at = rendered.LastIndexOf(trimmed, StringComparison.Ordinal);
        if (at < 0)
        {
            throw new InvalidOperationException("The chat template does not render the final message's text, so it cannot be continued.");
        }

        // The whole text with its whitespace when the template kept it (an answer cut after "is " continues without a leading space).
        int lead = final.Length - final.TrimStart().Length;
        int start = at - lead;
        if (start >= 0 && string.CompareOrdinal(rendered, start, final, 0, final.Length) == 0)
        {
            return rendered[..(start + final.Length)];
        }

        return rendered[..(at + trimmed.Length)];
    }
}
