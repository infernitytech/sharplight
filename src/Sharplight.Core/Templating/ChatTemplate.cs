namespace Sharplight.Templating;

/// <summary>
/// A Hugging Face style chat template (the <c>tokenizer.chat_template</c> GGUF/HF field). Uses the HF Jinja settings:
/// <c>trim_blocks</c> and <c>lstrip_blocks</c> on, <c>tojson</c> with <c>ensure_ascii=False</c>.
/// </summary>
public sealed class ChatTemplate
{
    private readonly JinjaTemplate _template;
    private readonly string? _bos;
    private readonly string? _eos;
    private readonly Lazy<bool> _takesImageParts;
    private readonly Lazy<bool> _takesMidConversationSystem;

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
    }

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
}
