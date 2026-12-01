using System.Text.Json;
using Sharplight.Templating;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The prompts of a sentence-transformers multi-vector encoder whose Transformer module takes chat messages (<c>sentence_bert_config.json</c>:
/// <c>modality_config.message.format</c> "structured"): sentence-transformers renders every query, page image and text document through the
/// model's chat template (<c>processing_kwargs.chat_template</c>: a named template from <c>additional_chat_templates/</c> and / or
/// <c>add_generation_prompt</c>), with the task ("query" / "document") in the template's context and the task's prompt
/// (<c>config_sentence_transformers.json</c>) as a system message when it is not empty; the tokenizer's post-processor then adds its special
/// tokens. The importer renders the same messages once with a marker in place of the text and splits them around it.
/// </summary>
internal static class HfMessagePrompts
{
    private const string Marker = "\u0001sharplight-text\u0001";

    /// <summary>
    /// The rendered prompts: <see cref="QueryStart"/> (up to the last special token in front of the text, special tokens parsed), the plain
    /// text <see cref="QueryPrefix"/> tokenized with the query, <see cref="QuerySuffix"/>, the suffix of text documents when they differ
    /// (null otherwise) and the whole page-image prompt.
    /// </summary>
    internal sealed record Prompts(string QueryStart, string QueryPrefix, string QuerySuffix, string? DocumentSuffix, string ImagePrompt);

    /// <summary>The prompts of <paramref name="directory"/>, or null when it is no message-format sentence-transformers model with a chat template.</summary>
    /// <exception cref="NotSupportedException">The chat template does not render the query text.</exception>
    public static Prompts? Read(string directory)
    {
        using var bert = Json(Path.Combine(directory, "sentence_bert_config.json"));
        if (bert is null || !(bert.RootElement.TryGetProperty("modality_config", out var modalities) && modalities.ValueKind == JsonValueKind.Object
                              && modalities.TryGetProperty("message", out var message) && message.ValueKind == JsonValueKind.Object
                              && message.TryGetProperty("format", out var format) && format.ValueKind == JsonValueKind.String && format.GetString() == "structured"))
        {
            return null;
        }

        string? templateName = null;
        bool generationPrompt = false;
        var extra = new Dictionary<string, object?>(StringComparer.Ordinal);
        if (bert.RootElement.TryGetProperty("processing_kwargs", out var kwargs) && kwargs.ValueKind == JsonValueKind.Object
            && kwargs.TryGetProperty("chat_template", out var chat) && chat.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in chat.EnumerateObject())
            {
                switch (p.Name, p.Value.ValueKind)
                {
                    case ("chat_template", JsonValueKind.String):
                        templateName = p.Value.GetString();
                        break;
                    case ("add_generation_prompt", JsonValueKind.True or JsonValueKind.False):
                        generationPrompt = p.Value.GetBoolean();
                        break;
                    case (_, JsonValueKind.True or JsonValueKind.False):
                        extra[p.Name] = p.Value.GetBoolean();
                        break;
                    case (_, JsonValueKind.String):
                        extra[p.Name] = p.Value.GetString();
                        break;
                }
            }
        }

        if (TemplateSource(directory, templateName) is not { } source)
        {
            return null;
        }

        var template = new ChatTemplate(source, null, null);
        var (lead, trail) = PostProcessorTokens(directory);
        string Render(string task, ChatContentPart part)
        {
            var messages = new List<ChatMessage>();
            if (TaskPrompt(directory, task) is { Length: > 0 } prompt)
            {
                messages.Add(new ChatMessage("system", Parts: [ChatContentPart.FromText(prompt)]));
            }

            messages.Add(new ChatMessage("user", Parts: [part]));
            var context = new Dictionary<string, object?>(extra, StringComparer.Ordinal) { ["task"] = task };
            return lead + template.Render(messages, generationPrompt, context) + trail;
        }

        string query = Render("query", ChatContentPart.FromText(Marker));
        string image = Render("document", ChatContentPart.Image());
        string document = Render("document", ChatContentPart.FromText(Marker));
        int at = query.IndexOf(Marker, StringComparison.Ordinal);
        if (at < 0)
        {
            throw new NotSupportedException($"{directory}: the chat template does not render the query text.");
        }

        string before = query[..at];
        string querySuffix = query[(at + Marker.Length)..];
        int split = LastSpecialTokenEnd(directory, before);
        string? documentSuffix = null;
        // Text documents rendered with another prefix (another task prompt) keep the query's: no canonical key holds a document prefix.
        if (document.IndexOf(Marker, StringComparison.Ordinal) is var d and >= 0 && document[..d] == before)
        {
            string suffix = document[(d + Marker.Length)..];
            documentSuffix = suffix == querySuffix ? null : suffix;
        }

        return new Prompts(before[..split], before[split..], querySuffix, documentSuffix, image);
    }

    // The template sentence-transformers applies: a named one from additional_chat_templates/, else chat_template.jinja / tokenizer_config.json's.
    private static string? TemplateSource(string directory, string? name)
    {
        if (name is not null)
        {
            string named = Path.Combine(directory, "additional_chat_templates", name + ".jinja");
            if (File.Exists(named))
            {
                return File.ReadAllText(named);
            }

            // processing_kwargs may hold the template text itself.
            return name.Contains("{%", StringComparison.Ordinal) || name.Contains("{{", StringComparison.Ordinal) ? name : null;
        }

        string file = Path.Combine(directory, "chat_template.jinja");
        if (File.Exists(file))
        {
            return File.ReadAllText(file);
        }

        using var config = Json(Path.Combine(directory, "tokenizer_config.json"));
        return config is not null && config.RootElement.TryGetProperty("chat_template", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
    }

    // MultiVectorEncoder.encode_query / encode_document: the task's prompt, else the default prompt (config_sentence_transformers.json).
    private static string? TaskPrompt(string directory, string task)
    {
        using var config = Json(Path.Combine(directory, "config_sentence_transformers.json"));
        if (config is null || !config.RootElement.TryGetProperty("prompts", out var prompts) || prompts.ValueKind != JsonValueKind.Object)
        {
            return null;
        }

        if (prompts.TryGetProperty(task, out var own) && own.ValueKind == JsonValueKind.String)
        {
            return own.GetString();
        }

        return config.RootElement.TryGetProperty("default_prompt_name", out var name) && name.ValueKind == JsonValueKind.String
               && prompts.TryGetProperty(name.GetString()!, out var fallback) && fallback.ValueKind == JsonValueKind.String
            ? fallback.GetString()
            : null;
    }

    // The special tokens tokenizer.json's TemplateProcessing puts around a single sequence (tomaarsen's ColQwen3 appends <|endoftext|>).
    private static (string Lead, string Trail) PostProcessorTokens(string directory)
    {
        using var tok = Json(Path.Combine(directory, "tokenizer.json"));
        if (tok is null || !tok.RootElement.TryGetProperty("post_processor", out var post) || post.ValueKind != JsonValueKind.Object)
        {
            return ("", "");
        }

        var steps = post.TryGetProperty("processors", out var list) && list.ValueKind == JsonValueKind.Array ? list.EnumerateArray().ToArray() : [post];
        string lead = "", trail = "";
        foreach (var step in steps)
        {
            if (!(step.TryGetProperty("type", out var type) && type.GetString() == "TemplateProcessing"
                  && step.TryGetProperty("single", out var single) && single.ValueKind == JsonValueKind.Array))
            {
                continue;
            }

            bool seen = false;
            foreach (var piece in single.EnumerateArray())
            {
                if (piece.TryGetProperty("Sequence", out _))
                {
                    seen = true;
                }
                else if (piece.TryGetProperty("SpecialToken", out var special) && special.TryGetProperty("id", out var id) && id.GetString() is { } text)
                {
                    if (seen)
                    {
                        trail += text;
                    }
                    else
                    {
                        lead += text;
                    }
                }
            }
        }

        return (lead, trail);
    }

    // Where the special tokens in front of the text end: the text after it is tokenized together with the query (BPE merges across it).
    private static int LastSpecialTokenEnd(string directory, string prefix)
    {
        using var tok = Json(Path.Combine(directory, "tokenizer.json"));
        int end = 0;
        if (tok is not null && tok.RootElement.TryGetProperty("added_tokens", out var added) && added.ValueKind == JsonValueKind.Array)
        {
            foreach (var token in added.EnumerateArray())
            {
                if (token.TryGetProperty("content", out var content) && content.GetString() is { Length: > 0 } text
                    && prefix.LastIndexOf(text, StringComparison.Ordinal) is var i and >= 0)
                {
                    end = Math.Max(end, i + text.Length);
                }
            }
        }

        return end;
    }

    private static JsonDocument? Json(string path) => File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path)) : null;
}
