namespace Sharplight.Templating;

/// <summary>A chat message. Give either <see cref="Content"/> (plain text) or <see cref="Parts"/> (multimodal).</summary>
public sealed record ChatMessage(
    string Role,
    string? Content = null,
    IReadOnlyList<ChatContentPart>? Parts = null,
    string? ReasoningContent = null,
    IReadOnlyList<ChatToolCall>? ToolCalls = null,
    string? Name = null,
    string? ToolCallId = null)
{
    /// <summary>
    /// The message with its <see cref="Parts"/> joined into <see cref="Content"/>: text parts as they are, every other part (image) as
    /// <paramref name="mediaToken"/>, in order (for templates that take string content only, <see cref="ChatTemplate.TakesImageParts"/>).
    /// A message without parts is returned as is.
    /// </summary>
    /// <param name="mediaToken">The model's image placeholder (<c>VisionParameters.ImageToken</c>).</param>
    public ChatMessage FlattenParts(string mediaToken)
    {
        ArgumentNullException.ThrowIfNull(mediaToken);
        if (Parts is null)
        {
            return this;
        }

        var sb = new System.Text.StringBuilder();
        foreach (var p in Parts)
        {
            sb.Append(p.Type == "text" ? p.Text : mediaToken);
        }

        return this with { Content = sb.ToString(), Parts = null };
    }

    internal JinjaDict ToValue()
    {
        var d = new JinjaDict { ["role"] = Role };
        if (Parts != null)
        {
            var list = new List<object?>();
            foreach (var p in Parts)
            {
                var pd = new JinjaDict { ["type"] = p.Type };
                if (p.Text != null)
                {
                    pd["text"] = p.Text;
                }

                list.Add(pd);
            }
            d["content"] = list;
        }
        else if (Content != null)
        {
            d["content"] = Content;
        }
        else
        {
            // "" rather than null also for a turn of only tool calls (OpenAI clients send content null or no content there), as
            // vLLM and llama.cpp render it: templates such as Qwen3's test '</think>' in message.content, which fails on None.
            d["content"] = "";
        }

        if (ReasoningContent != null)
        {
            d["reasoning_content"] = ReasoningContent;
        }

        if (ToolCalls is { Count: > 0 })
        {
            var calls = new List<object?>();
            foreach (var c in ToolCalls)
            {
                var fn = new JinjaDict { ["name"] = c.Name, ["arguments"] = JinjaValue.From(c.Arguments) ?? new JinjaDict() };
                var cd = new JinjaDict();
                if (c.Id != null)
                {
                    cd["id"] = c.Id;
                }

                cd["type"] = "function";
                cd["function"] = fn;
                calls.Add(cd);
            }
            d["tool_calls"] = calls;
        }
        if (Name != null)
        {
            d["name"] = Name;
        }

        if (ToolCallId != null)
        {
            d["tool_call_id"] = ToolCallId;
        }

        return d;
    }
}
