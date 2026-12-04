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

    /// <summary>
    /// <paramref name="messages"/> with every <c>system</c> message joined into one leading system message (texts in order, separated by a
    /// blank line), for templates that take no system message after the conversation started (<see cref="ChatTemplate.TakesMidConversationSystem"/>).
    /// A list with at most one system message, already in front, is returned as is.
    /// </summary>
    /// <param name="messages">The conversation.</param>
    public static IReadOnlyList<ChatMessage> FoldSystemMessages(IReadOnlyList<ChatMessage> messages)
    {
        ArgumentNullException.ThrowIfNull(messages);
        int systems = 0;
        int firstSystem = -1;
        for (int i = 0; i < messages.Count; i++)
        {
            if (messages[i].Role == "system")
            {
                systems++;
                if (firstSystem < 0)
                {
                    firstSystem = i;
                }
            }
        }

        if (systems == 0 || (systems == 1 && firstSystem == 0))
        {
            return messages;
        }

        var texts = new List<string>(systems);
        var rest = new List<ChatMessage>(messages.Count - systems + 1);
        foreach (var m in messages)
        {
            if (m.Role != "system")
            {
                rest.Add(m);
            }
            else if ((m.Parts is null ? m.Content : m.FlattenParts("").Content) is { Length: > 0 } text)
            {
                texts.Add(text);
            }
        }

        rest.Insert(0, messages[firstSystem] with { Content = string.Join("\n\n", texts), Parts = null });
        return rest;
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
