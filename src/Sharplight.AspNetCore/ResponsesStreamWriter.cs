using System.Text;
using System.Text.Json.Nodes;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.AspNetCore;

/// <summary>
/// Writes the output items of one streamed OpenAI Responses API answer (<c>/v1/responses</c>): consecutive text or reasoning deltas share
/// a <c>message</c> or <c>reasoning</c> item, each tool call is a <c>function_call</c> item of its own. Every event carries its
/// <c>type</c> and a running <c>sequence_number</c>; the finished items are kept for the final response object.
/// </summary>
internal sealed class ResponsesStreamWriter(SseWriter sse)
{
    private readonly StringBuilder _text = new();
    private int _sequence;
    private JsonObject? _open;
    private string? _openKind;

    /// <summary>The items finished so far, in output order (the <c>output</c> of the final response).</summary>
    public List<JsonObject> Output { get; } = [];

    /// <summary>Writes an event of <paramref name="type"/> with the given fields (buffered until the pump flushes).</summary>
    public void Event(string type, JsonObject fields)
    {
        var payload = new JsonObject { ["type"] = type, ["sequence_number"] = _sequence++ };
        foreach (var (key, value) in fields.ToList())
        {
            fields.Remove(key);
            payload[key] = value;
        }

        sse.Event(type, payload);
    }

    /// <summary>Appends answer text, opening a <c>message</c> item when another kind is open.</summary>
    public void Text(string delta)
    {
        if (OpenIfNot("message"))
        {
            Event("response.content_part.added", new JsonObject
            {
                ["item_id"] = ItemId, ["output_index"] = Output.Count, ["content_index"] = 0, ["part"] = ResponsesApi.OutputText(""),
            });
        }

        _text.Append(delta);
        Event("response.output_text.delta", new JsonObject
        {
            ["item_id"] = ItemId, ["output_index"] = Output.Count, ["content_index"] = 0, ["delta"] = delta, ["logprobs"] = new JsonArray(),
        });
    }

    /// <summary>Appends reasoning text, opening a <c>reasoning</c> item when another kind is open.</summary>
    public void Reasoning(string delta)
    {
        if (OpenIfNot("reasoning"))
        {
            Event("response.content_part.added", new JsonObject
            {
                ["item_id"] = ItemId, ["output_index"] = Output.Count, ["content_index"] = 0, ["part"] = ResponsesApi.ReasoningText(""),
            });
        }

        _text.Append(delta);
        Event("response.reasoning_text.delta", new JsonObject
        {
            ["item_id"] = ItemId, ["output_index"] = Output.Count, ["content_index"] = 0, ["delta"] = delta,
        });
    }

    /// <summary>Writes a complete <c>function_call</c> item whose arguments arrive as one delta.</summary>
    public void FunctionCall(ToolCall call)
    {
        Close();
        var item = ResponsesApi.FunctionCallItem(call);
        string id = (string)item["id"]!;
        var added = (JsonObject)item.DeepClone();
        added["arguments"] = "";
        added["status"] = "in_progress";
        Event("response.output_item.added", new JsonObject { ["output_index"] = Output.Count, ["item"] = added });
        Event("response.function_call_arguments.delta", new JsonObject { ["item_id"] = id, ["output_index"] = Output.Count, ["delta"] = call.ArgumentsJson });
        Event("response.function_call_arguments.done", new JsonObject
        {
            ["item_id"] = id, ["output_index"] = Output.Count, ["name"] = call.Name, ["arguments"] = call.ArgumentsJson,
        });
        Done(item);
    }

    /// <summary>Finishes the open text or reasoning item, if any.</summary>
    public void Close()
    {
        if (_open is not { } item)
        {
            return;
        }

        string text = _text.ToString();
        var content = (JsonArray)item["content"]!;
        if (_openKind == "message")
        {
            Event("response.output_text.done", new JsonObject
            {
                ["item_id"] = ItemId, ["output_index"] = Output.Count, ["content_index"] = 0, ["text"] = text, ["logprobs"] = new JsonArray(),
            });
            content.Add((JsonNode)ResponsesApi.OutputText(text));
        }
        else
        {
            Event("response.reasoning_text.done", new JsonObject { ["item_id"] = ItemId, ["output_index"] = Output.Count, ["content_index"] = 0, ["text"] = text });
            content.Add((JsonNode)ResponsesApi.ReasoningText(text));
        }

        Event("response.content_part.done", new JsonObject
        {
            ["item_id"] = ItemId, ["output_index"] = Output.Count, ["content_index"] = 0, ["part"] = content[0]!.DeepClone(),
        });
        item["status"] = "completed";
        _open = null;
        _openKind = null;
        _text.Clear();
        Done(item);
    }

    private string ItemId => (string)_open!["id"]!;

    /// <summary>Opens an item of <paramref name="kind"/> unless one is open; true when it opened one.</summary>
    private bool OpenIfNot(string kind)
    {
        if (_openKind == kind)
        {
            return false;
        }

        Close();
        _open = kind == "message" ? ResponsesApi.MessageItem(null, "in_progress") : ResponsesApi.ReasoningItem(null);
        _openKind = kind;
        Event("response.output_item.added", new JsonObject { ["output_index"] = Output.Count, ["item"] = _open.DeepClone() });
        return true;
    }

    private void Done(JsonObject item)
    {
        Event("response.output_item.done", new JsonObject { ["output_index"] = Output.Count, ["item"] = item.DeepClone() });
        Output.Add(item);
    }
}
