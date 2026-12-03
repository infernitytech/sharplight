using System.Net;
using System.Text.Json;
using Sharplight.AspNetCore;
using Sharplight.Runtime;

namespace Sharplight.Serving.Tests;

/// <summary>OpenAI Responses API (<c>POST /v1/responses</c>, #1007) over the fake decoder.</summary>
public class ResponsesApiTests
{
    private const string Tools = """
        "tools":[{"type":"function","name":"get_weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"}}}},
                 {"type":"web_search"}]
        """;

    private static string Prompt(ApiHost h) => System.Text.Encoding.UTF8.GetString([.. h.Decoder.Context(0).Where(t => t < 256).Select(t => (byte)t)]);

    private static List<JsonElement> Payloads(List<(string? Event, string Data)> events)
        => [.. events.Select(e => JsonDocument.Parse(e.Data).RootElement.Clone())];

    [Fact]
    public async Task NonStreaming_WireFormat()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("Hello!");
        var (st, b) = await h.PostJson("/v1/responses", """{"model":"m","input":"hi","instructions":"Be terse.","temperature":0,"store":false}""");
        Assert.Equal(HttpStatusCode.OK, st);
        Assert.StartsWith("resp_", b.GetProperty("id").GetString());
        Assert.Equal("response", b.GetProperty("object").GetString());
        Assert.Equal("completed", b.GetProperty("status").GetString());
        Assert.Equal("fake-model", b.GetProperty("model").GetString());
        Assert.Equal("Be terse.", b.GetProperty("instructions").GetString());
        Assert.False(b.GetProperty("store").GetBoolean());
        Assert.Equal(JsonValueKind.Null, b.GetProperty("error").ValueKind);
        var item = b.GetProperty("output").EnumerateArray().Single();
        Assert.Equal("message", item.GetProperty("type").GetString());
        Assert.StartsWith("msg_", item.GetProperty("id").GetString());
        Assert.Equal("assistant", item.GetProperty("role").GetString());
        Assert.Equal("completed", item.GetProperty("status").GetString());
        var part = item.GetProperty("content")[0];
        Assert.Equal("output_text", part.GetProperty("type").GetString());
        Assert.Equal("Hello!", part.GetProperty("text").GetString());
        var u = b.GetProperty("usage");
        Assert.True(u.GetProperty("input_tokens").GetInt32() > 0);
        Assert.Equal(6, u.GetProperty("output_tokens").GetInt32());
        Assert.Equal(u.GetProperty("input_tokens").GetInt32() + 6, u.GetProperty("total_tokens").GetInt32());
        Assert.Contains("<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nhi<|im_end|>", Prompt(h));
    }

    [Fact]
    public async Task MaxOutputTokens_IsIncomplete()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("alpha beta gamma");
        var (_, b) = await h.PostJson("/v1/responses", """{"model":"m","input":"hi","max_output_tokens":3}""");
        Assert.Equal("incomplete", b.GetProperty("status").GetString());
        Assert.Equal("max_output_tokens", b.GetProperty("incomplete_details").GetProperty("reason").GetString());
        Assert.Equal("alp", b.GetProperty("output")[0].GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Fact]
    public async Task ItemHistory_IsRendered_FunctionCallAndOutputRoundTrip()
    {
        await using var h = await ApiHost.Create(slots: 1);
        h.Decoder.Script("Sunny.");
        var (st, _) = await h.PostJson("/v1/responses", $$"""
            {"model":"m","instructions":"Be terse.","store":false,{{Tools}},
             "input":[{"type":"message","role":"developer","content":[{"type":"input_text","text":"Sandbox: none."}]},
                      {"type":"message","role":"user","content":[{"type":"input_text","text":"weather?"}]},
                      {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"look it up"}]},
                      {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking."}]},
                      {"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Paris\"}"},
                      {"type":"function_call_output","call_id":"call_1","output":"sunny"},
                      {"role":"user","content":"thanks"}]}
            """);
        Assert.Equal(HttpStatusCode.OK, st);
        var prompt = Prompt(h);
        // Instructions and the leading developer message are one system message.
        Assert.Contains("<|im_start|>system\nBe terse.\n\nSandbox: none.<|im_end|>\n<|im_start|>user\nweather?<|im_end|>", prompt);
        Assert.Contains("<|im_start|>assistant\nChecking.[call get_weather {\"city\": \"Paris\"}]<|im_end|>", prompt);
        Assert.Contains("<|im_start|>tool\nsunny<|im_end|>\n<|im_start|>user\nthanks<|im_end|>", prompt);
        Assert.Contains("TOOLS:", prompt);
        Assert.Contains("get_weather", prompt);
        Assert.DoesNotContain("web_search", prompt);
    }

    [Fact]
    public async Task CallOnlyAssistantTurn_HasEmptyContent_ForTemplatesThatSearchIt()
    {
        // Qwen3's template tests `'</think>' in message.content` on assistant turns; a null content fails rendering.
        const string template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.role == 'assistant' and '</think>' in m.content %}T{% endif %}" +
            "{% if m.content %}{{ m.content }}{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n\u0001{% endif %}";
        await using var h = await ApiHost.Create(template: template);
        h.Decoder.Script("Done.");
        var (st, b) = await h.PostJson("/v1/responses", """
            {"model":"m","input":[{"role":"user","content":"go"},
              {"type":"function_call","call_id":"call_1","name":"f","arguments":"{}"},
              {"type":"function_call_output","call_id":"call_1","output":"ok"}]}
            """);
        Assert.Equal(HttpStatusCode.OK, st);
        Assert.Equal("Done.", b.GetProperty("output")[0].GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Fact]
    public async Task FunctionCall_Response()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call>");
        var (_, b) = await h.PostJson("/v1/responses", $$"""{"model":"m","input":"w?",{{Tools}},"tool_choice":"auto"}""");
        Assert.Equal("completed", b.GetProperty("status").GetString());
        var item = b.GetProperty("output").EnumerateArray().Single();
        Assert.Equal("function_call", item.GetProperty("type").GetString());
        Assert.StartsWith("fc_", item.GetProperty("id").GetString());
        Assert.StartsWith("call_", item.GetProperty("call_id").GetString());
        Assert.Equal("get_weather", item.GetProperty("name").GetString());
        Assert.Equal("Oslo", JsonDocument.Parse(item.GetProperty("arguments").GetString()!).RootElement.GetProperty("city").GetString());
        // Only function tools are echoed.
        Assert.Equal("get_weather", b.GetProperty("tools").EnumerateArray().Single().GetProperty("name").GetString());
    }

    [Fact]
    public async Task Reasoning_IsAReasoningItem()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("<think>pondering</think>\n\nanswer");
        var (_, b) = await h.PostJson("/v1/responses", """{"model":"m","input":"hi","reasoning":{"effort":"high","summary":"auto"}}""");
        var output = b.GetProperty("output");
        Assert.Equal("reasoning", output[0].GetProperty("type").GetString());
        Assert.StartsWith("rs_", output[0].GetProperty("id").GetString());
        Assert.Equal("pondering", output[0].GetProperty("content")[0].GetProperty("text").GetString());
        Assert.Equal("message", output[1].GetProperty("type").GetString());
        Assert.Equal("answer", output[1].GetProperty("content")[0].GetProperty("text").GetString());
        Assert.Equal("high", b.GetProperty("reasoning").GetProperty("effort").GetString());
    }

    [Fact]
    public async Task Streaming_TextEventSequence()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("Hi!");
        var ev = await h.PostSse("/v1/responses", """{"model":"m","input":"hi","stream":true}""");
        Assert.Equal(
            ["response.created", "response.in_progress", "response.output_item.added", "response.content_part.added",
             "response.output_text.delta", "response.output_text.delta", "response.output_text.delta",
             "response.output_text.done", "response.content_part.done", "response.output_item.done", "response.completed"],
            ev.Select(e => e.Event).ToArray());
        var payloads = Payloads(ev);
        // Every payload repeats its event name in "type" and numbers itself.
        Assert.All(ev.Zip(payloads), p => Assert.Equal(p.First.Event, p.Second.GetProperty("type").GetString()));
        Assert.Equal(Enumerable.Range(0, ev.Count), payloads.Select(p => p.GetProperty("sequence_number").GetInt32()));
        var created = payloads[0].GetProperty("response");
        Assert.Equal("in_progress", created.GetProperty("status").GetString());
        Assert.Equal(0, created.GetProperty("output").GetArrayLength());
        string itemId = payloads[2].GetProperty("item").GetProperty("id").GetString()!;
        Assert.All(payloads.Where(p => p.GetProperty("type").GetString()!.StartsWith("response.output_text")), p => Assert.Equal(itemId, p.GetProperty("item_id").GetString()));
        Assert.Equal("Hi!", string.Concat(payloads.Where(p => p.GetProperty("type").GetString() == "response.output_text.delta").Select(p => p.GetProperty("delta").GetString())));
        Assert.Equal("Hi!", payloads[7].GetProperty("text").GetString());
        var done = payloads[^1].GetProperty("response");
        Assert.Equal("completed", done.GetProperty("status").GetString());
        Assert.Equal(created.GetProperty("id").GetString(), done.GetProperty("id").GetString());
        Assert.Equal(itemId, done.GetProperty("output")[0].GetProperty("id").GetString());
        Assert.Equal("Hi!", done.GetProperty("output")[0].GetProperty("content")[0].GetProperty("text").GetString());
        Assert.Equal(3, done.GetProperty("usage").GetProperty("output_tokens").GetInt32());
    }

    [Fact]
    public async Task Streaming_ReasoningTextAndFunctionCallItems()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("<think>t</think>\n\nSure.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</tool_call>");
        var ev = await h.PostSse("/v1/responses", $$"""{"model":"m","input":"x","stream":true,{{Tools}}}""");
        var payloads = Payloads(ev);
        var added = payloads.Where(p => p.GetProperty("type").GetString() == "response.output_item.added").ToList();
        Assert.Equal(["reasoning", "message", "function_call"], added.Select(a => a.GetProperty("item").GetProperty("type").GetString()));
        Assert.Equal([0, 1, 2], added.Select(a => a.GetProperty("output_index").GetInt32()));
        Assert.Equal(3, payloads.Count(p => p.GetProperty("type").GetString() == "response.output_item.done"));
        Assert.Contains(payloads, p => p.GetProperty("type").GetString() == "response.reasoning_text.delta" && p.GetProperty("delta").GetString() == "t");
        var args = payloads.Single(p => p.GetProperty("type").GetString() == "response.function_call_arguments.delta").GetProperty("delta").GetString()!;
        Assert.Equal("Oslo", JsonDocument.Parse(args).RootElement.GetProperty("city").GetString());
        var argsDone = payloads.Single(p => p.GetProperty("type").GetString() == "response.function_call_arguments.done");
        Assert.Equal("get_weather", argsDone.GetProperty("name").GetString());
        var final = payloads[^1].GetProperty("response");
        Assert.Equal("response.completed", payloads[^1].GetProperty("type").GetString());
        Assert.Equal(["reasoning", "message", "function_call"], final.GetProperty("output").EnumerateArray().Select(o => o.GetProperty("type").GetString()));
        Assert.Equal(added[2].GetProperty("item").GetProperty("call_id").GetString(), final.GetProperty("output")[2].GetProperty("call_id").GetString());
    }

    [Fact]
    public async Task Streaming_MaxOutputTokens_EndsIncomplete()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("alpha beta gamma");
        var ev = await h.PostSse("/v1/responses", """{"model":"m","input":"hi","stream":true,"max_output_tokens":3}""");
        Assert.Equal("response.incomplete", ev[^1].Event);
        var response = JsonDocument.Parse(ev[^1].Data).RootElement.GetProperty("response");
        Assert.Equal("max_output_tokens", response.GetProperty("incomplete_details").GetProperty("reason").GetString());
    }

    [Fact]
    public async Task JsonSchemaFormat_ConstrainsTheAnswer()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("""{"city":"Rome"}""");
        var (st, b) = await h.PostJson("/v1/responses", """
            {"model":"m","input":"city?","text":{"format":{"type":"json_schema","name":"c","strict":true,
             "schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}}
            """);
        Assert.Equal(HttpStatusCode.OK, st);
        Assert.Equal("Rome", JsonDocument.Parse(b.GetProperty("output")[0].GetProperty("content")[0].GetProperty("text").GetString()!).RootElement.GetProperty("city").GetString());
        Assert.Equal("json_schema", b.GetProperty("text").GetProperty("format").GetProperty("type").GetString());
    }

    [Theory]
    [InlineData("""{"model":"m","input":"hi","previous_response_id":"resp_1"}""", "previous_response_id")]
    [InlineData("""{"model":"m","input":[{"type":"item_reference","id":"msg_1"}]}""", "input[0]")]
    [InlineData("""{"model":"m"}""", "input")]
    [InlineData("""{"model":"m","input":[{"type":"file_search_call","id":"x"}]}""", "input[0]")]
    [InlineData("""{"model":"m","input":"hi","tool_choice":{"type":"web_search"}}""", "tool_choice")]
    public async Task UnsupportedRequests_AreRefused(string body, string param)
    {
        await using var h = await ApiHost.Create();
        var (st, b) = await h.PostJson("/v1/responses", body);
        Assert.Equal(HttpStatusCode.BadRequest, st);
        Assert.Equal("invalid_request_error", b.GetProperty("error").GetProperty("type").GetString());
        Assert.Equal(param, b.GetProperty("error").GetProperty("param").GetString());
    }

    [Fact]
    public async Task Failures_AreErrorResponseAndResponseFailed()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.Script("abc");
        h.Decoder.Fault = _ => throw new DeviceExecutionException("fake", "injected");
        var (st, b) = await h.PostJson("/v1/responses", """{"model":"m","input":"hi"}""");
        Assert.Equal(HttpStatusCode.InternalServerError, st);
        Assert.True(b.TryGetProperty("error", out _));

        var ev = await h.PostSse("/v1/responses", """{"model":"m","input":"hi","stream":true}""");
        Assert.Equal("response.failed", ev[^1].Event);
        var response = JsonDocument.Parse(ev[^1].Data).RootElement.GetProperty("response");
        Assert.Equal("failed", response.GetProperty("status").GetString());
        Assert.Contains("injected", response.GetProperty("error").GetProperty("message").GetString());
        Assert.DoesNotContain(ev, e => e.Event == "response.completed");
    }

    [Fact]
    public void ApiName_IsOpenAiResponses()
    {
        Assert.Equal(SharplightApiNames.OpenAiResponses, SharplightApiNames.Of("/e/{endpoint}/v1/responses"));
    }
}
