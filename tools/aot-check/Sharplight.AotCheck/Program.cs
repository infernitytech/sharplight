using System.Net;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Sharplight.AspNetCore;
using Sharplight.Hosting;

// Starts Sharplight.AspNetCore (a NativeAOT executable when published) and checks that its JSON endpoints answer.
// Usage: Sharplight.AotCheck [MODEL [DEVICE]] — with a chat model (e.g. a small GGUF) it also loads it and runs OpenAI and
// Anthropic requests (plain, streamed, with logprobs, json_schema / json_object) through the server and checks /metrics; DEVICE
// defaults to cpu (metal, cuda:0, vulkan:0, ... work too).
string? modelPath = args.Length > 0 ? args[0] : null;
string device = args.Length > 1 ? args[1] : "cpu";
var builder = WebApplication.CreateSlimBuilder();
builder.WebHost.UseUrls("http://127.0.0.1:0");
builder.Logging.SetMinimumLevel(LogLevel.Warning);
builder.Services.AddSharplight();
builder.Services.AddCudaProvider();
builder.Services.AddSharplightHosting(options =>
{
    if (modelPath is not null)
    {
        options.Models.Add(new HostedModelOptions { Name = "model", Path = modelPath, Device = device, ContextLength = 512 });
    }
});
builder.Services.AddSharplightServer();
await using var app = builder.Build();
app.UseSharplightServer();
app.MapSharplightServer();
await app.StartAsync();

int failures = 0;
using var http = new HttpClient { BaseAddress = new Uri(app.Urls.First()), Timeout = TimeSpan.FromMinutes(5) };
await CheckAsync(HttpMethod.Get, "/health", null, HttpStatusCode.OK, "status");
await CheckAsync(HttpMethod.Get, "/health/live", null, HttpStatusCode.OK, "status");
await CheckAsync(HttpMethod.Get, "/health/ready", null, modelPath is null ? HttpStatusCode.ServiceUnavailable : HttpStatusCode.OK, "status");
await CheckAsync(HttpMethod.Get, "/v1/models", null, HttpStatusCode.OK, "data");
await CheckAsync(HttpMethod.Get, "/admin/status", null, HttpStatusCode.OK, "devices");
await CheckTextAsync("/metrics", "sharplight_");
await CheckAsync(HttpMethod.Post, "/v1/chat/completions", "{\"model\":\"x\"}", HttpStatusCode.BadRequest, "error");
if (modelPath is not null)
{
    await CheckAsync(HttpMethod.Get, "/v1/models/model", null, HttpStatusCode.OK, "id");
    const string Chat = "{\"model\":\"model\",\"max_tokens\":8,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}]";
    string? chat = await CheckAsync(HttpMethod.Post, "/v1/chat/completions", Chat + ",\"logprobs\":true,\"top_logprobs\":2}", HttpStatusCode.OK, "choices");
    Expect(chat is not null && Json(chat)?.GetProperty("usage").GetProperty("completion_tokens").GetInt32() > 0, "chat completion has completion tokens");
    await CheckAsync(HttpMethod.Post, "/v1/chat/completions", Chat + ",\"stream\":true}", HttpStatusCode.OK, null);
    await CheckAsync(HttpMethod.Post, "/v1/completions", "{\"model\":\"model\",\"prompt\":\"Hello\",\"max_tokens\":4,\"temperature\":0,\"logprobs\":2}", HttpStatusCode.OK, "choices");
    await CheckAsync(HttpMethod.Post, "/v1/messages", Chat + "}", HttpStatusCode.OK, "content");
    await CheckAsync(HttpMethod.Post, "/v1/messages", Chat + ",\"stream\":true}", HttpStatusCode.OK, "");

    // Structured output: constrained decoding makes even a tiny model's answer valid JSON of the schema.
    const string Schema = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"population\":{\"type\":\"integer\"}},\"required\":[\"city\",\"population\"],\"additionalProperties\":false}";
    const string Structured = "{\"model\":\"model\",\"max_tokens\":64,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Name a large city and its population.\"}]";
    string? schemaAnswer = await CheckAsync(HttpMethod.Post, "/v1/chat/completions",
        Structured + ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"city\",\"strict\":true,\"schema\":" + Schema + "}}}", HttpStatusCode.OK, "choices");
    CheckStructured(schemaAnswer, content => content.ValueKind == JsonValueKind.Object
        && content.TryGetProperty("city", out var city) && city.ValueKind == JsonValueKind.String
        && content.TryGetProperty("population", out var population) && population.ValueKind == JsonValueKind.Number, "json_schema answer matches the schema");
    // json_object only constrains the answer to some JSON object, so the prompt shows the object's shape: since the chat grammar also allows a
    // ```json fence (#753), SmolLM2-135M's fenced path for "a JSON object with one key, city" keeps adding keys until max_tokens (#1264).
    const string ObjectRequest = "{\"model\":\"model\",\"max_tokens\":256,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Name a large city as a JSON object like {\\\"city\\\": \\\"Paris\\\"}.\"}]";
    string? objectAnswer = await CheckAsync(HttpMethod.Post, "/v1/chat/completions", ObjectRequest + ",\"response_format\":{\"type\":\"json_object\"}}", HttpStatusCode.OK, "choices");
    CheckStructured(objectAnswer, content => content.ValueKind == JsonValueKind.Object, "json_object answer is a JSON object");

    // The served requests show up in the model's metrics.
    await CheckTextAsync("/metrics", "sharplight_requests_submitted_total");
}

await app.StopAsync();
Console.WriteLine(failures == 0 ? "aot-check: all endpoints answered" : $"aot-check: {failures} check(s) failed");
return failures == 0 ? 0 : 1;

JsonElement? Json(string text)
{
    try
    {
        using var document = JsonDocument.Parse(text);
        return document.RootElement.Clone();
    }
    catch (JsonException)
    {
        return null;
    }
}

void Expect(bool ok, string what)
{
    Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {what}");
    failures += ok ? 0 : 1;
}

// The message content of a chat completion parsed as JSON and checked; the output names finish_reason ("length": cut at max_tokens).
void CheckStructured(string? response, Func<JsonElement, bool> valid, string what)
{
    bool ok = false;
    string? content = null;
    string? finish = null;
    if (response is not null && Json(response) is { } root)
    {
        var choice = root.GetProperty("choices")[0];
        content = choice.GetProperty("message").GetProperty("content").GetString();
        finish = choice.TryGetProperty("finish_reason", out var reason) ? reason.GetString() : null;
        ok = content is not null && Json(content) is { } parsed && valid(parsed);
    }

    Expect(ok, $"{what} (finish_reason {finish}): {content}");
}

// A text endpoint (Prometheus metrics) answering 200 with `expected` in its body.
async Task CheckTextAsync(string path, string expected)
{
    using var response = await http.GetAsync(path);
    string text = await response.Content.ReadAsStringAsync();
    bool ok = response.StatusCode == HttpStatusCode.OK && text.Contains(expected, StringComparison.Ordinal);
    Console.WriteLine($"{(ok ? "ok  " : "FAIL")} GET {path} -> {(int)response.StatusCode} ({text.Length} characters, {expected})");
    failures += ok ? 0 : 1;
}

// A JSON body with `property` and the expected status; without a property an OpenAI event stream ending in [DONE], with an empty
// one an Anthropic event stream ending in message_stop. Returns the body when the check passed.
async Task<string?> CheckAsync(HttpMethod method, string path, string? body, HttpStatusCode expected, string? property)
{
    using var request = new HttpRequestMessage(method, path);
    if (body is not null)
    {
        request.Content = new StringContent(body, Encoding.UTF8, "application/json");
    }

    using var response = await http.SendAsync(request);
    string text = await response.Content.ReadAsStringAsync();
    bool ok = response.StatusCode == expected;
    if (property is null)
    {
        ok &= text.Contains("data: [DONE]", StringComparison.Ordinal);
    }
    else if (property.Length == 0)
    {
        ok &= text.Contains("event: message_stop", StringComparison.Ordinal);
    }
    else
    {
        ok &= Json(text) is { ValueKind: JsonValueKind.Object } root && root.TryGetProperty(property, out _);
    }

    string shown = text.Length > 400 ? text[..400] + "..." : text;
    Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {method} {path} -> {(int)response.StatusCode} {shown.ReplaceLineEndings(" ")}");
    failures += ok ? 0 : 1;
    return ok ? text : null;
}
