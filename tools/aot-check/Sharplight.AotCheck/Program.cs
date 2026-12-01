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
// Anthropic requests (plain, streamed, with logprobs) through the server; DEVICE defaults to cpu (cuda:0, vulkan:0, ... work too).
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
await CheckAsync(HttpMethod.Get, "/health/ready", null, modelPath is null ? HttpStatusCode.ServiceUnavailable : HttpStatusCode.OK, "status");
await CheckAsync(HttpMethod.Get, "/v1/models", null, HttpStatusCode.OK, "data");
await CheckAsync(HttpMethod.Get, "/admin/status", null, HttpStatusCode.OK, "devices");
await CheckAsync(HttpMethod.Post, "/v1/chat/completions", "{\"model\":\"x\"}", HttpStatusCode.BadRequest, "error");
if (modelPath is not null)
{
    const string Chat = "{\"model\":\"model\",\"max_tokens\":8,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}]";
    await CheckAsync(HttpMethod.Post, "/v1/chat/completions", Chat + ",\"logprobs\":true,\"top_logprobs\":2}", HttpStatusCode.OK, "choices");
    await CheckAsync(HttpMethod.Post, "/v1/chat/completions", Chat + ",\"stream\":true}", HttpStatusCode.OK, null);
    await CheckAsync(HttpMethod.Post, "/v1/completions", "{\"model\":\"model\",\"prompt\":\"Hello\",\"max_tokens\":4,\"temperature\":0,\"logprobs\":2}", HttpStatusCode.OK, "choices");
    await CheckAsync(HttpMethod.Post, "/v1/messages", Chat + "}", HttpStatusCode.OK, "content");
}

await app.StopAsync();
Console.WriteLine(failures == 0 ? "aot-check: all endpoints answered" : $"aot-check: {failures} check(s) failed");
return failures == 0 ? 0 : 1;

// A JSON body with `property` (or, without one, a server-sent event stream ending in [DONE]) and the expected status.
async Task CheckAsync(HttpMethod method, string path, string? body, HttpStatusCode expected, string? property)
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
    else
    {
        try
        {
            using var document = JsonDocument.Parse(text);
            ok &= document.RootElement.TryGetProperty(property, out _);
        }
        catch (JsonException)
        {
            ok = false;
        }
    }

    string shown = text.Length > 400 ? text[..400] + "..." : text;
    Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {method} {path} -> {(int)response.StatusCode} {shown.ReplaceLineEndings(" ")}");
    failures += ok ? 0 : 1;
}
