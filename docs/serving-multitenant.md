# Multi-tenant serving (`Sharplight.AspNetCore`)

The OpenAI- and Anthropic-compatible endpoints of `Sharplight.AspNetCore` serve one process-wide setup by default: the models of one
`ModelHost`, a static key list and global defaults. Hosts that serve several tenants, spaces or endpoints from one process plug in at
these seams (requests run on the engine of the model: the open sequential engine, or a batching engine registered by Sharplight Server); without them everything behaves as before.

| Seam | Interface / type | Default |
|---|---|---|
| Mapping into route groups | `routes.MapSharplightServer(o => ...)` on any `IEndpointRouteBuilder` (e.g. `app.MapGroup("/e/{endpoint}")`) | the root, once |
| Authentication | `IApiKeyValidator` → `ApiKeyValidationResult(IsValid, Principal, Scope)` | a constant-time check of `SharplightServerOptions.ApiKeys` (empty = anonymous) |
| Per-request resolution | `IModelEndpointResolver` → `SharplightRequestContext` | every served model, global defaults, any tools, the key's scope |
| Quotas, rate limits, concurrency | `IRequestAdmission.AdmitAsync(context, model, http)`; throw `ApiException.TooManyRequests(...)` to refuse, return a handle to hold a slot | none |
| Usage | `IUsageObserver.OnRequestCompleted(SharplightUsage)` | none |
| Metrics | `SharplightServerMetrics`, meter `Sharplight.AspNetCore` | always registered |
| Context-reuse isolation (prefix-cache isolation on a batching engine) | `SharplightRequestContext.Scope` → `GenerationRequest.CachePartition` | one partition |

Hooks are taken from the `SharplightEndpointOptions` of the mapping first, then from the container, then the defaults.

## Per-request context

`SharplightRequestContext` is what the resolver returns for a request:

| Property | Effect |
|---|---|
| `Scope` | opaque isolation key (tenant, space, endpoint). Partitions the engine's reusable KV context (`CachePartition`): a request only reuses cached context of requests with the same scope, so a cache hit cannot tell one scope what another sent (timing side channel). The open sequential engine reuses one session's context for a continuing prompt; a batching engine (Sharplight Server) shares blocks across requests inside a partition. Tags usage records and metrics. Null = the default scope. |
| `Principal` | who sends the request (from authentication); reported with the usage |
| `Tenant` | fair-share id for a batching engine's queue (Sharplight Server; the open sequential engine's queue is FIFO and records it only in usage); default: scope plus the end-user id (`user`, `metadata.user_id`) or the key |
| `Models` | alias → registered model name. Only these names are accepted (others answer 404 `model_not_found`, as OpenAI does) and `/v1/models` lists only them; responses report the alias. Null = every served model. |
| `DefaultModel` | alias used when a request names no model |
| `Defaults` | `SharplightRequestDefaults`: sampling defaults, default and maximum generated tokens (requests above the limit are cut to it), request timeout, a default system prompt (put first when the messages have none) |
| `ModelDefaults` | `SharplightRequestDefaults` per alias, applied over `Defaults` field by field once the request's model is known, so the resolver does not have to read the body |
| `AllowedTools` | tool names a request may declare (OpenAI `tools[].function.name`, Anthropic `tools[].name`); others answer 400 `tool_not_allowed`. Null = any. |
| `Properties` | free data for usage observers and admission hooks (e.g. an endpoint or key id) |

Handlers and middleware read it with `HttpContext.GetSharplightRequestContext()`.

## Example: two endpoints with their own keys, models and defaults

```csharp
builder.Services.AddSharplight();
builder.Services.AddSharplightHosting("hosting.json");
builder.Services.AddSharplightServer(o => o.Admin = false);
builder.Services.AddSingleton<IUsageObserver, UsageWriter>();     // e.g. writes usage records

var app = builder.Build();
app.UseSharplightServer();                                                  // CORS and error mapping for the other routes
app.MapSharplightServer(o =>                                                // health and metrics only at the root
{
    o.OpenAi = false;
    o.Anthropic = false;
    o.Retrieval = false;
    o.Audio = false;
    o.Images = false;
    o.TimeSeries = false;
    o.Classification = false;
});
app.MapGroup("/e/{endpoint}").MapSharplightServer(o =>
{
    o.Operations = false;
    o.Metrics = false;
    o.Admin = false;
    o.KeyValidator = new EndpointKeyValidator(keyStore);                    // ApiKeyValidationResult(true, userId, scope: spaceId)
    o.Resolver = new EndpointResolver(endpointStore);                       // models, aliases, defaults, tools of the endpoint
    o.Admission = new QuotaAdmission(quotaStore);                           // ApiException.TooManyRequests(...) when over quota
});
```

Every switch of `SharplightEndpointOptions` is a plain flag, on by default (`SharplightServerOptions` has none): `OpenAi`, `Anthropic`,
`Retrieval`, `Audio`, `Images`, `TimeSeries`, `Classification`, `Operations` (`/health*`), `Metrics` (`/metrics`) and `Admin`, e.g.
`o.Images = false;` serves the host's speech models but no image generation on a route group.

A resolver for such an endpoint might read the route value and return:

```csharp
return new SharplightRequestContext
{
    Scope = authentication.Scope,
    Principal = authentication.Principal,
    Models = new Dictionary<string, string> { ["chat"] = "qwen3-4b", ["embed"] = "bge-small" },
    Defaults = new SharplightRequestDefaults { Sampling = new SamplingOptions { Temperature = 0.3f }, MaxTokensLimit = 4096 },
    AllowedTools = new HashSet<string> { "search" },
    Properties = new Dictionary<string, object?> { ["endpoint"] = endpointId },
};
```

## Usage and metrics

After every API request (also failed ones) each observer gets a `SharplightUsage`: the operation as a short stable name
(`Api`: `openai.chat.completions`, `openai.completions`, `anthropic.messages`, `anthropic.messages.count_tokens`, `openai.embeddings`,
`rerank`, `openai.audio.transcriptions`, ..., see `SharplightApiNames`), the route pattern with its group prefix (`Route`), model alias, scope, principal, the
context, input / cached input / output tokens (streaming and non-streaming; embeddings and rerank count their input tokens), the input / output
audio seconds of speech requests (`InputAudioSeconds` / `OutputAudioSeconds`, #1038: the uploaded recording of transcriptions, translations and a posted
conversation, the speech of `/v1/audio/speech` and of spoken chat answers, the reply of a conversation; a live transcription or conversation WebSocket counts
the client's audio and the model's reply and reports them when the socket ends; speech requests report no tokens), the part of that audio a live session
already reported to an audio quota while it ran (`MeteredAudioSeconds`, see below), whether it streamed, the HTTP status
(an accepted WebSocket reports 200, not the HTTP/1.1 upgrade's 101), the duration and the time to the first streamed token.

**Audio quotas of live sessions (#1177).** A live transcription or conversation WebSocket only reports its usage when it ends, so an
`IRequestAdmission` that enforces an audio quota attaches an `ILiveAudioBudget` to the request (`http.SetSharplightAudioBudget(budget)`).
The session then calls `budget.TryConsume(audio)` with its input plus output audio every `AudioApiOptions.LiveAudioReportInterval`
(default 1 s); when it returns `false` the session sends an `error` event (`rate_limit_error`, code `quota_exceeded`) and closes with 1008.
`SharplightUsage.MeteredAudioSeconds` is what was reported this way, so an observer that adds audio to the same quota adds only the rest.

The same data feeds `System.Diagnostics.Metrics` instruments on the meter `Sharplight.AspNetCore` (collect them with OpenTelemetry's
`AddMeter("Sharplight.AspNetCore")` or `dotnet-counters`):

| Instrument | Unit | Tags |
|---|---|---|
| `sharplight.server.requests` (counter) | request | `sharplight.api`, `sharplight.model`, `sharplight.scope`, `http.response.status_code` |
| `sharplight.server.tokens` (counter) | token | `sharplight.api`, `sharplight.model`, `sharplight.scope`, `sharplight.token.type` (`input`, `cached_input`, `output`) |
| `sharplight.server.audio` (counter) | s | `sharplight.api`, `sharplight.model`, `sharplight.scope`, `sharplight.audio.direction` (`input`, `output`) |
| `sharplight.server.request.duration` (histogram) | s | as requests |
| `sharplight.server.time_to_first_token` (histogram) | s | `sharplight.api`, `sharplight.model`, `sharplight.scope` |

The Prometheus text on `/metrics` carries the engine metrics per model (what the sequential engine reports: docs/api-overview.md, section 4).

## In-process callers: `ServingChatClient`

Code in the same process (a chat UI, an agent) can use a model of the host through Microsoft.Extensions.AI with the same isolation:
`new ServingChatClient(modelService, new ServingChatClientOptions { Tenant = ..., CachePartition = scope, DefaultSystemPrompt = ... })`
(`Sharplight.Extensions.AI`) is an `IChatClient` over the serving engine; its requests share the engine (and its FIFO queue) with the HTTP traffic. On a batching
engine from Sharplight Server they are also batched with it, queued fairly per tenant and isolated in the prefix cache per partition. Per call, `ChatOptions.AdditionalProperties` can override
the tenant, partition and priority (`ServingChatClient.TenantProperty`, `CachePartitionProperty`, `PriorityProperty`).

## Stored state

The serving layer keeps no per-request state between requests (no stored responses, files or batches): conversations are sent by
the client. Hosts that add stateful APIs key that state by `Scope` and `Principal` of the request context.
