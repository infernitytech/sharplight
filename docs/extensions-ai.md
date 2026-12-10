# Microsoft.Extensions.AI and Agent Framework adapters

Research snapshot: 2026-11-13. Everything below was restored and built against .NET 11 (SDK 11.0.100).

## What exists

### Microsoft.Extensions.AI (MEAI)

| Package | Version | Notes |
|---|---|---|
| `Microsoft.Extensions.AI.Abstractions` | 11.0.0 (stable) | `IChatClient`, `IEmbeddingGenerator<,>`, content types, `ChatOptions` |
| `Microsoft.Extensions.AI` | 11.0.0 (stable) | `ChatClientBuilder`, `UseFunctionInvocation()`, `AddChatClient(...)` DI, logging/OTel/caching middleware |

Shape of the API we implement:

- `IChatClient`: `GetResponseAsync(IEnumerable<ChatMessage>, ChatOptions?, ct)`, `GetStreamingResponseAsync(...)` returning `IAsyncEnumerable<ChatResponseUpdate>`, `GetService(Type, key)`, `IDisposable`.
- `ChatOptions`: `Temperature`, `TopP`, `TopK`, `MaxOutputTokens`, `StopSequences`, `Seed`, `FrequencyPenalty`, `PresencePenalty`, `ModelId`, `Instructions`, `ResponseFormat` (`ChatResponseFormat.Text/Json/ForJsonSchema`), `Tools` (`AITool`; `AIFunction`/`AIFunctionDeclaration` carry name, description and a JSON schema), `ToolMode` (`Auto/None/Required`), `AdditionalProperties`.
- Content model: `TextContent`, `TextReasoningContent`, `DataContent` (inline bytes + media type), `UriContent`, `FunctionCallContent` (CallId, Name, Arguments), `FunctionResultContent`, `UsageContent` (`UsageDetails` input/output/total tokens). Streaming updates carry these incrementally; `updates.ToChatResponse()` folds them into a `ChatResponse`.
- Tool calling is split in two on purpose: the client only reports `FunctionCallContent` (finish reason `ToolCalls`); the `FunctionInvokingChatClient` middleware executes the `AIFunction`s and re-calls the inner client with `FunctionResultContent` until the model answers. A provider therefore only needs to (a) render tool definitions and (b) parse calls.
- `IEmbeddingGenerator<string, Embedding<float>>`: `GenerateAsync(IEnumerable<string>, EmbeddingGenerationOptions?, ct)`.

### Microsoft Agent Framework

| Package | Version | Notes |
|---|---|---|
| `Microsoft.Agents.AI.Abstractions` / `Microsoft.Agents.AI` | 1.28.0 (stable) | `AIAgent`, `ChatClientAgent` (an agent = `IChatClient` + instructions + tools), sessions, workflows |
| `Microsoft.Agents.AI.Hosting` | 1.28.0-preview.261106.1 | DI/host integration: `builder.AddAIAgent("name", instructions)` returns an agent builder that resolves the registered `IChatClient` |
| `Microsoft.Agents.AI.Hosting.OpenAI` | 1.28.0-alpha.261106.1 | OpenAI-compatible HTTP endpoints for an agent (below) |
| `Microsoft.Agents.AI.Hosting.A2A(.AspNetCore)`, `.AGUI.AspNetCore` | 1.28.0-preview.261106.1 | Agent-to-agent and AG-UI protocols (not used here) |

`Microsoft.Agents.AI.Hosting.OpenAI` is real and restorable. It targets net8/9/10 and restores and runs fine on net11. It depends on the `OpenAI` SDK (>= 2.14) for the wire types, `Microsoft.Extensions.AI` >= 10.11 and `Microsoft.ML.Tokenizers`. API:

```csharp
builder.Services.AddChatClient(...);          // any IChatClient
builder.AddOpenAIChatCompletions();           // services for /chat/completions
builder.AddOpenAIResponses();                 // services for /responses
builder.AddOpenAIConversations();             // conversation store for the Responses API
var agent = builder.AddAIAgent("assistant", instructions: "...");
app.MapOpenAIChatCompletions(agent);          // POST /assistant/v1/chat/completions (stream: SSE chunks)
app.MapOpenAIResponses(agent);                // POST /assistant/v1/responses (+ response.* streaming events)
app.MapOpenAIConversations();                 // /v1/conversations
```

Paths can be overridden (`path:` / `responsesPath:`); several agents can be mapped side by side (the agent name is the route prefix and the accepted `model` value).

## What we use

- New library `src/Sharplight.Extensions.AI` (`Microsoft.Extensions.AI` 11.0.0; no image codecs, see Limits): `SharplightChatClient : IChatClient`, `ITextGenerationBackend` (engine abstraction), `SessionGenerationBackend`, `AddSharplightChatClient(o => ...)` DI helpers (load options from Microsoft.Extensions.Options, the model through the container's `ModelLoader`; returns `ChatClientBuilder`, so `.UseFunctionInvocation()` etc. chain on).
- Sample `samples/Sharplight.AgentHost`: `SharplightChatClient` + `Microsoft.Agents.AI.Hosting(.OpenAI)` = a local model on `/assistant/v1/chat/completions` and `/assistant/v1/responses` in about 40 lines. Smoke-tested with Qwen3.5-0.8B (non-streaming and SSE streaming both work, usage is returned).
- Central package versions are in `Directory.Packages.props`.

## How the adapter works

1. Messages (`ChatMessage` + `ChatOptions.Instructions`) are mapped to Sharplight.Templating messages: system text is hoisted into one leading system message, `TextReasoningContent` becomes `reasoning_content`, `FunctionCallContent` becomes `tool_calls`, `FunctionResultContent` becomes `role: tool` messages with `tool_call_id`, images become `image` parts.
2. The model's own Jinja chat template (`tokenizer.chat_template`) renders prompt text; `tools` are passed to the template, `enable_thinking` too. Extra template variables: `SharplightChatClientOptions.TemplateVariables` or `ChatOptions.AdditionalProperties["template.<name>"]`.
3. The backend tokenizes and runs the generator; text streams back through Core's `ChatOutputParser` (the same parser as the serving endpoints and Studio, so every path splits an output the same way), which trims stop sequences, splits reasoning (`<think>` blocks, Gemma 4's `<|channel>thought … <channel|>` channel — markers detected from the chat template by `ReasoningMarkers.ForTemplate`, #693 —, a block the prompt already opened, or gpt-oss harmony analysis messages) into `TextReasoningContent`, and extracts calls to the offered tools into `FunctionCallContent` (finish reason `ToolCalls`).
4. The final update carries `UsageContent` (prompt tokens, generated tokens) and the finish reason (`Stop`, `Length`, `ToolCalls`).

Option mapping: `Temperature`, `TopP`, `TopK`, `Seed`, `MaxOutputTokens` (default 1024, clamped to remaining context), `StopSequences` map directly. `ModelId` only affects the reported model name. Frequency/presence penalties are ignored (Sharplight has a repetition penalty with different semantics).

Tool calling: formats are pluggable through `IToolCallParser` (each parser names the `StartMarker` / `EndMarker` of the blocks it reads) and `SharplightChatClientOptions.ToolCallParsers`; with a custom list, the first parser's markers delimit the blocks and every parser with the same markers is tried in order. Built in (when `ToolCallParsers` is null): Hermes/Qwen2.5/Qwen3 (`<tool_call>{"name":..,"arguments":{..}}</tool_call>`) and Qwen3.5/Qwen3-Coder XML (`<function=..><parameter=..>`). XML parameter values are coerced using the declared JSON-schema type. Gemma 4 (#733): when the chat template is Gemma 4's (`ToolCallFormats.ForTemplate` returns `[Gemma4]`) and no custom parsers are set, the client reads `<|tool_call>call:NAME{key:value,...}<tool_call|>` with its Gemma 4 parser (arguments in `Gemma4Values` notation → JSON; parameters declared `string` stay strings), and a call that starts inside the open thought channel ends the reasoning (`ReasoningMarkers.EndsAtToolCall`). Phi-4-mini (#2812): when `ToolCallFormats.ForTemplate` returns `[Phi4]` (the template declares tools in `<|tool|>…<|/tool|>`), the client reads `<|tool_call|>[{"name":..,"arguments":{..}}, ...]<|/tool_call|>` — one block, one `FunctionCallContent` per list entry (`IToolCallParser.TryParseAll`; its default wraps `TryParse`, so a parser of one call per block implements `TryParse` only) — and keeps those marker tokens visible although the template never writes them. Custom parsers turn the detection off. Tool calls in the history go to the template with `arguments` as a mapping, as Gemma 4's template requires.

## Limits

- Generation is serialized: the backend of `new SharplightChatClient(LlmModel, ...)` owns one `InferenceSession` and runs one request at a time (others wait on a semaphore). Each request starts from an empty context; there is no prefix/KV reuse across requests, so multi-turn chats re-prefill the whole history.
- Serving engine: `ServingChatClient` is an `IChatClient` over the serving layer (`ModelService`, e.g. a chat model leased from a `ModelHost`): requests share the model's engine with every other request. On the open sequential engine they run one at a time per session through a FIFO queue; `ServingChatClientOptions.Tenant` / `Priority` (per call: `ChatOptions.AdditionalProperties[ServingChatClient.TenantProperty]`, `PriorityProperty`) take effect only on a batching engine (Sharplight Server), which also batches the requests and isolates its prefix cache per `CachePartition` (`CachePartitionProperty`); on the sequential engine `CachePartition` keeps a session's reusable context apart; the serving layer's chat template, reasoning and tool-call parsing apply. Text, reasoning, tool calls and tool results (each result of a tool message — parallel calls — is its own `tool` turn; non-string results as compact JSON) are mapped, images where the service takes them and recordings (`DataContent` with an `audio/*` media type → `ChatPart.FromAudio`; WAV unless `ModelServiceOptions.AudioDecoder` decodes others) where it takes audio (`ModelService.SupportsAudio`, MiniCPM-o, #846); every part of an engine event (text, reasoning, tool call, usage, finish) lands in one update. `ServingChatClient.ReasoningModelDefaultProperty` (`true`) turns thinking on at the model's own default effort instead of naming one (it applies while `Reasoning.Effort` is unset or `Medium`). The client never owns the service or its lease: wrap it in a `DelegatingChatClient` that disposes the lease. See [serving-multitenant.md](serving-multitenant.md).
- Tools are best-effort: the template must support `tools` and the model must have been trained on its format; small models often do not call tools reliably. `ToolMode.Required` / a specific function cannot be enforced (no constrained decoding); `ToolMode.None` omits the tools. Hosted tools (web search etc.) are ignored. Parallel calls work if the model emits several `<tool_call>` blocks. Parallel Gemma 4 calls are several `<|tool_call>` blocks; Phi-4-mini lists them in one block. Formats not listed above (Llama 3 `<|python_tag|>`, Mistral `[TOOL_CALLS]`) need a custom parser/markers (the serving `ModelService` / `ServingChatClient` path detects them from the template).
- `ResponseFormat.Json` / `ForJsonSchema` only adds an instruction to the system prompt; output is not grammar-constrained and may be invalid JSON.
- Images: `DataContent` with an `image/*` media type, user messages only, when `LlmModel.SupportsImages` (vision tower or mmproj loaded). `UriContent` is not downloaded. The package carries no image codecs (#2335): a client registered with `AddSharplightChatClient` decodes with the container's `IImageDecoder` (`services.AddImageCodecs()` of `Sharplight.Images`, part of `services.AddSharplight()`: JPEG, PNG, WebP, GIF, BMP — the same pixels as the hosting path), a client built by hand with `SharplightChatClientOptions.ImageDecoder` (e.g. `content => ImageCodec.Decode(content.Data.Span)`); without a decoder only PNG is read and other formats throw `NotSupportedException`. `SharplightImageGenerator` decodes image-to-image originals the same way (constructor argument `imageDecoder`, the container's decoder with `AddSharplightImageGenerator`). With a vision model the session runs on the multimodal decoder graph. Prompts with images skip the prompt-length clamp. Audio `DataContent` is refused with a `NotSupportedException` pointing to `ServingChatClient` (audio input exists only on the serving path).
- Thinking: per request `ChatOptions.Reasoning` (effort `None` = off, any other = on; `ServingChatClient.ReasoningModelDefaultProperty` = on), else `SharplightChatClientOptions.DefaultReasoning`; without either it is off (`enable_thinking` false). Reasoning is returned as `TextReasoningContent`.
- Embeddings: `SharplightEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<float>>` over any `Sharplight.Embeddings.ITextEmbedder`; DI via `services.AddSharplightEmbeddingGenerator(o => { o.ModelPath = path; o.Devices = [...]; })` (registers the embedder with `AddTextEmbedder` and returns `EmbeddingGeneratorBuilder`). `EmbeddingGenerationOptions.Dimensions` cuts Matryoshka vectors (re-normalized); `AdditionalProperties["prompt_name"]` / `["input_type"]` select one of the model's prompts (e.g. Qwen3-Embedding's "query"), `["truncate"] = false` rejects over-long inputs. Usage reports input tokens. Text only: no `DataContent` image embeddings (no multimodal embedder is importable yet). There is no MEAI reranking abstraction; use `Sharplight.Embeddings.ITextReranker` (`services.AddTextReranker(...)`) directly or the server's `/v1/rerank`.
- Token usage `OutputTokenCount` includes the terminating end-of-generation token.

## Trade-offs: MEAI/Agent Framework hosting vs our own OpenAI/Anthropic server

| | MEAI + `Hosting.OpenAI` | Own hand-written server |
|---|---|---|
| Effort | Very low; protocol, SSE, Responses API, conversations come from the package | We own every wire detail |
| Ecosystem | Any MEAI middleware (function invocation, caching, OTel, rate limits), agents, workflows, A2A/AG-UI | None |
| Wire fidelity | Follows OpenAI spec as implemented by the package; observed quirks: `finish_reason: "stop"` on every streamed delta, request fields such as `max_tokens`/sampling are not necessarily forwarded to the `IChatClient` (agent-level options win) | Full control: logprobs, `n`, tool-choice, `stop`, usage chunks, model listing |
| Anthropic API | Not provided | Possible |
| Batching/serving features | Everything goes through the `IChatClient` text interface; slot / session management, context reuse, per-request scheduling and metrics are invisible to it | Direct access to the engine |
| Dependencies / stability | Pulls `OpenAI`, `System.ClientModel`, OpenTelemetry, ML.Tokenizers; `Hosting` is preview and `Hosting.OpenAI` is alpha (weekly releases, API may break) | Only ASP.NET |
| AOT/trim | Reflection-heavy (JSON, DI) | Can be source-generated |

Recommendation: keep the MEAI adapter as the integration layer (it is the stable, high-value part: `IChatClient` is what Semantic Kernel, Agent Framework and most .NET apps consume) and use the Agent Framework hosting package for quick OpenAI-compatible exposure and as the demo. For a production serving endpoint (Anthropic API, full OpenAI parameter fidelity, direct engine control) a dedicated server on the serving layer remains the better fit; it can still share the template/tool-call/output-parsing code in this library.
