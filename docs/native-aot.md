# NativeAOT and trimming

Every library under `src/` is trimming and NativeAOT compatible (`IsAotCompatible`, set for all non-executable projects in
`Directory.Build.props`), including `Sharplight.AspNetCore` since #628. An application can publish with `PublishAot=true`
and host models over the OpenAI and Anthropic endpoints without reflection-based JSON or runtime code generation.

## The check

`tools/aot-check` is an executable that references every project under `src/` and roots each assembly
(`TrimmerRootAssembly`), so ILC's whole-program analysis covers all of their code, not only what the app calls.

```bash
tools/aot-check/run.sh                          # publish, fail on any IL2xxx / IL3xxx warning, HTTP smoke test without models
tools/aot-check/run.sh model.gguf [cpu|cuda:0]  # also load a chat model and query it through the server
CPP_LINKER=gcc tools/aot-check/run.sh           # hosts without clang (NativeAOT links with clang by default)
```

The executable starts `Sharplight.AspNetCore` on Kestrel (`WebApplication.CreateSlimBuilder`, `AddSharplight`,
`AddCudaProvider`, `AddSharplightHosting`, `AddSharplightServer`) and checks `/health`, `/health/ready`, `/v1/models`,
`/admin/status` and an invalid request. With a model it also posts chat completions (with logprobs, and streamed),
completions with logprobs and an Anthropic message. CI (`ci.yml`, step "NativeAOT check") runs it without a model.

## Rules for library code

The per-library analyzers (IL2026 / IL3050 and friends) report most problems at build time; keep the build free of them.

- JSON: no `JsonSerializer` calls with `JsonSerializerOptions` alone. Use a source-generated `JsonSerializerContext`
  (`ModelDescriptionJsonContext`, `ComponentConfigJsonContext`, ...) and pass its `JsonTypeInfo`, or write JSON with
  `JsonNode` / `Utf8JsonWriter`. Component configuration values in architecture adapters go through
  `ComponentConfig.Element(...)` (Core) or the project's own context.
- `JsonArray.Add(x)` with an argument whose static type is not `JsonNode` (a `JsonObject`, a string, a number) binds to
  the generic `Add<T>`, which needs reflection: cast the argument, `array.Add((JsonNode)new JsonObject { ... })`.
- Anonymous types are not serializable under AOT: build a `JsonObject` instead.
- Arrays of a runtime element type: `Array.CreateInstanceFromArrayType(typeof(T[]), n)` when the array type is a type
  argument, or a `switch` over the known element types; not `Array.CreateInstance(Type, ...)`.
- ASP.NET Core endpoints are `RequestDelegate` lambdas (`routes.MapPost(path, http => ...)`) that read the body with
  `HttpJson.ReadBodyAsync` and write `JsonNode`s, so no request delegate generator is needed. Don't map `Delegate` handlers
  with parameter binding.
