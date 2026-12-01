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

## The `sharplight` CLI

`samples/Sharplight.Cli` publishes with NativeAOT on request (the default publish stays JIT):

```bash
dotnet publish samples/Sharplight.Cli -c Release -r linux-x64 -p:PublishAot=true -o out   # no clang: -p:CppCompilerAndLinker=gcc
out/sharplight serve model.gguf
```

The executable is called `sharplight` (46 MB), next to the native libraries (Slang, the CUDA runtime compiler). The `.dbg` and
`.pdb` files are debug information and need not be shipped. `tools/aot-check/cli.sh [model.gguf [serve arguments]]` publishes it,
fails on any IL2xxx / IL3xxx warning and starts it; with a model it also runs `--trace` on the CPU, then `serve` with a plain and a
streamed chat completion. CI (step "NativeAOT CLI") runs it without a model.

**Instruction set.** ILC compiles for a fixed baseline, so kernels outside it are not used even when the CPU has them
(`--devices` shows the tier). The project sets `IlcInstructionSet=x86-64-v3` on linux-x64 and win-x64, which needs a CPU with
AVX2. Override it with `-p:IlcInstructionSet=x86-64-v4` (AVX-512), `native` (this host) or `x86-64-v2` (older CPUs). Other
applications that use the CPU provider under NativeAOT should set it too. Qwen3-0.6B Q8_0 on a Ryzen 9 9950X, `--cpu --threads 8
--bench 256`, range over 3 rounds on a host with other load:

| Build | prefill best tok/s | decode median tok/s |
| --- | --- | --- |
| JIT | 2475-2600 | 50-57 |
| AOT, ILC default | 514-519 | 37-40 |
| AOT, `OptimizationPreference=Speed` (ILC default set) | 512-521 | 37-41 |
| AOT, `x86-64-v3` (project default) | 1678-1741 | 51-64 |
| AOT, `x86-64-v4` | 2527-2735 | 51-62 |
| AOT, `native` | 2536-2649 | 51-53 |

## Rules for library code

The analyzers (IL2026 / IL3050 and friends) report most problems at build time; keep the build free of them. They also run on
the samples and tools: `Directory.Build.props` is read before a project sets `OutputType`, and the CLI depends on it (#631).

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
