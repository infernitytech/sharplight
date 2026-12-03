# Sharplight code style

These rules apply to all C# code in the repository (libraries, samples, tests). Enforcement:

- `.editorconfig` + `Directory.Build.props` make the mechanical rules **build errors**: braces (IDE0011), explicit
  accessibility (IDE0040), file-scoped namespaces (IDE0161), unused usings/members/parameters (IDE0005/0051/0052/0060,
  CS0169, CS9113), and XML docs on every public member of the libraries (CS1591, CS1573).
- `python3 tools/check-one-type-per-file.py` checks the one-type-per-file rule and `python3 tools/check-single-line-scopes.py`
  the no-single-line-scopes rule (run both before committing; CI runs them too).
- `dotnet format style Sharplight.slnx` fixes most mechanical violations automatically.
- Everything else is checked in review.

## Files and types

- One type per file: every `class`, `struct`, `record`, `interface`, `enum` and `delegate` lives in its own file named after
  the type (`GgufImporter.cs`). Generic arity goes into the name only when two types differ by arity (`Foo.cs`, `Foo`1.cs`).
- The only exceptions: extension members may live in the same file as the type they extend, and newer language features
  that define a closed set of related types together (C# unions and their cases) may share one file.
- Nested types are allowed when they are an implementation detail of the outer type and are small; anything that is
  used outside the outer type, or is larger than a few lines, becomes a top-level type in its own file.
- Folder structure mirrors namespaces inside each project.
- File-scoped namespaces.

## Extensions

Use C# 14 extension blocks, not the old `static` method style:

```csharp
public static class TensorExtensions
{
    extension(ITensor tensor)
    {
        /// <summary>Number of elements.</summary>
        public long ElementCount => tensor.Shape.Elements;

        public ITensor Reshape(params long[] shape) => ...;
    }
}
```

## Control flow

- Always use braces for the bodies of `if`, `else`, `for`, `foreach`, `while`, `do`, `using` and `lock`, even for one
  statement. Brace-less bodies break silently during merges.
- No single-line scopes: a braced block never sits on one line (`if (x) { return; }`, `void Dispose() { }`,
  `x => { a(); b(); }` are not allowed). The opening and closing braces go on their own lines. Not blocks, and fine on one line:
  object and collection initializers, auto-property accessor lists (`{ get; set; }`) and an empty no-op lambda (`_ => { }`).
- Prefer early returns over deep nesting; keep methods short and focused.

## Visibility and API surface

- Every type and member has an explicit accessibility modifier.
- Make everything `internal` (or `private`) unless it is intentionally part of the public API. Tests use
  `InternalsVisibleTo` rather than widening visibility.
- `sealed` by default for classes that are not designed for inheritance.
- Every public type and member has XML documentation (`<summary>`, plus `<param>`, `<returns>`, `<exception>` where
  they add information). Documentation states contracts (units, shapes, ownership, thread safety), not the obvious.

## Public API conventions

- Follow the .NET Framework Design Guidelines (Microsoft naming, `Async` suffix plus `CancellationToken` on async
  methods, `TryX` patterns, options classes, no `Get`-prefixed properties, collections exposed as read-only interfaces,
  exceptions instead of error codes).
- Buffers on task results and requests are read-only (#364): `ReadOnlyMemory<T>` for the large ones (audio samples, embedding
  vectors, logits, label maps, mesh data, explicit noise; constructors and `init` accessors take arrays without copying, so keep them
  unchanged), `IReadOnlyList<T>` for small ones (forecast steps, token counts). An optional buffer is empty when absent, not
  `null` (no `ReadOnlyMemory<T>?`: a `null` array converts to an empty, non-null value). Methods that compute a new array the caller
  owns (`DepthMap.ToGrayscale`, `SemanticSegmentationResult.Mask`, `Mesh3D.ComputeNormals`) return arrays. Inside the engine,
  `ReadOnlyMemory<T>.AsArray()` (internal) gets the backing array back without a copy.
- Cancellation: public members take `CancellationToken cancellationToken = default` as their last parameter (interface
  members and their implementations alike). Internal plumbing that must always forward its caller's token may keep it
  required (`BackgroundCompute`). Options carry a token only for a lifetime-scoped cancellation that later calls check
  too (`CompileOptions.CancellationToken`: abandon the model, honored by every recompilation; a model's lifetime token
  is the token of `TaskModel.Load`), never for a single call.
- No static registries or global mutable state for wiring. Composition goes through Microsoft.Extensions.DependencyInjection:
  each library ships `IServiceCollection` extensions (`services.AddSharplight()`, `.AddVulkanProvider()`, `.AddGgufImporter()`, ...)
  in an extension block, and consumers resolve services from the container (docs/api-overview.md "Registration"). The extension
  classes live in a `DependencyInjection/` folder of the project, in the `Microsoft.Extensions.DependencyInjection` namespace (the
  Microsoft convention, and the one exception to "folders mirror namespaces"), are idempotent (`TryAdd*`), and are named
  `<Area>ServiceCollectionExtensions`. Options use `Microsoft.Extensions.Options`: options classes have settable properties so they
  bind from configuration; per-request options stay immutable records.
  Concretely: a type handed to one call (compile, load, request, encode) is a `sealed record` with `init` properties and read-only
  collections, copied with `with`; a type configured once through `configure` / `IOptions<T>` is a `sealed class` with `set`
  properties (never a record with setters, never init-only). An `Add*` that has an options type takes `Action<TOptions>? configure = null`.
  `Add*` names are unique across all packages, since they share the `Microsoft.Extensions.DependencyInjection` namespace.
  Exceptions, decided in #362: the type-system tables `OpRegistry` (op schemas) and `DataType` (element formats) stay static.
  They are append-only and identity-checked (registering a different schema / layout under a taken name throws), their entries
  are interned values that graphs, `.slm` packages and op attributes name as plain strings and that code outside any
  container (graph builders, the package reader, kernels) must resolve, and registering once at type initialization
  (`static readonly` fields) is the only intended use. Built-in lookup tables of an assembly (the importers' architecture
  mappings, `GgufArchitectureMappings` / `HfArchitectureMappings`) are internal, immutable (`FrozenDictionary`) and have
  no `Register`; a new model format plugs in as an `IModelImporter` through `services.AddModelImporter<T>()`.
- Process-wide settable properties (`static { get; set; }`) for behaviour are not allowed: per-compilation choices go into
  the options of the call (`CompileOptions`, e.g. `CompileOptions.MatMulKernels` for the GPU matmul kernel overrides) and
  process-wide experiment switches are read-only environment switches (`DiagnosticSwitches`). Public static collections
  are read-only (`IReadOnlyList<T>`, `FrozenSet<T>`, `FrozenDictionary<TKey, TValue>`), never arrays or mutable sets.
- File formats Sharplight defines (package metadata, configs, profiles, manifests, reports) are JSON
  (`System.Text.Json`, source-generated contexts); no YAML, TOML, INI or ad-hoc text formats.

## Readability

- No dead code: unused types, members, parameters, commented-out code and stale experiment switches are removed.
  Diagnostic environment switches that are still useful are documented in one place per project.
- No duplication: shared logic is factored into one helper.
- Names say what things are; avoid abbreviations except established domain ones (KV, GEMM, RoPE, ...).
- One statement per line; no dense multi-assignment lines. Long expressions are split with named locals.
- Comments explain *why*, not *what*.

## Performance

- In `Sharplight.Cpu`, every method or local function with a loop carries `[MethodImpl(MethodImplOptions.AggressiveOptimization)]`
  (methods marked `AggressiveInlining` excepted), so kernels run optimized from their first call regardless of the application's
  tiering settings (see the conventions in api-overview.md). Lambdas with loops are not used there: pass a method group instead.

## Samples

Samples are documentation. They must read like production code:

- `Program.cs` contains only top-level orchestration; option parsing lives in an options type, distinct steps in small
  well-named methods or classes.
- Command-line parsing uses `System.CommandLine` (or one small, typed options parser shared by the samples), with help
  text for every option.
- No magic numbers or ad-hoc string slicing; errors are reported with clear messages and exit codes.
