# bashkit from C# (#2167): feasibility for agent tools

[bashkit](https://bashkit.sh/) ([github.com/everruns/bashkit](https://github.com/everruns/bashkit), MIT, Rust) is an in-process,
sandboxed bash interpreter for AI agents: about 230 commands reimplemented in Rust (coreutils, grep, sed, awk, jq, find, tar, ...),
an in-memory virtual filesystem, resource limits, no OS processes, no network unless allowed. It ships Rust, Python (PyO3) and
TypeScript (NAPI) packages, and — what matters here — a **stable C ABI** (`crates/bashkit-capi`, `include/bashkit.h`) with
prebuilt release archives.

**Verdict: feasible, and cheap.** A C# binding is a thin P/Invoke layer over the C ABI; no Rust toolchain is needed. The spike in
`samples/Sharplight.Bashkit` (≈ 450 lines) binds the whole v1 surface except the runtime-function callbacks, passes 17 checks
against the real library and runs a local Qwen3-4B as an agent with a sandboxed `bash` tool through Microsoft.Extensions.AI.
The limits are in what the C ABI v1 exposes (below), not in .NET.

Checked on 2026-12-08 against bashkit v0.23.0 (release of 2026-12-05) on fedora-ws (linux-x64, .NET 11).

## The C ABI

- Opaque handles (`Bashkit*`, result, buffer, error) with matching free functions; byte views `{ptr, len}`; status codes; no Rust
  panic crosses the ABI. `bashkit_abi_version()` = 1; v1 promises no incompatible changes (new functions may be added).
- Construction: `bashkit_create_default` or `bashkit_create_json` with a closed v1 JSON config: `profile` (`hardened` / `standard` /
  `interactive`), `cwd`, `env`, `files`, `limits` (`timeout_ms`, `parser_timeout_ms`, `max_commands`, `max_input_bytes`,
  `max_output_bytes`), `username`, `hostname`, `readonly_filesystem`, `capture_final_env`, `mounts` + `allowed_mount_paths` (host
  directories, read-only or writable), `python` / `typescript` (+ `external_functions` for host callbacks). Unknown fields are rejected.
- Execution: `bashkit_execute` (blocking, buffered) and `bashkit_execute_streaming` (byte callback per stdout / stderr chunk on the
  calling thread); `bashkit_cancel` / `bashkit_clear_cancel` from any thread. A nonzero shell exit is a normal result.
- VFS: `bashkit_write_file` / `read_file` (binary safe), `mkdir`, `remove`, `mount` / `unmount`.
- Calls on one instance serialize; separate instances run in parallel. The caller must not free a handle during a call.

Release archives (`bashkit-capi-<target>.tar.gz|zip` + `.sha256`, ≈ 10 MB compressed; `libbashkit.so` is 26 MB): linux-x64,
linux-arm64 (glibc ≥ 2.35, depends only on libc / libm / libgcc_s), osx-x64, osx-arm64, win-x64. **Missing: win-arm64, linux-musl,
Android, iOS** — those need a source build (`./scripts/build-c-api.sh --release`, pinned Rust toolchain; fedora-blackwell has
cargo). Third-party licenses in the archive: MIT, Apache-2.0, Lucent.

## How the binding maps it

| C ABI | C# (spike) |
|---|---|
| functions | `[LibraryImport]` source-generated stubs (`Interop/BashkitNative.cs`) — NativeAOT-compatible, no runtime marshalling |
| `BashkitBytes` | blittable struct of `byte*` + `nuint`, passed and returned by value |
| `Bashkit*` lifetime | `SafeHandle` (`BashkitHandle`); every call holds a ref (`HandleLease`), so `Dispose` never races a running call — the C ABI leaves that to the caller |
| blocking execute | `ExecuteAsync` runs it on a pool thread; the `CancellationToken` calls `bashkit_cancel` |
| streaming callback | `delegate* unmanaged[Cdecl]` + `[UnmanagedCallersOnly]` with a `GCHandle` context; host exceptions become a nonzero return (never unwind into Rust) |
| library lookup | `NativeLibrary.SetDllImportResolver`: `BASHKIT_LIBRARY`, then `native/<rid>/` next to the app, then the OS search |
| agent tool | `BashTool.AsAIFunction()` (`AIFunctionFactory.Create`), one shell per conversation |

A product package would ship the libraries as `runtimes/<rid>/native/` in a NuGet package (as `Sharplight.Native` does), downloaded
from the release archives and checked against pinned SHA-256s (what `fetch-native.sh` does).

## Measured (spike, linux-x64, Ryzen 9 7950X)

- Create a shell 0.3 ms; a run of `echo $((1 + 2)) | wc -c` 23 µs (900 runs, one shell); 16 shells × 100 runs in parallel 20 ms.
- Whole self-check process 61 MB peak RSS. A run of the C example with python + typescript enabled: 11 ms wall.
- Agent: Qwen3-4B Q4_K_M on an RTX 4090 through `AddSharplightChatClient().UseFunctionInvocation()` answered "east, 225" from a CSV
  in the VFS after two tool calls (`head -n 1`, `tail | awk`). Without the hint "look at the file first" it guessed the columns
  wrong — a model-quality matter, not the binding's.

## Sandbox behaviour (verified)

- Host filesystem untouched: writing to a host temp path lands in the VFS; `/etc/passwd` is a virtual one (`sandbox:x:1000:...`).
- Network off: `curl` fails with "network access not configured" (the C ABI v1 has no network allowlist at all).
- Limits: `max_commands` stops a loop ("maximum command count exceeded (50)"); `timeout_ms` interrupts a running `sleep`; output
  beyond `max_output_bytes` is truncated with the truncation flag set; the shell stays usable after a timeout or cancellation.
- Read-only mounts refuse writes ("realfs is mounted readonly"); mounts outside `allowed_mount_paths` are refused.
- `python3` (bashkit's embedded Monty interpreter — a sandboxed Python subset, not CPython) and TypeScript run in-process when
  enabled in the config.

## Gaps of C ABI v1 (what an agent product would hit)

1. **Session limits are fixed**: 1,000 `execute` calls and 100,000 commands per shell instance ("session exec() call limit exceeded";
   bashkit's `SessionLimits`), not settable through the JSON config. Long agent conversations must recreate the shell (copying the
   files over) or bashkit's C ABI needs a `session_limits` field.
2. **Cancellation only at command boundaries**: `bashkit_cancel` does not interrupt a long builtin (`sleep 10` ran 10 s); set
   `limits.timeout_ms` per shell as the hard stop.
3. **No custom filesystem provider**: the VFS cannot be backed by our own storage (e.g. the server's conversation VFS, #2235 / #2253).
   Options: copy files in / out around each run (`write_file` / `read_file`), or mount a host directory (`mounts`).
4. **No snapshots** through the C ABI (the Rust / Python APIs have them): shell state (env, cwd, functions) cannot move between
   server nodes or survive a restart; only files can, by copying.
5. **No network allowlist** (curl / http builtins are off), **no git configuration** (`git` answers "not configured"), **no custom
   builtins** (host commands) — only `external_functions` callable from the embedded python / typescript.
6. Blocking API: one thread per running script (fine: runs are short and limited).
7. The ABI is labelled "experimental" upstream, even though it is versioned and promises v1 compatibility.

Items 1-5 are upstream feature requests (bashkit's Rust API already has most of them) or a source build of our own adapter crate
over the Rust API — the latter means owning Rust in our build, which the C ABI otherwise avoids.

## Where it would fit

- **Sharplight Server chat / agents**: a built-in `bash` tool (no egress, per-conversation shell, files synced with the conversation
  VFS so tool outputs become downloadable files) — a safe "code interpreter" without containers.
- **Open engine**: a `Sharplight.Bashkit` package (binding + `AIFunction`) next to `Sharplight.Extensions.AI`, usable by Studio and by
  anyone building agents on Sharplight.
