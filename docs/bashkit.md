# Sharplight.Bashkit: a sandboxed bash for agents

`Sharplight.Bashkit` gives a model a shell it cannot hurt anything with. It is the C# binding of
[bashkit](https://bashkit.sh/) ([everruns/bashkit](https://github.com/everruns/bashkit), MIT): a bash interpreter that runs inside
your process, with about 230 commands reimplemented in Rust (coreutils, grep, sed, awk, jq, find, tar, ...), an in-memory virtual
filesystem and resource limits. A script starts no host process, sees no host file and has no network.

The package has the managed binding, a `bash` tool for Microsoft.Extensions.AI, and bashkit's native library (0.23.0) for
win-x64, linux-x64, linux-arm64 (glibc 2.35 or newer), osx-x64 and osx-arm64. It does not depend on the Sharplight engine: it works
with any `IChatClient`. NativeAOT compatible.

```csharp
using Sharplight.Bashkit;

var options = new BashkitShellOptions { Limits = new BashkitLimits { Timeout = TimeSpan.FromSeconds(30) } };
options.Files["/home/user/sales.csv"] = "region,amount\nnorth,120\neast,210\n";
using var shell = BashkitShell.Create(options);

var run = await shell.ExecuteAsync("sort -t, -k2 -n -r sales.csv | head -1");
Console.WriteLine($"{run.ExitCode}: {run.StdoutText}");          // 0: east,210

// As a tool of a chat client (one shell per conversation):
var chatOptions = new ChatOptions { Tools = [new BashTool(shell).AsAIFunction()] };
```

`samples/Sharplight.BashAgent` runs a local model with this tool.

## The shell

- `BashkitShell.Create(options)` creates one shell. Files, variables, functions, aliases and the working directory persist between
  runs. Calls on one shell run one after the other; separate shells run in parallel. Dispose it when the conversation ends.
- `ExecuteAsync(script, cancellationToken)` returns a `BashkitExecution`: `ExitCode`, `Stdout` (exact bytes) / `StdoutText`,
  `Stderr`, `StdoutTruncated` / `StderrTruncated`, and `FinalEnvironment` when `CaptureFinalEnvironment` is set. A nonzero exit code
  is a result, not an exception. `set` options (`set -e`), traps and `$?` end with each run (bashkit's behaviour).
- `ExecuteStreamingAsync(script, output, captureLimit)` hands every stdout / stderr chunk to a callback while the script runs.
- Files: `WriteFile` (bytes or text), `ReadFile` (array or `IBufferWriter<byte>`), `CreateDirectory`, `Remove`; host directories with
  `Mount` / `Unmount`.
- A `BashkitException` (with a `BashkitStatus`) means bashkit refused or stopped something: an invalid configuration, a resource
  limit, a missing file.
- Cancelling the token (or `Cancel()`) stops a script at its next command boundary. A long builtin such as `sleep 60` runs to its
  end, so set `Limits.Timeout` as the hard stop. The shell stays usable after both.

## Options

| `BashkitShellOptions` | bashkit config | |
| --- | --- | --- |
| `Profile` | `profile` | `Standard` (default; 10,000 commands per run), `Hardened` (2,500), `Interactive` (no command count) |
| `WorkingDirectory` | `cwd` | default `/home/user` |
| `Environment` | `env` | environment variables |
| `Files` | `files` | text files the filesystem starts with |
| `Limits.Timeout` / `ParserTimeout` / `MaxCommands` / `MaxInputBytes` / `MaxOutputBytes` | `limits.*` | overrides of the profile |
| `UserName`, `HostName` | `username`, `hostname` | what `whoami` / `hostname` print |
| `ReadOnlyFileSystem` | `readonly_filesystem` | scripts cannot change files |
| `CaptureFinalEnvironment` | `capture_final_env` | fills `BashkitExecution.FinalEnvironment` |
| `Mounts`, `AllowedMountPaths` | `mounts`, `allowed_mount_paths` | host directories inside the sandbox, read-only unless `writable`; only under an allowed path |
| `Python`, `TypeScript` | `python`, `typescript` | bashkit's embedded interpreters (a Python subset, not CPython) |
| `RenewSession` | | session renewal, below (default on) |

`MaxOutputBytes` cuts what a run prints, and also what a pipe or some builtins (`ls`) carry inside the script.

## Session limits and renewal

A bashkit instance stops after **1,000 runs** or **100,000 commands** ("session exec() call limit exceeded"); the C ABI has no
setting for it. `BashkitShell` therefore replaces its instance before a run could hit either limit and carries the state over, so a
long conversation keeps one shell:

- before the 1,000th run, and
- when the commands of the runs so far, each counted as the most one run may execute (`Limits.MaxCommands`, else the profile's
  10,000 or 2,500), leave less than one more run of the 100,000. bashkit does not report what a run really used, so this is a worst
  case: the standard profile renews about every 9 runs, `MaxCommands = 500` about every 190. With the `Interactive` profile and no
  `MaxCommands` every run but the first renews. Set `Limits.MaxCommands` to what your scripts need to renew less often.

A renewal keeps the files, directories, symbolic links and permission bits; the working directory; variables with their attributes
(arrays, integers, read-only, exported), functions, aliases, `shopt` options, the umask and the positional parameters; and the host
mounts. It does not keep file modification times, `OLDPWD`, or state inside the embedded python / typescript interpreters. It takes
a few extra runs (one to read the state, a few to restore it) and copies only files that differ from a fresh shell. While it
renews, the shell writes its state into a file `/.bashkit-session-*` of the sandbox for a moment, so the filesystem needs room for it.
`BashkitShell.SessionRenewals` counts them.

`RenewSession = false` turns it off: the run after a limit then fails with a `BashkitException`
(`BashkitStatus.ExecutionError`), and the application decides what to do.

## The native library

`BashkitLibrary.Path` (set before the first shell) names the library file; without it the `BASHKIT_LIBRARY` environment variable,
then `runtimes/<rid>/native/` next to the application (where the package and project references put it), then the platform's
search. `BashkitLibrary.Version` and `CapabilitiesJson` report what was loaded. Platforms without a prebuilt library (win-arm64,
musl, Android, iOS) need one built from bashkit's sources (`./scripts/build-c-api.sh --release`).

In this repository the library is not committed: building `src/Sharplight.Bashkit` downloads the archive of the build machine from
bashkit's release, `dotnet pack` all five, each checked against the SHA-256 pinned in the project file
(`-p:BashkitFetch=false` builds without downloading). An application that references the project (rather than the package) gets the
build machine's library, because `dotnet publish -r <rid>` does not pass its RID to referenced projects: to publish for another
platform, add `-p:BashkitRuntimeIdentifier=<rid>` (global properties do reach referenced projects; several RIDs separated by `%3B`),
which puts that platform's library under `runtimes/<rid>/native/` as well. bashkit's license texts are in the package under `licenses/bashkit/` and are copied to
`licenses/bashkit/` of an application's build and publish output, next to the library (`SharplightCopyBashkitLicenses=false` leaves
them out when you ship the texts another way).

## What the sandbox does not do

The C ABI v1 of bashkit 0.23 has no network allowlist (`curl` answers "network access not configured"), no custom commands, no
snapshots and no custom filesystem provider; `git` is not configured. Details and measurements: [notes/bashkit.md](notes/bashkit.md).
