using System.Diagnostics;
using System.Text;

namespace Sharplight.Bashkit;

/// <summary>Exercises the binding end to end against the real libbashkit and prints one line per check.</summary>
internal static class SelfCheck
{
    private static int s_failed;

    public static async Task<int> RunAsync()
    {
        Console.WriteLine($"bashkit {BashkitShell.LibraryVersion} (C ABI v1), {Environment.OSVersion}, .NET {Environment.Version}");
        Console.WriteLine($"capabilities: {BashkitShell.CapabilitiesJson}");

        using (var shell = BashkitShell.Create())
        {
            var r = await shell.ExecuteAsync("echo hello | tr a-z A-Z; pwd; whoami");
            Check("execute + pipe", r.ExitCode == 0 && r.StdoutText.StartsWith("HELLO\n", StringComparison.Ordinal), r.StdoutText);

            await shell.ExecuteAsync("export GREETING=hi; mkdir -p /work && cd /work");
            r = await shell.ExecuteAsync("echo \"$GREETING $(pwd)\"");
            Check("state persists between runs (env, cwd)", r.StdoutText == "hi /work\n", r.StdoutText);

            r = await shell.ExecuteAsync("echo oops >&2; exit 7");
            Check("nonzero exit is a result, not an error", r.ExitCode == 7 && r.Stderr == "oops\n", $"exit {r.ExitCode}, stderr {r.Stderr}");

            byte[] binary = [0, 1, 2, 255, 10, 0];
            shell.WriteFile("/work/blob.bin", binary);
            r = await shell.ExecuteAsync("wc -c < /work/blob.bin; printf 'a,b\\n1,2\\n' > /work/t.csv");
            byte[] back = shell.ReadFile("/work/t.csv");
            Check("VFS bytes in and out", r.StdoutText.Trim() == "6" && Encoding.UTF8.GetString(back) == "a,b\n1,2\n" && shell.ReadFile("/work/blob.bin").AsSpan().SequenceEqual(binary),
                $"wc {r.StdoutText.Trim()}, csv {Encoding.UTF8.GetString(back).ReplaceLineEndings("|")}");

            r = await shell.ExecuteAsync("echo '{\"items\":[{\"n\":2},{\"n\":5}]}' | jq '[.items[].n] | add'; printf '3\\n4\\n' | awk '{s+=$1} END {print s}'");
            Check("jq + awk builtins", r.StdoutText == "7\n7\n", r.StdoutText);

            string marker = Path.Combine(Path.GetTempPath(), $"bashkit-escape-{Environment.ProcessId}");
            r = await shell.ExecuteAsync($"echo pwned > {marker}; cat /etc/passwd 2>&1 | head -1; ls / | tr '\\n' ' '");
            Check("host filesystem untouched", !File.Exists(marker), $"/etc/passwd: {r.StdoutText.ReplaceLineEndings(" ")}");

            r = await shell.ExecuteAsync("curl -s https://example.com; echo \"exit=$?\"");
            Check("network denied by default", !r.StdoutText.Contains("Example Domain", StringComparison.Ordinal), (r.StdoutText + r.Stderr).Trim().ReplaceLineEndings(" "));

            var chunks = new List<string>();
            r = await shell.ExecuteStreamingAsync("for i in 1 2 3; do echo line$i; done; echo err >&2", (stream, chunk) => chunks.Add($"{stream}:{Encoding.UTF8.GetString(chunk).Trim()}"), captureLimit: 1024);
            Check("streaming output", chunks.Count >= 2 && r.StdoutText == "line1\nline2\nline3\n", string.Join(", ", chunks));

            r = await shell.ExecuteStreamingAsync("echo a; echo b", (_, _) => throw new InvalidOperationException("host callback failed"), captureLimit: 0)
                .ContinueWith(t => t.IsFaulted ? null! : t.Result, TaskScheduler.Default);
            Check("callback exception fails the run without crossing into Rust", r is null, "");

            using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(300));
            var watch = Stopwatch.StartNew();
            bool cancelled = false;
            try
            {
                // bashkit_cancel stops at the next command boundary only: a single `sleep 10` would run to its end (limits.timeout_ms
                // does interrupt it, see the hardened shell below).
                await shell.ExecuteAsync("for i in $(seq 1 100); do sleep 0.1; done; echo late", cts.Token);
            }
            catch (OperationCanceledException)
            {
                cancelled = true;
            }

            Check("cancellation", cancelled && watch.Elapsed < TimeSpan.FromSeconds(5), $"{watch.ElapsedMilliseconds} ms");
            r = await shell.ExecuteAsync("echo after-cancel");
            Check("shell usable after cancellation", r.StdoutText == "after-cancel\n", r.StdoutText);
        }

        const string limitedConfig = """
            {"schema_version":1,"profile":"hardened","cwd":"/data","env":{"MODE":"ci"},"files":{"/data/in.txt":"x\ny\n"},
             "limits":{"max_commands":50,"timeout_ms":2000,"max_output_bytes":4096}}
            """;
        using (var limited = BashkitShell.Create(limitedConfig))
        {
            var r = await limited.ExecuteAsync("echo $MODE $(pwd) $(wc -l < in.txt)");
            Check("JSON config (profile, cwd, env, files)", r.StdoutText == "ci /data 2\n", r.StdoutText);
            string outcome = await OutcomeAsync(limited, "for i in $(seq 1 1000); do true; done; echo done");
            Check("command limit stops a runaway loop", outcome.Contains("command count", StringComparison.Ordinal), outcome);
            var watch = Stopwatch.StartNew();
            outcome = await OutcomeAsync(limited, "sleep 10; echo late");
            Check("limits.timeout_ms interrupts a long builtin", watch.Elapsed < TimeSpan.FromSeconds(5) && !outcome.Contains("late", StringComparison.Ordinal),
                $"{watch.ElapsedMilliseconds} ms, {outcome}");
            outcome = await OutcomeAsync(limited, "echo ok");
            Check("shell usable after a timeout", outcome.Contains("stdout 'ok'", StringComparison.Ordinal), outcome);
            try
            {
                r = await limited.ExecuteAsync("yes | head -c 100000");
                outcome = $"exit {r.ExitCode}, {r.Stdout.Length} stdout bytes, truncated={r.StdoutTruncated}";
                Check("output limit", r.Stdout.Length <= 4096, outcome);
            }
            catch (BashkitException e)
            {
                Check("output limit", true, e.Message);
            }
        }

        try
        {
            BashkitShell.Create("{\"schema_version\":1,\"no_such_field\":true}").Dispose();
            Check("invalid config rejected", false, "accepted");
        }
        catch (BashkitException e)
        {
            Check("invalid config rejected", e.Status == BashkitStatus.InvalidConfig, e.Message);
        }

        using (var session = BashkitShell.Create())
        {
            string outcome = "no limit hit";
            for (int i = 0; i < 1002; i++)
            {
                try
                {
                    await session.ExecuteAsync("true");
                }
                catch (BashkitException e)
                {
                    outcome = $"call {i + 1}: {e.Message}";
                    break;
                }
            }

            Check("session exec() limit (1,000 runs per shell, fixed in C ABI v1)", outcome.StartsWith("call 1001:", StringComparison.Ordinal), outcome);
        }

        await MeasureAsync();
        Console.WriteLine(s_failed == 0 ? "all checks passed" : $"{s_failed} check(s) failed");
        return s_failed == 0 ? 0 : 1;
    }

    private static async Task MeasureAsync()
    {
        var watch = Stopwatch.StartNew();
        using (BashkitShell.Create())
        {
        }

        double createMs = watch.Elapsed.TotalMilliseconds;
        using var shell = BashkitShell.Create();
        await shell.ExecuteAsync("echo warm");
        // A session takes at most 1,000 exec() calls (bashkit SessionLimits; not configurable through C ABI v1).
        const int runs = 900;
        watch.Restart();
        for (int i = 0; i < runs; i++)
        {
            await shell.ExecuteAsync("echo $((1 + 2)) | wc -c");
        }

        double perRunUs = watch.Elapsed.TotalMilliseconds * 1000 / runs;
        const int shells = 16;
        watch.Restart();
        var tasks = Enumerable.Range(0, shells).Select(async i =>
        {
            using var s = BashkitShell.Create();
            for (int j = 0; j < 100; j++)
            {
                await s.ExecuteAsync($"echo {i}-{j} | sed 's/-/:/'");
            }
        });
        await Task.WhenAll(tasks);
        double parallelMs = watch.Elapsed.TotalMilliseconds;
        Console.WriteLine($"timing: create {createMs:F2} ms (first, incl. library load), run 'echo | wc' {perRunUs:F0} us each ({runs} runs), " +
                          $"{shells} shells x 100 runs in parallel {parallelMs:F0} ms");
    }

    private static async Task<string> OutcomeAsync(BashkitShell shell, string script)
    {
        try
        {
            var r = await shell.ExecuteAsync(script);
            return $"exit {r.ExitCode} stdout '{r.StdoutText.Trim()}' stderr '{r.Stderr.Trim()}'";
        }
        catch (BashkitException e)
        {
            return e.Message;
        }
    }

    private static void Check(string name, bool ok, string detail)
    {
        if (!ok)
        {
            s_failed++;
        }

        Console.WriteLine($"{(ok ? "PASS" : "FAIL")} {name}{(detail.Length > 0 ? $"  [{detail.Trim()}]" : "")}");
    }
}
