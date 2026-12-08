using System.Buffers;
using System.Diagnostics;
using System.Text;

namespace Sharplight.Bashkit.Tests;

/// <summary>The binding end to end against the real libbashkit (the checks of the #2167 spike).</summary>
public class BashkitShellTests
{
    private static CancellationToken Token => TestContext.Current.CancellationToken;

    [Fact]
    public void LibraryReportsVersionAndCapabilities()
    {
        Assert.Matches(@"^\d+\.\d+\.\d+", BashkitLibrary.Version);
        Assert.Contains("\"abi\":1", BashkitLibrary.CapabilitiesJson, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ExecutesPipes()
    {
        using var shell = BashkitShell.Create();
        var r = await shell.ExecuteAsync("echo hello | tr a-z A-Z; pwd; whoami", Token);
        Assert.Equal(0, r.ExitCode);
        Assert.Equal("HELLO\n/home/user\nsandbox\n", r.StdoutText);
    }

    [Fact]
    public async Task StatePersistsBetweenRuns()
    {
        using var shell = BashkitShell.Create();
        await shell.ExecuteAsync("export GREETING=hi; mkdir -p /work && cd /work", Token);
        var r = await shell.ExecuteAsync("echo \"$GREETING $(pwd)\"", Token);
        Assert.Equal("hi /work\n", r.StdoutText);
    }

    [Fact]
    public async Task NonzeroExitIsAResult()
    {
        using var shell = BashkitShell.Create();
        var r = await shell.ExecuteAsync("echo oops >&2; exit 7", Token);
        Assert.Equal(7, r.ExitCode);
        Assert.Equal("oops\n", r.Stderr);
        Assert.Null(r.FinalEnvironment);
    }

    [Fact]
    public async Task FilesGoInAndOutAsBytes()
    {
        using var shell = BashkitShell.Create();
        byte[] binary = [0, 1, 2, 255, 10, 0];
        shell.CreateDirectory("/work/sub");
        shell.WriteFile("/work/blob.bin", binary);
        shell.WriteFile("/work/sub/note.txt", "grüß");
        var r = await shell.ExecuteAsync("wc -c < /work/blob.bin; printf 'a,b\\n1,2\\n' > /work/t.csv; cat /work/sub/note.txt", Token);
        Assert.Equal("6\ngrüß", r.StdoutText);
        Assert.Equal("a,b\n1,2\n", Encoding.UTF8.GetString(shell.ReadFile("/work/t.csv")));
        var writer = new ArrayBufferWriter<byte>();
        shell.ReadFile("/work/blob.bin", writer);
        Assert.Equal(binary, writer.WrittenSpan);

        shell.Remove("/work/t.csv");
        var missing = Assert.Throws<BashkitException>(() => shell.ReadFile("/work/t.csv"));
        Assert.Equal(BashkitStatus.IoError, missing.Status);
        shell.Remove("/work", recursive: true);
        Assert.Equal("gone\n", (await shell.ExecuteAsync("[ -e /work ] || echo gone", Token)).StdoutText);
    }

    [Fact]
    public async Task JqAndAwkAreBuiltIn()
    {
        using var shell = BashkitShell.Create();
        var r = await shell.ExecuteAsync(
            "echo '{\"items\":[{\"n\":2},{\"n\":5}]}' | jq '[.items[].n] | add'; printf '3\\n4\\n' | awk '{s+=$1} END {print s}'", Token);
        Assert.Equal("7\n7\n", r.StdoutText);
    }

    [Fact]
    public async Task HostFilesystemIsUntouched()
    {
        using var shell = BashkitShell.Create();
        string marker = Path.Combine(Path.GetTempPath(), $"bashkit-escape-{Guid.NewGuid():N}");
        var r = await shell.ExecuteAsync($"mkdir -p '{Path.GetTempPath()}'; echo pwned > '{marker}'; cat /etc/passwd | head -1", Token);
        Assert.False(File.Exists(marker));
        Assert.StartsWith("sandbox:", r.StdoutText, StringComparison.Ordinal);
    }

    [Fact]
    public async Task NetworkIsDenied()
    {
        using var shell = BashkitShell.Create();
        var r = await shell.ExecuteAsync("curl -s https://example.com; echo \"exit=$?\"", Token);
        Assert.DoesNotContain("Example Domain", r.StdoutText, StringComparison.Ordinal);
        Assert.DoesNotContain("exit=0", r.StdoutText, StringComparison.Ordinal);
    }

    [Fact]
    public async Task StreamsOutput()
    {
        using var shell = BashkitShell.Create();
        var chunks = new List<string>();
        var r = await shell.ExecuteStreamingAsync("for i in 1 2 3; do echo line$i; done; echo err >&2",
            (stream, chunk) => chunks.Add($"{stream}:{Encoding.UTF8.GetString(chunk)}"), captureLimit: 1024, Token);
        Assert.Equal("line1\nline2\nline3\n", r.StdoutText);
        Assert.Equal("line1\nline2\nline3\n", string.Concat(chunks.Where(c => c.StartsWith("Stdout:", StringComparison.Ordinal)).Select(c => c[7..])));
        Assert.Contains("Stderr:err\n", chunks);

        r = await shell.ExecuteStreamingAsync("echo 0123456789", (_, _) => { }, captureLimit: 4, Token);
        Assert.Equal("0123", r.StdoutText);
        Assert.True(r.StdoutTruncated);
    }

    [Fact]
    public async Task CallbackExceptionFailsTheRunWithoutCrossingIntoRust()
    {
        using var shell = BashkitShell.Create();
        var failure = await Assert.ThrowsAsync<BashkitException>(() =>
            shell.ExecuteStreamingAsync("echo a; echo b", (_, _) => throw new InvalidOperationException("host callback failed"), 0, Token));
        Assert.IsType<InvalidOperationException>(failure.InnerException);
        Assert.Equal("ok\n", (await shell.ExecuteAsync("echo ok", Token)).StdoutText);
    }

    [Fact]
    public async Task CancellationStopsAtACommandBoundaryAndTheShellStaysUsable()
    {
        using var shell = BashkitShell.Create();
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(Token);
        cts.CancelAfter(TimeSpan.FromMilliseconds(300));
        var watch = Stopwatch.StartNew();
        // bashkit_cancel stops at the next command boundary only: a single `sleep 10` would run to its end (Limits.Timeout interrupts it).
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            shell.ExecuteAsync("for i in $(seq 1 100); do sleep 0.1; done; echo late", cts.Token));
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(5), $"{watch.ElapsedMilliseconds} ms");
        Assert.Equal("after-cancel\n", (await shell.ExecuteAsync("echo after-cancel", Token)).StdoutText);

        var run = shell.ExecuteAsync("for i in $(seq 1 100); do sleep 0.1; done; echo late", Token);
        await Task.Delay(200, Token);
        shell.Cancel();
        var cancelled = await Assert.ThrowsAsync<BashkitException>(() => run);
        Assert.Equal(BashkitStatus.Cancelled, cancelled.Status);
    }

    [Fact]
    public async Task OptionsConfigureProfileDirectoryEnvironmentAndFiles()
    {
        using var shell = BashkitShell.Create(Limited());
        var r = await shell.ExecuteAsync("echo $MODE $(pwd) $(wc -l < in.txt) $(whoami)@$(hostname)", Token);
        Assert.Equal("ci /data 2 agent@box\n", r.StdoutText);
        Assert.NotNull(r.FinalEnvironment);
        Assert.Equal("ci", r.FinalEnvironment["MODE"]);
    }

    [Fact]
    public async Task CommandLimitStopsARunawayLoop()
    {
        using var shell = BashkitShell.Create(Limited());
        var failure = await Assert.ThrowsAsync<BashkitException>(() => shell.ExecuteAsync("for i in $(seq 1 1000); do true; done; echo done", Token));
        Assert.Equal(BashkitStatus.ExecutionError, failure.Status);
        Assert.Contains("command count", failure.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TimeoutInterruptsALongBuiltinAndTheShellStaysUsable()
    {
        using var shell = BashkitShell.Create(Limited());
        var watch = Stopwatch.StartNew();
        string outcome;
        try
        {
            var r = await shell.ExecuteAsync("sleep 10; echo late", Token);
            outcome = r.StdoutText;
        }
        catch (BashkitException e)
        {
            outcome = e.Message;
        }

        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(5), $"{watch.ElapsedMilliseconds} ms");
        Assert.DoesNotContain("late", outcome, StringComparison.Ordinal);
        Assert.Equal("ok\n", (await shell.ExecuteAsync("echo ok", Token)).StdoutText);
    }

    [Fact]
    public async Task OutputLimitTruncates()
    {
        using var shell = BashkitShell.Create(Limited());
        var r = await shell.ExecuteAsync("seq 1 5000", Token);
        Assert.Equal(4096, r.Stdout.Length);
        Assert.True(r.StdoutTruncated);
    }

    [Fact]
    public void InvalidConfigurationIsRejected()
    {
        // A mount without an allowed host path.
        var options = new BashkitShellOptions();
        options.Mounts.Add(new BashkitMount("/mnt/x", Path.GetTempPath()));
        var failure = Assert.Throws<BashkitException>(() => BashkitShell.Create(options));
        Assert.Equal(BashkitStatus.InvalidConfig, failure.Status);
        Assert.Throws<ArgumentOutOfRangeException>(() => BashkitShell.Create(new BashkitShellOptions { Limits = new BashkitLimits { MaxCommands = -1 } }));
    }

    [Fact]
    public async Task ReadOnlyFilesystemRefusesWrites()
    {
        var options = new BashkitShellOptions { ReadOnlyFileSystem = true };
        options.Files["/data/in.txt"] = "x\n";
        using var shell = BashkitShell.Create(options);
        var r = await shell.ExecuteAsync("cat /data/in.txt; echo y > /data/out.txt; echo \"exit=$?\"", Token);
        Assert.StartsWith("x\n", r.StdoutText, StringComparison.Ordinal);
        Assert.DoesNotContain("exit=0", r.StdoutText, StringComparison.Ordinal);
    }

    [Fact]
    public async Task MountsShowHostDirectoriesReadOnlyByDefault()
    {
        string host = Directory.CreateTempSubdirectory("bashkit-mount").FullName;
        try
        {
            File.WriteAllText(Path.Combine(host, "h.txt"), "host\n");
            var options = new BashkitShellOptions();
            options.AllowedMountPaths.Add(host);
            options.Mounts.Add(new BashkitMount("/mnt/ro", host));
            using var shell = BashkitShell.Create(options);
            var r = await shell.ExecuteAsync("cat /mnt/ro/h.txt; echo x > /mnt/ro/new.txt; echo \"exit=$?\"", Token);
            Assert.StartsWith("host\n", r.StdoutText, StringComparison.Ordinal);
            Assert.DoesNotContain("exit=0", r.StdoutText, StringComparison.Ordinal);
            Assert.False(File.Exists(Path.Combine(host, "new.txt")));

            shell.Mount(new BashkitMount("/mnt/rw", host, writable: true));
            await shell.ExecuteAsync("echo written > /mnt/rw/new.txt", Token);
            Assert.Equal("written\n", File.ReadAllText(Path.Combine(host, "new.txt")));
            shell.Unmount("/mnt/rw");
            Assert.Equal("gone\n", (await shell.ExecuteAsync("[ -e /mnt/rw/new.txt ] || echo gone", Token)).StdoutText);

            using var closed = BashkitShell.Create();
            Assert.Throws<BashkitException>(() => closed.Mount(new BashkitMount("/mnt/x", host)));
        }
        finally
        {
            Directory.Delete(host, recursive: true);
        }
    }

    [Fact]
    public async Task PythonRunsWhenEnabled()
    {
        using var shell = BashkitShell.Create(new BashkitShellOptions { Python = true });
        var r = await shell.ExecuteAsync("python3 -c 'print(6 * 7)'", Token);
        Assert.Equal("42\n", r.StdoutText);
    }

    [Fact]
    public async Task SeparateShellsRunInParallelAndOneShellSerializes()
    {
        var tasks = Enumerable.Range(0, 16).Select(async i =>
        {
            using var s = BashkitShell.Create();
            for (int j = 0; j < 50; j++)
            {
                Assert.Equal($"{i}:{j}\n", (await s.ExecuteAsync($"echo {i}-{j} | sed 's/-/:/'", Token)).StdoutText);
            }
        });
        await Task.WhenAll(tasks);

        using var shell = BashkitShell.Create();
        await shell.ExecuteAsync("echo 0 > /tmp/n", Token);
        await Task.WhenAll(Enumerable.Range(0, 20).Select(_ => shell.ExecuteAsync("n=$(cat /tmp/n); echo $((n + 1)) > /tmp/n", Token)));
        Assert.Equal("20\n", (await shell.ExecuteAsync("cat /tmp/n", Token)).StdoutText);
    }

    [Fact]
    public async Task DisposedShellThrows()
    {
        var shell = BashkitShell.Create();
        shell.Dispose();
        shell.Dispose();
        shell.Cancel();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => shell.ExecuteAsync("true", Token));
        Assert.Throws<ObjectDisposedException>(() => shell.ReadFile("/etc/hostname"));
    }

    private static BashkitShellOptions Limited()
    {
        var options = new BashkitShellOptions
        {
            Profile = BashkitProfile.Hardened,
            WorkingDirectory = "/data",
            UserName = "agent",
            HostName = "box",
            CaptureFinalEnvironment = true,
            Limits = new BashkitLimits { MaxCommands = 50, Timeout = TimeSpan.FromSeconds(2), MaxOutputBytes = 4096 },
        };
        options.Environment["MODE"] = "ci";
        options.Files["/data/in.txt"] = "x\ny\n";
        return options;
    }
}
