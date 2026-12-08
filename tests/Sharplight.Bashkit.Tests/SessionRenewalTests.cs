using System.Text;

namespace Sharplight.Bashkit.Tests;

/// <summary>The fixed session limits of bashkit's C ABI v1 (1,000 runs, 100,000 commands per instance) and the shell's renewal.</summary>
public class SessionRenewalTests
{
    private const string Setup = """
        mkdir -p /work/d/e /work/empty
        printf 'a\n' > /work/d/a; chmod 755 /work/d/a
        printf 'secret' > "/work/it's here.txt"; chmod 600 "/work/it's here.txt"
        ln -s a /work/d/l
        echo custom > /etc/hostname
        rm /etc/timezone
        printf '#!/bin/bash\necho mine\n' > /usr/bin/mine; chmod +x /usr/bin/mine
        export GREETING='hi there'
        plain=$'two\nlines $(echo no) `x` "q"'
        declare -i n=5
        declare -a arr=(1 '2 3')
        declare -A map=([k]='v w')
        readonly ro=fixed
        greet() { local who=$1; echo "hello $who"; }
        alias ll='ls -l'
        shopt -s extglob
        umask 027
        set -- one 'two words'
        cd /work/d
        """;

    private const string Report = """
        pwd; echo "$GREETING|$plain|$n|${arr[1]}|${map[k]}|$ro|$#|$2"
        greet you; alias ll; shopt -p extglob; umask
        cat /work/d/a /etc/hostname "/work/it's here.txt"; echo
        readlink /work/d/l; stat -c '%a' /work/d/a "/work/it's here.txt" /work/empty
        [ -e /etc/timezone ] || echo no-timezone; mine; env | grep -c '^GREETING=hi there$'
        """;

    private static CancellationToken Token => TestContext.Current.CancellationToken;

    [Fact]
    public async Task WithoutRenewalTheSessionEndsAfterAThousandRuns()
    {
        using var shell = BashkitShell.Create(new BashkitShellOptions { RenewSession = false });
        for (int i = 0; i < BashkitShell.SessionRuns; i++)
        {
            await shell.ExecuteAsync("true", Token);
        }

        var failure = await Assert.ThrowsAsync<BashkitException>(() => shell.ExecuteAsync("true", Token));
        Assert.Equal(BashkitStatus.ExecutionError, failure.Status);
        Assert.Contains("session exec() call limit", failure.Message, StringComparison.Ordinal);
        Assert.Equal(0, shell.SessionRenewals);
    }

    [Fact]
    public async Task WithoutRenewalTheSessionEndsAfterAHundredThousandCommands()
    {
        using var shell = BashkitShell.Create(new BashkitShellOptions { RenewSession = false });
        BashkitException? failure = null;
        int runs = 0;
        for (; runs < 40 && failure is null; runs++)
        {
            try
            {
                await shell.ExecuteAsync("for i in $(seq 1 4000); do true; done", Token);
            }
            catch (BashkitException e)
            {
                failure = e;
            }
        }

        Assert.NotNull(failure);
        Assert.Contains("session command limit", failure.Message, StringComparison.Ordinal);
        Assert.InRange(runs, 20, 26);
    }

    [Fact]
    public async Task RenewalKeepsFilesAndShellState()
    {
        // 500 commands per run: the command budget lasts about 190 runs, so 1,200 runs renew several times.
        using var shell = BashkitShell.Create(new BashkitShellOptions { Limits = new BashkitLimits { MaxCommands = 500 } });
        await shell.ExecuteAsync(Setup, Token);
        string before = (await shell.ExecuteAsync(Report, Token)).StdoutText;
        Assert.Contains("hi there|two\nlines $(echo no) `x` \"q\"|5|2 3|v w|fixed|2|two words", before, StringComparison.Ordinal);
        Assert.Contains("hello you", before, StringComparison.Ordinal);
        Assert.Contains("mine", before, StringComparison.Ordinal);
        for (int i = 0; i < 1200; i++)
        {
            Assert.Equal($"{i}\n", (await shell.ExecuteAsync($"echo {i}", Token)).StdoutText);
        }

        Assert.InRange(shell.SessionRenewals, 6, 8);
        Assert.Equal(before, (await shell.ExecuteAsync(Report, Token)).StdoutText);
        Assert.Equal("secret", Encoding.UTF8.GetString(shell.ReadFile("/work/it's here.txt")));
    }

    [Fact]
    public async Task RenewalComesBeforeTheThousandthRun()
    {
        // 20 commands per run are fewer than a capture in one run takes: it then takes one run per section, 8 of the 1,000.
        using var shell = BashkitShell.Create(new BashkitShellOptions { Limits = new BashkitLimits { MaxCommands = 20 } });
        await shell.ExecuteAsync("count=0", Token);
        for (int i = 0; i < BashkitShell.SessionRuns - SessionState.Sections - 1; i++)
        {
            await shell.ExecuteAsync("count=$((count + 1))", Token);
        }

        Assert.Equal(0, shell.SessionRenewals);
        Assert.Equal("991\n", (await shell.ExecuteAsync("echo $count", Token)).StdoutText);
        Assert.Equal(1, shell.SessionRenewals);
        for (int i = 0; i < 1100; i++)
        {
            await shell.ExecuteAsync("count=$((count + 1))", Token);
        }

        Assert.Equal("2091\n", (await shell.ExecuteAsync("echo $count", Token)).StdoutText);
        Assert.Equal(2, shell.SessionRenewals);
    }

    [Fact]
    public async Task StandardProfileSurvivesMoreCommandsThanOneSessionHas()
    {
        using var shell = BashkitShell.Create();
        await shell.ExecuteAsync("total=0", Token);
        for (int i = 0; i < 40; i++)
        {
            // 4,000 iterations: the 26th run would exceed 100,000 commands in one session.
            await shell.ExecuteAsync("for i in $(seq 1 4000); do true; done; total=$((total + 1))", Token);
        }

        Assert.Equal("40\n", (await shell.ExecuteAsync("echo $total", Token)).StdoutText);
        Assert.InRange(shell.SessionRenewals, 4, 5);
    }

    [Fact]
    public async Task ProfileWithoutACommandCountRenewsBeforeEveryRun()
    {
        using var shell = BashkitShell.Create(new BashkitShellOptions { Profile = BashkitProfile.Interactive });
        await shell.ExecuteAsync("x=1; cd /tmp; echo data > f.txt", Token);
        Assert.Equal(0, shell.SessionRenewals);
        Assert.Equal("1 /tmp data\n", (await shell.ExecuteAsync("echo $x $(pwd) $(cat f.txt)", Token)).StdoutText);
        await shell.ExecuteAsync("for i in $(seq 1 60000); do :; done", Token);
        await shell.ExecuteAsync("for i in $(seq 1 60000); do :; done", Token);
        Assert.Equal(3, shell.SessionRenewals);
        Assert.Equal("", (await shell.ExecuteAsync("ls -a / | grep bashkit-session", Token)).StdoutText);
    }

    [Fact]
    public async Task ReadOnlyFilesystemRenewsItsShellState()
    {
        var options = new BashkitShellOptions { ReadOnlyFileSystem = true, Limits = new BashkitLimits { MaxCommands = 60_000 } };
        options.Files["/data/in.txt"] = "x\n";
        using var shell = BashkitShell.Create(options);
        await shell.ExecuteAsync("v=kept; cd /data", Token);
        await shell.ExecuteAsync("true", Token);
        Assert.Equal("kept x\n", (await shell.ExecuteAsync("echo $v $(cat in.txt)", Token)).StdoutText);
        Assert.Equal(2, shell.SessionRenewals);
    }

    [Fact]
    public async Task RenewalCopiesManyFilesWhateverTheOutputLimit()
    {
        var options = new BashkitShellOptions { Limits = new BashkitLimits { MaxCommands = 9000, MaxOutputBytes = 512 } };
        using var shell = BashkitShell.Create(options);
        await shell.ExecuteAsync("mkdir /many; i=0; while [ $i -lt 1800 ]; do i=$((i + 1)); echo $i > /many/f$i; done", Token);
        // More variable text than the output limit, too.
        await shell.ExecuteAsync("i=0; while [ $i -lt 100 ]; do i=$((i + 1)); declare \"v$i=value-of-variable-number-$i\"; done; f100() { echo \"$v100\"; }", Token);
        byte[] blob = new byte[300_000];
        new Random(7).NextBytes(blob);
        shell.WriteFile("/many/blob.bin", blob);
        for (int i = 0; i < 12; i++)
        {
            await shell.ExecuteAsync("true", Token);
        }

        Assert.True(shell.SessionRenewals >= 1);
        // The output limit also cuts what a pipe carries, so the check reads a file.
        await shell.ExecuteAsync("cat /many/f* > /tmp/all; find /many -type f > /tmp/names", Token);
        Assert.Equal(1800 * 1801 / 2, Encoding.UTF8.GetString(shell.ReadFile("/tmp/all")).Split('\n', StringSplitOptions.RemoveEmptyEntries).Sum(int.Parse));
        Assert.Equal(1801, Encoding.UTF8.GetString(shell.ReadFile("/tmp/names")).Split('\n', StringSplitOptions.RemoveEmptyEntries).Length);
        Assert.Equal("", (await shell.ExecuteAsync("ls -a / | grep bashkit-session", Token)).StdoutText);
        Assert.Equal("value-of-variable-number-1 value-of-variable-number-100\n", (await shell.ExecuteAsync("echo $v1 $(f100)", Token)).StdoutText);
        Assert.Equal(blob, shell.ReadFile("/many/blob.bin"));
    }

    [Fact]
    public async Task RenewalKeepsMountsAndDoesNotCopyThem()
    {
        string host = Directory.CreateTempSubdirectory("bashkit-renew").FullName;
        try
        {
            File.WriteAllText(Path.Combine(host, "h.txt"), "host\n");
            var options = new BashkitShellOptions { Limits = new BashkitLimits { MaxCommands = 60_000 } };
            options.AllowedMountPaths.Add(host);
            options.Mounts.Add(new BashkitMount("/mnt/a", host));
            options.Mounts.Add(new BashkitMount("/mnt/gone", host));
            using var shell = BashkitShell.Create(options);
            shell.Mount(new BashkitMount("/mnt/b", host, writable: true));
            shell.Unmount("/mnt/gone");
            await shell.ExecuteAsync("echo 1 > /mnt/b/one.txt", Token);
            await shell.ExecuteAsync("true", Token);
            await shell.ExecuteAsync("true", Token);
            Assert.True(shell.SessionRenewals >= 1);
            var r = await shell.ExecuteAsync("cat /mnt/a/h.txt /mnt/b/one.txt; echo 2 > /mnt/b/two.txt", Token);
            Assert.Equal("host\n1\n", r.StdoutText);
            Assert.Equal("gone\n", (await shell.ExecuteAsync("[ -e /mnt/gone/h.txt ] || echo gone", Token)).StdoutText);
            Assert.Equal("2\n", File.ReadAllText(Path.Combine(host, "two.txt")));
        }
        finally
        {
            Directory.Delete(host, recursive: true);
        }
    }

    [Fact]
    public void CaptureParsesSectionsAndSkipsWhatIsNoRecord()
    {
        string[] capture =
        [
            "/work\n", "declare -- a=\"1\"\ndeclare -x b=$'x\\ny'\n", "f () \n{ \n    echo hi\n}\n", "alias ll='ls -l'\n", "shopt -u extglob\n", "0022\n",
            " one 'two words'", "d\t755\t0\t/\t\0f\t600\t6\t/work/it's here.txt\t\0l\t777\t1\t/work/l\ta b\0noise\n",
        ];
        var state = SessionState.Parse(capture);
        Assert.NotNull(state);
        Assert.Equal("/work", state.WorkingDirectory);
        Assert.Equal(["declare -- a=\"1\"", "declare -x b=$'x\\ny'"], state.Variables);
        Assert.Equal("b", SessionState.VariableName(state.Variables[1]).ToString());
        Assert.Equal("0022", state.Umask);
        Assert.Equal(" one 'two words'", state.Arguments);
        Assert.Equal(3, state.Entries.Count);
        Assert.Equal(new SessionEntry('l', "777", 1, "/work/l", "a b"), state.Entries["/work/l"]);
        Assert.Null(SessionState.Parse(capture[..3]));
        Assert.Equal("'it'\\''s'", SessionState.Quote("it's"));
        Assert.Equal(SessionState.Sections, SessionState.Commands(["/mnt/a"], files: true).Length);
    }
}
