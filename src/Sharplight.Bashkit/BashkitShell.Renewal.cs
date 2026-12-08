using System.Text;
using Sharplight.Bashkit.Interop;

namespace Sharplight.Bashkit;

/// <content>Session renewal: a new bashkit instance before the fixed session limits of C ABI v1 stop the old one.</content>
public sealed unsafe partial class BashkitShell
{
    /// <summary>The runs one bashkit instance accepts (bashkit's <c>SessionLimits</c>, fixed in C ABI v1; bashkit 0.23).</summary>
    internal const int SessionRuns = 1000;

    /// <summary>The commands one bashkit instance executes over all its runs.</summary>
    internal const int SessionCommands = 100_000;

    /// <summary>What a capture is counted as, in commands (it executes 17).</summary>
    private const int CaptureCommands = 32;

    /// <summary>A shell whose runs may execute fewer commands than this captures its state section by section, one run each.</summary>
    private const int SingleCaptureCommands = 24;

    /// <summary>Variables bash maintains itself: declaring them again fails or means nothing.</summary>
    private static readonly HashSet<string> s_ownVariables = new(StringComparer.Ordinal)
    {
        "PWD", "OLDPWD", "_", "PIPESTATUS", "BASHOPTS", "SHELLOPTS", "BASH_VERSINFO", "EUID", "UID", "PPID",
    };

    /// <summary>The runs one state capture takes.</summary>
    private int CaptureRuns => _commandsPerRun >= SingleCaptureCommands ? 1 : SessionState.Sections;

    /// <summary>Whether the next run could hit a session limit of the current instance (its last runs are kept for the capture).</summary>
    private bool SessionEnds() => _runsSinceRenewal > 0
        && (_runs + 1 + CaptureRuns > SessionRuns || _commands + _commandsPerRun > SessionCommands - CaptureCommands);

    /// <summary>Replaces the instance <paramref name="old"/> by a new one with the same files and shell state. Called under the gate.</summary>
    private BashkitHandle Renew(BashkitHandle old)
    {
        var mountPaths = _mountPaths.Concat(_addedMounts.Keys).ToList();
        var state = Capture(old, mountPaths);
        var fresh = CreateHandle(_config);
        int runs = CaptureRuns;
        long commands = CaptureCommands;
        try
        {
            foreach (string removed in _removedMounts)
            {
                Unmount(fresh, removed);
            }

            foreach (var mount in _addedMounts.Values)
            {
                Mount(fresh, mount);
            }

            var baseline = Capture(fresh, mountPaths);
            var statements = new List<string>();
            if (!_readOnly)
            {
                CopyFiles(old, fresh, state, baseline, statements);
            }

            var known = baseline.Variables.ToHashSet(StringComparer.Ordinal);
            foreach (string variable in state.Variables)
            {
                if (!known.Contains(variable) && !s_ownVariables.Contains(SessionState.VariableName(variable).ToString()))
                {
                    statements.Add(variable);
                }
            }

            Replay(fresh, statements, ref runs, ref commands);
            foreach (string definitions in new[] { state.Functions, state.Aliases })
            {
                if (!string.IsNullOrWhiteSpace(definitions))
                {
                    Replay(fresh, [definitions], ref runs, ref commands);
                }
            }

            var last = new StringBuilder();
            if (state.Umask != baseline.Umask)
            {
                last.Append("umask ").Append(state.Umask).Append('\n');
            }

            AppendChanged(last, state.ShellOptions, baseline.ShellOptions);
            last.Append("set --").Append(state.Arguments).Append('\n');
            last.Append("cd -- ").Append(SessionState.Quote(state.WorkingDirectory)).Append('\n');
            Replay(fresh, [last.ToString()], ref runs, ref commands);
        }
        catch
        {
            fresh.Dispose();
            throw;
        }

        _handle = fresh;
        old.Dispose();
        if (_disposed)
        {
            fresh.Dispose();
        }

        _runs = runs;
        _commands = commands;
        _runsSinceRenewal = 0;
        _renewals++;
        return fresh;
    }

    private static void AppendChanged(StringBuilder script, IReadOnlyList<string> options, IReadOnlyList<string> baseline)
    {
        var known = baseline.ToHashSet(StringComparer.Ordinal);
        foreach (string option in options)
        {
            if (!known.Contains(option))
            {
                script.Append(option).Append('\n');
            }
        }
    }

    /// <summary>
    /// Asks the instance for its state. The output goes into a file of the sandbox that is read and removed again, because the
    /// shell's output limit cuts what a run prints (streamed too); a read-only filesystem has nothing to copy and prints it.
    /// </summary>
    private SessionState Capture(BashkitHandle owner, List<string> mountPaths)
    {
        string? file = _readOnly ? null : $"/.bashkit-session-{Guid.NewGuid():N}";
        string[] commands = SessionState.Commands(file is null ? mountPaths : [.. mountPaths, file], files: file is not null);
        string[] scripts = CaptureRuns == 1 ? [string.Join($"; builtin printf '\\0\\0'; ", commands)] : commands;
        var output = new StringBuilder();
        try
        {
            foreach (string script in scripts)
            {
                output.Append(output.Length > 0 ? SessionState.Separator : "");
                if (file is null)
                {
                    var result = Run(owner, script, null, 0, CancellationToken.None);
                    if (result.StdoutTruncated)
                    {
                        throw new BashkitException(BashkitStatus.ExecutionError, "the shell's state is larger than its output limit");
                    }

                    output.Append(result.StdoutText);
                }
                else
                {
                    Run(owner, $"{{ {script}; }} > {file}", null, 0, CancellationToken.None);
                    output.Append(Encoding.UTF8.GetString(ReadFile(owner, file)));
                }
            }
        }
        catch (BashkitException e)
        {
            throw new BashkitException(e.Status, $"the session could not be renewed (reading its state failed): {e.Message}", e);
        }
        finally
        {
            if (file is not null)
            {
                TryRemove(owner, file);
            }
        }

        return SessionState.Parse(output.ToString().Split(SessionState.Separator))
            ?? throw new BashkitException(BashkitStatus.ExecutionError, "the session could not be renewed: its state capture is incomplete");
    }

    /// <summary>Makes the filesystem of <paramref name="fresh"/> equal to the captured one: content through the file functions,
    /// symbolic links and permission bits as <paramref name="statements"/> for the new shell.</summary>
    private static void CopyFiles(BashkitHandle old, BashkitHandle fresh, SessionState state, SessionState baseline, List<string> statements)
    {
        // Paths the new instance has and the old one lost, children before their parents.
        foreach (string path in baseline.Entries.Keys.Where(p => !state.Entries.ContainsKey(p)).OrderByDescending(p => p, StringComparer.Ordinal))
        {
            TryRemove(fresh, path);
        }

        var modes = new SortedDictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var entry in state.Entries.Values.OrderBy(e => e.Path, StringComparer.Ordinal))
        {
            bool exists = baseline.Entries.TryGetValue(entry.Path, out var existing);
            if (exists && existing.Type != entry.Type)
            {
                TryRemove(fresh, entry.Path);
                exists = false;
            }

            string mode = exists ? existing.Mode : entry.Type == 'd' ? "755" : "644";
            switch (entry.Type)
            {
                case 'd' when !exists:
                    PathCall(fresh, entry.Path, true, &BashkitNative.Mkdir);
                    break;
                case 'f':
                    byte[] content = ReadFile(old, entry.Path);
                    if (!exists || existing.Size != content.Length || !content.AsSpan().SequenceEqual(ReadFile(fresh, entry.Path)))
                    {
                        WriteFile(fresh, entry.Path, content);
                    }

                    break;
                case 'l':
                    if (!exists || existing.Target != entry.Target)
                    {
                        statements.Add($"ln -sfn -- {SessionState.Quote(entry.Target)} {SessionState.Quote(entry.Path)}");
                    }

                    continue;
            }

            if (entry.Mode != mode)
            {
                if (!modes.TryGetValue(entry.Mode, out var paths))
                {
                    modes[entry.Mode] = paths = [];
                }

                paths.Add(entry.Path);
            }
        }

        foreach (var (mode, paths) in modes)
        {
            foreach (string[] chunk in paths.Chunk(64))
            {
                statements.Add($"chmod {mode} -- {string.Join(' ', chunk.Select(SessionState.Quote))}");
            }
        }
    }

    private static void TryRemove(BashkitHandle owner, string path)
    {
        try
        {
            PathCall(owner, path, true, &BashkitNative.Remove);
        }
        catch (BashkitException e) when (e.Status == BashkitStatus.IoError)
        {
            // Already gone with its parent directory.
        }
    }

    /// <summary>
    /// Runs <paramref name="statements"/> in the new instance, several per run. Shell state is restored as far as it goes: a
    /// statement bashkit rejects (a read-only variable, something its parser does not read back) is skipped, alone when its
    /// run failed as a whole.
    /// </summary>
    private void Replay(BashkitHandle fresh, IReadOnlyList<string> statements, ref int runs, ref long commands)
    {
        int perRun = Math.Clamp(_commandsPerRun / 2, 1, 256);
        for (int start = 0; start < statements.Count;)
        {
            int count = 0;
            int length = 0;
            var script = new StringBuilder();
            while (start + count < statements.Count && count < perRun && (count == 0 || length + statements[start + count].Length < 256 * 1024))
            {
                script.Append(statements[start + count]).Append('\n');
                length += statements[start + count].Length;
                count++;
            }

            if (!TryRun(fresh, script.ToString(), ref runs, ref commands) && count > 1)
            {
                for (int i = 0; i < count; i++)
                {
                    TryRun(fresh, statements[start + i], ref runs, ref commands);
                }
            }

            start += count;
        }
    }

    private static bool TryRun(BashkitHandle fresh, string script, ref int runs, ref long commands)
    {
        runs++;
        commands += script.AsSpan().Count('\n') + 1;
        try
        {
            Run(fresh, script, null, 0, CancellationToken.None);
            return true;
        }
        catch (BashkitException)
        {
            return false;
        }
    }
}
