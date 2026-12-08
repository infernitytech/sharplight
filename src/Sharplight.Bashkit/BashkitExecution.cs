using System.Text;

namespace Sharplight.Bashkit;

/// <summary>The result of one script run: exit code, exact stdout bytes, stderr text and truncation flags.</summary>
public sealed class BashkitExecution
{
    private readonly byte[] _stdout;

    internal BashkitExecution(int exitCode, byte[] stdout, string stderr, bool stdoutTruncated, bool stderrTruncated,
        IReadOnlyDictionary<string, string>? finalEnvironment)
    {
        ExitCode = exitCode;
        _stdout = stdout;
        Stderr = stderr;
        StdoutTruncated = stdoutTruncated;
        StderrTruncated = stderrTruncated;
        FinalEnvironment = finalEnvironment;
    }

    /// <summary>The script's exit code (0: success).</summary>
    public int ExitCode { get; }

    /// <summary>The exact bytes the script wrote to stdout, up to the shell's output limit (<see cref="BashkitLimits.MaxOutputBytes"/>) or
    /// the capture limit of a streamed run. A view of this result's own array, valid as long as the result.</summary>
    public ReadOnlyMemory<byte> Stdout => _stdout;

    /// <summary>Stdout decoded as UTF-8 (invalid sequences replaced).</summary>
    public string StdoutText => Encoding.UTF8.GetString(_stdout);

    /// <summary>What the script wrote to stderr, as text.</summary>
    public string Stderr { get; }

    /// <summary>Whether stdout was cut at the output or capture limit.</summary>
    public bool StdoutTruncated { get; }

    /// <summary>Whether stderr was cut at the output or capture limit.</summary>
    public bool StderrTruncated { get; }

    /// <summary>The shell's variables after the run, when <see cref="BashkitShellOptions.CaptureFinalEnvironment"/> is set;
    /// otherwise <see langword="null"/>.</summary>
    public IReadOnlyDictionary<string, string>? FinalEnvironment { get; }
}
