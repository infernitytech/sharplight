using System.Text;

namespace Sharplight.Bashkit;

/// <summary>The result of one script run: exit code, exact stdout bytes, UTF-8 stderr and truncation flags.</summary>
internal sealed record BashkitExecution(int ExitCode, byte[] Stdout, string Stderr, bool StdoutTruncated, bool StderrTruncated, string? FinalEnvJson)
{
    /// <summary>Stdout decoded as UTF-8 (invalid sequences replaced).</summary>
    public string StdoutText => Encoding.UTF8.GetString(Stdout);
}
