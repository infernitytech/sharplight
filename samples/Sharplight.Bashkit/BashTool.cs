using System.ComponentModel;
using System.Text;
using Microsoft.Extensions.AI;

namespace Sharplight.Bashkit;

/// <summary>
/// A "bash" tool for Microsoft.Extensions.AI chat clients over one <see cref="BashkitShell"/>: the model's commands run in the
/// in-process sandbox (virtual filesystem, no host processes, no network), and the shell keeps its state between calls.
/// </summary>
internal sealed class BashTool
{
    private const int MaxChars = 8000;
    private readonly BashkitShell _shell;

    public BashTool(BashkitShell shell)
    {
        _shell = shell;
    }

    /// <summary>Called after every run with the command and its result (logging).</summary>
    public Action<string, BashkitExecution>? Executed { get; init; }

    /// <summary>The tool to put into <see cref="ChatOptions.Tools"/>.</summary>
    public AIFunction AsAIFunction() => AIFunctionFactory.Create(RunAsync, "bash",
        "Runs a bash script in a sandboxed virtual shell (in-memory filesystem with /home/user as working directory, coreutils, grep, sed, awk, jq, find, tar; no network, no host access). State persists between calls. Returns the exit code, stdout and stderr.");

    private async Task<string> RunAsync([Description("The bash script to run.")] string command, CancellationToken cancellationToken)
    {
        var result = await _shell.ExecuteAsync(command, cancellationToken);
        Executed?.Invoke(command, result);
        var text = new StringBuilder();
        text.Append("exit code: ").Append(result.ExitCode).Append('\n');
        Append(text, "stdout", result.StdoutText, result.StdoutTruncated);
        Append(text, "stderr", result.Stderr, result.StderrTruncated);
        return text.ToString();
    }

    private static void Append(StringBuilder text, string name, string value, bool truncated)
    {
        if (value.Length == 0)
        {
            return;
        }

        bool cut = truncated || value.Length > MaxChars;
        text.Append(name).Append(cut ? " (truncated):\n" : ":\n").Append(value.Length > MaxChars ? value[..MaxChars] : value).Append('\n');
    }
}
