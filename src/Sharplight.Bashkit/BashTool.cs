using System.ComponentModel;
using System.Text;
using Microsoft.Extensions.AI;

namespace Sharplight.Bashkit;

/// <summary>
/// A "bash" tool for Microsoft.Extensions.AI chat clients over one <see cref="BashkitShell"/>: the model's commands run in the
/// in-process sandbox (virtual filesystem, no host processes, no network), and the shell keeps its state between calls. Use one
/// shell (and one tool) per conversation.
/// </summary>
public sealed class BashTool
{
    /// <summary>The default <see cref="Description"/>.</summary>
    public const string DefaultDescription =
        "Runs a bash script in a sandboxed virtual shell (in-memory filesystem with /home/user as working directory, coreutils, grep, sed, awk, jq, find, tar; no network, no host access). State persists between calls. Returns the exit code, stdout and stderr.";

    private readonly BashkitShell _shell;

    /// <summary>Creates the tool over <paramref name="shell"/>, which the caller keeps owning (and disposes).</summary>
    /// <param name="shell">The shell the model's scripts run in.</param>
    public BashTool(BashkitShell shell)
    {
        ArgumentNullException.ThrowIfNull(shell);
        _shell = shell;
    }

    /// <summary>The tool's name for the model (default <c>bash</c>).</summary>
    public string Name { get; init; } = "bash";

    /// <summary>The tool's description for the model.</summary>
    public string Description { get; init; } = DefaultDescription;

    /// <summary>The most characters of stdout and of stderr the model gets back; longer output is cut and marked as truncated
    /// (default 8,000).</summary>
    public int MaxOutputChars { get; init; } = 8000;

    /// <summary>Called after every run with the script and its result (logging).</summary>
    public Action<string, BashkitExecution>? Executed { get; init; }

    /// <summary>The tool to put into <see cref="ChatOptions.Tools"/>. A script that bashkit stops (a resource limit) is reported to the
    /// model as an error text, not thrown.</summary>
    public AIFunction AsAIFunction() => AIFunctionFactory.Create(RunAsync, Name, Description);

    /// <summary>Runs <paramref name="command"/> and formats the result as the model sees it.</summary>
    internal async Task<string> RunAsync([Description("The bash script to run.")] string command, CancellationToken cancellationToken)
    {
        BashkitExecution result;
        try
        {
            result = await _shell.ExecuteAsync(command, cancellationToken).ConfigureAwait(false);
        }
        catch (BashkitException e) when (e.Status == BashkitStatus.ExecutionError)
        {
            return $"error: {e.Message}\n";
        }

        Executed?.Invoke(command, result);
        var text = new StringBuilder();
        text.Append("exit code: ").Append(result.ExitCode).Append('\n');
        Append(text, "stdout", result.StdoutText, result.StdoutTruncated);
        Append(text, "stderr", result.Stderr, result.StderrTruncated);
        return text.ToString();
    }

    private void Append(StringBuilder text, string name, string value, bool truncated)
    {
        if (value.Length == 0)
        {
            return;
        }

        bool cut = truncated || value.Length > MaxOutputChars;
        text.Append(name).Append(cut ? " (truncated):\n" : ":\n").Append(value.Length > MaxOutputChars ? value[..MaxOutputChars] : value);
        if (text[^1] != '\n')
        {
            text.Append('\n');
        }
    }
}
