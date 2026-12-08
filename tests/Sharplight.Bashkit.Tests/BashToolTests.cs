using Microsoft.Extensions.AI;

namespace Sharplight.Bashkit.Tests;

public class BashToolTests
{
    private static CancellationToken Token => TestContext.Current.CancellationToken;

    [Fact]
    public async Task ToolRunsScriptsAndReportsExitCodeAndStreams()
    {
        using var shell = BashkitShell.Create();
        var seen = new List<string>();
        var tool = new BashTool(shell) { Executed = (command, result) => seen.Add($"{command} -> {result.ExitCode}") };
        var function = tool.AsAIFunction();
        Assert.Equal("bash", function.Name);
        Assert.Equal(BashTool.DefaultDescription, function.Description);
        Assert.Contains("command", function.JsonSchema.GetProperty("properties").EnumerateObject().Select(p => p.Name));

        var answer = await function.InvokeAsync(new AIFunctionArguments { ["command"] = "echo out; echo err >&2; exit 3" }, Token);
        Assert.Equal("exit code: 3\nstdout:\nout\nstderr:\nerr\n", answer?.ToString());
        answer = await function.InvokeAsync(new AIFunctionArguments { ["command"] = "true" }, Token);
        Assert.Equal("exit code: 0\n", answer?.ToString());
        Assert.Equal(["echo out; echo err >&2; exit 3 -> 3", "true -> 0"], seen);
    }

    [Fact]
    public async Task ToolCutsLongOutputAndReportsLimitsAsText()
    {
        using var shell = BashkitShell.Create(new BashkitShellOptions { Limits = new BashkitLimits { MaxCommands = 20 } });
        var tool = new BashTool(shell) { Name = "shell", Description = "runs", MaxOutputChars = 10 };
        Assert.Equal("shell", tool.AsAIFunction().Name);
        Assert.Equal("exit code: 0\nstdout (truncated):\n1\n2\n3\n4\n5\n", await tool.RunAsync("seq 1 100", Token));
        string stopped = await tool.RunAsync("while true; do :; done", Token);
        Assert.StartsWith("error: bashkit: ExecutionError:", stopped, StringComparison.Ordinal);
        Assert.Equal("exit code: 0\nstdout:\nok\n", await tool.RunAsync("echo ok", Token));
    }
}
