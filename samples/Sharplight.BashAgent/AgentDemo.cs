using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Bashkit;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Tasks;

namespace Sharplight.BashAgent;

/// <summary>A local Sharplight model with the sandboxed bash tool behind Microsoft.Extensions.AI function invocation.</summary>
internal static class AgentDemo
{
    public const string DefaultPrompt =
        "The file /home/user/sales.csv holds sales records. Use the bash tool: look at the file first, then compute the region with the highest total amount and tell me that total.";

    private const string Csv = "region,amount\nnorth,120\nsouth,75\nnorth,30\neast,210\nsouth,90\neast,15\n";

    public static async Task<int> RunAsync(AgentDemoSettings settings)
    {
        // One shell per conversation: its files and variables persist between the model's tool calls.
        var options = new BashkitShellOptions { Limits = new BashkitLimits { Timeout = TimeSpan.FromSeconds(30) } };
        options.Files["/home/user/sales.csv"] = Csv;
        using var shell = BashkitShell.Create(options);
        var tool = new BashTool(shell)
        {
            Executed = (command, result) =>
            {
                Console.WriteLine($"  $ {command.ReplaceLineEndings("\n    ")}");
                Console.WriteLine($"    -> exit {result.ExitCode}: {result.StdoutText.Trim().ReplaceLineEndings(" | ")} {result.Stderr.Trim()}");
            },
        };

        var services = new ServiceCollection();
        services.AddSharplight();
        services.AddSharplightChatClient().UseFunctionInvocation();
        services.AddOptions<LlmLoadOptions>(TaskLoadOptions.NameFor<IChatClient>())
            .Configure<ExecutionProviderCatalog>((options, providers) =>
            {
                var provider = SampleRuntime.SelectProvider(providers, settings.UseCpu);
                options.ModelPath = settings.ModelPath;
                options.Devices = [new DeviceSlot { Device = provider.OpenDevice(SampleRuntime.GetDevice(provider, settings.DeviceIndex)) }];
                options.ContextLength = 8192;
            });
        await using var provider = services.BuildServiceProvider();
        var chat = provider.GetRequiredService<IChatClient>();

        Console.WriteLine($"user: {settings.Prompt}");
        var response = await chat.GetResponseAsync(
            [new ChatMessage(ChatRole.System, "You are a helpful assistant. Use the bash tool to inspect files and compute answers."), new ChatMessage(ChatRole.User, settings.Prompt)],
            new ChatOptions { Tools = [tool.AsAIFunction()], MaxOutputTokens = 2048, Temperature = 0 });
        Console.WriteLine($"assistant: {response.Text}");
        return 0;
    }
}
