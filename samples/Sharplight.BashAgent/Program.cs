using Sharplight.BashAgent;
using Sharplight.Bashkit;

// `sharplight-bash-agent --model <gguf|slm> [--cpu] [--device N] [--prompt "..."]` runs a local model as an agent with the sandboxed
// "bash" tool of Sharplight.Bashkit; `sharplight-bash-agent --run SCRIPT` runs one script in the sandbox (no model).
if (args.Length == 0 || args[0] is "-h" or "--help")
{
    Console.WriteLine("usage: sharplight-bash-agent --model PATH [--cpu] [--device N] [--prompt TEXT]   agent with a sandboxed bash tool");
    Console.WriteLine("       sharplight-bash-agent --run SCRIPT                                        one script in the sandbox");
    return args.Length == 0 ? 2 : 0;
}

if (Value("--run") is { } script)
{
    using var shell = BashkitShell.Create();
    var result = await shell.ExecuteAsync(script);
    Console.Out.Write(result.StdoutText);
    Console.Error.Write(result.Stderr);
    return result.ExitCode;
}

if (Value("--model") is not { } model)
{
    Console.Error.WriteLine("--model PATH or --run SCRIPT is required");
    return 2;
}

return await AgentDemo.RunAsync(new AgentDemoSettings(
    model,
    args.Contains("--cpu"),
    Value("--device") is { } device ? int.Parse(device, System.Globalization.CultureInfo.InvariantCulture) : null,
    Value("--prompt") ?? AgentDemo.DefaultPrompt));

string? Value(string name)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
}
