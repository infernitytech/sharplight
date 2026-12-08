using Sharplight.Bashkit;

// #2167 spike: `sharplight-bashkit` runs self-checks of the C# binding; `sharplight-bashkit --model <gguf|slm> [--cpu] [--prompt "..."]`
// runs a local model as an agent with the sandboxed "bash" tool.
if (args.Length > 0 && args[0] is "-h" or "--help")
{
    Console.WriteLine("usage: sharplight-bashkit                       self-checks of the bashkit binding");
    Console.WriteLine("       sharplight-bashkit --model PATH [--cpu] [--device N] [--prompt TEXT]   agent with a sandboxed bash tool");
    return 0;
}

int modelIndex = Array.IndexOf(args, "--model");
if (modelIndex < 0)
{
    return await SelfCheck.RunAsync();
}

if (modelIndex + 1 >= args.Length)
{
    Console.Error.WriteLine("--model needs a path");
    return 2;
}

return await AgentDemo.RunAsync(new AgentDemoSettings(
    args[modelIndex + 1],
    args.Contains("--cpu"),
    Value("--device") is { } device ? int.Parse(device, System.Globalization.CultureInfo.InvariantCulture) : null,
    Value("--prompt") ?? AgentDemo.DefaultPrompt));

string? Value(string name)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
}
