# Sharplight.BashAgent (`sharplight-bash-agent`)

A local model as an agent with a sandboxed `bash` tool: [Sharplight.Bashkit](../../docs/bashkit.md) (the C# binding of
[bashkit](https://bashkit.sh/), an in-process bash interpreter with a virtual filesystem) behind Microsoft.Extensions.AI function
invocation. The model's commands never touch the host: no processes, no host files, no network.

```bash
dotnet build -c Release samples/Sharplight.BashAgent        # fetches the native bashkit library of this machine (SHA-256 pinned)
dotnet samples/Sharplight.BashAgent/bin/Release/net11.0/sharplight-bash-agent.dll \
    --model ~/models/gguf/Qwen3-4B/Qwen3-4B-Q4_K_M.gguf [--cpu] [--device N] [--prompt TEXT]
dotnet samples/Sharplight.BashAgent/bin/Release/net11.0/sharplight-bash-agent.dll --run 'echo hello | tr a-z A-Z'
```

The demo puts a small `sales.csv` into the sandbox and asks the model for the region with the highest total. `AgentDemo.cs` is the
whole wiring: `BashkitShell.Create(options)`, `new BashTool(shell).AsAIFunction()` in `ChatOptions.Tools`, and
`AddSharplightChatClient().UseFunctionInvocation()`.
