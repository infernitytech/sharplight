# Sharplight.Bashkit (`sharplight-bashkit`) — #2167 spike

C# binding of [bashkit](https://bashkit.sh/)'s C ABI (an in-process, sandboxed bash interpreter for AI agents) and a `bash`
tool for Microsoft.Extensions.AI. Findings, gaps and measurements: [docs/notes/bashkit.md](../../docs/notes/bashkit.md).

```bash
samples/Sharplight.Bashkit/fetch-native.sh          # pinned bashkit release archive, SHA-256 checked, into native/<rid>/ (not in git)
dotnet build -c Release samples/Sharplight.Bashkit
dotnet samples/Sharplight.Bashkit/bin/Release/net11.0/sharplight-bashkit.dll        # self-checks of the binding
dotnet samples/Sharplight.Bashkit/bin/Release/net11.0/sharplight-bashkit.dll \
    --model ~/models/gguf/Qwen3-4B/Qwen3-4B-Q4_K_M.gguf [--cpu] [--device N] [--prompt TEXT]   # agent with the sandboxed bash tool
```

`BASHKIT_LIBRARY=/path/to/libbashkit.so` overrides the library location.
