# Sharplight.WebSample

A GGUF chat model in a web page on the CPU provider (.NET WebAssembly in a web worker): model download into the browser's storage,
streamed tokens through a `[JSExport]` / `[JSImport]` API. Build, run, memory limits and how it works: [docs/web.md](../../docs/web.md).

```bash
dotnet workload install wasm-tools
dotnet publish samples/Sharplight.WebSample -c Release
python3 -m http.server -d samples/Sharplight.WebSample/bin/Release/net11.0/publish/wwwroot 8080   # http://localhost:8080/
test/run.sh model.gguf    # publish + headless Chromium end-to-end test (Playwright)
```
