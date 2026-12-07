using System.Runtime.InteropServices;

// WebGPU in the browser (#2130, docs/notes/webgpu.md "Browser"): the WebGPU provider over emdawnwebgpu inside the Mono browser-wasm
// runtime. main.js calls the [JSExport] methods of BrowserDemo. Their WebGPU work runs on the .NET thread pool, whose pump is a JSPI export
// (src/Sharplight.WebGpu/browser), so waits for the GPU suspend the WebAssembly stack instead of blocking the page.
Console.WriteLine($"webgpu-browser: {RuntimeInformation.RuntimeIdentifier}, {Environment.ProcessorCount} processor(s)");
return 0;
