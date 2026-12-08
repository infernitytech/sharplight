// WebGPU browser check (#2130, tools/webgpu-browser/run.sh): starts the .NET runtime and runs one BrowserDemo action. Its WebGPU work runs on
// the .NET thread pool, whose pump is a JSPI export, so its waits for the GPU suspend the WebAssembly stack while the page keeps running.
//   index.html?mode=profile                      prints the WebGPU device profile (JSON) the host precompiles for
//   index.html?mode=generate&model=x.slm&tokens=16[&uniformity=off]  fetches /model/x.slm into the runtime's file system and generates
//                                                greedily (uniformity=off: WebGpuProviderOptions.DisableUniformityAnalysis)
//     [&toggle=NAME=VALUE ...]                    environment variables of the .NET runtime (Sharplight feature toggles, run.sh TOGGLES)
//     [&forced=id+id+...]                          also teacher-forces those ids (the host CPU's) and POSTs their logits to /upload/browser-logits.bin
// Every console line is also POSTed to /log (serve.py), in order, so a headless run can be followed from the shell.
import { dotnet } from './_framework/dotnet.js';

let chain = Promise.resolve();
const log = (line) => {
  document.getElementById('log').textContent += line + '\n';
  chain = chain.then(() => fetch('/log', { method: 'POST', body: line }).catch(() => {}));
};
for (const [name, prefix] of [['log', ''], ['info', ''], ['warn', 'warn: '], ['error', 'error: ']]) {
  const original = console[name];
  console[name] = (...parts) => {
    original(...parts);
    const line = parts.join(' ');
    if (line.trim()) {
      log(prefix + line);
    }
  };
}

const query = new URLSearchParams(location.search);
try {
  if (typeof WebAssembly.Suspending !== 'function' || !navigator.gpu) {
    throw new Error('this browser lacks JSPI (WebAssembly.Suspending) or WebGPU (navigator.gpu)');
  }
  for (const toggle of query.getAll('toggle')) {
    const at = toggle.indexOf('=');
    if (at > 0) {
      dotnet.withEnvironmentVariable(toggle.slice(0, at), toggle.slice(at + 1));
    }
  }
  const { getAssemblyExports, getConfig, Module } = await dotnet.create();
  await dotnet.runMain();
  const exports = (await getAssemblyExports(getConfig().mainAssemblyName)).Sharplight.WebGpuBrowser.BrowserDemo;
  if (query.get('mode') === 'generate') {
    const name = query.get('model');
    const response = await fetch('/model/' + encodeURIComponent(name));
    if (!response.ok) {
      throw new Error(`model ${name}: HTTP ${response.status}`);
    }
    Module.FS.mkdirTree('/models');
    Module.FS.writeFile('/models/' + name, new Uint8Array(await response.arrayBuffer()));
    const forced = query.get('forced') ?? '';
    await exports.GenerateAsync('/models/' + name, Number(query.get('tokens') ?? 16), query.get('uniformity') === 'off', forced, '/logits.bin');
    if (forced) {
      const upload = await fetch('/upload/browser-logits.bin', { method: 'POST', body: Module.FS.readFile('/logits.bin') });
      if (!upload.ok) {
        throw new Error(`logits upload: HTTP ${upload.status}`);
      }
    }
  } else {
    await exports.ProfileAsync();
  }
  log('webgpu-browser: done');
} catch (e) {
  log(`webgpu-browser: error ${e?.message ?? e}\n${e?.stack ?? ''}`);
}
await chain;
