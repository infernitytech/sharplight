// Browser host of the WebAssembly check (tools/wasm-check/browser-run.mjs, the multithreaded build: WASM_THREADS=N run.sh). The page
// fetches the model, copies it into the runtime's in-memory file system and runs Main with the arguments of the page's query string
// (?args=<JSON array>, the model path first). The multithreaded runtime runs Main on its "deputy" web worker, so the page's main thread
// only does JavaScript: a 10 ms ticker measures how long it ever stalls while the model loads and generates, and the result goes to
// the console as "wasm-check: ..." lines, which the driver reads.
import { dotnet } from './_framework/dotnet.js';

const query = new URLSearchParams(location.search);
const args = JSON.parse(query.get('args'));
const poolSize = Number(query.get('pool') ?? 0) || 2 * navigator.hardwareConcurrency + 8;
const target = '/models/model.gguf';
let maxGap = 0;
let last = performance.now();
const stalls = [];
const ticker = setInterval(() => {
    const now = performance.now();
    if (now - last > 50) {
        stalls.push(`${(now - last).toFixed(0)} ms at ${(last / 1000).toFixed(2)} s`);
    }
    maxGap = Math.max(maxGap, now - last);
    last = now;
}, 10);
try {
    const model = new Uint8Array(await (await fetch('/model')).arrayBuffer());
    console.log(`wasm-check: page: crossOriginIsolated ${globalThis.crossOriginIsolated}, navigator.hardwareConcurrency ` +
        `${navigator.hardwareConcurrency}, ${poolSize} pre-started web workers, model ${model.length} bytes`);
    const { Module } = await dotnet.withApplicationArguments(target, ...args)
        .withConfig({ pthreadPoolInitialSize: poolSize }).create();
    Module.FS.mkdir('/models');
    Module.FS.writeFile(target, model);
    await new Promise(resolve => setTimeout(resolve, 30)); // let the ticker see the copy's stall before the Main period starts
    const startup = `longest stall ${maxGap.toFixed(0)} ms` + (stalls.length > 0 ? ` (over 50 ms: ${stalls.join(', ')})` : '');
    last = performance.now();
    maxGap = 0;
    stalls.length = 0;
    const code = await dotnet.run();
    clearInterval(ticker);
    console.log(`wasm-check: page main thread during startup (model fetch, runtime start, copy into MEMFS): ${startup}`);
    console.log(`wasm-check: page main thread: longest stall ${maxGap.toFixed(0)} ms (10 ms ticker) while Main ran` +
        (stalls.length > 0 ? ` (over 50 ms: ${stalls.join(', ')})` : ''));
    console.log(`wasm-check: exit ${code}`);
} catch (e) {
    console.log(`wasm-check: page error: ${e?.stack ?? e}`);
    console.log('wasm-check: exit 1');
}
