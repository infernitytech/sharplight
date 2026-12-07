// Sharplight.WebGpu in browser WebAssembly (#2130, docs/notes/webgpu.md "Browser"): --pre-js of dotnet.native.js.
//
// WebGPU is asynchronous in the browser (requestAdapter, requestDevice, popErrorScope, mapAsync), Sharplight's compute path is
// synchronous, and the main thread cannot block. The build links with -sJSPI and exports the Mono runtime's thread-pool pump
// (mono_background_exec) and timer tick (mono_wasm_execute_timer) through WebAssembly.promising (JSPI_EXPORTS), so managed code running
// in a thread-pool work item or a timer may suspend in emdawnwebgpu's wgpuInstanceWaitAny (an async import) until the GPU promise
// resolves, while the page's event loop keeps running.
//
// Only one suspended stack may exist at a time: Mono's interpreter stack and the C shadow stack are LIFO, so a second entry that also
// suspended would be overwritten when the first one resumed. This hook serializes the two exports: a call while one is pending is
// replayed when it settles (a pump or tick drains everything due, so one replay per export is enough). Other entries into .NET (JSExport
// calls, promise completions) still run while a stack is suspended, nested like a native callback, and must not wait for WebGPU.
Module['preRun'] = [].concat(Module['preRun'] ?? [], () => {
  let running = false;
  const due = new Set();
  const serialize = (name) => {
    const promising = wasmExports[name];
    if (typeof promising != 'function') {
      return;
    }

    const start = () => {
      running = true;
      let result;
      try {
        result = promising();
      } catch (e) {
        result = Promise.reject(e);
      }

      Promise.resolve(result).then(() => {
        running = false;
        const next = due.values().next();
        if (!next.done) {
          due.delete(next.value);
          next.value();
        }
      }, (e) => {
        running = false;
        err(`${name} failed: ${e?.stack ?? e}`);
        abort(e);
      });
    };
    const call = () => {
      if (running) {
        due.add(start);
      } else {
        start();
      }
    };
    wasmExports[name] = call;
    Module['_' + name] = call;
  };
  serialize('mono_background_exec');
  serialize('mono_wasm_execute_timer');
});
