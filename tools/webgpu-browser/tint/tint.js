// WGSL check in Chrome (#2146, tools/webgpu-browser/check-wgsl.sh): creates a shader module of every file in list.json on the browser's
// WebGPU device and reports Tint's (Dawn's WGSL compiler) errors, including WGSL's uniformity analysis, which naga (wgpu-native) does
// not enforce. Only the front end runs (createShaderModule + getCompilationInfo); no pipeline is created, so nothing is compiled for
// the adapter. Every line is POSTed to /log (serve.py).
let chain = Promise.resolve();
const log = (line) => {
  document.getElementById('log').textContent += line + '\n';
  chain = chain.then(() => fetch('/log', { method: 'POST', body: line }).catch(() => {}));
};

try {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) {
    throw new Error('no WebGPU adapter');
  }
  const requiredFeatures = ['subgroups', 'shader-f16'].filter((f) => adapter.features.has(f));
  // PIPELINES=1 (check-wgsl.sh, #2147): also compile each kernel for the adapter (createComputePipelineAsync), with the adapter's
  // storage-buffer and workgroup limits as WebGpuContext requests them. The start line is POSTed first, so the kernel that kills the
  // GPU process (SwiftShader's LLVM backend) is the last one logged.
  const pipelines = new URLSearchParams(location.search).get('pipelines') === '1';
  const requiredLimits = {};
  for (const name of ['maxStorageBuffersPerShaderStage', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup',
    'maxComputeWorkgroupSizeX', 'maxStorageBufferBindingSize', 'maxBufferSize']) {
    requiredLimits[name] = adapter.limits[name];
  }
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  const only = new URLSearchParams(location.search).get('only');
  const files = (await (await fetch('list.json')).json()).filter((f) => !only || f.includes(only));
  let failed = 0;
  let skipped = 0;
  for (const file of files) {
    const code = await (await fetch('wgsl/' + file)).text();
    if (/^\s*enable f16;/m.test(code) && !requiredFeatures.includes('shader-f16')) {
      // An f16 kernel (a profile with fp16) on an adapter without shader-f16 (SwiftShader): Tint stops at the enable. GPU=1 checks it.
      skipped++;
      log(`webgpu-tint: SKIP ${file} (enable f16 without shader-f16)`);
      continue;
    }
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ code, label: file });
    const info = await module.getCompilationInfo();
    const scope = await device.popErrorScope();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length > 0 || scope) {
      failed++;
      log(`webgpu-tint: FAIL ${file}`);
      for (const m of info.messages) {
        const line = m.lineNum > 0 ? code.split('\n')[m.lineNum - 1]?.trim() ?? '' : '';
        log(`webgpu-tint:   ${m.type} ${m.lineNum}:${m.linePos} ${m.message}${line ? '   | ' + line : ''}`);
      }
      if (errors.length === 0 && scope) {
        log(`webgpu-tint:   ${scope.message}`);
      }
    } else if (pipelines) {
      const entry = /@compute[\s\S]*?\bfn\s+(\w+)/.exec(code)?.[1];
      log(`webgpu-tint: pipeline ${file} (${entry})`);
      await chain;
      const start = performance.now();
      device.pushErrorScope('validation');
      device.pushErrorScope('internal');
      let error = null;
      try {
        await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: entry }, label: file });
      } catch (e) {
        error = e?.message ?? String(e);
      }
      const internal = await device.popErrorScope();
      const validation = await device.popErrorScope();
      error ??= internal?.message ?? validation?.message ?? null;
      const ms = (performance.now() - start).toFixed(0);
      if (error) {
        failed++;
        log(`webgpu-tint: FAIL ${file} pipeline (${ms} ms): ${error}`);
      } else {
        log(`webgpu-tint: ok ${file} pipeline ${ms} ms`);
      }
    } else {
      log(`webgpu-tint: ok ${file}`);
    }
  }
  log(`webgpu-tint: ${files.length - failed - skipped} of ${files.length} shaders pass, ${skipped} skipped (features: ${requiredFeatures.join(', ') || 'none'})`);
  log('webgpu-browser: done');
} catch (e) {
  log(`webgpu-browser: error ${e?.message ?? e}\n${e?.stack ?? ''}`);
}
await chain;
