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
  const device = await adapter.requestDevice({ requiredFeatures });
  const files = await (await fetch('list.json')).json();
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
