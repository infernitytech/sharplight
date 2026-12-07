// Runs the multithreaded WebAssembly check in headless Chrome (tools/wasm-check/run.sh with WASM_THREADS=N, #2125). The multithreaded
// Mono runtime refuses Node ("doesn't support shell environments like V8 or NodeJS") and needs SharedArrayBuffer, so this script serves
// the published wwwroot over HTTP with the cross-origin isolation headers (COOP same-origin, COEP require-corp), serves MODEL at /model,
// starts Chrome (CHROME=<path>, else google-chrome / chromium from PATH) with --headless and drives it over the DevTools protocol
// (Node's built-in WebSocket, no packages): it overrides navigator.hardwareConcurrency with HARDWARE_CONCURRENCY (when set) in the page
// and its web workers, opens browser.html and prints every console line of the page and its workers. It exits with the code of the
// page's "wasm-check: exit N" line (WASM_CHECK_TIMEOUT_S, default 1800, bounds the run; WASM_CHECK_STACKS_AFTER_S=N prints the call
// stacks of the page and every worker after N s, for hangs). Usage: node browser-run.mjs WWWROOT MODEL [PROGRAM ARGS...]
import { createServer } from 'node:http';
import { createReadStream, existsSync, mkdtempSync, rmSync, statSync } from 'node:fs';
import { extname, join, normalize } from 'node:path';
import { tmpdir } from 'node:os';
import { spawn, execFileSync } from 'node:child_process';

const [root, model, ...programArgs] = process.argv.slice(2);
const concurrency = Number(process.env.HARDWARE_CONCURRENCY ?? 0);
const timeoutMs = Number(process.env.WASM_CHECK_TIMEOUT_S ?? 1800) * 1000;
const types = {
    '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
    '.json': 'application/json', '.dat': 'application/octet-stream', '.pdb': 'application/octet-stream',
};

const server = createServer((req, res) => {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = path === '/model' ? model : join(root, normalize(path).replace(/^(\.\.[/\\])+/, ''));
    const headers = {
        'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp',
        'Cross-Origin-Resource-Policy': 'same-origin', 'Cache-Control': 'no-store',
    };
    if (!existsSync(file) || !statSync(file).isFile()) {
        res.writeHead(404, headers).end();
        return;
    }
    res.writeHead(200, { ...headers, 'Content-Type': types[extname(file)] ?? 'application/octet-stream', 'Content-Length': statSync(file).size });
    createReadStream(file).pipe(res);
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;

function findChrome() {
    if (process.env.CHROME) {
        return process.env.CHROME;
    }
    for (const name of ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser', 'chrome']) {
        try {
            return execFileSync('sh', ['-c', `command -v ${name}`]).toString().trim();
        } catch {
            // next
        }
    }
    throw new Error('no Chrome / Chromium found (set CHROME)');
}

const profile = mkdtempSync(join(tmpdir(), 'wasm-check-chrome-'));
const chrome = spawn(findChrome(), [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
    '--disable-extensions', '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
    // CI runners (Ubuntu 24.04's AppArmor blocks the user namespaces of Chrome's sandbox): CI=true or WASM_CHECK_NO_SANDBOX=1.
    ...(process.env.CI === 'true' || process.env.WASM_CHECK_NO_SANDBOX === '1' ? ['--no-sandbox'] : []),
    'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe'] });
let exitCode = 1;
function finish(code) {
    exitCode = code;
    server.close();
    // Close Chrome through DevTools (a killed browser leaves helper processes that keep writing into the profile), then delete the
    // profile; kill it when it does not exit within 5 s.
    const kill = setTimeout(() => chrome.kill('SIGKILL'), 5000);
    chrome.once('exit', () => {
        clearTimeout(kill);
        setTimeout(() => {
            rmSync(profile, { recursive: true, force: true });
            process.exit(exitCode);
        }, 300);
    });
    try {
        ws.send(JSON.stringify({ id: nextId++, method: 'Browser.close' }));
    } catch {
        chrome.kill('SIGKILL');
    }
}
const timer = setTimeout(() => {
    console.error(`wasm-check: browser run timed out after ${timeoutMs / 1000} s`);
    finish(1);
}, timeoutMs);

const endpoint = await new Promise((resolve, reject) => {
    let text = '';
    chrome.stderr.on('data', chunk => {
        text += chunk;
        const m = /DevTools listening on (ws:\/\/\S+)/.exec(text);
        if (m) {
            resolve(m[1]);
        }
    });
    chrome.on('exit', code => reject(new Error(`Chrome exited with ${code} before DevTools started: ${text}`)));
});

const ws = new WebSocket(endpoint);
await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
});
let nextId = 1;
const pending = new Map();
function send(method, params = {}, sessionId = undefined) {
    const id = nextId++;
    ws.send(JSON.stringify({ id, method, params, sessionId }));
    return new Promise((resolve, reject) => pending.set(id, { resolve, reject, method }));
}

function text(arg) {
    return arg.value !== undefined ? String(arg.value) : (arg.description ?? arg.unserializableValue ?? `<${arg.type}>`);
}

const sessions = [];
const stacksAfterS = Number(process.env.WASM_CHECK_STACKS_AFTER_S ?? 0);
async function setUpSession(sessionId, isWorker) {
    sessions.push(sessionId);
    const steps = [send('Runtime.enable', {}, sessionId)];
    if (stacksAfterS > 0) {
        steps.push(send('Debugger.enable', {}, sessionId).catch(() => {}));
    }
    if (concurrency > 0) {
        steps.push(send('Emulation.setHardwareConcurrencyOverride', { hardwareConcurrency: concurrency }, sessionId).catch(() => {}));
    }
    steps.push(send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId).catch(() => {}));
    await Promise.all(steps);
    if (isWorker) {
        await send('Runtime.runIfWaitingForDebugger', {}, sessionId).catch(() => {});
    }
}

ws.onmessage = event => {
    const msg = JSON.parse(event.data);
    if (msg.id !== undefined) {
        const p = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) {
            p?.reject(new Error(`${p.method}: ${msg.error.message}`));
        } else {
            p?.resolve(msg.result);
        }
        return;
    }

    if (msg.method === 'Target.attachedToTarget') {
        setUpSession(msg.params.sessionId, true).catch(e => console.error(`wasm-check: worker session: ${e.message}`));
    } else if (msg.method === 'Runtime.consoleAPICalled') {
        const line = msg.params.args.map(text).join(' ');
        console.log(line);
        const m = /^wasm-check: exit (-?\d+)/.exec(line);
        if (m) {
            clearTimeout(timer);
            finish(Number(m[1]));
        }
    } else if (msg.method === 'Debugger.paused') {
        const frames = msg.params.callFrames.slice(0, 40).map(f => '    ' + (f.functionName || '<anonymous>'));
        console.log(`wasm-check: stack of ${msg.sessionId}:\n${frames.join('\n')}`);
        send('Debugger.resume', {}, msg.sessionId).catch(() => {});
    } else if (msg.method === 'Runtime.exceptionThrown') {
        const d = msg.params.exceptionDetails;
        console.error(`wasm-check: uncaught: ${d.exception?.description ?? d.text}`);
    }
};

const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
await setUpSession(sessionId, false);
if (stacksAfterS > 0) {
    // Diagnostics (WASM_CHECK_STACKS_AFTER_S=N): after N s, pause the page and every web worker once and print their call stacks
    // (build with -p:WasmNativeStrip=false for managed method names in AOT frames).
    setTimeout(() => sessions.forEach(id => send('Debugger.pause', {}, id).catch(() => {})), stacksAfterS * 1000);
}
await send('Page.navigate', { url: `${origin}/browser.html?args=${encodeURIComponent(JSON.stringify(programArgs))}` }, sessionId);
