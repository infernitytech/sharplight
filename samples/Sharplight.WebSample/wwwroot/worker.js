// The engine's web worker (docs/web.md, #2126): starts the .NET WebAssembly runtime, gets a GGUF model into its linear memory and runs
// WebChat's [JSExport] methods, so the page's thread never blocks on a load or a decode step.
//
// Model bytes take one copy in linear memory: WebChat.AllocateModel reserves the file's size, the bytes are streamed there from the origin
// private file system (OPFS; downloaded once with fetch), from Cache Storage where OPFS is missing, or from a file the user picked, and a
// file node of the runtime's in-memory file system (Emscripten MEMFS) gets that memory as its contents. The GGUF importer memory-maps the
// file; MEMFS maps a shared read-only mapping of a file whose contents live in linear memory in place (no copy), so the weights are not
// duplicated. The JavaScript heap holds one chunk at a time.
//
// Messages from the page: {type: 'load', url, name, contextLength}, {type: 'loadFile', file, contextLength}, {type: 'chat', messages,
// maxTokens, temperature}, {type: 'stop'}, {type: 'forget', name}. Messages to the page: {type: 'status', text}, {type: 'progress', loaded,
// total, phase}, {type: 'loaded', info}, {type: 'token', text}, {type: 'done', stats}, {type: 'error', message}.
import { dotnet } from './_framework/dotnet.js';

const modelDirectory = '/models';
const chunkBytes = 16 << 20;
let modelPath = null;

const post = (type, data = {}) => postMessage({ type, ...data });

const runtime = (async () => {
    const api = await dotnet.create();
    api.setModuleImports('sharplight-web', { onToken: text => post('token', { text }) });
    const exports = await api.getAssemblyExports(api.getConfig().mainAssemblyName);
    return { Module: api.Module, chat: exports.Sharplight.WebSample.WebChat };
})();

// Copies a model of `size` bytes into fresh linear memory chunk by chunk and exposes it as `/models/<name>`. `read(target, offset)` fills the
// view `target` (a slice of linear memory) with the file's bytes from `offset` on; it may return a promise.
async function placeModel(name, size, read) {
    const { Module, chat } = await runtime;
    unloadModel(Module, chat);
    if (size > 4 * 1024 ** 3 - (256 << 20)) {
        throw new Error(`The model is ${(size / 1024 ** 3).toFixed(2)} GiB; wasm32 linear memory holds at most 4 GiB including the KV cache and the runtime.`);
    }

    const pointer = chat.AllocateModel(size);
    for (let offset = 0; offset < size; offset += chunkBytes) {
        const length = Math.min(chunkBytes, size - offset);
        // Module.HEAPU8 is replaced when the memory grows; nothing allocates during the copy, but take the current view each time.
        await read(Module.HEAPU8.subarray(pointer + offset, pointer + offset + length), offset);
        post('progress', { loaded: offset + length, total: size, phase: 'memory' });
    }

    const FS = Module.FS;
    FS.mkdirTree(modelDirectory);
    const path = `${modelDirectory}/${name}`;
    FS.writeFile(path, new Uint8Array(0));
    const node = FS.lookupPath(path).node;
    // A getter, not a fixed view: growing the memory detaches the old buffer, and MEMFS maps in place only when the contents are a view of
    // the current one.
    Object.defineProperty(node, 'contents', {
        configurable: true,
        get: () => Module.HEAPU8.subarray(pointer, pointer + size),
        set: () => { throw new Error(`${path} is read-only`); },
    });
    node.usedBytes = size;
    modelPath = path;
    return path;
}

function unloadModel(Module, chat) {
    if (modelPath !== null) {
        Module.FS.unlink(modelPath);
        modelPath = null;
    }

    chat.Unload();
}

// A placeModel reader over a ReadableStream (consecutive targets), keeping at most one network chunk around.
function streamReader(stream) {
    const reader = stream.getReader();
    let pending = null;
    let pendingOffset = 0;
    return async target => {
        let filled = 0;
        while (filled < target.length) {
            if (pending === null || pendingOffset === pending.length) {
                const { value, done } = await reader.read();
                if (done) {
                    throw new Error('The model file ended early.');
                }

                pending = value;
                pendingOffset = 0;
            }

            const n = Math.min(target.length - filled, pending.length - pendingOffset);
            target.set(pending.subarray(pendingOffset, pendingOffset + n), filled);
            filled += n;
            pendingOffset += n;
        }
    };
}

async function opfsRoot() {
    try {
        return await navigator.storage.getDirectory();
    } catch {
        return null;
    }
}

// The model file in OPFS, downloaded first if it is missing or incomplete. A `<name>.size` marker is written after the last byte, so an
// interrupted download starts over instead of loading a truncated file. Returns an open sync access handle (workers only).
async function opfsModel(root, url, name) {
    const fileHandle = await root.getFileHandle(name, { create: true });
    const access = await fileHandle.createSyncAccessHandle();
    try {
        let expected = -1;
        try {
            const marker = await (await root.getFileHandle(`${name}.size`)).getFile();
            expected = Number(await marker.text());
        } catch {
            // no marker: not downloaded yet
        }

        if (expected > 0 && access.getSize() === expected) {
            post('status', { text: `${name} from the browser's storage (${mib(expected)})` });
            return access;
        }

        post('status', { text: `Downloading ${url}` });
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`${url}: HTTP ${response.status}`);
        }

        const total = Number(response.headers.get('content-length')) || 0;
        access.truncate(0);
        const reader = response.body.getReader();
        let at = 0;
        for (;;) {
            const { value, done } = await reader.read();
            if (done) {
                break;
            }

            access.write(value, { at });
            at += value.length;
            post('progress', { loaded: at, total, phase: 'download' });
        }

        access.flush();
        const markerAccess = await (await root.getFileHandle(`${name}.size`, { create: true })).createSyncAccessHandle();
        markerAccess.truncate(0);
        markerAccess.write(new TextEncoder().encode(String(at)), { at: 0 });
        markerAccess.close();
        return access;
    } catch (e) {
        access.close();
        throw e;
    }
}

async function loadFromUrl(url, name, contextLength) {
    const root = await opfsRoot();
    let path;
    if (root !== null && 'createSyncAccessHandle' in FileSystemFileHandle.prototype) {
        const access = await opfsModel(root, url, name);
        try {
            path = await placeModel(name, access.getSize(), (target, offset) => {
                if (access.read(target, { at: offset }) !== target.length) {
                    throw new Error('The cached model file is shorter than recorded.');
                }
            });
        } finally {
            access.close();
        }
    } else {
        // No OPFS (e.g. some private browsing modes): Cache Storage when there is one (secure contexts), else a plain download each time.
        let response = null;
        const cache = typeof caches === 'undefined' ? null : await caches.open('sharplight-models');
        if (cache !== null) {
            response = await cache.match(url);
        }

        if (!response) {
            post('status', { text: `Downloading ${url}` });
            response = await fetch(url);
            if (!response.ok) {
                throw new Error(`${url}: HTTP ${response.status}`);
            }

            if (cache !== null) {
                await cache.put(url, response.clone());
            }
        }

        let size = Number(response.headers.get('content-length')) || 0;
        let body = response.body;
        if (size === 0) {
            const bytes = new Uint8Array(await response.arrayBuffer());
            size = bytes.length;
            body = new Blob([bytes]).stream();
        }

        path = await placeModel(name, size, streamReader(body));
    }

    return path;
}

async function load(path, contextLength) {
    const { Module, chat } = await runtime;
    post('status', { text: 'Loading the model' });
    const info = JSON.parse(await chat.LoadAsync(path, contextLength));
    info.memoryBytes = Module.HEAPU8.length;  // linear memory after the load: the model once, the KV cache, the runtime
    post('loaded', { info });
}

function mib(bytes) {
    return `${(bytes / 1024 ** 2).toFixed(0)} MiB`;
}

let queue = Promise.resolve();

onmessage = event => {
    const message = event.data;
    if (message.type === 'stop') {
        // Handled at once: the running answer checks it between tokens.
        runtime.then(({ chat }) => chat.Stop());
        return;
    }

    queue = queue.then(async () => {
        try {
            switch (message.type) {
                case 'load':
                    await load(await loadFromUrl(message.url, message.name, message.contextLength), message.contextLength);
                    break;
                case 'loadFile':
                    post('status', { text: `Reading ${message.file.name}` });
                    await load(await placeModel(message.file.name, message.file.size, streamReader(message.file.stream())), message.contextLength);
                    break;
                case 'chat': {
                    const { chat } = await runtime;
                    const stats = JSON.parse(await chat.ChatAsync(JSON.stringify(message.messages), message.maxTokens, message.temperature));
                    post('done', { stats });
                    break;
                }
                case 'forget': {
                    const root = await opfsRoot();
                    for (const entry of [message.name, `${message.name}.size`]) {
                        await root?.removeEntry(entry).catch(() => {});
                    }

                    post('status', { text: `Removed ${message.name} from the browser's storage` });
                    break;
                }
                default:
                    throw new Error(`Unknown message ${message.type}`);
            }
        } catch (e) {
            post('error', { message: e?.message ?? String(e) });
        }
    });
};

runtime.then(() => post('ready'), e => post('error', { message: `The runtime did not start: ${e?.message ?? e}` }));
