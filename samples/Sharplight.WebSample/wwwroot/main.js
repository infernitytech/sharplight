// The page of the browser sample (docs/web.md, #2126). Everything heavy runs in worker.js; this thread only renders. `?model=<url>` preselects
// a model URL, `?autoload=1` loads it at once, `?context=<tokens>` sets the context length (default 2048).
const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const contextLength = Number(params.get('context')) || 2048;
const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
const history = [];
let answer = null;
let answerText = '';

if (params.get('model')) {
    $('url').value = params.get('model');
}

function modelName(url) {
    return decodeURIComponent(new URL(url, location.href).pathname.split('/').pop() || 'model.gguf');
}

function setBusy(busy) {
    for (const id of ['load', 'file', 'forget', 'send']) {
        $(id).disabled = busy;
    }

    $('stop').disabled = !busy || answer === null;
}

function addMessage(role, text) {
    const element = document.createElement('div');
    element.className = `message ${role}`;
    element.textContent = text;
    $('messages').append(element);
    element.scrollIntoView({ block: 'end' });
    return element;
}

worker.onmessage = ({ data }) => {
    switch (data.type) {
        case 'ready':
            $('status').textContent = 'Runtime ready. Load a model.';
            setBusy(false);
            if (params.get('autoload') === '1') {
                $('load').click();
            }

            break;
        case 'status':
            $('status').textContent = data.text;
            break;
        case 'progress': {
            const progress = $('progress');
            progress.hidden = false;
            progress.value = data.total ? data.loaded / data.total : 0;
            const what = data.phase === 'download' ? 'Downloaded' : 'Copied into memory';
            $('status').textContent = `${what} ${(data.loaded / 1024 ** 2).toFixed(0)}` +
                (data.total ? ` of ${(data.total / 1024 ** 2).toFixed(0)} MiB` : ' MiB');
            break;
        }
        case 'loaded':
            $('progress').hidden = true;
            $('status').textContent = `${data.info.name} loaded in ${(data.info.loadMs / 1000).toFixed(1)} s on ${data.info.device}, ` +
                `${(data.info.memoryBytes / 1024 ** 2).toFixed(0)} MiB of WebAssembly memory` +
                (data.info.chatTemplate ? '' : ' (no chat template: plain prompts)');
            $('chat').hidden = false;
            setBusy(false);
            document.body.dataset.state = 'loaded';
            break;
        case 'token':
            answerText += data.text;
            answer.textContent = answerText;
            break;
        case 'done': {
            const s = data.stats;
            history.push({ role: 'assistant', content: answerText });
            $('stats').textContent = `${s.promptTokens} prompt tokens (${s.cachedTokens} from earlier turns), ${s.tokens} generated, ` +
                `first token after ${s.firstTokenMs} ms, ` +
                `${s.decodeTokensPerSecond} tokens/s${s.stopped ? ' (stopped)' : ''}`;
            document.body.dataset.stats = JSON.stringify(s);
            answer = null;
            setBusy(false);
            document.body.dataset.state = 'answered';
            break;
        }
        case 'error':
            $('progress').hidden = true;
            $('status').textContent = `Error: ${data.message}`;
            answer = null;
            setBusy(false);
            document.body.dataset.state = 'error';
            break;
    }
};

$('load').onclick = () => {
    const url = $('url').value.trim();
    setBusy(true);
    document.body.dataset.state = 'loading';
    navigator.storage?.persist?.();  // ask the browser not to evict the cached model under storage pressure
    worker.postMessage({ type: 'load', url, name: modelName(url), contextLength });
};

$('file').onchange = () => {
    const file = $('file').files[0];
    if (file) {
        setBusy(true);
        worker.postMessage({ type: 'loadFile', file, contextLength });
    }
};

$('forget').onclick = () => worker.postMessage({ type: 'forget', name: modelName($('url').value.trim()) });

$('prompt').onsubmit = event => {
    event.preventDefault();
    const text = $('input').value.trim();
    if (!text) {
        return;
    }

    history.push({ role: 'user', content: text });
    addMessage('user', text);
    $('input').value = '';
    answerText = '';
    answer = addMessage('assistant', '');
    setBusy(true);
    document.body.dataset.state = 'generating';
    worker.postMessage({
        type: 'chat',
        messages: history,
        maxTokens: Number($('maxTokens').value) || 256,
        temperature: Number($('temperature').value),
    });
};

$('input').onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        $('prompt').requestSubmit();
    }
};

$('stop').onclick = () => worker.postMessage({ type: 'stop' });

$('clear').onclick = () => {
    history.length = 0;
    $('messages').replaceChildren();
    $('stats').textContent = '';
};
