#!/usr/bin/env python3
"""End-to-end test of the browser sample (docs/web.md, #2126) in headless Chromium (Playwright).

Serves the published wwwroot and MODEL (as /model.gguf) on localhost, loads the model through the page (download into OPFS, copy into
linear memory), asks a question and checks that tokens stream in while the page's thread keeps rendering frames, asks a follow-up and
checks that it reuses the first turn's KV cache (#2140: its time to first token does not grow with the history), stops a third answer
after its first tokens, then reloads the page and checks that the model now comes from the browser's storage.

Usage: browser-test.py WWWROOT MODEL [--chromium PATH] [--headed]. Needs `pip install playwright` (or `uv run --with playwright`) and a
Chromium (`playwright install chromium`, or --chromium / $CHROMIUM).
"""
import argparse
import functools
import http.server
import json
import os
import sys
import threading
import time

from playwright.sync_api import sync_playwright


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.wasm': 'application/wasm', '.js': 'text/javascript',
                      '.mjs': 'text/javascript', '.json': 'application/json', '.gguf': 'application/octet-stream'}

    def __init__(self, *args, model=None, **kwargs):
        self._model = model
        super().__init__(*args, **kwargs)

    model_requests = 0

    def translate_path(self, path):
        if path.split('?')[0] == '/model.gguf':
            Handler.model_requests += 1
            return self._model
        return super().translate_path(path)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('wwwroot')
    parser.add_argument('model')
    parser.add_argument('--chromium', default=os.environ.get('CHROMIUM'))
    parser.add_argument('--headed', action='store_true')
    parser.add_argument('--timeout', type=float, default=600, help='seconds per step')
    args = parser.parse_args()

    handler = functools.partial(Handler, directory=os.path.abspath(args.wwwroot), model=os.path.abspath(args.model))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}/index.html?model=/model.gguf&autoload=1&context=512'
    timeout = args.timeout * 1000
    failures = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed, executable_path=args.chromium)
        page = browser.new_page()
        page.on('console', lambda m: print(f'browser: {m.text}') if m.type in ('error', 'warning') else None)
        page.on('pageerror', lambda e: print(f'page error: {e}'))
        start = time.time()
        page.goto(url)
        page.wait_for_selector('body[data-state=loaded], body[data-state=error]', timeout=timeout)
        status = page.inner_text('#status')
        print(f'web-sample: load: {status} ({time.time() - start:.1f} s)')
        if page.get_attribute('body', 'data-state') != 'loaded':
            sys.exit(f'web-sample: FAIL, the model did not load: {status}')

        # Frames the page's thread renders while the worker decodes: the UI stays responsive.
        page.evaluate("""() => { window.frames_ = 0; const tick = () => { window.frames_++; requestAnimationFrame(tick); };
                                 requestAnimationFrame(tick); }""")
        page.fill('#temperature', '0')
        page.fill('#maxTokens', '24')
        page.fill('#input', 'What is the capital of France?')
        start = time.time()
        page.click('#send')
        page.wait_for_function("document.querySelector('.assistant')?.textContent.length > 0", timeout=timeout)
        frames_at_first = page.evaluate('window.frames_')
        length_at_first = len(page.inner_text('.assistant'))
        page.wait_for_selector('body[data-state=answered], body[data-state=error]', timeout=timeout)
        elapsed = time.time() - start
        frames = page.evaluate('window.frames_')
        answer = page.inner_text('.assistant')
        stats = page.inner_text('#stats')
        print(f'web-sample: answer: {answer!r}')
        print(f'web-sample: {stats}; {frames} frames rendered in {elapsed:.1f} s ({frames - frames_at_first} after the first token)')
        if not answer.strip():
            failures.append('empty answer')
        if 'Paris' not in answer:
            failures.append('the answer does not name Paris')
        if length_at_first >= len(answer):
            failures.append('the answer arrived in one piece, not streamed')
        if frames < elapsed * 5:
            failures.append(f'the page rendered only {frames} frames in {elapsed:.1f} s while generating')
        first = json.loads(page.get_attribute('body', 'data-stats'))

        # A follow-up: the engine keeps the conversation's KV cache, so only the new turn is prefilled (#2140). Its prompt is longer than
        # the first one, its time to first token is not.
        page.fill('#input', 'And what is the capital of Italy?')
        page.click('#send')
        page.wait_for_function("document.querySelectorAll('.assistant')[1]?.textContent.length > 0", timeout=timeout)
        page.wait_for_selector('body[data-state=answered], body[data-state=error]', timeout=timeout)
        second = json.loads(page.get_attribute('body', 'data-stats') or '{}')
        print(f'web-sample: follow-up: {page.inner_text(".assistant >> nth=1")!r}; {page.inner_text("#stats")}')
        if second.get('promptTokens', 0) <= first['promptTokens']:
            failures.append(f'the follow-up prompt ({second}) is not longer than the first ({first})')
        elif second.get('cachedTokens', 0) < first['promptTokens'] - 1:
            failures.append(f'the follow-up reused {second.get("cachedTokens")} tokens of the history, want at least {first["promptTokens"] - 1}')
        new = second.get('promptTokens', 0) - second.get('cachedTokens', 0)
        # The first turn's prefill is all its prompt; the follow-up's only its new tokens, which are fewer here (a margin for timer noise).
        if new < first['promptTokens'] and second.get('firstTokenMs', 1e9) > first['firstTokenMs'] * 1.25 + 100:
            failures.append(f'the follow-up waited {second.get("firstTokenMs")} ms for its first token, the first turn {first["firstTokenMs"]} ms: '
                            'the history was prefilled again')

        # Stop after the first tokens of a long answer.
        page.fill('#maxTokens', '400')
        page.fill('#input', 'Write a long story about a dragon.')
        page.click('#send')
        page.wait_for_function("document.querySelectorAll('.assistant')[2]?.textContent.length > 8", timeout=timeout)
        page.click('#stop')
        page.wait_for_selector('body[data-state=answered], body[data-state=error]', timeout=timeout)
        stats = page.inner_text('#stats')
        print(f'web-sample: stop: {stats}')
        if '(stopped)' not in stats:
            failures.append(f'Stop did not stop the answer: {stats}')

        # Second visit: the model comes from OPFS.
        downloads = Handler.model_requests
        page.reload()
        page.wait_for_selector('body[data-state=loaded], body[data-state=error]', timeout=timeout)
        statuses = page.evaluate('document.getElementById("status").textContent')
        print(f'web-sample: reload: {statuses}')
        if page.get_attribute('body', 'data-state') != 'loaded':
            failures.append(f'reload failed: {statuses}')
        if downloads != 1 or Handler.model_requests != downloads:
            failures.append(f'the model was requested {Handler.model_requests} times, {downloads} before the reload (want 1, 1)')
        browser.close()

    server.shutdown()
    if failures:
        sys.exit('web-sample: FAIL, ' + '; '.join(failures))
    print('web-sample: OK')


if __name__ == '__main__':
    main()
