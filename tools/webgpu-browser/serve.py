#!/usr/bin/env python3
"""Static file server for the WebGPU browser check (tools/webgpu-browser/run.sh, #2130).

Serves DIR on 127.0.0.1:PORT (wasm with the right MIME type, no caching) and prints every line the page POSTs to /log
on stdout, flushed, so run.sh can follow a headless Chrome run. GET /model/<name> serves files of MODEL_DIR, POST /upload/<name>
stores the body as MODEL_DIR/<name>.
Usage: serve.py DIR PORT [MODEL_DIR]
"""
import functools
import http.server
import os
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.wasm': 'application/wasm', '.js': 'text/javascript',
                      '.mjs': 'text/javascript', '.json': 'application/json'}

    def translate_path(self, path):
        model_dir = os.environ.get('WEBGPU_BROWSER_MODEL_DIR')
        if model_dir and path.startswith('/model/'):
            return os.path.join(model_dir, os.path.basename(path.split('?')[0]))
        return super().translate_path(path)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def do_POST(self):
        model_dir = os.environ.get('WEBGPU_BROWSER_MODEL_DIR')
        if model_dir and self.path.startswith('/upload/'):
            length = int(self.headers.get('Content-Length', 0))
            with open(os.path.join(model_dir, os.path.basename(self.path)), 'wb') as f:
                f.write(self.rfile.read(length))
            self.send_response(204)
            self.end_headers()
            return
        if self.path != '/log':
            self.send_error(404)
            return
        length = int(self.headers.get('Content-Length', 0))
        text = self.rfile.read(length).decode('utf-8', 'replace')
        sys.stdout.write(text + '\n')
        sys.stdout.flush()
        self.send_response(204)
        self.end_headers()

    def log_message(self, format, *args):
        pass


if __name__ == '__main__':
    root, port = sys.argv[1], int(sys.argv[2])
    if len(sys.argv) > 3:
        os.environ['WEBGPU_BROWSER_MODEL_DIR'] = sys.argv[3]
    handler = functools.partial(Handler, directory=root)
    http.server.ThreadingHTTPServer(('127.0.0.1', port), handler).serve_forever()
