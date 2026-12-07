// Node host of the WebAssembly check (tools/wasm-check/run.sh): copies the model file from the host into the runtime's
// in-memory file system (Emscripten MEMFS) and runs Main with its path there and the remaining arguments.
// Usage: node main.mjs MODEL [ARGS...] (from the published wwwroot folder).
import { readFileSync } from 'node:fs';
import { basename } from 'node:path';
import { dotnet } from './_framework/dotnet.js';

const hostPath = process.argv[2];
const target = '/models/' + basename(hostPath);
const { Module } = await dotnet.withApplicationArguments(target, ...process.argv.slice(3)).create();
Module.FS.mkdir('/models');
Module.FS.writeFile(target, readFileSync(hostPath));
await dotnet.run();
