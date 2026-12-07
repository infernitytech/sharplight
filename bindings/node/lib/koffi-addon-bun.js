// Bun only (the "bun" condition of the `#koffi-addon` import in package.json; Node.js and Deno load koffi-addon.js): koffi's native module
// in `bun build --compile` executables (#2123).
//
// koffi 3 finds its `.node` file through createRequire(import.meta.url) with a package name computed at run time (@koromix/koffi-<os>-<cpu>),
// which Bun's bundler cannot follow, so the addon is not embedded and koffi fails in the executable with "Cannot find the native Koffi
// module". The literal requires below can be followed: `bun build --compile` defines process.platform / process.arch for its --target, drops
// the other branches and embeds the matching `.node` file (from the @koromix/koffi-<os>-<cpu> package in node_modules; for another target,
// install that package too, e.g. `bun install --os=linux --cpu=x64`). koffi has no hook for a preloaded addon, so koffi's own
// require('@koromix/koffi-<os>-<cpu>') is answered through Module._resolveFilename with the embedded file, only where it fails otherwise —
// in `bun app.js` and `bun test` koffi resolves its package as before. This module runs before koffi (lib/native.js imports it first).
import Module from 'node:module';
import process from 'node:process';

let addon = null;
try {
  if (process.platform === 'darwin' && process.arch === 'arm64') {
    addon = require('@koromix/koffi-darwin-arm64/darwin_arm64/koffi.node');
  } else if (process.platform === 'darwin' && process.arch === 'x64') {
    addon = require('@koromix/koffi-darwin-x64/darwin_x64/koffi.node');
  } else if (process.platform === 'win32' && process.arch === 'x64') {
    addon = require('@koromix/koffi-win32-x64/win32_x64/koffi.node');
  } else if (process.platform === 'win32' && process.arch === 'arm64') {
    addon = require('@koromix/koffi-win32-arm64/win32_arm64/koffi.node');
  } else if (process.platform === 'linux' && process.arch === 'x64') {
    // glibc first (bun-linux-x64), then musl (bun-linux-x64-musl): a build for either target embeds both.
    try {
      addon = require('@koromix/koffi-linux-x64/linux_x64/koffi.node');
    } catch {
      addon = require('@koromix/koffi-linux-x64/musl_x64/koffi.node');
    }
  } else if (process.platform === 'linux' && process.arch === 'arm64') {
    try {
      addon = require('@koromix/koffi-linux-arm64/linux_arm64/koffi.node');
    } catch {
      addon = require('@koromix/koffi-linux-arm64/musl_arm64/koffi.node');
    }
  }
} catch {
  // Not installed (or not loadable here): koffi reports it with its own message.
}

const request = `@koromix/koffi-${process.platform}-${process.arch}`;
const filename = addon && Object.keys(require.cache).find((key) => require.cache[key]?.exports === addon);
if (filename) {
  const resolve = Module._resolveFilename;
  Module._resolveFilename = function resolveKoffi(specifier, ...rest) {
    try {
      return resolve.call(this, specifier, ...rest);
    } catch (error) {
      if (specifier === request) {
        return filename;
      }
      throw error;
    }
  };
}
