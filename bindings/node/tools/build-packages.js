#!/usr/bin/env node
// Builds the npm packages of bindings/node (#2119, docs/node.md "Packages"):
//
//   node tools/build-packages.js platform <sharplight-c-VERSION-RID folder> --out DIR
//       @sharplight/native-<os>-<cpu>: the C API package's lib/ folder (packaging/c-api/package.sh: the library, Slang, linux-x64 /
//       win-x64 also NVRTC and the CUDA headers; not the Windows import library or lib/cmake), its LICENSE, THIRD-PARTY-NOTICES.md and
//       licenses/. Version and runtime come from the package's VERSION file ("0.6.0-alpha.639 linux-x64"). Writes
//       DIR/sharplight-native-<os>-<cpu>-<version>.tgz.
//   node tools/build-packages.js main --version VERSION --out DIR
//       sharplight itself with that version and the five platform packages as optionalDependencies of exactly that version. Writes
//       DIR/sharplight-<version>.tgz.
//
// The version is Nerdbank.GitVersioning's NuGet form (0.6.0-alpha.639, 0.6.2), which is valid semver as it is. Both commands print
// the .tgz path. Node.js 20+ and npm (npm pack); no dependencies.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');

/** Runtime identifier of the C API → npm's process.platform / process.arch (and the libc npm checks on Linux). */
export const PLATFORMS = {
  'linux-x64': { os: 'linux', cpu: 'x64', libc: 'glibc' },
  'linux-arm64': { os: 'linux', cpu: 'arm64', libc: 'glibc' },
  'osx-arm64': { os: 'darwin', cpu: 'arm64' },
  'win-x64': { os: 'win32', cpu: 'x64' },
  'win-arm64': { os: 'win32', cpu: 'arm64' },
};

const SCOPE = '@sharplight';
const LIBRARY_PATTERN = /Sharplight\.Native\.(so|dylib|dll)$/;

export function platformPackageName(rid) {
  const platform = PLATFORMS[rid];
  if (!platform) {
    throw new Error(`no npm package for runtime ${rid} (known: ${Object.keys(PLATFORMS).join(', ')})`);
  }
  return `${SCOPE}/native-${platform.os}-${platform.cpu}`;
}

const SEMVER = /^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$/;

function checkVersion(version) {
  if (!SEMVER.test(version)) {
    throw new Error(`version ${JSON.stringify(version)} is not semver (Nerdbank.GitVersioning's NuGet form, e.g. 0.6.0-alpha.639)`);
  }
  return version;
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function writeJson(file, value) {
  fs.writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`);
}

function pack(folder, out) {
  // npm.cmd on Windows needs a shell; the arguments are fixed / paths without quotes there.
  const stdout = execFileSync('npm', ['pack', '--json', '--pack-destination', out], {
    cwd: folder,
    encoding: 'utf8',
    shell: process.platform === 'win32',
    stdio: ['ignore', 'pipe', 'inherit'],
  });
  const [result] = JSON.parse(stdout);
  return path.join(out, result.filename);
}

function common(main) {
  return {
    license: main.license,
    repository: main.repository,
    homepage: 'https://github.com/infernitytech/sharplight/blob/main/bindings/node/README.md',
    bugs: 'https://github.com/infernitytech/sharplight/issues',
  };
}

export function buildPlatform(source, out) {
  const [version, rid] = fs.readFileSync(path.join(source, 'VERSION'), 'utf8').trim().split(/\s+/);
  checkVersion(version);
  const name = platformPackageName(rid);
  const platform = PLATFORMS[rid];
  const lib = path.join(source, 'lib');
  const files = fs.readdirSync(lib).filter((file) => fs.statSync(path.join(lib, file)).isFile() && !file.endsWith('.lib')).sort();
  if (!files.some((file) => LIBRARY_PATTERN.test(file))) {
    throw new Error(`${lib}: no Sharplight.Native library`);
  }
  const main = readJson(path.join(root, 'package.json'));
  const staging = fs.mkdtempSync(path.join(os.tmpdir(), 'sharplight-npm-'));
  try {
    fs.mkdirSync(path.join(staging, 'lib'));
    for (const file of files) {
      fs.copyFileSync(path.join(lib, file), path.join(staging, 'lib', file));
    }
    const licenseFiles = ['LICENSE', 'THIRD-PARTY-NOTICES.md'].filter((file) => fs.existsSync(path.join(source, file)));
    for (const file of licenseFiles) {
      fs.copyFileSync(path.join(source, file), path.join(staging, file));
    }
    let license = 'MIT AND Apache-2.0 WITH LLVM-exception'; // Sharplight; Slang
    if (fs.existsSync(path.join(source, 'licenses'))) {
      fs.cpSync(path.join(source, 'licenses'), path.join(staging, 'licenses'), { recursive: true });
      if (fs.existsSync(path.join(source, 'licenses', 'LICENSE-NVIDIA-CUDA.txt'))) {
        license += ' AND LicenseRef-NVIDIA-CUDA'; // NVRTC and the CUDA headers (linux-x64, win-x64)
      }
    }
    const manifest = {
      name,
      version,
      description: `The Sharplight C API library (Sharplight.Native) for ${rid}, used by the sharplight package`,
      ...common(main),
      license,
      os: [platform.os],
      cpu: [platform.cpu],
      ...(platform.libc ? { libc: [platform.libc] } : {}),
      files: ['lib/', ...licenseFiles, ...(fs.existsSync(path.join(staging, 'licenses')) ? ['licenses/'] : [])],
      // Required: npm publishes scoped packages as private otherwise.
      publishConfig: { access: 'public' },
    };
    writeJson(path.join(staging, 'package.json'), manifest);
    fs.writeFileSync(
      path.join(staging, 'README.md'),
      `# ${name}\n\nThe native library of [sharplight](https://www.npmjs.com/package/sharplight) for ${rid}: the \`lib/\` folder of the ` +
        `Sharplight C API package \`sharplight-c-${version}-${rid}\` (the library, Slang${license.includes('NVIDIA') ? ', NVRTC and the CUDA headers' : ''}). ` +
        'Install `sharplight`, not this package: npm picks the platform package that matches the machine.\n',
    );
    fs.mkdirSync(out, { recursive: true });
    return pack(staging, path.resolve(out));
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
}

export function buildMain(version, out) {
  checkVersion(version);
  const manifest = readJson(path.join(root, 'package.json'));
  const staging = fs.mkdtempSync(path.join(os.tmpdir(), 'sharplight-npm-'));
  try {
    for (const entry of manifest.files) {
      fs.cpSync(path.join(root, entry), path.join(staging, entry), { recursive: true });
    }
    fs.copyFileSync(path.join(root, '..', '..', 'LICENSE'), path.join(staging, 'LICENSE'));
    manifest.version = version;
    manifest.optionalDependencies = Object.fromEntries(Object.keys(PLATFORMS).map((rid) => [platformPackageName(rid), version]));
    manifest.files = [...manifest.files, 'LICENSE'];
    delete manifest.scripts;
    delete manifest.devDependencies;
    writeJson(path.join(staging, 'package.json'), manifest);
    fs.mkdirSync(out, { recursive: true });
    return pack(staging, path.resolve(out));
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
}

function option(args, name) {
  const index = args.indexOf(name);
  if (index < 0 || index + 1 >= args.length) {
    return null;
  }
  const [, value] = args.splice(index, 2);
  return value;
}

function main(argv) {
  const args = [...argv];
  const out = option(args, '--out') ?? '.';
  const version = option(args, '--version');
  const [command, source] = args;
  if (command === 'platform' && source && args.length === 2 && version === null) {
    console.log(buildPlatform(path.resolve(source), out));
  } else if (command === 'main' && version && args.length === 1) {
    console.log(buildMain(version, out));
  } else {
    console.error('usage: build-packages.js platform <sharplight-c-VERSION-RID folder> [--out DIR]\n       build-packages.js main --version VERSION [--out DIR]');
    return 2;
  }
  return 0;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  process.exitCode = main(process.argv.slice(2));
}
