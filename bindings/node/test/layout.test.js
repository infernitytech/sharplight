// The struct layouts of lib/native.js against sharplight.h: a C program prints every struct's size and field offsets (needs `cc`).
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { STRUCTS } from '../lib/native.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const header = path.resolve(here, '../../../src/Sharplight.Native/include');
const compiler = process.env.CC || 'cc';

function hasCompiler() {
  try {
    execFileSync(compiler, ['--version'], { stdio: 'ignore' });
    return fs.existsSync(path.join(header, 'sharplight.h'));
  } catch {
    return false;
  }
}

test('every mirrored struct has the size and offsets of sharplight.h', { skip: !hasCompiler() && `no ${compiler} or no header` }, () => {
  const lines = ['#include <stddef.h>', '#include <stdio.h>', '#include "sharplight.h"', 'int main(void) {'];
  for (const [name, type] of Object.entries(STRUCTS)) {
    lines.push(`  printf("${name} %zu\\n", sizeof(${name}));`);
    for (const field of Object.keys(type.members)) {
      lines.push(`  printf("${name}.${field} %zu\\n", offsetof(${name}, ${field}));`);
    }
  }
  lines.push('  return 0;', '}');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sharplight-node-layout-'));
  try {
    const source = path.join(dir, 'layout.c');
    const program = path.join(dir, 'layout');
    fs.writeFileSync(source, lines.join('\n'));
    execFileSync(compiler, ['-I', header, '-o', program, source]);
    const expected = new Map(
      execFileSync(program, { encoding: 'utf8' })
        .trim()
        .split('\n')
        .map((line) => line.split(' ')),
    );
    for (const [name, type] of Object.entries(STRUCTS)) {
      assert.equal(type.size, Number(expected.get(name)), `sizeof(${name})`);
      for (const [field, member] of Object.entries(type.members)) {
        assert.equal(member.offset, Number(expected.get(`${name}.${field}`)), `offsetof(${name}, ${field})`);
      }
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
