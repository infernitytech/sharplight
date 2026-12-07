// The default of the `#koffi-addon` import (package.json "imports"): Node.js, Deno and other bundlers load koffi's native module the way
// koffi does it. Bun resolves `#koffi-addon` to koffi-addon-bun.js instead (#2123).
export {};
