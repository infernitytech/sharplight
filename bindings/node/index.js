/* @ts-self-types="./index.d.ts" */
// Sharplight for Node.js: the C API (the NativeAOT library Sharplight.Native) through koffi. bindings/node/README.md is the guide.
export { Engine, defaultStorageRoot } from './lib/engine.js';
export { Model } from './lib/model.js';
export { ChatStream } from './lib/chat.js';
export { LiveTranscription, SpeechConversation } from './lib/sessions.js';
export { SharplightError } from './lib/errors.js';
export { readWav, parseWav, writeWav, encodeWav } from './lib/wav.js';
export { ABI_VERSION, PLATFORM_PACKAGE, abiVersion, libraryAvailable, libraryPath, loadLibrary, version } from './lib/native.js';
export { EncodedImage } from './lib/vision.js';
export { VoiceActivityStream } from './lib/audio-tasks.js';
