// Compile-only check of index.d.ts (`npx -p typescript tsc -p test/types`): the README's calls must type-check.
import { Engine, PLATFORM_PACKAGE, SharplightError, libraryPath, readWav, type ChatResult } from '../../index.js';

export async function usage(): Promise<void> {
  PLATFORM_PACKAGE satisfies string;
  libraryPath() satisfies string | null;
  const engine = await Engine.create({ logLevel: 'warning', onLog: (level, category, message) => console.log(level, category, message) });
  const devices = await engine.devices();
  devices[0]?.kind satisfies string;
  const fit = await engine.planFit({ path: 'model.gguf', contextLength: 8192 });
  fit.verdict satisfies 'fits' | 'fits_after_unloading' | 'needs_offload' | 'does_not_fit';
  const model = await engine.loadModel({ path: 'model.gguf', device: 'auto', onProgress: (p) => console.log(p.phase, p.completed) });
  const result: ChatResult = await model.chat('Hi', { maxTokens: 16, stop: ['\n'], tools: [{ name: 'weather', parameters: { type: 'object' } }], toolChoice: { name: 'weather' } });
  console.log(result.toolCalls[0]?.arguments);
  await model.chat([{ role: 'user', content: [{ type: 'text', text: 'What is this?' }, { type: 'image', path: 'cat.jpg' }] }]);
  const stream = model.stream([{ role: 'system', content: 'Be terse.' }, 'Tell me a story.'], { signal: AbortSignal.timeout(1000) });
  for await (const piece of stream) {
    process.stdout.write(piece);
  }
  (await stream.result).generatedTokens satisfies number;
  const recognizer = await engine.loadModel({ path: 'whisper.gguf', task: 'speech-recognition' });
  (await recognizer.transcribe(await readWav('a.wav'), { language: 'en' })).segments[0]?.startMs satisfies number | undefined;
  (await model.embed(['a', 'b'], { query: true })).embeddings[0] satisfies Float32Array | undefined;
  (await model.rerank('q', ['a'])).ranking satisfies number[];
  (await model.synthesizeSpeech('Hi', { onAudio: (chunk) => chunk.samples })).samples satisfies Float32Array;
  try {
    await model.chat('Hi');
  } catch (error) {
    if (error instanceof SharplightError && error.status === 'cancelled') {
      return;
    }
  }
  await engine.close();
}
