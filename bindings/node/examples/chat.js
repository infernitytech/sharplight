// node examples/chat.js <model.gguf> [device]: a streamed answer, then a JSON-schema answer. Ctrl+C cancels the running request.
import process from 'node:process';

import { Engine } from '../index.js';

const [file, device = 'auto'] = process.argv.slice(2);
if (!file) {
  console.error('usage: node examples/chat.js <model.gguf> [device]');
  process.exit(2);
}

const controller = new AbortController();
process.once('SIGINT', () => controller.abort());

const engine = await Engine.create({ logLevel: 'warning' });
try {
  const model = await engine.loadModel({
    path: file,
    device,
    onProgress: (p) => p.phase === 'ready' && console.error(`loaded on ${p.device ?? device}`),
  });

  const stream = model.stream(
    [{ role: 'system', content: 'You are a helpful assistant.' }, 'Tell me a short story about a lighthouse.'],
    { maxTokens: 256, temperature: 0.7, signal: controller.signal },
  );
  for await (const piece of stream) {
    process.stdout.write(piece);
  }
  const result = await stream.result;
  console.log(`\n\n${result.generatedTokens} tokens, ${(result.generatedTokens / (result.decodeMs / 1000)).toFixed(1)} tokens/s`);

  const schema = { type: 'object', properties: { city: { type: 'string' }, country: { type: 'string' } }, required: ['city', 'country'] };
  const answer = await model.chat('Name a large city.', { jsonSchema: schema, maxTokens: 64, temperature: 0, signal: controller.signal });
  console.log(JSON.parse(answer.text));
} catch (error) {
  if (error.name !== 'AbortError') {
    throw error;
  }
  console.error('\ncancelled');
} finally {
  await engine.close();
}
