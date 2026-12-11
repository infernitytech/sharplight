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
  const result: ChatResult = await model.chat('Hi', {
    maxTokens: 16,
    stop: ['\n'],
    tools: [{ name: 'weather', parameters: { type: 'object' } }],
    toolChoice: { name: 'weather' },
  });
  console.log(result.toolCalls[0]?.arguments);
  await model.chat([
    {
      role: 'user',
      content: [
        { type: 'text', text: 'What is this?' },
        { type: 'image', path: 'cat.jpg' },
        { type: 'image', path: 'page.png', detail: 'low' },
        { type: 'image', path: 'page.png', maxTokens: 512 },
      ],
    },
  ]);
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
  const live = await recognizer.transcribeLive({ language: 'en', onUpdate: (u) => u.kind satisfies 'partial' | 'final' });
  await live.push({ samples: new Float32Array(1600), sampleRate: 16000 });
  (await live.finish()) satisfies string;
  const conversation = await model.converse({ seed: 1 });
  void conversation.push(await readWav('a.wav'));
  void conversation.finish();
  for await (const event of conversation) {
    if (event.type === 'audio') {
      event.samples satisfies Float32Array;
    }
  }
  await model.chat([{ role: 'user', content: [{ type: 'video', frames: [{ width: 2, height: 2, pixels: new Uint8Array(12) }], fps: 2 }] }]);
  (await model.embed('a', { output: new Float32Array(1024) })).embeddings[0] satisfies Float32Array | undefined;
  const colbert = await model.embedMultiVector(['a', 'b'], { document: true, output: (bytes) => new Float32Array(bytes / 4) });
  colbert.texts[0]?.vectors satisfies Float32Array | undefined;
  (await model.embedSparse('a', { maxEntries: 8 })).vectors[0]?.weights satisfies Float32Array | undefined;
  (await model.classifyZeroShot('a', ['x', 'y'], { multiLabel: true })).texts[0]?.labels[0]?.label satisfies string | undefined;
  (await model.classifyTokens('a', { aggregation: 'none', ignoreLabels: [] })).texts[0]?.entities[0]?.tokenIndex satisfies
    number | undefined;
  (await model.extractEntities(['a'], ['person'], { threshold: 0.3 })).texts[0]?.entities[0]?.text satisfies string | undefined;
  (await model.scoreSpans(['ctx', ['x', 'option'], { text: 'q', role: 'question', kind: 'choice' }])).bestOptions satisfies number[];
  const decisions = await model.decide('state', [
    { id: 'bug', kind: 'binary', instructions: 'Is it a bug?' },
    { id: 'u', kind: 'score', instructions: 'Urgent?', options: ['no', 'yes'] },
  ]);
  decisions.answers[0]?.probabilityTrue satisfies number | null | undefined;
  (await model.forecast([1, 2, 3], { horizon: 4, quantileLevels: [0.5], seed: 1n })).forecasts[0]?.quantiles[0] satisfies
    Float32Array | undefined;
  const vad = await model.detectVoice(await readWav('a.wav'), { speechPadMs: 0, signal: AbortSignal.timeout(1000) });
  vad.segments[0]?.startFrame satisfies number | undefined;
  vad.probabilities satisfies Float32Array;
  (await model.embedAudio({ samples: new Float32Array(16000), sampleRate: 16000 }, { longAudio: 'average' })).embeddings[0] satisfies
    Float32Array | undefined;
  (await model.embedAudioText(['a dog barking'])).dimensions satisfies number;
  const vadStream = await model.createVoiceActivityStream(16000);
  (await vadStream.info()).frameMs satisfies number;
  (await vadStream.push(new Float32Array(512))) satisfies Float32Array;
  (await vadStream.flush()) satisfies Float32Array;
  await vadStream.close();
  (await model.classifyAudio(await readWav('a.wav'), ['a dog barking'], { topK: 1 })).labels[0]?.score satisfies number | undefined;
  (await model.identifyLanguage(await readWav('a.wav'), { candidates: ['en', 'de'], topK: 1 })).language satisfies string | null;
  (await model.separateAudio(await readWav('a.wav'), { overlap: 0.25, onProgress: (p) => p.fraction })).stems[0]?.name satisfies
    string | undefined;
  const codes = await model.encodeAudio(await readWav('a.wav'), { codebooks: 4 });
  codes.codes satisfies Int32Array;
  const decoded = await model.decodeAudio(codes, { output: new Float32Array(48000) });
  decoded.samples satisfies Float32Array;
  decoded.seed satisfies number | bigint;
  await model.decodeAudio({ codes: [1, 2, 3, 4], codebooks: 2, frames: 2 });
  (await model.generateMusic('lo-fi beat', { durationMs: 1000, seed: 1, onAudio: (chunk) => chunk.samples })).frames satisfies number;
  (await model.generateAudio('rain', { steps: 3, onProgress: (p) => p.step })).durationMs satisfies number;
  const picture = { width: 2, height: 2, pixels: new Uint8Array(12) };
  (await model.classifyImage(picture, { topK: 3, candidates: ['a cat'] })).labels[0]?.label satisfies string | undefined;
  (await model.embedImages([picture], { normalize: false })).embeddings[0] satisfies Float32Array | undefined;
  (await model.embedImageTexts('a cat')).dimensions satisfies number;
  (await model.detectObjects(picture, { scoreThreshold: 0.3, masks: false })).objects[0]?.box satisfies number[] | undefined;
  (await model.estimateDepth(picture, { modelSize: true })).values satisfies Float32Array;
  const segmented = await model.segmentImage(picture, {
    points: [
      [1, 1],
      [0, 0, false],
    ],
    box: [0, 0, 2, 2],
    singleMask: true,
  });
  segmented.masks[0]?.mask.pixels satisfies Uint8Array | undefined;
  const encoded = await model.encodeImage(picture);
  (await encoded.size()).width satisfies number;
  (await encoded.segment({ points: [{ x: 1, y: 1 }] })).objectScore satisfies number;
  await encoded.close();
  (await model.segmentSemantic(picture, { logits: true })).classes satisfies Int32Array;
  (await model.recognizeText(picture, { mode: 'ocr' })).regions[0]?.box?.x satisfies number | undefined;
  (await model.upscaleImage(picture, { tileSize: 64, output: new Uint8Array(1) })).image.pixels satisfies Uint8Array;
  const painter = await engine.loadModel({ path: 'flux.slm', task: 'image-generation' });
  const painted = await painter.generateImage('a cat', {
    width: 64,
    seed: 7n,
    previewInterval: 1,
    controls: [{ mode: 1, scale: 0.5 }],
    onProgress: (p) => p.previews[0]?.pixels satisfies Uint8Array | undefined,
  });
  painted.images[0]?.pixels satisfies Uint8Array | undefined;
  (await painter.imageGenerationInfo()).controlModes satisfies number[];
  const clip = await painter.generateVideo('a cat', { frames: 5, tiledDecode: false });
  clip.audio?.samples satisfies Float32Array | undefined;
  (await painter.enhanceVideo(clip, { colorCorrection: 'wavelet' })).frames.length satisfies number;
  (await painter.generateMesh({ image: painted.images[0]!, side: 'front' }, { glb: true })).glb satisfies Uint8Array | null;
  try {
    await model.chat('Hi');
  } catch (error) {
    if (error instanceof SharplightError && error.status === 'cancelled') {
      return;
    }
  }
  await engine.close();
}
