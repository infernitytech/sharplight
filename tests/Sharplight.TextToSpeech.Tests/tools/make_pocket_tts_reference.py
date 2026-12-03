"""Reference of Kyutai's Pocket TTS (the `pocket-tts` package 4.0.1, CPU f32, language "english", a predefined voice of
kyutai/pocket-tts-without-voice-cloning): the chunks and token ids of the text, every flow-LM step's noise, hidden state (out_norm output),
EOS logit and latent, and the audio.

Usage: python make_pocket_tts_reference.py <output dir> [text] [voice] [seed] [temperature] [language or config .yaml] [voice seconds]
A voice ending in .wav is cloned (issue #739; needs weights with the Mimi encoder, e.g. a config whose weights_path is a local copy of the
gated kyutai/pocket-tts file): the recording goes through the package's convert_audio to 24 kHz mono, is cut to [voice seconds] (default 10),
and get_state_for_audio_prompt takes it as a tensor. Then also written:
  voice_24k.bin [samples]       the 24 kHz recording given to get_state_for_audio_prompt (before end_on_pause)
  voice_frames.bin [frames, 1024] the speaker-projected latents (_encode_audio's output, before bos_before_voice)
Writes info.json (chunks: text, token ids, frames, eos_step, frames_after_eos), and per chunk c:
  c{c}_noise.bin [steps, 32]   the noise of every flow-LM call (step 0 is the text prompt's call, whose latent is discarded)
  c{c}_hidden.bin [steps, 1024] the out_norm output of the call's last row
  c{c}_eos.bin [steps]          the out_eos logit of the call's last row
  c{c}_latents.bin [frames, 32] the generated latents (normalized space, as fed back)
  c{c}_audio_full.bin           Mimi decode of the chunk's latents (x std + mean) in one call with a fresh state
and audio.bin: the package's generate_audio output (streamed decode with its 5 ms fade-in per chunk).
"""
import sys, os, json
import numpy as np
import torch

torch.set_num_threads(8)
from pocket_tts import TTSModel
from pocket_tts.models import flow_lm as flow_lm_module
from pocket_tts.models.flow_lm import FlowLMModel, lsd_decode
from pocket_tts.modules.stateful_module import init_states

out = sys.argv[1]
text = sys.argv[2] if len(sys.argv) > 2 else "Hello world. I am Kyutai's Pocket TTS. I'm fast enough to run on small CPUs."
voice = sys.argv[3] if len(sys.argv) > 3 else "alba"
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1234
temperature = float(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
language = sys.argv[6] if len(sys.argv) > 6 else "english"
voice_seconds = float(sys.argv[7]) if len(sys.argv) > 7 else 10.0
os.makedirs(out, exist_ok=True)

if language.endswith(".yaml"):
    model = TTSModel.load_model(config=language, temp=temperature)
else:
    model = TTSModel.load_model(language=language, temp=temperature)
if voice.endswith(".wav"):
    from pathlib import Path
    from pocket_tts.data.audio import audio_read
    from pocket_tts.data.audio_utils import convert_audio

    wav, rate = audio_read(Path(voice))
    wav = convert_audio(wav, rate, model.config.mimi.sample_rate, 1)[..., : int(voice_seconds * model.config.mimi.sample_rate)]
    wav[0].numpy().astype('<f4').tofile(f"{out}/voice_24k.bin")
    encode = model._encode_audio
    frames = []
    model._encode_audio = lambda audio: frames.append(encode(audio)) or frames[-1]
    state = model.get_state_for_audio_prompt(wav)
    frames[0][0].numpy().astype('<f4').tofile(f"{out}/voice_frames.bin")
    print("voice frames", tuple(frames[0].shape))
else:
    state = model.get_state_for_audio_prompt(voice)
calls = []


def forward(self, sequence, text_embeddings, model_state, sampler_decode_steps, temp, noise_clamp, eos_threshold):
    sequence = torch.where(torch.isnan(sequence), self.bos_emb, sequence)
    input_ = self.input_linear(sequence)
    transformer_out = self.backbone(input_, text_embeddings, sequence, model_state=model_state).to(torch.float32)
    transformer_out = transformer_out[:, -1]
    eos_logit = self.out_eos(transformer_out)
    noise = torch.empty(transformer_out.shape[:-1] + (self.ldim,), dtype=transformer_out.dtype)
    torch.nn.init.normal_(noise, mean=0.0, std=temp ** 0.5)
    from functools import partial
    latent = lsd_decode(partial(self.flow_net, transformer_out), noise, sampler_decode_steps)
    calls.append((noise[0].clone(), transformer_out[0].clone(), float(eos_logit[0, 0]), latent[0].clone()))
    return latent, eos_logit > eos_threshold


FlowLMModel.forward = forward
torch.manual_seed(seed)
with torch.no_grad():
    audio = model.generate_audio(state, text)

# Rebuild the chunking the package did, to split the calls per chunk.
from pocket_tts.models.text_chunking import prepare_text_prompt, split_into_best_sentences

tok = model.flow_lm.conditioner.tokenizer
chunks = split_into_best_sentences(tok, text, 50, model.pad_with_spaces_for_short_inputs, remove_semicolons=model.remove_semicolons,
                                   append_terminal_punctuation=model.append_terminal_punctuation, capitalize_first_letter=model.capitalize_first_letter,
                                   replace_characters=model.replace_characters)
info = {"text": text, "voice": os.path.basename(voice), "seed": seed, "temperature": model.temp, "eos_threshold": model.eos_threshold, "sample_rate": model.sample_rate,
        "audio_samples": int(audio.shape[-1]), "chunks": []}
start = 0
for c, chunk in enumerate(chunks):
    prompt, guess = prepare_text_prompt(chunk, model.pad_with_spaces_for_short_inputs, model.remove_semicolons, model.append_terminal_punctuation,
                                        model.capitalize_first_letter, model.replace_characters)
    ids = tok.encode(prompt)
    frames_after_eos = guess + 2
    # The calls of this chunk: the prompt call, then one per generated step until the break (the breaking step's latent is not kept).
    eos_step = None
    step = 0
    latents = []
    i = start + 1
    while i < len(calls):
        noise, hidden, eos, latent = calls[i]
        if eos > model.eos_threshold and eos_step is None and step >= model._MIN_FRAMES_BEFORE_EOS:
            eos_step = step
        if eos_step is not None and step >= eos_step + frames_after_eos:
            i += 1
            break
        latents.append(latent)
        step += 1
        i += 1
    mine = calls[start:i]
    start = i
    np.stack([m[0].numpy() for m in mine]).astype('<f4').tofile(f"{out}/c{c}_noise.bin")
    np.stack([m[1].numpy() for m in mine]).astype('<f4').tofile(f"{out}/c{c}_hidden.bin")
    np.array([m[2] for m in mine], dtype='<f4').tofile(f"{out}/c{c}_eos.bin")
    lat = torch.stack(latents)
    lat.numpy().astype('<f4').tofile(f"{out}/c{c}_latents.bin")
    with torch.no_grad():
        mimi_state = init_states(model.mimi, batch_size=1, sequence_length=lat.shape[0] * 16)
        full = model.mimi.decode_from_latent((lat * model.flow_lm.emb_std + model.flow_lm.emb_mean)[None], mimi_state)[0, 0]
    full.numpy().astype('<f4').tofile(f"{out}/c{c}_audio_full.bin")
    info["chunks"].append({"text": prompt, "ids": ids, "frames": len(latents), "steps": len(mine), "eos_step": eos_step, "frames_after_eos": frames_after_eos})
    print(c, repr(prompt), len(ids), "frames", len(latents), "eos", eos_step)
assert start == len(calls), (start, len(calls))
audio.numpy().astype('<f4').tofile(f"{out}/audio.bin")
json.dump(info, open(f"{out}/info.json", "w"), indent=1)
