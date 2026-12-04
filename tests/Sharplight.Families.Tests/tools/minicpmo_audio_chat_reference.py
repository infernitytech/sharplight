"""Greedy audio chat with openbmb's own MiniCPM-o remote code (MiniCPMO.chat, float32 on the CPU): the reference of MiniCpmoAudioChatTests (#777, 2.6: #847).

usage: python minicpmo_audio_chat_reference.py <MiniCPM-o-4_5 or MiniCPM-o-2_6 dir> <out-dir> <name>=<a.wav>[+<b.wav>...] ...

Each case concatenates its 16 kHz mono recordings (one recording; over 30 s it is encoded as batched 30-s windows) and asks
chat() the README's ASR question with the recording after the text, plain greedy (num_beams 1, no repetition penalty), thinking off (chat()'s defaults: use_tts_template, so the
prompt ends in <|tts_bos|>). Writes <out-dir>/<name>.wav (the recording) and <name>.json: the prompt ids, the generated ids, the answer
and the audio embeddings' shape and first values. Run it sandboxed: env -i HOME=$HOME HF_HUB_OFFLINE=1 <venv>/bin/python ... (needs
torch, transformers 4.51 for 4.5 / 4.44.2 for 2.6, librosa, soundfile; ~40 GB RAM).

MiniCPM-o 2.6's chat() differs (#847): greedy is sampling=False (+ num_beams 1, repetition_penalty 1.0; there is no do_sample / enable_thinking),
its defaults are chunk_input=True (one <|audio_start|> <unk> x rows <|audio_end|> group per second of audio) and, with audio, its built-in tts
template (no system prompt, generation prompt <|im_start|>assistant\n<|spk_bos|><|spk|><|spk_eos|><|tts_bos|>); it stops at <|im_end|> and drops
<|tts_eos|> from the answer.
"""
import inspect, json, os, sys
import numpy as np, soundfile as sf, torch
from transformers import AutoModel, AutoTokenizer, AutoProcessor

model_dir, out_dir = sys.argv[1:3]
QUESTION = "Please listen to the audio snippet carefully and transcribe the content.\n"
MAX_NEW = int(os.environ.get("MINICPMO_MAX_NEW", "96"))
torch.set_grad_enabled(False)
os.makedirs(out_dir, exist_ok=True)
model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa",
                                  init_vision=False, init_audio=True, init_tts=False).eval()
tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
captured = {}
generate = model.generate


def capture(*args, **kwargs):
    captured["input_ids"] = kwargs["input_ids"][0].tolist()
    res, outputs = generate(*args, **kwargs)
    captured["sequences"] = outputs.sequences[0].tolist()
    return res, outputs


model.generate = capture
embeds = {}
get_audio_embedding = model.get_audio_embedding


def capture_embedding(data, *args, **kwargs):
    e = get_audio_embedding(data, *args, **kwargs)
    embeds["rows"] = torch.cat(e[0]).float().numpy()
    return e


model.get_audio_embedding = capture_embedding
for case in sys.argv[3:]:
    name, files = case.split("=", 1)
    parts = []
    for f in files.split("+"):
        wav, sr = sf.read(f, dtype="float32")
        assert sr == 16000 and wav.ndim == 1, f
        parts.append(wav)
    audio = np.concatenate(parts)
    sf.write(os.path.join(out_dir, name + ".wav"), audio, 16000, subtype="FLOAT")
    msgs = [{"role": "user", "content": [QUESTION, audio]}]
    # do_sample=False alone is 3-beam search with repetition_penalty 1.2 (prepare_generation_config): ask for plain greedy.
    if "enable_thinking" in inspect.signature(model.chat).parameters or "sampling" not in inspect.signature(model.chat).parameters:
        answer = model.chat(msgs=msgs, tokenizer=tokenizer, processor=processor, do_sample=False, num_beams=1, repetition_penalty=1.0,
                            max_new_tokens=MAX_NEW, enable_thinking=False, generate_audio=False)
    else:  # MiniCPM-o 2.6: sampling=False is 3-beam search with repetition_penalty 1.2 unless overridden.
        answer = model.chat(msgs=msgs, tokenizer=tokenizer, processor=processor, sampling=False, num_beams=1, repetition_penalty=1.0,
                            max_new_tokens=MAX_NEW, generate_audio=False)
    rows = embeds["rows"]
    result = {
        "question": QUESTION,
        "samples": int(audio.shape[0]),
        "prompt_ids": captured["input_ids"],
        "prompt_text": tokenizer.decode(captured["input_ids"]),
        "generated_ids": captured["sequences"],
        "answer": answer,
        "audio_rows": int(rows.shape[0]),
        "audio_width": int(rows.shape[1]),
        "audio_first": rows[0, :8].tolist(),
        "audio_last": rows[-1, :8].tolist(),
    }
    rows.astype("<f4").tofile(os.path.join(out_dir, name + ".audio.f32"))
    with open(os.path.join(out_dir, name + ".json"), "w") as fp:
        json.dump(result, fp, indent=1)
    print(name, len(result["prompt_ids"]), "prompt ids,", rows.shape, "audio rows:", repr(answer), flush=True)
