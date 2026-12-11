"""Reference language probabilities for the spoken-language identification tests (#2872): SpeechBrain's lang-id-voxlingua107-ecapa on six clips.

Run with a venv holding speechbrain (1.1.2), torch, torchaudio and soundfile; the model folder is ~/models/audio-models/lang-id-voxlingua107-ecapa
(hyperparams.yaml, embedding_model.ckpt, classifier.ckpt, label_encoder.txt from huggingface.co/speechbrain/lang-id-voxlingua107-ecapa).
Writes ~/models/audio-models/refs/voxlingua107_reference.json: per clip the log-probabilities of the 107 languages (label_encoder order) of the first 30 s.
"""
import json, os
import numpy as np, soundfile as sf, torch, torchaudio
from speechbrain.inference.classifiers import EncoderClassifier

ROOT = os.path.expanduser("~/models/audio-models")
AUDIO = os.path.expanduser("~/models/audio")
MODEL = ROOT + "/lang-id-voxlingua107-ecapa"
CLIPS = ["jfk", "librivox-rotkaeppchen-de", "fleurs-fr-1913-cut", "fleurs-pl-1768-cut", "fleurs-cs-1970-cut", "gigaam-example-ru"]
os.makedirs(ROOT + "/refs", exist_ok=True)
classifier = EncoderClassifier.from_hparams(source=MODEL, savedir=MODEL)
classifier.eval()
out = {}
for clip in CLIPS:
    wav, sr = sf.read(f"{AUDIO}/{clip}.wav", dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    with torch.no_grad():
        logp = classifier.classify_batch(wav[None, : 16000 * 30])[0][0]
    out[clip] = [float(v) for v in logp.numpy()]
    print(clip, classifier.hparams.label_encoder.decode_ndim(int(np.argmax(out[clip]))))
json.dump(out, open(ROOT + "/refs/voxlingua107_reference.json", "w"))
