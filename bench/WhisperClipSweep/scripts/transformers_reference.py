"""#2871: transformers fp32 greedy reference (with and without timestamps) for a list of WAVs, JSON lines on stdout.
usage: transformers_reference.py <hf-checkpoint-dir> <list.txt>   (torch, transformers)"""
import sys, json, wave, numpy as np, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
torch.set_num_threads(16)
m=sys.argv[1]; proc=WhisperProcessor.from_pretrained(m); model=WhisperForConditionalGeneration.from_pretrained(m, torch_dtype=torch.float32).eval()
for f in open(sys.argv[2]).read().split():
    w=wave.open(f); x=np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
    feats=proc(x,sampling_rate=16000,return_tensors='pt').input_features
    lang='de' if 'german' in f else 'en'
    for ts in [False, True]:
        with torch.no_grad():
            out=model.generate(feats, language=lang, task='transcribe', return_timestamps=ts, num_beams=1, do_sample=False)
        text=proc.batch_decode(out, skip_special_tokens=True)[0]
        print(json.dumps({'file':f.split('/')[-1],'config':'hf:'+('segment' if ts else 'none'),'text':text}), flush=True)
