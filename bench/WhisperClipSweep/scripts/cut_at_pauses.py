"""#2871: cut a 16 kHz mono WAV at its pauses (quiet runs >= 200 ms) into clips of 8-30 s (dictation-style cuts).
usage: cut_at_pauses.py <recording.wav> <out-dir>   (numpy; writes <name>_<start>_<end>.wav)"""
import wave, numpy as np, sys, os, json
src, out = sys.argv[1], sys.argv[2]
w = wave.open(src); sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)/32768
hop = sr//20  # 50 ms
rms = np.array([np.sqrt(np.mean(x[i:i+hop]**2)+1e-12) for i in range(0, len(x)-hop, hop)])
db = 20*np.log10(rms); thr = max(db.max()-35, np.percentile(db,10)+6)
quiet = db < thr
# pause midpoints: runs of >=4 quiet frames (200 ms)
pauses=[]; i=0
while i < len(quiet):
    if quiet[i]:
        j=i
        while j < len(quiet) and quiet[j]: j+=1
        if j-i >= 4: pauses.append(((i+j)//2)*hop)
        i=j
    else: i+=1
name=os.path.splitext(os.path.basename(src))[0]
clips=[]
# all clips between pause pairs of length 8..30 s (dictation cuts)
pts=[0]+pauses+[len(x)]
for a in range(len(pts)):
    for b in range(a+1,len(pts)):
        d=(pts[b]-pts[a])/sr
        if d>30: break
        if d>=8 and (b==len(pts)-1 or (pts[b+1]-pts[a])/sr>30 or d>=20):
            clips.append((pts[a],pts[b]))
meta=[]
for (s,e) in clips:
    fn=f"{out}/{name}_{s/sr:07.2f}_{e/sr:07.2f}.wav"
    o=wave.open(fn,'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr)
    o.writeframes((x[s:e]*32768).clip(-32768,32767).astype(np.int16).tobytes()); o.close()
    meta.append(fn)
print(name, len(pauses), "pauses", len(meta), "clips")
