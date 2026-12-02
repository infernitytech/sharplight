# Joins LibriSpeech test-clean utterances of a chapter into long recordings (wav 16 kHz) with the reference text.
import sys, io, collections, pyarrow.parquet as pq, soundfile as sf, numpy as np
src, out, count, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
t = pq.read_table(src).to_pylist()
chapters = collections.defaultdict(list)
for r in t:
    chapters[(r['speaker_id'], r['chapter_id'])].append(r)
made = 0
for key in sorted(chapters):
    rows = sorted(chapters[key], key=lambda r: r['id'])
    audio, text, total = [], [], 0.0
    for r in rows:
        a, sr = sf.read(io.BytesIO(r['audio']['bytes']), dtype='float32')
        assert sr == 16000
        audio.append(a); text.append(r['text']); total += len(a) / sr
        if total >= limit: break
    if total < limit * 0.8: continue
    name = f"{out}/ls-{key[0]}-{key[1]}"
    sf.write(name + ".wav", np.concatenate(audio), 16000, subtype='PCM_16')
    open(name + ".txt", "w").write(" ".join(text).lower() + "\n")
    print(name, round(total, 1), len(rows))
    made += 1
    if made >= count: break
