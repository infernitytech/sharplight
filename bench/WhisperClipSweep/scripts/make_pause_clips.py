"""#2871: phrase-aligned clips "L s quiet + passage A + G s quiet + passage B" (<= 29.8 s) from ~/models/audio gb0 / mls-german-4 /
obama-45s, with A and B also written alone as per-passage references (decode them with the sweep, configuration segment:lang, into
g2parts.jsonl). Writes g2/*.wav, g2.txt, g2parts.txt in the current directory. usage: make_pause_clips.py   (numpy)"""
import wave,numpy as np,os,random,json
rng=random.Random(11)
def rd(f):
    w=wave.open(f); return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32)/32768
def wr(fn,y):
    o=wave.open(fn,'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes((y*32768).clip(-32768,32767).astype(np.int16).tobytes()); o.close()
def phrases(x,sr=16000):
    hop=sr//20; rms=np.array([np.sqrt(np.mean(x[i:i+hop]**2)+1e-12) for i in range(0,len(x)-hop,hop)]); db=20*np.log10(rms)
    thr=max(db.max()-35,np.percentile(db,10)+6); q=db<thr; p=[];i=0
    while i<len(q):
        if q[i]:
            j=i
            while j<len(q) and q[j]: j+=1
            if j-i>=4: p.append(((i+j)//2)*hop)
            i=j
        else: i+=1
    pts=[0]+p+[len(x)]
    # spans of consecutive phrases of given length range
    return pts
out=[];meta={}
for name in ['gb0','mls-german-4','obama-45s']:
    x=rd(os.path.expanduser(f'~/models/audio/{name}.wav')); pts=phrases(x)
    def span(lo,hi):
        for _ in range(500):
            a=rng.randrange(len(pts)-1)
            for b in range(a+1,len(pts)):
                d=(pts[b]-pts[a])/16000
                if lo<=d<=hi: return x[pts[a]:pts[b]]
                if d>hi: break
        raise Exception('none')
    for L in [0,3,6]:
        for G in [4,6,8,10,12,15]:
            for _ in range(20):
                A=span(5,11); B=span(3,9)
                if (L*16000+len(A)+G*16000+len(B))/16000<=29.8: break
            else: continue
            y=np.concatenate([np.zeros(L*16000,np.float32),A,np.zeros(G*16000,np.float32),B])
            y=y+np.random.default_rng(len(out)).normal(0,1e-3,len(y)).astype(np.float32)
            base=f'g2/{name}_L{L}_G{G}'
            wr(base+'.wav',y); wr(base+'.A.wav',A); wr(base+'.B.wav',B); out.append(base+'.wav')
open('g2.txt','w').write('\n'.join(out)+'\n')
open('g2parts.txt','w').write('\n'.join([o[:-4]+s for o in out for s in ['.A.wav','.B.wav']])+'\n')
print(len(out))
