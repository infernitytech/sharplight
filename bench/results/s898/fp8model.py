# Replays NativeFp8TileRows / NativeFp8StreamK / StreamKBlocks (GraphLowerer) for single FP8 GEMMs on tensor copies:
# python3 fp8model.py <sms> -> cells whose (tile rows, stream-K, blocks) differ between the old rule and fewer blocks
import math,sys
PER=2  # fixup steps per block sharing a tile (FewerBlocksFixup; 1 = the f16 slope)
def div(a,b): return -(-a//b)
def full(sms,tt): return 0 if tt<2 or tt>16 or tt>sms else sms-sms%tt
def whole(t,b): return (t//b-1)*b if t>=2*b else 0
def fewer_on(t,k,f,fw): return fw and f>0 and (t-whole(t,f))*k < f*8
def blocks(t,tt,k,sms,fw):
    f=full(sms,tt)
    if not fewer_on(t,k,f,fw): return f
    b=round(t*math.sqrt(k)/tt)*tt
    return min(max(b,max(2,tt)),f)
def walk(t,tt,k,sms,sk,fw):
    if not sk: return div(t,sms)*k
    b=blocks(t,tt,k,sms,fw)
    if b==0: return math.inf
    if fewer_on(t,k,full(sms,tt),fw): return div(t*k,b)*1.12+2+PER*b/t
    w=whole(t,b); sh=(t-w)*k
    if sh<b*8: return math.inf
    return w//b*k+div(sh,b)*1.12+4
def use(t,tt,k,sms,fw): return walk(t,tt,k,sms,True,fw) < walk(t,tt,k,sms,False,fw)*0.95
def choose(rows,n,K,sms,fw):
    cols=n//128; k=K//128; tt=div(rows,128); t=tt*cols
    wide=(div(rows,64)*cols+sms-1)//sms
    sk=use(t,tt,k,sms,fw)
    tall=walk(t,tt,k,sms,sk,fw)/k
    tr=64 if wide<=tall*1.3 else 128
    return tr, (sk if tr==128 else False), (blocks(t,tt,k,sms,fw) if tr==128 and sk else 0)
if __name__=='__main__':
    sms=int(sys.argv[1])
    shapes=[(1024,4096),(3072,768),(4096,1024),(1024,1536),(2048,2048),(512,1024),(4096,4096),(4096,14336),(14336,4096),(3072,1024),(2048,512),(4096,512),(8192,1024),(12288,768),(2048,768)]
    for K,n in shapes:
        for r in [96,138,200,256,275,368,384,512,600,640,735,896,1024]:
            a=choose(r,n,K,sms,False); b=choose(r,n,K,sms,True)
            if a!=b: print(sms,r,f'{K}->{n}','old',a,'new',b)
