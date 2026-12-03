import sys, json
from qwen_omni_utils.v2_5 import vision_process as vp
import torch
out = {}
for backend in ["torchcodec"]:
    vp.get_video_reader_backend.cache_clear()
    vp.FORCE_QWENVL_VIDEO_READER = backend
    (video, meta), fps = vp.fetch_video({"video": sys.argv[1]}, return_video_sample_fps=True, return_video_metadata=True)
    out[backend] = dict(shape=list(video.shape), sample_fps=fps, idx=[int(i) for i in meta["frames_indices"]], total=int(meta["total_num_frames"]), fps=float(meta["fps"]))
# formula cases
cases = []
for total, fps, w, h in [(105,30,320,240),(7,30,320,240),(3,25,64,48),(1800,29.97,1920,1080),(36000,30,1280,720),(100,24,3840,2160),(50,10,100,1000),(299,29.97,640,360)]:
    n = vp.smart_nframes({}, total_frames=total, video_fps=fps) if total >= 2 and min(4, total) >= 2 else None
    if n is None: continue
    idx = torch.linspace(0, total - 1, n).round().long().tolist()
    f = 28
    minp = 128*f*f; tot = 128000*f*f*0.9
    maxp = max(min(768*f*f, tot / n * 2), int(minp * 1.05))
    rh, rw = vp.smart_resize(h, w, factor=f, min_pixels=minp, max_pixels=maxp)
    cases.append(dict(total=total, fps=fps, w=w, h=h, n=n, idx=idx, sample_fps=n/max(total,1e-6)*fps, rw=rw, rh=rh))
out["cases"] = cases
print(json.dumps(out))
