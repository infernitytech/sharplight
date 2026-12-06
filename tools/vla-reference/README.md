# Robot action (VLA) references (#29)

`reference_openvla.py` runs an OpenVLA checkpoint's own remote code (`PrismaticProcessor`, `OpenVLAForActionPrediction.predict_action`, greedy)
on one image and writes the files `tests/Sharplight.Vision.Tests/OpenVlaTests.cs` compares with: `<name>.json` (prompt ids, action tokens,
normalized and un-normalized actions, first-step top logits), `<name>.f32` (the projector's rows) and `<name>.pixels.f32` (the processor's planes).
`mk_tiny_openvla.py` writes the tiny random checkpoint `~/models/vla/tiny-openvla` (real structure and tokenizer, tiny widths; its towers come
from `tiny_vits.py`, which the reference script patches in when the folder has the `sharplight_tiny_vits` marker).

Environment: the remote code needs transformers 4.40.x and timm < 1.0 (`timm 0.9.16`). On fedora-ws `~/venvs/vla` has them on top of the CUDA
torch of `~/venvs/diffusers-cuda` (a `.pth` file in its site-packages; `uv pip install --no-deps transformers==4.40.1 timm==0.9.16
tokenizers==0.19.1 accelerate==0.30.1 huggingface_hub==0.23.4 ...`). Run with `python -I`.

```bash
# tiny (float32 on the CPU)
python -I tools/vla-reference/mk_tiny_openvla.py ~/models/vla/openvla-7b ~/models/vla/tiny-openvla
python -I tools/vla-reference/reference_openvla.py ~/models/vla/tiny-openvla ~/models/vla/tiny-openvla/sharplight-reference/scene.png \
    ~/models/vla/tiny-openvla/sharplight-reference/bridge_orig --dataset bridge_orig
# openvla/openvla-7b (bfloat16 on CUDA, as deployed)
python -I tools/vla-reference/reference_openvla.py ~/models/vla/openvla-7b ~/models/vla/openvla-7b/sharplight-reference/scene.png \
    ~/models/vla/openvla-7b/sharplight-reference/bridge_orig --dataset bridge_orig --dtype bfloat16 --device cuda --features-float32
```

`scene.png` is `~/models/vision/dpt-large/sharplight-sample.png` (640 x 480). The tiny checkpoint with its references is the artifact
`models/tiny-openvla-issue-29.tar.gz` (extract into `~/models/vla`); the openvla-7b references (revision 47a0ec7f, incl. `--features-float32`) are
`models/openvla-7b-references-issue-29.tar.gz` (extract into `~/models/vla/openvla-7b`).
