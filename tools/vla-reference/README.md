# Robot action (VLA) references (#29, #1805)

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

## pi0 (#1805)

`reference_pi0.py` runs a LeRobot pi0 checkpoint with LeRobot's own code: `PI0Policy.predict_action_chunk` with the processors `make_pi0_pre_post_processors`
builds from the checkpoint's dataset statistics (the normalizer's state file), started from `numpy.random.default_rng(seed)` noise. It writes
`<name>.json` (instruction, image files, state, prompt tokens, normalized state, normalized and un-normalized actions), `<name>.noise.f32`,
`<name>.pixels.f32` (the cameras' preprocessed planes) and `<name>.image0.f32` (the first camera's language-model rows), which
`tests/Sharplight.Vision.Tests/Pi0Tests.cs` compares with (it feeds the same noise through `RobotActionOptions.InitialNoise`).
`mk_tiny_pi0.py` writes the tiny random checkpoint `~/models/vla/tiny-pi0` (lerobot/pi0_libero_finetuned_v044's layout: two cameras and an empty
one, an 8-value state, 7-value actions, synthetic MEAN_STD statistics; widths from `tiny_pi0.py`, which the reference script patches in when the
folder has the `sharplight_tiny_pi0` marker).

Environment: lerobot 0.7.0 with transformers 5.22. On fedora-ws `~/venvs/pi0` (Python 3.12) has them on top of the CUDA torch of
`~/venvs/diffusers-cuda` (the same `.pth` trick as `~/venvs/vla`; `uv pip install --no-deps lerobot==0.7.0 "transformers==5.22.*" "draccus==0.11.*"`,
then mergedeep, typing-inspect, einops, gymnasium, opencv-python-headless). LeRobot fetches the tokenizer from the gated `google/paligemma-3b-pt-224`;
both scripts and Sharplight's importer read PaliGemma's tokenizer files from the model folder instead (copy `tokenizer.json`, `tokenizer_config.json`,
`special_tokens_map.json`, `tokenizer.model`, `added_tokens.json` from any PaliGemma checkpoint, e.g. `~/models/hf/paligemma-3b-mix-224`). Run with `python -I`.

```bash
# tiny (float32 on the CPU)
python -I tools/vla-reference/mk_tiny_pi0.py ~/models/hf/paligemma-3b-mix-224 ~/models/vla/tiny-pi0
R=~/models/vla/tiny-pi0/sharplight-reference   # scene.png (640 x 480, see above) and wrist.png (its 256 x 256 crop at 300, 150)
python -I tools/vla-reference/reference_pi0.py ~/models/vla/tiny-pi0 $R/libero --image $R/wrist.png --image $R/scene.png \
    --state 0.05,-0.1,0.8,2.9,0.1,-0.2,0.03,-0.03 --instruction "put the bowl on the plate" --seed 1805
# lerobot/pi0_libero_finetuned_v044 (float32 on CUDA; the checkpoint's config says bfloat16, the reference overrides it)
R=~/models/vla/pi0-libero/sharplight-reference
python -I tools/vla-reference/reference_pi0.py ~/models/vla/pi0-libero $R/libero --image $R/wrist.png --image $R/scene.png \
    --state 0.05,-0.1,0.8,2.9,0.1,-0.2,0.03,-0.03 --instruction "put the bowl on the plate" --seed 1805 --device cuda
```

The tiny checkpoint with its references is the artifact `models/tiny-pi0-issue-1805.tar.gz` (extract into `~/models/vla`); the pi0-libero references
(with the tokenizer files) are `models/pi0-libero-references-issue-1805.tar.gz` (extract into `~/models/vla/pi0-libero`).
