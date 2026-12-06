# Robot action (VLA) references (#29, #1805, #1906)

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

## pi0-FAST (#1906)

`reference_pi0_fast.py` runs a LeRobot pi0-FAST checkpoint with LeRobot's own code: `PI0FastPolicy.predict_action_chunk` (greedy, KV cache) with the
processors `make_pi0_fast_pre_post_processors` builds from the checkpoint's dataset statistics. It writes `<name>.json` (instruction, image files, state,
the prompt text with the discretized state, prompt tokens, generated tokens up to the end marker `|`, normalized state, normalized and un-normalized
actions, and a FAST round trip: a smooth chunk tokenized by LeRobot's `ActionTokenizerProcessorStep` and decoded by `detokenize_actions`),
`<name>.pixels.f32` and `<name>.image0.f32`, which `tests/Sharplight.Vision.Tests/Pi0FastTests.cs` compares with. `mk_tiny_pi0_fast.py` writes the tiny
random checkpoint `~/models/vla/tiny-pi0-fast` (lerobot/pi0fast-libero's layout with lerobot/fast-action-tokenizer, two cameras and an empty one, an
8-value state, 10 x 7 actions, at most 48 decoded tokens; widths from `tiny_pi0_fast.py`; the lm_head rows of the FAST tokens and of `|` are scaled up so
that greedy decoding emits decodable action tokens).

Environment: the pi0 venv above plus scipy (`uv pip install --no-deps scipy`; `~/venvs/pi0` on 9031898e6dc8 also has torchvision 0.29.1+cu130 for
torch 2.14.1). Besides PaliGemma's tokenizer files, the model folder needs the FAST tokenizer the config names (`action_tokenizer_name`:
`jadechoghari/tokenizer-lib-mean` for pi0fast-libero, `lerobot/fast-action-tokenizer` by default) in `action_tokenizer/` (the reference script and
Sharplight's importer read it from there; the importer also finds it in a folder named like the repository inside or beside the policy's folder).
Loading pi0fast-libero takes ~4 minutes on the CPU side (LeRobot builds the model in float32 before loading the weights).

```bash
# tiny (float32 on the CPU)
python -I tools/vla-reference/mk_tiny_pi0_fast.py ~/models/hf/paligemma-3b-mix-224 ~/models/vla/fast-action-tokenizer ~/models/vla/tiny-pi0-fast
R=~/models/vla/tiny-pi0-fast/sharplight-reference   # scene.png and wrist.png as for pi0
python -I tools/vla-reference/reference_pi0_fast.py ~/models/vla/tiny-pi0-fast $R/libero --image $R/wrist.png --image $R/scene.png \
    --state 0.05,-0.1,0.8,2.9,0.1,-0.2,0.03,-0.03 --instruction "put the bowl on the plate"
# lerobot/pi0fast-libero (float32 on CUDA; the checkpoint's config says bfloat16, the reference overrides it)
R=~/models/vla/pi0fast-libero/sharplight-reference
python -I tools/vla-reference/reference_pi0_fast.py ~/models/vla/pi0fast-libero $R/libero --image $R/wrist.png --image $R/scene.png \
    --state 0.05,-0.1,0.8,2.9,0.1,-0.2,0.03,-0.03 --instruction "put the bowl on the plate" --device cuda
# lerobot/pi0fast-base (f32; three cameras, the state zero-padded to 32; FAST tokenizer in ~/models/vla/fast-action-tokenizer beside it).
# The base model does not start with "Action: " here, so LeRobot's prefix assertion is turned off.
R=~/models/vla/pi0fast-base/sharplight-reference
python -I tools/vla-reference/reference_pi0_fast.py ~/models/vla/pi0fast-base $R/base --image $R/scene.png --image $R/wrist.png --image $R/wrist.png \
    --state 0.05,-0.1,0.8,2.9,0.1,-0.2,0.03,-0.03$(printf ',0%.0s' $(seq 24)) --instruction "put the bowl on the plate" --device cuda --no-prefix-check
```

The tiny checkpoint with its references is the artifact `models/tiny-pi0-fast-issue-1906.tar.gz` (extract into `~/models/vla`); the pi0fast-libero
references (with the tokenizer files and `action_tokenizer/`) are `models/pi0fast-libero-references-issue-1906.tar.gz` (a `pi0fast-libero/` folder without `model.safetensors`; extract into `~/models/vla`), the
pi0fast-base references `models/pi0fast-base-references-issue-1906.tar.gz` (extract into `~/models/vla/pi0fast-base`).

## OpenVLA-OFT and openvla-v01 (#1807)

`reference_openvla_oft.py` runs an OpenVLA-OFT checkpoint with openvla-oft's own inference path (`get_vla_action`: PrismaticProcessor per camera,
the state normalized with the dataset's q01 / q99, `predict_action` with the L1-regression `action_head` and the `proprio_projector` loaded from the
`*--<step>_checkpoint.pt` files beside the shards). `oft_stack.py` loads the openvla-oft code (a clone of https://github.com/moojink/openvla-oft in
`~/src/openvla-oft` or `$OPENVLA_OFT`) without its training-stack imports and makes SDPA bidirectional and unmasked, as openvla-oft's transformers fork
(moojink/transformers-openvla-oft) runs Llama — it runs in `~/venvs/vla`. The policy's own center crop is TensorFlow's: `oft_center_crop.py` (venv
with tensorflow-cpu + pillow, `~/venvs/tfcrop` on fedora-ws) writes the crops the reference takes; the Sharplight test feeds the uncropped images and
checks its crop byte for byte. Outputs: `<name>.json` (prompt ids, state, normalized state, normalized and un-normalized chunk), `<name>.pixels.f32`,
`<name>.image_rows.f32` (both cameras' projector rows) and `<name>.hidden.f32` (the rows the action head reads). Keep "libero" in the dataset key:
openvla-oft picks its constants (chunk 8, 7 actions, 8 state values) from the command line. `mk_tiny_openvla_oft.py` writes `~/models/vla/tiny-openvla-oft`
(tiny towers, a 2-layer Llama with grouped-query attention, random heads).

```bash
# the sample LIBERO-Spatial observation of openvla-oft (experiments/robot/libero/sample_libero_spatial_observation.pkl) as full.png / wrist.png
R=~/models/vla/openvla-oft-libero/sharplight-reference
~/venvs/tfcrop/bin/python -I tools/vla-reference/oft_center_crop.py $R/full.png $R/full.crop.png $R/wrist.png $R/wrist.crop.png
S=-0.21124162683394807,-0.011090601889321502,1.1742495176982402,3.140895396142254,-0.002847819833825949,-0.08773931027790592,0.03872336505859045,-0.0387222020954563
I="pick up the black bowl between the plate and the ramekin and place it on the plate"
python -I tools/vla-reference/reference_openvla_oft.py ~/models/vla/openvla-oft-libero $R/libero_spatial_no_noops --image $R/full.crop.png \
    --image $R/wrist.crop.png --state=$S --instruction "$I" --dataset libero_spatial_no_noops --dtype bfloat16 --device cuda
# float32 on the CPU (~30 GB RAM): <name>.fp32.*
python -I tools/vla-reference/reference_openvla_oft.py ~/models/vla/openvla-oft-libero $R/libero_spatial_no_noops.fp32 --image $R/full.crop.png \
    --image $R/wrist.crop.png --state=$S --instruction "$I" --dataset libero_spatial_no_noops
# tiny (float32 on the CPU), same images and arguments
python -I tools/vla-reference/mk_tiny_openvla_oft.py ~/models/vla/openvla-oft-libero ~/models/vla/tiny-openvla-oft libero
```

openvla-v01-7b runs through `reference_openvla.py` (the Vicuna prompt is picked from `llm_backbone_id`); `mk_tiny_openvla.py ~/models/vla/openvla-v01-7b
~/models/vla/tiny-openvla-v01` writes its tiny twin (one SigLIP tower, letterbox). Artifacts: `models/tiny-openvla-oft-issue-1807.tar.gz`,
`models/tiny-openvla-v01-issue-1807.tar.gz` (extract into `~/models/vla`), `models/openvla-oft-libero-references-issue-1807.tar.gz` and
`models/openvla-v01-7b-references-issue-1807.tar.gz` (extract into the model folder).

## MiniVLA (#1911)

`reference_minivla.py` runs a MiniVLA Prismatic training run with openvla-mini's own code (`load_vla` on the newest `checkpoints/step-*.pt`,
`OpenVLA.predict_action`, greedy) and writes `<name>.json` (prompt ids, action tokens, the action predict_action returns and, for VQ runs, the codes and
the whole decoded 8 x 7 chunk), `<name>.f32` (the projector's rows of all images) and `<name>.pixels.f32` (the towers' planes of the first image), which
`tests/Sharplight.Vision.Tests/MiniVlaTests.cs` compares with. `minivla_stack.py` imports openvla-mini (a clone of
https://github.com/Stanford-ILIAD/openvla-mini in `~/src/openvla-mini` or `$OPENVLA_MINI`) without its RLDS / TensorFlow data pipeline, and vq_bet's
`vqvae` (https://github.com/jayLEE0301/vq_bet_official in `~/src/vq_bet_official` or `$VQ_BET`) for the VQ runs; it skips timm's pretrained tower
download (the checkpoint holds every weight). openvla-mini fetches Qwen/Qwen2.5-0.5B's config and tokenizer from the Hub.

Environment: `~/venvs/minivla` on fedora-ws (Python 3.12; the CUDA torch of `~/venvs/diffusers-cuda` through the same `.pth` file as `~/venvs/vla`;
`uv pip install --no-deps accelerate==0.30.1 huggingface_hub==0.23.4 "numpy<2.3" pillow safetensors sentencepiece timm==0.9.16 tokenizers==0.19.1
transformers==4.40.1 draccus==0.8.0 einops mergedeep pyyaml-include==1.4.1 toml typing-inspect mypy-extensions jsonlines rich`). Run with `python -I`.

A run folder for Sharplight and the reference: the repository's `config.json`, `dataset_statistics.json` and `checkpoints/step-*.pt`, Qwen/Qwen2.5-0.5B's
`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt` in `tokenizer/`, and for the VQ runs Stanford-ILIAD/pretrain_vq's
`pretrain_vq+mx-libero_90+fach-7+ng-7+nemb-128+nlatent-512/` in `vq/` (openvla-mini opens `vq/<name>` relative to its working directory; the script
changes into the run folder). The checkpoints are float32: the float32 CPU run is the precise reference, the bfloat16 CUDA run the deployed one.

```bash
R=~/models/vla/minivla-vq-libero90/sharplight-reference   # full.png: openvla-oft's sample LIBERO observation (see above)
python -I tools/vla-reference/reference_minivla.py ~/models/vla/minivla-vq-libero90 $R/libero_90.cpu --image $R/full.png
python -I tools/vla-reference/reference_minivla.py ~/models/vla/minivla-vq-libero90 $R/libero_90 --image $R/full.png --dtype bfloat16 --device cuda
# the same for ~/models/vla/minivla-libero90 (bins over the extra tokens)
# tiny (two frames, VQ actions; float32 on the CPU): tiny towers (tiny_vits.py) and a 2-layer Qwen2 (tiny_minivla.py)
python -I tools/vla-reference/mk_tiny_minivla.py ~/models/vla/minivla-vq-libero90 ~/models/vla/tiny-minivla
R=~/models/vla/tiny-minivla/sharplight-reference   # scene.png (640 x 480, see above), full.png
python -I tools/vla-reference/reference_minivla.py ~/models/vla/tiny-minivla $R/libero_90 --image $R/scene.png --image $R/full.png \
    --instruction "Put the Black Bowl on the plate"
```

The other VQ runs (#1930; float32 CPU references `reference.cpu` in their `sharplight-reference/`): the script needs the VQ-VAE in `vq/<name>/`
(a symlink to the run folder's `pretrain_*` folder, where the catalog installs it, does):

```bash
L=~/models/vla/minivla-vq-libero90/sharplight-reference; S=~/models/vla/openvla-7b/sharplight-reference   # S/scene.png: 640 x 480
python -I tools/vla-reference/reference_minivla.py ~/models/vla/minivla-history2-vq-libero90 <R>/reference.cpu --image $S/scene.png --image $L/full.png
python -I tools/vla-reference/reference_minivla.py ~/models/vla/minivla-wrist-vq-libero90 <R>/reference.cpu --image $L/full.png --image $L/wrist.png
python -I tools/vla-reference/reference_minivla.py ~/models/vla/minivla-vq-bridge <R>/reference.cpu --image $S/scene.png --instruction "pick up the remote"
```

Artifacts: `models/minivla-vq-references-issue-1930.tar.gz` (the `sharplight-reference/` folders of the three runs; extract into `~/models/vla`),
`models/tiny-minivla-issue-1911.tar.gz` (the tiny run with its references; extract into `~/models/vla`),
`models/minivla-references-issue-1911.tar.gz` (the `sharplight-reference/` folders of minivla-vq-libero90 and minivla-libero90; extract into
`~/models/vla`).

## OpenVLA-OFT variants (#1912)

`reference_openvla_oft.py` also runs FiLM checkpoints (a `vision_backbone--<step>_checkpoint.pt` beside the shards: wrapped as openvla-oft's
`_apply_film_to_vla` does, which needs peft 0.11.1 in `~/venvs/vla`: `uv pip install --python ~/venvs/vla/bin/python --no-deps peft==0.11.1`) and
checkpoints without a proprio projector (`--state` may be omitted). The platform keyword may also sit in the model path (openvla-oft reads its whole
command line). `mk_tiny_openvla_oft.py <src> <out> bridge film` writes a tiny FiLM checkpoint on the Bridge constants, `... aloha` one on ALOHA's
(give it a source folder whose `dataset_statistics.json` has 14-D min / max statistics).

```bash
# Bridge (szang18/openvla-oft-bridge-150k): one camera, the dataset's mean state
R=~/models/vla/openvla-oft-bridge/sharplight-reference   # scene.png: sharplight-sample.png center-cut, 224 px; scene.crop.png by oft_center_crop.py
python -I tools/vla-reference/reference_openvla_oft.py ~/models/vla/openvla-oft-bridge $R/bridge_dataset --image $R/scene.crop.png \
    --state=0.3094,0.0306,0.0645,0.0068,-0.0776,0.1076,0.7084 --instruction "put the carrot on the plate" --dataset bridge_dataset \
    --dtype bfloat16 --device cuda            # and without --dtype / --device to $R/bridge_dataset.fp32 (float32 CPU)
# FiLM (the 150000-step folder of nikooo6666/openvla-oft-xarm-sft-real_base_tasks_ckpts, moved to openvla-oft-xarm-film-bridge: "bridge" = chunk 5)
M=~/models/vla/openvla-oft-xarm-film-bridge; R=$M/sharplight-reference
python -I tools/vla-reference/reference_openvla_oft.py $M $R/lift_the_yellow_pepper --image $R/scene.crop.png \
    --instruction "lift the yellow pepper" --dataset lift_the_yellow_pepper_rlds/1.0.0 --dtype bfloat16 --device cuda
```

Artifacts: `models/tiny-openvla-oft-film-issue-1912.tar.gz`, `models/tiny-openvla-oft-aloha-issue-1912.tar.gz` (extract into `~/models/vla`),
`models/openvla-oft-bridge-references-issue-1912.tar.gz`, `models/openvla-oft-xarm-film-references-issue-1912.tar.gz` (extract into the model folders).
