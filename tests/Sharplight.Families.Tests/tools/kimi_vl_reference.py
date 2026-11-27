"""Image references of the tiny Kimi checkpoints (mk_tiny_kimi_vl.py; issue #131), float32, written to <model_dir>/reference_image.json in the
format of hf_image_reference.py (sine image fed straight into the tower, merged-token embeddings, top-10 prompt logits, greedy continuation).

    python kimi_vl_reference.py <model_dir> [<width> <height>] [--new-tokens N]

tiny-random-kimi-vl runs Kimi-VL-A3B-Instruct's own remote code for the tower and projector (MoonVitPretrainedModel, KimiVLMultiModalProjector
from modeling_kimi_vl.py in $TINY_SOURCE_DIR/kimivl, i.e. tools/model-assets/stage_remote.py's stage; run it sandboxed, see
run_remote_sandboxed.sh) and transformers' DeepseekV3ForCausalLM on the language_model.* weights with the image rows scattered into the
placeholder rows (KimiVLForConditionalGeneration._merge_with_image_features). tiny-random-kimi-k25-vl runs transformers' native kimi_k25.
The greedy continuation is plain argmax over full forward passes; the min top-2 margin is printed.
"""
import json, os, sys, tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file

args = [a for a in sys.argv[1:] if not a.startswith("--")]
model_dir = args[0]
width, height = (int(args[1]), int(args[2])) if len(args) >= 3 else (140, 84)
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 16
config = json.load(open(os.path.join(model_dir, "config.json")))
ps = 14
gh, gw = height // ps, width // ps
y, x = np.mgrid[0:height, 0:width].astype(np.float64)
image = np.stack([np.sin(0.031 * x + 0.017 * (c + 1) * y + 0.5 * c) for c in range(3)], axis=0).astype(np.float32)   # [C, H, W]
pixel_values = torch.from_numpy(np.ascontiguousarray(image.reshape(3, gh, ps, gw, ps).transpose(1, 3, 0, 2, 4)).reshape(gh * gw, 3, ps, ps))
tokens = gh * gw // 4

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(model_dir)
pad = tokenizer.convert_tokens_to_ids("<|media_pad|>")

if config["model_type"] == "kimi_vl":
    import importlib, shutil
    import transformers.utils.import_utils as iu
    iu.is_torch_fx_available = lambda: False   # removed in transformers 5; the remote code only imports it
    work = tempfile.mkdtemp()
    shutil.copytree(os.path.join(os.environ["TINY_SOURCE_DIR"], "kimivl"), os.path.join(work, "kimivl_remote"),
                    ignore=shutil.ignore_patterns("*.model", "*.json", "*.jinja"))
    open(os.path.join(work, "kimivl_remote", "__init__.py"), "w").close()
    sys.path.insert(0, work)
    remote = importlib.import_module("kimivl_remote.modeling_kimi_vl")
    remote_config = importlib.import_module("kimivl_remote.configuration_kimi_vl")
    weights = load_file(os.path.join(model_dir, "model.safetensors"))
    vcfg = remote_config.MoonViTConfig(**{k: v for k, v in config["vision_config"].items() if k != "model_type"})
    vcfg._attn_implementation = "eager"
    tower = remote.MoonVitPretrainedModel(vcfg).eval()
    tower.load_state_dict({k[len("vision_tower."):]: v for k, v in weights.items() if k.startswith("vision_tower.")}, strict=True)
    kcfg = remote_config.KimiVLConfig(vision_config=config["vision_config"], text_config=config["text_config"])
    projector = remote.KimiVLMultiModalProjector(kcfg).eval()
    projector.load_state_dict({k[len("multi_modal_projector."):]: v for k, v in weights.items() if k.startswith("multi_modal_projector.")}, strict=True)
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    text_dir = tempfile.mkdtemp()
    save_file({k[len("language_model."):]: v for k, v in weights.items() if k.startswith("language_model.")}, os.path.join(text_dir, "model.safetensors"),
              metadata={"format": "pt"})
    DeepseekV3Config(**{k: v for k, v in config["text_config"].items() if k != "model_type"}).save_pretrained(text_dir)
    lm = DeepseekV3ForCausalLM.from_pretrained(text_dir, dtype=torch.float32, attn_implementation="eager").eval()
    grid = torch.tensor([[gh, gw]])
    text = "<|media_start|>image<|media_content|><|media_pad|><|media_end|>Describe this image."

    def image_features(pv):
        return projector(tower(pv, grid))

    def logits_of(ids, pv):
        emb = lm.get_input_embeddings()(ids)
        if pv is not None:
            emb = emb.clone()
            emb[ids == pad] = image_features(pv)
        return lm(inputs_embeds=emb).logits[0, -1]
else:
    from transformers import Kimi_K25ForConditionalGeneration
    model = Kimi_K25ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager").eval()
    grid = torch.tensor([[1, gh, gw]])
    text = "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>Describe this image."

    def image_features(pv):
        return torch.cat(list(model.model.get_image_features(pv, grid).pooler_output))

    def logits_of(ids, pv):
        if pv is None:
            emb = model.get_input_embeddings()(ids).clone()
            emb[ids == pad] = 0
            return model(inputs_embeds=emb).logits[0, -1]
        return model(input_ids=ids, pixel_values=pv, image_grid_thw=grid).logits[0, -1]

prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
assert prompt_ids.count(pad) == 1, prompt_ids
expanded = []
for t in prompt_ids:
    expanded.extend([pad] * tokens if t == pad else [t])
input_ids = torch.tensor([expanded])
with torch.no_grad():
    embeddings = image_features(pixel_values)
    assert embeddings.shape[0] == tokens, embeddings.shape
    logits = logits_of(input_ids, pixel_values)
    top = torch.topk(logits, 10)
    other = logits_of(input_ids, -pixel_values)
    print("max |logit diff| inverted image: %.4f (top-10 logit spread %.4f)" % ((logits - other).abs().max(), top.values[0] - top.values[-1]))
    ids, generated, margins = input_ids, [], []
    for _ in range(new_tokens):
        row = logits_of(ids, pixel_values)
        t2 = torch.topk(row, 2)
        margins.append(float(t2.values[0] - t2.values[1]))
        generated.append(int(t2.indices[0]))
        ids = torch.cat([ids, t2.indices[:1].view(1, 1)], dim=1)
print("min top-2 margin: %.5f" % min(margins))
with open(os.path.join(model_dir, "reference_image.json"), "w") as f:
    json.dump({"width": width, "height": height, "prompt_ids": prompt_ids, "image_tokens": tokens,
               "embeddings": [round(v, 7) for v in embeddings.reshape(-1).tolist()],
               "top_ids": top.indices.tolist(), "top_logits": [round(v, 5) for v in top.values.tolist()], "greedy": generated}, f)
print("top", list(zip(top.indices.tolist(), [round(v, 5) for v in top.values.tolist()]))[:5])
print("greedy", generated)
