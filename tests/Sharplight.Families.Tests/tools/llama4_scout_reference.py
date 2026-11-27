"""End-to-end reference for a Llama 4 GGUF + mmproj (issue #166): transformers' Llama4ForConditionalGeneration in float32 on the files' own weights
(the GGUF tensors dequantized and mapped back to their Hugging Face names), fed by the release's Llama4Processor (torchvision, bfloat16 pixels).

Usage: python llama4_scout_reference.py <config_dir> <text.gguf> <mmproj.gguf> <image.png | -> <out.json> [--gguf-py <llama.cpp>/gguf-py] [--tokens N]
    [--prompt TEXT]

<config_dir> holds the release's config.json, preprocessor_config.json, processor_config.json and tokenizer files (e.g. unsloth/
Llama-4-Scout-17B-16E-Instruct without the weights). The text GGUF may be a cut of the release (tools/truncate-gguf-remote.py: the first blocks,
the first experts): block_count and expert_count are read from it, the per-layer no_rope_layers keep their first entries. Scout in float32 needs
~440 GB, so a cut with a few blocks and two experts (~15 GB) is what fits next to other jobs. llama.cpp's converter leaves Llama 4's q / k
unpermuted and splits gate_up_proj into ffn_gate_exps / ffn_up_exps ([E, F, H]) and down_proj into ffn_down_exps ([E, H, F]).

The prompt is the user turn [image, "Describe this image."] (text only with "-" instead of an image) rendered by the processor's chat template
with the generation prompt. Writes "prompt_ids" (image placeholders expanded), "top_ids" / "top_logits" (the 10 largest logits after the prompt)
"greedy" (N ids, default 16, argmax of forward passes) and "margins" (each greedy step's top-1 / top-2 logit distance). Needs torch, torchvision, transformers >= 5 and gguf.
"""
import json
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor
from transformers.models.llama4.modeling_llama4 import Llama4ForConditionalGeneration


def option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


valued = {i + 1 for i, a in enumerate(sys.argv) if a in ("--gguf-py", "--tokens", "--prompt")}
args = [a for i, a in enumerate(sys.argv) if i > 0 and i not in valued and not a.startswith("--")]
config_dir, text_gguf, mmproj, png, out = args
if option("--gguf-py"):
    sys.path.insert(0, option("--gguf-py"))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

tokens = int(option("--tokens", "16"))
question = option("--prompt", "Describe this image.")
torch.set_num_threads(16)

reader = gguf.GGUFReader(text_gguf)


def field(name):
    f = reader.fields[name]
    return f.parts[f.data[0]][0].item()


blocks = field("llama4.block_count")
experts = field("llama4.expert_count")
config = AutoConfig.from_pretrained(config_dir)
tc = config.text_config
tc.no_rope_layers = list(tc.no_rope_layers)[:blocks]
tc.moe_layers = [i for i in tc.moe_layers if i < blocks]
if getattr(tc, "layer_types", None):
    tc.layer_types = list(tc.layer_types)[:blocks]
tc.num_hidden_layers = blocks
tc.num_local_experts = experts
for c in (config, tc, config.vision_config):
    c.dtype = torch.float32
with torch.device("meta"):
    model = Llama4ForConditionalGeneration(config)
model = model.eval()


def tensor(t):
    data = dequantize(t.data, t.tensor_type) if t.tensor_type not in (gguf.GGMLQuantizationType.F32,) else np.array(t.data)
    return torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))


state = {}
text = "language_model.model."
top = {"token_embd.weight": text + "embed_tokens.weight", "output_norm.weight": text + "norm.weight", "output.weight": "language_model.lm_head.weight"}
block = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
         "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate_inp": "feed_forward.router",
         "ffn_gate_shexp": "feed_forward.shared_expert.gate_proj", "ffn_up_shexp": "feed_forward.shared_expert.up_proj",
         "ffn_down_shexp": "feed_forward.shared_expert.down_proj", "ffn_gate": "feed_forward.gate_proj", "ffn_up": "feed_forward.up_proj",
         "ffn_down": "feed_forward.down_proj"}
gates = {}
for t in reader.tensors:
    if t.name == "rope_freqs.weight":
        continue        # llama3 frequency factors, which transformers computes from rope_scaling
    data = tensor(t)
    if t.name in top:
        state[top[t.name]] = data
        continue
    _, il, module, kind = t.name.split(".")
    prefix = f"{text}layers.{il}."
    if module in ("ffn_gate_exps", "ffn_up_exps"):
        gates.setdefault(il, {})[module] = data        # [E, F, H]
        if len(gates[il]) == 2:
            g = gates[il].pop("ffn_gate_exps")
            u = gates[il].pop("ffn_up_exps")
            state[prefix + "feed_forward.experts.gate_up_proj"] = torch.cat([g, u], dim=1).transpose(1, 2).contiguous()
        continue
    if module == "ffn_down_exps":
        state[prefix + "feed_forward.experts.down_proj"] = data.transpose(1, 2).contiguous()     # [E, H, F] -> [E, F, H]
        continue
    state[prefix + f"{block[module]}.{kind}"] = data
del reader

vblock = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_out": "self_attn.o_proj",
          "ln1": "input_layernorm", "ln2": "post_attention_layernorm", "attn_post_norm": "post_attention_layernorm",
          "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2"}
vtop = {"v.patch_embd.weight": "patch_embedding.linear.weight", "v.class_embd": "class_embedding",
        "v.position_embd.weight": "positional_embedding_vlm", "v.pre_ln.weight": "layernorm_pre.weight", "v.pre_ln.bias": "layernorm_pre.bias",
        "v.post_ln.weight": "layernorm_post.weight", "v.post_ln.bias": "layernorm_post.bias",
        "mm.model.mlp.1.weight": "vision_adapter.mlp.fc1.weight", "mm.model.mlp.2.weight": "vision_adapter.mlp.fc2.weight"}
for t in gguf.GGUFReader(mmproj).tensors:
    data = tensor(t)
    if t.name == "mm.model.fc.weight":
        state["multi_modal_projector.linear_1.weight"] = data
        continue
    if t.name in vtop:
        name = vtop[t.name]
    else:
        _, _, il, module, kind = t.name.split(".")
        name = f"model.layers.{il}.{vblock[module]}.{kind}"
    state["vision_model." + name] = data

expected = model.state_dict()
for k, v in state.items():
    if k not in expected:
        raise SystemExit(f"unexpected weight {k}")
    state[k] = v.reshape(expected[k].shape)
missing = sorted(k for k in expected if k not in state)
if missing:
    raise SystemExit(f"weights missing from the GGUF files: {missing}")
model.load_state_dict(state, assign=True, strict=True)
del state
# The rotary modules' buffers (text inverse frequencies, the vision tower's freqs_ci) were created on the meta device: build them again on the CPU.
for name, module in list(model.named_modules()):
    if any(b.is_meta for b in module.buffers(recurse=False)) and hasattr(module, "config"):
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        with torch.device("cpu"):
            setattr(parent, child, type(module)(module.config))
for name, buf in model.named_buffers():
    if buf.is_meta:
        raise SystemExit(f"buffer {name} still on the meta device")

processor = AutoProcessor.from_pretrained(config_dir)
content = [{"type": "text", "text": question}]
images = None
if png != "-":
    content.insert(0, {"type": "image"})
    images = [Image.open(png).convert("RGB")]
prompt = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
inputs = processor(text=prompt, images=images, return_tensors="pt", add_special_tokens=False)   # the template writes BOS itself
ids = inputs["input_ids"]
extra = {"pixel_values": inputs["pixel_values"].to(torch.float32)} if images else {}

with torch.no_grad():
    result = model(input_ids=ids, use_cache=True, **extra)
    logits = result.logits[0, -1]
    past = result.past_key_values
    top_logits, top_ids = torch.topk(logits, 10)
    greedy = []
    margins = []
    while len(greedy) < tokens:
        two = torch.topk(logits, 2).values
        margins.append(float(two[0] - two[1]))
        nxt = int(torch.argmax(logits))
        greedy.append(nxt)
        step = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past = step.past_key_values
        logits = step.logits[0, -1]

with open(out, "w") as f:
    json.dump({"prompt": prompt, "prompt_ids": ids[0].tolist(), "top_ids": top_ids.tolist(), "top_logits": top_logits.tolist(), "greedy": greedy, "margins": margins,
               "text": processor.tokenizer.decode(greedy)}, f)
print(prompt)
print("top", list(zip(top_ids.tolist(), [round(x, 4) for x in top_logits.tolist()])))
print("greedy", greedy, repr(processor.tokenizer.decode(greedy)))
