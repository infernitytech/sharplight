"""Image references for the tiny Gemma 3, Idefics3, LFM2-VL and InternVL checkpoints of mk_tiny_siglip_vl.py and the tiny Mistral 3 of
mk_tiny_mistral3_vl.py and the tiny MiniCPM-V 4.6 of mk_tiny_minicpmv.py and the tiny PaliGemma (-vl) of mk_tiny_paligemma.py from Hugging Face
transformers (fp32).

Usage: python siglip_vl_reference.py <model_dir> [--new-tokens N]

Feeds synthetic, already normalized views (value(y, x, c) = sin(0.031·x + 0.017·(c + 1)·y + 0.5·c), the formula of the C# tests) straight into
the tower, bypassing resizing and normalization, so that only the tower, the prompt layout and the language model are compared:
- gemma3: one 64×64 image; the prompt expands the chat template's <start_of_image> to <start_of_image>, the image rows and <end_of_image>
  (llama.cpp's layout; transformers' processor adds "\\n\\n" around it). token_type_ids mark the image rows, so the rows of the image attend
  to each other (transformers' blockwise mask, llama.cpp's non-causal image batch; issue #98).
  The input projection is rounded to f16 first, as llama.cpp's converter stores it.
- gemma4: one 192×144 image (a 12×9 patch grid, 4×3 = 12 pooled tokens) as the processor's patches ([P, 16·16·3], (x, y) positions); the
  model maps pixels by 2x − 1 itself, so the sine pattern is fed as (sine + 1) / 2. The prompt expands <|image|> to <|image>, the image rows
  and <image|> (Gemma4Processor.replace_image_token); mm_token_type_ids mark the image rows, so with use_bidirectional_attention "vision" the
  rows of the image attend to each other in the sliding-window layers only (create_masks_for_vision_model; issue #104).
- paligemma: one image of the tower's size; the prompt is PaliGemmaProcessor's (the image tokens, <bos>, "caption en", "\\n") with
  token_type_ids 0 for every prompt row, so the whole prompt is one bidirectional prefix (issue #105); the generated rows are causal.
  "prompt_ids" holds one <image> placeholder; --mask-check prints how far the causal logits are from the prefix ones.
- idefics3: a 2×1 tile grid cut from a 128×64 image plus an overview whose values are the negated 64×64 pattern; the prompt layout is the
  processor's own (Idefics3Processor.replace_image_token).
- lfm2_vl: a 2×1 grid of 128-pixel tiles cut from a 256×128 image plus a 96×32 thumbnail (negated pattern; its 2×6 patch grid resamples the 4×4
  position grid down along the rows and up along the columns); the views go through the NaFlex padding and attention mask as the processor
  would pass them, the prompt layout is Lfm2VlProcessor._build_image_tokens'.
- internvl: a 2×1 tile grid cut from a 128×64 image plus the thumbnail (the negated 64×64 pattern) last, as the model's dynamic tiling; the
  prompt replaces the chat template's <IMG_CONTEXT> with <img>, one <IMG_CONTEXT> per image row and </img> (InternVLProcessor).
- minicpmv4_6: a 96×64 overview (the negated pattern) first, then a 2×1 grid of 64×96 slices cut from a 128×96 image, NaViT-packed with their
  patch grids as target_sizes; the prompt is MiniCPMV4_6Processor's (<image_id>0</image_id>, the overview's rows framed by <image> / </image>,
  each slice's by <slice> / </slice>, a newline between slice rows). minicpmv4_7 (the tiny MiniCPM-V 4.7 of mk_tiny_minicpmv.py --v47): the same
  views and prompt, mm_token_type_ids marking the image rows, so the model lays them out on its canvas of M-RoPE positions; "positions" holds
  those positions ([T, H, W] per prompt row, MiniCPMV4_7Model.get_rope_index).
- mistral3 / llava (the tiny LLaVA + Pixtral of mk_tiny_llava_pixtral.py, no merger: 8×6 tokens): one 64×48 image (an 8×6 patch grid, 4×3
  merged tokens); the prompt is the processor's ([IMG] per merged token, [IMG_BREAK]
  after every row but the last, [IMG_END]). llama.cpp's mmproj appends the [IMG_BREAK] embedding in the tower, so the reference embeddings
  hold those rows too (the text model's [IMG_BREAK] embedding) and "expanded_ids" writes them as [IMG].
- llama4: a 2×1 tile grid cut from a 112×56 image plus the global view (the negated 56×56 pattern) last, as Llama4ImageProcessor; the prompt
  replaces the chat template's <|image|> with Llama4Processor._prompt_split_image (<|image_start|>, per tile <|patch|> per image row,
  <|tile_x_separator|> between the tiles of a row, <|tile_y_separator|> after it, <|image|>, the global view's rows, <|image_end|>). Needs
  torchvision (AutoProcessor).
Writes <model_dir>/reference_image.json: the embeddings (all views, in output order), the top-10 logits of the last prompt row, the greedy
continuation with each step's runner-up token and top-2 logit margin ("greedy_runner_up", "greedy_margins") and "prompt_ids" with one
placeholder per image (the runtime expands it).
"""
import json
import os
import sys

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

model_dir = sys.argv[1]
new_tokens = int(sys.argv[sys.argv.index("--new-tokens") + 1]) if "--new-tokens" in sys.argv else 16
config = AutoConfig.from_pretrained(model_dir)
model = getattr(transformers, config.architectures[0]).from_pretrained(model_dir, dtype=torch.float32).eval()
tokenizer = AutoTokenizer.from_pretrained(model_dir)


def sine(width, height):
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack([np.sin(0.031 * x + 0.017 * (c + 1) * y + 0.5 * c) for c in range(3)], axis=0).astype(np.float32)   # [C, H, W]


result = {}
with torch.no_grad():
    if config.model_type == "gemma3":
        # llama.cpp's converter always stores mm.input_projection in f16; the reference uses the same rounded weight.
        w = model.model.multi_modal_projector.mm_input_projection_weight
        w.copy_(w.half().float())
        side = config.vision_config.image_size
        pixel_values = torch.from_numpy(sine(side, side))[None]
        embeddings = model.model.get_image_features(pixel_values).pooler_output.reshape(-1, config.text_config.hidden_size)
        text = "<bos><start_of_turn>user\n<start_of_image>Describe this image.<end_of_turn>\n<start_of_turn>model\n"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        boi, eoi = config.boi_token_index, config.eoi_token_index
        expanded = []
        for t in prompt_ids:
            expanded.extend([boi] + [config.image_token_index] * config.mm_tokens_per_image + [eoi] if t == boi else [t])
        input_ids = torch.tensor([expanded])
        token_type_ids = (input_ids == config.image_token_index).long()
        kwargs = dict(pixel_values=pixel_values, token_type_ids=token_type_ids)
        result.update(width=side, height=side)
    elif config.model_type == "paligemma":
        side = config.vision_config.image_size
        pixel_values = torch.from_numpy(sine(side, side))[None]
        embeddings = model.model.get_image_features(pixel_values).pooler_output.reshape(-1, config.text_config.hidden_size)
        text = "<image><bos>caption en\n"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        image = config.image_token_index
        expanded = []
        for t in prompt_ids:
            expanded.extend([image] * int(embeddings.shape[0]) if t == image else [t])
        input_ids = torch.tensor([expanded])
        kwargs = dict(pixel_values=pixel_values, token_type_ids=torch.zeros_like(input_ids))
        result.update(width=side, height=side, expanded_ids=expanded)
        if "--mask-check" in sys.argv:
            # transformers' sdpa path attends over the whole prompt without token_type_ids, so the causal logits come from the eager path.
            eager = type(model).from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager").eval()
            prefix = eager(input_ids=input_ids, **kwargs).logits[0, -1]
            causal = eager(input_ids=input_ids, pixel_values=pixel_values).logits[0, -1]
            print("max |logit diff| prefix vs causal", (prefix - causal).abs().max().item())
    elif config.model_type == "gemma4":
        from transformers.models.gemma4.image_processing_gemma4 import convert_image_to_patches
        width, height = 192, 144
        ps = config.vision_config.patch_size
        image = torch.from_numpy((sine(width, height) + 1) / 2)
        pixel_values = convert_image_to_patches(image, ps)[None]
        grid = torch.meshgrid(torch.arange(width // ps), torch.arange(height // ps), indexing="xy")
        image_position_ids = torch.stack(grid, dim=-1).reshape(1, -1, 2)
        features = model.model.get_image_features(pixel_values, image_position_ids)
        embeddings = torch.cat(list(features.pooler_output)).reshape(-1, config.text_config.hidden_size)
        text = "<bos><|turn>user\n<|image|>Describe this image.<turn|>\n<|turn>model\n"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        expanded = []
        for t in prompt_ids:
            expanded.extend([config.boi_token_id] + [config.image_token_id] * int(embeddings.shape[0]) + [config.eoi_token_id]
                            if t == config.image_token_id else [t])
        input_ids = torch.tensor([expanded])
        mm_token_type_ids = (input_ids == config.image_token_id).long()
        kwargs = dict(pixel_values=pixel_values, image_position_ids=image_position_ids, mm_token_type_ids=mm_token_type_ids)
        result.update(width=width, height=height, expanded_ids=expanded)
        if "--mask-check" in sys.argv:
            # How much the mask matters: the last prompt row's logits without the mask and with it on every layer (Gemma 3's form).
            from transformers.models.gemma4 import modeling_gemma4 as m
            base = model(input_ids=input_ids, **kwargs).logits[0, -1]
            causal = model(input_ids=input_ids, pixel_values=pixel_values, image_position_ids=image_position_ids).logits[0, -1]
            original = m.create_masks_for_vision_model
            def everywhere(**kw):
                masks = original(**kw)
                return {"full_attention": m.create_causal_mask(**{k: v for k, v in kw.items() if k != "block_sequence_ids"},
                                                               or_mask_function=m.blockwise_overlay(kw["block_sequence_ids"])),
                        "sliding_attention": masks["sliding_attention"]}
            m.create_masks_for_vision_model = everywhere
            all_layers = model(input_ids=input_ids, **kwargs).logits[0, -1]
            m.create_masks_for_vision_model = original
            print("max |logit diff| vs causal", (base - causal).abs().max().item(), "vs all layers", (base - all_layers).abs().max().item())
    elif config.model_type in ("mistral3", "llava"):
        width, height = 64, 48
        pixel_values = torch.from_numpy(sine(width, height))[None]
        image_sizes = torch.tensor([[height, width]])
        if config.model_type == "llava":
            features = model.model.get_image_features(pixel_values=pixel_values, image_sizes=image_sizes, vision_feature_layer=-1,
                                                      vision_feature_select_strategy="full")
        else:
            features = model.model.get_image_features(pixel_values=pixel_values, image_sizes=image_sizes)
        features = features.pooler_output if hasattr(features, "pooler_output") else features
        features = torch.cat(list(features)) if isinstance(features, (list, tuple)) else features
        features = features.reshape(-1, config.text_config.hidden_size)
        step = config.vision_config.patch_size * getattr(config, "spatial_merge_size", 1)
        rows, columns = height // step, width // step
        img, brk, end = (tokenizer.convert_tokens_to_ids(t) for t in ("[IMG]", "[IMG_BREAK]", "[IMG_END]"))
        break_row = model.get_input_embeddings().weight[brk][None]
        grid = features.reshape(rows, columns, -1)
        embeddings = torch.cat([torch.cat([grid[r], break_row]) if r < rows - 1 else grid[r] for r in range(rows)])
        text = "<s>[INST][IMG]Describe this image.[/INST]"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        expanded = []
        for t in prompt_ids:
            if t != img:
                expanded.append(t)
                continue
            for r in range(rows):
                expanded.extend([img] * columns + [brk if r < rows - 1 else end])
        input_ids = torch.tensor([expanded])
        kwargs = dict(pixel_values=pixel_values, image_sizes=image_sizes)
        # The C# prompt check compares image rows as the placeholder: the break rows are tower rows there.
        result.update(width=width, height=height, expanded_ids=[img if t == brk else t for t in expanded])
    elif config.model_type == "lfm2_vl":
        ps = config.vision_config.patch_size
        tile, columns, rows = 128, 2, 1
        tw, th = 96, 32
        canvas = sine(columns * tile, rows * tile)
        views = [canvas[:, r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] for r in range(rows) for c in range(columns)] + [-sine(tw, th)]
        patched = []
        shapes = []
        for v in views:
            c_, h_, w_ = v.shape
            patches = v.reshape(c_, h_ // ps, ps, w_ // ps, ps).transpose(1, 3, 2, 4, 0).reshape((h_ // ps) * (w_ // ps), ps * ps * c_)
            patched.append(patches)
            shapes.append([h_ // ps, w_ // ps])
        longest = max(p.shape[0] for p in patched)
        pixel_values = torch.zeros(len(views), longest, ps * ps * 3)
        mask = torch.zeros(len(views), longest, dtype=torch.int32)
        for i, p in enumerate(patched):
            pixel_values[i, :p.shape[0]] = torch.from_numpy(np.ascontiguousarray(p))
            mask[i, :p.shape[0]] = 1
        spatial = torch.tensor(shapes)
        embeddings = torch.cat(list(model.model.get_image_features(pixel_values=pixel_values, spatial_shapes=spatial, pixel_attention_mask=mask).pooler_output))
        processor = AutoProcessor.from_pretrained(model_dir)
        text = "<|startoftext|><|im_start|>user\n<image>Describe this image.<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        per_tile = (tile // ps // 2) ** 2
        thumb = (th // ps // 2) * (tw // ps // 2)
        expanded_text = text.replace("<image>", processor._build_image_tokens(rows, columns, per_tile, thumb, True, True))
        input_ids = torch.tensor([tokenizer(expanded_text, add_special_tokens=False).input_ids])
        kwargs = dict(pixel_values=pixel_values, spatial_shapes=spatial, pixel_attention_mask=mask)
        result.update(width=columns * tile, height=rows * tile, tile_columns=columns, tile_rows=rows, thumbnail_width=tw, thumbnail_height=th,
                      expanded_ids=input_ids[0].tolist())
    elif config.model_type == "internvl":
        size = config.vision_config.image_size
        tile = size[0] if isinstance(size, (list, tuple)) else size
        columns, rows = 2, 1
        canvas = sine(columns * tile, rows * tile)
        views = [canvas[:, r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] for r in range(rows) for c in range(columns)] + [-sine(tile, tile)]
        pixel_values = torch.from_numpy(np.ascontiguousarray(np.stack(views)))                          # [views, C, T, T]
        embeddings = model.model.get_image_features(pixel_values, vision_feature_layer=config.vision_feature_layer,
                                                    vision_feature_select_strategy=config.vision_feature_select_strategy).pooler_output
        embeddings = embeddings.reshape(-1, config.text_config.hidden_size)
        text = "<|im_start|>user\n<IMG_CONTEXT>\nDescribe this image.<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        image = "<img>" + "<IMG_CONTEXT>" * int(embeddings.shape[0]) + "</img>"
        input_ids = torch.tensor([tokenizer(text.replace("<IMG_CONTEXT>", image), add_special_tokens=False).input_ids])
        kwargs = dict(pixel_values=pixel_values)
        result.update(width=columns * tile, height=rows * tile, tile_columns=columns, tile_rows=rows, expanded_ids=input_ids[0].tolist())
    elif config.model_type == "llama4":
        tile = config.vision_config.image_size
        columns, rows = 2, 1
        canvas = sine(columns * tile, rows * tile)
        views = [canvas[:, r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] for r in range(rows) for c in range(columns)] + [-sine(tile, tile)]
        pixel_values = torch.from_numpy(np.ascontiguousarray(np.stack(views)))                          # [views, C, T, T]
        features = model.get_image_features(pixel_values=pixel_values).last_hidden_state
        embeddings = model.multi_modal_projector(features.reshape(-1, features.shape[-1]))
        text = "<|begin_of_text|><|header_start|>user<|header_end|>\n\n<|image|>Describe this image.<|eot|><|header_start|>assistant<|header_end|>\n\n"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        processor = AutoProcessor.from_pretrained(model_dir)
        per_tile = int(embeddings.shape[0]) // len(views)
        input_ids = torch.tensor([tokenizer(text.replace("<|image|>", processor._prompt_split_image((rows, columns), per_tile)),
                                            add_special_tokens=False).input_ids])
        kwargs = dict(pixel_values=pixel_values)
        result.update(width=columns * tile, height=rows * tile, tile_columns=columns, tile_rows=rows, expanded_ids=input_ids[0].tolist())
    elif config.model_type in ("minicpmv4_6", "minicpmv4_7"):
        ps = config.vision_config.patch_size
        divisor = 4 if config.downsample_mode == "4x" else 16
        ow, oh = 96, 64
        sw, sh, columns, rows = 64, 96, 2, 1
        canvas = sine(columns * sw, rows * sh)
        views = [-sine(ow, oh)] + [canvas[:, r * sh:(r + 1) * sh, c * sw:(c + 1) * sw] for r in range(rows) for c in range(columns)]
        # NaViT packing (MiniCPMV4_6ImageProcessorPil.reshape_by_patch): [C, ps, patches·ps] per view, concatenated.
        packed = [v.reshape(3, v.shape[1] // ps, ps, v.shape[2] // ps, ps).transpose(0, 2, 1, 3, 4).reshape(3, ps, -1) for v in views]
        pixel_values = torch.from_numpy(np.ascontiguousarray(np.concatenate(packed, axis=-1)))[None]
        target_sizes = torch.tensor([[v.shape[1] // ps, v.shape[2] // ps] for v in views], dtype=torch.int32)
        embeddings = torch.cat(list(model.model.get_image_features(pixel_values, target_sizes).pooler_output))
        text = "<|im_start|>user\n<|image_pad|>\nDescribe this image.<|im_end|>\n<|im_start|>assistant\n"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        # MiniCPMV4_6Processor.replace_image_token with the image id prefix (_prepend_local_ids).
        counts = [int(h * w) // divisor for h, w in target_sizes.tolist()]
        image = "<image_id>0</image_id><image>" + "<|image_pad|>" * counts[0] + "</image>" + "\n".join(
            "".join("<slice>" + "<|image_pad|>" * counts[1 + r * columns + c] + "</slice>" for c in range(columns)) for r in range(rows))
        input_ids = torch.tensor([tokenizer(text.replace("<|image_pad|>", image), add_special_tokens=False).input_ids])
        kwargs = dict(pixel_values=pixel_values, target_sizes=target_sizes)
        if config.model_type == "minicpmv4_7":
            kwargs["mm_token_type_ids"] = (input_ids == config.image_token_id).int()
            result["positions"] = model.model.get_rope_index(input_ids, kwargs["mm_token_type_ids"], target_sizes)[0][:, 0].tolist()
        result.update(width=columns * sw, height=rows * sh, tile_columns=columns, tile_rows=rows, overview_width=ow, overview_height=oh,
                      expanded_ids=input_ids[0].tolist())
    else:
        tile = config.vision_config.image_size
        columns, rows = 2, 1
        canvas = sine(columns * tile, rows * tile)
        views = [canvas[:, r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] for r in range(rows) for c in range(columns)] + [-sine(tile, tile)]
        pixel_values = torch.from_numpy(np.ascontiguousarray(np.stack(views)))[None]                     # [1, views, C, T, T]
        embeddings = torch.cat(model.model.get_image_features(pixel_values).pooler_output)
        processor = AutoProcessor.from_pretrained(model_dir)
        text = "<|im_start|>User:<image>Describe this image.<end_of_utterance>\nAssistant:"
        prompt_ids = tokenizer(text, add_special_tokens=False).input_ids
        expanded_text = text.replace("<image>", processor.replace_image_token({"rows": [[rows]], "cols": [[columns]]}, 0))
        input_ids = torch.tensor([tokenizer(expanded_text, add_special_tokens=False).input_ids])
        kwargs = dict(pixel_values=pixel_values, pixel_attention_mask=torch.ones(1, len(views), tile, tile, dtype=torch.bool))
        result.update(width=columns * tile, height=rows * tile, tile_columns=columns, tile_rows=rows, expanded_ids=input_ids[0].tolist())

    logits = model(input_ids=input_ids, **kwargs).logits[0, -1]
    top = torch.topk(logits, 10)
    out = model.generate(input_ids=input_ids, **kwargs, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                         output_logits=True, return_dict_in_generate=True)
    generated = out.sequences[0, input_ids.shape[1]:].tolist()
    # Each greedy step's top two tokens and their logit margin: a GPU may flip a near tie, the C# test accepts the runner-up there.
    steps = [torch.topk(l[0], 2) for l in out.logits]

result.update({
    "prompt_ids": prompt_ids, "image_tokens": int(embeddings.shape[0]),
    "embeddings": [round(v, 7) for v in embeddings.reshape(-1).tolist()],
    "top_ids": top.indices.tolist(), "top_logits": [round(v, 5) for v in top.values.tolist()], "greedy": generated,
    "greedy_runner_up": [t.indices[1].item() for t in steps], "greedy_margins": [round((t.values[0] - t.values[1]).item(), 5) for t in steps],
})
with open(os.path.join(model_dir, "reference_image.json"), "w") as f:
    json.dump(result, f)
print("tokens", result["image_tokens"], "top", list(zip(result["top_ids"], result["top_logits"]))[:5])
print("greedy", generated)
