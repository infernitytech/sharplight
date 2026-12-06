#!/usr/bin/env python3
"""Reference outputs of vision models for the Sharplight vision tests.

Runs a Hugging Face image model (transformers) on an image and writes `sharplight-reference.json` into the model directory: the
pooled image embedding, the class logits (classifiers) and, for dual-tower models, text embeddings and zero-shot logits. The image is
also stored as `sharplight-sample.png` there, so that Sharplight and the reference see the same pixels.

Usage: vision-reference.py MODEL_DIR IMAGE [--text "a cat" --text "a dog" ...]
Python environment: torch (CPU), transformers, pillow, numpy (a venv, never the system Python).
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForUniversalSegmentation, AutoModelForDepthEstimation, AutoModelForSemanticSegmentation, AutoConfig, AutoImageProcessor, AutoProcessor, AutoModel, AutoModelForImageClassification, AutoModelForObjectDetection, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("image")
    parser.add_argument("--text", action="append", default=[])
    parser.add_argument("--size", type=int, default=0, help="resize to a square of this side (detection models with a fixed-size graph)")
    parser.add_argument("--suffix", default="", help="(as --suffix=-aspect) write sharplight-reference{suffix}.json / sharplight-sample{suffix}.png, e.g. a second, non-square reference")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    sample = os.path.join(args.model_dir, f"sharplight-sample{args.suffix}.png")
    image.save(sample)
    image = Image.open(sample).convert("RGB")
    config = AutoConfig.from_pretrained(args.model_dir)
    processor = AutoImageProcessor.from_pretrained(args.model_dir)
    extra = {"size": {"height": args.size, "width": args.size}} if args.size else {}
    if args.size and config.model_type in ("depth_anything", "dpt"):
        extra["keep_aspect_ratio"] = False
        # DPT's DINOv2 heads do not resize (they pad the image to a multiple of 14); Sharplight runs them on the fixed square.
        extra["do_resize"] = True
    pixels = processor(images=image, return_tensors="pt", **extra)["pixel_values"]
    result: dict = {"model_type": config.model_type, "pixel_sample": pixels.flatten()[:16].tolist()}

    with torch.no_grad():
        if config.model_type in ("clip", "siglip", "siglip2"):
            model = AutoModel.from_pretrained(args.model_dir).eval()
            # Projected features computed from the towers (the return type of get_*_features differs between transformers versions).
            project_image = model.visual_projection if config.model_type == "clip" else (lambda x: x)
            project_text = model.text_projection if config.model_type == "clip" else (lambda x: x)
            result["image_embedding"] = project_image(model.vision_model(pixel_values=pixels).pooler_output)[0].tolist()
            if args.text:
                tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
                padding = "max_length" if config.model_type != "clip" else True
                tokens = tokenizer(args.text, padding=padding, max_length=64 if config.model_type != "clip" else None, return_tensors="pt")
                result["texts"] = args.text
                result["token_ids"] = tokens["input_ids"].tolist()
                result["text_embeddings"] = project_text(model.text_model(**tokens).pooler_output).tolist()
                outputs = model(pixel_values=pixels, **tokens)
                result["logits_per_image"] = outputs.logits_per_image[0].tolist()
        elif getattr(config, "architectures", None) and "ForObjectDetection" in config.architectures[0]:
            model = AutoModelForObjectDetection.from_pretrained(args.model_dir).eval()
            outputs = model(pixel_values=pixels)
            result["logits"] = outputs.logits[0].flatten().tolist()
            result["logits_shape"] = list(outputs.logits[0].shape)
            result["boxes"] = outputs.pred_boxes[0].flatten().tolist()
            found = processor.post_process_object_detection(outputs, threshold=0.5, target_sizes=[(image.height, image.width)])[0]
            result["detections"] = [
                {"label": model.config.id2label[int(l)], "score": float(sc), "box": [float(v) for v in b]}
                for sc, l, b in zip(found["scores"], found["labels"], found["boxes"])
            ]
        elif getattr(config, "architectures", None) and "ForSemanticSegmentation" in config.architectures[0]:
            model = AutoModelForSemanticSegmentation.from_pretrained(args.model_dir).eval()
            logits = model(pixel_values=pixels).logits[0]
            result["logits_shape"] = list(logits.shape)
            result["logits"] = logits.flatten().tolist()
            up = torch.nn.functional.interpolate(logits[None], size=(image.height, image.width), mode="bilinear", align_corners=False)[0]
            result["label_map"] = up.argmax(0).flatten().tolist()
            result["labels"] = [model.config.id2label[i] for i in range(len(model.config.id2label))]
        elif config.model_type == "oneformer":
            # OneFormer (#970): one run per task token. The semantic scores at the mask resolution (OneFormer's processor resizes them only to the target
            # size), sampled every 101st value, and the label map; per task the token ids (task_inputs), the class logits, every 7th mask logit; the instance
            # (non-overlapping segments, task "instance") and panoptic post-processing at the image size.
            full = AutoProcessor.from_pretrained(args.model_dir)
            model = AutoModelForUniversalSegmentation.from_pretrained(args.model_dir).eval()
            size = [(image.height, image.width)]
            result["labels"] = [model.config.id2label[i] for i in range(len(model.config.id2label))]
            for task in ("semantic", "instance", "panoptic"):
                inputs = full(images=image, task_inputs=[task], return_tensors="pt")
                outputs = model(pixel_values=inputs["pixel_values"], task_inputs=inputs["task_inputs"])
                entry = {
                    "task_inputs": inputs["task_inputs"][0].int().tolist(),
                    "class_logits_shape": list(outputs.class_queries_logits[0].shape),
                    "class_logits": outputs.class_queries_logits[0].flatten().tolist(),
                    "mask_logits_shape": list(outputs.masks_queries_logits[0].shape),
                    "mask_logits_stride": 7,
                    "mask_logits_sample": outputs.masks_queries_logits[0].flatten()[::7].tolist(),
                }
                if task == "semantic":
                    result["pixel_sample"] = inputs["pixel_values"].flatten()[:16].tolist()
                    scores = torch.einsum("bqc, bqhw -> bchw", outputs.class_queries_logits.softmax(dim=-1)[..., :-1], outputs.masks_queries_logits.sigmoid())[0]
                    result["scores_shape"] = list(scores.shape)
                    result["scores_stride"] = 101
                    result["scores_sample"] = scores.flatten()[::101].tolist()
                    found = full.post_process_semantic_segmentation(outputs, target_sizes=size)[0]
                    result["label_map"] = (found if isinstance(found, torch.Tensor) else found["segmentation"]).flatten().tolist()
                elif task == "instance":
                    found = full.post_process_instance_segmentation(outputs, task_type="instance", target_sizes=size)[0]
                    seg = found["segmentation"]
                    result["instances"] = [
                        {"id": s["id"], "label_id": s["label_id"], "score": float(s["score"]), "area": int((seg == s["id"]).sum())}
                        for s in found["segments_info"]
                    ]
                    result["instance_segmentation"] = seg.flatten().int().tolist()
                else:
                    for name, fuse in (("panoptic", set()), ("panoptic_fused", set(range(len(model.config.id2label) // 2, len(model.config.id2label))))):
                        found = full.post_process_panoptic_segmentation(outputs, label_ids_to_fuse=fuse, target_sizes=size)[0]
                        result[name] = {
                            "segmentation": found["segmentation"].flatten().int().tolist(),
                            "segments": [{k: (float(v) if k == "score" else v) for k, v in s.items()} for s in found["segments_info"]],
                            "fuse": sorted(fuse),
                        }
                result.setdefault("tasks", {})[task] = entry
        elif getattr(config, "architectures", None) and "ForUniversalSegmentation" in config.architectures[0]:
            # Mask2Former: the semantic scores of post_process_semantic_segmentation before its final resize (masks at 384 px), sampled every 101st value
            # (the whole [K, 384, 384] tensor is too big for JSON), and the label map at the image size.
            model = AutoModelForUniversalSegmentation.from_pretrained(args.model_dir).eval()
            outputs = model(pixel_values=pixels)
            masks = torch.nn.functional.interpolate(outputs.masks_queries_logits, size=(384, 384), mode="bilinear", align_corners=False)
            scores = torch.einsum("bqc, bqhw -> bchw", outputs.class_queries_logits.softmax(dim=-1)[..., :-1], masks.sigmoid())[0]
            result["scores_shape"] = list(scores.shape)
            result["scores_stride"] = 101
            result["scores_sample"] = scores.flatten()[::101].tolist()
            found = processor.post_process_semantic_segmentation(outputs, target_sizes=[(image.height, image.width)])[0]
            label_map = found if isinstance(found, torch.Tensor) else found["segmentation"]
            result["label_map"] = label_map.flatten().tolist()
            result["labels"] = [model.config.id2label[i] for i in range(len(model.config.id2label))]
            # The segment_queries outputs (class logits whole, mask logits every 7th value) and the instance / panoptic post-processing at the image size (#723).
            result["class_logits_shape"] = list(outputs.class_queries_logits[0].shape)
            result["class_logits"] = outputs.class_queries_logits[0].flatten().tolist()
            result["mask_logits_shape"] = list(outputs.masks_queries_logits[0].shape)
            result["mask_logits_stride"] = 7
            result["mask_logits_sample"] = outputs.masks_queries_logits[0].flatten()[::7].tolist()
            size = [(image.height, image.width)]
            instances = processor.post_process_instance_segmentation(outputs, threshold=0.5, target_sizes=size, return_binary_maps=True)[0]
            maps = instances["segmentation"]
            result["instances"] = [
                {"label_id": s["label_id"], "score": s["score"], "area": int(maps[n].sum()) if maps is not None else 0}
                for n, s in enumerate(instances["segments_info"])
            ]
            for name, fuse in (("panoptic", set()), ("panoptic_fused", set(range(len(model.config.id2label) // 2, len(model.config.id2label))))):
                found = processor.post_process_panoptic_segmentation(outputs, label_ids_to_fuse=fuse, target_sizes=size)[0]
                result[name] = {
                    "segmentation": found["segmentation"].flatten().int().tolist(),
                    "segments": [{k: (float(v) if k == "score" else v) for k, v in s.items()} for s in found["segments_info"]],
                    "fuse": sorted(fuse),
                }
        elif getattr(config, "architectures", None) and "ForDepthEstimation" in config.architectures[0]:
            model = AutoModelForDepthEstimation.from_pretrained(args.model_dir).eval()
            depth = model(pixel_values=pixels).predicted_depth[0]
            result["depth_shape"] = list(depth.shape)
            result["depth"] = depth.flatten().tolist()
            resized = torch.nn.functional.interpolate(depth[None, None], size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
            result["depth_resized_sample"] = resized.flatten()[::997].tolist()
        elif getattr(config, "architectures", None) and "ForImageClassification" in config.architectures[0]:
            model = AutoModelForImageClassification.from_pretrained(args.model_dir).eval()
            outputs = model(pixel_values=pixels, output_hidden_states=True)
            result["logits"] = outputs.logits[0].tolist()
            result["labels"] = [model.config.id2label[i] for i in range(len(model.config.id2label))]
            result["pooled"] = model.base_model(pixel_values=pixels).last_hidden_state[0, 0].tolist()
        else:
            model = AutoModel.from_pretrained(args.model_dir).eval()
            out = model(pixel_values=pixels)
            result["pooled"] = out.last_hidden_state[0, 0].tolist()
            result["patch_mean"] = out.last_hidden_state[0, 1 + getattr(config, "num_register_tokens", 0):].mean(0).tolist()

    with open(os.path.join(args.model_dir, f"sharplight-reference{args.suffix}.json"), "w") as f:
        json.dump(result, f)
    print({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in result.items()})


if __name__ == "__main__":
    main()
