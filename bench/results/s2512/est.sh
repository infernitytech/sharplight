#!/bin/bash
# usage: est.sh <probe dll> -> factory estimates only
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_SCRATCH=$HOME/scratch/2512
P=$1; M=$HOME/models
e() { local kind=$1 path=$2 name=$3; shift 3; r=$(env PROBE_GRAPHS=1 "$@" timeout 300 dotnet $P $kind $path 2>&1 | grep -m1 "^factory"); echo "$name: $r"; }
for m in whisper-tiny whisper-small distil-large-v3.5 moonshine-base canary-1b-v2 parakeet-tdt-0.6b-v3 nemotron-3.5-asr-streaming-0.6b GigaAM-v3-rnnt wav2vec2-base-960h Qwen3-ASR-0.6B; do e speech-recognition $M/hf/$m asr-$m; done
for m in kokoro pocket-tts Qwen3-TTS-12Hz-0.6B-CustomVoice Qwen3-TTS-12Hz-1.7B-VoiceDesign chatterbox Qwen3-TTS-12Hz-0.6B-Base; do e speech-synthesis $M/tts/$m tts-$m; done
e ocr $M/hf/GLM-OCR ocr-GLM-OCR
for m in trocr-base-printed GOT-OCR-2.0-hf PP-OCRv5_server_det_safetensors PP-OCRv5_mobile_det_safetensors PP-OCRv6_medium_det_safetensors; do e ocr $M/vision/$m ocr-$m; done
e video-generation $HOME/scratch/2512/mm/tiny-random-minimax-h3-pipeline/diffusion_models/minimax_h3_fl2va_tiny.safetensors vid-minimax-h3-tiny
for m in wan/t2v wan/i2v wan/a14b wan/ti2v cogvideox/2b cogvideox/5b-i2v cogvideox/1.5; do e video-generation $M/video/tiny-random-${m%%/*}/${m#*/}/diffusers vid-${m//\//-}; done
for m in ltx hunyuan-video mochi; do e video-generation $M/video/tiny-random-$m/diffusers vid-$m; done
e video-generation $M/video/tiny-random-cogvideox/2b/tiled vid-cogvideox-2b-tiled
e image-upscaling $M/vision/realesrgan-x4plus/RealESRGAN_x4plus.pth up-realesrgan
e image-segmentation $M/vision/slm/sam2.1-hiera-tiny.slm seg-sam2
for m in slm/segformer-b0-ade-512.slm mask2former-swin-tiny-ade-semantic mask2former-swin-large-coco-panoptic oneformer-ade20k-dinat-large oneformer-ade20k-swin-large; do e image-segmentation-semantic $M/vision/$m sem-$(basename $m); done
