#!/bin/bash
# usage: run.sh <outdir>
eval "$(~/.dotnetup/dotnetup env script --shell bash --dotnet --dotnetup)" 2>/dev/null
export SHARPLIGHT_SCRATCH=$HOME/scratch/2512
OUT=$1; mkdir -p $OUT
P=$HOME/.multiclaude/workspaces/sharplight~multi/slot-1/sharplight/bench/s2449/TaskFootprintProbe/bin/Release/net11.0/TaskFootprintProbe.dll
M=$HOME/models
run() { # kind path name [env...]
  local kind=$1 path=$2 name=$3; shift 3
  env PROBE_GRAPHS=1 PROBE_COMPILE=1 "$@" timeout 900 dotnet $P $kind $path > $OUT/$name.txt 2>&1
  echo "$name: $(grep -E '^peak|^factory' $OUT/$name.txt | tr '\n' ' ')"
}
for m in whisper-tiny whisper-small distil-large-v3.5 moonshine-base canary-1b-v2 parakeet-tdt-0.6b-v3 nemotron-3.5-asr-streaming-0.6b GigaAM-v3-rnnt wav2vec2-base-960h Qwen3-ASR-0.6B; do run speech-recognition $M/hf/$m asr-$m; done
for m in kokoro pocket-tts Qwen3-TTS-12Hz-0.6B-CustomVoice Qwen3-TTS-12Hz-1.7B-VoiceDesign; do run speech-synthesis $M/tts/$m tts-$m; done
for m in chatterbox Qwen3-TTS-12Hz-0.6B-Base; do run speech-synthesis $M/tts/$m tts-$m PROBE_VOICE=$M/audio/jfk.wav; done
run ocr $M/hf/GLM-OCR ocr-GLM-OCR
for m in trocr-base-printed GOT-OCR-2.0-hf PP-OCRv5_server_det_safetensors PP-OCRv5_mobile_det_safetensors PP-OCRv6_medium_det_safetensors; do run ocr $M/vision/$m ocr-$m; done
run video-generation $HOME/scratch/2512/mm/tiny-random-minimax-h3-pipeline/diffusion_models/minimax_h3_fl2va_tiny.safetensors vid-minimax-h3-tiny
for m in wan/t2v wan/i2v wan/a14b wan/ti2v cogvideox/2b cogvideox/5b-i2v cogvideox/1.5; do run video-generation $M/video/tiny-random-${m%%/*}/${m#*/}/diffusers vid-${m//\//-}; done
for m in ltx hunyuan-video mochi; do run video-generation $M/video/tiny-random-$m/diffusers vid-$m; done
run video-generation $M/video/tiny-random-cogvideox/2b/tiled vid-cogvideox-2b-tiled
run image-upscaling $M/vision/realesrgan-x4plus/RealESRGAN_x4plus.pth up-realesrgan
run image-segmentation $M/vision/slm/sam2.1-hiera-tiny.slm seg-sam2
for m in slm/segformer-b0-ade-512.slm mask2former-swin-tiny-ade-semantic mask2former-swin-large-coco-panoptic oneformer-ade20k-dinat-large oneformer-ade20k-swin-large; do run image-segmentation-semantic $M/vision/$m sem-$(basename $m); done
