"""llama.cpp's Qwen3-TTS mmproj converter for models without a speaker encoder (CustomVoice / VoiceDesign).

llama.cpp's `convert_hf_to_gguf.py --mmproj` (b12774 and master of 2026-12-02) stops on those checkpoints with "vision_config / audio_config not found in
hparams": `Qwen3TTSSpeakerEncoderModel` takes the speaker encoder's config as the audio config, which only the Base models have. This runs the same
converter with a stand-in audio config and without the speaker-encoder keys, so the file holds the gen projector (code predictor, codec) alone; the tensors
are written exactly as the stock converter writes them for a Base model.

Usage (from the llama.cpp checkout, with a python that has torch + transformers + sentencepiece):
  PYTHONPATH=gguf-py python <this file> <model dir> --outtype f32 --mmproj --outfile <out.gguf>
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import convert_hf_to_gguf  # noqa: E402
from conversion import qwen3tts  # noqa: E402

Model = qwen3tts.Qwen3TTSSpeakerEncoderModel
_init = Model.__init__
_set_parameters = Model.set_gguf_parameters
_get_audio_config = Model.get_audio_config


def _has_speaker_encoder(self):
    return "speaker_encoder_config" in self.global_config


def __init__(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    if not _has_speaker_encoder(self):
        self.has_audio_encoder = False


def get_audio_config(self):
    config = _get_audio_config(self)
    # a stand-in, only for MmprojModel.__init__'s block count; no audio encoder keys are written for it
    return config if config is not None else {"n_layers": 4}


def set_gguf_parameters(self):
    if _has_speaker_encoder(self):
        _set_parameters(self)
        return

    writer = self.gguf_writer
    skipped = ("add_clip_has_audio_encoder", "add_clip_audio_projector_type", "add_audio_projection_dim", "add_audio_num_mel_bins", "add_audio_block_count",
               "add_audio_embedding_length", "add_audio_head_count", "add_audio_feed_forward_length", "add_audio_attention_layernorm_eps")
    saved = {name: getattr(writer, name) for name in skipped}
    try:
        for name in skipped:
            setattr(writer, name, lambda *a, **k: None)
        _set_parameters(self)
    finally:
        for name, method in saved.items():
            setattr(writer, name, method)


Model.__init__ = __init__
Model.get_audio_config = get_audio_config
Model.set_gguf_parameters = set_gguf_parameters

if __name__ == "__main__":
    convert_hf_to_gguf.main()
