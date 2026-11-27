"""hf-logprob-reference.py for the Inkling-2-Small release (and cuts of it) in float32 with the experts dequantized.

    python -I tools/inkling2-reference.py <model dir> <prompt> [hf-logprob-reference.py options]

transformers 5.24's inkling2 conversion mapping keeps MXFP8 experts quantized and cannot load the release's ModelOpt NVFP4 experts on the
CPU; its inkling2_loop mapping dequantizes both (Inkling2LoopDequantizeExperts: NVFP4 with the per-expert amax / outer_scale_denominator
factor, MXFP8 with E8M0 exponents). This wrapper gives the inkling2 text model that loop mapping's expert transforms (the loop's own
renames match no Inkling-2-Small tensor), drops the config's quantization_config so that no quantizer runs, and then runs
tools/hf-logprob-reference.py unchanged.
"""
import os
import runpy
import sys

import transformers
from transformers import conversion_mapping

mapping = conversion_mapping.get_checkpoint_conversion_mapping("inkling2_loop_text")
conversion_mapping.register_checkpoint_conversion_mapping("inkling2_text", mapping, overwrite=True)

load_config = transformers.AutoConfig.from_pretrained


def without_quantization(*args, **kwargs):
    config = load_config(*args, **kwargs)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    return config


transformers.AutoConfig.from_pretrained = without_quantization
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf-logprob-reference.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
