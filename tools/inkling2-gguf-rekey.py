"""Copies an unsloth/Inkling-2-Small-GGUF file (or a cut of one) with llama.cpp HEAD's hyper-parameter names, which HEAD needs to load it
(unsloth's converter wrote d_rel, qk_clip_threshold, mlp_gate_softcap, ...; the tensors are the same), for a llama.cpp reference run.

    PYTHONPATH=<llama.cpp>/gguf-py python -I tools/inkling2-gguf-rekey.py <in.gguf> <out.gguf>
"""
import sys
import gguf
src, dst = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(src)
arch = "inkling2"
ren = {"d_rel": "attention.relative_length", "rel_extent": "attention.relative_extent", "qk_clip_threshold": "attention.qk_clip",
       "rel_clip_threshold": "attention.relative_clip", "log_scaling_n_floor": "attention.log_scale_floor",
       "log_scaling_alpha": "attention.log_scale_alpha", "shortconv_kernel": "shortconv.l_cache",
       "unpadded_vocab_size": "vocab_size_unpadded", "mlp_gate_softcap": "activation.situ_beta", "mlp_up_softcap": "activation.situ_linear_beta"}
w = gguf.GGUFWriter(dst, arch)
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    short = k[len(arch) + 1:] if k.startswith(arch + ".") else None
    name = f"{arch}.{ren[short]}" if short in ren else k
    t = f.types[0]
    v = f.contents()
    if t == gguf.GGUFValueType.ARRAY:
        w.add_key_value(name, v, t, sub_type=f.types[-1])
    else:
        w.add_key_value(name, v, t)
for t in r.tensors:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes, raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in r.tensors:
    w.write_tensor_data(t.data)
w.close()
