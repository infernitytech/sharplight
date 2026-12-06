"""Reference outputs of ESMFold (facebook/esmfold_v1, transformers EsmForProteinFolding, float32, CPU) for the ESMFold tests.

Usage: python make_esmfold_reference.py ~/models/hf/esmfold_v1 [--dump DIR]
Writes Fixtures/esmfold_v1.json next to this script: for each of SEQUENCES (the third contains an unknown residue 'X') the result of
model.infer(sequence) with the default number of recycles: aatype, final atom37 positions / atom37 mask (as in output_to_pdb), per-atom
pLDDT, pTM, predicted aligned error, max PAE and the PDB text; under "no_recycles" the positions, pLDDT, pTM and aligned error of a single
trunk pass (forward with num_recycles=0), which a port matches closely: with recycling, distogram bins of the recycled Cβ distances that sit
near a bin edge can flip from float32 rounding differences and move low-confidence regions.
With --dump DIR the intermediate tensors of the FIRST sequence (ESM tokens, combined ESM features, trunk inputs / outputs of every
recycle, structure module outputs, heads and the sub-steps of trunk block 0 and structure module block 0 of recycle 0) are written
as raw little-endian float32 files DIR/<name>.bin plus DIR/index.json {name: shape}; the hooks only read (clone) tensors.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))

from transformers import EsmForProteinFolding
from transformers.models.esm import modeling_esmfold as mf
from transformers.models.esm.openfold_utils import atom14_to_atom37

SEQUENCES = [
    "GSHMSLFDFFKNKGSAAATATDRGSHMSLFDFF",
    "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK",
    "MAEGEITTFTALTEKFNLPPGNYKKPKLLYCSNGGHFLRILPDGTVDGTRDRSDQHIQLQXSAESVGEVYIK",
]


def install_hooks(model, dump):
    """Registers read-only hooks that store clones of the tensors in dump (batch dimension dropped)."""
    state = {"recycle": -1, "z": None, "tmo": 0, "sm": 0}

    def put(name, t):
        t = t.detach().float().clone()
        if t.dim() > 0 and t.shape[0] == 1:
            t = t[0]
        dump[name] = t

    def put_sm(name, t):  # stacked structure module outputs: [blocks, 1, ...]
        dump[name] = t.detach().float().clone().squeeze(1)

    trunk = model.trunk
    block0 = trunk.blocks[0]
    sm = trunk.structure_module
    handles = []

    def reg(module, fn, pre=False):
        handles.append(module.register_forward_pre_hook(fn) if pre else module.register_forward_hook(fn))

    reg(model.esm, lambda m, a, kw=None: put("esm_tokens", a[0]), pre=True)
    reg(model.esm_s_mlp, lambda m, a: put("esm_s_combined", a[0]), pre=True)

    # s_s_0 is modified in place after esm_s_mlp (+ embedding), so take it from the trunk input
    reg(trunk, lambda m, a: put("s_s_0", a[0]), pre=True)

    def on_recycle_s_norm(m, a, out):
        state["recycle"] += 1
        state["sm"] = 0
        state["s_norm"] = out.detach().clone()

    reg(trunk.recycle_s_norm, on_recycle_s_norm)

    def on_recycle_z_norm(m, a, out):
        state["z_norm"] = out.detach().clone()

    reg(trunk.recycle_z_norm, on_recycle_z_norm)

    def on_disto(m, a, out):
        r = state["recycle"]
        put(f"recycle{r}_z_in", state["z_norm"] + out)  # s_z_0 is zero, so s_z_0 + recycle_z
        put(f"recycle{r}_s_in", dump["s_s_0"].unsqueeze(0) + state["s_norm"])

    reg(trunk.recycle_disto, on_disto)

    def block0_pre(m, a, kw):
        state["z"] = None

    # sub-steps of block 0 (only recycle 0): running pairwise state after each residual add (dropout is the identity in eval mode)
    def active():
        return state["recycle"] == 0

    def seq_hook(m, a, out):
        if active():
            put("block0_seq", out)

    reg(block0.mlp_seq, seq_hook)

    def s2p_pre(m, a):
        state["z_block_in"] = None

    def block0_in(m, a, kw):
        if active():
            state["z"] = (a[1] if len(a) > 1 else kw["pairwise_state"]).detach().clone()

    handles.append(block0.register_forward_pre_hook(block0_in, with_kwargs=True))

    def adder(key):
        def fn(m, a, out):
            if active():
                state["z"] = state["z"] + out
                put(key, state["z"])
        return fn

    reg(block0.sequence_to_pair, adder("block0_z_s2p"))
    reg(block0.tri_mul_out, adder("block0_z_tmo"))
    reg(block0.tri_mul_in, adder("block0_z_tmi"))
    reg(block0.tri_att_start, adder("block0_z_tas"))
    reg(block0.tri_att_end, adder("block0_z_tae"))

    def block0_out(m, a, out):
        put(f"recycle{state['recycle']}_block0_s", out[0])
        put(f"recycle{state['recycle']}_block0_z", out[1])

    reg(block0, block0_out)

    def last_block_out(m, a, out):
        r = state["recycle"]
        put(f"recycle{r}_trunk_s", out[0])
        put(f"recycle{r}_trunk_z", out[1])

    reg(trunk.blocks[-1], last_block_out)

    # structure module internals (recycle 0, first block / first call only)
    reg(sm.layer_norm_s, lambda m, a, out: put("sm_s_initial", out) if active() else None)
    reg(sm.layer_norm_z, lambda m, a, out: put("sm_z", out) if active() else None)
    reg(sm.linear_in, lambda m, a, out: put("sm_s_in", out) if active() else None)

    def ipa_hook(m, a, out):
        if active() and state["sm"] == 0:
            put("sm0_ipa", out)
        state["sm"] += 1

    reg(sm.ipa, ipa_hook)

    def sm_out(m, a, out):
        r = state["recycle"]
        put_sm(f"recycle{r}_positions", out["positions"])
        put_sm(f"recycle{r}_frames", out["frames"])
        put_sm(f"recycle{r}_states", out["states"])

    reg(sm, sm_out)

    # distogram recycle bins
    original = mf.EsmFoldingTrunk.distogram

    def distogram(coords, min_bin, max_bin, num_bins):
        bins = original(coords, min_bin, max_bin, num_bins)
        put(f"recycle{state['recycle']}_bins", bins.float())
        return bins

    mf.EsmFoldingTrunk.distogram = staticmethod(distogram)
    return handles, original


def summarize(output):
    npout = {k: v.to("cpu").numpy() for k, v in output.items() if torch.is_tensor(v)}
    atom37 = atom14_to_atom37(output["positions"][-1], npout)
    atom37 = np.asarray(atom37.cpu() if torch.is_tensor(atom37) else atom37)[0]
    return {
        "aatype": npout["aatype"][0].astype(int).tolist(),
        "positions": np.round(atom37.astype(np.float64), 4).tolist(),
        "atom37_mask": npout["atom37_atom_exists"][0].astype(int).tolist(),
        "plddt": np.round(npout["plddt"][0].astype(np.float64), 5).tolist(),
        "ptm": float(npout["ptm"].reshape(-1)[0]),
        "pae": np.round(npout["predicted_aligned_error"][0].astype(np.float64), 4).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--dump")
    args = parser.parse_args()
    folder = os.path.expanduser(args.folder)

    t0 = time.time()
    model = EsmForProteinFolding.from_pretrained(folder, torch_dtype=torch.float32).eval()
    model.esm.float()
    model = model.float()
    print("esm dtype", next(model.esm.parameters()).dtype, "trunk dtype", next(model.trunk.parameters()).dtype, file=sys.stderr)
    print(f"loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    fixtures_dir = os.path.dirname(os.path.abspath(__file__))
    results = []
    for index, sequence in enumerate(SEQUENCES):
        dump = {}
        handles = original = None
        if args.dump and index == 0:
            handles, original = install_hooks(model, dump)
        t1 = time.time()
        output = model.infer(sequence)
        print(f"sequence {index} ({len(sequence)} aa) folded in {time.time() - t1:.1f}s", file=sys.stderr)
        if handles is not None:
            for h in handles:
                h.remove()
            mf.EsmFoldingTrunk.distogram = staticmethod(original)

            tokens = dump["esm_tokens"].float()
            dump["esm_tokens"] = tokens
            dump["distogram_logits"] = output["distogram_logits"][0].float()
            dump["ptm_logits"] = output["ptm_logits"][0].float()
            dump["lddt_head"] = output["lddt_head"][-1][0].float()
            dump["plddt"] = output["plddt"][0].float()
            os.makedirs(args.dump, exist_ok=True)
            shapes = {}
            for name, tensor in dump.items():
                arr = np.ascontiguousarray(tensor.numpy().astype("<f4"))
                arr.tofile(os.path.join(args.dump, name + ".bin"))
                shapes[name] = list(arr.shape)
            with open(os.path.join(args.dump, "index.json"), "w") as f:
                json.dump(shapes, f, indent=1)

            # sanity: hidden_states[-1] of the ESM trunk vs its final layer-norm output
            ids = dump["esm_tokens"].long().unsqueeze(0)
            with torch.no_grad():
                res = model.esm(ids, attention_mask=ids != 1, output_hidden_states=True)
            print("esm hidden_states[-1] == last_hidden_state:", bool(torch.equal(res.hidden_states[-1], res.last_hidden_state)),
                  "max abs diff", float((res.hidden_states[-1] - res.last_hidden_state).abs().max()), file=sys.stderr)

        entry = {"sequence": sequence, **summarize(output), "pdb": model.output_to_pdb(output)[0]}
        npout = {k: v.to("cpu").numpy() for k, v in output.items() if torch.is_tensor(v)}
        mask = npout["atom37_atom_exists"][0]
        aatype = output["aatype"]
        with torch.no_grad():
            single = model(aatype, attention_mask=torch.ones_like(aatype), num_recycles=0)
        entry["no_recycles"] = {k: v for k, v in summarize(single).items() if k in ("positions", "plddt", "ptm", "pae")}
        if "max_predicted_aligned_error" in npout:
            entry["max_pae"] = float(npout["max_predicted_aligned_error"].reshape(-1)[0])
        results.append(entry)
        mean_plddt = float((npout["plddt"][0] * mask).sum() / mask.sum())
        print(f"seq {index}: ptm={entry['ptm']:.5f} mean_plddt(mask)={mean_plddt:.5f}", file=sys.stderr)

    path = os.path.join(fixtures_dir, "esmfold_v1.json")
    with open(path, "w") as f:
        json.dump({"sequences": results}, f, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB), total {time.time() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
