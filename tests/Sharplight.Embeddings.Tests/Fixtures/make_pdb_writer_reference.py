#!/usr/bin/env python3
"""Writes pdb_writer_reference.json: a deterministic fake protein and transformers' openfold protein.to_pdb output for it.

Usage: /home/bglueck/.venvs/hfmain/bin/python make_pdb_writer_reference.py
"""
import json
import os

import numpy as np
from transformers.models.esm.openfold_utils import residue_constants as rc
from transformers.models.esm.openfold_utils.protein import Protein, to_pdb

rng = np.random.default_rng(1851)
seq = "MGAXW"
aatype = np.array([rc.restype_order.get(c, rc.restype_num) for c in seq], dtype=np.int64)
n = len(seq)
positions = (rng.normal(size=(n, 37, 3)) * 12.0).astype(np.float32)
positions[0, 1] = [-0.0004, 0.0005, 123.4565]
mask = np.zeros((n, 37), dtype=np.float32)
for i, t in enumerate(aatype):
    mask[i] = rc.STANDARD_ATOM_MASK[t] if t < rc.restype_num else 0.0
mask[3, :5] = 1.0  # the unknown residue keeps backbone atoms
mask[1, 4] = 0.0  # a masked atom
mask[2, 1] = 0.4
b = (rng.uniform(0, 100, size=(n, 37)) * rng.choice([0.001, 1.0, 1.0, 10.0], size=(n, 1))).astype(np.float32)
b[0, 1] = 0.005
b[1, 1] = 99.995
residue_index = np.array([1, 2, 3, 4, 12345])
prot = Protein(atom_positions=positions, aatype=aatype, atom_mask=mask, residue_index=residue_index, b_factors=b)
out = {
    "restypes": aatype.tolist(),
    "positions": positions.ravel().tolist(),
    "mask": mask.ravel().tolist(),
    "bfactors": b.ravel().tolist(),
    "residue_numbers": residue_index.tolist(),
    "pdb": to_pdb(prot),
}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdb_writer_reference.json")
with open(path, "w") as f:
    json.dump(out, f)
print(out["pdb"])
