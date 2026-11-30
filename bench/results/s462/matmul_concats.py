"""Lists concatenations with an input produced by a MatMul / Gemm (#462).

usage: python -I matmul_concats.py model.onnx ...   (needs the onnx package; external data is not loaded)

Each concat input is traced back through unary / elementwise ops and views (every non-constant operand of a
binary op, so Add(bias, MatMul) counts) to its producing op; a concat is printed when any input reaches a
MatMul / Gemm / FusedMatMul / MatMulNBits. The batch column says whether the concat output's leading axis is
symbolic (dynamic batch: the slice is batch-strided at batch > 1) or fixed.
"""
import collections
import sys

import onnx

PASS = {"Identity", "Relu", "Sigmoid", "HardSigmoid", "Add", "Sub", "Mul", "Div", "BatchNormalization", "Clip",
        "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Gelu", "Erf", "Cast", "Tanh", "LeakyRelu", "Neg", "FastGelu",
        "BiasGelu", "SkipLayerNormalization"}
GEMM = {"MatMul", "Gemm", "FusedMatMul", "MatMulNBits", "MatMulInteger", "QLinearMatMul"}

for path in sys.argv[1:]:
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    consts = {i.name for i in g.initializer} | {o for n in g.node if n.op_type == "Constant" for o in n.output}
    shapes = {}
    try:
        inferred = onnx.shape_inference.infer_shapes(onnx.load(path, load_external_data=False))
        for vi in list(inferred.graph.value_info) + list(inferred.graph.output):
            shapes[vi.name] = [d.dim_param or d.dim_value for d in vi.type.tensor_type.shape.dim]
    except Exception:
        pass

    def sources(v, depth=0):
        n = prod.get(v)
        if n is None:
            return {"input" if v not in consts else "const"}
        if n.op_type in PASS and depth < 8:
            out = set()
            for i in n.input[: 1 if n.op_type in ("Reshape", "Clip", "Squeeze", "Unsqueeze") else None]:
                if i and i not in consts:
                    out |= sources(i, depth + 1)
            return out or {"const"}
        return {n.op_type}

    hits = collections.Counter()
    for n in g.node:
        if n.op_type != "Concat":
            continue
        src = [sources(i) for i in n.input]
        if any(s & GEMM for s in src):
            axis = next((a.i for a in n.attribute if a.name == "axis"), None)
            lead = (shapes.get(n.output[0]) or ["?"])[0]
            hits[(axis, str(lead), tuple("|".join(sorted(s)) for s in src))] += 1
    print(path, sum(hits.values()))
    for (axis, lead, src), count in hits.most_common():
        print(f"   {count} x axis {axis}, leading dim {lead}: {src}")
