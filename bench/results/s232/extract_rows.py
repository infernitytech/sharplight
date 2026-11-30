"""Writes yolov10n's two TopK input rows (8400 anchor maxima, 24000 flattened scores) for the reference input and their top-300
indices (value descending, index ascending), for ptx_bench.cpp / proto.cu. Venv with onnx + onnxruntime (e.g. ~/venvs/ort):
python -I extract_rows.py ~/models/onnx/yolov10n.onnx ~/models/onnx/ref/yolov10n.b1.in0.bin OUTDIR"""
import sys

import numpy as np
import onnx
import onnxruntime as ort

model, inp, out = sys.argv[1:4]
m = onnx.load(model)
names = ["/model.23/ReduceMax_output_0", "/model.23/Flatten_output_0"]
for n in names:
    m.graph.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
x = np.fromfile(inp, dtype=np.float32).reshape(1, 3, 640, 640)
for row in s.run(names, {"images": x}):
    v = row.ravel().astype(np.float32)
    v.tofile(f"{out}/row{len(v)}.bin")
    np.lexsort((np.arange(len(v)), -v.astype(np.float64)))[:300].astype(np.int32).tofile(f"{out}/ref{len(v)}.bin")
