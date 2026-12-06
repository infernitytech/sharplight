# ORT CPU output of the ViT-B/16 int8-qdq file for the #1491 batch inputs (int8 reference for #1794)
import sys, numpy as np, onnxruntime as ort
model, ref, out = sys.argv[1], sys.argv[2], sys.argv[3]
so = ort.SessionOptions(); so.intra_op_num_threads = 16
s = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
for b in (1, 8, 32):
    x = np.fromfile(f"{ref}/vit-b16-int8-qdq.b{b}.in0.bin", dtype=np.float32).reshape(b, 3, 224, 224)
    y = s.run(None, {"pixel_values": x})[0].astype(np.float32)
    y.tofile(f"{out}/vit-b16-int8-qdq-ort.b{b}.out0.bin")
    print(b, y.shape)
