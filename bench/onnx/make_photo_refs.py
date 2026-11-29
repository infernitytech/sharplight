"""onnxruntime reference data for Faster / Mask R-CNN-12 on a real photo (the survey's smooth random image gives 0 detections, #289).

usage: make_photo_refs.py <image> [height width]    (python with onnxruntime + pillow; default size 640 x 480)
Preprocessing as in the ONNX model zoo's R-CNN README: RGB -> BGR, 0..255 minus the Caffe means, CHW; the image is resized to
height x width (both multiples of 32, so no padding is needed). Writes ~/models/onnx/ref/survey/{fasterrcnn,maskrcnn}-12-photo.json +
.b1.in0.bin / .out<k>.bin in make_survey_refs.py's format. bench/results/onnx-cpu-289 used ultralytics' public bus.jpg
(https://github.com/ultralytics/assets/releases/download/v0.0.0/bus.jpg, 810 x 1080) at 640 x 480.
"""
import json, os, sys
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = os.path.expanduser("~/models/onnx")
OUT = os.path.join(ROOT, "ref", "survey")


def main():
    path = sys.argv[1]
    h, w = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (640, 480)
    img = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32)[:, :, ::-1]
    a = a - np.array([102.9801, 115.9465, 122.7717], dtype=np.float32)
    x = np.ascontiguousarray(a.transpose(2, 0, 1))
    for name, model in (("fasterrcnn-12", "fasterrcnn-12/FasterRCNN-12.onnx"), ("maskrcnn-12", "maskrcnn-12/MaskRCNN-12.onnx")):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(os.path.join(ROOT, model), so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        outs = [o.name for o in sess.get_outputs()]
        res = sess.run(outs, {inp.name: x})
        tag = f"{name}-photo"
        x.tofile(f"{OUT}/{tag}.b1.in0.bin")
        for k, o in enumerate(res):
            np.ascontiguousarray(o, dtype=np.float32).tofile(f"{OUT}/{tag}.b1.out{k}.bin")
        man = {"model": model, "batches": [1], "refProvider": "CPUExecutionProvider",
               "inputs": [{"name": inp.name, "shape": list(x.shape), "elem": 1}],
               "outputs": [{"name": o} for o in outs], "rtol": 1e-3, "atol": 2e-4, "fixbatch": False,
               "rms": None, "mode": None, "constants": {}, "hints": {}}
        json.dump(man, open(f"{OUT}/{tag}.json", "w"), indent=1)
        scores = res[2] if len(res) > 2 else None
        print("ok", tag, [(r.shape, str(r.dtype)) for r in res], "scores > 0.5:", int((scores > 0.5).sum()) if scores is not None else "-")


if __name__ == "__main__":
    main()
