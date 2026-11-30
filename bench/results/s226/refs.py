import sys, os
sys.path.insert(0, "tests/Sharplight.Import.Onnx.Tests/scripts")
import make_zoo_refs as z
z.OUT = os.path.expanduser(os.environ.get("REF_OUT", "~/models/onnx/ref/s226"))
z.ROOT = os.path.expanduser("~/models/onnx")
z.run("modnet", dict(model="modnet/model.onnx", shapes={"*": [-1, 3, 512, 512]}, gen={"*": "imgnorm"}, batches=[1, 2], rms=1e-3))
z.run("ppocrv5-det", dict(model="ppocrv5-det/PP-OCRv5_server_det_infer.onnx", shapes={"*": [-1, 3, 640, 640]}, gen={"*": "imgnorm"}, batches=[1, 2], rms=1e-3))
