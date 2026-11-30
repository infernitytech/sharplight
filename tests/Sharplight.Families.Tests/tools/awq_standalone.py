"""Loads AutoAWQ's packing modules (awq/modules/linear/gemv_fast.py, marlin.py, gemm.py, awq/utils/packing_utils.py) without importing the
awq package, whose __init__ pulls in model classes that need a transformers version older than the one used here. The modules only use
try_import from awq.utils.module, get_best_device from awq.utils.utils and awq.utils.packing_utils (plain torch)."""
import importlib.util
import os
import sys
import types


def _find(*parts):
    for entry in sys.path:
        candidate = os.path.join(entry, "awq", *parts)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(os.path.join("awq", *parts) + " not found on sys.path (pip install autoawq --no-deps)")


def _load_file(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stubs():
    if "awq.utils.module" in sys.modules:
        return
    for package in ("awq", "awq.utils", "awq.utils.module", "awq.utils.utils"):
        sys.modules[package] = types.ModuleType(package)
    sys.modules["awq.utils.module"].try_import = lambda module: (None, f"{module} is not installed")
    sys.modules["awq.utils.utils"].get_best_device = lambda: "cpu"
    sys.modules["awq.utils.packing_utils"] = _load_file("awq.utils.packing_utils", _find("utils", "packing_utils.py"))


def load(name):
    """awq/modules/linear/<name>.py."""
    _stubs()
    return _load_file("awq_" + name, _find("modules", "linear", name + ".py"))


def packing_utils():
    """awq/utils/packing_utils.py (unpack_awq, reverse_awq_order, unpack_reorder_pack, dequantize_gemm)."""
    _stubs()
    return sys.modules["awq.utils.packing_utils"]
