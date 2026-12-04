#!/usr/bin/env python3
"""Issue #1427: can the CUDA driver page-lock a read-only file mapping (how Sharplight maps weight files)?

Prints the driver version, CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED (113), PAGEABLE_MEMORY_ACCESS (88) and the result of
cuMemHostRegister on an mmap(PROT_READ, MAP_SHARED) of a 1 MB file with CU_MEMHOSTREGISTER_READ_ONLY (8) and with no flags (0).
0 = success, 801 = CUDA_ERROR_NOT_SUPPORTED, 1 = CUDA_ERROR_INVALID_VALUE. Usage: tools/cuda-host-register-check.py [device]
"""
import ctypes, os, sys, tempfile

SIZE = 1 << 20
device = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cu = ctypes.CDLL("libcuda.so.1")
cu.cuMemHostRegister_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
cu.cuMemHostUnregister.argtypes = [ctypes.c_void_p]
libc = ctypes.CDLL(None)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]

cu.cuInit(0)
dev, ctx, version, value = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_int(), ctypes.c_int()
cu.cuDeviceGet(ctypes.byref(dev), device)
cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
cu.cuDriverGetVersion(ctypes.byref(version))
cu.cuDeviceGetAttribute(ctypes.byref(value), 113, dev)
read_only_supported = value.value
cu.cuDeviceGetAttribute(ctypes.byref(value), 88, dev)
pageable = value.value

with tempfile.NamedTemporaryFile(delete=False) as f:
    f.write(os.urandom(SIZE))
try:
    fd = os.open(f.name, os.O_RDONLY)
    ptr = libc.mmap(None, SIZE, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
    results = []
    for flags in (8, 0):
        r = cu.cuMemHostRegister_v2(ptr, SIZE, flags)
        if r == 0:
            cu.cuMemHostUnregister(ptr)
        results.append(r)
finally:
    os.unlink(f.name)

kernel_module = ""
try:
    with open("/proc/driver/nvidia/version") as v:
        kernel_module = v.readline().strip()
except OSError:
    pass
print(f"driver API {version.value} | {kernel_module}")
print(f"READ_ONLY_HOST_REGISTER_SUPPORTED={read_only_supported} PAGEABLE_MEMORY_ACCESS={pageable} "
      f"file mapping register read-only -> {results[0]}, read-write -> {results[1]}")
