#!/usr/bin/env python3
"""Issue #1432: can the GPU copy expert runs straight out of a read-only file mapping (HMM, PAGEABLE_MEMORY_ACCESS=1)?

Maps a weight file (mmap PROT_READ, MAP_SHARED, as the importers do), picks random expert-sized runs (default 0.5-2 MiB, 256-byte aligned)
and copies them to device memory four ways, reporting GB/s and the CPU time spent (this process, and the whole host from /proc/stat):

  pageable   cuMemcpyHtoDAsync from the mapping (the driver stages through its own pinned buffers on the calling thread)
  staged     CPU memcpy into a page-locked slot, then cuMemcpyHtoDAsync (what CudaStagedCopier does, on one thread)
  hmm-cold   a gather kernel reading the host virtual addresses directly; first GPU touch of the runs (GPU page faults)
  hmm-warm   the same runs again (GPU page-table entries already present)
  prefetch   cuMemPrefetchAsync of the runs to the device (expected to fail for a shared file mapping)

The page cache is warmed first (the CPU reads every run), as in a loaded model. Usage:
  tools/cuda-hmm-copy-check.py FILE [--total-mib 256] [--rounds 3] [--min-kib 512] [--max-kib 2048] [--device 0] [--age SECONDS]
NVRTC is looked up as libnvrtc.so.13 / .12 on the library path or in $SHARPLIGHT_NVRTC_DIR.
"""
import argparse, ctypes, glob, mmap, os, random, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("file")
parser.add_argument("--total-mib", type=int, default=256)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--min-kib", type=int, default=512)
parser.add_argument("--max-kib", type=int, default=2048)
parser.add_argument("--device", type=int, default=0)
parser.add_argument("--seed", type=int, default=1432)
parser.add_argument("--age", type=int, default=0, help="seconds to idle before gathering the prefetched runs once more (do mappings last?)")
args = parser.parse_args()

cu = ctypes.CDLL("libcuda.so.1")


def check(r, what):
    if r != 0:
        name = ctypes.c_char_p()
        cu.cuGetErrorName(r, ctypes.byref(name))
        raise RuntimeError(f"{what} -> {r} {name.value.decode() if name.value else ''}")


def load_nvrtc():
    dirs = [os.environ.get("SHARPLIGHT_NVRTC_DIR", "")] + glob.glob(os.path.expanduser("~/venvs/*/lib/python3*/site-packages/nvidia/cu1*/lib"))
    for name in ("libnvrtc.so.13", "libnvrtc.so.12"):
        for d in [""] + [d for d in dirs if d]:
            try:
                return ctypes.CDLL(os.path.join(d, name) if d else name)
            except OSError:
                pass
    sys.exit("libnvrtc not found (set SHARPLIGHT_NVRTC_DIR)")


KERNEL = r"""
// One block.y per run; block.x strides over 64 KiB chunks of it. 16-byte loads where source, destination and size allow.
extern "C" __global__ void gather(const unsigned long long* src, const unsigned long long* dst, const unsigned long long* size)
{
    const unsigned long long s = src[blockIdx.y], d = dst[blockIdx.y], n = size[blockIdx.y];
    const unsigned long long chunk = 65536;
    for (unsigned long long begin = blockIdx.x * chunk; begin < n; begin += gridDim.x * chunk)
    {
        unsigned long long end = begin + chunk < n ? begin + chunk : n;
        if (((s | d | begin | end) & 15) == 0)
        {
            for (unsigned long long i = begin + threadIdx.x * 16; i < end; i += blockDim.x * 16)
                *(uint4*)(d + i) = __ldcs((const uint4*)(s + i));
        }
        else
        {
            for (unsigned long long i = begin + threadIdx.x; i < end; i += blockDim.x)
                *(unsigned char*)(d + i) = *(const unsigned char*)(s + i);
        }
    }
}
"""


def compile_kernel(major, minor):
    nvrtc = load_nvrtc()
    prog = ctypes.c_void_p()
    check(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), KERNEL.encode(), b"gather.cu", 0, None, None), "nvrtcCreateProgram")
    opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{major}{minor}".encode())
    r = nvrtc.nvrtcCompileProgram(prog, 1, opts)
    if r != 0:
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        sys.exit(log.value.decode())
    size = ctypes.c_size_t()
    # A cubin, not PTX: the NVRTC found may be newer than the driver's PTX ISA.
    nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size))
    cubin = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    return cubin


def host_busy():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return (sum(v) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK")  # minus idle, iowait


check(cu.cuInit(0), "cuInit")
dev, ctx = ctypes.c_int(), ctypes.c_void_p()
check(cu.cuDeviceGet(ctypes.byref(dev), args.device), "cuDeviceGet")
# Blocking sync, so the process CPU time is the work, not a spinning wait.
cu.cuDevicePrimaryCtxSetFlags_v2(dev, 4)  # CU_CTX_SCHED_BLOCKING_SYNC
check(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
attr = lambda a: (lambda v: (cu.cuDeviceGetAttribute(ctypes.byref(v), a, dev), v.value)[1])(ctypes.c_int())
major, minor = attr(75), attr(76)
version = ctypes.c_int()
cu.cuDriverGetVersion(ctypes.byref(version))
print(f"driver API {version.value} | sm_{major}{minor} | PAGEABLE_MEMORY_ACCESS={attr(88)} "
      f"PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES={attr(100)} CONCURRENT_MANAGED_ACCESS={attr(89)} "
      f"READ_ONLY_HOST_REGISTER_SUPPORTED={attr(113)}")

module, func = ctypes.c_void_p(), ctypes.c_void_p()
check(cu.cuModuleLoadData(ctypes.byref(module), compile_kernel(major, minor)), "cuModuleLoadData")
check(cu.cuModuleGetFunction(ctypes.byref(func), module, b"gather"), "cuModuleGetFunction")
stream = ctypes.c_void_p()
check(cu.cuStreamCreate(ctypes.byref(stream), 1), "cuStreamCreate")

fd = os.open(args.file, os.O_RDONLY)
file_size = os.fstat(fd).st_size
libc = ctypes.CDLL(None)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
base = libc.mmap(None, file_size, 1, 1, fd, 0)
libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]

total = args.total_mib << 20
rng = random.Random(args.seed)


def pick_runs():
    runs, have = [], 0
    while have < total:
        n = rng.randrange(args.min_kib, args.max_kib + 1) << 10
        off = rng.randrange(0, file_size - n) & ~255
        runs.append((off, n))
        have += n
    return runs


cu.cuMemAlloc_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
cu.cuMemsetD8Async.argtypes = [ctypes.c_ulonglong, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p]
cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_size_t]
dst = ctypes.c_ulonglong()
check(cu.cuMemAlloc_v2(ctypes.byref(dst), total + (args.max_kib << 10)), "cuMemAlloc")
pinned = ctypes.c_void_p()
check(cu.cuMemHostAlloc(ctypes.byref(pinned), args.max_kib << 11, 0), "cuMemHostAlloc")
meta = ctypes.c_ulonglong()
max_runs = total // (args.min_kib << 10) + 2
check(cu.cuMemAlloc_v2(ctypes.byref(meta), max_runs * 24), "cuMemAlloc")
cu.cuMemcpyHtoDAsync_v2.argtypes = [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]


def warm_page_cache(runs):
    sink = ctypes.create_string_buffer(args.max_kib << 10)
    for off, n in runs:
        libc.memcpy(sink, base + off, n)


def timed(fn, runs):
    cu.cuStreamSynchronize(stream)
    p0, h0, t0 = time.process_time(), host_busy(), time.perf_counter()
    status = fn(runs)
    check(cu.cuStreamSynchronize(stream), "cuStreamSynchronize")
    t = time.perf_counter() - t0
    if status:
        return status
    nbytes = sum(n for _, n in runs)
    return f"{nbytes / t / 1e9:6.2f} GB/s  {t * 1e3:7.1f} ms  process CPU {(time.process_time() - p0) * 1e3:7.1f} ms  host busy {(host_busy() - h0) * 1e3:7.0f} ms"


def pageable(runs):
    d = dst.value
    for off, n in runs:
        check(cu.cuMemcpyHtoDAsync_v2(d, base + off, n, stream), "cuMemcpyHtoDAsync")
        d += n


def staged(runs):
    d, half = dst.value, args.max_kib << 10
    for i, (off, n) in enumerate(runs):
        slot = pinned.value + (i & 1) * half
        check(cu.cuStreamSynchronize(stream), "sync") if i >= 2 else None  # slot reuse: simple double buffering
        libc.memcpy(slot, base + off, n)
        check(cu.cuMemcpyHtoDAsync_v2(d, slot, n, stream), "cuMemcpyHtoDAsync")
        d += n


def gather(runs):
    k = len(runs)
    table = (ctypes.c_ulonglong * (3 * k))()
    d = dst.value
    for i, (off, n) in enumerate(runs):
        table[i], table[k + i], table[2 * k + i] = base + off, d, n
        d += n
    check(cu.cuMemcpyHtoD_v2(meta.value, table, 24 * k), "cuMemcpyHtoD")
    p = [ctypes.c_ulonglong(meta.value), ctypes.c_ulonglong(meta.value + 8 * k), ctypes.c_ulonglong(meta.value + 16 * k)]
    params = (ctypes.c_void_p * 3)(*[ctypes.cast(ctypes.byref(x), ctypes.c_void_p) for x in p])
    blocks_x = max(1, (args.max_kib << 10) // 65536)
    r = cu.cuLaunchKernel(func, blocks_x, k, 1, 256, 1, 1, 0, stream, params, None)
    return None if r == 0 else f"cuLaunchKernel -> {r}"


class Location(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


def prefetch(runs):
    loc = Location(1, args.device)  # CU_MEM_LOCATION_TYPE_DEVICE
    for off, n in runs:
        r = cu.cuMemPrefetchAsync_v2(ctypes.c_ulonglong(base + off), ctypes.c_size_t(n), loc, 0, stream)
        if r != 0:
            name = ctypes.c_char_p()
            cu.cuGetErrorName(r, ctypes.byref(name))
            return f"cuMemPrefetchAsync_v2 -> {r} {name.value.decode()}"


def idle_busy(seconds):
    """Host CPU busy per second while this process sleeps (the other tenants' load), to subtract from 'host busy'."""
    h0 = host_busy()
    time.sleep(seconds)
    return (host_busy() - h0) / seconds


print(f"host busy while idle: {idle_busy(2.0):.1f} cores")
def advise(runs):
    loc = Location(1, args.device)
    for off, n in runs:
        r = cu.cuMemAdvise_v2(ctypes.c_ulonglong(base + off), ctypes.c_size_t(n), 5, loc)  # CU_MEM_ADVISE_SET_ACCESSED_BY
        if r != 0:
            name = ctypes.c_char_p()
            cu.cuGetErrorName(r, ctypes.byref(name))
            return f"cuMemAdvise_v2(SET_ACCESSED_BY) -> {r} {name.value.decode()}"


def prefetch_whole(runs):
    """One prefetch of the span from the lowest to the highest run (a whole bank at load)."""
    lo = min(off for off, _ in runs) & ~4095
    hi = max(off + n for off, n in runs)
    r = cu.cuMemPrefetchAsync_v2(ctypes.c_ulonglong(base + lo), ctypes.c_size_t(hi - lo), Location(1, args.device), 0, stream)
    return None if r == 0 else f"cuMemPrefetchAsync_v2 -> {r}"


for rnd in range(args.rounds):
    runs, fresh, advised = pick_runs(), pick_runs(), pick_runs()
    warm_page_cache(advised)
    warm_page_cache(runs)
    warm_page_cache(fresh)
    print(f"round {rnd + 1}: {len(runs)} runs, {sum(n for _, n in runs) / 2**20:.0f} MiB")
    steps = (("pageable", pageable, runs), ("staged", staged, runs), ("hmm-cold", gather, runs), ("hmm-warm", gather, runs),
             ("cpu-reread", lambda r: warm_page_cache(r), runs), ("hmm-warm", gather, runs),
             ("prefetch", prefetch, fresh), ("hmm-prefetched", gather, fresh), ("hmm-warm", gather, fresh),
             ("advise", advise, advised), ("hmm-advised", gather, advised))
    if args.age > 0:
        steps += ((f"idle {args.age} s", lambda r: time.sleep(args.age), fresh), ("hmm-aged", gather, fresh),
                  (f"idle {args.age} s", lambda r: time.sleep(args.age), fresh), ("re-prefetch", prefetch, fresh), ("hmm-reprefetched", gather, fresh),
                  ("re-prefetch", prefetch, fresh), ("prefetch+hmm", lambda r: prefetch(r) or gather(r), fresh))
    for name, fn, rs in steps:
        try:
            print(f"  {name:14} {timed(fn, rs)}")
            if name == "hmm-advised" and rnd == 0:
                # A contiguous 1 GiB span: prefetch throughput as at load, then a gather out of it.
                span = [(o, n) for o, n in pick_runs()]
                start = span[0][0] & ~(2**20 - 1)
                start = min(start, file_size - (1 << 30) - (4 << 20))
                whole = [(start, 1 << 30)]
                inner = [(start + (i << 21), 1 << 21) for i in range(0, 512, 4)]
                print(f"  {'prefetch 1 GiB':14} {timed(prefetch_whole, whole)}")
                print(f"  {'hmm-in-span':14} {timed(gather, inner)}")
        except RuntimeError as e:
            print(f"  {name:14} {e}")
            if "ILLEGAL" in str(e) or "LAUNCH_FAILED" in str(e):
                sys.exit(1)

    # Verify the gather against the mapping.
    check(cu.cuMemsetD8Async(dst.value, 0, total, stream), "cuMemsetD8Async")
    status = gather(runs)
    check(cu.cuStreamSynchronize(stream), "cuStreamSynchronize")
    if status is None:
        off, n = runs[-1]
        d = dst.value + sum(m for _, m in runs[:-1])
        back = ctypes.create_string_buffer(n)
        check(cu.cuMemcpyDtoH_v2(back, ctypes.c_ulonglong(d), n), "cuMemcpyDtoH")
        print(f"  gather matches the mapping: {back.raw == ctypes.string_at(base + off, n)}")
