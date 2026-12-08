# #2422: cost of an in-kernel grid barrier vs a launch (CUDA graph of 200 steps, 256-thread blocks). Each block reads one value, then per round:
# __syncthreads, thread 0 arrives (atomicAdd) and polls with ld.acquire until all blocks arrived, then one L2 read. "launches 2" adds a second
# launch without rounds. usage: python3 grid_barrier.py (CuPy; CUDA_PATH = a toolkit with headers, libnvrtc on LD_LIBRARY_PATH).
import cupy as cp
src = r'''
__device__ unsigned arr, dep;
extern "C" __global__ void work(float* y, int n, int rounds) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = y[i];
  for (int r = 0; r < rounds; r++) {
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      unsigned target = (r + 1) * gridDim.x;
      atomicAdd(&arr, 1u);
      unsigned s;
      do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(s) : "l"(&arr)); } while (s < target);
    }
    __syncthreads();
    v += __ldcg(y + (i + 4096) % n);
  }
  if (rounds) {
    __syncthreads();
    if (threadIdx.x == 0) { unsigned d = atomicAdd(&dep, 1u); if (d == gridDim.x - 1) { arr = 0; dep = 0; } }
  }
  y[i] = v;
}
'''
k = cp.RawModule(code=src, options=('-arch=sm_89',)).get_function('work')
for blocks in (40, 80, 120):
  n = blocks * 256
  y = cp.zeros(n, cp.float32)
  s = cp.cuda.Stream(non_blocking=True)
  for rounds in (0, 1, 2):
    for launches in (1, 2):
      with s:
        s.begin_capture()
        for _ in range(200):
          for l in range(launches):
            k((blocks,), (256,), (y, cp.int32(n), cp.int32(rounds if l == 0 else 0)))
        g = s.end_capture()
      for _ in range(3): g.launch(s)
      a = cp.cuda.Event(); b = cp.cuda.Event()
      a.record(s)
      for _ in range(10): g.launch(s)
      b.record(s); b.synchronize()
      print(f"blocks {blocks} rounds {rounds} launches {launches}: {cp.cuda.get_elapsed_time(a, b) * 1000 / 2000:.3f} us per step")
