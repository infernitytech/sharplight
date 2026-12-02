# §303 (#717): standalone matmul2d GEMM tile on the M6

`bench.m` times one MSL kernel (`newLibraryWithSource` at Metal language 4.0) on a T x N x K GEMM (f32 x, f16 W, f32 y) and checks 64
outputs against a double reference. `gemm.metal.in` is the kernel; prepend the tile macros:

    clang -fobjc-arc -O2 -framework Metal -framework Foundation bench.m -o bench
    printf '#define BM 64\n#define BN 128\n#define BK 32\n#define SG 8\n#define CARRY 1\n#define CAP 32\n#define RELAX false\n' > v.metal
    cat gemm.metal.in >> v.metal
    ./bench v.metal g 512 4096 4096 64 128 256 12288   # file kernel T N K tileT tileN threads threadgroup-bytes

`CARRY 1` carries the accumulators in a thread array between K steps (CAP = BM * BN / (32 * SG) elements per thread), as `gemm_sg`
`GEMM_TM` does; `CARRY 0` holds one cooperative tensor across the loop.
