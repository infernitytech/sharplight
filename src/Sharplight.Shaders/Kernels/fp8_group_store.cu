// E4M3 row store of the FP8 decode GEMMs' dual gate / up forms (#2348): gemm_fp8_native.cu's decode tiles (F8N_QSTORE, also with the tail
// split F8N_KSW) and gemm_fp8_decode.cu (F8D_QSTORE). Not a kernel of its own: the lowering places this file in front of the kernel's
// source (SlangCompiler.CompileCuda's prefix) when it compiles the store form.
//
// The decode tiles cover 32 or 64 outputs (gemm_fp8_decode.cu: F8D_TILE_ROWS), while a 128-value scale group of the down projection's
// E4M3 rows spans several of them, so a group's maximum is only known once every tile of the group is stored. Each block stores its f32
// outputs as before (y, rows of ys floats), then counts itself in arrivals[group] (one counter per 128-value group, zero before the
// launch); one block per group resets the counter once the group is complete and quantizes the group's f32 values, read back from L2,
// into q exactly as
// quantize_fp8 does (gemm_fp8.slang, e4m3.slang: amax / 448, or with E4M3_UE8M0 its power-of-two rounding; codes of v · (1 / d)):
// [QCAP rows of N codes + N / 32 bytes of f32 scales][N / 128][QCAP] dense scales, the next FP8 GEMM's x. A group's maximum does not
// depend on the order it is taken in, so the codes and scales are quantize_fp8's bit for bit, and the launch replaces both the f32 GEMM
// and the quantize_fp8 launch of the readers (the f32 rows are still written: they are the group pass's input). Two hand-overs:
// f8q_group_store (gemm_fp8_decode.cu: the block whose count completes the group) and f8q_signal / f8q_wait_pass (gemm_fp8_native.cu, #2421:
// a designated block dispatched after the group's other blocks waits for their count).
//
// Specialization macros (besides the kernel's): N, QCAP. Requires N % 128 == 0 and blocks of whole warps.
#ifndef QCAP
#error "fp8_group_store: QCAP missing"
#endif
#define F8Q_RS ((unsigned long long)N + N / 32)

// e4m3_group_scale of e4m3.slang for a group with absolute maximum amax.
static __device__ __forceinline__ float f8q_scale(float amax)
{
#ifdef E4M3_UE8M0
    if (!(amax > 0.0f))
    {
        return 1.0f;
    }

    const unsigned int bits = __float_as_uint(amax / 448.0f);
    const unsigned int e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0 ? 1u : 0u);
    return __uint_as_float(min(max(e, 1u), 254u) << 23);
#else
    return amax / 448.0f;
#endif
}

// e4m3_code of e4m3.slang: the E4M3 code of |v| <= 448 (subnormals below 2^-6 rounded as round() does there), saturated at 448.
static __device__ __forceinline__ unsigned int f8q_code(float v)
{
    const unsigned int sign = v < 0.0f ? 0x80u : 0u;
    const float a = fabsf(v);
    unsigned int code;
    if (a < 0.015625f)
    {
        code = (unsigned int)roundf(a * 512.0f);
    }
    else
    {
        unsigned int bits = __float_as_uint(a);
        bits += 0x7FFFFu + ((bits >> 20) & 1u);
        code = min((bits >> 20) - (120u << 3), 0x7Eu);
    }

    return sign | code;
}

// Quantizes row t of 128-value group `group` into q, held by a warp: lane l holds values 4 l .. 4 l + 3 (v), as quantize_fp8's subgroup.
static __device__ __forceinline__ void f8q_row(unsigned char* q, float4 v, unsigned int t, unsigned int group, unsigned int lane)
{
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int s = 1; s < 32; s <<= 1)
    {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, s));
    }

    const float d = f8q_scale(amax);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    unsigned char* row = q + t * F8Q_RS;
    *(unsigned int*)(row + group * 128 + lane * 4) =
        f8q_code(v.x * id) | (f8q_code(v.y * id) << 8) | (f8q_code(v.z * id) << 16) | (f8q_code(v.w * id) << 24);
    if (lane == 0)
    {
        *(float*)(row + N + group * 4) = d;
        *(float*)(q + (unsigned long long)QCAP * F8Q_RS + ((unsigned long long)group * QCAP + t) * 4) = d;
    }
}

// The E4M3 rows of 128-value group `group` (f32 rows of ys floats at y, T rows: at most Warps * RowsPerWarp) quantized into q, as
// quantize_fp8 does. Called by every thread of the block once the group's f32 values are visible to it.
template <int Warps, int RowsPerWarp>
static __device__ __forceinline__ void f8q_group_pass(const float* y, unsigned long long ys, unsigned char* q, unsigned int group, unsigned int T)
{
    const unsigned int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // A warp per row: lane l holds values 4 l .. 4 l + 3 of the group, as quantize_fp8's subgroup does. All rows' loads are issued before
    // any row is quantized, so the pass costs about one L2 round trip, not one per row.
    float4 v[RowsPerWarp];
#pragma unroll
    for (int r = 0; r < RowsPerWarp; r++)
    {
        const unsigned int t = warp + r * Warps;
        v[r] = t < T ? __ldcg((const float4*)(y + t * ys + group * 128) + lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

#pragma unroll
    for (int r = 0; r < RowsPerWarp; r++)
    {
        const unsigned int t = warp + r * Warps;
        if (t >= T)
        {
            break;
        }

        f8q_row(q, v[r], t, group, lane);
    }
}

// Called by every thread of the block (Warps warps) once its outputs of 128-value group `group` (f32 rows of ys floats at y) are stored:
// counts the block in arrivals[group]; the parts-th arrival quantizes the group's T rows (at most Warps * RowsPerWarp) into q. Contains block
// barriers, so every thread must call it. One thread fences and counts after the barrier (cumulative release, as cooperative groups' grid
// sync). gemm_fp8_decode.cu's form, whose many small blocks per SM hide the counter's round trip.
template <int Warps, int RowsPerWarp>
static __device__ __forceinline__ void f8q_group_store(const float* y, unsigned long long ys, unsigned char* q, unsigned int* arrivals,
    unsigned int group, unsigned int parts, unsigned int T)
{
    __shared__ unsigned int f8qLast;
    const unsigned int tid = threadIdx.x;
    __syncthreads();
    if (tid == 0)
    {
        bool last = true;
        if (parts > 1)
        {
            __threadfence();
            last = atomicAdd(arrivals + group, 1u) + 1 == parts;
            if (last)
            {
                arrivals[group] = 0;
                __threadfence();
            }
        }

        f8qLast = last ? 1u : 0u;
    }

    __syncthreads();
    if (f8qLast == 0)
    {
        return;
    }

    f8q_group_pass<Warps, RowsPerWarp>(y, ys, q, group, T);
}

// The hand-over of gemm_fp8_native.cu's decode tiles (#2421), where one or two blocks per SM run in waves and a block waiting for its
// counter's return delays its SM's next block: a block whose stores the group's pass needs only signals them (f8q_signal: the barrier, then
// one thread's release add, without waiting for its return) and leaves; one designated block per group, dispatched after all the group's
// signalling blocks, waits for their count, resets the counter and runs the pass (f8q_wait_pass). The hardware dispatches a grid's blocks in
// index order (as the tail split assumes), so every block a designated block waits for is resident or done and never waits itself: no
// deadlock. Both contain block barriers: every thread calls them.
static __device__ __forceinline__ void f8q_signal(unsigned int* arrivals, unsigned int group)
{
    __syncthreads();
    if (threadIdx.x == 0)
    {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(arrivals + group) : "memory");
    }
}

// Waits until `signals` blocks have signalled group `group` (0: none) and resets its counter; the barriers order the wait before every
// thread's loads after it.
static __device__ __forceinline__ void f8q_wait(unsigned int* arrivals, unsigned int group, unsigned int signals)
{
    __syncthreads();
    if (threadIdx.x == 0 && signals > 0)
    {
        unsigned int c;
        do
        {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(arrivals + group) : "memory");
        } while (c < signals);

        arrivals[group] = 0;
    }

    __syncthreads();
}

// f8q_wait, then the group's pass over its T rows. The designated block's own stores need no count: the barrier orders them before its
// threads' loads.
template <int Warps, int RowsPerWarp>
static __device__ __forceinline__ void f8q_wait_pass(const float* y, unsigned long long ys, unsigned char* q, unsigned int* arrivals,
    unsigned int group, unsigned int signals, unsigned int T)
{
    f8q_wait(arrivals, group, signals);
    f8q_group_pass<Warps, RowsPerWarp>(y, ys, q, group, T);
}
