using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// Register-blocked f32 GEMM micro-kernels shared by Conv (im2col) and BatchMatMul.
/// A is packed as [k][MR] panels, B as [k][NR] panels (or read in place with a row stride);
/// the kernel computes one MR x NR tile of C (row-major, leading dimension ldc):
/// C = (acc ? C : bias ? bias[row] : 0) + sum_k A[k][i] * B[k][j].
/// Tiles per tier: AVX-512 8x32, AVX2 and NEON 6x16, v128 6x8 (<c>Gemm.V128.cs</c>), scalar 4x8.
/// </summary>
internal static unsafe partial class Gemm
{
    public static readonly int MR;
    public static readonly int NR;
    public const int KC = 256;

    static Gemm()
    {
        if (CpuIsa.Use512)
        {
            MR = 8;
            NR = 32;
        }
        else if (CpuIsa.Use256 || CpuIsa.UseNeon)
        {
            MR = 6;
            NR = 16;
        }
        else if (CpuIsa.Use128)
        {
            MR = 6;
            NR = 8;
        }
        else
        {
            MR = 4;
            NR = 8;
        }
    }

    /// <summary>Full MR x NR tile.</summary>
    public static void Tile(float* a, float* b, long ldb, float* c, long ldc, int kc, float* bias, bool acc)
    {
        if (NR == 32)
        {
            K8x32(a, b, ldb, c, ldc, kc, bias, acc);
        }
        else if (NR == 16 && CpuIsa.UseNeon)
        {
            K6x16Neon(a, b, ldb, null, c, ldc, kc, bias, acc);
        }
        else if (NR == 16)
        {
            K6x16(a, b, ldb, c, ldc, kc, bias, acc);
        }
        else if (MR == 6)
        {
            K6x8V128(a, b, ldb, null, c, ldc, kc, bias, acc);
        }
        else
        {
            KScalar(a, b, ldb, c, ldc, kc, bias, acc);
        }
    }

    /// <summary>
    /// Full MR x NR tile whose B row k is at <paramref name="b"/> + <paramref name="bOffsets"/>[k] (rows anywhere, NR contiguous
    /// floats each): implicit GEMMs that read B in place, e.g. the shifted taps of a convolution.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TileGather(float* a, float* b, long* bOffsets, float* c, long ldc, int kc, float* bias, bool acc)
    {
        if (NR == 32)
        {
            K8x32Gather(a, b, bOffsets, c, ldc, kc, bias, acc);
        }
        else if (NR == 16 && CpuIsa.UseNeon)
        {
            K6x16Neon(a, b, 0, bOffsets, c, ldc, kc, bias, acc);
        }
        else if (NR == 16)
        {
            K6x16Gather(a, b, bOffsets, c, ldc, kc, bias, acc);
        }
        else if (MR == 6)
        {
            K6x8V128(a, b, 0, bOffsets, c, ldc, kc, bias, acc);
        }
        else
        {
            // Scalar width: one k at a time through the strided kernel (ldb is unused for a single k row).
            for (int k = 0; k < kc; k++)
            {
                Tile(a + (long)k * MR, b + bOffsets[k], NR, c, ldc, 1, k == 0 ? bias : null, acc || k > 0);
            }
        }
    }

    /// <summary>Partial tile (rows &lt;= MR, cols &lt;= NR): computes into a scratch tile and copies the valid part.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TileEdge(float* a, float* b, long ldb, float* c, long ldc, int kc, float* bias, bool acc, int rows, int cols)
    {
        float* tmp = stackalloc float[MR * NR];
        if (acc)
        {
            for (int i = 0; i < MR; i++)
            {
                for (int j = 0; j < NR; j++)
                {
                    tmp[i * NR + j] = i < rows && j < cols ? c[i * ldc + j] : 0f;
                }
            }
        }

        Tile(a, b, ldb, tmp, NR, kc, bias, acc);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                c[i * ldc + j] = tmp[i * NR + j];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KScalar(float* a, float* b, long ldb, float* c, long ldc, int kc, float* bias, bool acc)
    {
        const int mr = 4;
        const int nr = 8;
        float* t = stackalloc float[mr * nr];
        for (int i = 0; i < mr; i++)
        {
            for (int j = 0; j < nr; j++)
            {
                t[i * nr + j] = acc ? c[i * ldc + j] : bias != null ? bias[i] : 0f;
            }
        }

        for (int k = 0; k < kc; k++)
        {
            for (int i = 0; i < mr; i++)
            {
                float av = a[k * mr + i];
                for (int j = 0; j < nr; j++)
                {
                    t[i * nr + j] += av * b[k * ldb + j];
                }
            }
        }
        for (int i = 0; i < mr; i++)
        {
            for (int j = 0; j < nr; j++)
            {
                c[i * ldc + j] = t[i * nr + j];
            }
        }
    }

    /// <summary>dst[k*MR + i] = alpha * src[i*sm + k*sk] for i &lt; rows, zero for the remaining panel rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackA(float* dst, float* src, long sm, long sk, int rows, int kc, float alpha)
    {
        int mr = MR;
        for (int k = 0; k < kc; k++)
        {
            float* d = dst + (long)k * mr;
            float* s = src + k * sk;
            int i = 0;
            for (; i < rows; i++)
            {
                d[i] = alpha * s[i * sm];
            }

            for (; i < mr; i++)
            {
                d[i] = 0f;
            }
        }
    }

    /// <summary>
    /// Packs <paramref name="rows"/> (≤ <paramref name="mr"/>) rows <paramref name="src"/>[i][0, <paramref name="k"/>) as
    /// dst[k·mr + i], zero for the rows past <paramref name="rows"/>: the A panel of row-major activations. Full 8- and 6-row panels
    /// on AVX transpose 8 x 8 blocks in registers (#304: R-CNN's 1000 x 12544 activations took a fifth of the GEMM's time with the
    /// scalar loop).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackRows(float** src, int mr, int rows, long k, float* dst)
    {
        long k0 = 0;
        if (rows == mr && (mr == 8 || mr == 6) && CpuIsa.Use256 && Avx.IsSupported)
        {
            // 6-row panels store 8 lanes per k: the two extra lanes land on the next k's first rows, which the next store
            // overwrites; the last 8-k block is left to the scalar loop so nothing is written past the panel.
            long vecEnd = mr == 8 ? k & ~7L : Math.Max(0, (k - 1) & ~7L);

            float** lanes = stackalloc float*[8];
            for (int i = 0; i < 8; i++)
            {
                lanes[i] = src[i < mr ? i : 0];
            }

            InterleaveEight(lanes, vecEnd, dst, mr);
            k0 = vecEnd;
        }

        for (long kk = k0; kk < k; kk++)
        {
            float* d = dst + kk * mr;
            int i = 0;
            for (; i < rows; i++)
            {
                d[i] = src[i][kk];
            }

            for (; i < mr; i++)
            {
                d[i] = 0f;
            }
        }
    }

    /// <summary>
    /// Writes src[i][k] to dst[k·stride + i] for eight rows and <paramref name="count"/> (a multiple of 8) values each by 8 x 8 register
    /// transposes (AVX).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void InterleaveEight(float** src, long count, float* dst, long stride)
    {
        float* s0 = src[0];
        float* s1 = src[1];
        float* s2 = src[2];
        float* s3 = src[3];
        float* s4 = src[4];
        float* s5 = src[5];
        float* s6 = src[6];
        float* s7 = src[7];
        for (long k0 = 0; k0 < count; k0 += 8)
        {
            var r0 = Avx.LoadVector256(s0 + k0);
            var r1 = Avx.LoadVector256(s1 + k0);
            var r2 = Avx.LoadVector256(s2 + k0);
            var r3 = Avx.LoadVector256(s3 + k0);
            var r4 = Avx.LoadVector256(s4 + k0);
            var r5 = Avx.LoadVector256(s5 + k0);
            var r6 = Avx.LoadVector256(s6 + k0);
            var r7 = Avx.LoadVector256(s7 + k0);
            var t0 = Avx.UnpackLow(r0, r1);
            var t1 = Avx.UnpackHigh(r0, r1);
            var t2 = Avx.UnpackLow(r2, r3);
            var t3 = Avx.UnpackHigh(r2, r3);
            var t4 = Avx.UnpackLow(r4, r5);
            var t5 = Avx.UnpackHigh(r4, r5);
            var t6 = Avx.UnpackLow(r6, r7);
            var t7 = Avx.UnpackHigh(r6, r7);
            var u0 = Avx.Shuffle(t0, t2, 0x44);
            var u1 = Avx.Shuffle(t0, t2, 0xEE);
            var u2 = Avx.Shuffle(t1, t3, 0x44);
            var u3 = Avx.Shuffle(t1, t3, 0xEE);
            var u4 = Avx.Shuffle(t4, t6, 0x44);
            var u5 = Avx.Shuffle(t4, t6, 0xEE);
            var u6 = Avx.Shuffle(t5, t7, 0x44);
            var u7 = Avx.Shuffle(t5, t7, 0xEE);
            float* d = dst + k0 * stride;
            Avx.Store(d, Avx.Permute2x128(u0, u4, 0x20));
            Avx.Store(d + stride, Avx.Permute2x128(u1, u5, 0x20));
            Avx.Store(d + 2 * stride, Avx.Permute2x128(u2, u6, 0x20));
            Avx.Store(d + 3 * stride, Avx.Permute2x128(u3, u7, 0x20));
            Avx.Store(d + 4 * stride, Avx.Permute2x128(u0, u4, 0x31));
            Avx.Store(d + 5 * stride, Avx.Permute2x128(u1, u5, 0x31));
            Avx.Store(d + 6 * stride, Avx.Permute2x128(u2, u6, 0x31));
            Avx.Store(d + 7 * stride, Avx.Permute2x128(u3, u7, 0x31));
        }
    }

    /// <summary>dst[k*NR + j] = src[k*sk + j*sn] for j &lt; cols, zero for the remaining tile columns.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void PackB(float* dst, float* src, long sk, long sn, int kc, int cols)
    {
        int nr = NR;
        for (int k = 0; k < kc; k++)
        {
            float* d = dst + (long)k * nr;
            float* s = src + k * sk;
            if (sn == 1 && cols == nr)
            {
                if (nr == 32)
                {
                    Vector512.Load(s).Store(d);
                    Vector512.Load(s + 16).Store(d + 16);
                }
                else
                {
                    for (int j = 0; j < nr; j++)
                    {
                        d[j] = s[j];
                    }
                }
            }
            else
            {
                int j = 0;
                for (; j < cols; j++)
                {
                    d[j] = s[j * sn];
                }

                for (; j < nr; j++)
                {
                    d[j] = 0f;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void K8x32(float* a, float* b, long ldb, float* c, long ldc, int kc, float* bias, bool acc)
    {
        Vector512<float> c00;
        Vector512<float> c01;
        Vector512<float> c10;
        Vector512<float> c11;
        Vector512<float> c20;
        Vector512<float> c21;
        Vector512<float> c30;
        Vector512<float> c31;
        Vector512<float> c40;
        Vector512<float> c41;
        Vector512<float> c50;
        Vector512<float> c51;
        Vector512<float> c60;
        Vector512<float> c61;
        Vector512<float> c70;
        Vector512<float> c71;
        if (acc)
        {
            c00 = Vector512.Load(c + 0 * ldc + 0);
            c01 = Vector512.Load(c + 0 * ldc + 16);
            c10 = Vector512.Load(c + 1 * ldc + 0);
            c11 = Vector512.Load(c + 1 * ldc + 16);
            c20 = Vector512.Load(c + 2 * ldc + 0);
            c21 = Vector512.Load(c + 2 * ldc + 16);
            c30 = Vector512.Load(c + 3 * ldc + 0);
            c31 = Vector512.Load(c + 3 * ldc + 16);
            c40 = Vector512.Load(c + 4 * ldc + 0);
            c41 = Vector512.Load(c + 4 * ldc + 16);
            c50 = Vector512.Load(c + 5 * ldc + 0);
            c51 = Vector512.Load(c + 5 * ldc + 16);
            c60 = Vector512.Load(c + 6 * ldc + 0);
            c61 = Vector512.Load(c + 6 * ldc + 16);
            c70 = Vector512.Load(c + 7 * ldc + 0);
            c71 = Vector512.Load(c + 7 * ldc + 16);
        }
        else if (bias != null)
        {
            c00 = Vector512.Create(bias[0]);
            c01 = c00;
            c10 = Vector512.Create(bias[1]);
            c11 = c10;
            c20 = Vector512.Create(bias[2]);
            c21 = c20;
            c30 = Vector512.Create(bias[3]);
            c31 = c30;
            c40 = Vector512.Create(bias[4]);
            c41 = c40;
            c50 = Vector512.Create(bias[5]);
            c51 = c50;
            c60 = Vector512.Create(bias[6]);
            c61 = c60;
            c70 = Vector512.Create(bias[7]);
            c71 = c70;
        }
        else
        {
            c00 = Vector512<float>.Zero;
            c01 = c00;
            c10 = c00;
            c11 = c00;
            c20 = c00;
            c21 = c00;
            c30 = c00;
            c31 = c00;
            c40 = c00;
            c41 = c00;
            c50 = c00;
            c51 = c00;
            c60 = c00;
            c61 = c00;
            c70 = c00;
            c71 = c00;
        }
        for (int k = 0; k < kc; k++)
        {
            var b0 = Vector512.Load(b + 0);
            var b1 = Vector512.Load(b + 16);
            var a0 = Vector512.Create(a[0]);
            c00 = Vector512.FusedMultiplyAdd(a0, b0, c00);
            c01 = Vector512.FusedMultiplyAdd(a0, b1, c01);
            var a1 = Vector512.Create(a[1]);
            c10 = Vector512.FusedMultiplyAdd(a1, b0, c10);
            c11 = Vector512.FusedMultiplyAdd(a1, b1, c11);
            var a2 = Vector512.Create(a[2]);
            c20 = Vector512.FusedMultiplyAdd(a2, b0, c20);
            c21 = Vector512.FusedMultiplyAdd(a2, b1, c21);
            var a3 = Vector512.Create(a[3]);
            c30 = Vector512.FusedMultiplyAdd(a3, b0, c30);
            c31 = Vector512.FusedMultiplyAdd(a3, b1, c31);
            var a4 = Vector512.Create(a[4]);
            c40 = Vector512.FusedMultiplyAdd(a4, b0, c40);
            c41 = Vector512.FusedMultiplyAdd(a4, b1, c41);
            var a5 = Vector512.Create(a[5]);
            c50 = Vector512.FusedMultiplyAdd(a5, b0, c50);
            c51 = Vector512.FusedMultiplyAdd(a5, b1, c51);
            var a6 = Vector512.Create(a[6]);
            c60 = Vector512.FusedMultiplyAdd(a6, b0, c60);
            c61 = Vector512.FusedMultiplyAdd(a6, b1, c61);
            var a7 = Vector512.Create(a[7]);
            c70 = Vector512.FusedMultiplyAdd(a7, b0, c70);
            c71 = Vector512.FusedMultiplyAdd(a7, b1, c71);
            a += 8;
            b += ldb;
        }
        c00.Store(c + 0 * ldc + 0);
        c01.Store(c + 0 * ldc + 16);
        c10.Store(c + 1 * ldc + 0);
        c11.Store(c + 1 * ldc + 16);
        c20.Store(c + 2 * ldc + 0);
        c21.Store(c + 2 * ldc + 16);
        c30.Store(c + 3 * ldc + 0);
        c31.Store(c + 3 * ldc + 16);
        c40.Store(c + 4 * ldc + 0);
        c41.Store(c + 4 * ldc + 16);
        c50.Store(c + 5 * ldc + 0);
        c51.Store(c + 5 * ldc + 16);
        c60.Store(c + 6 * ldc + 0);
        c61.Store(c + 6 * ldc + 16);
        c70.Store(c + 7 * ldc + 0);
        c71.Store(c + 7 * ldc + 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void K8x32Gather(float* a, float* b, long* bOffsets, float* c, long ldc, int kc, float* bias, bool acc)
    {
        Vector512<float> c00;
        Vector512<float> c01;
        Vector512<float> c10;
        Vector512<float> c11;
        Vector512<float> c20;
        Vector512<float> c21;
        Vector512<float> c30;
        Vector512<float> c31;
        Vector512<float> c40;
        Vector512<float> c41;
        Vector512<float> c50;
        Vector512<float> c51;
        Vector512<float> c60;
        Vector512<float> c61;
        Vector512<float> c70;
        Vector512<float> c71;
        if (acc)
        {
            c00 = Vector512.Load(c + 0 * ldc + 0);
            c01 = Vector512.Load(c + 0 * ldc + 16);
            c10 = Vector512.Load(c + 1 * ldc + 0);
            c11 = Vector512.Load(c + 1 * ldc + 16);
            c20 = Vector512.Load(c + 2 * ldc + 0);
            c21 = Vector512.Load(c + 2 * ldc + 16);
            c30 = Vector512.Load(c + 3 * ldc + 0);
            c31 = Vector512.Load(c + 3 * ldc + 16);
            c40 = Vector512.Load(c + 4 * ldc + 0);
            c41 = Vector512.Load(c + 4 * ldc + 16);
            c50 = Vector512.Load(c + 5 * ldc + 0);
            c51 = Vector512.Load(c + 5 * ldc + 16);
            c60 = Vector512.Load(c + 6 * ldc + 0);
            c61 = Vector512.Load(c + 6 * ldc + 16);
            c70 = Vector512.Load(c + 7 * ldc + 0);
            c71 = Vector512.Load(c + 7 * ldc + 16);
        }
        else if (bias != null)
        {
            c00 = Vector512.Create(bias[0]);
            c01 = c00;
            c10 = Vector512.Create(bias[1]);
            c11 = c10;
            c20 = Vector512.Create(bias[2]);
            c21 = c20;
            c30 = Vector512.Create(bias[3]);
            c31 = c30;
            c40 = Vector512.Create(bias[4]);
            c41 = c40;
            c50 = Vector512.Create(bias[5]);
            c51 = c50;
            c60 = Vector512.Create(bias[6]);
            c61 = c60;
            c70 = Vector512.Create(bias[7]);
            c71 = c70;
        }
        else
        {
            c00 = Vector512<float>.Zero;
            c01 = c00;
            c10 = c00;
            c11 = c00;
            c20 = c00;
            c21 = c00;
            c30 = c00;
            c31 = c00;
            c40 = c00;
            c41 = c00;
            c50 = c00;
            c51 = c00;
            c60 = c00;
            c61 = c00;
            c70 = c00;
            c71 = c00;
        }
        for (int k = 0; k < kc; k++)
        {
            float* bk = b + bOffsets[k];
            var b0 = Vector512.Load(bk);
            var b1 = Vector512.Load(bk + 16);
            var a0 = Vector512.Create(a[0]);
            c00 = Vector512.FusedMultiplyAdd(a0, b0, c00);
            c01 = Vector512.FusedMultiplyAdd(a0, b1, c01);
            var a1 = Vector512.Create(a[1]);
            c10 = Vector512.FusedMultiplyAdd(a1, b0, c10);
            c11 = Vector512.FusedMultiplyAdd(a1, b1, c11);
            var a2 = Vector512.Create(a[2]);
            c20 = Vector512.FusedMultiplyAdd(a2, b0, c20);
            c21 = Vector512.FusedMultiplyAdd(a2, b1, c21);
            var a3 = Vector512.Create(a[3]);
            c30 = Vector512.FusedMultiplyAdd(a3, b0, c30);
            c31 = Vector512.FusedMultiplyAdd(a3, b1, c31);
            var a4 = Vector512.Create(a[4]);
            c40 = Vector512.FusedMultiplyAdd(a4, b0, c40);
            c41 = Vector512.FusedMultiplyAdd(a4, b1, c41);
            var a5 = Vector512.Create(a[5]);
            c50 = Vector512.FusedMultiplyAdd(a5, b0, c50);
            c51 = Vector512.FusedMultiplyAdd(a5, b1, c51);
            var a6 = Vector512.Create(a[6]);
            c60 = Vector512.FusedMultiplyAdd(a6, b0, c60);
            c61 = Vector512.FusedMultiplyAdd(a6, b1, c61);
            var a7 = Vector512.Create(a[7]);
            c70 = Vector512.FusedMultiplyAdd(a7, b0, c70);
            c71 = Vector512.FusedMultiplyAdd(a7, b1, c71);
            a += 8;
        }
        c00.Store(c + 0 * ldc + 0);
        c01.Store(c + 0 * ldc + 16);
        c10.Store(c + 1 * ldc + 0);
        c11.Store(c + 1 * ldc + 16);
        c20.Store(c + 2 * ldc + 0);
        c21.Store(c + 2 * ldc + 16);
        c30.Store(c + 3 * ldc + 0);
        c31.Store(c + 3 * ldc + 16);
        c40.Store(c + 4 * ldc + 0);
        c41.Store(c + 4 * ldc + 16);
        c50.Store(c + 5 * ldc + 0);
        c51.Store(c + 5 * ldc + 16);
        c60.Store(c + 6 * ldc + 0);
        c61.Store(c + 6 * ldc + 16);
        c70.Store(c + 7 * ldc + 0);
        c71.Store(c + 7 * ldc + 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void K6x16(float* a, float* b, long ldb, float* c, long ldc, int kc, float* bias, bool acc)
    {
        Vector256<float> c00;
        Vector256<float> c01;
        Vector256<float> c10;
        Vector256<float> c11;
        Vector256<float> c20;
        Vector256<float> c21;
        Vector256<float> c30;
        Vector256<float> c31;
        Vector256<float> c40;
        Vector256<float> c41;
        Vector256<float> c50;
        Vector256<float> c51;
        if (acc)
        {
            c00 = Vector256.Load(c + 0 * ldc + 0);
            c01 = Vector256.Load(c + 0 * ldc + 8);
            c10 = Vector256.Load(c + 1 * ldc + 0);
            c11 = Vector256.Load(c + 1 * ldc + 8);
            c20 = Vector256.Load(c + 2 * ldc + 0);
            c21 = Vector256.Load(c + 2 * ldc + 8);
            c30 = Vector256.Load(c + 3 * ldc + 0);
            c31 = Vector256.Load(c + 3 * ldc + 8);
            c40 = Vector256.Load(c + 4 * ldc + 0);
            c41 = Vector256.Load(c + 4 * ldc + 8);
            c50 = Vector256.Load(c + 5 * ldc + 0);
            c51 = Vector256.Load(c + 5 * ldc + 8);
        }
        else if (bias != null)
        {
            c00 = Vector256.Create(bias[0]);
            c01 = c00;
            c10 = Vector256.Create(bias[1]);
            c11 = c10;
            c20 = Vector256.Create(bias[2]);
            c21 = c20;
            c30 = Vector256.Create(bias[3]);
            c31 = c30;
            c40 = Vector256.Create(bias[4]);
            c41 = c40;
            c50 = Vector256.Create(bias[5]);
            c51 = c50;
        }
        else
        {
            c00 = Vector256<float>.Zero;
            c01 = c00;
            c10 = c00;
            c11 = c00;
            c20 = c00;
            c21 = c00;
            c30 = c00;
            c31 = c00;
            c40 = c00;
            c41 = c00;
            c50 = c00;
            c51 = c00;
        }
        for (int k = 0; k < kc; k++)
        {
            var b0 = Vector256.Load(b + 0);
            var b1 = Vector256.Load(b + 8);
            var a0 = Vector256.Create(a[0]);
            c00 = Vector256.FusedMultiplyAdd(a0, b0, c00);
            c01 = Vector256.FusedMultiplyAdd(a0, b1, c01);
            var a1 = Vector256.Create(a[1]);
            c10 = Vector256.FusedMultiplyAdd(a1, b0, c10);
            c11 = Vector256.FusedMultiplyAdd(a1, b1, c11);
            var a2 = Vector256.Create(a[2]);
            c20 = Vector256.FusedMultiplyAdd(a2, b0, c20);
            c21 = Vector256.FusedMultiplyAdd(a2, b1, c21);
            var a3 = Vector256.Create(a[3]);
            c30 = Vector256.FusedMultiplyAdd(a3, b0, c30);
            c31 = Vector256.FusedMultiplyAdd(a3, b1, c31);
            var a4 = Vector256.Create(a[4]);
            c40 = Vector256.FusedMultiplyAdd(a4, b0, c40);
            c41 = Vector256.FusedMultiplyAdd(a4, b1, c41);
            var a5 = Vector256.Create(a[5]);
            c50 = Vector256.FusedMultiplyAdd(a5, b0, c50);
            c51 = Vector256.FusedMultiplyAdd(a5, b1, c51);
            a += 6;
            b += ldb;
        }
        c00.Store(c + 0 * ldc + 0);
        c01.Store(c + 0 * ldc + 8);
        c10.Store(c + 1 * ldc + 0);
        c11.Store(c + 1 * ldc + 8);
        c20.Store(c + 2 * ldc + 0);
        c21.Store(c + 2 * ldc + 8);
        c30.Store(c + 3 * ldc + 0);
        c31.Store(c + 3 * ldc + 8);
        c40.Store(c + 4 * ldc + 0);
        c41.Store(c + 4 * ldc + 8);
        c50.Store(c + 5 * ldc + 0);
        c51.Store(c + 5 * ldc + 8);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void K6x16Gather(float* a, float* b, long* bOffsets, float* c, long ldc, int kc, float* bias, bool acc)
    {
        Vector256<float> c00;
        Vector256<float> c01;
        Vector256<float> c10;
        Vector256<float> c11;
        Vector256<float> c20;
        Vector256<float> c21;
        Vector256<float> c30;
        Vector256<float> c31;
        Vector256<float> c40;
        Vector256<float> c41;
        Vector256<float> c50;
        Vector256<float> c51;
        if (acc)
        {
            c00 = Vector256.Load(c + 0 * ldc + 0);
            c01 = Vector256.Load(c + 0 * ldc + 8);
            c10 = Vector256.Load(c + 1 * ldc + 0);
            c11 = Vector256.Load(c + 1 * ldc + 8);
            c20 = Vector256.Load(c + 2 * ldc + 0);
            c21 = Vector256.Load(c + 2 * ldc + 8);
            c30 = Vector256.Load(c + 3 * ldc + 0);
            c31 = Vector256.Load(c + 3 * ldc + 8);
            c40 = Vector256.Load(c + 4 * ldc + 0);
            c41 = Vector256.Load(c + 4 * ldc + 8);
            c50 = Vector256.Load(c + 5 * ldc + 0);
            c51 = Vector256.Load(c + 5 * ldc + 8);
        }
        else if (bias != null)
        {
            c00 = Vector256.Create(bias[0]);
            c01 = c00;
            c10 = Vector256.Create(bias[1]);
            c11 = c10;
            c20 = Vector256.Create(bias[2]);
            c21 = c20;
            c30 = Vector256.Create(bias[3]);
            c31 = c30;
            c40 = Vector256.Create(bias[4]);
            c41 = c40;
            c50 = Vector256.Create(bias[5]);
            c51 = c50;
        }
        else
        {
            c00 = Vector256<float>.Zero;
            c01 = c00;
            c10 = c00;
            c11 = c00;
            c20 = c00;
            c21 = c00;
            c30 = c00;
            c31 = c00;
            c40 = c00;
            c41 = c00;
            c50 = c00;
            c51 = c00;
        }
        for (int k = 0; k < kc; k++)
        {
            float* bk = b + bOffsets[k];
            var b0 = Vector256.Load(bk);
            var b1 = Vector256.Load(bk + 8);
            var a0 = Vector256.Create(a[0]);
            c00 = Vector256.FusedMultiplyAdd(a0, b0, c00);
            c01 = Vector256.FusedMultiplyAdd(a0, b1, c01);
            var a1 = Vector256.Create(a[1]);
            c10 = Vector256.FusedMultiplyAdd(a1, b0, c10);
            c11 = Vector256.FusedMultiplyAdd(a1, b1, c11);
            var a2 = Vector256.Create(a[2]);
            c20 = Vector256.FusedMultiplyAdd(a2, b0, c20);
            c21 = Vector256.FusedMultiplyAdd(a2, b1, c21);
            var a3 = Vector256.Create(a[3]);
            c30 = Vector256.FusedMultiplyAdd(a3, b0, c30);
            c31 = Vector256.FusedMultiplyAdd(a3, b1, c31);
            var a4 = Vector256.Create(a[4]);
            c40 = Vector256.FusedMultiplyAdd(a4, b0, c40);
            c41 = Vector256.FusedMultiplyAdd(a4, b1, c41);
            var a5 = Vector256.Create(a[5]);
            c50 = Vector256.FusedMultiplyAdd(a5, b0, c50);
            c51 = Vector256.FusedMultiplyAdd(a5, b1, c51);
            a += 6;
        }
        c00.Store(c + 0 * ldc + 0);
        c01.Store(c + 0 * ldc + 8);
        c10.Store(c + 1 * ldc + 0);
        c11.Store(c + 1 * ldc + 8);
        c20.Store(c + 2 * ldc + 0);
        c21.Store(c + 2 * ldc + 8);
        c30.Store(c + 3 * ldc + 0);
        c31.Store(c + 3 * ldc + 8);
        c40.Store(c + 4 * ldc + 0);
        c41.Store(c + 4 * ldc + 8);
        c50.Store(c + 5 * ldc + 0);
        c51.Store(c + 5 * ldc + 8);
    }
}
