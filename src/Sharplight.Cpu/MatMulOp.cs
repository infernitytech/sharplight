using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// y = x · Wᵀ for f32 activation rows x and a weight W [N, K] in any <see cref="WeightFormat"/>. Three paths:
/// <list type="bullet">
/// <item>Integer GEMM (at least <see cref="IntGemmMinRows"/> rows with integer dots on a tier with an <see cref="IntGemm"/> tile): activation
/// tiles quantized to 8 bits once, weight panels decoded to 8-bit codes per chunk, int32 register tiles.</item>
/// <item>GEMM (at least <see cref="GemmMinRows"/> rows, <see cref="IntDotGemmMinRows"/> with integer dots but no integer tile): the weight is
/// dequantized panel by panel into the packed B operand of the register-blocked <see cref="Gemm"/> micro-kernel; the activations are packed
/// once as the A operand.</item>
/// <item>Integer dot (fewer rows, <see cref="DeviceFeatures.IntDot"/> enabled and the format supported): activations are
/// quantized to 8 bits and multiplied with the decoded weight codes in int32 (<see cref="IntDot"/>).</item>
/// <item>Float rows: on-the-fly dequantization with f32 dot products (fused in registers for Q8_0 / Q4_0 at one row).</item>
/// </list>
/// </summary>
internal sealed unsafe partial class MatMulOp : CpuOp
{
    private static readonly int s_gemmMinRowsOverride =
        FeatureToggles.ReadInt("SHARPLIGHT_CPU_GEMM_MIN_ROWS") is { } v && v > 0 ? v : 0;

    /// <summary>Rows from which the GEMM path is used when the float row path is the alternative.</summary>
    public static readonly int GemmMinRows = s_gemmMinRowsOverride > 0 ? s_gemmMinRowsOverride : 8;

    /// <summary>
    /// Rows from which the GEMM path is used when integer dots are the alternative: they decode each weight row once for
    /// all activation rows and stay ahead of the GEMM up to about 32 rows (9950X, 17408x5120: 2x at 16 rows, even at 32).
    /// </summary>
    public static readonly int IntDotGemmMinRows = s_gemmMinRowsOverride > 0 ? s_gemmMinRowsOverride : 32;

    /// <summary>
    /// Most rows the integer dots take where the float paths beat them on more rows: on the widening pair-dot form of the generic 128-bit
    /// tier (<see cref="IntDot.UsesPairDotForm"/>, WebAssembly) the weight rows are decoded once per activation row while the float rows
    /// dequantize them once for all, so from 5 rows the float rows / GEMM take over as without integer dots (#2124, benchmarks/2124.md:
    /// 20-token prefill 310 ms on the f32 GEMM vs 475 ms on the int-dot rows). <see cref="FusedRowsMax"/> there, so verification steps
    /// of up to 4 rows stay on the dots a single row takes; unlimited elsewhere. <c>SHARPLIGHT_CPU_INT_DOT_MAX_ROWS</c> overrides (the
    /// WebAssembly check's host run sets it to 4 to take the same paths).
    /// </summary>
    public static readonly int IntDotMaxRows =
        FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT_DOT_MAX_ROWS") is { } maxRows && maxRows > 0 ? maxRows
        : IntDot.UsesPairDotForm ? FusedRowsMax : int.MaxValue;

    /// <summary>
    /// Rows from which integer dots give way to the integer GEMM (<see cref="IntGemm"/>) when it is enabled: it wins from about 16
    /// rows on every x86 tier (#80, benchmarks §150) and from the smallest allowed count on the Arm64 <c>sdot</c> tile (#343 §186,
    /// #351 §188: Neoverse N2 prefill of 5 rows 108.3 tok/s on the tile vs 82.4 on the int-dot rows, 6 rows 127.1 vs 83.6; two
    /// 4-row tiles cost the same from 5 to 8 rows while the int-dot rows scale with them), so 16 on x86 and 5 on <c>neondot</c>
    /// (<c>SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS</c> overrides; always above <see cref="FusedRowsMax"/>, so verification steps of up to
    /// 4 rows stay on the row-invariant dots).
    /// </summary>
    public static readonly int IntGemmMinRows =
        FeatureToggles.ReadInt("SHARPLIGHT_CPU_INT_GEMM_MIN_ROWS") is { } g && g > FusedRowsMax ? g
        : IntGemm.UsesSdot ? FusedRowsMax + 1 : 16;

    /// <summary>Largest static f32 weight (bytes) kept a second time in the GEMM's packed B layout.</summary>
    public const long PrepackMaxBytes = 64L << 20;

    /// <summary><c>SHARPLIGHT_CPU_NO_PREPACK=1</c> packs the B panels of static f32 weights on every run instead of once.</summary>
    private const int KB = 1024;

    /// <summary>
    /// Up to this many rows every row is computed alone, as a single row is (the fused dequantize-dot kernel once per row, or the
    /// one-row dot instead of the two-row one), so a speculative verification step (2-4 rows) gives the logits of plain one-row decoding
    /// bit for bit.
    /// </summary>
    private const int FusedRowsMax = 4;
    private const int GemmMinTilesPerBlock = 4;

    /// <summary>
    /// Bytes of packed activations (one K block of a row block) a prepacked GEMM task keeps in L2 while it walks its panels: each
    /// weight panel is then read once per row block instead of the activations once per panel.
    /// </summary>
    private const int GemmL2ActivationBytes = 128 * KB;

    /// <summary>
    /// Share of the last-level cache (1 / this) above which a prepacked GEMM's packed operands (all activation tiles and all weight
    /// panels) are processed in K chunks (#304, <see cref="GemmKChunk"/>).
    /// </summary>
    private const int GemmKChunkTriggerDivisor = 2;

    /// <summary>
    /// Share of the last-level cache (1 / this) that one K chunk's operands take: both activation buffers (the chunk being
    /// multiplied and the next one being packed) and the weight slice (#304; L3/4 and L3/8 within 1 % on the 7950X, L3/2 3 % slower).
    /// </summary>
    private const int GemmKChunkCacheDivisor = 4;

    /// <summary>Last-level cache size <see cref="GemmKChunk"/> plans for instead of the detected one when positive (tests).</summary>
    internal static long CacheBytesOverride;

    /// <summary>Tasks per thread of the prepacked (L2-blocked) GEMM, for load balance with dynamic scheduling.</summary>
    private const int GemmTasksPerThread = 8;
    private const int IntDotMinRowsPerChunk = 16;
    private const int PrefetchRows = 2;
    private readonly TRef _x;
    private readonly TRef _w;
    private readonly TRef _y;
    private readonly WeightFormat _fmt;
    private readonly long _n;
    private readonly long _k;
    private readonly long _rowBytes;
    private readonly bool _fused;
    private readonly bool _intDot;
    private readonly bool _fusedDot;

    /// <summary>
    /// Whether the int-dot decode loop takes weight rows in pairs (<see cref="IntDot.FusedDot2"/>, #327): null (the default) = on the Arm64
    /// sdot tiers for the <see cref="IntDot.PrefersFusedDot2"/> formats (single-thread bound: N2 1.0-1.57x per row pair in
    /// <c>IntDotSdotTests.MatvecMicroBench</c>, neon-tier Q5_0 / Q5_1 and table-spread Q5_1 slower; benchmarks §183.1 / §184.3; no decode gain at 4 threads, §183.2), off on AVX2, where 8-thread decode is
    /// memory bound and the Q6_K lm_head of Qwen3-0.6B took ~7 % longer in pairs (§183). <c>SHARPLIGHT_CPU_INT_DOT_ROW_PAIRS=0</c> turns
    /// pairs off, <c>=1</c> on for every <see cref="IntDot.HasFusedDot2"/> format.
    /// </summary>
    private static readonly bool? s_rowPairs = FeatureToggles.ReadBool("SHARPLIGHT_CPU_INT_DOT_ROW_PAIRS");

    /// <summary>The format has a two-row fused dot and <see cref="s_rowPairs"/>: the decode loop takes its weight rows in pairs.</summary>
    private readonly bool _fusedDot2;
    private readonly bool _smallCodes;
    private readonly bool _intGemm;
    private readonly bool _signs;
    private readonly int _group;
    private readonly IntGemmChunkLayout _layout;
    private readonly Action<int> _packABody;
    private readonly Action<int> _intGemmBody;
    private readonly Action<int> _hybridBody;
    private readonly Action<int> _hybridEpilogueBody;
    private byte* _aTiles;
    private long _aTileBytes;
    private readonly float** _xrows;
    private readonly Action<int> _body;
    private readonly Action<int> _intDotBody;
    private readonly Action<int> _packBody;
    private readonly Action<int> _gemmBody;
    private readonly Action<int> _prepackBody;
    private readonly bool _prepack;
    private readonly OutputEpilogue? _epilogue;
    private readonly WeightRowDecoder? _decoder;
    private readonly Action<int> _epilogueBody;
    private float* _bprepacked;
    [ThreadStatic] private static float[]? s_acc;
    private long _m;
    private long _groups;
    private long _perChunk;
    private byte* _activations;
    private float* _apack;
    private int _mTiles;
    private int _panels;
    private int _tilesPerBlock;
    private int _mBlocks;
    private int _panelGroups;
    private int _panelsPerGroup;
    private long _kb0;
    private long _kb1;
    private long _aK;
    private float* _packNext;
    private long _nextK0;
    private long _nextK1;
    private int _gemmTasks;
    private int _packTasks;
    private int _tilesPerPackTask;
    private readonly Action<int> _gemmChunkBody;

    public override string Name => $"MatMul.{_fmt} {_n}x{_k}{_epilogue?.Label}";

    /// <param name="x">Activation rows [M, K].</param>
    /// <param name="w">Weight [N, K].</param>
    /// <param name="y">Output rows [M, N].</param>
    /// <param name="fmt">Storage format of <paramref name="w"/>.</param>
    /// <param name="intDot">Whether 8-bit activation dots may be used.</param>
    /// <param name="staticWeight">
    /// Whether <paramref name="w"/> never changes between runs: an f32 weight up to <see cref="PrepackMaxBytes"/> is then packed
    /// into the GEMM's B layout once, on the first run that takes the GEMM path.
    /// </param>
    /// <param name="epilogue">Elementwise ops applied to the output (rows of <paramref name="y"/>), or null.</param>
    /// <param name="decoder">
    /// Produces the f32 weight rows of the GEMM path instead of reading them from <paramref name="w"/>, which then only gives the shape (format f32,
    /// not static); every run must have at least <see cref="GemmMinRows"/> rows.
    /// </param>
    public MatMulOp(TRef x, TRef w, TRef y, WeightFormat fmt, bool intDot, bool staticWeight = false, OutputEpilogue? epilogue = null,
        WeightRowDecoder? decoder = null)
    {
        _decoder = decoder;
        _x = x;
        _w = w;
        _y = y;
        _fmt = fmt;
        _n = w.Dims[0];
        _k = w.Dims[1];
        _rowBytes = _k / Quant.BlockSize(fmt) * Quant.BlockBytes(fmt);
        if (_k % Quant.BlockSize(fmt) != 0)
        {
            throw new ArgumentException($"K={_k} is not a multiple of the {fmt} block size.");
        }

        long maxRows = Math.Max(1, x.MaxElements / Math.Max(1, _k));
        _fused = Quant.HasFusedKernel(fmt);
        _intDot = intDot && IntDot.Supports(fmt) && _k % IntDot.BlockSize == 0 && _k <= int.MaxValue;
        _smallCodes = IntDot.HasSmallCodes(fmt);
        _fusedDot = _intDot && IntDot.HasFusedDot(fmt);
        _fusedDot2 = _fusedDot && IntDot.HasFusedDot2(fmt) && (s_rowPairs ?? (IntDot.UsesSdotFusedDot && IntDot.PrefersFusedDot2(fmt)));
        _intGemm = _intDot && IntGemm.Enabled;
        _signs = IntGemm.NeedsSigns(_smallCodes);
        _group = IntGemm.GroupOf(fmt);
        _layout = IntGemm.LayoutOf(fmt, _group, _signs);
        _packABody = PackABody;
        _intGemmBody = IntGemmBody;
        _hybridBody = HybridBody;
        _hybridEpilogueBody = HybridEpilogueBody;
        _xrows = (float**)Mem.Alloc(maxRows * sizeof(float*), false);
        _body = Body;
        _intDotBody = IntDotBody;
        _packBody = PackBody;
        _gemmBody = GemmBody;
        _gemmChunkBody = GemmChunkBody;
        _prepackBody = PrepackPanel;
        _epilogue = epilogue;
        _epilogueBody = EpilogueBody;
        _accelerate = AppleBlas.Enabled && AccelerateAllowed && decoder is null && _n <= int.MaxValue && _k <= int.MaxValue;
        _staticWeight = staticWeight;
        _decodeRowsBody = DecodeRowsBody;
        _splitBody = SplitBody;
        _prepack = staticWeight && !DiagnosticSwitches.NoPrepack && fmt == WeightFormat.F32 && _n * _k * sizeof(float) <= PrepackMaxBytes;
    }

    public override void Dispose()
    {
        Mem.Free((byte*)_xrows);
        Mem.Free((byte*)_bprepacked);
        _bprepacked = null;
        Mem.Free((byte*)_wf32);
        _wf32 = null;
        FreeHybridCopy();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        _m = _x.Rows(p);
        if (_m == 0)
        {
            return;
        }

        for (long r = 0; r < _m; r++)
        {
            _xrows[r] = _x.F(r);
        }

        if (_intGemm && _m >= IntGemmMinRows && !(_accelerate && AccelerateIntGemm))
        {
            RunIntGemm();   // applies the epilogue per tile
            return;
        }

        bool intDotRows = _intDot && _m <= IntDotMaxRows;
        if ((!_intGemm || (_accelerate && AccelerateIntGemm)) && _m >= (intDotRows ? IntDotGemmMinRows : GemmMinRows))
        {
            if (_accelerate && _m >= AccelerateMinRowsFor(_fmt))
            {
                RunAccelerate();   // applies the epilogue afterwards
                return;
            }

            RunGemm();   // applies the epilogue per tile
            return;
        }

        if (intDotRows)
        {
            RunIntDot();
        }
        else
        {
            _groups = (_n + 3) / 4;
            int chunks = (int)Math.Min(_groups, CpuParallel.Threads * 8L);
            _perChunk = (_groups + chunks - 1) / chunks;
            CpuParallel.For(chunks, _body);
        }

        if (_epilogue is not null)
        {
            CpuParallel.For((int)Math.Min(_m, CpuParallel.Threads), _epilogueBody);
        }
    }

    /// <summary>Applies the epilogue to a contiguous share of the output rows (paths without per-tile epilogues).</summary>
    private void EpilogueBody(int chunk)
    {
        int chunks = (int)Math.Min(_m, CpuParallel.Threads);
        long r0 = _m * chunk / chunks;
        long r1 = _m * (chunk + 1) / chunks;
        _epilogue!.ApplyRows((float*)_y.P, r0, r1);
    }

    // ---- integer dot (few rows) ------------------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunIntDot()
    {
        long rowBytes = IntDot.RowBytes(_k);
        _activations = ThreadScratch.Get(ThreadScratch.Caller, _m * rowBytes);
        for (long r = 0; r < _m; r++)
        {
            IntDot.Quantize(_xrows[r], _k, IntDot.RowAt(_activations + r * rowBytes, _k));
        }

        int chunks = (int)Math.Clamp(_n / IntDotMinRowsPerChunk, 1, CpuParallel.Threads * 4L);
        _perChunk = (_n + chunks - 1) / chunks;
        CpuParallel.For(chunks, _intDotBody);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void IntDotBody(int c)
    {
        long n0 = c * _perChunk;
        long n1 = Math.Min(_n, n0 + _perChunk);
        int k = (int)_k;
        long rowBytes = IntDot.RowBytes(_k);
        var level = CpuIsa.Level;
        byte* u = ThreadScratch.Get(ThreadScratch.Worker, IntDot.DecodedBytes(_k));
        float* a = (float*)(u + ((_k + 63) & ~63L));
        float* b = a + ((_k / IntDot.GroupSize + 15) & ~15L);
        float* y = (float*)_y.P;
        if (_fusedDot2)
        {
            FusedRowPairs(n0, n1, k, rowBytes, y);
            return;
        }

        for (long n = n0; n < n1; n++)
        {
            if (n + PrefetchRows < n1)
            {
                Simd.Prefetch(_w.P + (n + PrefetchRows) * _rowBytes, _rowBytes);
            }

            if (_fusedDot)
            {
                for (long t = 0; t < _m; t++)
                {
                    y[t * _n + n] = IntDot.FusedDot(_fmt, _w.P + n * _rowBytes, IntDot.RowAt(_activations + t * rowBytes, _k), k);
                }

                continue;
            }

            IntDot.Decode(_fmt, _w.P + n * _rowBytes, _k, u, a, b);
            for (long t = 0; t < _m; t++)
            {
                y[t * _n + n] = IntDot.Dot(level, u, a, b, _smallCodes, IntDot.RowAt(_activations + t * rowBytes, _k), k);
            }
        }
    }

    /// <summary>
    /// Output rows <paramref name="n0"/> to <paramref name="n1"/> two weight rows per fused dot (<see cref="IntDot.FusedDot2"/>, #327):
    /// each activation row's codes and scales loaded once for both, the loop and final sums paid once; an odd last row alone. Every
    /// output is the one-row result bit for bit.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void FusedRowPairs(long n0, long n1, int k, long rowBytes, float* y)
    {
        long n = n0;
        for (; n + 1 < n1; n += 2)
        {
            if (n + 2 + PrefetchRows <= n1)
            {
                Simd.Prefetch(_w.P + (n + 2) * _rowBytes, PrefetchRows * _rowBytes);
            }

            byte* w0 = _w.P + n * _rowBytes;
            for (long t = 0; t < _m; t++)
            {
                IntDot.FusedDot2(_fmt, w0, w0 + _rowBytes, IntDot.RowAt(_activations + t * rowBytes, _k), k, out float first, out float second);
                y[t * _n + n] = first;
                y[t * _n + n + 1] = second;
            }
        }

        if (n < n1)
        {
            for (long t = 0; t < _m; t++)
            {
                y[t * _n + n] = IntDot.FusedDot(_fmt, _w.P + n * _rowBytes, IntDot.RowAt(_activations + t * rowBytes, _k), k);
            }
        }
    }

    // ---- integer GEMM (many rows with integer dots, #80) -----------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunIntGemm()
    {
        _mTiles = (int)((_m + IntGemm.MR - 1) / IntGemm.MR);
        _aTileBytes = IntGemm.ATileBytes(_k, _group);
        _aTiles = ThreadScratch.Get(ThreadScratch.Caller, _mTiles * _aTileBytes);
        CpuParallel.For(_mTiles, _packABody);
        PlanHybrid();
        _panels = (int)((_n - _hybridCols + IntGemm.NR - 1) / IntGemm.NR);
        int threads = CpuParallel.Threads;
        _mBlocks = 1;
        while ((long)_panels * _mBlocks < 2L * threads && _mTiles / (_mBlocks * 2) >= GemmMinTilesPerBlock)
        {
            _mBlocks *= 2;
        }

        _tilesPerBlock = (_mTiles + _mBlocks - 1) / _mBlocks;
        if (_hybridCols == 0)
        {
            CpuParallel.For(_panels * _mBlocks, _intGemmBody);
            return;
        }

        RunHybrid(_panels * _mBlocks);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PackABody(int tile)
    {
        long r0 = (long)tile * IntGemm.MR;
        int rows = (int)Math.Min(IntGemm.MR, _m - r0);
        byte* scratch = ThreadScratch.Get(ThreadScratch.Worker, IntGemm.PackAScratchBytes(_k));
        IntGemm.PackA(_xrows + r0, rows, _k, _group, _aTiles + tile * _aTileBytes, scratch);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void IntGemmBody(int task)
    {
        int mr = IntGemm.MR;
        int nr = IntGemm.NR;
        int panel = task % _panels + _panel0;
        int block = task / _panels;
        int t0 = block * _tilesPerBlock;
        int t1 = Math.Min(_mTiles, t0 + _tilesPerBlock);
        if (t0 >= t1)
        {
            return;
        }

        long n0 = (long)panel * nr;
        int cols = (int)Math.Min(nr, _n - n0);
        long chunkBytes = (IntGemm.BChunkBytes(IntGemm.KC, _group, _signs) + 63) & ~63L;
        byte* chunk = ThreadScratch.Get(ThreadScratch.Worker, chunkBytes + IntGemm.PackBScratchBytes(IntGemm.KC));
        byte* decode = chunk + chunkBytes;
        float* y = (float*)_y.P;
        for (long kb = 0; kb < _k; kb += IntGemm.KC)
        {
            int kc = (int)Math.Min(IntGemm.KC, _k - kb);
            IntGemm.PackB(_fmt, _w.P + n0 * _rowBytes, _rowBytes, cols, kb, kc, _group, _signs, chunk, decode);
            bool accumulate = kb > 0;
            for (int t = t0; t < t1; t++)
            {
                var p = new IntGemm.Panels(_aTiles + t * _aTileBytes, _k, kb, chunk, kc, _group, _signs, _layout);
                float* c = y + (long)t * mr * _n + n0;
                int rows = (int)Math.Min(mr, _m - (long)t * mr);
                if (rows == mr && cols == nr)
                {
                    IntGemm.Tile(p, c, _n, accumulate);
                }
                else
                {
                    IntGemm.TileEdge(p, c, _n, accumulate, rows, cols);
                }

                if (_epilogue is not null && kb + kc >= _k)
                {
                    _epilogue.ApplyTile(c, _n, (long)t * mr * _n + n0, rows, cols);
                }
            }
        }
    }

    // ---- GEMM (many rows) ------------------------------------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunGemm()
    {
        int mr = Gemm.MR;
        _mTiles = (int)((_m + mr - 1) / mr);

        // Split the rows into blocks only as far as needed to give every thread work: each block dequantizes the weights again.
        _panels = (int)((_n + Gemm.NR - 1) / Gemm.NR);
        int threads = CpuParallel.Threads;
        _mBlocks = 1;
        while ((long)_panels * _mBlocks < 2L * threads && _mTiles / (_mBlocks * 2) >= GemmMinTilesPerBlock)
        {
            _mBlocks *= 2;
        }

        _tilesPerBlock = (_mTiles + _mBlocks - 1) / _mBlocks;
        if (_prepack && _bprepacked == null)
        {
            _bprepacked = (float*)Mem.Alloc((long)_panels * _k * Gemm.NR * sizeof(float), false);
            CpuParallel.For(_panels, _prepackBody);
        }

        if (_bprepacked != null && !DiagnosticSwitches.NoGemmL2Blocking)
        {
            // Prepacked weights cost nothing to revisit: block the rows so a K block of their packed activations stays in L2, and
            // give each task a group of panels to walk over it.
            int l2Tiles = Math.Max(1, GemmL2ActivationBytes / (mr * Gemm.KC * sizeof(float)));
            _mBlocks = (_mTiles + l2Tiles - 1) / l2Tiles;
            _tilesPerBlock = (_mTiles + _mBlocks - 1) / _mBlocks;
            _panelGroups = (int)Math.Clamp(((long)GemmTasksPerThread * threads + _mBlocks - 1) / _mBlocks, 1, _panels);
            _panelsPerGroup = (_panels + _panelGroups - 1) / _panelGroups;
            _panelGroups = (_panels + _panelsPerGroup - 1) / _panelsPerGroup;

            // Operands larger than the last-level cache: one K chunk at a time (#304). Each chunk's activations are packed by tasks
            // interleaved with the previous chunk's GEMM tasks (two buffers), so their reads from memory overlap the arithmetic.
            _aK = GemmKChunk(_mTiles * mr, _panels * Gemm.NR, _k);
            long bufFloats = (long)_mTiles * _aK * mr;
            bool chunked = _aK < _k;
            float* bufs = (float*)ThreadScratch.Get(ThreadScratch.Caller, (chunked ? 2 : 1) * bufFloats * sizeof(float));
            _gemmTasks = _panelGroups * _mBlocks;
            _packTasks = Math.Min(_gemmTasks, _mTiles);
            _tilesPerPackTask = (_mTiles + _packTasks - 1) / _packTasks;
            _packTasks = (_mTiles + _tilesPerPackTask - 1) / _tilesPerPackTask;
            _kb0 = 0;
            _kb1 = _aK;
            _apack = bufs;
            CpuParallel.For(_mTiles, _packBody);
            for (int c = 0; _kb0 < _k; c++)
            {
                _apack = bufs + (c & 1) * bufFloats;
                _packNext = bufs + ((c + 1) & 1) * bufFloats;
                _nextK0 = _kb1;
                _nextK1 = Math.Min(_k, _nextK0 + _aK);
                CpuParallel.For(_gemmTasks + (_nextK0 < _k ? _packTasks : 0), _gemmChunkBody);
                _kb0 = _nextK0;
                _kb1 = _nextK1;
            }

            return;
        }

        _aK = _k;
        _kb0 = 0;
        _kb1 = _k;
        _apack = (float*)ThreadScratch.Get(ThreadScratch.Caller, (long)_mTiles * _k * mr * sizeof(float));
        CpuParallel.For(_mTiles, _packBody);
        CpuParallel.For(_panels * _mBlocks, _gemmBody);
    }

    /// <summary>
    /// K range (a multiple of <see cref="Gemm.KC"/>, or all of <paramref name="k"/>) that one pass of the prepacked GEMM covers
    /// (#304). When the packed activations ([<paramref name="rows"/>, K]) and weights ([<paramref name="cols"/>, K]) together exceed
    /// half the last-level cache, the weights would stream from memory once per row block (and the packed activations once per
    /// panel group): K is then split into equal chunks whose two activation buffers and weight slice fit a quarter of it, run one
    /// after the other over all tasks. Every tile still sums its K blocks in order, so the result is bit-identical. R-CNN's fc6
    /// (1000 x 12544 · 12544 x 1024) on a 32 MiB L3: chunks of 512.
    /// </summary>
    internal static long GemmKChunk(long rows, long cols, long k)
    {
        long kc = Gemm.KC;
        long l3 = CacheBytesOverride > 0 ? CacheBytesOverride : CpuTopology.LastLevelCacheBytes;
        if (DiagnosticSwitches.NoGemmKChunk || (rows + cols) * sizeof(float) * k <= l3 / GemmKChunkTriggerDivisor)
        {
            return k;
        }

        long fit = Math.Max(kc, l3 / GemmKChunkCacheDivisor / ((2 * rows + cols) * sizeof(float)) / kc * kc);
        long chunks = (k + fit - 1) / fit;
        long even = ((k + chunks - 1) / chunks + kc - 1) / kc * kc;
        return Math.Min(k, even);
    }

    /// <summary>Packs weight rows [panel·NR, panel·NR + NR) as [K][NR] (zero columns past N); panel p starts at p·K·NR.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PrepackPanel(int panel)
    {
        int nr = Gemm.NR;
        long n0 = (long)panel * nr;
        int cols = (int)Math.Min(nr, _n - n0);
        float* dst = _bprepacked + (long)panel * _k * nr;
        for (int j = 0; j < nr; j++)
        {
            float* src = j < cols ? (float*)(_w.P + (n0 + j) * _rowBytes) : null;
            for (long k = 0; k < _k; k++)
            {
                dst[k * nr + j] = src == null ? 0f : src[k];
            }
        }
    }

    /// <summary>
    /// Packs MR activation rows over the K range [<see cref="_kb0"/>, <see cref="_kb1"/>) as [K][MR] (zero rows past the end);
    /// tile t starts at t·<see cref="_aK"/>·MR.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PackBody(int tile)
    {
        PackTile(tile, _apack, _kb0, _kb1);
    }

    /// <summary>Packs tile <paramref name="tile"/>'s activation rows over [<paramref name="k0"/>, <paramref name="k1"/>) into <paramref name="buffer"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PackTile(int tile, float* buffer, long k0, long k1)
    {
        int mr = Gemm.MR;
        long r0 = (long)tile * mr;
        int rows = (int)Math.Min(mr, _m - r0);
        float* dst = buffer + (long)tile * _aK * mr;
        float** src = stackalloc float*[mr];
        for (int i = 0; i < mr; i++)
        {
            src[i] = (i < rows ? _xrows[r0 + i] : _xrows[r0]) + k0;
        }

        Gemm.PackRows(src, mr, rows, k1 - k0, dst);
    }

    /// <summary>
    /// One task of a K chunk of the prepacked GEMM: the first 2·<see cref="_packTasks"/> tasks alternate between a GEMM task of this
    /// chunk and packing a group of activation tiles of the next chunk into the other buffer; the rest are GEMM tasks.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemmChunkBody(int task)
    {
        bool packs = _nextK0 < _k;
        if (packs && task < 2 * _packTasks && (task & 1) == 1)
        {
            int t0 = (task >> 1) * _tilesPerPackTask;
            int t1 = Math.Min(_mTiles, t0 + _tilesPerPackTask);
            for (int t = t0; t < t1; t++)
            {
                PackTile(t, _packNext, _nextK0, _nextK1);
            }

            return;
        }

        GemmBlockedBody(packs && task < 2 * _packTasks ? task >> 1 : packs ? task - _packTasks : task);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemmBody(int task)
    {
        int mr = Gemm.MR;
        int nr = Gemm.NR;
        int kcMax = Gemm.KC;
        int panel = task % _panels + _panel0;
        int block = task / _panels;
        int t0 = block * _tilesPerBlock;
        int t1 = Math.Min(_mTiles, t0 + _tilesPerBlock);
        if (t0 >= t1)
        {
            return;
        }

        long n0 = (long)panel * nr;
        int cols = (int)Math.Min(nr, _n - n0);
        float* bpack = (float*)ThreadScratch.Get(ThreadScratch.Worker, ((long)kcMax * nr + 8L * kcMax) * sizeof(float));
        float* row = bpack + (long)kcMax * nr;
        float** src = stackalloc float*[8];
        float* y = (float*)_y.P;
        int bs = Quant.BlockSize(_fmt);
        int bb = Quant.BlockBytes(_fmt);
        for (long kb = 0; kb < _k; kb += kcMax)
        {
            int kc = (int)Math.Min(kcMax, _k - kb);
            if (_bprepacked != null)
            {
                bpack = _bprepacked + ((long)panel * _k + kb) * nr;
            }

            for (int j = 0; j < nr && _bprepacked == null;)
            {
                // Whole groups of eight rows are interleaved by register transposes (they are most of a decoded panel's time, #519).
                int lanes = Avx.IsSupported && CpuIsa.Use256 && j + 8 <= cols ? 8 : 1;
                for (int l = 0; l < lanes && j < cols; l++)
                {
                    float* dst = row + (long)l * kcMax;
                    src[l] = dst;
                    if (_decoder is not null)
                    {
                        _decoder(n0 + j + l, kb, kc, dst);
                    }
                    else if (_fmt == WeightFormat.F32)
                    {
                        src[l] = (float*)(_w.P + (n0 + j + l) * _rowBytes) + kb;
                    }
                    else
                    {
                        Quant.Dequantize(_fmt, _w.P + (n0 + j + l) * _rowBytes + kb / bs * bb, kc, dst);
                    }
                }

                int interleaved = lanes == 8 ? kc & ~7 : 0;
                if (interleaved > 0)
                {
                    Gemm.InterleaveEight(src, interleaved, bpack + j, nr);
                }

                for (int l = 0; l < lanes; l++)
                {
                    for (int k = interleaved; k < kc; k++)
                    {
                        bpack[k * nr + j + l] = j < cols ? src[l][k] : 0f;
                    }
                }

                j += lanes;
            }

            bool accumulate = kb > 0;
            for (int t = t0; t < t1; t++)
            {
                float* a = _apack + ((long)t * _aK + kb - _kb0) * mr;
                float* c = y + (long)t * mr * _n + n0;
                int rows = (int)Math.Min(mr, _m - (long)t * mr);
                if (rows == mr && cols == nr)
                {
                    Gemm.Tile(a, bpack, nr, c, _n, kc, null, accumulate);
                }
                else
                {
                    Gemm.TileEdge(a, bpack, nr, c, _n, kc, null, accumulate, rows, cols);
                }

                if (_epilogue is not null && kb + kc >= _k)
                {
                    _epilogue.ApplyTile(c, _n, (long)t * mr * _n + n0, rows, cols);
                }
            }
        }
    }

    /// <summary>
    /// One row block and one group of panels of a prepacked GEMM over the K chunk [<see cref="_kb0"/>, <see cref="_kb1"/>): for
    /// every K block, each panel runs over all tiles of the block while their packed activations stay in L2. Every output tile sums
    /// its K blocks in the same order as <see cref="GemmBody"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GemmBlockedBody(int task)
    {
        int mr = Gemm.MR;
        int nr = Gemm.NR;
        int kcMax = Gemm.KC;
        int group = task % _panelGroups;
        int block = task / _panelGroups;
        int t0 = block * _tilesPerBlock;
        int t1 = Math.Min(_mTiles, t0 + _tilesPerBlock);
        int p0 = group * _panelsPerGroup;
        int p1 = Math.Min(_panels, p0 + _panelsPerGroup);
        float* y = (float*)_y.P;
        for (long kb = _kb0; kb < _kb1; kb += kcMax)
        {
            int kc = (int)Math.Min(kcMax, _k - kb);
            bool accumulate = kb > 0;
            bool last = kb + kc >= _k;
            for (int panel = p0; panel < p1; panel++)
            {
                long n0 = (long)panel * nr;
                int cols = (int)Math.Min(nr, _n - n0);
                float* bpack = _bprepacked + ((long)panel * _k + kb) * nr;
                for (int t = t0; t < t1; t++)
                {
                    float* a = _apack + ((long)t * _aK + kb - _kb0) * mr;
                    float* c = y + (long)t * mr * _n + n0;
                    int rows = (int)Math.Min(mr, _m - (long)t * mr);
                    if (rows == mr && cols == nr)
                    {
                        Gemm.Tile(a, bpack, nr, c, _n, kc, null, accumulate);
                    }
                    else
                    {
                        Gemm.TileEdge(a, bpack, nr, c, _n, kc, null, accumulate, rows, cols);
                    }

                    if (_epilogue is not null && last)
                    {
                        _epilogue.ApplyTile(c, _n, (long)t * mr * _n + n0, rows, cols);
                    }
                }
            }
        }
    }

    // ---- float rows (few rows without integer dot) -----------------------------------------------------------------

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int c)
    {
        long g0 = c * _perChunk;
        long g1 = Math.Min(_groups, g0 + _perChunk);
        long m = _m;
        var accArr = s_acc;
        if (accArr is null || accArr.Length < m * 4)
        {
            s_acc = accArr = new float[Math.Max(m * 4, 4096)];
        }

        float* wbuf = stackalloc float[4 * KB];
        float* res = stackalloc float[8];
        float** wp = stackalloc float*[4];
        byte** rows = stackalloc byte*[4];
        int bs = Quant.BlockSize(_fmt);
        int bb = Quant.BlockBytes(_fmt);
        fixed (float* acc = accArr)
        {
            for (long g = g0; g < g1; g++)
            {
                long n0 = g * 4;
                int nr = (int)Math.Min(4, _n - n0);
                for (int r = 0; r < 4; r++)
                {
                    rows[r] = _w.P + Math.Min(n0 + r, _n - 1) * _rowBytes;
                }

                if (m <= FusedRowsMax && _fused)
                {
                    for (long t = 0; t < m; t++)
                    {
                        Quant.DotRows4(_fmt, _xrows[t], rows, _k / bs, res);
                        float* y1 = (float*)_y.P + t * _n + n0;
                        for (int r = 0; r < nr; r++)
                        {
                            y1[r] = res[r];
                        }
                    }

                    continue;
                }
                new Span<float>(acc, (int)(m * 4)).Clear();
                for (long kb = 0; kb < _k; kb += KB)
                {
                    long len = Math.Min(KB, _k - kb);
                    for (int r = 0; r < 4; r++)
                    {
                        if (_fmt == WeightFormat.F32)
                        {
                            wp[r] = (float*)rows[r] + kb;
                        }
                        else
                        {
                            Quant.Dequantize(_fmt, rows[r] + kb / bs * bb, len, wbuf + r * KB);
                            wp[r] = wbuf + r * KB;
                        }
                    }
                    long t = 0;
                    for (; m > FusedRowsMax && t + 2 <= m; t += 2)
                    {
                        Simd.Dot4x2(_xrows[t] + kb, _xrows[t + 1] + kb, wp[0], wp[1], wp[2], wp[3], len, res);
                        float* a0 = acc + t * 4;
                        float* a1 = a0 + 4;
                        a0[0] += res[0];
                        a0[1] += res[1];
                        a0[2] += res[2];
                        a0[3] += res[3];
                        a1[0] += res[4];
                        a1[1] += res[5];
                        a1[2] += res[6];
                        a1[3] += res[7];
                    }
                    for (; t < m; t++)
                    {
                        Simd.Dot4(_xrows[t] + kb, wp[0], wp[1], wp[2], wp[3], len, res);
                        float* a0 = acc + t * 4;
                        a0[0] += res[0];
                        a0[1] += res[1];
                        a0[2] += res[2];
                        a0[3] += res[3];
                    }
                }
                for (long t = 0; t < m; t++)
                {
                    float* y = (float*)_y.P + t * _n + n0;
                    for (int r = 0; r < nr; r++)
                    {
                        y[r] = acc[t * 4 + r];
                    }
                }
            }
        }
    }
}
