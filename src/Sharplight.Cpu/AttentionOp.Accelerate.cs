using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

// Prompt attention on Apple's Accelerate (#1887): per query head and block of query rows S = scale · Q·Kᵀ (cblas_sgemm, SME), a two-pass
// softmax over each row's visible keys (mask, causal / window / packed ranges, sinks; exp(s - max) in place, keys outside a row's range
// zeroed), then O = P·V straight into the output rows, each scaled by 1 / its sum afterwards. Every task runs both products and its softmax
// on one thread; several threads at once keep the SME unit busy while others run their softmax on the NEON units (benchmarks/1887.md).
// Not bit-identical to the tiled kernel (its online softmax rescales partial sums per key block); within the attention tests' tolerances.
internal sealed unsafe partial class AttentionOp
{
    /// <summary>
    /// Whether new ops may take the Accelerate path where <see cref="AppleBlas.Enabled"/> (<c>SHARPLIGHT_CPU_ACCELERATE_ATTENTION=0</c> keeps the
    /// tiled kernel; tests set it to compare both).
    /// </summary>
    internal static bool AccelerateAllowed = FeatureToggles.ReadBool("SHARPLIGHT_CPU_ACCELERATE_ATTENTION") ?? true;

    /// <summary>
    /// Query rows per sequence from which a tiled attention pass runs on Accelerate (<c>SHARPLIGHT_CPU_ACCELERATE_ATTENTION_MIN_ROWS</c>
    /// overrides; benchmarks/1887.md); shorter passes stay on the NEON tiles.
    /// </summary>
    internal static int AccelerateMinRows = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_ATTENTION_MIN_ROWS") is { } r && r > 0 ? r : 128;

    /// <summary>
    /// Threads that work through the (head, row block) tasks at once, each calling cblas for its products and running its softmax
    /// (<c>SHARPLIGHT_CPU_ACCELERATE_ATTENTION_CALLS</c> overrides; default 0 = one per two tasks, at most every thread; benchmarks/1887.md).
    /// </summary>
    internal static int AccelerateCalls = FeatureToggles.ReadInt("SHARPLIGHT_CPU_ACCELERATE_ATTENTION_CALLS") is { } c && c >= 0 ? c : 0;

    /// <summary>Most query rows of one task (one score block of rows x visible keys).</summary>
    private const long AccelerateBlockRows = 256;

    /// <summary>
    /// Largest score block of one task in floats (4 MB, a grow-only <see cref="ThreadScratch.Worker"/> buffer on every thread that runs tasks;
    /// fewer rows per block when the keys are many, at least 16).
    /// </summary>
    private const long AccelerateBlockFloats = 1L << 20;

    /// <summary>Tests: passes that ran on Accelerate so far.</summary>
    internal static long AcceleratePasses;

    private bool _accelerate;
    private Action<int>? _accelerateWorker;
    private long[]? _accSegments;
    private int _accSegmentCount;
    private long[]? _accBlockList;
    private int _accBlockCount;
    private int _accTasks;
    private int _accNext;
    private float* _accKeys;
    private long _accKeyRow;
    private long _accKeyHead;
    private float* _accValues;
    private long _accValueRow;
    private long _accValueHead;
    private bool _accelerated;

    /// <summary>Whether this op may take the Accelerate path (decided once, with the tiled kernel's own conditions).</summary>
    private void InitAccelerate()
    {
        _accelerate = _tiledLanes > 0 && AppleBlas.Enabled && AccelerateAllowed && _disentangled is null && _positionBias is null
            && _q.Rank == 3 && _q.Strides[2] == 1 && _y.IsDense
            && _q.Strides[0] >= _d && _q.Strides[0] <= int.MaxValue && _k.Strides[0] >= _d && _k.Strides[0] <= int.MaxValue
            && _v.Strides[0] >= _dv && _v.Strides[0] <= int.MaxValue && (long)_hq * _dv <= int.MaxValue;
        _accelerateWorker = AccelerateWorker;
    }

    /// <summary>Runs the pass on Accelerate when it is long enough; false leaves it to the tiled kernel.</summary>
    private bool TryRunAccelerate()
    {
        if (!_accelerate || !AccelerateSegments())
        {
            return false;
        }

        VisibleKeys(_t - 1, out _, out long maxEnd);
        if (_spans is not null)
        {
            maxEnd = _s;
        }

        if (maxEnd <= 0 || maxEnd > int.MaxValue)
        {
            return false;
        }

        _accKeys = (float*)_k.P;
        _accKeyRow = _k.Strides[0];
        _accKeyHead = _k.Strides[1];
        _accValues = (float*)_v.P;
        _accValueRow = _v.Strides[0];
        _accValueHead = _v.Strides[1];
        if (_kHalf || _vHalf)
        {
            // f16 caches: the visible rows converted to f32 once ([hkv][rows + ScoreKeys][d], as the tiled pass does), read from there.
            VisibleKeys(0, out long convertFirst, out _);
            if (_spans is not null)
            {
                convertFirst = 0;
            }

            long convertRows = maxEnd - convertFirst;
            long convertBytes = _hkv * (convertRows + ScoreKeys) * (_d + (long)_dv) * sizeof(float);
            if (convertRows <= 0 || convertBytes > MaxConvertedBytes)
            {
                return false;
            }

            float* scratch = (float*)ThreadScratch.Get(ThreadScratch.Caller, convertBytes);
            _convertedFirst = convertFirst;
            _convertedRows = convertRows;
            _keysF32 = scratch;
            _valuesF32 = scratch + _hkv * (convertRows + ScoreKeys) * _d;
            CpuParallel.For((int)(_hkv * ((convertRows + KeyBlock - 1) / KeyBlock)), _convertTask!);
            _accKeys = _keysF32 - convertFirst * _d;
            _accKeyRow = _d;
            _accKeyHead = (convertRows + ScoreKeys) * _d;
            _accValues = _valuesF32 - convertFirst * _dv;
            _accValueRow = _dv;
            _accValueHead = (convertRows + ScoreKeys) * _dv;
        }

        AccelerateBlocks();
        long tasks = (long)_accBlockCount * _hq;
        if (tasks > int.MaxValue)
        {
            return false;
        }

        _accTasks = (int)tasks;
        _accNext = -1;
        int workers = AccelerateCalls > 0 ? AccelerateCalls : Math.Max(1, _accTasks / 2);
        workers = Math.Max(1, Math.Min(workers, Math.Min(_accTasks, CpuParallel.Threads)));
        if (workers == 1)
        {
            AccelerateWorker(0);
        }
        else
        {
            CpuParallel.For(workers, _accelerateWorker!);
        }

        _splits = 1;
        _accelerated = true;
        Interlocked.Increment(ref AcceleratePasses);
        return true;
    }

    /// <summary>
    /// Splits the pass into sequences (<see cref="_accSegments"/>: first row, rows): the batched form's sequences, the runs of query rows
    /// sharing one first key row under packed spans, or the whole pass. False when the pass is too short for Accelerate: a sequence under
    /// <see cref="AccelerateMinRows"/> (batched / plain), or packed spans whose long sequences (at least <see cref="AccelerateMinRows"/> rows)
    /// cover less than 3/4 of the rows — packed batches of short embedding / reranker inputs stay on the tiled kernel, which scores each row's own
    /// span only; the few short sequences of a mostly long pass (decode rows beside a prompt chunk) run as their own small tasks.
    /// </summary>
    private bool AccelerateSegments()
    {
        long count;
        if (_spans is null)
        {
            long sequenceRows = _sequenceRows > 0 ? _sequenceRows : _t;
            if (sequenceRows < AccelerateMinRows)
            {
                return false;
            }

            count = _t / sequenceRows;
            if (count > int.MaxValue / 2)
            {
                return false;
            }

            EnsureSegments(count);
            for (long i = 0; i < count; i++)
            {
                _accSegments![2 * i] = i * sequenceRows;
                _accSegments[2 * i + 1] = sequenceRows;
            }

            _accSegmentCount = (int)count;
            return true;
        }

        int* sp = (int*)_spans.P;
        long longRows = 0;
        count = 0;
        for (long t = 0; t < _t;)
        {
            long e = t + 1;
            while (e < _t && sp[2 * e] == sp[2 * t])
            {
                e++;
            }

            if (e - t >= AccelerateMinRows)
            {
                longRows += e - t;
            }

            count++;
            t = e;
        }

        if (longRows * 4 < _t * 3L || count > int.MaxValue / 2)
        {
            return false;
        }

        EnsureSegments(count);
        count = 0;
        for (long t = 0; t < _t;)
        {
            long e = t + 1;
            while (e < _t && sp[2 * e] == sp[2 * t])
            {
                e++;
            }

            _accSegments![2 * count] = t;
            _accSegments[2 * count + 1] = e - t;
            count++;
            t = e;
        }

        _accSegmentCount = (int)count;
        return true;
    }

    private void EnsureSegments(long count)
    {
        if (_accSegments is null || _accSegments.Length < 2 * count)
        {
            _accSegments = new long[2 * count];
        }
    }

    /// <summary>
    /// The row blocks of every sequence (<see cref="_accBlockList"/>: first row, rows), each at most <see cref="AccelerateBlockRows"/> rows and
    /// one score block of <see cref="AccelerateBlockFloats"/> over its sequence's keys, even within a sequence; ordered by block index within
    /// the sequence, last first (under a causal mask they see the most keys).
    /// </summary>
    private void AccelerateBlocks()
    {
        long total = 0;
        int maxBlocks = 0;
        Span<long> sizes = _accSegmentCount <= 256 ? stackalloc long[2 * _accSegmentCount] : new long[2 * _accSegmentCount];
        for (int i = 0; i < _accSegmentCount; i++)
        {
            long first = _accSegments![2 * i];
            long rows = _accSegments[2 * i + 1];
            VisibleKeys(first, out long kf, out _);
            VisibleKeys(first + rows - 1, out _, out long ke);
            long keys = Math.Max(1, ke - kf);
            long blockRows = AppleBlasProduct.EvenBlock(rows, Math.Clamp(AccelerateBlockFloats / keys, 16, AccelerateBlockRows), out _);
            long blocks = (rows + blockRows - 1) / blockRows;
            sizes[2 * i] = blockRows;
            sizes[2 * i + 1] = blocks;
            total += blocks;
            maxBlocks = (int)Math.Max(maxBlocks, blocks);
        }

        if (_accBlockList is null || _accBlockList.Length < 2 * total)
        {
            _accBlockList = new long[2 * total];
        }

        int n = 0;
        for (int b = maxBlocks - 1; b >= 0; b--)
        {
            for (int i = 0; i < _accSegmentCount; i++)
            {
                if (b < sizes[2 * i + 1])
                {
                    long r0 = b * sizes[2 * i];
                    _accBlockList[2 * n] = _accSegments![2 * i] + r0;
                    _accBlockList[2 * n + 1] = Math.Min(sizes[2 * i], _accSegments[2 * i + 1] - r0);
                    n++;
                }
            }
        }

        _accBlockCount = n;
    }

    /// <summary>Claims tasks until none are left (the blocks in <see cref="_accBlockList"/> order, every query head of one block in turn).</summary>
    private void AccelerateWorker(int worker)
    {
        int task;
        while ((task = Interlocked.Increment(ref _accNext)) < _accTasks)
        {
            int block = task / _hq;
            AccelerateTask(_accBlockList![2 * block], (int)_accBlockList[2 * block + 1], task % _hq);
        }
    }

    /// <summary>Query head <paramref name="h"/> of the <paramref name="mb"/> query rows from <paramref name="t0"/> (all of one sequence).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AccelerateTask(long t0, int mb, int h)
    {
        int hk = h / (_hq / _hkv);
        int dv = _dv;
        float* y = (float*)_y.P + (t0 * _hq + h) * dv;
        int ldy = _hq * dv;

        long kf = long.MaxValue;
        long ke = 0;
        for (long t = t0; t < t0 + mb; t++)
        {
            VisibleKeys(t, out long f, out long e);
            if (e > f)
            {
                kf = Math.Min(kf, f);
                ke = Math.Max(ke, e);
            }
        }

        if (ke <= kf)
        {
            for (int i = 0; i < mb; i++)
            {
                new Span<float>(y + (long)i * ldy, dv).Clear();
            }

            return;
        }

        int n = (int)(ke - kf);
        float* s = (float*)ThreadScratch.Get(ThreadScratch.Worker, ((long)mb * n + mb) * sizeof(float));
        float* q = _q.F(t0 * _hq + h);
        float* k = _accKeys + kf * _accKeyRow + hk * _accKeyHead;
        float* v = _accValues + kf * _accValueRow + hk * _accValueHead;
        AppleBlas.Gemm(false, true, mb, n, _d, _scale, q, (int)_q.Strides[0], k, (int)_accKeyRow, 0f, s, n);

        bool sink = _sinks is not null;
        float sinkScore = sink ? ((float*)_sinks!.P)[h * _sinks.Strides[0]] : float.NegativeInfinity;
        float* inverse = s + (long)mb * n;
        for (int i = 0; i < mb; i++)
        {
            long t = t0 + i;
            float* row = s + (long)i * n;
            VisibleKeys(t, out long f, out long e);
            int lo = (int)Math.Clamp(f - kf, 0, n);
            int hi = (int)Math.Clamp(e - kf, lo, n);
            new Span<float>(row, lo).Clear();
            new Span<float>(row + hi, n - hi).Clear();
            float* mask = null;
            long ms = 0;
            if (_mask is not null)
            {
                ms = MaskColumnStride;
                mask = MaskRow(t, h) + (kf + lo) * ms;
            }

            inverse[i] = SoftmaxRow(row + lo, hi - lo, mask, ms, sinkScore);
        }

        AppleBlas.Gemm(false, false, mb, dv, n, 1f, s, n, v, (int)_accValueRow, 0f, y, ldy);
        for (int i = 0; i < mb; i++)
        {
            float* yr = y + (long)i * ldy;
            Simd.Scale(yr, yr, inverse[i], dv);
        }
    }

    /// <summary>
    /// The unnormalized softmax of one row of <paramref name="count"/> scores in place (plus the mask row, <paramref name="ms"/> apart, and the
    /// sink): exp(score - max); returns 1 / the sum (with the sink's term), or 0 when no score is finite (the row is then zeroed).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float SoftmaxRow(float* row, int count, float* mask, long ms, float sinkScore)
    {
        int j = 0;
        var m0 = Vector128.Create(float.NegativeInfinity);
        var m1 = m0;
        if (mask != null && ms == 1)
        {
            for (; j + 8 <= count; j += 8)
            {
                var a = Vector128.Load(row + j) + Vector128.Load(mask + j);
                var b = Vector128.Load(row + j + 4) + Vector128.Load(mask + j + 4);
                a.Store(row + j);
                b.Store(row + j + 4);
                m0 = Vector128.Max(m0, a);
                m1 = Vector128.Max(m1, b);
            }
        }
        else if (mask == null)
        {
            for (; j + 8 <= count; j += 8)
            {
                m0 = Vector128.Max(m0, Vector128.Load(row + j));
                m1 = Vector128.Max(m1, Vector128.Load(row + j + 4));
            }
        }

        var mv = Vector128.Max(m0, m1);
        float max = MathF.Max(sinkScore, MathF.Max(MathF.Max(mv[0], mv[1]), MathF.Max(mv[2], mv[3])));
        for (; j < count; j++)
        {
            if (mask != null)
            {
                row[j] += mask[j * ms];
            }

            max = MathF.Max(max, row[j]);
        }

        if (max == float.NegativeInfinity)
        {
            new Span<float>(row, count).Clear();
            return 0f;
        }

        var shift = Vector128.Create(max);
        var s0 = Vector128<float>.Zero;
        var s1 = Vector128<float>.Zero;
        j = 0;
        for (; j + 8 <= count; j += 8)
        {
            var a = VectorExp.ExpNonPositive(Vector128.Load(row + j) - shift);
            var b = VectorExp.ExpNonPositive(Vector128.Load(row + j + 4) - shift);
            a.Store(row + j);
            b.Store(row + j + 4);
            s0 += a;
            s1 += b;
        }

        float sum = Vector128.Sum(s0 + s1);
        if (j < count)
        {
            // The tail as one zero-padded vector (exp of -inf is exactly 0).
            float* tail = stackalloc float[4];
            for (; j < count; j += 4)
            {
                int left = Math.Min(4, count - j);
                Vector128.Create(float.NegativeInfinity).Store(tail);
                new ReadOnlySpan<float>(row + j, left).CopyTo(new Span<float>(tail, left));
                var e = VectorExp.ExpNonPositive(Vector128.Load(tail) - shift);
                e.Store(tail);
                new ReadOnlySpan<float>(tail, left).CopyTo(new Span<float>(row + j, left));
                sum += Vector128.Sum(e);
            }
        }

        if (sinkScore != float.NegativeInfinity)
        {
            sum += VectorExp.Exp(sinkScore - max);
        }

        return sum > 0f ? 1f / sum : 0f;
    }
}
