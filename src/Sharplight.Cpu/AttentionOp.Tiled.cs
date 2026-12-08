using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Tiled ("flash") attention for the common case: one sequence (or the equal-length sequences of the batched form), f32/f16 K
// and V, causal or full, optional sliding window, additive mask and sinks. A task owns the query rows of one KV head that fit
// into the vector lanes (heads of the GQA group x consecutive tokens, one row per lane), streams the keys in blocks and keeps a running softmax per lane, so every K/V row is converted
// once per task and every multiply-add works on a full vector of rows. Short queries (decode) split the keys over several
// tasks whose partial results are merged afterwards. Packed sequences (i32 spans, no window) give every lane its own key range
// (a task's tokens may straddle sequences: it streams the union and masks per lane); DeBERTa's disentangled bias is added to the
// scores of each key block (#275), T5's position bias by distance likewise (#1550).
internal sealed unsafe partial class AttentionOp
{
    private const int KeyBlock = 32;
    private const int ScoreKeys = 8;
    private const int ValueColumns = 8;
    private const int MinKeysPerSplit = 4 * KeyBlock;

    /// <summary>
    /// Keys the rows of a pass must see (the last row of a causal pass; on average in packed sequences) for tasks of two lane groups when their
    /// ranges differ: the union a task streams grows by a lane group's rows.
    /// </summary>
    private const long MinTwoGroupKeys = 128;

    /// <summary>Up to this many query tokens use the dot-product row kernel instead of the lane-tiled one.</summary>
    private const int RowPathMaxTokens = 2;

    /// <summary>K/V rows the decode kernel prefetches ahead (the cache rows of one head are strided, which hardware prefetchers follow poorly).</summary>
    private const int PrefetchRows = 8;

    /// <summary>Largest f32 copy of an f16 cache's visible rows that a prompt pass converts up front (beyond it, every task converts its blocks).</summary>
    private const long MaxConvertedBytes = 64L << 20;

    /// <summary><see cref="DiagnosticSwitches.AttentionLaneGroups"/>; tests set it to compare both task forms.</summary>
    internal static int LaneGroups = DiagnosticSwitches.AttentionLaneGroups;

    private int _tiledLanes;
    private int _taskLanes;
    private bool _laneFma;
    private Action<int>? _tiled256;
    private Action<int>? _tiled512;
    private Action<int>? _tiled128;
    private Action<int>? _rowTask;
    private Action<int>? _positionTask;
    private Action<int>? _mergeTask;
    private bool _byPosition;
    private int _headsPerTask;
    private int _tokensPerTask;
    private int _headBlocks;
    private int _tokenBlocks;
    private int _blocksPerSequence;
    private int _splits;
    private long _splitKeys;
    private float* _partials;
    private float* _keysF32;
    private float* _valuesF32;
    private long _convertedFirst;
    private long _convertedRows;
    private Action<int>? _convertTask;

    /// <summary>Chooses the tiled kernel's vector width, or 0 when this attention needs the general path.</summary>
    private void InitTiled()
    {
        bool symmetricWindow = (_window > 0 && _offsetScalar is null && !_causal) || _rowWindow;
        bool plain = _selection is null && _compressed is null && _rows is null && (_spans is null || (_window == 0 && !_prefixSpans && !DiagnosticSwitches.NoTiledSpans)) && (_disentangled is null || !DiagnosticSwitches.NoTiledSpans) && _pages is null && _alibiSlopes is null && _relativeBias is null && _kQuant is null && !symmetricWindow
            && (_sinks is null || _sinks.Dims.Length == 1)
            && _vQuant is null && _chunk == 0 && _softcap == 0f && _dv % ValueColumns == 0
            && _k.Strides[2] == 1 && _v.Strides[2] == 1;
        _tiledLanes = !plain ? 0 : CpuIsa.Use512 ? FloatLanes512.Count : CpuIsa.Use256 ? FloatLanes256.Count
            : CpuIsa.Use128 ? FloatLanes128x2.Count : 0;
        _tiled256 = TiledTask<FloatLanes256>;
        _tiled512 = TiledTask<FloatLanes512>;
        _tiled128 = CpuIsa.Use128 ? TiledTask<FloatLanes128x2> : null;
        _laneFma = LaneFma;
        _rowTask = RowTask;
        _positionTask = PositionTask;
        _mergeTask = bt => MergeSplit(bt, _hq / _hkv);
        _convertTask = ConvertTask;
        InitAccelerate();
    }

    /// <summary>Visible keys [first, end) of query row <paramref name="t"/>.</summary>
    private void VisibleKeys(long t, out long first, out long end)
    {
        if (_sequenceRows > 0)
        {
            first = t / _sequenceRows * _sequenceKeys;
            end = first + _sequenceKeys;
            return;
        }

        if (_spans is not null)
        {
            int* sp = (int*)_spans.P + t * 2;
            first = sp[0];
            end = sp[0] + (long)sp[1];
            if (_causal)
            {
                end = Math.Min(end, t + 1);
            }

            end = Math.Max(end, first);
            return;
        }

        end = _offsetScalar is not null ? _causal ? _past + t + 1 : _past + _t : _causal ? Math.Min(_s, t + _s - _t + 1) : _s;
        first = _window > 0 ? Math.Max(0, end - _window) : 0;
    }

    private void RunTiled()
    {
        int group = _hq / _hkv;
        bool rowPath = _t <= RowPathMaxTokens;
        _accelerated = false;
        if (!rowPath && TryRunAccelerate())
        {
            return;
        }

        int threads = CpuParallel.Threads;
        int lanes = rowPath ? group : _tiledLanes;
        if (!rowPath && _tiledLanes == FloatLanes512.Count && TwoLaneGroups(group, threads))
        {
            lanes = 2 * FloatLanes512.Count;
        }

        _taskLanes = lanes;
        _headsPerTask = rowPath ? group : Math.Min(group, lanes);
        long sequenceRows = _sequenceRows > 0 ? _sequenceRows : _t;   // token blocks never straddle sequences
        _tokensPerTask = rowPath ? 1 : Math.Max(1, lanes / _headsPerTask);
        _headBlocks = (group + _headsPerTask - 1) / _headsPerTask;
        _blocksPerSequence = (int)((sequenceRows + _tokensPerTask - 1) / _tokensPerTask);
        _tokenBlocks = (int)(_t / sequenceRows * _blocksPerSequence);
        long baseTasks = (long)_hkv * _headBlocks * _tokenBlocks;
        VisibleKeys(_t - 1, out _, out long maxEnd);
        if (_spans is not null)
        {
            maxEnd = _s;   // spans need not end in order
        }

        _splits = 1;
        _byPosition = rowPath && _sequenceRows <= 0 && _spans is null && _disentangled is null && _positionBias is null && _hkv > 1 && !DiagnosticSwitches.AttentionByHead
            && _k.Strides[1] == _d && _k.Strides[0] == _hkv * _k.Strides[1] && _v.Strides[1] == _dv && _v.Strides[0] == _hkv * _v.Strides[1];
        if (_byPosition)
        {
            long wanted = ((long)DiagnosticSwitches.AttentionSplitsPerThread * threads + _tokenBlocks - 1) / _tokenBlocks;
            _splits = (int)Math.Clamp(Math.Min(wanted, maxEnd / MinKeysPerPositionSplit), 1, 64);
        }
        else if (baseTasks < 2L * threads && _sequenceRows <= 0)
        {
            long wanted = (2L * threads + baseTasks - 1) / baseTasks;
            _splits = (int)Math.Clamp(Math.Min(wanted, maxEnd / MinKeysPerSplit), 1, 64);
        }

        _splitKeys = (maxEnd + _splits - 1) / _splits;
        int splitAlign = _byPosition ? ScoreKeys : KeyBlock;   // by-position tasks have no key blocks: equal splits balance the threads
        _splitKeys = (_splitKeys + splitAlign - 1) / splitAlign * splitAlign;

        // An f16 cache read by several tasks per KV head (every prompt pass) is converted to f32 once, [hkv][rows + ScoreKeys][d]
        // with zero rows after each head's (the padded keys of a partial block), instead of once per task: with seven heads per
        // KV head (Qwen2.5-0.5B) a task holds one token, so every K / V row was converted once per query token (#303).
        VisibleKeys(0, out long convertFirst, out _);
        if (_spans is not null)
        {
            convertFirst = 0;
        }

        long convertRows = maxEnd - convertFirst;
        long convertBytes = _hkv * (convertRows + ScoreKeys) * (_d + (long)_dv) * sizeof(float);
        bool convert = !rowPath && (_kHalf || _vHalf) && !DiagnosticSwitches.NoAttentionConvert && (long)_headBlocks * _tokenBlocks >= 2 && convertRows > 0 && convertBytes <= MaxConvertedBytes;
        long partialFloats = _splits > 1 ? baseTasks * _splits * lanes * (_dv + 2L) : 0;
        _keysF32 = null;
        _valuesF32 = null;
        if (_splits > 1 || convert)
        {
            float* scratch = (float*)ThreadScratch.Get(ThreadScratch.Caller, partialFloats * sizeof(float) + (convert ? convertBytes : 0));
            _partials = scratch;
            if (convert)
            {
                _convertedFirst = convertFirst;
                _convertedRows = convertRows;
                _keysF32 = scratch + partialFloats;
                _valuesF32 = _keysF32 + _hkv * (convertRows + ScoreKeys) * _d;
                CpuParallel.For((int)(_hkv * ((convertRows + KeyBlock - 1) / KeyBlock)), _convertTask!);
            }
        }

        if (_byPosition)
        {
            CpuParallel.For(_tokenBlocks * _splits, _positionTask!);
            if (_splits > 1)
            {
                // Up to 64 splits of every query head: merged in parallel by KV head and token (serially it cost 15 % at 16 threads).
                CpuParallel.For((int)baseTasks, _mergeTask!);
            }

            return;
        }

        var body = rowPath ? _rowTask! : _tiledLanes == FloatLanes512.Count ? _tiled512! : CpuIsa.Use256 ? _tiled256! : _tiled128!;
        CpuParallel.For((int)(baseTasks * _splits), body);
        if (_splits > 1)
        {
            MergeSplits(baseTasks, lanes);
        }
    }

    /// <summary>
    /// Whether the tasks of a 512-bit pass hold two lane groups (32 query rows; #331): each K / V broadcast then feeds two multiply-adds, which
    /// a core with two 512-bit FMAs per cycle needs. A task streams the union of its rows' key ranges, so rows with ranges of their own must
    /// see enough keys for the wider union not to cost more, and the halved task count must still feed every thread without splitting the keys.
    /// </summary>
    private bool TwoLaneGroups(int group, int threads)
    {
        if (LaneGroups != 0)
        {
            return LaneGroups == 2;
        }

        int lanes = 2 * FloatLanes512.Count;
        long sequenceRows = _sequenceRows > 0 ? _sequenceRows : _t;
        int heads = Math.Min(group, lanes);
        int tokens = Math.Max(1, lanes / heads);
        long tasks = (long)_hkv * ((group + heads - 1) / heads) * (_t / sequenceRows * ((sequenceRows + tokens - 1) / tokens));
        if (tasks < 2L * threads)
        {
            return false;
        }

        if (_spans is not null)
        {
            int* spans = (int*)_spans.P;
            long keys = 0;
            for (long t = 0; t < _t; t++)
            {
                keys += spans[t * 2 + 1];
            }

            return keys >= MinTwoGroupKeys * _t;
        }

        VisibleKeys(_t - 1, out long first, out long end);
        return (!_causal && _window == 0) || end - first >= MinTwoGroupKeys;
    }

    /// <summary>
    /// Decode-sized queries: the few query heads of one KV head and token against a range of keys, in dot-product form
    /// (each K/V row is converted once and used by every head of the group).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RowTask(int task)
    {
        int split = task % _splits;
        int rest = task / _splits;
        long t = rest % _tokenBlocks;
        int hk = rest / _tokenBlocks;
        int group = _hq / _hkv;
        int h0 = hk * group;
        int d = _d;
        int dv = _dv;
        VisibleKeys(t, out long f, out long e);
        f = Math.Max(f, split * _splitKeys);
        e = Math.Min(e, (split + 1) * _splitKeys);
        int n = (int)Math.Max(0, e - f);
        long floats = (long)group * d + Math.Max(d, dv) + (long)group * n + (long)group * dv + 2L * group;
        float* qs = (float*)ThreadScratch.Get(ThreadScratch.Worker, floats * sizeof(float));
        float* row = qs + (long)group * d;
        float* sc = row + Math.Max(d, dv);
        float* o = sc + (long)group * n;
        float* state = o + (long)group * dv;
        for (int r = 0; r < group; r++)
        {
            Simd.Scale(_q.F(t * _hq + h0 + r), qs + (long)r * d, _scale, d);
        }

        long ks0 = _k.Strides[0];
        long ks1 = _k.Strides[1];
        long vs0 = _v.Strides[0];
        long vs1 = _v.Strides[1];
        int kRowBytes = d * (_kHalf ? sizeof(ushort) : sizeof(float));
        int vRowBytes = dv * (_vHalf ? sizeof(ushort) : sizeof(float));
        for (int j = 0; j < n; j++)
        {
            if (j + PrefetchRows < n)
            {
                Simd.Prefetch(_k.P + ((f + j + PrefetchRows) * ks0 + hk * ks1) * (_kHalf ? 2 : 4), kRowBytes);
            }

            float* k = KeyRow(row, (f + j) * ks0 + hk * ks1);
            for (int r = 0; r < group; r++)
            {
                float bias = _mask is null ? 0f : MaskRow(t, h0 + r)[(f + j) * MaskColumnStride];
                sc[(long)r * n + j] = Simd.Dot(qs + (long)r * d, k, d) + bias;
            }

            if (_disentangled is not null)
            {
                for (int r = 0; r < group; r++)
                {
                    sc[(long)r * n + j] += DisentangledBias(t, h0 + r, f + j);
                }
            }

            if (_positionBias is not null)
            {
                int width = 2 * _positionBiasRange + 1;
                long distance = Math.Clamp(f + j - QueryPosition(t), -_positionBiasRange, _positionBiasRange) + _positionBiasRange;
                for (int r = 0; r < group; r++)
                {
                    sc[(long)r * n + j] += _positionBias[(h0 + r) * width + distance];
                }
            }
        }

        for (int r = 0; r < group; r++)
        {
            bool sink = _sinks is not null && split == 0;
            float m = sink ? ((float*)_sinks!.P)[(h0 + r) * _sinks.Strides[0]] : float.NegativeInfinity;
            float* sr = sc + (long)r * n;
            m = MathF.Max(m, n > 0 ? Simd.Max(sr, n) : float.NegativeInfinity);
            float l = 0f;
            if (m != float.NegativeInfinity)
            {
                l = Simd.ExpShifted(sr, n, m) + (sink ? VectorExp.Exp(((float*)_sinks!.P)[(h0 + r) * _sinks.Strides[0]] - m) : 0f);
            }

            state[r] = m;
            state[group + r] = l;
        }

        new Span<float>(o, group * dv).Clear();
        for (int j = 0; j < n; j++)
        {
            if (j + PrefetchRows < n)
            {
                Simd.Prefetch(_v.P + ((f + j + PrefetchRows) * vs0 + hk * vs1) * (_vHalf ? 2 : 4), vRowBytes);
            }

            float* v = ValueRow(row, (f + j) * vs0 + hk * vs1);
            for (int r = 0; r < group; r++)
            {
                Simd.Axpy(o + (long)r * dv, v, sc[(long)r * n + j], dv);
            }
        }

        for (int r = 0; r < group; r++)
        {
            float m = state[r];
            float l = state[group + r];
            float* or = o + (long)r * dv;
            if (_splits == 1)
            {
                Simd.Scale(or, (float*)_y.P + (t * _hq + h0 + r) * dv, l > 0f ? 1f / l : 0f, dv);
                continue;
            }

            float* pr = _partials + ((long)task * group + r) * (dv + 2);
            pr[0] = m;
            pr[1] = l;
            Buffer.MemoryCopy(or, pr + 2, dv * sizeof(float), dv * sizeof(float));
        }
    }

    /// <summary>The K row at element offset <paramref name="offset"/> as f32 (converted into <paramref name="buffer"/> when f16).</summary>
    private float* KeyRow(float* buffer, long offset)
    {
        if (!_kHalf)
        {
            return (float*)_k.P + offset;
        }

        Simd.HalfToFloat((ushort*)_k.P + offset, buffer, _d);
        return buffer;
    }

    /// <summary>The V row at element offset <paramref name="offset"/> as f32 (converted into <paramref name="buffer"/> when f16).</summary>
    private float* ValueRow(float* buffer, long offset)
    {
        if (!_vHalf)
        {
            return (float*)_v.P + offset;
        }

        Simd.HalfToFloat((ushort*)_v.P + offset, buffer, _dv);
        return buffer;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void TiledTask<TL>(int task) where TL : struct, IFloatLanes<TL>
    {
        int split = task % _splits;
        int rest = task / _splits;
        int tokenBlock = rest % _tokenBlocks;
        rest /= _tokenBlocks;
        int headBlock = rest % _headBlocks;
        int hk = rest / _headBlocks;
        int group = _hq / _hkv;
        int h0 = hk * group + headBlock * _headsPerTask;
        int heads = Math.Min(_headsPerTask, group - headBlock * _headsPerTask);
        long sequenceRows = _sequenceRows > 0 ? _sequenceRows : _t;
        long withinSequence = (long)(tokenBlock % _blocksPerSequence) * _tokensPerTask;
        long t0 = tokenBlock / _blocksPerSequence * sequenceRows + withinSequence;
        int tokens = (int)Math.Min(_tokensPerTask, sequenceRows - withinSequence);
        int d = _d;
        int dv = _dv;
        int lanes = (tokens - 1) * _headsPerTask + heads > TL.Count ? 2 * TL.Count : TL.Count;

        bool laneFma = typeof(TL) == typeof(FloatLanes128x2) && _laneFma;
        long floats = (long)d * lanes + (long)KeyBlock * d + (long)KeyBlock * dv + (long)KeyBlock * lanes + (long)dv * lanes + 6L * lanes;
        float* qt = (float*)ThreadScratch.Get(ThreadScratch.Worker, floats * sizeof(float));
        float* kb = qt + (long)d * lanes;
        float* vb = kb + (long)KeyBlock * d;
        float* sc = vb + (long)KeyBlock * dv;
        float* ot = sc + (long)KeyBlock * lanes;
        float* state = ot + (long)dv * lanes;
        int* first = (int*)(state + 2L * lanes);
        int* end = first + lanes;
        float* alphas = (float*)(end + lanes);
        float* maxes = alphas + lanes;

        long splitBegin = split * _splitKeys;
        long splitEnd = splitBegin + _splitKeys;
        long kbeg = long.MaxValue;
        long kend = 0;
        long maxFirst = 0;
        long minEnd = long.MaxValue;
        for (int r = 0; r < lanes; r++)
        {
            int ti = r / _headsPerTask;
            int hi = r % _headsPerTask;
            state[r] = float.NegativeInfinity;
            state[lanes + r] = 0f;
            first[r] = 0;
            end[r] = 0;
            if (ti >= tokens || hi >= heads)
            {
                continue;
            }

            VisibleKeys(t0 + ti, out long f, out long e);
            f = Math.Max(f, splitBegin);
            e = Math.Min(e, splitEnd);
            maxFirst = Math.Max(maxFirst, f);
            minEnd = Math.Min(minEnd, e);
            if (e > f)
            {
                first[r] = (int)f;
                end[r] = (int)e;
                kbeg = Math.Min(kbeg, f);
                kend = Math.Max(kend, e);
            }

            if (_sinks is not null && split == 0)
            {
                state[r] = ((float*)_sinks.P)[(h0 + hi) * _sinks.Strides[0]];
                state[lanes + r] = 1f;
            }
        }

        LoadQueries(qt, lanes, t0, tokens, h0, heads);
        new Span<float>(ot, dv * lanes).Clear();
        bool kernelMax = !laneFma && _mask is null && _disentangled is null && _positionBias is null;
        long ks0 = _k.Strides[0];
        long kOffset = hk * _k.Strides[1];
        long vs0 = _v.Strides[0];
        long vOffset = hk * _v.Strides[1];
        for (long jb = kbeg; jb < kend; jb += KeyBlock)
        {
            int nk = (int)Math.Min(KeyBlock, kend - jb);

            // Full blocks of f32 rows are read in place; f16 rows and the last partial block are converted / zero-padded.
            float* keys = kb;
            float* values = vb;
            long kStride = d;
            long vStride = dv;
            if (_keysF32 is not null)
            {
                long row = hk * (_convertedRows + ScoreKeys) + jb - _convertedFirst;
                keys = _keysF32 + row * d;
                values = _valuesF32 + row * dv;
            }
            else if (nk == KeyBlock && !_kHalf && !_vHalf)
            {
                keys = (float*)_k.P + jb * ks0 + kOffset;
                values = (float*)_v.P + jb * vs0 + vOffset;
                kStride = ks0;
                vStride = vs0;
            }
            else
            {
                LoadKeyValueBlock(kb, vb, hk, jb, nk);
            }

            // A partial last block only runs its keys rounded up to ScoreKeys (the zero-filled rest is masked like any key
            // outside the lanes' ranges): ViT's 197 keys take 200 key slots instead of 224.
            int nkPad = (nk + ScoreKeys - 1) / ScoreKeys * ScoreKeys;
            if (laneFma)
            {
                ScoresLane8(qt, keys, kStride, sc, d, nkPad);
            }
            else if (lanes == TL.Count)
            {
                TL.Store(TL.Broadcast(float.NegativeInfinity), maxes);
                Scores<TL>(qt, keys, kStride, sc, maxes, d, lanes, nkPad);
            }
            else
            {
                TL.Store(TL.Broadcast(float.NegativeInfinity), maxes);
                TL.Store(TL.Broadcast(float.NegativeInfinity), maxes + TL.Count);
                ScoresTwoGroups<TL>(qt, keys, kStride, sc, maxes, d, nkPad);
            }

            if (_mask is not null)
            {
                AddMask(sc, lanes, t0, tokens, h0, heads, jb, nk);
            }

            if (_disentangled is not null)
            {
                AddDisentangled(sc, lanes, t0, tokens, h0, heads, jb, nk);
            }

            if (_positionBias is not null)
            {
                AddPositionBias(sc, lanes, t0, tokens, h0, heads, jb, nk);
            }

            // Blocks whose keys every used lane sees (most of a causal pass) skip the range masks; unused lanes (zero queries,
            // never written out) then just get scores of their own.
            bool inRange = jb >= maxFirst && jb + nkPad <= minEnd;
            for (int g = 0; g < lanes; g += TL.Count)
            {
                TL blockMax;
                if (inRange && kernelMax)
                {
                    blockMax = TL.Load(maxes + g);
                }
                else
                {
                    blockMax = TL.Broadcast(float.NegativeInfinity);
                    float* s = sc + g;
                    for (int j = 0; j < nkPad; j++, s += lanes)
                    {
                        var score = TL.Load(s);
                        if (!inRange)
                        {
                            score = TL.KeepInRange(score, (int)(jb + j), first + g, end + g);
                            TL.Store(score, s);
                        }

                        blockMax = TL.MaxNative(blockMax, score);
                    }
                }

                SoftmaxBlock<TL>(sc + g, lanes, nkPad, blockMax, state + g, state + lanes + g, alphas + g);
            }

            if (laneFma)
            {
                AccumulateValuesLane8(sc, values, vStride, ot, alphas, dv, nkPad);
            }
            else if (lanes == TL.Count)
            {
                AccumulateValues<TL>(sc, values, vStride, ot, TL.Load(alphas), dv, lanes, nkPad);
            }
            else
            {
                AccumulateValuesTwoGroups<TL>(sc, values, vStride, ot, alphas, dv, nkPad);
            }
        }

        if (_splits == 1)
        {
            WriteRows(ot, state, lanes, t0, tokens, h0, heads);
        }
        else
        {
            float* part = _partials + (long)task * _taskLanes * (dv + 2);
            for (int r = 0; r < lanes; r++)
            {
                float* pr = part + (long)r * (dv + 2);
                pr[0] = state[r];
                pr[1] = state[lanes + r];
                for (int c = 0; c < dv; c++)
                {
                    pr[2 + c] = ot[(long)c * lanes + r];
                }
            }
        }
    }

    /// <summary>
    /// Converts (or copies) one block of <see cref="KeyBlock"/> K and V rows of one KV head into the f32 copy of the pass, and
    /// zero-fills the head's padding rows after its last block.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ConvertTask(int task)
    {
        long blocks = (_convertedRows + KeyBlock - 1) / KeyBlock;
        int hk = (int)(task / blocks);
        long j0 = task % blocks * KeyBlock;
        long n = Math.Min(KeyBlock, _convertedRows - j0);
        long ks0 = _k.Strides[0];
        long vs0 = _v.Strides[0];
        long kOffset = hk * _k.Strides[1];
        long vOffset = hk * _v.Strides[1];
        long row0 = hk * (_convertedRows + ScoreKeys) + j0;
        for (long j = 0; j < n; j++)
        {
            long key = _convertedFirst + j0 + j;
            float* kd = _keysF32 + (row0 + j) * _d;
            float* vd = _valuesF32 + (row0 + j) * _dv;
            if (_kHalf)
            {
                Simd.HalfToFloat((ushort*)_k.P + key * ks0 + kOffset, kd, _d);
            }
            else
            {
                Buffer.MemoryCopy((float*)_k.P + key * ks0 + kOffset, kd, _d * sizeof(float), _d * sizeof(float));
            }

            if (_vHalf)
            {
                Simd.HalfToFloat((ushort*)_v.P + key * vs0 + vOffset, vd, _dv);
            }
            else
            {
                Buffer.MemoryCopy((float*)_v.P + key * vs0 + vOffset, vd, _dv * sizeof(float), _dv * sizeof(float));
            }
        }

        if (j0 + n == _convertedRows)
        {
            long pad = row0 + n;
            new Span<float>(_keysF32 + pad * _d, ScoreKeys * _d).Clear();
            new Span<float>(_valuesF32 + pad * _dv, ScoreKeys * _dv).Clear();
        }
    }

    /// <summary>Adds the mask to the scores sc[j][lanes] of keys [jb, jb + nk); lane r holds token r / heads per task.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AddMask(float* sc, int lanes, long t0, int tokens, int h0, int heads, long jb, int nk)
    {
        long ms1 = MaskColumnStride;
        for (int r = 0; r < lanes; r++)
        {
            int ti = r / _headsPerTask;
            int hi = r % _headsPerTask;
            if (ti >= tokens || hi >= heads)
            {
                continue;
            }

            float* m = MaskRow(t0 + ti, h0 + hi) + jb * ms1;
            for (int j = 0; j < nk; j++)
            {
                sc[(long)j * lanes + r] += m[j * ms1];
            }
        }
    }

    /// <summary>
    /// Adds the disentangled bias (see <see cref="Sharplight.Graph.DisentangledAttention"/>) to the scores sc[j][lanes] of keys [jb, jb + nk): lane r
    /// holds token r / heads per task and head r % heads per task; query row t and key row j are their own positions.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AddDisentangled(float* sc, int lanes, long t0, int tokens, int h0, int heads, long jb, int nk)
    {
        int w = _disentangledWidth;
        int range = _disentangledRange;
        long rowStride = (long)_hq * 2 * w;
        float* bias = (float*)_disentangled!.P;
        fixed (int* index = _disentangledIndex)
        {
            for (int r = 0; r < lanes; r++)
            {
                int ti = r / _headsPerTask;
                int hi = r % _headsPerTask;
                if (ti >= tokens || hi >= heads)
                {
                    continue;
                }

                long t = t0 + ti;
                float* c2p = bias + t * rowStride + (h0 + hi) * 2L * w;
                float* p2c = bias + (h0 + hi) * 2L * w + w;
                for (int j = 0; j < nk; j++)
                {
                    long key = jb + j;
                    int column = index[Math.Clamp(t - key, -range, range) + range];
                    sc[(long)j * lanes + r] += c2p[column] + p2c[key * rowStride + column];
                }
            }
        }
    }

    /// <summary>
    /// Adds the learned position bias (<c>position_bias</c>, by the key − query distance clamped to ±R) to the scores sc[j][lanes] of keys
    /// [jb, jb + nk): lane r holds token r / heads per task and head r % heads per task.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void AddPositionBias(float* sc, int lanes, long t0, int tokens, int h0, int heads, long jb, int nk)
    {
        int range = _positionBiasRange;
        int width = 2 * range + 1;
        fixed (float* table = _positionBias)
        {
            for (int r = 0; r < lanes; r++)
            {
                int ti = r / _headsPerTask;
                int hi = r % _headsPerTask;
                if (ti >= tokens || hi >= heads)
                {
                    continue;
                }

                float* bias = table + (h0 + hi) * width + range;
                long first = jb - QueryPosition(t0 + ti);
                for (int j = 0; j < nk; j++)
                {
                    sc[(long)j * lanes + r] += bias[Math.Clamp(first + j, -range, range)];
                }
            }
        }
    }

    /// <summary>
    /// Query row <paramref name="t"/>'s position on the key axis, the origin of its position bias distances (as in the general path; the batched
    /// form: its sequence's first key row plus t mod R, so distances are within the sequence).
    /// </summary>
    private long QueryPosition(long t) => _sequenceRows > 0 ? t / _sequenceRows * _sequenceKeys + t % _sequenceRows
        : _spans is not null ? t : _offsetScalar is not null ? _past + t : t + _s - _t;

    /// <summary>The disentangled bias of query row <paramref name="t"/>, head <paramref name="h"/> and key row <paramref name="j"/>.</summary>
    private float DisentangledBias(long t, int h, long j)
    {
        int column = _disentangledIndex![Math.Clamp(t - j, -_disentangledRange, _disentangledRange) + _disentangledRange];
        long rowStride = (long)_hq * 2 * _disentangledWidth;
        float* bias = (float*)_disentangled!.P;
        return bias[t * rowStride + h * 2L * _disentangledWidth + column] + bias[j * rowStride + h * 2L * _disentangledWidth + _disentangledWidth + column];
    }

    /// <summary>Q rows transposed to [d][lanes] and pre-scaled; unused lanes are zero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void LoadQueries(float* qt, int lanes, long t0, int tokens, int h0, int heads)
    {
        new Span<float>(qt, _d * lanes).Clear();
        for (int r = 0; r < lanes; r++)
        {
            int ti = r / _headsPerTask;
            int hi = r % _headsPerTask;
            if (ti >= tokens || hi >= heads)
            {
                continue;
            }

            float* q = _q.F((t0 + ti) * _hq + h0 + hi);
            for (int i = 0; i < _d; i++)
            {
                qt[(long)i * lanes + r] = q[i] * _scale;
            }
        }
    }

    /// <summary>Converts <paramref name="nk"/> K and V rows of KV head <paramref name="hk"/> to f32 and zero-fills the block.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void LoadKeyValueBlock(float* kb, float* vb, int hk, long jb, int nk)
    {
        long ks0 = _k.Strides[0];
        long ks1 = _k.Strides[1];
        long vs0 = _v.Strides[0];
        long vs1 = _v.Strides[1];
        for (int j = 0; j < nk; j++)
        {
            long ko = (jb + j) * ks0 + hk * ks1;
            long vo = (jb + j) * vs0 + hk * vs1;
            if (_kHalf)
            {
                Simd.HalfToFloat((ushort*)_k.P + ko, kb + (long)j * _d, _d);
            }
            else
            {
                Buffer.MemoryCopy((float*)_k.P + ko, kb + (long)j * _d, _d * sizeof(float), _d * sizeof(float));
            }

            if (_vHalf)
            {
                Simd.HalfToFloat((ushort*)_v.P + vo, vb + (long)j * _dv, _dv);
            }
            else
            {
                Buffer.MemoryCopy((float*)_v.P + vo, vb + (long)j * _dv, _dv * sizeof(float), _dv * sizeof(float));
            }
        }

        if (nk < KeyBlock)
        {
            new Span<float>(kb + (long)nk * _d, (KeyBlock - nk) * _d).Clear();
            new Span<float>(vb + (long)nk * _dv, (KeyBlock - nk) * _dv).Clear();
        }
    }

    /// <summary>
    /// sc[j][lanes] = sum_i qt[i][lanes] * kb[j][i] for the first <paramref name="keys"/> keys of the block (a multiple of
    /// <see cref="ScoreKeys"/>; key rows <paramref name="kStride"/> apart): sixteen keys at a time with 512-bit lanes (32
    /// registers: sixteen independent multiply-add chains hide the FMA latency), else eight. Every lane's largest score goes into
    /// <paramref name="maxes"/> from the registers, so blocks without a bias or range masks need no pass of their own for it.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Scores<TL>(float* qt, float* kb, long kStride, float* sc, float* maxes, int d, int lanes, int keys) where TL : struct, IFloatLanes<TL>
    {
        int j = 0;
        if (TL.Count >= 16)
        {
            for (; j + 2 * ScoreKeys <= keys; j += 2 * ScoreKeys)
            {
                Scores16<TL>(qt, kb + j * kStride, kStride, sc + (long)j * lanes, maxes, d, lanes);
            }
        }

        for (; j < keys; j += ScoreKeys)
        {
            float* k0 = kb + j * kStride;
            float* k1 = k0 + kStride;
            float* k2 = k1 + kStride;
            float* k3 = k2 + kStride;
            float* k4 = k3 + kStride;
            float* k5 = k4 + kStride;
            float* k6 = k5 + kStride;
            float* k7 = k6 + kStride;
            float* q = qt;
            var a0 = TL.Zero;
            var a1 = TL.Zero;
            var a2 = TL.Zero;
            var a3 = TL.Zero;
            var a4 = TL.Zero;
            var a5 = TL.Zero;
            var a6 = TL.Zero;
            var a7 = TL.Zero;
            for (nint i = 0; i < d; i++, q += lanes)
            {
                var qv = TL.Load(q);
                a0 = TL.FmaBroadcast(qv, k0 + i, a0);
                a1 = TL.FmaBroadcast(qv, k1 + i, a1);
                a2 = TL.FmaBroadcast(qv, k2 + i, a2);
                a3 = TL.FmaBroadcast(qv, k3 + i, a3);
                a4 = TL.FmaBroadcast(qv, k4 + i, a4);
                a5 = TL.FmaBroadcast(qv, k5 + i, a5);
                a6 = TL.FmaBroadcast(qv, k6 + i, a6);
                a7 = TL.FmaBroadcast(qv, k7 + i, a7);
            }

            float* s = sc + (long)j * lanes;
            TL.Store(a0, s);
            TL.Store(a1, s + lanes);
            TL.Store(a2, s + 2 * lanes);
            TL.Store(a3, s + 3 * lanes);
            TL.Store(a4, s + 4 * lanes);
            TL.Store(a5, s + 5 * lanes);
            TL.Store(a6, s + 6 * lanes);
            TL.Store(a7, s + 7 * lanes);
            TL.Store(TL.MaxNative(TL.Load(maxes), Max8(a0, a1, a2, a3, a4, a5, a6, a7)), maxes);
        }
    }

    /// <summary>The scores of sixteen keys (rows <paramref name="kStride"/> apart) into sc[0..16][lanes].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Scores16<TL>(float* qt, float* k0, long kStride, float* sc, float* maxes, int d, int lanes) where TL : struct, IFloatLanes<TL>
    {
        // Key rows are addressed from two bumped pointers with loop-invariant offsets (base + index * 4): indexing k0[n * kStride + i]
        // made the JIT recompute every row address per multiply-add, three integer instructions per FMA.
        nint s1 = (nint)kStride;
        nint s2 = 2 * s1;
        nint s3 = 3 * s1;
        nint s4 = 4 * s1;
        nint s5 = 5 * s1;
        nint s6 = 6 * s1;
        nint s7 = 7 * s1;
        float* p0 = k0;
        float* p8 = k0 + 8 * s1;
        var a0 = TL.Zero;
        var a1 = TL.Zero;
        var a2 = TL.Zero;
        var a3 = TL.Zero;
        var a4 = TL.Zero;
        var a5 = TL.Zero;
        var a6 = TL.Zero;
        var a7 = TL.Zero;
        var a8 = TL.Zero;
        var a9 = TL.Zero;
        var a10 = TL.Zero;
        var a11 = TL.Zero;
        var a12 = TL.Zero;
        var a13 = TL.Zero;
        var a14 = TL.Zero;
        var a15 = TL.Zero;
        float* q = qt;
        float* qEnd = qt + (nint)d * lanes;
        for (; q < qEnd; q += lanes, p0++, p8++)
        {
            var qv = TL.Load(q);
            a0 = TL.FmaBroadcast(qv, p0, a0);
            a1 = TL.FmaBroadcast(qv, p0 + s1, a1);
            a2 = TL.FmaBroadcast(qv, p0 + s2, a2);
            a3 = TL.FmaBroadcast(qv, p0 + s3, a3);
            a4 = TL.FmaBroadcast(qv, p0 + s4, a4);
            a5 = TL.FmaBroadcast(qv, p0 + s5, a5);
            a6 = TL.FmaBroadcast(qv, p0 + s6, a6);
            a7 = TL.FmaBroadcast(qv, p0 + s7, a7);
            a8 = TL.FmaBroadcast(qv, p8, a8);
            a9 = TL.FmaBroadcast(qv, p8 + s1, a9);
            a10 = TL.FmaBroadcast(qv, p8 + s2, a10);
            a11 = TL.FmaBroadcast(qv, p8 + s3, a11);
            a12 = TL.FmaBroadcast(qv, p8 + s4, a12);
            a13 = TL.FmaBroadcast(qv, p8 + s5, a13);
            a14 = TL.FmaBroadcast(qv, p8 + s6, a14);
            a15 = TL.FmaBroadcast(qv, p8 + s7, a15);
        }

        TL.Store(a0, sc);
        TL.Store(a1, sc + lanes);
        TL.Store(a2, sc + 2 * lanes);
        TL.Store(a3, sc + 3 * lanes);
        TL.Store(a4, sc + 4 * lanes);
        TL.Store(a5, sc + 5 * lanes);
        TL.Store(a6, sc + 6 * lanes);
        TL.Store(a7, sc + 7 * lanes);
        TL.Store(a8, sc + 8 * lanes);
        TL.Store(a9, sc + 9 * lanes);
        TL.Store(a10, sc + 10 * lanes);
        TL.Store(a11, sc + 11 * lanes);
        TL.Store(a12, sc + 12 * lanes);
        TL.Store(a13, sc + 13 * lanes);
        TL.Store(a14, sc + 14 * lanes);
        TL.Store(a15, sc + 15 * lanes);
        var max = TL.MaxNative(Max8(a0, a1, a2, a3, a4, a5, a6, a7), Max8(a8, a9, a10, a11, a12, a13, a14, a15));
        TL.Store(TL.MaxNative(TL.Load(maxes), max), maxes);
    }

    /// <summary>
    /// <see cref="Scores{TL}"/> for two lane groups (sc[j][2 * lanes], qt[i][2 * lanes]): eight keys at a time, each key value broadcast once
    /// for both groups' multiply-adds.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScoresTwoGroups<TL>(float* qt, float* kb, long kStride, float* sc, float* maxes, int d, int keys) where TL : struct, IFloatLanes<TL>
    {
        int lanes = 2 * TL.Count;
        nint s1 = (nint)kStride;
        nint s2 = 2 * s1;
        nint s3 = 3 * s1;
        nint s4 = 4 * s1;
        nint s5 = 5 * s1;
        nint s6 = 6 * s1;
        nint s7 = 7 * s1;
        float* qEnd = qt + (nint)d * lanes;
        for (int j = 0; j < keys; j += ScoreKeys)
        {
            float* p = kb + j * kStride;
            var a0 = TL.Zero;
            var a1 = TL.Zero;
            var a2 = TL.Zero;
            var a3 = TL.Zero;
            var a4 = TL.Zero;
            var a5 = TL.Zero;
            var a6 = TL.Zero;
            var a7 = TL.Zero;
            var b0 = TL.Zero;
            var b1 = TL.Zero;
            var b2 = TL.Zero;
            var b3 = TL.Zero;
            var b4 = TL.Zero;
            var b5 = TL.Zero;
            var b6 = TL.Zero;
            var b7 = TL.Zero;
            for (float* q = qt; q < qEnd; q += lanes, p++)
            {
                var qa = TL.Load(q);
                var qb = TL.Load(q + TL.Count);
                var k0 = TL.Broadcast(*p);
                a0 = TL.Fma(qa, k0, a0);
                b0 = TL.Fma(qb, k0, b0);
                var k1 = TL.Broadcast(*(p + s1));
                a1 = TL.Fma(qa, k1, a1);
                b1 = TL.Fma(qb, k1, b1);
                var k2 = TL.Broadcast(*(p + s2));
                a2 = TL.Fma(qa, k2, a2);
                b2 = TL.Fma(qb, k2, b2);
                var k3 = TL.Broadcast(*(p + s3));
                a3 = TL.Fma(qa, k3, a3);
                b3 = TL.Fma(qb, k3, b3);
                var k4 = TL.Broadcast(*(p + s4));
                a4 = TL.Fma(qa, k4, a4);
                b4 = TL.Fma(qb, k4, b4);
                var k5 = TL.Broadcast(*(p + s5));
                a5 = TL.Fma(qa, k5, a5);
                b5 = TL.Fma(qb, k5, b5);
                var k6 = TL.Broadcast(*(p + s6));
                a6 = TL.Fma(qa, k6, a6);
                b6 = TL.Fma(qb, k6, b6);
                var k7 = TL.Broadcast(*(p + s7));
                a7 = TL.Fma(qa, k7, a7);
                b7 = TL.Fma(qb, k7, b7);
            }

            float* s = sc + (long)j * lanes;
            TL.Store(a0, s);
            TL.Store(b0, s + TL.Count);
            TL.Store(a1, s + 1 * lanes);
            TL.Store(b1, s + 1 * lanes + TL.Count);
            TL.Store(a2, s + 2 * lanes);
            TL.Store(b2, s + 2 * lanes + TL.Count);
            TL.Store(a3, s + 3 * lanes);
            TL.Store(b3, s + 3 * lanes + TL.Count);
            TL.Store(a4, s + 4 * lanes);
            TL.Store(b4, s + 4 * lanes + TL.Count);
            TL.Store(a5, s + 5 * lanes);
            TL.Store(b5, s + 5 * lanes + TL.Count);
            TL.Store(a6, s + 6 * lanes);
            TL.Store(b6, s + 6 * lanes + TL.Count);
            TL.Store(a7, s + 7 * lanes);
            TL.Store(b7, s + 7 * lanes + TL.Count);
            TL.Store(TL.MaxNative(TL.Load(maxes), Max8(a0, a1, a2, a3, a4, a5, a6, a7)), maxes);
            TL.Store(TL.MaxNative(TL.Load(maxes + TL.Count), Max8(b0, b1, b2, b3, b4, b5, b6, b7)), maxes + TL.Count);
        }
    }

    /// <summary>The lane-wise maximum of eight vectors.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static TL Max8<TL>(TL a0, TL a1, TL a2, TL a3, TL a4, TL a5, TL a6, TL a7) where TL : struct, IFloatLanes<TL> =>
        TL.MaxNative(
            TL.MaxNative(TL.MaxNative(a0, a1), TL.MaxNative(a2, a3)),
            TL.MaxNative(TL.MaxNative(a4, a5), TL.MaxNative(a6, a7)));

    /// <summary>
    /// Turns the scores sc[j * <paramref name="stride"/>] of one lane group's block into probabilities relative to the group's running maximum
    /// (<paramref name="m"/>, updated with <paramref name="blockMax"/>) and adds them to its running sum (<paramref name="l"/>, rescaled by
    /// the <paramref name="alpha"/> written for the output accumulators).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SoftmaxBlock<TL>(float* sc, int stride, int keys, TL blockMax, float* m, float* l, float* alpha) where TL : struct, IFloatLanes<TL>
    {
        var mOld = TL.Load(m);
        var mNew = TL.MaxNative(mOld, blockMax);
        var mSafe = TL.ZeroIfNegativeInfinity(mNew);

        // Both arguments are <= 0 (or -inf for keys outside a lane's range / lanes without keys yet), so the cheaper exp serves.
        var scale = TL.ExpNonPositive(TL.Subtract(mOld, mSafe));
        var sum = TL.Zero;
        for (int j = 0; j < keys; j++, sc += stride)
        {
            var pv = TL.ExpNonPositive(TL.Subtract(TL.Load(sc), mSafe));
            TL.Store(pv, sc);
            sum = TL.Add(sum, pv);
        }

        TL.Store(TL.Fma(TL.Load(l), scale, sum), l);
        TL.Store(mNew, m);
        TL.Store(scale, alpha);
    }

    /// <summary>
    /// ot[c][lanes] = alpha * ot[c][lanes] + sum_j p[j][lanes] * vb[j][c] over the first <paramref name="keys"/> keys (value rows
    /// <paramref name="vStride"/> apart): sixteen value columns at a time with 512-bit lanes, else eight.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateValues<TL>(float* p, float* vb, long vStride, float* ot, TL alpha, int dv, int lanes, int keys) where TL : struct, IFloatLanes<TL>
    {
        int c = 0;
        if (TL.Count >= 16)
        {
            for (; c + 2 * ValueColumns <= dv; c += 2 * ValueColumns)
            {
                AccumulateValues16<TL>(p, vb + c, vStride, ot + (long)c * lanes, alpha, lanes, keys);
            }
        }

        for (; c < dv; c += ValueColumns)
        {
            float* o = ot + (long)c * lanes;
            var o0 = TL.Multiply(TL.Load(o), alpha);
            var o1 = TL.Multiply(TL.Load(o + lanes), alpha);
            var o2 = TL.Multiply(TL.Load(o + 2 * lanes), alpha);
            var o3 = TL.Multiply(TL.Load(o + 3 * lanes), alpha);
            var o4 = TL.Multiply(TL.Load(o + 4 * lanes), alpha);
            var o5 = TL.Multiply(TL.Load(o + 5 * lanes), alpha);
            var o6 = TL.Multiply(TL.Load(o + 6 * lanes), alpha);
            var o7 = TL.Multiply(TL.Load(o + 7 * lanes), alpha);
            float* v = vb + c;
            float* pj = p;
            for (int j = 0; j < keys; j++, v += vStride, pj += lanes)
            {
                var pv = TL.Load(pj);
                o0 = TL.FmaBroadcast(pv, v, o0);
                o1 = TL.FmaBroadcast(pv, v + 1, o1);
                o2 = TL.FmaBroadcast(pv, v + 2, o2);
                o3 = TL.FmaBroadcast(pv, v + 3, o3);
                o4 = TL.FmaBroadcast(pv, v + 4, o4);
                o5 = TL.FmaBroadcast(pv, v + 5, o5);
                o6 = TL.FmaBroadcast(pv, v + 6, o6);
                o7 = TL.FmaBroadcast(pv, v + 7, o7);
            }

            TL.Store(o0, o);
            TL.Store(o1, o + lanes);
            TL.Store(o2, o + 2 * lanes);
            TL.Store(o3, o + 3 * lanes);
            TL.Store(o4, o + 4 * lanes);
            TL.Store(o5, o + 5 * lanes);
            TL.Store(o6, o + 6 * lanes);
            TL.Store(o7, o + 7 * lanes);
        }
    }

    /// <summary>Sixteen value columns of <see cref="AccumulateValues{TL}"/>: o[0..16][lanes] with v pointing at the first column.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateValues16<TL>(float* p, float* v, long vStride, float* o, TL alpha, int lanes, int keys) where TL : struct, IFloatLanes<TL>
    {
        var o0 = TL.Multiply(TL.Load(o), alpha);
        var o1 = TL.Multiply(TL.Load(o + lanes), alpha);
        var o2 = TL.Multiply(TL.Load(o + 2 * lanes), alpha);
        var o3 = TL.Multiply(TL.Load(o + 3 * lanes), alpha);
        var o4 = TL.Multiply(TL.Load(o + 4 * lanes), alpha);
        var o5 = TL.Multiply(TL.Load(o + 5 * lanes), alpha);
        var o6 = TL.Multiply(TL.Load(o + 6 * lanes), alpha);
        var o7 = TL.Multiply(TL.Load(o + 7 * lanes), alpha);
        var o8 = TL.Multiply(TL.Load(o + 8 * lanes), alpha);
        var o9 = TL.Multiply(TL.Load(o + 9 * lanes), alpha);
        var o10 = TL.Multiply(TL.Load(o + 10 * lanes), alpha);
        var o11 = TL.Multiply(TL.Load(o + 11 * lanes), alpha);
        var o12 = TL.Multiply(TL.Load(o + 12 * lanes), alpha);
        var o13 = TL.Multiply(TL.Load(o + 13 * lanes), alpha);
        var o14 = TL.Multiply(TL.Load(o + 14 * lanes), alpha);
        var o15 = TL.Multiply(TL.Load(o + 15 * lanes), alpha);
        float* pj = p;
        for (int j = 0; j < keys; j++, v += vStride, pj += lanes)
        {
            var pv = TL.Load(pj);
            o0 = TL.FmaBroadcast(pv, v, o0);
            o1 = TL.FmaBroadcast(pv, v + 1, o1);
            o2 = TL.FmaBroadcast(pv, v + 2, o2);
            o3 = TL.FmaBroadcast(pv, v + 3, o3);
            o4 = TL.FmaBroadcast(pv, v + 4, o4);
            o5 = TL.FmaBroadcast(pv, v + 5, o5);
            o6 = TL.FmaBroadcast(pv, v + 6, o6);
            o7 = TL.FmaBroadcast(pv, v + 7, o7);
            o8 = TL.FmaBroadcast(pv, v + 8, o8);
            o9 = TL.FmaBroadcast(pv, v + 9, o9);
            o10 = TL.FmaBroadcast(pv, v + 10, o10);
            o11 = TL.FmaBroadcast(pv, v + 11, o11);
            o12 = TL.FmaBroadcast(pv, v + 12, o12);
            o13 = TL.FmaBroadcast(pv, v + 13, o13);
            o14 = TL.FmaBroadcast(pv, v + 14, o14);
            o15 = TL.FmaBroadcast(pv, v + 15, o15);
        }

        TL.Store(o0, o);
        TL.Store(o1, o + lanes);
        TL.Store(o2, o + 2 * lanes);
        TL.Store(o3, o + 3 * lanes);
        TL.Store(o4, o + 4 * lanes);
        TL.Store(o5, o + 5 * lanes);
        TL.Store(o6, o + 6 * lanes);
        TL.Store(o7, o + 7 * lanes);
        TL.Store(o8, o + 8 * lanes);
        TL.Store(o9, o + 9 * lanes);
        TL.Store(o10, o + 10 * lanes);
        TL.Store(o11, o + 11 * lanes);
        TL.Store(o12, o + 12 * lanes);
        TL.Store(o13, o + 13 * lanes);
        TL.Store(o14, o + 14 * lanes);
        TL.Store(o15, o + 15 * lanes);
    }

    /// <summary><see cref="AccumulateValues{TL}"/> for two lane groups: eight value columns at a time, each value broadcast once for both groups.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateValuesTwoGroups<TL>(float* p, float* vb, long vStride, float* ot, float* alphas, int dv, int keys) where TL : struct, IFloatLanes<TL>
    {
        int lanes = 2 * TL.Count;
        var alphaA = TL.Load(alphas);
        var alphaB = TL.Load(alphas + TL.Count);
        for (int c = 0; c < dv; c += ValueColumns)
        {
            float* o = ot + (long)c * lanes;
            var a0 = TL.Multiply(TL.Load(o), alphaA);
            var b0 = TL.Multiply(TL.Load(o + TL.Count), alphaB);
            var a1 = TL.Multiply(TL.Load(o + 1 * lanes), alphaA);
            var b1 = TL.Multiply(TL.Load(o + 1 * lanes + TL.Count), alphaB);
            var a2 = TL.Multiply(TL.Load(o + 2 * lanes), alphaA);
            var b2 = TL.Multiply(TL.Load(o + 2 * lanes + TL.Count), alphaB);
            var a3 = TL.Multiply(TL.Load(o + 3 * lanes), alphaA);
            var b3 = TL.Multiply(TL.Load(o + 3 * lanes + TL.Count), alphaB);
            var a4 = TL.Multiply(TL.Load(o + 4 * lanes), alphaA);
            var b4 = TL.Multiply(TL.Load(o + 4 * lanes + TL.Count), alphaB);
            var a5 = TL.Multiply(TL.Load(o + 5 * lanes), alphaA);
            var b5 = TL.Multiply(TL.Load(o + 5 * lanes + TL.Count), alphaB);
            var a6 = TL.Multiply(TL.Load(o + 6 * lanes), alphaA);
            var b6 = TL.Multiply(TL.Load(o + 6 * lanes + TL.Count), alphaB);
            var a7 = TL.Multiply(TL.Load(o + 7 * lanes), alphaA);
            var b7 = TL.Multiply(TL.Load(o + 7 * lanes + TL.Count), alphaB);
            float* v = vb + c;
            float* pj = p;
            for (int j = 0; j < keys; j++, v += vStride, pj += lanes)
            {
                var pa = TL.Load(pj);
                var pb = TL.Load(pj + TL.Count);
                var v0 = TL.Broadcast(v[0]);
                a0 = TL.Fma(pa, v0, a0);
                b0 = TL.Fma(pb, v0, b0);
                var v1 = TL.Broadcast(v[1]);
                a1 = TL.Fma(pa, v1, a1);
                b1 = TL.Fma(pb, v1, b1);
                var v2 = TL.Broadcast(v[2]);
                a2 = TL.Fma(pa, v2, a2);
                b2 = TL.Fma(pb, v2, b2);
                var v3 = TL.Broadcast(v[3]);
                a3 = TL.Fma(pa, v3, a3);
                b3 = TL.Fma(pb, v3, b3);
                var v4 = TL.Broadcast(v[4]);
                a4 = TL.Fma(pa, v4, a4);
                b4 = TL.Fma(pb, v4, b4);
                var v5 = TL.Broadcast(v[5]);
                a5 = TL.Fma(pa, v5, a5);
                b5 = TL.Fma(pb, v5, b5);
                var v6 = TL.Broadcast(v[6]);
                a6 = TL.Fma(pa, v6, a6);
                b6 = TL.Fma(pb, v6, b6);
                var v7 = TL.Broadcast(v[7]);
                a7 = TL.Fma(pa, v7, a7);
                b7 = TL.Fma(pb, v7, b7);
            }

            TL.Store(a0, o);
            TL.Store(b0, o + TL.Count);
            TL.Store(a1, o + 1 * lanes);
            TL.Store(b1, o + 1 * lanes + TL.Count);
            TL.Store(a2, o + 2 * lanes);
            TL.Store(b2, o + 2 * lanes + TL.Count);
            TL.Store(a3, o + 3 * lanes);
            TL.Store(b3, o + 3 * lanes + TL.Count);
            TL.Store(a4, o + 4 * lanes);
            TL.Store(b4, o + 4 * lanes + TL.Count);
            TL.Store(a5, o + 5 * lanes);
            TL.Store(b5, o + 5 * lanes + TL.Count);
            TL.Store(a6, o + 6 * lanes);
            TL.Store(b6, o + 6 * lanes + TL.Count);
            TL.Store(a7, o + 7 * lanes);
            TL.Store(b7, o + 7 * lanes + TL.Count);
        }
    }

    /// <summary>Normalizes the lanes' accumulators and writes them to their output rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void WriteRows(float* ot, float* state, int lanes, long t0, int tokens, int h0, int heads)
    {
        for (int r = 0; r < lanes; r++)
        {
            int ti = r / _headsPerTask;
            int hi = r % _headsPerTask;
            if (ti >= tokens || hi >= heads)
            {
                continue;
            }

            float l = state[lanes + r];
            float inv = l > 0f ? 1f / l : 0f;
            float* o = (float*)_y.P + ((t0 + ti) * _hq + h0 + hi) * _dv;
            for (int c = 0; c < _dv; c++)
            {
                o[c] = ot[(long)c * lanes + r] * inv;
            }
        }
    }

    /// <summary>Combines the key splits of every task: rescales each split's sum to the common maximum.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void MergeSplits(long baseTasks, int lanes)
    {
        for (long bt = 0; bt < baseTasks; bt++)
        {
            MergeSplit(bt, lanes);
        }
    }

    /// <summary>Merges the split partials of base task <paramref name="bt"/> (one KV head, head block and token block) into the output.</summary>
    private void MergeSplit(long bt, int lanes)
    {
        int dv = _dv;
        float* acc = stackalloc float[dv];
        int tokenBlock = (int)(bt % _tokenBlocks);
        long rest = bt / _tokenBlocks;
        int headBlock = (int)(rest % _headBlocks);
        int hk = (int)(rest / _headBlocks);
        int group = _hq / _hkv;
        int h0 = hk * group + headBlock * _headsPerTask;
        int heads = Math.Min(_headsPerTask, group - headBlock * _headsPerTask);
        long t0 = (long)tokenBlock * _tokensPerTask;
        int tokens = (int)Math.Min(_tokensPerTask, _t - t0);
        for (int r = 0; r < lanes; r++)
        {
            int ti = r / _headsPerTask;
            int hi = r % _headsPerTask;
            if (ti >= tokens || hi >= heads)
            {
                continue;
            }

            float max = float.NegativeInfinity;
            for (int s = 0; s < _splits; s++)
            {
                max = MathF.Max(max, _partials[((bt * _splits + s) * lanes + r) * (dv + 2)]);
            }

            new Span<float>(acc, dv).Clear();
            float total = 0f;
            if (max != float.NegativeInfinity)
            {
                for (int s = 0; s < _splits; s++)
                {
                    float* pr = _partials + ((bt * _splits + s) * lanes + r) * (dv + 2);
                    float w = VectorExp.Exp(pr[0] - max);
                    total += w * pr[1];
                    Simd.Axpy(acc, pr + 2, w, dv);
                }
            }

            float* o = (float*)_y.P + ((t0 + ti) * _hq + h0 + hi) * dv;
            Simd.Scale(acc, o, total > 0f ? 1f / total : 0f, dv);
        }
    }
}
