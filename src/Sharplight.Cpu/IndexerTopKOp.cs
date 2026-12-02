using System.Runtime.CompilerServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu;

/// <summary>
/// Lightning-indexer key selection (<c>IndexerTopK</c>, see <see cref="StandardOps.IndexerTopK"/>): per query row (and per selection head with
/// <c>per_head</c>), scores aligned groups of <c>group</c> visible key positions and lists the positions of the k / group best groups (above the
/// threshold ascending, then the ties at it ascending; −1 for positions the row cannot see and unused entries), then the optional tail.
/// </summary>
internal sealed unsafe class IndexerTopKOp : CpuOp
{
    private readonly TRef _q;
    private readonly TRef _keys;
    private readonly TRef? _weights;     // [T, H] head weights (null: per-head selection)
    private readonly TRef? _poolGate;    // pooled groups: [G, D] gate offset per member
    private readonly TRef? _poolNorm;    // pooled or mean groups with a norm: the norm weight [D]
    private readonly double[]? _poolInvFreq; // pooled or mean groups with rotated keys: base^(-2i/R) per rotated pair
    private readonly TRef? _positions;   // M-RoPE pooled keys: the position cache f32 [ctx, 1, 4] (positions of each key cache row)
    private readonly int[]? _poolAxes;    // M-RoPE pooled keys: the position axis of each rotated pair
    private readonly TRef _y;
    private readonly IndexerSelection _selection;
    private readonly int _heads;
    private readonly int _dims;
    private readonly int _width;          // output entries per selection row
    private readonly int _selectionHeads; // rows of selections per query row
    private readonly bool _keysHalf;
    private readonly string _offsetScalar;
    private readonly TRef? _rows;        // multi-sequence: [T, 4] (slot, position, ...) per query row
    private readonly long _slotContext;  // multi-sequence: cache rows per slot
    private readonly KvPages? _pages;    // paged multi-sequence cache
    private readonly long _compression;  // positions per key cache row (compressed cache: a row at position p sees entries [0, (p + 1) / r))
    private readonly TRef? _candidates;  // candidate groups: [T, M] positions of picked groups of CandidateGroup positions
    private readonly Action<int> _body;
    private long _past;
    private long _per;
    private long _tasks;
    [ThreadStatic] private static float[]? s_scores;
    [ThreadStatic] private static float[]? s_sorted;
    [ThreadStatic] private static float[]? s_pooled;
    [ThreadStatic] private static long[]? s_positions;

    public override string Name => "IndexerTopK";

    public IndexerTopKOp(TRef q, TRef keys, TRef? weights, TRef? poolGate, TRef? poolNorm, TRef y, IndexerSelection selection, string offsetScalar, TRef? rows = null,
        int slots = 1, KvPages? pages = null, long compression = 1, TRef? candidates = null, TRef? positions = null)
    {
        _positions = positions;
        if (selection.PoolRopePositions)
        {
            if (positions is null || positions.Type != DataType.F32 || positions.Dims[0] != keys.Dims[0]
                || positions.Dims[^1] != IndexerSelection.PositionAxes)
            {
                throw new ArgumentException("IndexerTopK: pool_rope_sections needs an f32 position cache [ctx, 1, 4] with the key cache's rows.");
            }

            _poolAxes = [.. Enumerable.Range(0, selection.PoolRopeDims / 2).Select(selection.PoolRopeAxisOf)];
        }

        _compression = Math.Max(1, compression);
        _candidates = candidates;
        _q = q;
        _keys = keys;
        _weights = weights;
        _poolGate = poolGate;
        _poolNorm = poolNorm;
        if (selection.CompleteGroups && selection.PoolRopeDims > 0)
        {
            _poolInvFreq = new double[selection.PoolRopeDims / 2];
            for (int i = 0; i < _poolInvFreq.Length; i++)
            {
                _poolInvFreq[i] = Math.Pow(selection.PoolRopeBase, -2.0 * i / selection.PoolRopeDims);
            }
        }
        _y = y;
        _selection = selection;
        _heads = (int)q.Dims[1];
        _dims = (int)q.Dims[2];
        _selectionHeads = selection.PerHead ? _heads : 1;
        _width = selection.Width;
        _keysHalf = keys.Type == DataType.F16;
        _offsetScalar = offsetScalar;
        _rows = rows;
        _slotContext = keys.Dims[0] / Math.Max(1, slots);
        _pages = pages;
        int rowValues = selection.RowValues(_dims);
        if (keys.Dims[1] != 1 || keys.Dims[2] != rowValues)
        {
            throw new ArgumentException($"IndexerTopK: key cache rows [{keys.Dims[1]}, {keys.Dims[2]}] do not match one row of {rowValues} values.");
        }

        _body = Body;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public override void Run(RunParameters p)
    {
        long t = _q.Dim(0, p);
        if (t == 0)
        {
            return;
        }

        if (_rows is null)
        {
            if (!p.Scalars.TryGetValue(_offsetScalar, out _past))
            {
                throw new InvalidOperationException($"Runtime scalar '{_offsetScalar}' was not provided.");
            }

            if (_past < 0 || (_past + t) / _compression > _keys.Dims[0])
            {
                throw new InvalidOperationException($"Indexer key cache overflow: n_past {_past} + T {t} > context {_keys.Dims[0]}.");
            }
        }
        else
        {
            int* rw = (int*)_rows.P;
            long slots = _keys.Dims[0] / _slotContext;
            for (long row = 0; row < t; row++)
            {
                if (_pages is not null)
                {
                    for (long entry = Visible(rw[row * 4 + 1]) - 1; entry >= 0; entry -= Math.Max(1, _pages.BlockSize / _compression))
                    {
                        _pages.Check(rw[row * 4], entry, _keys.Dims[0]);
                    }
                }
                else if ((uint)rw[row * 4] >= slots || Visible(rw[row * 4 + 1]) > _slotContext)
                {
                    throw new InvalidOperationException($"Sequence row {row}: slot {rw[row * 4]} / position {rw[row * 4 + 1]} out of range.");
                }
            }
        }

        _tasks = t * _selectionHeads;
        int chunks = (int)Math.Min(_tasks, CpuParallel.Threads * 4L);
        _per = (_tasks + chunks - 1) / chunks;
        CpuParallel.For(chunks, _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int c)
    {
        long first = c * _per;
        long end = Math.Min(_tasks, first + _per);
        for (long task = first; task < end; task++)
        {
            SelectRow(task / _selectionHeads, (int)(task % _selectionHeads));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void SelectRow(long t, int head)
    {
        long visible;
        long rowBase = 0;
        int slot = -1;
        if (_rows is not null)
        {
            int* rw = (int*)_rows.P + t * 4;
            visible = Visible(rw[1]);
            rowBase = rw[0] * _slotContext;
            slot = _pages is null ? -1 : rw[0];
        }
        else
        {
            visible = Visible(_past + t);
        }

        int group = _selection.Group;
        int budget = _selection.Budget / group;
        // Complete groups (pooled, mean) or every group with a visible position; with own_group only the complete groups before the row's own.
        long candidates = _selection.OwnGroup ? (visible - 1) / group : _selection.CompleteGroups ? visible / group : (visible + group - 1) / group;
        int* y = (int*)_y.P + (t * _selectionHeads + head) * _width;
        new Span<int>(y, _width).Fill(-1);
        if (_candidates is not null)
        {
            SelectCandidates(t, y, visible, rowBase, slot);
            return;
        }

        if (_selection.Tail)
        {
            for (int i = 0; i < _width - _selection.Budget && candidates * group + i < visible; i++)
            {
                y[_selection.Budget + i] = (int)(candidates * group + i);
            }
        }

        if (candidates <= budget)
        {
            for (long g = 0; g < candidates; g++)
            {
                Expand(y, (int)g, (int)g, visible);
            }

            return;
        }

        var scores = s_scores;
        if (scores is null || scores.Length < candidates)
        {
            s_scores = scores = new float[Math.Max(candidates, 1024)];
            s_sorted = new float[scores.Length];
        }

        for (long g = 0; g < candidates; g++)
        {
            scores[g] = GroupScore(t, head, g, visible, rowBase, slot);
        }

        // The latest groups (the query's own and the ones before it) and the sink positions are always picked.
        long last = (visible - 1) / group;
        for (long g = Math.Max(0, last - _selection.Local + 1); g <= last && g < candidates; g++)
        {
            scores[g] = float.PositiveInfinity;
        }

        for (long g = 0; g < Math.Min(_selection.Sink, candidates); g++)
        {
            scores[g] = float.PositiveInfinity;
        }

        // The budget-th best score; groups above it come first, then the ties at it, both in ascending order.
        var sorted = s_sorted!;
        scores.AsSpan(0, (int)candidates).CopyTo(sorted);
        var span = sorted.AsSpan(0, (int)candidates);
        span.Sort();
        float threshold = span[(int)candidates - budget];
        int above = 0;
        for (long g = 0; g < candidates; g++)
        {
            if (scores[g] > threshold)
            {
                above++;
            }
        }

        int slotAbove = 0;
        int slotEqual = above;
        for (long g = 0; g < candidates && (slotAbove < above || slotEqual < budget); g++)
        {
            if (scores[g] > threshold)
            {
                Expand(y, slotAbove++, (int)g, visible);
            }
            else if (scores[g] == threshold && slotEqual < budget)
            {
                Expand(y, slotEqual++, (int)g, visible);
            }
        }
    }

    // Plain selection among the visible positions of the groups the candidates row lists and the always picked sink and latest positions
    // (ascending; ties to lower positions).
    private void SelectCandidates(long t, int* y, long visible, long rowBase, int slot)
    {
        int size = _selection.CandidateGroup;
        long width = _candidates!.Dims[1];
        int* row = (int*)_candidates.P + t * _candidates.Strides[0];
        var groups = new SortedSet<long>();
        for (long i = 0; i < width; i += size)
        {
            if (row[i * _candidates.Strides[1]] is int first and >= 0)
            {
                groups.Add(first / size);
            }
        }

        long sink = Math.Min(_selection.Sink, visible);
        long local = Math.Max(sink, visible - _selection.Local);   // positions [local, visible) are the latest ones
        long most = groups.Count * (long)size + sink + (visible - local);
        var positions = s_positions;
        if (positions is null || positions.Length < most || s_scores is null || s_scores.Length < most)
        {
            s_positions = positions = new long[Math.Max(most, 1024)];
            s_scores = new float[positions.Length];
            s_sorted = new float[positions.Length];
        }

        // Ascending: the sink positions, the listed groups' positions between them and the latest ones, then the latest positions.
        int count = 0;
        for (long j = 0; j < sink; j++)
        {
            positions[count++] = j;
        }

        foreach (long g in groups)
        {
            for (long j = Math.Max(sink, g * size); j < Math.Min(local, (g + 1) * size); j++)
            {
                positions[count++] = j;
            }
        }

        for (long j = local; j < visible; j++)
        {
            positions[count++] = j;
        }

        int budget = _selection.Budget;
        if (count <= budget)
        {
            for (int i = 0; i < count; i++)
            {
                y[i] = (int)positions[i];
            }

            return;
        }

        var scores = s_scores!;
        for (int i = 0; i < count; i++)
        {
            scores[i] = positions[i] < sink || positions[i] >= local ? float.PositiveInfinity : KeyScore(t, 0, KeyRow(positions[i], rowBase, slot));
        }

        var sorted = s_sorted!;
        scores.AsSpan(0, count).CopyTo(sorted);
        sorted.AsSpan(0, count).Sort();
        float threshold = sorted[count - budget];
        int above = 0;
        for (int i = 0; i < count; i++)
        {
            if (scores[i] > threshold)
            {
                above++;
            }
        }

        int slotAbove = 0;
        int slotEqual = above;
        for (int i = 0; i < count && (slotAbove < above || slotEqual < budget); i++)
        {
            if (scores[i] > threshold)
            {
                y[slotAbove++] = (int)positions[i];
            }
            else if (scores[i] == threshold && slotEqual < budget)
            {
                y[slotEqual++] = (int)positions[i];
            }
        }
    }

    // Lists the visible positions of group g in entries [index · G, (index + 1) · G) of the selection row.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Expand(int* y, int index, int g, long visible)
    {
        int group = _selection.Group;
        for (int i = 0; i < group; i++)
        {
            long position = (long)g * group + i;
            y[index * group + i] = position < visible ? (int)position : -1;
        }
    }

    // Score of group g: its pooled key's score, or the largest score of its visible positions.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private float GroupScore(long t, int head, long g, long visible, long rowBase, int slot)
    {
        int group = _selection.Group;
        if (_selection.Pooled)
        {
            return KeyScore(t, head, PooledKey(g, rowBase, slot));
        }

        if (_selection.Mean)
        {
            return KeyScore(t, head, MeanKey(g, rowBase, slot));
        }

        float best = float.NegativeInfinity;
        long end = Math.Min(visible, (g + 1) * group);
        for (long j = g * group; j < end; j++)
        {
            float score = KeyScore(t, head, KeyRow(j, rowBase, slot));
            if (score > best)
            {
                best = score;
            }
        }

        return best;
    }

    // Σ_h w[t, h] · relu(q[t, h] · key), or q[t, head] · key with per-head selection; key is a cache row (f32 or f16) or a pooled f32 key.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private float KeyScore(long t, int head, KeyRef key)
    {
        if (_weights is null)
        {
            return Dot(_q.F(t * _heads + head), key);
        }

        float* w = (float*)_weights.P + t * _weights.Strides[0];
        long weightStride = _weights.Strides[1];
        float score = 0f;
        for (int h = 0; h < _heads; h++)
        {
            float dot = Dot(_q.F(t * _heads + h), key);   // F indexes the rows of the last axis
            if (dot > 0f)
            {
                score += w[h * weightStride] * dot;
            }
        }

        return score;
    }

    private float Dot(float* q, KeyRef key)
        => key.Pooled is not null ? Simd.Dot(q, key.Pooled, _dims)
            : _keysHalf ? Simd.DotHalf(q, (ushort*)_keys.P + key.Row * _keys.Strides[0], _dims)
            : Simd.Dot(q, (float*)_keys.P + key.Row * _keys.Strides[0], _dims);

    private KeyRef KeyRow(long position, long rowBase, int slot) => new(slot >= 0 ? _pages!.Row(slot, position) : rowBase + position, null);

    // The pooled key of group g: per channel d, Σ_i softmax_i(gate[i, d] + positionGate[i, d]) · key[i, d] over the group's G members.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private KeyRef PooledKey(long g, long rowBase, int slot)
    {
        int group = _selection.Group;
        var pooled = s_pooled;
        if (pooled is null || pooled.Length < _dims)
        {
            s_pooled = pooled = GC.AllocateUninitializedArray<float>(_dims, pinned: true);   // pinned: its address is handed out
        }

        var max = new Span<float>((float*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref pooled[0]), _dims);
        float* sum = stackalloc float[_dims];
        float* acc = stackalloc float[_dims];
        max.Fill(float.NegativeInfinity);
        new Span<float>(sum, _dims).Clear();
        new Span<float>(acc, _dims).Clear();
        float* offsets = (float*)_poolGate!.P;
        for (int i = 0; i < group; i++)
        {
            long row = slot >= 0 ? _pages!.Row(slot, g * group + i) : rowBase + g * group + i;
            for (int d = 0; d < _dims; d++)
            {
                float key = CacheValue(row, d);
                float logit = CacheValue(row, _dims + d) + offsets[i * _poolGate.Strides[0] + d];
                if (logit > max[d])
                {
                    float rescale = VectorExp.Exp(max[d] - logit);
                    sum[d] *= rescale;
                    acc[d] *= rescale;
                    max[d] = logit;
                }

                float e = VectorExp.Exp(logit - max[d]);
                sum[d] += e;
                acc[d] += e * key;
            }
        }

        for (int d = 0; d < _dims; d++)
        {
            max[d] = acc[d] / sum[d];
        }

        float* pooledKey = (float*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref pooled[0]);
        NormAndRotate(pooledKey, g, slot >= 0 ? _pages!.Row(slot, g * group) : rowBase + g * group);
        return new KeyRef(-1, pooledKey);
    }

    // The mean key of group g: the mean of its members' rows, RMS-normed (times the norm weight) and its first R channels rotated as neox pairs
    // at the group's first position, when the selection asks for it.
    private KeyRef MeanKey(long g, long rowBase, int slot)
    {
        int group = _selection.Group;
        var pooled = s_pooled;
        if (pooled is null || pooled.Length < _dims)
        {
            s_pooled = pooled = GC.AllocateUninitializedArray<float>(_dims, pinned: true);   // pinned: its address is handed out
        }

        float* key = (float*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref pooled[0]);
        new Span<float>(key, _dims).Clear();
        int half = _selection.Nvfp4 ? _dims : 0;   // NVFP4 rows: the mean of the raw keys
        for (int i = 0; i < group; i++)
        {
            long row = slot >= 0 ? _pages!.Row(slot, g * group + i) : rowBase + g * group + i;
            for (int d = 0; d < _dims; d++)
            {
                key[d] += CacheValue(row, half + d);
            }
        }

        for (int d = 0; d < _dims; d++)
        {
            key[d] /= group;
        }

        if (_selection.Nvfp4)
        {
            var mean = new Span<float>(key, _dims);
            Nvfp4.RoundGroups(mean, mean);
        }

        NormAndRotate(key, g, slot >= 0 ? _pages!.Row(slot, g * group) : rowBase + g * group);
        return new KeyRef(-1, key);
    }

    // RMS-normalizes a pooled or mean key (times the norm weight) and rotates its R rope channels (the first or the last R, neox or gptj pairs)
    // at the group's first position (M-RoPE: at the positions stored for the group's first cache row), when the selection asks for it.
    private void NormAndRotate(float* key, long g, long firstRow)
    {
        if (_selection.PoolNormEps > 0f)
        {
            float squares = 0f;
            for (int d = 0; d < _dims; d++)
            {
                squares += key[d] * key[d];
            }

            float scale = 1f / MathF.Sqrt(squares / _dims + _selection.PoolNormEps);
            float* weight = (float*)_poolNorm!.P;
            for (int d = 0; d < _dims; d++)
            {
                key[d] = key[d] * scale * weight[d];
            }
        }

        if (_poolInvFreq is not null)
        {
            int half = _poolInvFreq.Length;
            float* rotated = key + (_selection.PoolRopeLast ? _dims - 2 * half : 0);
            long position = g * _selection.Group;
            float* axes = _positions is null ? null : (float*)_positions.P + firstRow * _positions.Strides[0];
            for (int i = 0; i < half; i++)
            {
                double theta = (axes is null ? position : (long)axes[_poolAxes![i]]) * _poolInvFreq[i];
                float cos = (float)Math.Cos(theta);
                float sin = (float)Math.Sin(theta);
                int first = _selection.PoolRopeGptj ? 2 * i : i;
                int second = _selection.PoolRopeGptj ? 2 * i + 1 : i + half;
                float x0 = rotated[first];
                float x1 = rotated[second];
                rotated[first] = x0 * cos - x1 * sin;
                rotated[second] = x1 * cos + x0 * sin;
            }
        }
    }

    private float CacheValue(long row, int index)
        => _keysHalf ? Simd.HalfToFloat(((ushort*)_keys.P)[row * _keys.Strides[0] + index]) : ((float*)_keys.P)[row * _keys.Strides[0] + index];

    /// <summary>A key to score: a cache row, or a pooled key in a per-thread buffer.</summary>
    private readonly struct KeyRef(long row, float* pooled)
    {
        public long Row { get; } = row;

        public float* Pooled { get; } = pooled;
    }

    // Key rows a query at this position sees: positions [0, position], or the complete windows of a compressed cache.
    private long Visible(long position) => (position + 1) / _compression;
}
