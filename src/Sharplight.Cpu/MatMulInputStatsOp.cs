using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Adds the f32 activation rows of a product to its weights' <see cref="MatMulInputStatistics"/> entries before the product runs: per
/// column the sum of squares and the sum, and the row count. A plain matmul adds every row of x [M, K]; an expert product adds each
/// item (token t, slot s) to the slice of the expert ids[t, s] selects (none for -1), slot by slot as llama-imatrix walks
/// <c>MUL_MAT_ID</c>'s ids, with x [T, K] shared by the slots or [T, S, K] per slot. Only lowered when the device collects
/// (<see cref="DeviceOptions.MatMulInputStatistics"/>).
/// </summary>
internal sealed unsafe class MatMulInputStatsOp : CpuOp
{
    private const int ColumnsPerTask = 64;

    private readonly TRef _x;
    private readonly TRef? _ids;
    private readonly MatMulInputStatistics.Entry[] _entries;
    private readonly int _minRows;
    private readonly int _k;
    private readonly Action<int> _denseBody;
    private readonly Action<int> _expertBody;
    private long _rows;
    private int _slots;
    private bool _perSlot;
    private int* _runIds;

    /// <param name="x">Activation rows ([M, K], or [T, K] / [T, S, K] for an expert product).</param>
    /// <param name="ids">The expert ids [T, S] of an expert product, or null for a plain matmul.</param>
    /// <param name="entries">The entries of the weights reading <paramref name="x"/> (a gate / up pair reads the same rows).</param>
    /// <param name="minRows">Plain matmul runs with fewer rows than this add nothing.</param>
    public MatMulInputStatsOp(TRef x, TRef? ids, MatMulInputStatistics.Entry[] entries, int minRows)
    {
        _x = x;
        _ids = ids;
        _entries = entries;
        _minRows = minRows;
        _k = (int)x.Dims[^1];
        _denseBody = DenseBody;
        _expertBody = ExpertBody;
    }

    public override string Name => $"MatMulInputStats {string.Join(",", _entries.Select(e => e.Weight))}";

    public override void Run(RunParameters p)
    {
        int tasks = (_k + ColumnsPerTask - 1) / ColumnsPerTask;
        if (_ids is null)
        {
            _rows = _x.Rows(p);
            if (_rows == 0 || _rows < _minRows)
            {
                return;
            }

            foreach (var e in _entries)
            {
                lock (e.Lock)
                {
                    e.Counts[0] += _rows;
                }
            }

            Locked(() => CpuParallel.For(tasks, _denseBody));
            return;
        }

        // Expert products are collected at any row count (llama-imatrix takes every MUL_MAT_ID).
        _rows = _ids.Dim(0, p);
        if (_rows == 0)
        {
            return;
        }

        _slots = (int)_ids.Dims[1];
        _perSlot = _x.Rank == 3;
        _runIds = (int*)_ids.P;
        long items = _rows * _slots;
        foreach (var e in _entries)
        {
            lock (e.Lock)
            {
                for (long i = 0; i < items; i++)
                {
                    int ex = _runIds[i];
                    if (ex >= 0)
                    {
                        if (ex >= e.Experts)
                        {
                            throw new InvalidOperationException($"Expert id {ex} out of range for {e.Weight} ({e.Experts} experts).");
                        }

                        e.Counts[ex]++;
                    }
                }
            }
        }

        Locked(() => CpuParallel.For(tasks, _expertBody));
    }

    /// <summary>Runs <paramref name="body"/> holding every entry's lock (entries are taken in a fixed order: by weight name).</summary>
    private void Locked(Action body)
    {
        var ordered = _entries.OrderBy(e => e.Weight, StringComparer.Ordinal).ToArray();
        int taken = 0;
        try
        {
            for (; taken < ordered.Length; taken++)
            {
                Monitor.Enter(ordered[taken].Lock);
            }

            body();
        }
        finally
        {
            for (int i = taken - 1; i >= 0; i--)
            {
                Monitor.Exit(ordered[i].Lock);
            }
        }
    }

    private void DenseBody(int task)
    {
        int j0 = task * ColumnsPerTask;
        int j1 = Math.Min(_k, j0 + ColumnsPerTask);
        var sq = stackalloc float[ColumnsPerTask];
        var sum = stackalloc float[ColumnsPerTask];
        foreach (var e in _entries)
        {
            for (int j = j0; j < j1; j++)
            {
                sq[j - j0] = e.SumSquares[j];
                sum[j - j0] = e.Sums[j];
            }

            for (long r = 0; r < _rows; r++)
            {
                float* x = _x.F(r);
                for (int j = j0; j < j1; j++)
                {
                    float v = x[j];
                    sq[j - j0] += v * v;
                    sum[j - j0] += v;
                }
            }

            for (int j = j0; j < j1; j++)
            {
                e.SumSquares[j] = sq[j - j0];
                e.Sums[j] = sum[j - j0];
            }
        }
    }

    private void ExpertBody(int task)
    {
        int j0 = task * ColumnsPerTask;
        int j1 = Math.Min(_k, j0 + ColumnsPerTask);
        foreach (var e in _entries)
        {
            // As llama-imatrix: slot by slot, each slot's tokens in order.
            for (int s = 0; s < _slots; s++)
            {
                for (long t = 0; t < _rows; t++)
                {
                    int ex = _runIds[t * _slots + s];
                    if (ex < 0)
                    {
                        continue;
                    }

                    float* x = _x.F(_perSlot ? t * _slots + s : t);
                    long at = (long)ex * _k;
                    for (int j = j0; j < j1; j++)
                    {
                        float v = x[j];
                        e.SumSquares[at + j] += v * v;
                        e.Sums[at + j] += v;
                    }
                }
            }
        }
    }
}
