using System.Runtime.CompilerServices;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>Top-k values and indices along one axis; k is the output extent on that axis (symbolic k is read at run time).</summary>
internal sealed unsafe class TopKOp : CpuOp
{
    private readonly TRef _x;
    private readonly TRef _v;
    private readonly TRef _i;
    private readonly int _axis;
    private int _k;
    private readonly bool _largest;
    private readonly Action<int> _body;
    private long _outer;
    private long _a;
    private long _inner;
    private long _per;
    public override string Name => "TopK";
    public TopKOp(TRef x, TRef vals, TRef idx, int axis, bool largest)
    {
        _x = x;
        _v = vals;
        _i = idx;
        _axis = axis;
        _largest = largest;
        _body = Body;
    }

    public override void Run(RunParameters p)
    {
        var d = OpHelpers.Dims(_x, p);
        _outer = OpHelpers.Prod(d, 0, _axis);
        _a = d[_axis];
        _inner = OpHelpers.Prod(d, _axis + 1, d.Length);
        _k = (int)Math.Min(_v.Dim(_axis, p), _a);
        long items = _outer * _inner;
        if (items == 0 || _k == 0)
        {
            return;
        }

        var (ch, per) = OpHelpers.Split(items, _a * 4);
        _per = per;
        CpuParallel.For(ch, _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int chunk)
    {
        long s = chunk * _per;
        long e = Math.Min(_outer * _inner, s + _per);
        float* x = (float*)_x.P;
        float* ov = (float*)_v.P;
        int* oi = (int*)_i.P;
        int count = (int)_a;
        var keys = new Span<ulong>(ThreadScratch.Get(ThreadScratch.Worker, (long)count * sizeof(ulong)), count);
        for (long it = s; it < e; it++)
        {
            long o = it / _inner;
            long i = it % _inner;
            float* b = x + o * _a * _inner + i;

            // One sortable key per element: order key in the high half (value descending for largest, ascending for smallest, NaN
            // as the extreme of the order, -0 equal to +0), index in the low half, so ties keep the lower index first.
            for (int a = 0; a < count; a++)
            {
                keys[a] = ((ulong)OrderKey(b[a * _inner], _largest) << 32) | (uint)a;
            }

            if (_k < count)
            {
                Select(keys, _k);
                keys[.._k].Sort();
            }
            else
            {
                keys.Sort();
            }

            long ob = o * _k * _inner + i;
            for (int j = 0; j < _k; j++)
            {
                int id = (int)(uint)keys[j];
                ov[ob + j * _inner] = b[id * _inner];
                oi[ob + j * _inner] = id;
            }
        }
    }

    /// <summary>Unsigned key whose ascending order is the output order of <paramref name="v"/>.</summary>
    private static uint OrderKey(float v, bool largest)
    {
        if (float.IsNaN(v))
        {
            return largest ? 0u : uint.MaxValue;
        }

        uint bits = BitConverter.SingleToUInt32Bits(v == 0f ? 0f : v);
        uint ascending = (bits & 0x8000_0000u) != 0 ? ~bits : bits | 0x8000_0000u;   // in [1, 0xFFFFFFFE] for non-NaN values
        return largest ? ~ascending : ascending;
    }

    /// <summary>Reorders <paramref name="keys"/> so its first <paramref name="k"/> entries are the k smallest (in any order); keys are distinct.</summary>
    private static void Select(Span<ulong> keys, int k)
    {
        int lo = 0;
        int hi = keys.Length - 1;
        while (hi > lo)
        {
            int mid = lo + (hi - lo) / 2;
            ulong a = keys[lo], b = keys[mid], c = keys[hi];
            ulong pivot = a < b ? (b < c ? b : a < c ? c : a) : (a < c ? a : b < c ? c : b);
            int i = lo;
            int j = hi;
            while (i <= j)
            {
                while (keys[i] < pivot)
                {
                    i++;
                }

                while (keys[j] > pivot)
                {
                    j--;
                }

                if (i <= j)
                {
                    (keys[i], keys[j]) = (keys[j], keys[i]);
                    i++;
                    j--;
                }
            }

            // [lo, j] <= pivot <= [i, hi]
            if (k - 1 <= j)
            {
                hi = j;
            }
            else if (k - 1 >= i)
            {
                lo = i;
            }
            else
            {
                return;
            }
        }
    }
}
