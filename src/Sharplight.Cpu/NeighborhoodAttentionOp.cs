using System.Numerics;
using System.Runtime.CompilerServices;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Dilated 2-D neighborhood attention over dense f32 rows (see <c>StandardOps.NeighborhoodAttention2D</c>): queries, keys and values <c>[H·W, C]</c>, the
/// relative position bias <c>[heads, 2k − 1, 2k − 1]</c>. Parallel over (query, head) pairs; each reads its kernel² keys straight from k (window starts per
/// row and column from <see cref="NeighborhoodWindows"/>), takes the softmax and sums the values.
/// </summary>
internal sealed unsafe class NeighborhoodAttentionOp : CpuOp
{
    private readonly TRef _q;
    private readonly TRef _k;
    private readonly TRef _v;
    private readonly TRef _rpb;
    private readonly TRef _y;
    private readonly int _width;
    private readonly int _kernel;
    private readonly int _dilation;
    private readonly int _heads;
    private readonly float _scale;
    private readonly int[] _rowStart;
    private readonly int[] _rowBias;
    private readonly int[] _colStart;
    private readonly int[] _colBias;
    private readonly Action<int> _body;
    private long _per;

    /// <summary>Creates the op for a <paramref name="height"/> × <paramref name="width"/> grid.</summary>
    public NeighborhoodAttentionOp(TRef q, TRef k, TRef v, TRef rpb, TRef y, int height, int width, int kernel, int dilation, int heads, float scale)
    {
        _q = q;
        _k = k;
        _v = v;
        _rpb = rpb;
        _y = y;
        _width = width;
        _kernel = kernel;
        _dilation = dilation;
        _heads = heads;
        _scale = scale;
        _rowStart = [.. Enumerable.Range(0, height).Select(i => NeighborhoodWindows.Start(i, height, kernel, dilation))];
        _rowBias = [.. Enumerable.Range(0, height).Select(i => NeighborhoodWindows.BiasStart(i, height, kernel, dilation))];
        _colStart = [.. Enumerable.Range(0, width).Select(j => NeighborhoodWindows.Start(j, width, kernel, dilation))];
        _colBias = [.. Enumerable.Range(0, width).Select(j => NeighborhoodWindows.BiasStart(j, width, kernel, dilation))];
        _body = Body;
    }

    public override string Name => "NeighborhoodAttention2D";

    public override void Run(RunParameters p)
    {
        long rows = _q.Dims[0];
        long work = (long)_kernel * _kernel * (_q.Dims[1] / _heads) * 2;
        var (chunks, per) = OpHelpers.Split(rows * _heads, work);
        _per = per;
        CpuParallel.For(chunks, _body);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Body(int chunk)
    {
        long rows = _q.Dims[0];
        int channels = (int)_q.Dims[1];
        int dim = channels / _heads;
        int kernel = _kernel;
        int kk = kernel * kernel;
        int side = (2 * kernel) - 1;
        long first = chunk * _per;
        long last = Math.Min(rows * _heads, first + _per);
        float* q = (float*)_q.P;
        float* k = (float*)_k.P;
        float* v = (float*)_v.P;
        float* rpb = (float*)_rpb.P;
        float* y = (float*)_y.P;
        Span<float> scores = kk <= 1024 ? stackalloc float[kk] : new float[kk];
        Span<int> keys = kk <= 1024 ? stackalloc int[kk] : new int[kk];
        var accumulator = new float[dim];
        for (long item = first; item < last; item++)
        {
            int query = (int)(item / _heads);
            int h = (int)(item % _heads);
            int i = query / _width;
            int j = query % _width;
            int si = _rowStart[i];
            int sj = _colStart[j];
            float* bias = rpb + ((long)h * side * side) + (_rowBias[i] * side) + _colBias[j];
            float* row = q + ((long)query * channels) + (h * dim);
            float max = float.NegativeInfinity;
            for (int ki = 0; ki < kernel; ki++)
            {
                for (int kj = 0; kj < kernel; kj++)
                {
                    int key = ((si + (ki * _dilation)) * _width) + sj + (kj * _dilation);
                    int t = (ki * kernel) + kj;
                    keys[t] = key;
                    float score = (_scale * Dot(row, k + ((long)key * channels) + (h * dim), dim)) + bias[(ki * side) + kj];
                    scores[t] = score;
                    max = MathF.Max(max, score);
                }
            }

            double sum = 0;
            for (int t = 0; t < kk; t++)
            {
                float e = VectorExp.Exp(scores[t] - max);
                scores[t] = e;
                sum += e;
            }

            Array.Clear(accumulator);
            for (int t = 0; t < kk; t++)
            {
                float weight = scores[t];
                float* value = v + ((long)keys[t] * channels) + (h * dim);
                for (int d = 0; d < dim; d++)
                {
                    accumulator[d] += weight * value[d];
                }
            }

            float inverse = (float)(1 / sum);
            float* output = y + ((long)query * channels) + (h * dim);
            for (int d = 0; d < dim; d++)
            {
                output[d] = accumulator[d] * inverse;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot(float* a, float* b, int length)
    {
        int width = Vector<float>.Count;
        var sum = Vector<float>.Zero;
        int d = 0;
        for (; d + width <= length; d += width)
        {
            sum += Unsafe.ReadUnaligned<Vector<float>>(a + d) * Unsafe.ReadUnaligned<Vector<float>>(b + d);
        }

        float result = Vector.Sum(sum);
        for (; d < length; d++)
        {
            result += a[d] * b[d];
        }

        return result;
    }
}
