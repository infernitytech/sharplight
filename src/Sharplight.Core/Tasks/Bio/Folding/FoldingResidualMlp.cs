using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// ESMFold's <c>ResidueMLP</c>: <c>x + Linear(ReLU(Linear(LayerNorm(x))))</c> (<c>mlp.0</c>, <c>mlp.1</c>, <c>mlp.3</c>), applied in place, fused per block of
/// rows so the 4× wider hidden rows of the pair representation are never materialized whole.
/// </summary>
internal sealed class FoldingResidualMlp
{
    private const int RowsPerChunk = 64;

    private readonly FoldingLayerNorm _norm;
    private readonly FoldingLinear _up;
    private readonly FoldingLinear _down;

    /// <summary>Reads <c>{module}.mlp.0</c> (norm), <c>.mlp.1</c> and <c>.mlp.3</c>.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="module">The module name.</param>
    public FoldingResidualMlp(IReadOnlyDictionary<string, WeightInfo> weights, string module)
    {
        _norm = FoldingLayerNorm.Read(weights, module + ".mlp.0");
        _up = FoldingLinear.Read(weights, module + ".mlp.1");
        _down = FoldingLinear.Read(weights, module + ".mlp.3");
    }

    /// <summary>Adds the MLP of every row of <paramref name="x"/> [rows, C] to it.</summary>
    /// <param name="x">The rows, updated in place.</param>
    /// <param name="rows">Rows.</param>
    public void AddTo(float[] x, int rows)
    {
        int c = _norm.Channels;
        int hidden = _up.Outputs;
        int chunks = (rows + RowsPerChunk - 1) / RowsPerChunk;
        if (chunks < Environment.ProcessorCount)
        {
            // Few rows (the sequence state): whole products, parallel over their columns.
            var h = _up.Apply(_norm.Apply(x, rows), rows);
            FoldingMath.Relu(h);
            FoldingMath.Add(_down.Apply(h, rows), x);
            return;
        }

        Parallel.For(0, chunks, () => (Normed: new float[RowsPerChunk * c], Hidden: new float[RowsPerChunk * hidden], Out: new float[RowsPerChunk * c]),
            (chunk, _, scratch) =>
            {
                int r0 = chunk * RowsPerChunk;
                int count = Math.Min(rows, r0 + RowsPerChunk) - r0;
                for (int r = 0; r < count; r++)
                {
                    _norm.ApplyRow(x.AsSpan((r0 + r) * c, c), scratch.Normed.AsSpan(r * c, c));
                }

                _up.ApplyRows(scratch.Normed, scratch.Hidden, 0, count);
                FoldingMath.Relu(scratch.Hidden.AsSpan(0, count * hidden));
                _down.ApplyRows(scratch.Hidden, scratch.Out, 0, count);
                FoldingMath.Add(scratch.Out.AsSpan(0, count * c), x.AsSpan(r0 * c, count * c));
                return scratch;
            }, _ => { });
    }
}
