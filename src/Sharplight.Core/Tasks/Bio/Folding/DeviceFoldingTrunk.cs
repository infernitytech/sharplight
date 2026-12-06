using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Bio;

/// <summary>
/// ESMFold's trunk passes on the model's devices (#1870, #1920): <see cref="FoldingTrunkGraph"/> compiled for the residue count rounded up to a
/// multiple of <see cref="Bucket"/>, the residues padded and masked. A pass takes the recycling distogram bins and gives the structure module's
/// atoms and last state (the structure module runs in the same graph since #1951); the raw states recycled between passes stay in the padded
/// layout and go back into the graph unchanged, so the host never touches the pair state. Compiled lengths are kept
/// (compiling one takes 3-4 s of lowering on the host; the weights are shared, each length holds its own activations, ~2.4 GB at 512) while
/// their pair rows (Σ P²) stay within <see cref="KeptPairRows"/>; the least recently used go first, and a length alone is always kept.
/// </summary>
internal sealed class DeviceFoldingTrunk : IDisposable
{
    /// <summary>The padded lengths are multiples of this.</summary>
    public const int Bucket = 64;

    /// <summary>
    /// The pair rows (Σ P² over the compiled lengths) kept compiled at a time: two lengths of 512 (~5 GB of activations), or one longer length
    /// alone (the 1024 graph holds ~9.4 GB; two such would not fit a 24 GB GPU beside the language model).
    /// </summary>
    public const long KeptPairRows = 2L * 512 * 512;

    private readonly Func<ComputeGraph, CompiledModel> _compile;
    private readonly Func<string, Models.WeightInfo?> _weights;
    private readonly EsmFoldConfig _config;
    private readonly RunParameters _run = new();
    private readonly List<Length> _lengths = [];
    private Length? _current;
    private int _n;
    private bool _disposed;

    /// <summary>Creates the trunk; nothing compiles before the first <see cref="Begin"/>.</summary>
    /// <param name="compile">Compiles a graph onto the model's devices.</param>
    /// <param name="weights">Resolves the model's weights.</param>
    /// <param name="config">The folding hyper-parameters.</param>
    public DeviceFoldingTrunk(Func<ComputeGraph, CompiledModel> compile, Func<string, Models.WeightInfo?> weights, EsmFoldConfig config)
    {
        _compile = compile;
        _weights = weights;
        _config = config;
    }

    /// <summary>The padded length of <paramref name="residues"/> residues.</summary>
    /// <param name="residues">L.</param>
    public static int PaddedLength(int residues) => (residues + Bucket - 1) / Bucket * Bucket;

    /// <summary>Starts a prediction: compiles (or reuses) the graph of the padded length and resets the recycled states to zero.</summary>
    /// <param name="s0">The base sequence state [L, C_s] (language model state + residue embedding).</param>
    /// <param name="restypes">The residue types (AlphaFold order, 20 = unknown); L is their count.</param>
    public void Begin(float[] s0, int[] restypes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int n = restypes.Length;
        var length = Compiled(PaddedLength(n));
        _current = length;
        _n = n;
        int p = length.P;
        var compiled = length.Model;
        var keyBias = new float[p];
        var pairMask = new float[(long)p * p];
        var positions = new int[(long)p * p];
        keyBias.AsSpan(n).Fill(FoldingTrunkGraph.PaddedKeyBias);
        for (int i = 0; i < p; i++)
        {
            if (i < n)
            {
                pairMask.AsSpan(i * p, n).Fill(1f);
            }

            for (int j = 0; j < p; j++)
            {
                positions[(i * p) + j] = FoldingTrunkGraph.RelativePosition(i, j, _config.PositionBins);
            }
        }

        // Padded rows start at zero: finite, and never read by the real rows.
        var sBase = new float[length.S.Length];
        s0.CopyTo(sBase.AsSpan());
        length.S.AsSpan().Clear();
        length.Z.AsSpan().Clear();
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.SequenceBaseInput), sBase);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.KeyBiasInput), keyBias);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.PairMaskInput), pairMask);
        compiled.SetInput<int>(Input(compiled, FoldingTrunkGraph.RelativePositionInput), positions);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.AlignedErrorWeightsInput), FoldingTrunkGraph.PtmWeights(n));
        var (frames, atomGroups, atomPositions) = FoldingStructureGraph.ResidueTables(restypes, p);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.ResidueFramesInput), frames);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.AtomGroupsInput), atomGroups);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.AtomPositionsInput), atomPositions);
    }

    /// <summary>
    /// Runs one pass: the recycling embeddings of the previous pass's states (zeros on the first) and <paramref name="bins"/>, every trunk block and
    /// the structure module.
    /// </summary>
    /// <param name="bins">The recycling distogram bins [L·L] (zeros on the first pass).</param>
    /// <param name="recycle">Whether another pass follows (then the raw pair state is kept for it).</param>
    /// <returns>The structure module's last atom14 positions [L, 14, 3] (Å) and state [L, C_sm].</returns>
    public (float[] Atom14, float[] State) Pass(int[] bins, bool recycle)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var length = _current ?? throw new InvalidOperationException("Begin was not called.");
        int n = _n;
        int p = length.P;
        var compiled = length.Model;
        var paddedBins = new int[(long)p * p];
        for (int i = 0; i < n; i++)
        {
            bins.AsSpan(i * n, n).CopyTo(paddedBins.AsSpan(i * p, n));
        }

        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.SequenceInput), length.S);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.PairInput), length.Z);
        compiled.SetInput<int>(Input(compiled, FoldingTrunkGraph.DistogramInput), paddedBins);
        compiled.Run(_run);
        compiled.GetOutput<float>(FoldingTrunkGraph.SequenceOutput, length.S);
        if (recycle)
        {
            compiled.GetOutput<float>(FoldingTrunkGraph.PairOutput, length.Z);
        }

        return (Rows(length, FoldingTrunkGraph.AtomsOutput, n, 1), Rows(length, FoldingTrunkGraph.StructureStateOutput, n, 1));
    }

    /// <summary>
    /// The structure module's inputs of the last <see cref="Pass"/> (for tests): the trunk's sequence state through <c>trunk2sm_s</c> [L, C_sm], the
    /// normed pair [L·L, C_zm] and the pair bias [L·L, H_ipa].
    /// </summary>
    public (float[] Single, float[] Pair, float[] PairBias) StructureInputs()
    {
        var length = _current ?? throw new InvalidOperationException("Begin was not called.");
        int n = _n;
        return (Rows(length, FoldingTrunkGraph.StructureSingleOutput, n, 1), Rows(length, FoldingTrunkGraph.StructurePairOutput, n, n),
            Rows(length, FoldingTrunkGraph.StructurePairBiasOutput, n, n));
    }

    /// <summary>The pTM and the predicted aligned error [L, L] (Å) of the last <see cref="Pass"/>.</summary>
    /// <param name="alignedError">The expected aligned error of every pair.</param>
    public float Ptm(out float[] alignedError)
    {
        var length = _current ?? throw new InvalidOperationException("Begin was not called.");
        int n = _n;
        var rows = Rows(length, FoldingTrunkGraph.AlignedErrorOutput, n, n);   // [L·L, 2]: expected error, pTM term
        var error = new float[n * n];
        double best = 0;
        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < n; j++)
            {
                error[(i * n) + j] = rows[2 * ((i * n) + j)];
                sum += rows[(2 * ((i * n) + j)) + 1];
            }

            best = Math.Max(best, sum / (1e-8 + n));
        }

        alignedError = error;
        return (float)best;
    }

    // The real rows of an output [P·(blocks of P), C] (blocks = P for a pair output, 1 for a sequence output): of row block i its first `rows` rows.
    // The output is read whole once (a partial read per row would read it whole per row on segments without partial reads).
    private static float[] Rows(Length length, string name, int n, int rows)
    {
        var compiled = length.Model;
        var shape = compiled.Graph.Outputs[name].Shape;
        int c = (int)shape[shape.Rank - 1].Fixed;
        int p = length.P;
        long elements = shape.Elements();
        var whole = length.Scratch(elements);
        compiled.GetOutput<float>(name, whole.AsSpan(0, (int)elements));
        var result = new float[(long)n * rows * c];
        int rowWidth = rows * c;
        int stride = (rows == 1 ? 1 : p) * c;
        for (int i = 0; i < n; i++)
        {
            whole.AsSpan(i * stride, rowWidth).CopyTo(result.AsSpan(i * rowWidth, rowWidth));
        }

        return result;
    }

    private static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.Single(v => v.Input!.Name == name);

    private Length Compiled(int p)
    {
        var found = _lengths.Find(l => l.P == p);
        if (found is not null)
        {
            _lengths.Remove(found);
            _lengths.Add(found);
            return found;
        }

        // Drop the least recently used lengths before compiling, so the activations of the kept graphs and the new one stay within KeptPairRows.
        while (_lengths.Count > 0 && _lengths.Sum(l => (long)l.P * l.P) + ((long)p * p) > KeptPairRows)
        {
            _lengths[0].Model.Dispose();
            _lengths.RemoveAt(0);
        }

        var graph = FoldingTrunkGraph.Build(_weights, p, _config);
        var model = _compile(graph);
        var s = graph.Inputs.Single(v => v.Input!.Name == FoldingTrunkGraph.SequenceInput);
        var z = graph.Inputs.Single(v => v.Input!.Name == FoldingTrunkGraph.PairInput);
        var length = new Length(p, model, new float[s.Shape.Elements()], new float[z.Shape.Elements()]);
        _lengths.Add(length);
        return length;
    }

    /// <summary>Releases the compiled graphs.</summary>
    public void Dispose()
    {
        _disposed = true;
        foreach (var length in _lengths)
        {
            length.Model.Dispose();
        }

        _lengths.Clear();
        _current = null;
    }

    // One compiled length, its recycled raw states (padded layout) and a scratch buffer for reading outputs.
    private sealed record Length(int P, CompiledModel Model, float[] S, float[] Z)
    {
        private float[] _scratch = [];

        public float[] Scratch(long elements)
        {
            if (_scratch.Length < elements)
            {
                _scratch = new float[elements];
            }

            return _scratch;
        }
    }
}
