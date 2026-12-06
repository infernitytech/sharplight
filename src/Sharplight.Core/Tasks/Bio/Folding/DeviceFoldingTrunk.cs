using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Runtime;

namespace Sharplight.Bio;

/// <summary>
/// ESMFold's folding trunk on the model's devices (#1870): <see cref="FoldingTrunkGraph"/> compiled for the residue count rounded up to a multiple of
/// <see cref="Bucket"/>, the residues padded and masked. One length is compiled at a time (the graph of another length replaces it); compiling
/// takes seconds, a pass of the trunk at 256 residues tens of milliseconds on a discrete GPU instead of ~13 s on the host.
/// </summary>
internal sealed class DeviceFoldingTrunk : IDisposable
{
    /// <summary>The padded lengths are multiples of this.</summary>
    public const int Bucket = 64;

    private readonly Func<ComputeGraph, CompiledModel> _compile;
    private readonly Func<string, Models.WeightInfo?> _weights;
    private readonly EsmFoldConfig _config;
    private readonly RunParameters _run = new();
    private CompiledModel? _compiled;
    private int _length;
    private float[] _s = [];
    private float[] _z = [];
    private bool _disposed;

    /// <summary>Creates the trunk; nothing compiles before the first <see cref="Run"/>.</summary>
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

    /// <summary>Runs every trunk block, updating <paramref name="s"/> [L, C_s] and <paramref name="z"/> [L, L, C_z] in place.</summary>
    /// <param name="s">The sequence state.</param>
    /// <param name="z">The pair state.</param>
    /// <param name="n">L.</param>
    public void Run(float[] s, float[] z, int n)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int p = PaddedLength(n);
        var compiled = Compiled(p);
        int cs = s.Length / n;
        int cz = (int)(z.Length / ((long)n * n));
        var keyBias = new float[p];
        var pairMask = new float[(long)p * p];
        keyBias.AsSpan(n).Fill(FoldingTrunkGraph.PaddedKeyBias);
        for (int i = 0; i < n; i++)
        {
            pairMask.AsSpan(i * p, n).Fill(1f);
        }

        // Padded rows start at zero: finite, and never read by the real rows.
        s.CopyTo(_s.AsSpan());
        _s.AsSpan(s.Length).Clear();
        _z.AsSpan().Clear();
        for (int i = 0; i < n; i++)
        {
            z.AsSpan(i * n * cz, n * cz).CopyTo(_z.AsSpan(i * p * cz, n * cz));
        }

        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.SequenceInput), _s);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.PairInput), _z);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.KeyBiasInput), keyBias);
        compiled.SetInput<float>(Input(compiled, FoldingTrunkGraph.PairMaskInput), pairMask);
        compiled.Run(_run);
        compiled.GetOutput<float>(FoldingTrunkGraph.SequenceOutput, _s);
        compiled.GetOutput<float>(FoldingTrunkGraph.PairOutput, _z);
        _s.AsSpan(0, s.Length).CopyTo(s);
        for (int i = 0; i < n; i++)
        {
            _z.AsSpan(i * p * cz, n * cz).CopyTo(z.AsSpan(i * n * cz, n * cz));
        }
    }

    private static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.Single(v => v.Input!.Name == name);

    private CompiledModel Compiled(int p)
    {
        if (_compiled is not null && _length == p)
        {
            return _compiled;
        }

        _compiled?.Dispose();
        _compiled = null;
        var graph = FoldingTrunkGraph.Build(_weights, p, _config.Blocks, _config.SequenceHeadWidth, _config.PairwiseHeadWidth);
        _compiled = _compile(graph);
        _length = p;
        var s = graph.Inputs.Single(v => v.Input!.Name == FoldingTrunkGraph.SequenceInput);
        var z = graph.Inputs.Single(v => v.Input!.Name == FoldingTrunkGraph.PairInput);
        _s = new float[s.Shape.Elements()];
        _z = new float[z.Shape.Elements()];
        return _compiled;
    }

    /// <summary>Releases the compiled graph.</summary>
    public void Dispose()
    {
        _disposed = true;
        _compiled?.Dispose();
        _compiled = null;
    }
}
