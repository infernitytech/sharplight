using Sharplight.Architectures;
using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// The host side of ESMFold (transformers' <c>EsmForProteinFolding</c> after the language model): from the sequence state the
/// <see cref="WellKnown.PredictStructureGraph"/> computes, the folding trunk (<see cref="FoldingTrunkBlock"/>s over a pair representation built from
/// relative positions) runs once per pass, every pass but the first fed with the previous pass's normed states and the distogram of its predicted
/// Cβ atoms; the <see cref="StructureModule"/> turns each pass's states into atoms; the pLDDT head reads the last structure state, the pTM / aligned
/// error head the last pair state. Weights keep transformers' names under <see cref="ProteinFoldingHead.Prefix"/>.
/// </summary>
internal sealed class EsmFold
{
    private const int Atoms14 = 14;
    private const int Atoms37 = 37;
    private const int RecycleBins = 15;
    private const float RecycleMinBin = 3.375f;
    private const float RecycleMaxBin = 21.375f;
    private const int AlignedErrorBins = FoldingTrunkGraph.AlignedErrorBins;

    private readonly int _sequenceChannels;
    private readonly int _pairChannels;
    private readonly float[] _residueEmbedding;      // [23, C_s], indexed by the residue type
    private readonly float[] _positionEmbedding;     // [2·bins + 2, C_z]
    private readonly float[] _recycleDistogram;      // [15, C_z]
    private readonly FoldingLayerNorm _recycleS;
    private readonly FoldingLayerNorm _recycleZ;
    private readonly Lazy<FoldingTrunkBlock[]> _blocks;
    private readonly FoldingLinear _toStructureS;
    private readonly FoldingLinear _toStructureZ;
    private readonly StructureModule _structure;
    private readonly FoldingLayerNorm _lddtNorm;
    private readonly FoldingLinear[] _lddt;
    private readonly FoldingLinear _alignedError;

    /// <summary>Reads the folding head's weights.</summary>
    /// <param name="weights">The model's weights.</param>
    /// <param name="config">The folding hyper-parameters.</param>
    /// <exception cref="InvalidDataException">A weight is missing or has an unexpected shape.</exception>
    public EsmFold(IReadOnlyDictionary<string, WeightInfo> weights, EsmFoldConfig config)
    {
        Config = config;
        const string p = ProteinFoldingHead.Prefix;
        _residueEmbedding = Floats(weights, p + "embedding.weight");
        _positionEmbedding = Floats(weights, p + "trunk.pairwise_positional_embedding.embedding.weight");
        _recycleDistogram = Floats(weights, p + "trunk.recycle_disto.weight");
        _recycleS = FoldingLayerNorm.Read(weights, p + "trunk.recycle_s_norm");
        _recycleZ = FoldingLayerNorm.Read(weights, p + "trunk.recycle_z_norm");
        _sequenceChannels = _recycleS.Channels;
        _pairChannels = _recycleZ.Channels;
        if (_positionEmbedding.Length != (2 * config.PositionBins + 2) * _pairChannels || _recycleDistogram.Length != RecycleBins * _pairChannels)
        {
            throw new InvalidDataException("ESMFold: the position or recycling embedding does not fit the configuration.");
        }

        // The host blocks (~2.7 GB of f32 weights) are read only when a pass runs the trunk on the host.
        _blocks = new(() => [.. Enumerable.Range(0, config.Blocks).Select(b => new FoldingTrunkBlock(weights, $"{p}trunk.blocks.{b}", config))]);
        _toStructureS = FoldingLinear.Read(weights, p + "trunk.trunk2sm_s");
        _toStructureZ = FoldingLinear.Read(weights, p + "trunk.trunk2sm_z");
        _structure = new StructureModule(weights, p + "trunk.structure_module", config);
        _lddtNorm = FoldingLayerNorm.Read(weights, p + "lddt_head.0");
        _lddt = [FoldingLinear.Read(weights, p + "lddt_head.1"), FoldingLinear.Read(weights, p + "lddt_head.2"), FoldingLinear.Read(weights, p + "lddt_head.3")];
        _alignedError = FoldingLinear.Read(weights, p + "ptm_head");
    }

    /// <summary>The folding hyper-parameters.</summary>
    public EsmFoldConfig Config { get; }

    /// <summary>Channels of the sequence state (the width of <see cref="WellKnown.FoldingSequenceStateOutput"/>).</summary>
    public int SequenceChannels => _sequenceChannels;

    private static float[] Floats(IReadOnlyDictionary<string, WeightInfo> weights, string name)
        => weights.TryGetValue(name, out var w) ? WeightValues.ReadFloats(w) : throw new InvalidDataException($"ESMFold: '{name}' is missing.");

    /// <summary>Folds one sequence.</summary>
    /// <param name="sequenceState">The graph's sequence state of the residues [L, C_s] (the special tokens' rows left out).</param>
    /// <param name="restypes">The residue types (AlphaFold order, 20 = unknown).</param>
    /// <param name="passes">Trunk passes (1 + recycles).</param>
    /// <param name="deviceTrunk">Runs the trunk blocks on the model's devices, or <see langword="null"/> for the host blocks.</param>
    /// <param name="cancellationToken">Checked between trunk blocks (between passes on a device).</param>
    /// <returns>Atom37 positions [L, 37, 3], per-atom pLDDT [L, 37] (0-1), pTM, predicted aligned error [L, L] (Å).</returns>
    public (float[] Atom37, float[] Plddt, float Ptm, float[] AlignedError) Run(float[] sequenceState, int[] restypes, int passes, DeviceFoldingTrunk? deviceTrunk,
        CancellationToken cancellationToken)
    {
        int n = restypes.Length;
        int cs = _sequenceChannels;
        int cz = _pairChannels;
        var s0 = (float[])sequenceState.Clone();
        for (int i = 0; i < n; i++)
        {
            FoldingMath.Add(_residueEmbedding.AsSpan(restypes[i] * cs, cs), s0.AsSpan(i * cs, cs));
        }

        if (deviceTrunk is not null)
        {
            return RunOnDevice(s0, restypes, passes, deviceTrunk, cancellationToken);
        }

        var recycleS = new float[n * cs];
        var recycleZ = new float[n * n * cz];
        var bins = new int[n * n];
        float[] atom14 = [];
        float[] state = [];
        for (int pass = 0; pass < passes; pass++)
        {
            var s = _recycleS.Apply(recycleS, n);
            FoldingMath.Add(s0, s);
            var z = _recycleZ.Apply(recycleZ, n * n);
            AddPairEmbeddings(z, bins, n);
            foreach (var block in _blocks.Value)
            {
                cancellationToken.ThrowIfCancellationRequested();
                block.Run(s, z, n);
            }

            var (pair, pairBias) = _structure.PairInputs(_toStructureZ.Apply(z, n * n), n);
            (atom14, state) = _structure.Run(_toStructureS.Apply(s, n), pair, pairBias, restypes);
            recycleS = s;
            recycleZ = z;
            if (pass + 1 < passes)
            {
                bins = Distogram(atom14, n);
            }
        }

        return (Atom37(atom14, restypes), Plddt(state, n), Ptm(recycleZ, n, out var alignedError), alignedError);
    }

    // The passes on the model's devices (#1920): the recycling embeddings, the trunk, trunk2sm, the structure module's pair inputs and the
    // aligned-error head run in the trunk graph; the host runs the structure module's blocks and the distogram between passes.
    private (float[] Atom37, float[] Plddt, float Ptm, float[] AlignedError) RunOnDevice(float[] s0, int[] restypes, int passes,
        DeviceFoldingTrunk deviceTrunk, CancellationToken cancellationToken)
    {
        int n = restypes.Length;
        deviceTrunk.Begin(s0, n);
        var bins = new int[n * n];
        float[] atom14 = [];
        float[] state = [];
        for (int pass = 0; pass < passes; pass++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            bool recycle = pass + 1 < passes;
            var (single, pair, pairBias) = deviceTrunk.Pass(bins, recycle);
            (atom14, state) = _structure.Run(single, pair, pairBias, restypes);
            if (recycle)
            {
                bins = Distogram(atom14, n);
            }
        }

        float ptm = deviceTrunk.Ptm(out var alignedError);
        return (Atom37(atom14, restypes), Plddt(state, n), ptm, alignedError);
    }

    // z += the recycled distogram embedding and the relative position embedding (diff = j − i clamped to ±bins, shifted by bins + 1).
    private void AddPairEmbeddings(float[] z, int[] bins, int n)
    {
        int cz = _pairChannels;
        int positionBins = Config.PositionBins;
        Parallel.For(0, n, i =>
        {
            for (int j = 0; j < n; j++)
            {
                var row = z.AsSpan((i * n + j) * cz, cz);
                FoldingMath.Add(_recycleDistogram.AsSpan(bins[i * n + j] * cz, cz), row);
                int offset = FoldingTrunkGraph.RelativePosition(i, j, positionBins);
                FoldingMath.Add(_positionEmbedding.AsSpan(offset * cz, cz), row);
            }
        });
    }

    // The recycling distogram: bins of the squared distances of the Cβ atoms inferred from N, CA, C (atom14 slots 0-2), 15 bins from 3.375 to 21.375 Å.
    private static int[] Distogram(float[] atom14, int n)
    {
        var cb = new float[n * 3];
        for (int i = 0; i < n; i++)
        {
            var atoms = atom14.AsSpan(i * Atoms14 * 3, 9);
            float bx = atoms[3] - atoms[0], by = atoms[4] - atoms[1], bz = atoms[5] - atoms[2];
            float cx = atoms[6] - atoms[3], cy = atoms[7] - atoms[4], cz = atoms[8] - atoms[5];
            float ax = by * cz - bz * cy, ay = bz * cx - bx * cz, az = bx * cy - by * cx;
            cb[i * 3] = -0.58273431f * ax + 0.56802827f * bx - 0.54067466f * cx + atoms[3];
            cb[i * 3 + 1] = -0.58273431f * ay + 0.56802827f * by - 0.54067466f * cy + atoms[4];
            cb[i * 3 + 2] = -0.58273431f * az + 0.56802827f * bz - 0.54067466f * cz + atoms[5];
        }

        var boundaries = new float[RecycleBins - 1];
        for (int b = 0; b < boundaries.Length; b++)
        {
            float edge = RecycleMinBin + (RecycleMaxBin - RecycleMinBin) * b / (boundaries.Length - 1);
            boundaries[b] = edge * edge;
        }

        var bins = new int[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float dx = cb[j * 3] - cb[i * 3], dy = cb[j * 3 + 1] - cb[i * 3 + 1], dz = cb[j * 3 + 2] - cb[i * 3 + 2];
                float d2 = dx * dx + dy * dy + dz * dz;
                int count = 0;
                foreach (float boundary in boundaries)
                {
                    count += d2 > boundary ? 1 : 0;
                }

                bins[i * n + j] = count;
            }
        }

        return bins;
    }

    private static float[] Atom37(float[] atom14, int[] restypes)
    {
        int n = restypes.Length;
        var atom37 = new float[n * Atoms37 * 3];
        for (int i = 0; i < n; i++)
        {
            int type = restypes[i];
            for (int a = 0; a < Atoms37; a++)
            {
                if (ResidueConstants.Atom37Mask[type * Atoms37 + a] == 0f)
                {
                    continue;
                }

                int from = ResidueConstants.Atom37ToAtom14[type * Atoms37 + a];
                atom14.AsSpan((i * Atoms14 + from) * 3, 3).CopyTo(atom37.AsSpan((i * Atoms37 + a) * 3, 3));
            }
        }

        return atom37;
    }

    // The pLDDT head on the last structure state: per residue and atom37 slot the expectation over 50 bins of [0, 1].
    private float[] Plddt(float[] state, int n)
    {
        var h = _lddtNorm.Apply(state, n);
        foreach (var linear in _lddt)
        {
            h = linear.Apply(h, n);
        }

        int bins = _lddt[^1].Outputs / Atoms37;
        var plddt = new float[n * Atoms37];
        for (int e = 0; e < plddt.Length; e++)
        {
            var logits = h.AsSpan(e * bins, bins);
            FoldingMath.Softmax(logits);
            float expected = 0;
            for (int b = 0; b < bins; b++)
            {
                expected += logits[b] * (b + 0.5f) / bins;
            }

            plddt[e] = expected;
        }

        return plddt;
    }

    // openfold's compute_tm and compute_predicted_aligned_error on ptm_head(z): 64 bins with centers 0.25, 0.75, ..., 31.75 Å.
    private float Ptm(float[] z, int n, out float[] alignedError)
    {
        var logits = _alignedError.Apply(z, n * n);
        var centers = FoldingTrunkGraph.AlignedErrorCenters();
        var weights = FoldingTrunkGraph.PtmWeights(n);
        var error = new float[n * n];
        var tm = new double[n];
        Parallel.For(0, n, i =>
        {
            double sum = 0;
            for (int j = 0; j < n; j++)
            {
                var row = logits.AsSpan((i * n + j) * AlignedErrorBins, AlignedErrorBins);
                FoldingMath.Softmax(row);
                double expected = 0, term = 0;
                for (int b = 0; b < AlignedErrorBins; b++)
                {
                    expected += row[b] * centers[b];
                    term += row[b] * weights[b];
                }

                error[i * n + j] = (float)expected;
                sum += term;
            }

            tm[i] = sum / (1e-8 + n);
        });

        alignedError = error;
        return (float)tm.Max();
    }
}
