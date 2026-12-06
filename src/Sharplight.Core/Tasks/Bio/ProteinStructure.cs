namespace Sharplight.Bio;

/// <summary>
/// A predicted protein structure (<see cref="IProteinStructurePredictor.PredictStructureAsync"/>): per residue the coordinates of AlphaFold's 37 heavy
/// atom slots (<see cref="AtomNames"/>; slots a residue type does not have are zero and masked out), the per-atom confidence (pLDDT, 0-100), the
/// predicted aligned error between residues and the pTM score. <see cref="AtomPositions"/>, <see cref="AtomMask"/>, <see cref="AtomPlddt"/> and
/// <see cref="PredictedAlignedError"/> are borrowed views of pooled buffers the structure owns, valid until <see cref="Dispose"/>.
/// </summary>
public sealed class ProteinStructure : IDisposable
{
    private const int Slots = 37;
    private const int AlphaCarbon = 1;

    private readonly PooledBuffer<float> _positions;
    private readonly PooledBuffer<float> _mask;
    private readonly PooledBuffer<float> _plddt;
    private readonly PooledBuffer<float> _alignedError;
    private readonly int[] _restypes;

    /// <summary>Creates a structure over its buffers (all disposed by <see cref="Dispose"/>).</summary>
    /// <param name="sequence">The folded sequence (one upper-case letter per residue).</param>
    /// <param name="positions">Atom coordinates [L, 37, 3] in Å.</param>
    /// <param name="mask">1 for the atom slots the residue type has, else 0 [L, 37].</param>
    /// <param name="plddt">Per-atom pLDDT [L, 37], 0-100.</param>
    /// <param name="alignedError">Predicted aligned error [L, L] in Å.</param>
    /// <param name="ptm">The pTM score.</param>
    /// <exception cref="ArgumentException">The lengths do not fit together.</exception>
    public ProteinStructure(string sequence, PooledBuffer<float> positions, PooledBuffer<float> mask, PooledBuffer<float> plddt, PooledBuffer<float> alignedError, float ptm)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        ArgumentNullException.ThrowIfNull(positions);
        ArgumentNullException.ThrowIfNull(mask);
        ArgumentNullException.ThrowIfNull(plddt);
        ArgumentNullException.ThrowIfNull(alignedError);
        int n = sequence.Length;
        if (positions.Length != n * Slots * 3 || mask.Length != n * Slots || plddt.Length != n * Slots || alignedError.Length != (long)n * n)
        {
            throw new ArgumentException($"The buffers do not fit a structure of {n} residues.", nameof(positions));
        }

        Sequence = sequence;
        _positions = positions;
        _mask = mask;
        _plddt = plddt;
        _alignedError = alignedError;
        _restypes = [.. sequence.Select(ResidueConstants.RestypeIndex)];
        Ptm = ptm;
        double sum = 0, count = 0;
        var m = mask.Span;
        var p = plddt.Span;
        for (int e = 0; e < m.Length; e++)
        {
            sum += p[e] * m[e];
            count += m[e];
        }

        MeanPlddt = count > 0 ? (float)(sum / count) : 0f;
    }

    /// <summary>The names of the 37 atom slots per residue (AlphaFold's <c>atom_types</c>: N, CA, C, CB, O, CG, ...).</summary>
    public static IReadOnlyList<string> AtomNames => ResidueConstants.AtomTypes;

    /// <summary>The folded sequence, one upper-case letter per residue (letters outside the 20 standard residues folded as unknown residues).</summary>
    public string Sequence { get; }

    /// <summary>Number of residues.</summary>
    public int Length => Sequence.Length;

    /// <summary>The predicted TM score (0-1) of the whole structure.</summary>
    public float Ptm { get; }

    /// <summary>The mean pLDDT (0-100) over every atom the residues have.</summary>
    public float MeanPlddt { get; }

    /// <summary>Atom coordinates [L, 37, 3] in Å: a borrowed view, valid until <see cref="Dispose"/>.</summary>
    public ReadOnlyMemory<float> AtomPositions => View(_positions);

    /// <summary>1 for the atom slots each residue type has, else 0 [L, 37]: a borrowed view, valid until <see cref="Dispose"/>.</summary>
    public ReadOnlyMemory<float> AtomMask => View(_mask);

    /// <summary>Per-atom pLDDT [L, 37] (0-100; also set for absent slots, which <see cref="AtomMask"/> marks): a borrowed view, valid until <see cref="Dispose"/>.</summary>
    public ReadOnlyMemory<float> AtomPlddt => View(_plddt);

    /// <summary>
    /// The predicted aligned error [L, L] in Å: entry (i, j) is the expected position error of residue j when the prediction and the true structure
    /// are aligned on residue i. A borrowed view, valid until <see cref="Dispose"/>.
    /// </summary>
    public ReadOnlyMemory<float> PredictedAlignedError => View(_alignedError);

    /// <summary>The pLDDT (0-100) of residue <paramref name="i"/>: that of its Cα atom.</summary>
    /// <param name="i">The 0-based residue.</param>
    public float ResiduePlddt(int i)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(i);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(i, Length);
        return AtomPlddt.Span[i * Slots + AlphaCarbon];
    }

    /// <summary>
    /// The structure as a PDB file (one model, chain A, residues numbered from 1, the pLDDT as B-factor; the layout of openfold's <c>to_pdb</c>, which
    /// transformers' <c>EsmForProteinFolding.output_to_pdb</c> writes).
    /// </summary>
    public string ToPdb()
    {
        var numbers = Enumerable.Range(1, Length).ToArray();
        return PdbWriter.Write(_restypes, AtomPositions.Span, AtomMask.Span, AtomPlddt.Span, numbers);
    }

    /// <summary>Whether <see cref="Dispose"/> ran.</summary>
    public bool IsDisposed => _positions.IsDisposed;

    private ReadOnlyMemory<float> View(PooledBuffer<float> buffer)
    {
        ObjectDisposedException.ThrowIf(buffer.IsDisposed, this);
        return buffer.Memory;
    }

    /// <summary>Returns the buffers to their pool. Idempotent.</summary>
    public void Dispose()
    {
        _positions.Dispose();
        _mask.Dispose();
        _plddt.Dispose();
        _alignedError.Dispose();
    }
}
