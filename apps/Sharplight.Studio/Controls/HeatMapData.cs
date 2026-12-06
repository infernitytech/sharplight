namespace Sharplight.Studio.Controls;

/// <summary>
/// The cells of a <see cref="HeatMap"/>: one column per sequence position, one row per letter, row-major values (<see cref="float.NaN"/> is an empty cell).
/// A diverging map colours negative values with the low colour and positive ones with the high colour, scaled by <see cref="Limit"/>; a sequential one
/// colours values from 0 to <see cref="Limit"/> with the high colour. A <see cref="Square"/> map is residue × residue (a contact map): the row labels are
/// the residues too, the cells shrink to fit long sequences and the axes carry position numbers.
/// </summary>
/// <param name="RowLabels">The row labels (letters), top to bottom.</param>
/// <param name="ColumnLabels">The column labels (the residue at each position), left to right.</param>
/// <param name="Values">The values, <c>Values[row * columns + column]</c>.</param>
/// <param name="Marks">Per column the row drawn with an outline (the wild-type or input residue), or -1.</param>
/// <param name="Limit">The value of full colour (the largest magnitude of a diverging map).</param>
/// <param name="Diverging">Whether negative values are coloured with the low colour.</param>
/// <param name="Square">Whether rows and columns are both the sequence's positions (a residue × residue map).</param>
/// <param name="Reversed">Whether a sequential map colours small values strongest (an error map such as the predicted aligned error: 0 is full colour, <see cref="Limit"/> and above faint).</param>
internal sealed record HeatMapData(IReadOnlyList<string> RowLabels, IReadOnlyList<string> ColumnLabels, float[] Values, int[] Marks, float Limit, bool Diverging, bool Square = false,
    bool Reversed = false)
{
    /// <summary>Number of rows.</summary>
    public int Rows => RowLabels.Count;

    /// <summary>Number of columns.</summary>
    public int Columns => ColumnLabels.Count;

    /// <summary>The value at (<paramref name="row"/>, <paramref name="column"/>).</summary>
    /// <param name="row">The row.</param>
    /// <param name="column">The column.</param>
    public float At(int row, int column) => Values[(row * Columns) + column];
}
