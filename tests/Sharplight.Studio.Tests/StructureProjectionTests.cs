using System.Numerics;
using Avalonia;
using Avalonia.Media;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Tests.Fakes;

namespace Sharplight.Studio.Tests;

/// <summary>The geometry of the Bio page's structure view (centring, projection, depth order, picking), its pLDDT colours and the PDB Cα reader.</summary>
public sealed class StructureProjectionTests
{
    // Four residues around the origin: two on the x axis, two on the z axis (radius 4 Å).
    private static readonly float[] s_cross = [-3, 0, 0, 3, 0, 0, 0, 0, 4, 0, 0, -4];

    private static readonly Size s_view = new(400, 400);

    [Fact]
    public void Projection_CentresAndFitsTheTrace()
    {
        float[] shifted = [.. s_cross.Select((value, index) => value + (index % 3 == 1 ? 10f : 0f))];
        var projection = new StructureProjection(shifted);
        Assert.Equal(4, projection.Count);
        Assert.Equal(4f, projection.Radius);
        Assert.Equal(45, projection.Scale(s_view, 1), 6);   // 45 % of 400 px over 4 Å
        Assert.Equal(90, projection.Scale(s_view, 2), 6);

        var (left, depth) = projection.ProjectResidue(0, Matrix4x4.Identity, s_view, 1);
        Assert.Equal(new Point(200 - 135, 200), left);
        Assert.Equal(0, depth);
        Assert.Equal(new Point(200 + 135, 200), projection.ProjectResidue(1, Matrix4x4.Identity, s_view, 1).Point);
        Assert.Equal(4, projection.ProjectResidue(2, Matrix4x4.Identity, s_view, 1).Depth, 6);
    }

    [Fact]
    public void Rotation_TurnsAroundTheVerticalAxis_ThenTilts()
    {
        var projection = new StructureProjection(s_cross);
        // A quarter turn brings +x to the back (−z) and +z to the right.
        var quarter = StructureProjection.Rotation(90, 0);
        var (point, depth) = projection.ProjectResidue(1, quarter, s_view, 1);
        Assert.Equal(200, point.X, 4);
        Assert.Equal(-3, depth, 4);
        Assert.Equal(200 + (4 * 45), projection.ProjectResidue(2, quarter, s_view, 1).Point.X, 4);

        // A tilt of 90° brings the front (+z) down the screen, as a downward drag pulls it.
        var tilt = StructureProjection.Rotation(0, 90);
        Assert.Equal(200 + (4 * 45), projection.ProjectResidue(2, tilt, s_view, 1).Point.Y, 4);
    }

    [Fact]
    public void Segments_AreSortedBackToFront_AndPickingTakesTheNearestResidue()
    {
        var projection = new StructureProjection(s_cross);
        var segments = projection.Project(Matrix4x4.Identity, s_view, 1);
        // Mean depths: 0-1 → 0, 1-2 → 2, 2-3 → 0.
        Assert.Equal([0, 2, 1], segments.Select(segment => segment.Index));
        Assert.Equal(2, segments[^1].Depth, 6);
        Assert.Equal(projection.ProjectResidue(1, Matrix4x4.Identity, s_view, 1).Point, segments[^1].Start);

        // Residues 2 and 3 both project onto the centre: the nearer one is picked.
        Assert.Equal(2, projection.ResidueAt(new Point(201, 199), 5, Matrix4x4.Identity, s_view, 1));
        Assert.Equal(3, projection.ResidueAt(new Point(201, 199), 5, StructureProjection.Rotation(180, 0), s_view, 1));
        Assert.Null(projection.ResidueAt(new Point(10, 10), 5, Matrix4x4.Identity, s_view, 1));
        Assert.Empty(new StructureProjection([1, 2, 3]).Project(Matrix4x4.Identity, s_view, 1));
    }

    [Fact]
    public void PrincipalAxes_PutTheLongestExtentAlongX()
    {
        // A helix along z (as the fake ESMFold folds it): after the alignment it runs along x, its centroid and its bond lengths unchanged.
        var helix = new float[30 * 3];
        for (int i = 0; i < 30; i++)
        {
            var (x, y, z) = FakeProteinStructurePredictor.AlphaCarbon(i);
            (helix[3 * i], helix[(3 * i) + 1], helix[(3 * i) + 2]) = (x, y, z);
        }

        var aligned = StructureProjection.AlignToPrincipalAxes(helix);
        float Extent(float[] values, int axis) => Enumerable.Range(0, 30).Max(i => values[(3 * i) + axis]) - Enumerable.Range(0, 30).Min(i => values[(3 * i) + axis]);
        Assert.True(Extent(aligned, 0) > 40, $"{Extent(aligned, 0)}");
        Assert.True(Extent(aligned, 1) < 6 && Extent(aligned, 2) < 6);
        for (int axis = 0; axis < 3; axis++)
        {
            Assert.Equal(Enumerable.Range(0, 30).Average(i => helix[(3 * i) + axis]), Enumerable.Range(0, 30).Average(i => aligned[(3 * i) + axis]), 3);
        }

        float Bond(float[] values, int i) => new Vector3(values[3 * i] - values[3 * (i - 1)], values[(3 * i) + 1] - values[(3 * i) - 2], values[(3 * i) + 2] - values[(3 * i) - 1]).Length();
        Assert.All(Enumerable.Range(1, 29), i => Assert.Equal(Bond(helix, i), Bond(aligned, i), 3));

        // A straight line has no second axis: the alignment still gives a rotation.
        float[] line = [0, 0, 0, 0, 0, 1, 0, 0, 2];
        var straight = StructureProjection.AlignToPrincipalAxes(line);
        Assert.Equal(2, Extent3(straight, 0), 3);
        Assert.Equal(0, Extent3(straight, 1), 3);
        Assert.Equal(0, Extent3(straight, 2), 3);
        float Extent3(float[] values, int axis) => Enumerable.Range(0, 3).Max(i => values[(3 * i) + axis]) - Enumerable.Range(0, 3).Min(i => values[(3 * i) + axis]);
    }

    [Fact]
    public void Plddt_UsesAlphaFoldsColours()
    {
        Assert.Equal(Color.Parse("#0053D6"), StructureView.ColorOf(95));
        Assert.Equal(Color.Parse("#65CBF3"), StructureView.ColorOf(90));
        Assert.Equal(Color.Parse("#65CBF3"), StructureView.ColorOf(70.5f));
        Assert.Equal(Color.Parse("#FFDB13"), StructureView.ColorOf(55));
        Assert.Equal(Color.Parse("#FF7D45"), StructureView.ColorOf(50));
        Assert.Equal(Color.Parse("#FF7D45"), StructureView.ColorOf(12));
    }

    [Fact]
    public async Task PdbReader_ReadsTheAlphaCarbonsOfTheEnginesPdb()
    {
        var predictor = new FakeProteinStructurePredictor();
        using var structure = await predictor.PredictStructureAsync("MKTAY", cancellationToken: TestContext.Current.CancellationToken);
        var trace = PdbAlphaCarbons.Read(structure.ToPdb());
        Assert.Equal(15, trace.Length);
        for (int i = 0; i < 5; i++)
        {
            var (x, y, z) = FakeProteinStructurePredictor.AlphaCarbon(i);
            Assert.Equal(x, trace[3 * i], 3);
            Assert.Equal(y, trace[(3 * i) + 1], 3);
            Assert.Equal(z, trace[(3 * i) + 2], 3);
        }

        Assert.Empty(PdbAlphaCarbons.Read("HEADER\nEND\n"));
        Assert.Throws<InvalidDataException>(() => PdbAlphaCarbons.Read("ATOM      2  CA  MET A   1      xx.xxx   2.000   3.000  1.00 90.00           C\n"));
    }
}
