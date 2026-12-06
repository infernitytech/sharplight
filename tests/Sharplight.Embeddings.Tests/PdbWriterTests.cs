using System.Text.Json;
using Sharplight.Bio;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// The ESMFold host-side helpers: <see cref="PdbWriter"/> against transformers' openfold <c>protein.to_pdb</c> (Fixtures/pdb_writer_reference.json from
/// Fixtures/make_pdb_writer_reference.py) and spot checks of <see cref="ResidueConstants"/> against the openfold tables.
/// </summary>
public class PdbWriterTests
{
    private static float[] Floats(JsonElement e) => e.EnumerateArray().Select(v => v.GetSingle()).ToArray();

    [Fact]
    public void WritesTheSamePdbAsOpenFold()
    {
        JsonElement r = Env.Reference("pdb_writer_reference");
        int[] restypes = r.GetProperty("restypes").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        int[] numbers = r.GetProperty("residue_numbers").EnumerateArray().Select(v => v.GetInt32()).ToArray();

        string pdb = PdbWriter.Write(restypes, Floats(r.GetProperty("positions")), Floats(r.GetProperty("mask")), Floats(r.GetProperty("bfactors")), numbers);

        Assert.Equal(r.GetProperty("pdb").GetString(), pdb);
    }

    [Fact]
    public void ResidueConstantsMatchOpenFold()
    {
        Assert.Equal(20, ResidueConstants.RestypeIndex('X'));
        Assert.Equal(20, ResidueConstants.RestypeIndex('B'));
        Assert.Equal(0, ResidueConstants.RestypeIndex('A'));
        Assert.Equal(0, ResidueConstants.RestypeIndex('a'));
        Assert.Equal(19, ResidueConstants.RestypeIndex('V'));
        Assert.Equal(37, ResidueConstants.AtomTypes.Length);
        Assert.Equal(21, ResidueConstants.ResidueNames3.Length);
        Assert.Equal("UNK", ResidueConstants.ResidueNames3[20]);
        Assert.Equal(21 * 8 * 4 * 4, ResidueConstants.DefaultFrames.Length);
        Assert.Equal(21 * 14 * 3, ResidueConstants.Atom14RigidGroupPositions.Length);

        // ARG (1), rigid group 2 (psi frame): rows [-0.35907093, 0.9333103, 0, -0.524], ...
        int frame = ((1 * 8) + 2) * 16;
        Assert.Equal(-0.35907093f, ResidueConstants.DefaultFrames[frame]);
        Assert.Equal(0.9333103f, ResidueConstants.DefaultFrames[frame + 1]);
        Assert.Equal(-0.524f, ResidueConstants.DefaultFrames[frame + 3]);
        Assert.Equal(1.362f, ResidueConstants.DefaultFrames[frame + 7]);

        // ARG atom14 slot 5 (CG): rigid group 4, position (0.616, 1.39, 0).
        int pos = ((1 * 14) + 5) * 3;
        Assert.Equal(4, ResidueConstants.Atom14ToRigidGroup[(1 * 14) + 5]);
        Assert.Equal(0.616f, ResidueConstants.Atom14RigidGroupPositions[pos]);
        Assert.Equal(1.39f, ResidueConstants.Atom14RigidGroupPositions[pos + 1]);
        Assert.Equal(0f, ResidueConstants.Atom14RigidGroupPositions[pos + 2]);
    }
}
