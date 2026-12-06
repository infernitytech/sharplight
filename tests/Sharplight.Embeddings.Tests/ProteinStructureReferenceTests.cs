using System.Text.Json;
using Sharplight.Bio;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// ESMFold (facebook/esmfold_v1) through <see cref="IProteinStructurePredictor"/> against transformers' EsmForProteinFolding.infer (Fixtures/esmfold_v1.json
/// from Fixtures/make_esmfold_reference.py, float32 on the CPU, default recycles): atom positions (RMSD over the atoms each residue has, Cα RMSD — no
/// superposition, both start from identity frames), per-atom pLDDT, pTM, the predicted aligned error and the PDB's atom records. Skipped when the
/// checkpoint is missing (~/models/hf/esmfold_v1, 8.4 GB).
/// </summary>
public class ProteinStructureReferenceTests
{
    private const string Model = "esmfold_v1";

    public static TheoryData<string, string> Rows => new()
    {
        { "hf", "cpu" }, { "hf", "vulkan" }, { "slm", "cpu" },
    };

    private static IProteinStructurePredictor Load(string format, string device)
    {
        string? package = format == "slm" ? Path.Combine(Path.GetTempPath(), $"sharplight-{Model}.slm") : null;
        return LoadedModels.Get($"fold/{Model}/{format}", Env.Device(device), () =>
        {
            if (package is not null && !File.Exists(package))
            {
                TestHost.Packages.Convert(Env.Hf(Model), package);
            }

            return TestHost.Load<IProteinStructurePredictor>(package ?? Env.Hf(Model), Env.Device(device));
        }, package).Client;
    }

    [Theory, MemberData(nameof(Rows))]
    public async Task MatchesTransformers(string format, string device)
    {
        Env.Init();
        Env.RequireModel(Env.Hf(Model));
        _ = Env.Device(device);
        var reference = Env.Reference(Model);
        var folder = Load(format, device);
        var ct = TestContext.Current.CancellationToken;
        Assert.Equal(3, folder.DefaultRecycles);
        var single = new Errors();
        var recycled = new Errors();
        foreach (var entry in reference.GetProperty("sequences").EnumerateArray())
        {
            string sequence = entry.GetProperty("sequence").GetString()!;
            var mask = entry.GetProperty("atom37_mask").EnumerateArray().SelectMany(Env.Floats).ToArray();
            using (var structure = await folder.PredictStructureAsync(sequence, new ProteinStructureOptions { Recycles = 0 }, ct))
            {
                Assert.Equal(mask, structure.AtomMask.ToArray());
                single.Add(structure, entry.GetProperty("no_recycles"), mask);
            }

            using (var structure = await folder.PredictStructureAsync(sequence, cancellationToken: ct))
            {
                recycled.Add(structure, entry, mask);
                // The PDB: the same atom records (names, residues, order) as transformers' output_to_pdb.
                Assert.Equal(AtomRecords(entry.GetProperty("pdb").GetString()!), AtomRecords(structure.ToPdb()));
            }
        }

        string summary = $"one pass: {single}; 3 recycles: {recycled}";
        TestContext.Current.TestOutputHelper?.WriteLine(summary);
        Env.Summary[$"esmfold {format} {device}"] = summary;
        bool cpu = device == "cpu";
        // One trunk pass: float32 rounding only (CPU: 0.01 Å, pLDDT 0.1).
        Assert.True(single.Rmsd < (cpu ? 0.05 : 0.3), $"one pass: atom RMSD {single.Rmsd:F4} Å");
        Assert.True(single.Plddt < (cpu ? 0.5 : 3), $"one pass: max pLDDT error {single.Plddt:F3}");
        Assert.True(single.Ptm < (cpu ? 5e-3 : 3e-2), $"one pass: pTM error {single.Ptm:E2}");
        Assert.True(single.AlignedError < (cpu ? 0.1 : 1), $"one pass: max aligned error error {single.AlignedError:F3} Å");
        // Recycling feeds back distogram bins of the predicted Cβ distances: a distance at a bin edge flips with rounding differences and moves
        // low-confidence regions (the 33-residue peptide: pLDDT 58), so the recycled structures are compared on Cα and the scores only.
        Assert.True(recycled.CaRmsd < 1.0, $"3 recycles: Cα RMSD {recycled.CaRmsd:F4} Å");
        Assert.True(recycled.MeanPlddt < 0.5, $"3 recycles: mean pLDDT error {recycled.MeanPlddt:F3}");
        Assert.True(recycled.Ptm < 5e-3, $"3 recycles: pTM error {recycled.Ptm:E2}");
    }

    [Fact]
    public async Task RejectsTooLongAndEmptySequences()
    {
        Env.Init();
        Env.RequireModel(Env.Hf(Model));
        var folder = Load("hf", "cpu");
        var ct = TestContext.Current.CancellationToken;
        await Assert.ThrowsAsync<ArgumentException>(() => folder.PredictStructureAsync("  ", cancellationToken: ct));
        await Assert.ThrowsAsync<ArgumentException>(() => folder.PredictStructureAsync(new string('A', folder.MaxSequenceLength + 1), cancellationToken: ct));
    }

    // The worst errors over the sequences.
    private sealed class Errors
    {
        public double Rmsd { get; private set; }

        public double CaRmsd { get; private set; }

        public double Plddt { get; private set; }

        public double MeanPlddt { get; private set; }

        public double Ptm { get; private set; }

        public double AlignedError { get; private set; }

        public void Add(ProteinStructure structure, JsonElement expected, float[] mask)
        {
            var positions = expected.GetProperty("positions").EnumerateArray().SelectMany(r => r.EnumerateArray()).SelectMany(a => a.EnumerateArray())
                .Select(v => v.GetSingle()).ToArray();
            var plddt = expected.GetProperty("plddt").EnumerateArray().SelectMany(Env.Floats).ToArray();
            var pae = expected.GetProperty("pae").EnumerateArray().SelectMany(Env.Floats).ToArray();
            int n = structure.Length;
            var actual = structure.AtomPositions.Span;
            double squared = 0, caSquared = 0, atoms = 0, plddtSum = 0, expectedSum = 0;
            for (int slot = 0; slot < n * 37; slot++)
            {
                if (mask[slot] == 0)
                {
                    continue;
                }

                double d = 0;
                for (int e = 0; e < 3; e++)
                {
                    double diff = actual[slot * 3 + e] - positions[slot * 3 + e];
                    d += diff * diff;
                }

                squared += d;
                atoms++;
                caSquared += slot % 37 == 1 ? d : 0;
                Plddt = Math.Max(Plddt, Math.Abs(structure.AtomPlddt.Span[slot] - 100 * plddt[slot]));
                plddtSum += structure.AtomPlddt.Span[slot];
                expectedSum += 100 * plddt[slot];
            }

            Rmsd = Math.Max(Rmsd, Math.Sqrt(squared / atoms));
            CaRmsd = Math.Max(CaRmsd, Math.Sqrt(caSquared / n));
            MeanPlddt = Math.Max(MeanPlddt, Math.Abs(plddtSum - expectedSum) / atoms);
            Assert.Equal(expectedSum / atoms, structure.MeanPlddt, 0.01 + MeanPlddt);
            Ptm = Math.Max(Ptm, Math.Abs(structure.Ptm - expected.GetProperty("ptm").GetDouble()));
            for (int e = 0; e < pae.Length; e++)
            {
                AlignedError = Math.Max(AlignedError, Math.Abs(structure.PredictedAlignedError.Span[e] - pae[e]));
            }
        }

        public override string ToString()
            => $"rmsd={Rmsd:F4} caRmsd={CaRmsd:F4} plddtErr={Plddt:F3} meanPlddtErr={MeanPlddt:F3} ptmErr={Ptm:E2} paeErr={AlignedError:F3}";
    }

    // ATOM records up to the coordinates (serial, atom name, residue name, chain, residue number).
    private static List<string> AtomRecords(string pdb)
        => [.. pdb.Split('\n').Where(l => l.StartsWith("ATOM", StringComparison.Ordinal)).Select(l => l[..26])];
}
