using System.Text.Json;
using Sharplight.Bio;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// ESMFold (facebook/esmfold_v1) through <see cref="IProteinStructurePredictor"/> against transformers' EsmForProteinFolding.infer (Fixtures/esmfold_v1.json
/// from Fixtures/make_esmfold_reference.py, float32 on the CPU, default recycles): atom positions (RMSD over the atoms each residue has, Cα RMSD — no
/// superposition, both start from identity frames; the recycled rows also after superposition, #2162), per-atom pLDDT, pTM, the predicted aligned error and the PDB's atom records. Skipped when the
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
        // low-confidence regions (the 33-residue peptide: pLDDT 58), so the recycled structures are compared on Cα and the scores only. The
        // changes also turn the whole chain a little (no superposition: Cα errors that grow smoothly along a confident chain), more on GPUs
        // (#2162: RTX 5090 CUDA 1.18 Å, RTX 4090 CUDA 0.61, Vulkan 0.82), so the bound is on the superposed Cα RMSD (CPU 0.15 Å, RTX 4090
        // CUDA 0.21, Vulkan 0.54) and the plain one only catches gross frame errors.
        Assert.True(recycled.SuperposedCaRmsd < 1.0, $"3 recycles: superposed Cα RMSD {recycled.SuperposedCaRmsd:F4} Å");
        Assert.True(recycled.CaRmsd < 2.0, $"3 recycles: Cα RMSD {recycled.CaRmsd:F4} Å");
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

    [Fact]
    public void SuperposedRmsdIgnoresRigidMotion()
    {
        var random = new Random(7);
        int n = 40;
        var a = new double[n * 3];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = random.NextDouble() * 20 - 10;
        }

        // A rotation of 50° about (1, 2, 3) and a translation: superposed RMSD 0, the plain RMSD large.
        double angle = 50 * Math.PI / 180, norm = Math.Sqrt(14), x = 1 / norm, y = 2 / norm, z = 3 / norm, c = Math.Cos(angle), s = Math.Sin(angle);
        double[,] r =
        {
            { c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s },
            { y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s },
            { z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c) },
        };
        var b = new double[n * 3];
        var noisy = new double[n * 3];
        double noise = 0;
        for (int i = 0; i < n; i++)
        {
            for (int e = 0; e < 3; e++)
            {
                b[i * 3 + e] = r[e, 0] * a[i * 3] + r[e, 1] * a[i * 3 + 1] + r[e, 2] * a[i * 3 + 2] + (e + 1) * 5;
                double d = i % 2 == 0 ? 0.3 : -0.3;
                noisy[i * 3 + e] = a[i * 3 + e] + (e == i % 3 ? d : 0);
                noise += e == i % 3 ? d * d : 0;
            }
        }

        Assert.True(SuperposedRmsd(a, b) < 1e-6, $"{SuperposedRmsd(a, b)}");
        Assert.True(SuperposedRmsd(b, a) < 1e-6, $"{SuperposedRmsd(b, a)}");
        // Alternating offsets on one axis per point: the superposition cannot remove much of them.
        Assert.InRange(SuperposedRmsd(noisy, a), 0.8 * Math.Sqrt(noise / n), Math.Sqrt(noise / n) + 1e-9);
    }

    // The worst errors over the sequences.
    private sealed class Errors
    {
        public double Rmsd { get; private set; }

        public double CaRmsd { get; private set; }

        public double SuperposedCaRmsd { get; private set; }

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
            var ca = new double[n * 3];
            var caExpected = new double[n * 3];
            for (int r = 0; r < n; r++)
            {
                for (int e = 0; e < 3; e++)
                {
                    ca[r * 3 + e] = actual[(r * 37 + 1) * 3 + e];
                    caExpected[r * 3 + e] = positions[(r * 37 + 1) * 3 + e];
                }
            }

            SuperposedCaRmsd = Math.Max(SuperposedCaRmsd, SuperposedRmsd(ca, caExpected));
            MeanPlddt = Math.Max(MeanPlddt, Math.Abs(plddtSum - expectedSum) / atoms);
            Assert.Equal(expectedSum / atoms, structure.MeanPlddt, 0.01 + MeanPlddt);
            Ptm = Math.Max(Ptm, Math.Abs(structure.Ptm - expected.GetProperty("ptm").GetDouble()));
            for (int e = 0; e < pae.Length; e++)
            {
                AlignedError = Math.Max(AlignedError, Math.Abs(structure.PredictedAlignedError.Span[e] - pae[e]));
            }
        }

        public override string ToString()
            => $"rmsd={Rmsd:F4} caRmsd={CaRmsd:F4} superposedCaRmsd={SuperposedCaRmsd:F4} plddtErr={Plddt:F3} meanPlddtErr={MeanPlddt:F3} ptmErr={Ptm:E2} paeErr={AlignedError:F3}";
    }

    /// <summary>
    /// RMSD of two point sets [n, 3] after the optimal rigid superposition (Horn's quaternion method: the largest eigenvalue of the 4 × 4 matrix
    /// built from the cross-covariance of the centred sets).
    /// </summary>
    internal static double SuperposedRmsd(double[] a, double[] b)
    {
        int n = a.Length / 3;
        Span<double> ca = stackalloc double[3];
        Span<double> cb = stackalloc double[3];
        for (int i = 0; i < n; i++)
        {
            for (int e = 0; e < 3; e++)
            {
                ca[e] += a[i * 3 + e] / n;
                cb[e] += b[i * 3 + e] / n;
            }
        }

        var m = new double[3, 3];
        double g = 0;
        for (int i = 0; i < n; i++)
        {
            for (int r = 0; r < 3; r++)
            {
                double x = a[i * 3 + r] - ca[r];
                g += x * x;
                double y = b[i * 3 + r] - cb[r];
                g += y * y;
                for (int c = 0; c < 3; c++)
                {
                    m[r, c] += x * (b[i * 3 + c] - cb[c]);
                }
            }
        }

        double sxx = m[0, 0], sxy = m[0, 1], sxz = m[0, 2], syx = m[1, 0], syy = m[1, 1], syz = m[1, 2], szx = m[2, 0], szy = m[2, 1], szz = m[2, 2];
        double[,] k =
        {
            { sxx + syy + szz, syz - szy, szx - sxz, sxy - syx },
            { syz - szy, sxx - syy - szz, sxy + syx, szx + sxz },
            { szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy },
            { sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz },
        };
        double lambda = LargestEigenvalue(k);
        return Math.Sqrt(Math.Max(0, g - 2 * lambda) / n);
    }

    // The largest eigenvalue of a symmetric 4 × 4 matrix (cyclic Jacobi rotations; overwrites k).
    private static double LargestEigenvalue(double[,] k)
    {
        for (int sweep = 0; sweep < 50; sweep++)
        {
            double off = 0;
            for (int p = 0; p < 4; p++)
            {
                for (int q = p + 1; q < 4; q++)
                {
                    off += k[p, q] * k[p, q];
                }
            }

            if (off < 1e-24)
            {
                break;
            }

            for (int p = 0; p < 4; p++)
            {
                for (int q = p + 1; q < 4; q++)
                {
                    if (k[p, q] == 0)
                    {
                        continue;
                    }

                    double theta = (k[q, q] - k[p, p]) / (2 * k[p, q]);
                    double t = Math.Sign(theta == 0 ? 1 : theta) / (Math.Abs(theta) + Math.Sqrt(theta * theta + 1));
                    double c = 1 / Math.Sqrt(t * t + 1), s = t * c;
                    for (int r = 0; r < 4; r++)
                    {
                        double kp = k[r, p], kq = k[r, q];
                        k[r, p] = c * kp - s * kq;
                        k[r, q] = s * kp + c * kq;
                    }

                    for (int r = 0; r < 4; r++)
                    {
                        double kp = k[p, r], kq = k[q, r];
                        k[p, r] = c * kp - s * kq;
                        k[q, r] = s * kp + c * kq;
                    }
                }
            }
        }

        return Math.Max(Math.Max(k[0, 0], k[1, 1]), Math.Max(k[2, 2], k[3, 3]));
    }

    // ATOM records up to the coordinates (serial, atom name, residue name, chain, residue number).
    private static List<string> AtomRecords(string pdb)
        => [.. pdb.Split('\n').Where(l => l.StartsWith("ATOM", StringComparison.Ordinal)).Select(l => l[..26])];
}
