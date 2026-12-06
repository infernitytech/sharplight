using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Bio;
using Sharplight.Studio.ViewModels.Inference;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Protein / DNA page on the real engine runtime with ESM-2 8M (<c>~/models/hf/esm2_t6_8M_UR50D</c>, facebook/esm2_t6_8M_UR50D, 30 MB; skipped
/// without it), on the CPU: the library calls the folder a bio-sequence model, and the four modes run end to end; and with ESMFold
/// (<c>~/models/hf/esmfold_v1</c>, facebook/esmfold_v1, 15.7 GB; skipped without its weights) the Structure mode folds a short peptide. tiny-random-evo (a random Evo 1 /
/// StripedHyena, artifact <c>models/tiny-random-evo-issue-1849.tar.gz</c> in <c>~/models/hf</c>) as the causal case: likelihood and variant scan (#1865).
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class BioPageRealTests
{
    // The N-terminus of human ubiquitin.
    private const string Ubiquitin = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";

    private static async Task<(RealStudioSession Session, BioPageViewModel Page)> OpenAsync()
    {
        string folder = RealStudioSession.Require("hf/esm2_t6_8M_UR50D/model.safetensors");
        folder = Path.GetDirectoryName(folder)!;
        string kind = ModelInspector.Inspect(folder).Kind;
        Assert.Equal(ModelKinds.BioSequence, kind);
        var session = new RealStudioSession();
        var device = session.Runtime.Devices.First(candidate => !candidate.IsGpu);
        await session.Runtime.LoadAsync(new ModelLoadRequest("esm2_t6_8M_UR50D", folder, new LoadSettings { DeviceId = device.Id }, [], Kind: kind), null,
            TestContext.Current.CancellationToken);
        var page = new BioPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.HasModel);
        await page.ModelProbe;
        return (session, page);
    }

    private static async Task RunAsync(BioPageViewModel page)
    {
        Assert.True(page.RunCommand.CanExecute(null), page.RunHint);
        page.RunCommand.Execute(null);
        var item = page.Queue.Items[^1];
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.True(item.Status == RunStatus.Completed, page.Notice);
    }

    [Fact]
    public async Task Esm2_EmbedsPredictsScansAndPredictsContacts()
    {
        var (session, page) = await OpenAsync();
        using var _ = session;
        Assert.StartsWith("protein · 320 dimensions", page.ModelInfo, StringComparison.Ordinal);

        // Embed: one 320-float mean and one row per residue.
        page.SequenceText = ">ubiquitin\n" + Ubiquitin;
        await RunAsync(page);
        Assert.Equal(320, page.Result!.EmbeddingLength);
        Assert.Equal(320, page.Result.Mean!.Length);
        Assert.All(page.Result.Mean, value => Assert.True(float.IsFinite(value)));
        Assert.Contains($"per-residue matrix {Ubiquitin.Length} × 320", page.ResultSummary, StringComparison.Ordinal);

        // Predict: three masked residues of a well-known protein; the reconstruction keeps the unmasked ones.
        page.SequenceText = Ubiquitin;
        foreach (int position in new[] { 30, 20, 10 })
        {
            page.SequenceCaret = position;
            page.InsertMaskCommand.Execute(null);
            page.SequenceText = page.SequenceText.Remove(position + "<mask>".Length, 1);
        }

        Assert.Equal(3, BioSequenceInput.Residues(page.SequenceText).Count(residue => residue == "<mask>"));
        await RunAsync(page);
        Assert.Equal(Ubiquitin.Length, page.MostLikelySequence.Length);
        Assert.Equal([11, 21, 31], page.MaskRows.Select(row => row.Position));
        int agree = Enumerable.Range(0, Ubiquitin.Length).Count(p => page.MostLikelySequence[p] == Ubiquitin[p]);
        Assert.True(agree >= Ubiquitin.Length - 10, $"{agree} of {Ubiquitin.Length} residues reconstructed");
        Assert.Equal((20, Ubiquitin.Length), (page.HeatMap!.Rows, page.HeatMap.Columns));
        for (int p = 0; p < Ubiquitin.Length; p++)
        {
            float sum = Enumerable.Range(0, 20).Sum(row => page.HeatMap.At(row, p));
            Assert.InRange(sum, 0.5f, 1.0001f);   // the rest is on the special and non-standard tokens
        }

        // Variant scan of every substitution in the first 20 residues, batched by position.
        string head = Ubiquitin[..20];
        page.SequenceText = head;
        page.ModeIndex = (int)BioMode.Scan;
        page.ScanAll = true;
        await RunAsync(page);
        Assert.Equal(20 * 19, page.Result!.Variants!.Count);
        var grid = page.Result.Grid!;
        for (int p = 0; p < head.Length; p++)
        {
            int wild = page.Result.Letters.IndexOf(head[p].ToString());
            Assert.Equal(0f, grid[p]![wild]);
            Assert.All(grid[p]!, score => Assert.True(score is { } value && float.IsFinite(value)));
        }

        // The scan agrees with the client's own scoring of a listed variant.
        var listed = page.Result.Variants.Single(variant => variant.Variant == "Q2E").Score;
        page.ScanAll = false;
        page.VariantsText = "Q2E";
        await RunAsync(page);
        Assert.Equal(listed, page.VariantRows.Single().Value, 4);

        // Contacts: a symmetric L × L map of probabilities (ESM-2 8M's agreement with transformers is BioSequenceReferenceTests' and BioSequenceApiRealTests').
        Assert.EndsWith("· contacts", page.ModelInfo, StringComparison.Ordinal);
        page.SequenceText = Ubiquitin;
        page.ModeIndex = (int)BioMode.Contacts;
        await RunAsync(page);
        var map = page.HeatMap!;
        Assert.True(map.Square);
        Assert.Equal((Ubiquitin.Length, Ubiquitin.Length), (map.Rows, map.Columns));
        for (int i = 0; i < Ubiquitin.Length; i++)
        {
            for (int j = 0; j < Ubiquitin.Length; j++)
            {
                Assert.InRange(map.At(i, j), 0f, 1f);
                Assert.Equal(map.At(i, j), map.At(j, i), 5);
            }
        }

        // The listed pairs are the map's most likely ones at least 6 apart.
        var lines = page.TopContactsText.Split('\n');
        Assert.Equal(BioPageViewModel.TopContactCount, lines.Length);
        float best = Enumerable.Range(0, Ubiquitin.Length).SelectMany(i => Enumerable.Range(i + 6, Math.Max(0, Ubiquitin.Length - i - 6)).Select(j => map.At(i, j))).Max();
        Assert.EndsWith(best.ToString("0.000", System.Globalization.CultureInfo.InvariantCulture), lines[0], StringComparison.Ordinal);
    }

    [Fact]
    public async Task Evo_IsABioModel_ScoresTheSequenceLikelihood_AndScansByLogLikelihoodRatio()
    {
        string folder = Path.GetDirectoryName(RealStudioSession.Require("hf/tiny-random-evo/model.safetensors"))!;
        string kind = ModelInspector.Inspect(folder).Kind;
        Assert.Equal(ModelKinds.BioSequence, kind);
        using var session = new RealStudioSession();
        var device = session.Runtime.Devices.First(candidate => !candidate.IsGpu);
        await session.Runtime.LoadAsync(new ModelLoadRequest("tiny-random-evo", folder, new LoadSettings { DeviceId = device.Id }, [], Kind: kind), null,
            TestContext.Current.CancellationToken);
        var page = new BioPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.HasModel);
        await page.ModelProbe;
        // The task model may still be loading at the first probe; the probe of its Ready state replaces it.
        await page.ModelProbe;
        Assert.True(page.IsCausal);
        page.ModeIndex = (int)BioMode.Likelihood;
        Assert.StartsWith("dna · ", page.ModelInfo, StringComparison.Ordinal);

        page.SequenceText = ">fragment\nACGTACGTTAGCCGATAGGC";
        await RunAsync(page);
        Assert.Equal(19, page.Result!.ScoredTokens);
        double logLikelihood = page.Result.LogLikelihood!.Value;
        Assert.True(double.IsFinite(logLikelihood) && logLikelihood < 0, $"log-likelihood {logLikelihood}");
        Assert.Contains("19 scored tokens", page.LikelihoodText, StringComparison.Ordinal);

        page.ModeIndex = (int)BioMode.Scan;
        page.VariantsText = "A1G, C2T";
        await RunAsync(page);
        Assert.Equal("log-likelihood-ratio", page.Result!.Method);
        Assert.Equal(2, page.VariantRows.Count);
    }

    [Fact]
    public async Task Esmfold_FoldsAPeptide_InTheStructureMode()
    {
        // The Trp-cage miniprotein TC5b (PDB 1L2Y): 20 residues, a short α-helix.
        const string TrpCage = "NLYIQWLKDGGPSSGRPPPS";
        string folder = Path.Combine(RealStudioSession.Home, "models", "hf", "esmfold_v1");
        Assert.SkipUnless(Sharplight.Tests.ModelFiles.HasWeights(folder), "hf/esmfold_v1 weights not found");
        string kind = ModelInspector.Inspect(folder).Kind;
        Assert.Equal(ModelKinds.ProteinStructure, kind);
        using var session = new RealStudioSession();
        var device = session.Runtime.Devices.First(candidate => !candidate.IsGpu);
        await session.Runtime.LoadAsync(new ModelLoadRequest("esmfold_v1", folder, new LoadSettings { DeviceId = device.Id }, [], Kind: kind), null,
            TestContext.Current.CancellationToken);
        var page = new BioPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.HasModel);
        await page.ModelProbe;
        Assert.True(page.IsStructureModel);
        Assert.True(page.IsStructureMode);
        Assert.StartsWith("protein structure", page.ModelInfo, StringComparison.Ordinal);

        // One trunk pass (agreement with transformers is ProteinStructureReferenceTests' and BioStructureApiRealTests').
        page.Recycles = 0;
        page.SequenceText = ">trp-cage\n" + TrpCage;
        await RunAsync(page);
        var trace = page.Structure!;
        Assert.Equal(TrpCage.Length, trace.Count);
        Assert.All(trace.Positions, value => Assert.True(float.IsFinite(value)));
        for (int i = 1; i < trace.Count; i++)
        {
            float dx = trace.Positions[3 * i] - trace.Positions[3 * (i - 1)];
            float dy = trace.Positions[(3 * i) + 1] - trace.Positions[(3 * i) - 2];
            float dz = trace.Positions[(3 * i) + 2] - trace.Positions[(3 * i) - 1];
            Assert.InRange(MathF.Sqrt((dx * dx) + (dy * dy) + (dz * dz)), 3.5f, 4.1f);   // consecutive Cα atoms are 3.8 Å apart
        }

        Assert.All(trace.Plddt, value => Assert.InRange(value, 0f, 100f));
        Assert.InRange(page.Result!.Ptm!.Value, 0f, 1f);
        Assert.InRange(page.Result.MeanPlddt!.Value, 0f, 100f);
        var map = page.HeatMap!;
        Assert.True(map.Square && map.Reversed);
        Assert.Equal((TrpCage.Length, TrpCage.Length), (map.Rows, map.Columns));
        Assert.All(map.Values, value => Assert.True(value >= 0 && float.IsFinite(value)));
        Assert.Contains("ATOM", page.Result.Pdb, StringComparison.Ordinal);
    }
}
