using Sharplight.Bio;
using Sharplight.Models;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Bio;
using Sharplight.Studio.ViewModels.Inference;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Protein / DNA page over a fake ESM model and a fake ESMFold model: the sequence input, the five modes, the heat maps, the structure view, the exports,
/// the history and the library kinds.
/// </summary>
public sealed class BioPageTests
{
    private const string Fasta = ">sp|P0|TEST Test protein\nmktay iakqr\nQISF*\n>second\nAAAA\n";

    private static FakeModel Esm(TestServices services, out FakeBioSequenceModel client)
    {
        client = new FakeBioSequenceModel();
        var model = new FakeModel("esm2_t6_8M_UR50D") { Kind = ModelKinds.BioSequence };
        model.Clients[typeof(IBioSequenceModel)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static FakeModel Evo(TestServices services, out FakeBioSequenceModel client)
    {
        // Evo: a causal DNA model without a mask token or contact head.
        client = new FakeBioSequenceModel { IsCausal = true, Alphabet = "dna", PredictsContacts = false, MaxSequenceLength = 8 };
        var model = new FakeModel("evo-1-8k-base") { Kind = ModelKinds.BioSequence };
        model.Clients[typeof(IBioSequenceModel)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static FakeModel Esmfold(TestServices services, out FakeProteinStructurePredictor client)
    {
        client = new FakeProteinStructurePredictor();
        var model = new FakeModel("esmfold_v1") { Kind = ModelKinds.ProteinStructure };
        model.Clients[typeof(IProteinStructurePredictor)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static async Task<BioPageViewModel> OpenAsync(TestServices services)
    {
        var page = new BioPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelProbe;
        return page;
    }

    private static async Task RunAsync(BioPageViewModel page)
    {
        Assert.True(page.RunCommand.CanExecute(null), page.RunHint);
        page.RunCommand.Execute(null);
        await page.Queue.Items[^1].Completion.WaitAsync(TestContext.Current.CancellationToken);
    }

    private static string Export(TestServices services, string name)
    {
        string path = services.Directory + "/" + name;
        services.Platform.SaveTo = path;
        return path;
    }

    [Fact]
    public void Input_TakesTheFirstFastaRecord_AndCleansIt()
    {
        var (name, sequence) = BioSequenceInput.Parse(Fasta);
        Assert.Equal("sp|P0|TEST Test protein", name);
        Assert.Equal("MKTAYIAKQRQISF", sequence);
        Assert.Equal(("", "MK<mask>AY"), BioSequenceInput.Parse("mk <mask>\r\nay\n"));
        Assert.Equal(["M", "K", "<mask>", "A", "Y"], BioSequenceInput.Residues("MK<mask>AY"));
        Assert.Equal(["K2R", "A4G:Y5F", "Q9E"], BioSequenceInput.Variants("K2R, A4G:Y5F\nQ9E;"));
        Assert.Equal("ACDEFGHIKLMNPQRSTVWY", string.Concat(BioSequenceInput.Letters("protein", [])));
        Assert.Equal(["A", "C", "G", "T"], BioSequenceInput.Letters("dna", ["A", "C", "G", "T", "N"]));
    }

    [Fact]
    public async Task Hints_FollowTheModelTheSequenceAndTheMode()
    {
        using var services = new TestServices();
        var empty = await OpenAsync(services);
        Assert.Contains("Load a protein / DNA model", empty.RunHint, StringComparison.Ordinal);

        Esm(services, out var client);
        client.MaxSequenceLength = 12;
        var page = await OpenAsync(services);
        Assert.Equal("protein · 4 dimensions · up to 10 residues · contacts", page.ModelInfo);
        Assert.Contains("Paste a sequence", page.RunHint, StringComparison.Ordinal);
        page.SequenceText = "MKTAYIAKQRQ";
        Assert.Contains("at most 10", page.RunHint, StringComparison.Ordinal);
        page.SequenceText = "MK<mask>AY";
        Assert.Equal("5 residues · 1 masked", page.SequenceSummary);
        Assert.True(page.RunCommand.CanExecute(null));
        page.ModeIndex = (int)BioMode.Scan;
        Assert.Contains("without mask tokens", page.RunHint, StringComparison.Ordinal);
        page.SequenceText = "MKTAY";
        Assert.Contains("Enter variants", page.RunHint, StringComparison.Ordinal);
        page.ScanAll = true;
        Assert.Equal("", page.RunHint);
        Assert.Equal("Score", page.RunText);
    }

    [Fact]
    public async Task File_ReadsTheFirstRecord_OrRefusesAFileWithoutASequence()
    {
        using var services = new TestServices();
        var page = await OpenAsync(services);
        string path = services.Directory + "/p.fasta";
        await File.WriteAllTextAsync(path, Fasta, TestContext.Current.CancellationToken);
        Assert.True(await page.SetFileAsync(path));
        Assert.Equal(">sp|P0|TEST Test protein\nMKTAYIAKQRQISF", page.SequenceText);
        Assert.Equal("sp|P0|TEST Test protein · 14 residues", page.SequenceSummary);

        await File.WriteAllTextAsync(path, ">empty\n", TestContext.Current.CancellationToken);
        Assert.False(await page.SetFileAsync(path));
        Assert.Contains("holds no sequence", page.Notice, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Embed_ShowsTheVector_CopiesAndExportsItAndTheResidueMatrix()
    {
        using var services = new TestServices();
        Esm(services, out _);
        var page = await OpenAsync(services);
        page.SequenceText = Fasta;
        await RunAsync(page);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        Assert.True(page.HasEmbedding);
        Assert.True(page.HasResidueRows);
        Assert.Equal("[14.0000, 1.0000, 2.0000, 3.0000]", page.EmbeddingPreview);
        Assert.Contains("embedding length 4", page.ResultSummary, StringComparison.Ordinal);
        Assert.Contains("per-residue matrix 14 × 4", page.ResultSummary, StringComparison.Ordinal);

        await page.CopyVectorCommand.ExecuteAsync(null);
        Assert.Equal("14, 1, 2, 3", services.Platform.Copied.Single());

        string vector = Export(services, "vector.csv");
        await page.ExportVectorCommand.ExecuteAsync(null);
        Assert.Equal("e0,e1,e2,e3\n14,1,2,3\n", await File.ReadAllTextAsync(vector, TestContext.Current.CancellationToken));

        string csv = Export(services, "residues.csv");
        await page.ExportResiduesCsvCommand.ExecuteAsync(null);
        var lines = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(15, lines.Length);
        Assert.Equal("position,residue,e0,e1,e2,e3", lines[0]);
        Assert.Equal("2,K,1,1.5,0,0", lines[2]);

        string npy = Export(services, "residues.npy");
        await page.ExportResiduesNpyCommand.ExecuteAsync(null);
        var (values, rows, columns) = NpyMatrix.Read(await File.ReadAllBytesAsync(npy, TestContext.Current.CancellationToken));
        Assert.Equal((14, 4), (rows, columns));
        Assert.Equal(13.5f, values[(13 * 4) + 1]);
        Assert.Equal(0, (10 + BitConverter.ToUInt16(await File.ReadAllBytesAsync(npy, TestContext.Current.CancellationToken), 8)) % 64);

        Assert.Equal(["bio.json", "embedding.csv", "residues.npy"], Assert.Single(page.Gallery.Items).Files.Select(file => file.Name).Order());
    }

    [Fact]
    public async Task Predict_FillsTheMasks_AndDrawsTheProbabilityHeatMap()
    {
        using var services = new TestServices();
        Esm(services, out var client);
        var page = await OpenAsync(services);
        page.SequenceText = "MKAY";
        page.SequenceCaret = 2;
        page.InsertMaskCommand.Execute(null);
        Assert.Equal("MK<mask>AY", page.SequenceText);
        Assert.Equal(8, page.SequenceCaret);
        Assert.True(page.IsPredictMode);
        Assert.Equal("Predict", page.RunText);
        await RunAsync(page);

        Assert.Equal("MK<mask>AY", client.Predicted.Single());
        Assert.Equal("MKLAY", page.MostLikelySequence);
        var mask = Assert.Single(page.MaskRows);
        Assert.Equal(3, mask.Position);
        Assert.Equal("L", mask.Best);
        Assert.StartsWith("L 80.0 % · ", mask.Candidates, StringComparison.Ordinal);
        var map = page.HeatMap!;
        Assert.Equal(20, map.Rows);
        Assert.Equal(["M", "K", "·", "A", "Y"], map.ColumnLabels);
        Assert.False(map.Diverging);
        int l = map.RowLabels.ToList().IndexOf("L");
        Assert.Equal(0.8f, map.At(l, 2), 4);
        Assert.Equal(map.RowLabels.ToList().IndexOf("K"), map.Marks[1]);
        Assert.Equal(-1, map.Marks[2]);

        string csv = Export(services, "prediction.csv");
        await page.ExportCsvCommand.ExecuteAsync(null);
        var lines = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.StartsWith("position,input,most_likely,p_A,p_C,", lines[0], StringComparison.Ordinal);
        Assert.StartsWith("3,<mask>,L,", lines[3], StringComparison.Ordinal);
        Assert.Equal(6, lines.Length);
    }

    [Fact]
    public async Task Scan_ScoresTheListedVariants_AndExportsThem()
    {
        using var services = new TestServices();
        Esm(services, out var client);
        var page = await OpenAsync(services);
        page.SequenceText = "MKTAYIAKQR";
        page.ModeIndex = (int)BioMode.Scan;
        page.VariantsText = "K2R, A4G:Y5F";
        page.Panel.Parameters.Single(parameter => parameter.Key == "method").Deserialize("wild-type");
        await RunAsync(page);

        Assert.Equal(["K2R", "A4G:Y5F"], client.ScoreCalls.Single());
        Assert.Equal(BioVariantScoring.WildTypeMarginal, client.ScoreOptions.Single()!.Method);
        Assert.Equal(["K2R", "A4G:Y5F"], page.VariantRows.Select(row => row.Variant));
        Assert.Equal("+0.700", page.VariantRows[0].Score);
        Assert.Equal("-1.300", page.VariantRows[1].Score);
        Assert.True(page.VariantRows[1].IsDeleterious);
        Assert.False(page.HasHeatMap);
        Assert.Contains("wild-type marginals · 2 variants", page.ResultSummary, StringComparison.Ordinal);

        string csv = Export(services, "variants.csv");
        await page.ExportCsvCommand.ExecuteAsync(null);
        var lines = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("variant,score", lines[0]);
        Assert.Equal(["K2R", "A4G:Y5F"], lines[1..].Select(line => line.Split(',')[0]));
        Assert.Equal([0.7, -1.3], lines[1..].Select(line => Math.Round(double.Parse(line.Split(',')[1], System.Globalization.CultureInfo.InvariantCulture), 6)));
    }

    [Fact]
    public async Task Scan_ShowsAModelErrorInTheNotice()
    {
        using var services = new TestServices();
        Esm(services, out _);
        var page = await OpenAsync(services);
        page.SequenceText = "MKTAY";
        page.ModeIndex = (int)BioMode.Scan;
        page.VariantsText = "A2G";
        await RunAsync(page);

        Assert.Equal(RunStatus.Failed, page.Queue.Items[0].Status);
        Assert.Equal("Variant 'A2G': residue 2 is 'K', not 'A'.", page.Notice);
        Assert.False(page.HasResult);
        Assert.NotNull(page.History.Items.Single().Record.Error);
    }

    [Fact]
    public async Task ScanAll_ScoresEverySubstitution_InPositionGroups_AndDrawsTheScoreGrid()
    {
        using var services = new TestServices();
        Esm(services, out var client);
        var page = await OpenAsync(services);
        string sequence = string.Concat(Enumerable.Repeat("MKTAYIAKQRX", 30));   // 330 residues; X is no standard amino acid
        page.SequenceText = sequence;
        page.ModeIndex = (int)BioMode.Scan;
        page.ScanAll = true;
        await RunAsync(page);

        int perCall = BioPageViewModel.ScanChunk(330);
        Assert.Equal(24, perCall);
        Assert.Equal((300 + perCall - 1) / perCall, client.ScoreCalls.Count);
        Assert.All(client.ScoreCalls, call => Assert.True(call.Count <= perCall * 19));
        Assert.Equal(300 * 19, client.ScoreCalls.Sum(call => call.Count));
        Assert.Equal(BioVariantScoring.MaskedMarginal, client.ScoreOptions[0]!.Method);

        var map = page.HeatMap!;
        Assert.True(map.Diverging);
        Assert.Equal((20, 330), (map.Rows, map.Columns));
        int r = map.RowLabels.ToList().IndexOf("R");
        int k = map.RowLabels.ToList().IndexOf("K");
        Assert.Equal(0.7f, map.At(r, 1), 4);      // K2R
        Assert.Equal(0f, map.At(k, 1));          // the wild type
        Assert.Equal(k, map.Marks[1]);
        Assert.True(float.IsNaN(map.At(r, 10)));  // X11: not scanned
        Assert.Equal(-1, map.Marks[10]);
        Assert.Contains("5,700 substitutions", page.ResultSummary, StringComparison.Ordinal);

        string csv = Export(services, "scan.csv");
        await page.ExportCsvCommand.ExecuteAsync(null);
        var lines = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("variant,position,wild_type,mutant,score", lines[0]);
        Assert.Equal(1 + (300 * 19), lines.Length);
        Assert.StartsWith("M1A,1,M,A,", lines[1], StringComparison.Ordinal);

        // Wild-type marginals read every score from one pass: one call.
        client.ScoreCalls.Clear();
        page.Panel.Parameters.Single(parameter => parameter.Key == "method").Deserialize("wild-type");
        await RunAsync(page);
        Assert.Single(client.ScoreCalls);
    }

    [Fact]
    public async Task Contacts_DrawsTheSquareMap_ListsTheTopPairs_AndExportsThem()
    {
        using var services = new TestServices();
        Esm(services, out var client);
        var page = await OpenAsync(services);
        Assert.EndsWith("· contacts", page.ModelInfo, StringComparison.Ordinal);
        page.SequenceText = ">p1\nMKTAYIAKQR";
        page.ModeIndex = (int)BioMode.Contacts;
        Assert.True(page.IsContactsMode);
        Assert.Equal("Predict contacts", page.RunText);
        await RunAsync(page);

        Assert.Equal("MKTAYIAKQR", client.ContactCalls.Single());
        Assert.True(page.HasContacts);
        Assert.False(page.HasScan);
        Assert.Contains("contact map 10 × 10", page.ResultSummary, StringComparison.Ordinal);
        var map = page.HeatMap!;
        Assert.True(map.Square);
        Assert.False(map.Diverging);
        Assert.Equal((10, 10), (map.Rows, map.Columns));
        Assert.Equal(["M", "K", "T", "A", "Y", "I", "A", "K", "Q", "R"], map.ColumnLabels);
        Assert.Equal(map.ColumnLabels, map.RowLabels);
        Assert.Equal(1f, map.At(3, 3));
        Assert.Equal(0.25f, map.At(1, 4), 5);
        Assert.All(map.Marks, mark => Assert.Equal(-1, mark));

        // 1 / (1 + |i − j|): the best pairs ≥ 6 apart are the |i − j| = 6 ones in position order, then |i − j| = 7.
        var lines = page.TopContactsText.Split('\n');
        Assert.Equal(10, lines.Length);
        Assert.Equal("M1 – A7         0.143", lines[0]);
        Assert.StartsWith("K2 – K8 ", lines[1], StringComparison.Ordinal);
        Assert.StartsWith("M1 – K8 ", lines[4], StringComparison.Ordinal);

        string csv = Export(services, "contacts.csv");
        await page.ExportCsvCommand.ExecuteAsync(null);
        var rows = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("i,residue_i,j,residue_j,probability", rows[0]);
        Assert.Equal(1 + 45, rows.Length);
        Assert.Equal("1,M,2,K,0.5", rows[1]);

        string npy = Export(services, "contacts.npy");
        await page.ExportContactsNpyCommand.ExecuteAsync(null);
        var (values, height, width) = NpyMatrix.Read(await File.ReadAllBytesAsync(npy, TestContext.Current.CancellationToken));
        Assert.Equal((10, 10), (height, width));
        Assert.Equal(0.5f, values[(2 * 10) + 3]);
        Assert.Equal(["bio.json", "contacts.npy"], Assert.Single(page.Gallery.Items).Files.Select(file => file.Name).Order());
        Assert.All(client.ContactMaps, contactMap => Assert.True(contactMap.IsDisposed));

        // The history brings the map back from contacts.npy.
        var reopened = new BioPageViewModel(services.Services, new FakeNavigator());
        reopened.History.RestoreCommand.Execute(reopened.History.Items.Single());
        Assert.True(reopened.IsContactsMode);
        Assert.True(reopened.HasContacts);
        Assert.Equal(0.25f, reopened.HeatMap!.At(1, 4), 5);
        Assert.Equal(page.TopContactsText, reopened.TopContactsText);
    }

    [Fact]
    public async Task Contacts_NeedAContactHead()
    {
        using var services = new TestServices();
        Esm(services, out var client);
        client.PredictsContacts = false;
        var page = await OpenAsync(services);
        Assert.DoesNotContain("contacts", page.ModelInfo, StringComparison.Ordinal);
        page.SequenceText = "MKTAY";
        Assert.True(page.RunCommand.CanExecute(null));
        page.ModeIndex = (int)BioMode.Contacts;
        Assert.Contains("no contact head", page.RunHint, StringComparison.Ordinal);
        Assert.False(page.RunCommand.CanExecute(null));
    }

    [Fact]
    public async Task Contacts_CancelReturnsAtOnce_AndDisposesTheLateMap()
    {
        using var services = new TestServices();
        Esm(services, out var client);
        client.ContactGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var page = await OpenAsync(services);
        page.SequenceText = "MKTAYIAKQR";
        page.ModeIndex = (int)BioMode.Contacts;
        page.RunCommand.Execute(null);
        var item = page.Queue.Items[^1];
        while (client.ContactCalls.Count == 0)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(page.IsRunning);
        page.CancelCommand.Execute(null);
        await item.Completion.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Cancelled, item.Status);
        Assert.False(page.HasResult);

        client.ContactGate.SetResult();
        var deadline = DateTime.UtcNow.AddSeconds(10);
        while ((client.ContactMaps.Count == 0 || !client.ContactMaps[0].IsDisposed) && DateTime.UtcNow < deadline)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(Assert.Single(client.ContactMaps).IsDisposed);
        Assert.False(page.HasResult);
    }

    [Fact]
    public void HeatMap_SquareMapsShrinkTheirCells_AndNumberTheAxes()
    {
        var small = new HeatMapData(["A", "B"], ["A", "B"], [1, 0.5f, 0.5f, 1], [-1, -1], 1, Diverging: false, Square: true);
        Assert.Equal(HeatMap.CellSize, HeatMap.CellOf(small));
        var labels = Enumerable.Repeat("A", 1120).ToList();
        var large = new HeatMapData(labels, labels, new float[1120 * 1120], new int[1120], 1, Diverging: false, Square: true);
        Assert.Equal(1, HeatMap.CellOf(large));
        var mid = new HeatMapData(labels[..280], labels[..280], new float[280 * 280], new int[280], 1, Diverging: false, Square: true);
        Assert.Equal(2, HeatMap.CellOf(mid));
        Assert.Equal(20, HeatMap.AxisStep(2));
        Assert.Equal(50, HeatMap.AxisStep(1));
        Assert.Equal(5, HeatMap.AxisStep(HeatMap.CellSize));
        var (left, top) = HeatMap.Origin(mid);
        Assert.Equal((10, 3), HeatMap.CellAt(mid, new Avalonia.Point(left + (3 * 2) + 0.5, top + (10 * 2) + 0.5)));
        Assert.Null(HeatMap.CellAt(mid, new Avalonia.Point(left - 1, top + 1)));
    }

    [Fact]
    public async Task Structure_FoldsShowsTheTraceThePaeAndTheScores_ExportsAndRestores()
    {
        using var services = new TestServices();
        Esmfold(services, out var client);
        var page = await OpenAsync(services);
        Assert.Equal("protein structure · up to 1,022 residues · 3 recycles by default", page.ModelInfo);
        Assert.True(page.IsStructureModel);
        Assert.False(page.IsSequenceModel);
        Assert.True(page.IsStructureMode);
        Assert.Equal("Predict structure", page.RunText);
        Assert.Equal(3, page.Recycles);
        page.Recycles = 1;
        page.SequenceText = ">p1\nMKTAYIAKQR";
        await RunAsync(page);

        Assert.Equal(("MKTAYIAKQR", 1), Assert.Single(client.Calls));
        Assert.True(page.HasStructure);
        Assert.False(page.HasContacts);
        var trace = page.Structure!;
        Assert.Equal(10, trace.Count);
        for (int i = 0; i < 10; i++)
        {
            var (x, y, z) = FakeProteinStructurePredictor.AlphaCarbon(i);
            Assert.Equal(x, trace.Positions[3 * i], 3);
            Assert.Equal(y, trace.Positions[(3 * i) + 1], 3);
            Assert.Equal(z, trace.Positions[(3 * i) + 2], 3);
            Assert.Equal(FakeProteinStructurePredictor.PlddtOf(i), trace.Plddt[i]);
        }

        Assert.Equal(["M", "K", "T", "A", "Y", "I", "A", "K", "Q", "R"], trace.Residues);
        Assert.Equal(FakeProteinStructurePredictor.Ptm, page.Result!.Ptm);
        Assert.Equal(71f, page.Result.MeanPlddt!.Value, 3);   // (95 + 85 + 75 + 65 + 55 + 45 + 35 + 95 + 85 + 75) / 10
        Assert.Equal("p1 · 10 residues · mean pLDDT 71.0 · pTM 0.750 · 1 recycle", page.ResultSummary);

        // The PAE heat map: square, reversed (0 Å is the strongest colour), |i − j| Å.
        var map = page.HeatMap!;
        Assert.True(map.Square);
        Assert.True(map.Reversed);
        Assert.Equal(BioPageViewModel.AlignedErrorLimit, map.Limit);
        Assert.Equal(5f, map.At(2, 7));
        Assert.Equal(0f, map.At(4, 4));
        var colour = Avalonia.Media.Colors.Blue;
        Assert.True(HeatMap.ColorOf(map, 0, colour, colour).A > HeatMap.ColorOf(map, 20, colour, colour).A);
        Assert.StartsWith("Predicted aligned error (Å)", page.HeatMapCaption, StringComparison.Ordinal);

        string pdb = Export(services, "p1.pdb");
        await page.ExportPdbCommand.ExecuteAsync(null);
        string pdbText = await File.ReadAllTextAsync(pdb, TestContext.Current.CancellationToken);
        Assert.Contains("ATOM", pdbText, StringComparison.Ordinal);
        Assert.Equal(30, PdbAlphaCarbons.Read(pdbText).Length);

        string pae = Export(services, "p1-pae.npy");
        await page.ExportAlignedErrorNpyCommand.ExecuteAsync(null);
        var (values, height, width) = NpyMatrix.Read(await File.ReadAllBytesAsync(pae, TestContext.Current.CancellationToken));
        Assert.Equal((10, 10), (height, width));
        Assert.Equal(5f, values[(2 * 10) + 7]);

        string csv = Export(services, "p1-plddt.csv");
        await page.ExportCsvCommand.ExecuteAsync(null);
        var rows = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(["position,residue,plddt", "1,M,95", "2,K,85"], rows[..3]);
        Assert.Equal(11, rows.Length);

        Assert.Equal(["bio.json", "pae.npy", "structure.pdb"], Assert.Single(page.Gallery.Items).Files.Select(file => file.Name).Order());
        Assert.All(client.Structures, structure => Assert.True(structure.IsDisposed));

        // The history brings the trace back from structure.pdb and the map from pae.npy.
        var reopened = new BioPageViewModel(services.Services, new FakeNavigator());
        reopened.History.RestoreCommand.Execute(reopened.History.Items.Single());
        Assert.True(reopened.IsStructureMode);
        Assert.True(reopened.HasStructure);
        Assert.Equal(1, reopened.Recycles);
        Assert.Equal(trace.Positions, reopened.Structure!.Positions);
        Assert.Equal(trace.Plddt, reopened.Structure.Plddt);
        Assert.Equal(5f, reopened.HeatMap!.At(2, 7));
        Assert.Equal(page.ResultSummary, reopened.ResultSummary);
    }

    [Fact]
    public async Task Structure_ModesFollowTheModelKind()
    {
        using var services = new TestServices();
        Esm(services, out _);
        var fold = Esmfold(services, out var folder);
        folder.MaxSequenceLength = 5;
        var page = await OpenAsync(services);
        Assert.False(page.IsStructureModel);
        page.SequenceText = "MKTAY";
        page.ModeIndex = (int)BioMode.Structure;
        Assert.Contains("needs a protein structure model (ESMFold", page.RunHint, StringComparison.Ordinal);
        Assert.False(page.RunCommand.CanExecute(null));

        // A structure model has only the Structure mode.
        page.ModeIndex = (int)BioMode.Embed;
        page.SelectModel(fold);
        await page.ModelProbe;
        Assert.True(page.IsStructureModel);
        Assert.True(page.IsStructureMode);
        Assert.True(page.RunCommand.CanExecute(null), page.RunHint);
        page.ModeIndex = (int)BioMode.Contacts;
        Assert.Contains("predicts protein structures only", page.RunHint, StringComparison.Ordinal);
        page.ModeIndex = (int)BioMode.Structure;
        page.SequenceText = "MKTAYI";
        Assert.Contains("at most 5", page.RunHint, StringComparison.Ordinal);
        page.SequenceText = "MK<mask>A";
        Assert.Contains("without mask tokens", page.RunHint, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Structure_CancelReturnsAtOnce_AndDisposesTheLateStructure()
    {
        using var services = new TestServices();
        Esmfold(services, out var client);
        client.Gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var page = await OpenAsync(services);
        page.SequenceText = "MKTAYIAKQR";
        page.RunCommand.Execute(null);
        var item = page.Queue.Items[^1];
        while (client.Calls.Count == 0)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(page.IsRunning);
        page.CancelCommand.Execute(null);
        await item.Completion.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
        Assert.Equal(RunStatus.Cancelled, item.Status);
        Assert.False(page.HasResult);

        client.Gate.SetResult();
        var deadline = DateTime.UtcNow.AddSeconds(10);
        while ((client.Structures.Count == 0 || !client.Structures[0].IsDisposed) && DateTime.UtcNow < deadline)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(Assert.Single(client.Structures).IsDisposed);
        Assert.False(page.HasResult);
        Assert.Empty(page.History.Items);
    }

    [Fact]
    public async Task History_RestoresTheResultTheSequenceAndTheMode()
    {
        using var services = new TestServices();
        Esm(services, out _);
        var page = await OpenAsync(services);
        page.SequenceText = ">p1\nMKTAY";
        await RunAsync(page);
        page.ModeIndex = (int)BioMode.Scan;
        page.ScanAll = true;
        await RunAsync(page);

        var reopened = new BioPageViewModel(services.Services, new FakeNavigator());
        Assert.Equal(2, reopened.History.Items.Count);
        reopened.History.RestoreCommand.Execute(reopened.History.Items.Single(item => item.Record.Input["mode"] == "embed"));
        Assert.True(reopened.HasEmbedding);
        Assert.True(reopened.HasResidueRows);
        Assert.Equal(">p1\nMKTAY", reopened.SequenceText);
        Assert.True(reopened.IsEmbedMode);

        reopened.History.RestoreCommand.Execute(reopened.History.Items.Single(item => item.Record.Input["mode"] == "scan"));
        Assert.True(reopened.IsScanMode);
        Assert.True(reopened.ScanAll);
        Assert.Equal(5, reopened.HeatMap!.Columns);
    }

    [Fact]
    public void HeatMap_ColoursByMagnitude_AndFindsTheCellUnderThePointer()
    {
        var data = new HeatMapData(["A", "C"], ["M", "K", "T"], [0.5f, -1f, float.NaN, 0, 1, 0.25f], [0, 1, -1], 1, Diverging: true);
        var low = Avalonia.Media.Colors.Red;
        var high = Avalonia.Media.Colors.Blue;
        Assert.Equal(low.R, HeatMap.ColorOf(data, -1f, low, high).R);
        Assert.Equal(255, HeatMap.ColorOf(data, -1f, low, high).A);
        Assert.Equal(high.B, HeatMap.ColorOf(data, 0.5f, low, high).B);
        Assert.True(HeatMap.ColorOf(data, 0.25f, low, high).A < HeatMap.ColorOf(data, 0.5f, low, high).A);
        Assert.Equal(0, HeatMap.ColorOf(data, float.NaN, low, high).A);
        Assert.Equal((1, 2), HeatMap.CellAt(data, new Avalonia.Point(22 + (2 * HeatMap.CellSize) + 3, 30 + HeatMap.CellSize + 3)));
        Assert.Null(HeatMap.CellAt(data, new Avalonia.Point(5, 40)));
        Assert.Null(HeatMap.CellAt(data, new Avalonia.Point(22 + (3 * HeatMap.CellSize) + 1, 35)));
    }

    [Theory]
    [InlineData("""{"architectures":["EsmForMaskedLM"],"model_type":"esm","hidden_size":320,"vocab_size":33}""", ModelKinds.BioSequence)]
    [InlineData("""{"model_type":"esm","hidden_size":320}""", ModelKinds.BioSequence)]
    [InlineData("""{"architectures":["EsmForProteinFolding"],"model_type":"esm","is_folding_model":true}""", ModelKinds.ProteinStructure)]
    [InlineData("""{"architectures":["EsmForProteinFolding"],"model_type":"esm"}""", ModelKinds.ProteinStructure)]
    [InlineData("""{"architectures":["EsmForSequenceClassification"],"model_type":"esm"}""", ModelKinds.TextGeneration)]
    public void Inspector_RecognizesEsm2Folders(string config, string kind)
    {
        using var directory = new TempDir();
        string root = directory.File("esm2_t6_8M_UR50D");
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, "config.json"), config);
        File.WriteAllBytes(Path.Combine(root, "model.safetensors"), [0]);

        Assert.Equal(kind, ModelInspector.Inspect(root).Kind);
    }
    [Fact]
    public async Task Causal_OffersLikelihoodInsteadOfMaskedModes_AndScoresTheSequence()
    {
        using var services = new TestServices();
        Evo(services, out var client);
        var page = new BioPageViewModel(services.Services, new FakeNavigator());
        page.ModeIndex = (int)BioMode.Predict;
        await page.ActivateAsync();
        await page.ModelProbe;

        // No special tokens around a DNA sequence: the whole length limit is bases.
        Assert.Equal("dna · 4 dimensions · up to 8 residues · causal", page.ModelInfo);
        Assert.True(page.IsCausal);
        Assert.False(page.IsMasked);
        Assert.True(page.IsLikelihoodMode);
        Assert.Equal("Score sequence", page.RunText);
        page.ModeIndex = (int)BioMode.Contacts;
        page.SequenceText = ">chr1 fragment\nACGTACGT";
        Assert.Contains("causal DNA model", page.RunHint, StringComparison.Ordinal);
        page.ModeIndex = (int)BioMode.Likelihood;
        Assert.Equal("", page.RunHint);
        await RunAsync(page);

        Assert.Equal(["ACGTACGT"], client.LikelihoodCalls);
        Assert.True(page.HasLikelihood);
        Assert.Equal("log-likelihood -9.7041 · mean -1.3863 per token (7 scored tokens)", page.LikelihoodText);
        Assert.Contains("sequence log-likelihood", page.ResultSummary, StringComparison.Ordinal);
        string csv = Export(services, "likelihood.csv");
        await page.ExportCsvCommand.ExecuteAsync(null);
        var lines = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("name,tokens,scored_tokens,log_likelihood,mean_log_likelihood", lines[0]);
        Assert.StartsWith("chr1 fragment,8,7,-9.704", lines[1], StringComparison.Ordinal);

        // The history restores it.
        var reopened = new BioPageViewModel(services.Services, new FakeNavigator());
        reopened.History.RestoreCommand.Execute(reopened.History.Items.Single());
        Assert.True(reopened.IsLikelihoodMode);
        Assert.Equal(page.LikelihoodText, reopened.LikelihoodText);
    }

    [Fact]
    public async Task Causal_ScansByLogLikelihoodRatio_WhateverThePanelSays()
    {
        using var services = new TestServices();
        Evo(services, out var client);
        var page = await OpenAsync(services);
        page.SequenceText = "ACGTAC";
        page.ModeIndex = (int)BioMode.Scan;
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "method").IsVisibleNow);
        page.VariantsText = "A1G";
        await RunAsync(page);

        Assert.Equal(BioVariantScoring.LogLikelihoodRatio, client.ScoreOptions.Single()!.Method);
        Assert.Contains("log-likelihood ratios · 1 variant", page.ResultSummary, StringComparison.Ordinal);

        // A masked model next: back to the masked-LM modes, the likelihood mode gives way to embed.
        page.ModeIndex = (int)BioMode.Likelihood;
        Esm(services, out _);
        page.Picker.SelectedModel = page.Picker.Models.Single(option => option.Id == "esm2_t6_8M_UR50D");
        await page.ModelProbe;
        Assert.False(page.IsCausal);
        Assert.True(page.IsEmbedMode);
    }

    [Theory]
    [InlineData(true, ModelKinds.BioSequence)]
    [InlineData(false, ModelKinds.TextGeneration)]
    public void Inspector_RecognizesEvoFoldersByTheirByteTokenizer(bool byteTokenizer, string kind)
    {
        // Evo 1 (StripedHyena with Evo's ByteTokenizer) is a causal DNA model; other StripedHyena checkpoints (StripedHyena-Hessian) are language models.
        using var directory = new TempDir();
        string root = directory.File("evo-1-8k-base");
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, "config.json"), """{"model_type":"stripedhyena","hidden_size":64}""");
        File.WriteAllText(Path.Combine(root, "tokenizer_config.json"), byteTokenizer
            ? """{"auto_map":{"AutoTokenizer":["tokenizer.ByteTokenizer",null]},"byte_level":true}"""
            : """{"tokenizer_class":"GPT2Tokenizer"}""");
        File.WriteAllBytes(Path.Combine(root, "model.safetensors"), [0]);

        Assert.Equal(kind, ModelInspector.Inspect(root).Kind);
    }
}
