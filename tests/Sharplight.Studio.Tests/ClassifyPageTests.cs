using Avalonia;
using Avalonia.Logging;
using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Platform;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Classify;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.Views;

namespace Sharplight.Studio.Tests;

/// <summary>The Classify page over fake classifiers: the mode follows the model's kind, the run maps the parameters to the task options, and the results show as ranked labels or highlighted entities.</summary>
public sealed class ClassifyPageTests
{
    private static void Set(ClassifyPageViewModel page, string key, string value)
        => page.Panel.Parameters.Single(parameter => parameter.Key == key).Deserialize(value);

    private static FakeModel Model(TestServices services, string kind, params (Type Type, Sharplight.Tasks.ITaskClient Client)[] clients)
    {
        var model = new FakeModel("classifier") { Kind = kind };
        foreach (var (type, client) in clients)
        {
            model.Clients[type] = client;
        }

        services.Runtime.Add(model);
        return model;
    }

    private static async Task RunAsync(ClassifyPageViewModel page)
    {
        page.RunCommand.Execute(null);
        await page.Queue.Items[^1].Completion.WaitAsync(TestContext.Current.CancellationToken);
    }

    [Fact]
    public async Task TheModeFollowsTheKindOfTheLoadedModel()
    {
        using var services = new TestServices();
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.Equal(ClassifyMode.None, page.Mode);
        Assert.Contains("Load a text classification model", page.RunHint, StringComparison.Ordinal);

        var text = Model(services, ModelKinds.TextClassification, (typeof(ITextClassifier), new FakeTextClassifier()));
        await page.ActivateAsync();
        Assert.Equal(ClassifyMode.Text, page.Mode);
        Assert.False(page.ShowCandidates);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "aggregation").IsVisibleNow);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "topk").IsVisibleNow);

        services.Runtime.Add(new FakeModel("nli") { Kind = ModelKinds.ZeroShotClassification });
        page.SelectModel(services.Runtime.LoadedModels.Single(model => model.Id == "nli"));
        Assert.Equal(ClassifyMode.ZeroShot, page.Mode);
        Assert.True(page.ShowCandidates);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "multilabel").IsVisibleNow);

        services.Runtime.Add(new FakeModel("ner") { Kind = ModelKinds.TokenClassification });
        page.SelectModel(services.Runtime.LoadedModels.Single(model => model.Id == "ner"));
        Assert.Equal(ClassifyMode.Token, page.Mode);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "aggregation").IsVisibleNow);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "topk").IsVisibleNow);
        Assert.Equal(ModelKinds.TextClassification, text.Kind);
    }

    [Fact]
    public async Task Run_RanksTheLabels_AndMapsTheParametersToTheOptions()
    {
        using var services = new TestServices();
        var client = new FakeTextClassifier();
        Model(services, ModelKinds.TextClassification, (typeof(ITextClassifier), client));
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();

        Assert.False(page.RunCommand.CanExecute(null));
        page.InputText = "great!!";
        Assert.True(page.RunCommand.CanExecute(null));
        Set(page, "topk", "2");
        Set(page, "scoring", "Sigmoid");
        await RunAsync(page);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        Assert.Equal(["great!!"], client.Texts);
        var options = Assert.Single(client.Requests)!;
        Assert.Equal(2, options.TopK);
        Assert.Equal(ClassifierScoring.Sigmoid, options.Scoring);
        Assert.True(page.HasResult);
        Assert.True(page.ShowRows);
        Assert.False(page.ShowEntities);
        Assert.Equal(["POS", "NEU"], page.Rows.Select(row => row.Label));
        Assert.Equal(0.8f, page.Rows[0].Score, 3);
        Assert.Equal("80%", page.Rows[0].ScoreText);
        Assert.Contains("2 labels", page.ResultSummary, StringComparison.Ordinal);
        Assert.Single(page.History.Items);
    }

    [Fact]
    public async Task Run_ReportsAFailureAsANotice()
    {
        using var services = new TestServices();
        var client = new FakeTextClassifier { Failure = new InvalidOperationException("text too long") };
        Model(services, ModelKinds.TextClassification, (typeof(ITextClassifier), client));
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.InputText = "hello";
        await RunAsync(page);

        Assert.Equal(RunStatus.Failed, page.Queue.Items[0].Status);
        Assert.Equal("text too long", page.Notice);
        Assert.False(page.HasResult);
    }

    [Fact]
    public async Task ZeroShot_ScoresTheCandidates_WithTheTemplateAndMultiLabel_AndRanksThem()
    {
        using var services = new TestServices();
        var zeroShot = new FakeZeroShotClassifier();
        var plain = new FakeTextClassifier();
        Model(services, ModelKinds.ZeroShotClassification, (typeof(IZeroShotTextClassifier), zeroShot), (typeof(ITextClassifier), plain));
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.InputText = "A week in Lisbon";
        page.Candidates = "travel, cooking\ntravel, politics";
        Assert.Equal("Score labels", page.RunText);
        Set(page, "template", "This text is about {}.");
        Set(page, "multilabel", "true");
        await RunAsync(page);

        Assert.Equal(["travel", "cooking", "politics"], Assert.Single(zeroShot.Candidates));
        var options = Assert.Single(zeroShot.Requests)!;
        Assert.Equal("This text is about {}.", options.HypothesisTemplate);
        Assert.True(options.MultiLabel);
        Assert.Empty(plain.Texts);
        Assert.Equal(["travel", "cooking", "politics"], page.Rows.Select(row => row.Label));
        Assert.Equal("50%", page.Rows[0].ScoreText);
    }

    [Fact]
    public async Task ZeroShot_WithoutCandidates_ClassifiesWithTheLabelsOfTheModel()
    {
        using var services = new TestServices();
        var zeroShot = new FakeZeroShotClassifier();
        var plain = new FakeTextClassifier();
        Model(services, ModelKinds.ZeroShotClassification, (typeof(IZeroShotTextClassifier), zeroShot), (typeof(ITextClassifier), plain));
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.InputText = "fine";
        Assert.Equal("Classify", page.RunText);
        await RunAsync(page);

        Assert.Empty(zeroShot.Candidates);
        Assert.Equal(["fine"], plain.Texts);
        Assert.Equal(3, page.Rows.Count);
    }

    [Fact]
    public async Task TokenClassification_ListsTheEntities_AndHighlightsThemInTheText()
    {
        using var services = new TestServices();
        var client = new FakeTokenClassifier();
        Model(services, ModelKinds.TokenClassification, (typeof(ITokenClassifier), client));
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.InputText = "Ada moved to Paris.";
        Assert.Equal("Find entities", page.RunText);
        Set(page, "aggregation", "Max");
        await RunAsync(page);

        Assert.Equal(TokenAggregation.Max, Assert.Single(client.Requests)!.Aggregation);
        Assert.True(page.ShowEntities);
        Assert.Equal(["PER", "LOC"], page.Entities.Select(entity => entity.Label));
        Assert.Equal(["Ada", "Paris"], page.Entities.Select(entity => entity.Text));
        Assert.Equal(["0-3", "13-18"], page.Entities.Select(entity => entity.Range));
        Assert.Equal("98%", page.Entities[0].ScoreText);
        Assert.NotEqual(page.Entities[0].Color, page.Entities[1].Color);
        Assert.Equal(["Ada", " moved to ", "Paris", "."], page.Segments.Select(segment => segment.Text));
        Assert.Equal([true, false, true, false], page.Segments.Select(segment => segment.IsEntity));
        Assert.Equal("Ada moved to Paris.", string.Concat(page.Segments.Select(segment => segment.Text)));
        Assert.Contains("2 entities", page.ResultSummary, StringComparison.Ordinal);
    }

    [Fact]
    public async Task EntityExtraction_FindsTheTypedEntityTypes_WithThresholdAndNesting_AndRestoresThem()
    {
        using var services = new TestServices();
        var client = new FakeEntityExtractor();
        Model(services, ModelKinds.EntityExtraction, (typeof(IEntityExtractor), client));
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();

        Assert.Equal(ClassifyMode.Entities, page.Mode);
        Assert.True(page.ShowEntityTypes);
        Assert.False(page.ShowCandidates);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "threshold").IsVisibleNow);
        Assert.True(page.Panel.Parameters.Single(parameter => parameter.Key == "nested").IsVisibleNow);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "aggregation").IsVisibleNow);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "topk").IsVisibleNow);
        Assert.Equal(ClassifyPageViewModel.DefaultEntityTypes, page.EntityTypes);

        page.InputText = "Ada Lovelace moved to Paris in 1835.";
        page.EntityTypes = " ";
        Assert.False(page.RunCommand.CanExecute(null));
        Assert.Contains("entity types", page.RunHint, StringComparison.Ordinal);
        page.EntityTypes = "person, city\ndate, person";
        Assert.True(page.RunCommand.CanExecute(null));
        Assert.Equal("Find entities", page.RunText);
        Set(page, "threshold", "0.3");
        Set(page, "nested", "true");
        Set(page, "multitype", "true");
        await RunAsync(page);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        Assert.Equal(["person", "city", "date"], client.EntityTypes);
        var options = client.Options!;
        Assert.Equal(0.3f, options.Threshold, 3);
        Assert.False(options.Flat);
        Assert.True(options.MultiLabel);
        Assert.True(page.ShowEntities);
        Assert.Equal(["person", "city", "date"], page.Entities.Select(entity => entity.Label));
        Assert.Equal(["Ada Lovelace", "Paris", "1835"], page.Entities.Select(entity => entity.Text));
        Assert.Equal(["Ada Lovelace", " moved to ", "Paris", " in ", "1835", "."], page.Segments.Select(segment => segment.Text));
        Assert.Contains("3 entities", page.ResultSummary, StringComparison.Ordinal);
        Assert.Equal("person, city, date", page.History.Items[0].Record.Input["entity types"]);

        page.InputText = "";
        page.EntityTypes = "";
        page.Entities.Clear();
        page.History.RestoreCommand.Execute(page.History.Items[0]);
        Assert.Equal("Ada Lovelace moved to Paris in 1835.", page.InputText);
        Assert.Equal("person, city, date", page.EntityTypes);
        Assert.Equal(3, page.Entities.Count);
    }

    [Fact]
    public async Task EntityExtraction_ShowsTheBiEncoderHint_OnlyForAModelThatPrecomputesEntityTypes()
    {
        using var services = new TestServices();
        var cross = new FakeModel("gliner-cross") { Kind = ModelKinds.EntityExtraction };
        cross.Clients[typeof(IEntityExtractor)] = new FakeEntityExtractor();
        var bi = new FakeModel("gliner-bi") { Kind = ModelKinds.EntityExtraction, State = ResidentState.Sleeping };
        bi.Clients[typeof(IEntityExtractor)] = new FakeEntityExtractor { PrecomputesEntityTypes = true };
        services.Runtime.Add(cross);
        services.Runtime.Add(bi);
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.SelectModel(cross);
        await page.EntityTypesProbe.WaitAsync(TestContext.Current.CancellationToken);
        Assert.False(page.ShowBiEncoderHint);

        // A sleeping model is not loaded just to show the hint; its first run tells.
        page.SelectModel(bi);
        await page.EntityTypesProbe.WaitAsync(TestContext.Current.CancellationToken);
        Assert.False(page.ShowBiEncoderHint);
        page.InputText = "Ada Lovelace moved to Paris.";
        await RunAsync(page);
        Assert.True(page.ShowBiEncoderHint);
        Assert.Contains("encoded once", page.BiEncoderHintText, StringComparison.Ordinal);

        page.SelectModel(cross);
        Assert.False(page.ShowBiEncoderHint);
        page.SelectModel(bi);
        Assert.True(page.ShowBiEncoderHint);

        // A loaded bi-encoder shows it as soon as it is chosen.
        var loaded = new FakeModel("gliner-bi-loaded") { Kind = ModelKinds.EntityExtraction };
        loaded.Clients[typeof(IEntityExtractor)] = new FakeEntityExtractor { PrecomputesEntityTypes = true };
        services.Runtime.Add(loaded);
        page.Picker.Refresh();
        page.SelectModel(loaded);
        await page.EntityTypesProbe.WaitAsync(TestContext.Current.CancellationToken);
        Assert.True(page.ShowBiEncoderHint);
    }

    [Fact]
    public void Segments_SkipOverlappingAndOutOfRangeEntities_AndKeepTheWholeText()
    {
        ClassificationEntityRecord[] entities =
        [
            new("B-PER", 0.9f, "Ada Love", 0, 8),
            new("I-PER", 0.9f, "Love", 4, 8),
            new("LOC", 0.9f, "nowhere", 40, 47),
            new("LOC", 0.9f, "Paris", 12, 17),
        ];
        var segments = ClassifyPageViewModel.BuildSegments("Ada Love in Paris", entities, label => ClassifyPageViewModel.EntityGroup(label) == "PER" ? "#112233" : "#445566");

        Assert.Equal(["Ada Love", " in ", "Paris"], segments.Select(segment => segment.Text));
        Assert.Equal(["B-PER", null, "LOC"], segments.Select(segment => segment.Label));
        Assert.Equal("PER", ClassifyPageViewModel.EntityGroup("I-PER"));
        Assert.Equal("B", ClassifyPageViewModel.EntityGroup("B"));
        Assert.Equal("LOC", ClassifyPageViewModel.EntityGroup("LOC"));
    }

    [Fact]
    public async Task History_RestoresTheTextTheCandidatesAndTheResult()
    {
        using var services = new TestServices();
        Model(services, ModelKinds.ZeroShotClassification, (typeof(IZeroShotTextClassifier), new FakeZeroShotClassifier()));
        var page = new ClassifyPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        page.InputText = "A week in Lisbon";
        page.Candidates = "travel, cooking";
        await RunAsync(page);
        page.InputText = "";
        page.Candidates = "";
        page.Rows.Clear();

        page.History.RestoreCommand.Execute(page.History.Items[0]);
        Assert.Equal("A week in Lisbon", page.InputText);
        Assert.Equal("travel, cooking", page.Candidates);
        Assert.Equal(["travel", "cooking"], page.Rows.Select(row => row.Label));
    }

    [Fact]
    public Task ThePage_RendersEveryModeWithoutBindingErrors() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        Model(services, ModelKinds.TextClassification, (typeof(ITextClassifier), new FakeTextClassifier()));
        new ThemeService(Application.Current!).Apply(AppTheme.Dark, "Violet");
        var viewModel = new MainWindowViewModel(services.Services);
        var window = new MainWindow { DataContext = viewModel, Width = 1440, Height = 900 };
        window.Show();
        try
        {
            await viewModel.NavigateAsync(viewModel.Classify);
            var page = viewModel.Classify;
            page.InputText = "Ada moved to Paris!";
            await HeadlessApp.RenderAsync(window);
            await RunAsync(page);
            await HeadlessApp.WaitForAsync(window, () => page.HasResult);
            await HeadlessApp.RenderAsync(window);
            Assert.True(page.ShowRows);

            var tokens = new FakeModel("ner") { Kind = ModelKinds.TokenClassification };
            tokens.Clients[typeof(ITokenClassifier)] = new FakeTokenClassifier();
            services.Runtime.Add(tokens);
            page.SelectModel(tokens);
            await RunAsync(page);
            await HeadlessApp.WaitForAsync(window, () => page.ShowEntities);
            await HeadlessApp.RenderAsync(window);
            Assert.Equal(4, page.Segments.Count);

            var gliner = new FakeModel("gliner") { Kind = ModelKinds.EntityExtraction };
            gliner.Clients[typeof(IEntityExtractor)] = new FakeEntityExtractor();
            services.Runtime.Add(gliner);
            page.SelectModel(gliner);
            await HeadlessApp.RenderAsync(window);
            Assert.True(page.ShowEntityTypes);
            await RunAsync(page);
            await HeadlessApp.WaitForAsync(window, () => page.ShowEntities && page.Entities.Count == 1);
            await HeadlessApp.RenderAsync(window);
            Assert.Equal("Paris", page.Entities[0].Text);

            var nli = new FakeModel("nli") { Kind = ModelKinds.ZeroShotClassification };
            services.Runtime.Add(nli);
            page.SelectModel(nli);
            await HeadlessApp.RenderAsync(window);
            Assert.True(page.ShowCandidates);
        }
        finally
        {
            window.Close();
        }

        Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));
    });
}
