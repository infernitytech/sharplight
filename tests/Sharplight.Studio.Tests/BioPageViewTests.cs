using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Presenters;
using Avalonia.Headless;
using Avalonia.Logging;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Sharplight.Bio;
using Sharplight.Models;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Platform;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.Views;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Protein / DNA page in the headless window over a fake ESM model: every mode renders without binding errors, its result stays inside the
/// workspace at every test window size, the heat map is as wide as its columns (scrolling inside its card), "Insert mask" writes at the caret and a fake
/// ESMFold model's structure (the Cα trace and the PAE map) renders.
/// </summary>
public sealed class BioPageViewTests
{
    private static readonly string? s_screenshots = Environment.GetEnvironmentVariable("SHARPLIGHT_STUDIO_SCREENSHOTS");

    private static readonly (double Width, double Height)[] s_sizes = [(1440, 900), (1100, 700), (900, 600)];

    [Fact]
    public Task EveryMode_RendersInsideTheWorkspace_WithoutBindingErrors() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        var model = new FakeModel("esm2_t6_8M_UR50D") { Kind = ModelKinds.BioSequence };
        model.Clients[typeof(IBioSequenceModel)] = new FakeBioSequenceModel();
        services.Runtime.Add(model);
        var fold = new FakeModel("esmfold_v1") { Kind = ModelKinds.ProteinStructure };
        fold.Clients[typeof(IProteinStructurePredictor)] = new FakeProteinStructurePredictor();
        services.Runtime.Add(fold);
        new ThemeService(Application.Current!).Apply(AppTheme.Dark, "Violet");
        var viewModel = new MainWindowViewModel(services.Services);
        var window = new MainWindow { DataContext = viewModel, Width = 1440, Height = 900 };
        window.Show();
        try
        {
            Assert.True(viewModel.OpenKind(ModelKinds.BioSequence, model));
            var bio = viewModel.Bio;
            await bio.ModelProbe;
            await HeadlessApp.WaitForAsync(window, () => bio.ModelInfo.Length > 0);
            await AssertLayoutAsync(window, "bio empty");

            // Insert mask writes at the text box's caret.
            var box = window.GetVisualDescendants().OfType<TextBox>().Single(text => text.Name == "SequenceBox");
            bio.SequenceText = "MKTAYIAKQR";
            await HeadlessApp.RenderAsync(window);
            box.CaretIndex = 3;
            bio.InsertMaskCommand.Execute(null);
            Assert.Equal("MKT<mask>AYIAKQR", bio.SequenceText);
            Assert.True(bio.IsPredictMode);

            bio.RunCommand.Execute(null);
            await bio.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => bio.HasPrediction);
            await AssertLayoutAsync(window, "bio predict");
            var map = window.GetVisualDescendants().OfType<HeatMap>().Single();
            Assert.True(map.IsEffectivelyVisible);
            Assert.Equal(11 * HeatMap.CellSize, map.Bounds.Width, 0.5 + 30);

            bio.SequenceText = string.Concat(Enumerable.Repeat("MKTAYIAKQR", 12));
            bio.ModeIndex = (int)BioMode.Scan;
            bio.ScanAll = true;
            bio.RunCommand.Execute(null);
            await bio.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => bio.HasScan && bio.HeatMap?.Columns == 120);
            await AssertLayoutAsync(window, "bio scan");
            Assert.True(map.Bounds.Width > 120 * HeatMap.CellSize, $"{map.Bounds}");

            bio.ScanAll = false;
            bio.VariantsText = "K2R A4G:Y5F";
            bio.RunCommand.Execute(null);
            await bio.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => bio.HasVariantRows);
            await AssertLayoutAsync(window, "bio variants");

            bio.ModeIndex = (int)BioMode.Contacts;
            bio.SequenceText = string.Concat(Enumerable.Repeat("MKTAYIAKQR", 40));
            bio.RunCommand.Execute(null);
            await bio.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => bio.HasContacts);
            await AssertLayoutAsync(window, "bio contacts");
            Assert.True(map.IsEffectivelyVisible);
            Assert.Equal(400 * HeatMap.CellOf(bio.HeatMap!), map.Bounds.Height, 0.5 + 30);
            Assert.True(map.Bounds.Width <= HeatMap.SquareSide + 60, $"{map.Bounds}");

            bio.ModeIndex = (int)BioMode.Embed;
            bio.RunCommand.Execute(null);
            await bio.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => bio.HasEmbedding);
            await AssertLayoutAsync(window, "bio embed");

            // A structure model: only the Structure mode; the Cα trace above the PAE map.
            Assert.True(viewModel.OpenKind(ModelKinds.ProteinStructure, fold));
            await HeadlessApp.WaitForAsync(window, () => bio.IsStructureModel && bio.ModelInfo.StartsWith("protein structure", StringComparison.Ordinal));
            Assert.True(bio.IsStructureMode);
            bio.SequenceText = string.Concat(Enumerable.Repeat("MKTAYIAKQR", 12));
            bio.RunCommand.Execute(null);
            await bio.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => bio.HasStructure);
            await AssertLayoutAsync(window, "bio structure");
            var structure = window.GetVisualDescendants().OfType<StructureView>().Single();
            Assert.True(structure.IsEffectivelyVisible);
            Assert.Equal(420, structure.Bounds.Height, 0.5);
            Assert.True(structure.Bounds.Width > 300, $"{structure.Bounds}");
            Assert.True(map.IsEffectivelyVisible);
            Assert.Equal(120 * HeatMap.CellOf(bio.HeatMap!), map.Bounds.Height, 0.5 + 30);
            Assert.Empty(sink.Messages);
        }
        finally
        {
            window.Close();
            Dispatcher.UIThread.RunJobs();
        }
    });

    private static async Task AssertLayoutAsync(MainWindow window, string scenario)
    {
        var failures = new List<string>();
        foreach (var (width, height) in s_sizes)
        {
            window.Width = width;
            window.Height = height;
            await HeadlessApp.RenderAsync(window);
            var root = window.GetVisualDescendants().OfType<BioPage>().Single();
            var workspace = root.GetVisualDescendants().OfType<ContentPresenter>().Single(presenter => presenter.Name == "WorkspacePresenter");
            foreach (string problem in LayoutChecker.Find(workspace).Distinct().Take(6))
            {
                failures.Add($"{scenario} at {width}x{height}: {problem}");
            }

            if (s_screenshots is not null && width == 1440)
            {
                Directory.CreateDirectory(s_screenshots);
                using var frame = window.CaptureRenderedFrame();
                frame!.Save(Path.Combine(s_screenshots, $"studio-{scenario.Replace(' ', '-')}.png"), new PngBitmapEncoderOptions());
            }
        }

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }
}
