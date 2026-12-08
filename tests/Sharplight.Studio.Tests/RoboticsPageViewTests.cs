using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Presenters;
using Avalonia.Headless;
using Avalonia.Logging;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using Avalonia.VisualTree;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Studio.Models;
using Sharplight.Studio.Platform;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.Views;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Robotics page in the headless window over a fake OpenVLA-shaped predictor: empty, with an observation and with a predicted action it renders
/// without binding errors and stays inside the workspace at every test window size; the dataset list shows the model's datasets; a state-taking policy (OpenVLA-OFT-shaped) shows the
/// state field and its named cameras. With
/// <c>SHARPLIGHT_STUDIO_SCREENSHOTS</c> set it saves <c>studio-robotics-*.png</c> (1440 × 900).
/// </summary>
public sealed class RoboticsPageViewTests
{
    private static readonly string? s_screenshots = Environment.GetEnvironmentVariable("SHARPLIGHT_STUDIO_SCREENSHOTS");

    private static readonly (double Width, double Height)[] s_sizes = [(1440, 900), (1100, 700), (900, 600)];

    [Fact]
    public Task Page_RendersInsideTheWorkspace_WithoutBindingErrors() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        var model = new FakeModel("tiny-openvla") { Kind = ModelKinds.RobotAction };
        model.Clients[typeof(IRobotActionPredictor)] = new FakeRobotActionPredictor();
        services.Runtime.Add(model);
        new ThemeService(Application.Current!).Apply(AppTheme.Dark, "Violet");
        var viewModel = new MainWindowViewModel(services.Services);
        var window = new MainWindow { DataContext = viewModel, Width = 1440, Height = 900 };
        window.Show();
        try
        {
            Assert.True(viewModel.OpenKind(ModelKinds.RobotAction, model));
            var page = viewModel.Robotics;
            await page.ModelProbe;
            await HeadlessApp.WaitForAsync(window, () => page.ModelInfo.Length > 0);
            await AssertLayoutAsync(window, "robotics empty");
            var datasets = window.GetVisualDescendants().OfType<ComboBox>().Single(box => box.Name == "DatasetBox");
            Assert.Equal(3, datasets.ItemCount);
            Assert.Equal("bridge_orig", ((Sharplight.Studio.ViewModels.Inference.Parameters.ParameterChoice)datasets.SelectedItem!).Value);

            string path = services.Directory + "/scene.png";
            PngCodec.Write(path, FakeImageGenerator.Gradient(640, 480, 1));
            Assert.True(await page.Cameras[0].SetFileAsync(path));
            page.Instruction = "pick up the red block and put it in the bowl";
            await AssertLayoutAsync(window, "robotics observation");

            page.RunCommand.Execute(null);
            await page.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => page.HasResult);
            await AssertLayoutAsync(window, "robotics action");
            var cells = window.GetVisualDescendants().OfType<TextBlock>().Where(text => text.Text == "31999").ToList();
            Assert.Single(cells);
            Assert.True(cells[0].IsEffectivelyVisible);
            Assert.Empty(sink.Messages);
        }
        finally
        {
            window.Close();
            Dispatcher.UIThread.RunJobs();
        }
    });

    [Fact]
    public Task StatePolicy_ShowsTheStateField_AndNamedCameras() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        var model = new FakeModel("tiny-openvla-oft") { Kind = ModelKinds.RobotAction };
        model.Clients[typeof(IRobotActionPredictor)] = new FakeRobotActionPredictor
        {
            Datasets = ["libero_spatial_no_noops"], Cameras = ["third-person", "wrist"], StateDimension = 8, Horizon = 8,
        };
        services.Runtime.Add(model);
        new ThemeService(Application.Current!).Apply(AppTheme.Dark, "Violet");
        var viewModel = new MainWindowViewModel(services.Services);
        var window = new MainWindow { DataContext = viewModel, Width = 1440, Height = 900 };
        window.Show();
        try
        {
            Assert.True(viewModel.OpenKind(ModelKinds.RobotAction, model));
            var page = viewModel.Robotics;
            await page.ModelProbe;
            await HeadlessApp.WaitForAsync(window, () => page.HasState);
            await HeadlessApp.RenderAsync(window);
            var state = window.GetVisualDescendants().OfType<TextBox>().Single(box => box.Name == "StateBox");
            Assert.True(state.IsEffectivelyVisible);
            Assert.Equal("0, 0, 0, 0, 0, 0, 0, 0", state.Text);
            Assert.Contains(window.GetVisualDescendants().OfType<TextBlock>(), text => text.Text == "Camera image 2 · wrist" && text.IsEffectivelyVisible);

            for (int i = 0; i < 2; i++)
            {
                string path = services.Directory + $"/camera-{i}.png";
                PngCodec.Write(path, FakeImageGenerator.Gradient(256, 256, i + 1));
                Assert.True(await page.Cameras[i].SetFileAsync(path));
            }

            page.Instruction = "put the bowl on the plate";
            state.Text = "-0.05, 0.01, 1.2, 3.14, 0, 0.1, 0.039, -0.039";
            Assert.Equal("", page.RunHint);
            await AssertLayoutAsync(window, "robotics state");

            page.RunCommand.Execute(null);
            await page.Queue.Items[^1].Completion;
            await HeadlessApp.WaitForAsync(window, () => page.HasResult);
            await AssertLayoutAsync(window, "robotics state action");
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
            var root = window.GetVisualDescendants().OfType<RoboticsPage>().Single();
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
