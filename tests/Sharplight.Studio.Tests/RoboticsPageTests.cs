using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Robotics;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Robotics page over a fake OpenVLA-shaped predictor: the dataset choice from the model (bridge_orig by default), the camera inputs per the model's
/// image count, the run with its table of actions / normalized values / tokens, history and gallery files, JSON / CSV export and "Show again".
/// </summary>
public sealed class RoboticsPageTests
{
    private static FakeModel Predictor(TestServices services, FakeRobotActionPredictor client)
    {
        var model = new FakeModel("tiny-openvla") { Kind = ModelKinds.RobotAction };
        model.Clients[typeof(IRobotActionPredictor)] = client;
        services.Runtime.Add(model);
        return model;
    }

    private static async Task<RoboticsPageViewModel> OpenAsync(TestServices services)
    {
        var page = new RoboticsPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        await page.ModelProbe;
        return page;
    }

    private static async Task ChooseImageAsync(TestServices services, ImageInputViewModel camera, string name)
    {
        string path = services.Directory + "/" + name;
        PngCodec.Write(path, FakeImageGenerator.Gradient(64, 48, 1));
        Assert.True(await camera.SetFileAsync(path));
    }

    private static async Task RunAsync(RoboticsPageViewModel page)
    {
        Assert.True(page.RunCommand.CanExecute(null), page.RunHint);
        page.RunCommand.Execute(null);
        await page.Queue.Items[^1].Completion.WaitAsync(TestContext.Current.CancellationToken);
    }

    [Fact]
    public void Catalog_RunsRobotics_AndTheInspectorKnowsOpenVla()
    {
        Assert.True(ModelKindCatalog.For(ModelKinds.RobotAction).Runnable);
        Assert.Equal("Robotics", ModelKindCatalog.For(Sharplight.Hub.ModelTask.Robotics).Title);

        string folder = Path.Combine(Path.GetTempPath(), "sl-openvla-kind-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            File.WriteAllText(Path.Combine(folder, "config.json"), """{ "architectures": ["OpenVLAForActionPrediction"], "model_type": "openvla", "n_action_bins": 256 }""");
            File.WriteAllBytes(Path.Combine(folder, "model.safetensors"), [8, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'}', (byte)' ', (byte)' ', (byte)' ', (byte)' ', (byte)' ', (byte)' ']);
            Assert.Equal(ModelKinds.RobotAction, ModelInspector.Inspect(folder).Kind);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public async Task Probe_FillsTheDatasets_AndChoosesBridgeOrig()
    {
        using var services = new TestServices();
        var page = new RoboticsPageViewModel(services.Services, new FakeNavigator());
        await page.ActivateAsync();
        Assert.Contains("Load a robotics model", page.RunHint, StringComparison.Ordinal);
        Assert.Equal(["Model default"], page.Dataset.Choices.Select(choice => choice.Label));

        Predictor(services, new FakeRobotActionPredictor());
        page.Picker.Refresh();
        await page.ModelProbe;

        Assert.Equal(["fractal20220817_data", "bridge_orig", "taco_play"], page.Dataset.Choices.Select(choice => choice.Value));
        Assert.Equal(RoboticsPageViewModel.DefaultDataset, page.Dataset.Value);
        Assert.Equal("bridge_orig", page.Panel.Options.Dataset);
        Assert.Equal("3 datasets · 1 camera · 1 step of 7-dimensional actions", page.ModelInfo);
        Assert.False(page.HasState);
        Assert.Single(page.Cameras);
        Assert.Equal("Camera image", page.Cameras[0].Title);
        Assert.Contains("camera image", page.RunHint, StringComparison.Ordinal);
        Assert.False(page.Panel.Parameters.Single(parameter => parameter.Key == "dataset").IsVisibleNow);
    }

    [Fact]
    public async Task Probe_WithoutBridgeOrig_ChoosesTheFirstDataset_AndListsOneInputPerCamera()
    {
        using var services = new TestServices();
        Predictor(services, new FakeRobotActionPredictor { Datasets = ["kuka", "taco_play"], Cameras = ["third-person", "wrist"] });
        var page = await OpenAsync(services);

        Assert.Equal("kuka", page.Dataset.Value);
        Assert.Equal(["Camera image 1 · third-person", "Camera image 2 · wrist"], page.Cameras.Select(camera => camera.Title));
        Assert.Contains("third-person view", page.Cameras[0].Hint, StringComparison.Ordinal);
        Assert.Contains("wrist camera view", page.Cameras[1].Hint, StringComparison.Ordinal);
        Assert.False(page.HasState);
        await ChooseImageAsync(services, page.Cameras[0], "wrist.png");
        page.Instruction = "open the drawer";
        Assert.Equal("Choose all 2 camera images first.", page.RunHint);
        await ChooseImageAsync(services, page.Cameras[1], "third.png");
        Assert.Equal("", page.RunHint);
    }

    [Fact]
    public async Task Run_PredictsTheAction_AndShowsTheTable()
    {
        using var services = new TestServices();
        var client = new FakeRobotActionPredictor();
        Predictor(services, client);
        var page = await OpenAsync(services);
        await ChooseImageAsync(services, page.Cameras[0], "scene.png");
        Assert.Equal("Type an instruction first.", page.RunHint);
        Assert.False(page.RunCommand.CanExecute(null));
        page.Instruction = "  pick up the red block ";

        await RunAsync(page);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        var observation = Assert.Single(client.Observations);
        Assert.Equal("pick up the red block", observation.Instruction);
        Assert.Equal((64, 48), (observation.Images.Single().Width, observation.Images.Single().Height));
        Assert.Equal("bridge_orig", Assert.Single(client.Requests)!.Dataset);

        Assert.True(page.HasResult);
        Assert.Equal(["x", "y", "z", "roll", "pitch", "yaw", "gripper"], page.Labels);
        Assert.Equal(["Action", "normalized", "tokens"], page.Rows.Select(row => row.Label));
        Assert.True(page.Rows[0].IsAction);
        // bridge_orig is dataset 1 of the fake: the action is twice the normalized value.
        Assert.Equal(["-1.5000", "-1.0000", "-0.5000", "0.0000", "0.5000", "1.0000", "1.5000"], page.Rows[0].Cells);
        Assert.Equal(["-0.7500", "-0.5000", "-0.2500", "0.0000", "0.2500", "0.5000", "0.7500"], page.Rows[1].Cells);
        Assert.Equal(["31999", "31998", "31997", "31996", "31995", "31994", "31993"], page.Rows[2].Cells);
        Assert.Equal("“pick up the red block” · dataset bridge_orig · 1 step × 7 dimensions", page.ResultSummary);

        var record = Assert.Single(page.History.Items).Record;
        Assert.Equal("pick up the red block", record.Input["instruction"]);
        Assert.Equal("scene.png", record.Input["image"]);
        Assert.Equal("bridge_orig", record.Metadata["dataset"]);
        Assert.Equal("1 × 7", record.Metadata["action"]);
        Assert.StartsWith("x -1.5000, y -1.0000", record.Preview, StringComparison.Ordinal);
        Assert.Equal(["action.csv", "action.json", "camera.png"], Assert.Single(page.Gallery.Items).Files.Select(file => file.Name));
    }

    [Fact]
    public async Task State_IsPrefilledWithZeros_Validated_AndSentWithTheObservation()
    {
        using var services = new TestServices();
        var client = new FakeRobotActionPredictor { Datasets = ["libero_spatial_no_noops"], Cameras = ["third-person", "wrist"], StateDimension = 8, Horizon = 8 };
        Predictor(services, client);
        var page = await OpenAsync(services);

        Assert.True(page.HasState);
        Assert.Equal(8, page.StateDimension);
        Assert.Equal("Robot state (8 values)", page.StateLabel);
        Assert.Equal("0, 0, 0, 0, 0, 0, 0, 0", page.State);
        Assert.Equal("1 dataset · 2 cameras · 8-value state · 8 steps of 7-dimensional actions", page.ModelInfo);
        await ChooseImageAsync(services, page.Cameras[0], "agentview.png");
        await ChooseImageAsync(services, page.Cameras[1], "wrist.png");
        page.Instruction = "put the bowl on the plate";
        Assert.Equal("", page.RunHint);

        page.State = "0.1, 0.2, 0.3";
        Assert.Equal("The robot state needs 8 numbers (3 given).", page.RunHint);
        Assert.False(page.RunCommand.CanExecute(null));
        page.State = "0.1, 0.2, 0.3, x, 0, 0, 0.04, -0.04";
        Assert.Equal("The robot state has a value that is not a number: x", page.RunHint);
        page.State = "-0.05, 0.01, 1.2, 3.14, 0, 0.1, 0.039, -0.039";

        await RunAsync(page);

        Assert.Equal(RunStatus.Completed, page.Queue.Items[0].Status);
        var observation = Assert.Single(client.Observations);
        Assert.Equal([-0.05f, 0.01f, 1.2f, 3.14f, 0f, 0.1f, 0.039f, -0.039f], observation.State.ToArray());
        Assert.Equal(2, observation.Images.Count);
        Assert.Contains("state -0.05, 0.01, 1.2, 3.14, 0, 0.1, 0.039, -0.039", page.ResultSummary, StringComparison.Ordinal);
        Assert.Equal(observation.State.ToArray(), page.Result!.State);
        var record = Assert.Single(page.History.Items).Record;
        Assert.Equal("-0.05, 0.01, 1.2, 3.14, 0, 0.1, 0.039, -0.039", record.Input["state"]);
        var stored = System.Text.Json.JsonSerializer.Deserialize(
            await File.ReadAllTextAsync(page.Gallery.Items.Single().Files.Single(file => file.Name == "action.json").Path, TestContext.Current.CancellationToken),
            Sharplight.Studio.Services.StudioJsonContext.Default.RobotActionFile)!;
        Assert.Equal(observation.State.ToArray(), stored.State);

        page.State = "1, 1, 1, 1, 1, 1, 1, 1";
        page.History.RestoreCommand.Execute(page.History.Items.Single());
        Assert.Equal("-0.05, 0.01, 1.2, 3.14, 0, 0.1, 0.039, -0.039", page.State);
    }

    [Fact]
    public async Task Run_UsesTheChosenDataset_AndHorizonsGetOneBlockPerStep()
    {
        using var services = new TestServices();
        var client = new FakeRobotActionPredictor { Horizon = 2 };
        Predictor(services, client);
        var page = await OpenAsync(services);
        await ChooseImageAsync(services, page.Cameras[0], "scene.png");
        page.Instruction = "stack the cups";
        page.Dataset.Deserialize("taco_play");

        await RunAsync(page);

        Assert.Equal("taco_play", client.Requests.Single()!.Dataset);
        Assert.Equal(["Step 1 · action", "Step 1 · normalized", "Step 1 · tokens", "Step 2 · action", "Step 2 · normalized", "Step 2 · tokens"],
            page.Rows.Select(row => row.Label));
        Assert.Equal("-2.2500", page.Rows[3].Cells[0]);
        Assert.Equal("31986", page.Rows[5].Cells[6]);
        Assert.Contains("2 steps × 7 dimensions", page.ResultSummary, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Export_WritesCsvAndJson()
    {
        using var services = new TestServices();
        Predictor(services, new FakeRobotActionPredictor());
        var page = await OpenAsync(services);
        await ChooseImageAsync(services, page.Cameras[0], "scene.png");
        page.Instruction = "wipe, the \"table\"";
        await RunAsync(page);

        string csv = services.Directory + "/action.csv";
        services.Platform.SaveTo = csv;
        await page.ExportCsvCommand.ExecuteAsync(null);
        string[] lines = (await File.ReadAllTextAsync(csv, TestContext.Current.CancellationToken)).Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(2, lines.Length);
        Assert.Equal("step,x,y,z,roll,pitch,yaw,gripper,x_norm,y_norm,z_norm,roll_norm,pitch_norm,yaw_norm,gripper_norm,"
            + "x_token,y_token,z_token,roll_token,pitch_token,yaw_token,gripper_token", lines[0]);
        Assert.Equal("1,-1.5,-1,-0.5,0,0.5,1,1.5,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,31999,31998,31997,31996,31995,31994,31993", lines[1]);

        string json = services.Directory + "/action.json";
        services.Platform.SaveTo = json;
        await page.ExportJsonCommand.ExecuteAsync(null);
        var file = System.Text.Json.JsonSerializer.Deserialize(await File.ReadAllTextAsync(json, TestContext.Current.CancellationToken),
            Sharplight.Studio.Services.StudioJsonContext.Default.RobotActionFile)!;
        Assert.Equal("wipe, the \"table\"", file.Instruction);
        Assert.Equal("bridge_orig", file.Dataset);
        Assert.Equal(["scene.png"], file.Images);
        Assert.Empty(file.State);
        Assert.Equal((1, 7), (file.Horizon, file.Dimension));
        Assert.Equal(-1.5f, file.Actions[0]);
        Assert.Equal(31993, file.Tokens[6]);
    }

    [Fact]
    public async Task Failure_ShowsANotice_AndIsKeptInTheHistory()
    {
        using var services = new TestServices();
        var client = new FakeRobotActionPredictor { Failure = new InvalidOperationException("out of action tokens") };
        Predictor(services, client);
        var page = await OpenAsync(services);
        await ChooseImageAsync(services, page.Cameras[0], "scene.png");
        page.Instruction = "push the button";
        page.RunCommand.Execute(null);
        await page.Queue.Items[^1].Completion.WaitAsync(TestContext.Current.CancellationToken);

        Assert.Equal(RunStatus.Failed, page.Queue.Items[0].Status);
        Assert.Equal("out of action tokens", page.Notice);
        Assert.False(page.HasResult);
        Assert.Equal("out of action tokens", Assert.Single(page.History.Items).Record.Error);
        Assert.Empty(page.Gallery.Items);
    }

    [Fact]
    public async Task ShowAgain_RestoresTheInstructionDatasetImageAndTable()
    {
        using var services = new TestServices();
        Predictor(services, new FakeRobotActionPredictor());
        var page = await OpenAsync(services);
        await ChooseImageAsync(services, page.Cameras[0], "scene.png");
        page.Instruction = "close the gripper";
        page.Dataset.Deserialize("fractal20220817_data");
        await RunAsync(page);
        string first = page.Rows[0].Cells[0];

        page.Instruction = "something else";
        page.Dataset.Deserialize("taco_play");
        page.Cameras[0].Clear();
        page.History.RestoreCommand.Execute(page.History.Items.Single());
        await WaitForAsync(() => page.Cameras[0].HasImage);

        Assert.Equal("close the gripper", page.Instruction);
        Assert.Equal("fractal20220817_data", page.Dataset.Value);
        Assert.Equal(first, page.Rows[0].Cells[0]);
        Assert.Equal("-0.7500", first);
        Assert.Equal("camera.png", page.Cameras[0].Name);
    }

    private static async Task WaitForAsync(Func<bool> condition)
    {
        for (int i = 0; i < 200 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }
    }
}
