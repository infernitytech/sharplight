using System.Text.Json;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Robotics;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The Robotics page on the real engine runtime with the tiny random OpenVLA checkpoint (<c>~/models/vla/tiny-openvla</c>, artifact
/// <c>models/tiny-openvla-issue-29.tar.gz</c>; skipped without it), on the CPU: the library calls the folder a robot-action model, the dataset
/// list is the checkpoint's statistics with bridge_orig chosen, and the action of the reference scene matches the remote code's tokens and actions.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class RoboticsPageRealTests
{
    [Fact]
    public async Task TinyOpenVla_PredictsTheReferenceAction()
    {
        string folder = Path.GetDirectoryName(RealStudioSession.Require("vla/tiny-openvla/model.safetensors"))!;
        string reference = RealStudioSession.Require("vla/tiny-openvla/sharplight-reference/bridge_orig.json");
        string kind = ModelInspector.Inspect(folder).Kind;
        Assert.Equal(ModelKinds.RobotAction, kind);
        using var session = new RealStudioSession();
        var device = session.Runtime.Devices.First(candidate => !candidate.IsGpu);
        await session.Runtime.LoadAsync(new ModelLoadRequest("tiny-openvla", folder, new LoadSettings { DeviceId = device.Id }, [], Kind: kind), null,
            TestContext.Current.CancellationToken);
        var page = new RoboticsPageViewModel(session.Services, new Fakes.FakeNavigator());
        await page.ActivateAsync();
        Assert.True(page.HasModel);
        await page.ModelProbe;
        Assert.Contains("bridge_orig", page.Dataset.Choices.Select(choice => choice.Value));
        Assert.Contains("fractal20220817_data", page.Dataset.Choices.Select(choice => choice.Value));
        Assert.Equal("bridge_orig", page.Dataset.Value);
        Assert.Contains("1 camera · 1 step of 7-dimensional actions", page.ModelInfo, StringComparison.Ordinal);

        using var document = JsonDocument.Parse(await File.ReadAllTextAsync(reference, TestContext.Current.CancellationToken));
        var root = document.RootElement;
        Assert.True(await page.Cameras[0].SetFileAsync(Path.Combine(Path.GetDirectoryName(reference)!, "scene.png")));
        page.Instruction = root.GetProperty("instruction").GetString()!;
        Assert.True(page.RunCommand.CanExecute(null), page.RunHint);
        page.RunCommand.Execute(null);
        var item = page.Queue.Items[^1];
        await item.Completion.WaitAsync(TestContext.Current.CancellationToken);
        Assert.True(item.Status == RunStatus.Completed, page.Notice);
        await RealStudioSession.WaitFor(() => page.HasResult);

        var result = page.Result!;
        Assert.Equal("bridge_orig", result.Dataset);
        Assert.Equal((1, 7), (result.Horizon, result.Dimension));
        Assert.Equal(root.GetProperty("tokens").EnumerateArray().Select(token => token.GetInt32()), result.Tokens);
        var actions = root.GetProperty("actions").EnumerateArray().Select(value => value.GetDouble()).ToArray();
        for (int i = 0; i < 7; i++)
        {
            Assert.Equal(actions[i], result.Actions[i], 1e-5);
        }

        Assert.Equal(["Action", "normalized", "tokens"], page.Rows.Select(row => row.Label));
        Assert.Equal(RobotActionFile.LabelsFor(7), page.Labels);
    }
}
