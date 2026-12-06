using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// openvla-oft's robot-platform constants (#1912): the keyword ("libero", "aloha", "bridge") of the statistics' dataset keys, else of the checkpoint's
/// path (openvla-oft reads its command line, which holds both), else LIBERO.
/// </summary>
public class OftPlatformTests
{
    [Fact]
    public void DatasetKeysPickThePlatform()
    {
        Assert.Same(OftPlatform.Libero, OftPlatform.Of(["libero_spatial_no_noops"]));
        Assert.Same(OftPlatform.Aloha, OftPlatform.Of(["aloha_put_x_into_pot_300_demos"], "/models/bridge-run"));
        Assert.Same(OftPlatform.Bridge, OftPlatform.Of(["bridge_dataset"]));
        Assert.Equal(new OftPlatform(25, true, 3), OftPlatform.Aloha);
        Assert.Equal(new OftPlatform(5, false, 1), OftPlatform.Bridge);
    }

    [Fact]
    public void ThePathPicksThePlatformOfCustomDatasets()
    {
        string[] custom = ["lift_the_yellow_pepper_rlds/1.0.0"];
        Assert.Same(OftPlatform.Bridge, OftPlatform.Of(custom, Path.Combine(Path.GetTempPath(), "openvla-oft-xarm-film-bridge")));
        Assert.Same(OftPlatform.Aloha, OftPlatform.Of(custom, Path.Combine(Path.GetTempPath(), "ALOHA-runs", "step-1000")));
        Assert.Same(OftPlatform.Libero, OftPlatform.Of(custom, Path.Combine(Path.GetTempPath(), "xarm")));
        Assert.Same(OftPlatform.Libero, OftPlatform.Of(custom));
    }
}
