using Sharplight.Runtime;

namespace Sharplight.Cpu.Tests;

/// <summary>Feature toggles given on <see cref="DeviceOptions"/> are set for the process when the device opens (#491).</summary>
public sealed class FeatureToggleOptionsTests
{
    [Fact]
    public void OpeningADeviceAppliesItsToggles()
    {
        string name = $"TEST_DEVICE_TOGGLE_{Guid.NewGuid():N}";
        var provider = new CpuProvider();
        var options = new DeviceOptions();
        options.FeatureToggles[name] = "on";
        using var device = provider.OpenDevice(provider.GetDevices()[0], options);
        Assert.Equal("on", FeatureToggles.Read(name));
    }

    [Fact]
    public void ADeviceCannotChangeAToggleAlreadyRead()
    {
        string name = $"TEST_DEVICE_TOGGLE_{Guid.NewGuid():N}";
        FeatureToggles.Set(name, "1");
        Assert.Equal("1", FeatureToggles.Read(name));
        var provider = new CpuProvider();
        var options = new DeviceOptions();
        options.FeatureToggles[name] = "0";
        Assert.Throws<InvalidOperationException>(() => provider.OpenDevice(provider.GetDevices()[0], options));
    }
}
