using Sharplight.Hosting.Fit;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Fit;
using Sharplight.Studio.Services.Settings;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.ViewModels.Settings;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The residency reserve is automatic by default (#1334): each device keeps its own figure (<see cref="DeviceInfo.PlacementReserveBytes"/>,
/// 512 MiB on unified-memory Metal), else 1 GiB; a reserve the user set applies to every device.
/// </summary>
public sealed class DeviceReserveSettingsTests
{
    private const long MiB = 1L << 20;

    [Fact]
    public void Automatic_UsesTheDeviceFigure_ElseOneGiB_AndASetReserveWins()
    {
        var automatic = new ResidencySettings();
        Assert.Null(automatic.ReserveMiB);
        Assert.Null(automatic.ReserveBytes);
        Assert.Equal(512 * MiB, automatic.ReserveFor(512 * MiB));
        Assert.Equal(PlacementOptions.DefaultDeviceReserveBytes, automatic.ReserveFor(0));

        var set = new ResidencySettings { ReserveMiB = 2048 };
        Assert.Equal(2048 * MiB, set.ReserveBytes);
        Assert.Equal(2048 * MiB, set.ReserveFor(512 * MiB));
        Assert.Equal(0, new ResidencySettings { ReserveMiB = 0 }.ReserveFor(512 * MiB));
    }

    [Fact]
    public void SettingsFile_OldDefaultBecomesAutomatic_ChangedValuesStay()
    {
        using var dir = new TempDir();
        var path = dir.File("settings.json");

        // Files of earlier versions stored the flat reserve as ReserveMiB, 1024 by default.
        File.WriteAllText(path, """{ "Residency": { "ReserveMiB": 1024, "MaxLoadedModels": 2 } }""");
        var old = JsonSettingsService.Load(path).Residency;
        Assert.Null(old.ReserveMiB);
        Assert.Equal(2, old.MaxLoadedModels);

        File.WriteAllText(path, """{ "Residency": { "ReserveMiB": 3072 } }""");
        Assert.Equal(3072, JsonSettingsService.Load(path).Residency.ReserveMiB);

        // Saved now: a set value (1024 included) round-trips under the new key, automatic stays unset.
        JsonSettingsService.Save(path, new AppSettings { Residency = new ResidencySettings { ReserveMiB = 1024 } });
        Assert.Equal(1024, JsonSettingsService.Load(path).Residency.ReserveMiB);
        JsonSettingsService.Save(path, new AppSettings());
        Assert.DoesNotContain("ReserveMiB", File.ReadAllText(path), StringComparison.Ordinal);
        Assert.Null(JsonSettingsService.Load(path).Residency.ReserveMiB);
    }

    [Fact]
    public void FitAdvisor_KeepsTheDeviceReserve_WhenAutomatic()
    {
        using var services = new TestServices();
        services.Runtime.Memory = () =>
        [
            new DeviceMemory(FakeRuntime.Gpu.Id, FakeRuntime.Gpu.Name, true, 16L << 30, 16L << 30, true) { ReserveBytes = 512 * MiB },
        ];
        var advisor = FitAdvisor.For(services.Services);
        Assert.Equal(PlacementOptions.DefaultDeviceReserveBytes, advisor.ReserveBytes);

        // 15.25 GiB fits beside a 512 MiB reserve on 16 GiB, not beside a flat 1 GiB.
        var memory = services.Runtime.Memory();
        var footprint = new ModelFootprint(15L << 30, 256 * MiB, 0);
        var settings = new LoadSettings { DeviceId = FakeRuntime.Gpu.Id };
        var report = advisor.Plan(footprint, settings, memory);
        Assert.True(report.FitsOnDevice);
        Assert.Equal(512 * MiB, report.Devices.Single().ReserveBytes);

        var flat = FitPlanner.Plan(new FitQuery { Footprint = footprint, Targets = [memory[0] with { ReserveBytes = null }], ReserveBytes = advisor.ReserveBytes });
        Assert.False(flat.FitsOnDevice);
    }

    [Fact]
    public void ResidentModels_ShowEachDevicesReserve()
    {
        using var services = new TestServices();
        services.Runtime.GpuPlacementReserveBytes = 512 * MiB;
        var resident = new ResidentModelsViewModel(services.Services, new FakeNavigator());
        resident.Refresh();
        Assert.Equal(512 * MiB, resident.Devices.Single().ReserveBytes);
        Assert.Contains("512 MB kept free per device (automatic)", resident.PolicyText, StringComparison.Ordinal);

        services.Settings.Update(current => current with { Residency = current.Residency with { ReserveMiB = 2048 } });
        resident.Refresh();
        Assert.Equal(2048 * MiB, resident.Devices.Single().ReserveBytes);
        Assert.Contains("2048 MiB kept free per device", resident.PolicyText, StringComparison.Ordinal);
    }

    [Fact]
    public void SettingsPage_AutomaticByDefault_TurningItOffStoresTheValue()
    {
        using var services = new TestServices();
        services.Runtime.Devices = [FakeRuntime.Gpu with { PlacementReserveBytes = 512 * MiB }, FakeRuntime.Cpu];
        var page = new SettingsPageViewModel(services.Services);
        Assert.True(page.ReserveAutomatic);
        Assert.Equal(1024, page.ReserveMiB);
        Assert.Equal("Test GPU: 512 MB · CPU: 1.0 GB", page.ReserveText);

        page.ReserveAutomatic = false;
        Assert.Equal(1024, services.Settings.Current.Residency.ReserveMiB);
        page.ReserveMiB = 2048;
        Assert.Equal(2048, services.Settings.Current.Residency.ReserveMiB);
        Assert.Equal("Test GPU: 2.0 GB · CPU: 2.0 GB", page.ReserveText);

        page.ReserveAutomatic = true;
        Assert.Null(services.Settings.Current.Residency.ReserveMiB);
    }
}
