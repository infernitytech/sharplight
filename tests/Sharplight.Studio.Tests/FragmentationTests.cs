using Sharplight.Studio.Services.Maintenance;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Inspector;
using Sharplight.Studio.ViewModels.Models;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Fragmented model files in the library (#946): the badge and notice from a background check, the notice after a load, the inspector's
/// notice and *Defragment (copy)* over real files with a fake measurement (a really fragmented file cannot be made on purpose).
/// </summary>
public sealed class FragmentationTests
{
    private static CancellationToken Token => TestContext.Current.CancellationToken;

    private static async Task<(LibraryViewModel Library, FakeNavigator Navigator)> OpenAsync(MaintenanceFixture fixture)
    {
        var navigator = new FakeNavigator();
        var library = new LibraryViewModel(fixture.Services, navigator);
        await library.RefreshAsync();
        await library.FragmentationCheck;
        return (library, navigator);
    }

    private static void MarkFragmented(MaintenanceFixture fixture, string package)
        => fixture.Fragmentation.Fragmented[package] = [FakeFragmentationProbe.Pieces(package)];

    [Fact]
    public async Task TheLibraryMarksFragmentedModels_AndChecksEachFileOnceWhileUnchanged()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        fixture.AddModel("fine");
        MarkFragmented(fixture, slow.PackagePath);

        var (library, _) = await OpenAsync(fixture);

        var entry = library.Entries.Single(item => item.Entry.Id == "slow");
        Assert.True(entry.IsFragmented);
        Assert.True(entry.CanDefragment);
        Assert.Contains($"{524288:N0} pieces of 8 KiB", entry.FragmentationText, StringComparison.Ordinal);
        Assert.Contains("Defragment (copy)", entry.FragmentationText, StringComparison.Ordinal);
        Assert.Contains(Path.GetFileName(slow.PackagePath), entry.FragmentationTip, StringComparison.Ordinal);
        Assert.False(library.Entries.Single(item => item.Entry.Id == "fine").IsFragmented);
        Assert.Equal(2, fixture.Fragmentation.Checked.Count);

        await library.RefreshAsync();
        await library.FragmentationCheck;
        Assert.Equal(2, fixture.Fragmentation.Checked.Count);
        Assert.True(library.Entries.Single(item => item.Entry.Id == "slow").IsFragmented);
    }

    [Fact]
    public async Task WithoutSupportNothingIsChecked()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        MarkFragmented(fixture, slow.PackagePath);
        fixture.Fragmentation.IsSupported = false;

        var (library, _) = await OpenAsync(fixture);

        Assert.False(library.Entries.Single().IsFragmented);
        Assert.Empty(fixture.Fragmentation.Checked);
    }

    [Fact]
    public async Task LoadingAFragmentedModel_ShowsTheNoticeUntilDismissed()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        var fine = fixture.AddModel("fine");
        var (library, navigator) = await OpenAsync(fixture);
        MarkFragmented(fixture, slow.PackagePath);
        File.SetLastWriteTimeUtc(slow.PackagePath, DateTime.UtcNow.AddMinutes(1));

        fixture.MakeResident(fine);
        await WaitForAsync(() => library.Entries.Single(item => item.Entry.Id == "fine").IsLoaded);
        Assert.False(library.HasLoadFragmentationNotice);

        fixture.MakeResident(slow);
        var entry = library.Entries.Single(item => item.Entry.Id == "slow");
        await WaitForAsync(() => library.HasLoadFragmentationNotice);

        Assert.StartsWith("tests/slow loaded slowly: ", library.LoadFragmentationNotice, StringComparison.Ordinal);
        Assert.Contains("Unload it, then use Defragment (copy)", library.LoadFragmentationNotice, StringComparison.Ordinal);
        Assert.Same(entry, library.LoadFragmentationEntry);
        Assert.True(entry.IsFragmented);
        Assert.False(entry.CanDefragment);
        Assert.Contains("Unload the model", entry.DefragmentHint, StringComparison.Ordinal);

        library.ShowFragmentedModelCommand.Execute(null);
        Assert.Contains("library", navigator.Visited);
        Assert.False(library.HasLoadFragmentationNotice);
    }

    [Fact]
    public async Task Defragment_AsksFirst_ThenReplacesTheFileWithACopyOfTheSameBytes()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        File.AppendAllBytes(slow.PackagePath, RandomBytes(20 << 20));
        byte[] before = File.ReadAllBytes(slow.PackagePath);
        MarkFragmented(fixture, slow.PackagePath);
        var (library, _) = await OpenAsync(fixture);
        var entry = library.Entries.Single();

        await library.DefragmentCommand.ExecuteAsync(entry);

        Assert.NotNull(library.Confirmation);
        Assert.Contains("Defragment tests/slow?", library.Confirmation.Message, StringComparison.Ordinal);
        Assert.Contains("must be free", library.Confirmation.Message, StringComparison.Ordinal);
        Assert.Equal("Defragment (copy)", library.Confirmation.ConfirmText);
        Assert.Equal(before, File.ReadAllBytes(slow.PackagePath));

        // The copy is no longer fragmented: the check after the rewrite reports nothing for the new file.
        fixture.Fragmentation.Fragmented.Clear();
        var written = DateTime.UtcNow.AddDays(-3);
        File.SetLastWriteTimeUtc(slow.PackagePath, written);
        await library.Confirmation.ConfirmCommand.ExecuteAsync(null);

        Assert.Equal(before, File.ReadAllBytes(slow.PackagePath));
        Assert.False(File.Exists(slow.PackagePath + ModelMaintenanceService.DefragmentSuffix));
        Assert.True(File.GetLastWriteTimeUtc(slow.PackagePath) > written.AddDays(1), "the file was not rewritten");

        Assert.Contains($"Defragmented tests/slow: ~{524288:N0} pieces → 3 pieces.", library.Status, StringComparison.Ordinal);
        Assert.False(entry.IsFragmented);
        Assert.False(entry.IsDefragmenting);
    }

    [Fact]
    public async Task DefragmentingAResidentModel_OffersToUnloadIt_AndCopiesNothing()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        MarkFragmented(fixture, slow.PackagePath);
        var (library, _) = await OpenAsync(fixture);
        fixture.MakeResident(slow);
        var entry = library.Entries.Single();
        await WaitForAsync(() => entry.IsLoaded);

        await library.DefragmentCommand.ExecuteAsync(entry);

        Assert.Contains("Unload slow before defragmenting it.", library.Status, StringComparison.Ordinal);
        Assert.NotNull(library.Confirmation);
        Assert.Equal("Unload slow", library.Confirmation.ConfirmText);

        var service = await Assert.ThrowsAsync<ModelInUseException>(() =>
            fixture.Maintenance.DefragmentAsync(entry.Entry, entry.Fragmented, null, Token));
        Assert.Contains("resident", service.Message, StringComparison.Ordinal);
        Assert.False(File.Exists(slow.PackagePath + ModelMaintenanceService.DefragmentSuffix));
    }

    [Fact]
    public async Task Defragment_RefusesWithoutTheFilesSizeFree_AndKeepsTheOriginal()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        MarkFragmented(fixture, slow.PackagePath);
        var entry = await fixture.EntryAsync(slow);
        byte[] before = File.ReadAllBytes(slow.PackagePath);
        fixture.Fragmentation.Free = before.Length - 1;

        var error = await Assert.ThrowsAsync<IOException>(() =>
            fixture.Maintenance.DefragmentAsync(entry, fixture.Fragmentation.Fragmented[slow.PackagePath], null, Token));

        Assert.Contains("free on its volume", error.Message, StringComparison.Ordinal);
        Assert.Equal(before, File.ReadAllBytes(slow.PackagePath));
        Assert.False(File.Exists(slow.PackagePath + ModelMaintenanceService.DefragmentSuffix));
    }

    [Fact]
    public async Task CancellingADefragmentation_LeavesTheOriginalAndNoCopy()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        File.AppendAllBytes(slow.PackagePath, RandomBytes(24 << 20));
        byte[] before = File.ReadAllBytes(slow.PackagePath);
        MarkFragmented(fixture, slow.PackagePath);
        var entry = await fixture.EntryAsync(slow);
        using var cancellation = new CancellationTokenSource();
        var reports = new List<MaintenanceProgress>();
        var progress = new SyncProgress(report =>
        {
            reports.Add(report);
            if (report.Done > 0)
            {
                cancellation.Cancel();
            }
        });

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            fixture.Maintenance.DefragmentAsync(entry, fixture.Fragmentation.Fragmented[slow.PackagePath], progress, cancellation.Token));

        Assert.Equal(before, File.ReadAllBytes(slow.PackagePath));
        Assert.False(File.Exists(slow.PackagePath + ModelMaintenanceService.DefragmentSuffix));
        Assert.All(reports, report => Assert.Equal(before.Length, report.Total));
        Assert.StartsWith("Defragmenting tests/slow", reports[0].Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TheInspectorShowsTheNotice_AndItsDefragmentGoesBackToTheLibrary()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        MarkFragmented(fixture, slow.PackagePath);
        var (library, _) = await OpenAsync(fixture);
        var entry = library.Entries.Single();

        await library.InspectCommand.ExecuteAsync(entry);
        var inspector = Assert.IsType<PackageInspectorViewModel>(library.Inspector);
        await WaitForAsync(() => inspector.HasFragmentationNotice);

        Assert.Contains("pieces of 8 KiB", inspector.FragmentationNotice, StringComparison.Ordinal);
        Assert.True(inspector.CanDefragment);

        await inspector.DefragmentCommand.ExecuteAsync(null);
        Assert.Null(library.Inspector);
        Assert.NotNull(library.Confirmation);
        Assert.Contains("Defragment tests/slow?", library.Confirmation.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TheMaintenanceCheckNeverThrows_AndIsEmptyWithoutSupport()
    {
        using var fixture = new MaintenanceFixture();
        var slow = fixture.AddModel("slow");
        var entry = await fixture.EntryAsync(slow);
        MarkFragmented(fixture, slow.PackagePath);

        Assert.Single(await fixture.Maintenance.FindFragmentedAsync(entry, Token));
        fixture.Fragmentation.IsSupported = false;
        Assert.Empty(await fixture.Maintenance.FindFragmentedAsync(entry, Token));
        Assert.False(fixture.Maintenance.CanCheckFragmentation);
    }

    [Fact]
    public void TheRealProbe_ReportsAHealthyFreshFileAsNotFragmented()
    {
        using var dir = new TempDir();
        string file = dir.File("small.bin");
        File.WriteAllBytes(file, RandomBytes(4 << 20));
        var probe = new FragmentationProbe();

        Assert.Empty(probe.FindFragmented(file));
        Assert.True(probe.FreeBytes(Path.GetDirectoryName(file)!) > 0);
        if (probe.IsSupported && probe.Measure(file) is { } measured)
        {
            Assert.False(measured.IsFragmented);
            Assert.True(measured.Extents >= 1);
        }
    }

    private static byte[] RandomBytes(int count)
    {
        var bytes = new byte[count];
        new Random(946).NextBytes(bytes);
        return bytes;
    }

    private static async Task WaitForAsync(Func<bool> condition)
    {
        for (int i = 0; i < 200 && !condition(); i++)
        {
            await Task.Delay(10, Token);
        }

        Assert.True(condition());
    }

    [Fact]
    public void TheNoticeSaysFreeSpaceFirstOnANearlyFullDisk()
    {
        var file = FakeFragmentationProbe.Pieces("/models/m.gguf");
        string roomy = LibraryEntryViewModel.DescribeFragmentation([file with { VolumeFreeBytes = 200L << 30, VolumeTotalBytes = 245L << 30 }]);
        Assert.Contains("Defragment (copy) rewrites it", roomy, StringComparison.Ordinal);
        string full = LibraryEntryViewModel.DescribeFragmentation([file with { VolumeFreeBytes = 6L << 30, VolumeTotalBytes = 245L << 30 }]);
        Assert.Contains("free disk space first", full, StringComparison.Ordinal);
    }

    private sealed class SyncProgress(Action<MaintenanceProgress> report) : IProgress<MaintenanceProgress>
    {
        public void Report(MaintenanceProgress value) => report(value);
    }
}
