using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// <see cref="CompilationArtifacts.CompletePortableCodeAsync"/> (#670): a load's recorded portable code completed by the provider's portable
/// stage (Metal: metallibs) ends up in the export and in the device stage's input, through the provider-neutral hook.
/// </summary>
public class PortableCodeCompletionTests
{
    [Fact]
    public async Task CompletedEntriesAreRecordedExportedAndCompiledByTheDeviceStage()
    {
        var device = new FakeArtifactDevice();
        var twin = new FakeArtifactDevice(); // same profile: shares the code set, completed once
        var artifacts = new CompilationArtifacts();
        artifacts.For(device)!.Put("kernel/a", new byte[] { 1 });
        artifacts.For(device)!.Put("kernel/b", new byte[] { 2 });
        Assert.NotNull(artifacts.For(twin));
        var provider = new CompletingCodeProvider();

        Assert.Equal(2, await artifacts.CompletePortableCodeAsync([provider], TestContext.Current.CancellationToken));
        Assert.Single(provider.Completed);
        Assert.Equal(["kernel/a", "kernel/b"], provider.Completed[0].Entries.Keys.Order());

        var code = Assert.Single(artifacts.Export(new HashSet<string> { ArtifactTiers.Code }));
        Assert.Equal(["kernel/a", "kernel/b", "lib/a", "lib/b"], code.Entries.Keys.Order());
        Assert.Equal(new byte[] { 9, 2 }, code.Entries["lib/b"].ToArray());
        Assert.Contains("lib/a", artifacts.PortableCodeFor(twin).Entries.Keys);

        // The device stage compiles from the completed code (one device identity: compiled once).
        await artifacts.CompileDeviceCodeAsync([provider], TestContext.Current.CancellationToken);
        Assert.Contains("lib/a", Assert.Single(provider.DeviceStageInputs).Entries.Keys);

        // Completing again adds nothing.
        Assert.Equal(0, await artifacts.CompletePortableCodeAsync([provider], TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task ProvidersWithoutAPortableAdditionAndOtherProvidersLeaveTheRecordingUnchanged()
    {
        var device = new FakeArtifactDevice();
        var artifacts = new CompilationArtifacts();
        artifacts.For(device)!.Put("kernel/a", new byte[] { 1 });
        artifacts.For(new Cpu.CpuProvider().OpenDevice(new Cpu.CpuProvider().GetDevices()[0])); // no targets: no cache, skipped

        var plain = new CompletingCodeProvider { Completes = false };
        Assert.Equal(0, await artifacts.CompletePortableCodeAsync([plain, new Cpu.CpuProvider()], TestContext.Current.CancellationToken));
        Assert.Single(plain.Completed);

        // A provider of another name is never asked.
        Assert.Equal(0, await artifacts.CompletePortableCodeAsync([new Cpu.CpuProvider()], TestContext.Current.CancellationToken));
        Assert.Equal(["kernel/a"], artifacts.PortableCodeFor(device).Entries.Keys);
    }

    [Fact]
    public async Task TheInterfaceDefaultReturnsThePortableCodeItself()
    {
        IExecutionProvider cpu = new Cpu.CpuProvider();
        var portable = PortableCodeSet.Empty("cpu");
        Assert.Same(portable, await cpu.CompletePortableCodeAsync(new FakeArtifactDevice(), portable, cancellationToken: TestContext.Current.CancellationToken));
    }
}
