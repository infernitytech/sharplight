using Sharplight.Vision;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// Paired models stored as packages of their own (#1503): converting a speaking chat model with <see cref="ConversionOptions.PairedModels"/> writes its talker and
/// token2wav beside the package as <c>&lt;name&gt;.speech-generator.slm</c> / <c>.speech-decoder.slm</c>, and the package importer pairs them again.
/// </summary>
public class PairedPackageTests
{
    private static string TinyOmni => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-qwen2_5-omni-speech");

    [Fact]
    public void Paired_package_paths_name_the_role_beside_the_package()
    {
        string folder = Path.GetFullPath(Path.GetTempPath());
        Assert.Equal(Path.Combine(folder, "omni.speech-generator.slm"), ModelPackageImporter.PairedPackagePath(Path.Combine(folder, "omni.slm"), AuxiliaryRoles.SpeechGenerator));
        Assert.Equal(Path.Combine(folder, "omni.q8.speech-decoder.slm"), ModelPackageImporter.PairedPackagePath(Path.Combine(folder, "omni.q8.slm"), AuxiliaryRoles.SpeechDecoder));
    }

    [Fact]
    public void Only_packages_with_the_role_names_are_paired()
    {
        using var tmp = new TempDir();
        string primary = tmp.File("chat.slm");
        File.WriteAllBytes(primary, [0]);
        File.WriteAllText(tmp.File("chat.speech-generator.slm"), "not a package");
        File.WriteAllText(tmp.File("chat.talker.slm"), "not a role");
        Assert.Empty(new ModelPackageImporter().FindPairedModels(primary));
        Assert.Empty(new ModelPackageImporter().FindPairedModels(tmp.File("missing.slm")));
    }

    [Fact]
    public void A_converted_qwen25_omni_package_keeps_its_voice()
    {
        Assert.SkipUnless(File.Exists(Path.Combine(TinyOmni, "spk_dict.pt")) && File.Exists(Path.Combine(TinyOmni, "model.safetensors")), $"{TinyOmni} not present");
        using var tmp = new TempDir();
        string package = tmp.File("omni.slm");
        var result = TestHost.Packages.Convert(TinyOmni, package, new ConversionOptions { PairedModels = true }, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal([AuxiliaryRoles.SpeechDecoder, AuxiliaryRoles.SpeechGenerator], result.PairedPackages.Keys.Order(StringComparer.Ordinal));
        Assert.Equal("qwen25_omni_talker", result.PairedPackages[AuxiliaryRoles.SpeechGenerator].SourceArchitecture
            ?? result.PairedPackages[AuxiliaryRoles.SpeechGenerator].Architecture);
        var paired = TestHost.Loader.Importers.FindPairedModels(package);
        Assert.Equal(ModelPackageImporter.PairedPackagePath(package, AuxiliaryRoles.SpeechGenerator), paired[AuxiliaryRoles.SpeechGenerator]);
        Assert.Equal(ModelPackageImporter.PairedPackagePath(package, AuxiliaryRoles.SpeechDecoder), paired[AuxiliaryRoles.SpeechDecoder]);
        Assert.Equal("qwen25_omni_talker", ModelPackage.Inspect(paired[AuxiliaryRoles.SpeechGenerator]).Definition.Architecture);
        Assert.Equal("qwen25_omni_token2wav", ModelPackage.Inspect(paired[AuxiliaryRoles.SpeechDecoder]).Definition.Architecture);

        // The thinker still says that its release's talker speaks it (Qwen25OmniChatSpeech.Speaks).
        var source = new ModelPackageImporter().Open(package);
        try
        {
            Assert.Contains(source.Definition!.SourceMetadata, m => m.Key == $"{source.Definition.Architecture}.speech.qwen25_omni_talker" && m.Value is true);
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    [Fact]
    public void Without_the_option_only_the_model_is_written()
    {
        Assert.SkipUnless(File.Exists(Path.Combine(TinyOmni, "spk_dict.pt")) && File.Exists(Path.Combine(TinyOmni, "model.safetensors")), $"{TinyOmni} not present");
        using var tmp = new TempDir();
        string package = tmp.File("omni.slm");
        var result = TestHost.Packages.Convert(TinyOmni, package, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Empty(result.PairedPackages);
        Assert.Equal([package], Directory.GetFiles(tmp.Path));
        Assert.Empty(TestHost.Loader.Importers.FindPairedModels(package));
    }
}
