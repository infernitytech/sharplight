using Xunit;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// OmniVoice fine-tunes that ship only <c>model.safetensors</c> (tokenaii/Replica-Harf-EG / -SA, #194): the importer takes the base model's audio tokenizer from the
/// Hugging Face cache, and without one the loader's error names the folder to add.
/// </summary>
public sealed class OmniVoiceCodecTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "omnivoice-codec-" + Guid.NewGuid().ToString("N"));

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    private string Codec(params string[] parts)
    {
        string folder = Path.Combine([_root, .. parts]);
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.json"), "{}");
        File.WriteAllBytes(Path.Combine(folder, "model.safetensors"), []);
        return folder;
    }

    private string Model()
    {
        string folder = Path.Combine(_root, "model");
        Directory.CreateDirectory(folder);
        return folder;
    }

    private string Cache => Path.Combine(_root, "hub");

    [Fact]
    public void The_folder_next_to_the_model_wins()
    {
        string own = Codec("model", OmniVoiceHfMapping.AudioTokenizerFolder);
        Codec("hub", "models--k2-fsa--OmniVoice", "snapshots", OmniVoiceHfMapping.BaseRevision, "audio_tokenizer");
        Assert.Equal(own, OmniVoiceHfMapping.FindCompanions(Model(), [Cache])[AuxiliaryRoles.Vocoder]);
    }

    [Fact]
    public void A_fine_tune_takes_the_pinned_base_tokenizer_from_the_cache()
    {
        Codec("hub", "models--k2-fsa--OmniVoice", "snapshots", "0000000000000000000000000000000000000000", "audio_tokenizer");
        string pinned = Codec("hub", "models--k2-fsa--OmniVoice", "snapshots", OmniVoiceHfMapping.BaseRevision, "audio_tokenizer");
        Codec("hub", "models--eustlb--higgs-audio-v2-tokenizer", "snapshots", "abc");
        Assert.Equal(Path.GetFullPath(pinned), OmniVoiceHfMapping.FindCompanions(Model(), [Cache])[AuxiliaryRoles.Vocoder]);
    }

    [Fact]
    public void The_package_s_tokenizer_repository_is_the_fallback()
    {
        Directory.CreateDirectory(Path.Combine(Cache, "models--k2-fsa--OmniVoice", "snapshots", OmniVoiceHfMapping.BaseRevision));   // a snapshot without the tokenizer
        string codec = Codec("hub", "models--eustlb--higgs-audio-v2-tokenizer", "snapshots", "abc");
        Assert.Equal(Path.GetFullPath(codec), OmniVoiceHfMapping.FindCompanions(Model(), [Cache])[AuxiliaryRoles.Vocoder]);
    }

    [Fact]
    public void Without_a_tokenizer_there_is_no_companion()
    {
        Directory.CreateDirectory(Path.Combine(Cache, "models--k2-fsa--OmniVoice", "snapshots", OmniVoiceHfMapping.BaseRevision, "audio_tokenizer"));   // no files
        Assert.Empty(OmniVoiceHfMapping.FindCompanions(Model(), [Cache, Path.Combine(_root, "missing")]));
    }

    [Fact]
    public void Without_a_tokenizer_the_error_names_the_base_folder()
    {
        var source = new ModelSource
        {
            Format = "test",
            Architecture = "omnivoice",
            Metadata = new Dictionary<string, object>(),
            Weights = new Dictionary<string, WeightInfo>(),
            Path = "/models/Replica-Harf-EG",
        };
        var error = Assert.Throws<NotSupportedException>(() => TestHost.Loader.Build(new ModelSourceSet { Primary = source }));
        Assert.Contains("audio_tokenizer/ folder of k2-fsa/OmniVoice", error.Message, StringComparison.Ordinal);
        Assert.Contains("'/models/Replica-Harf-EG' has none", error.Message, StringComparison.Ordinal);
    }
}
