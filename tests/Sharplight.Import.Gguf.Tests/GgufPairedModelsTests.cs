using Sharplight.Tensors;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary>
/// <see cref="GgufImporter.FindPairedModels"/> (#1058): a text GGUF with openbmb's MiniCPM-o 4.5 layout beside it (<c>tts/</c> with the TTS GGUF and the projector,
/// <c>token2wav-gguf/</c>) gets its speech generator and decoder; they never become companions of the text model. MiniCPM-o 2.6's <c>tts/</c> folder (#1162) is
/// the generator alone.
/// </summary>
public sealed class GgufPairedModelsTests : IDisposable
{
    private readonly DirectoryInfo _folder = Directory.CreateTempSubdirectory("paired-");

    public void Dispose() => _folder.Delete(recursive: true);

    private string Text => Path.Combine(_folder.FullName, "MiniCPM-o-4_5-Q4_K_M.gguf");

    private string Tts => Path.Combine(_folder.FullName, "tts", "MiniCPM-o-4_5-tts-F16.gguf");

    private string Token2Wav => Path.Combine(_folder.FullName, "token2wav-gguf");

    private static void WriteGguf(string path, string architecture, params string[] tensors)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var writer = new GgufWriter().AddMetadata("general.architecture", architecture);
        foreach (string tensor in tensors)
        {
            writer.AddTensor(tensor, DataType.F32, new byte[16], 4);
        }

        writer.Write(path);
    }

    private void Layout(bool token2wav = true, bool tts = true)
    {
        WriteGguf(Text, "qwen3", "token_embd.weight");
        if (tts)
        {
            // The projector file sorts first and holds projector_semantic only; the TTS GGUF is a llama file with the code embedding and head.
            WriteGguf(Path.Combine(_folder.FullName, "tts", "MiniCPM-o-4_5-projector-F16.gguf"), "llama", "linear1.weight");
            WriteGguf(Tts, "llama", "emb_code.0.weight", "head_code.0.weight", "emb_text.weight");
        }

        if (token2wav)
        {
            Directory.CreateDirectory(Token2Wav);
            foreach (string file in new[] { "encoder.gguf", "flow_extra.gguf", "flow_matching.gguf", "hifigan2.gguf", "prompt_cache.gguf" })
            {
                File.WriteAllBytes(Path.Combine(Token2Wav, file), [0]);
            }
        }
    }

    [Fact]
    public void Text_gguf_with_the_hub_layout_pairs_the_tts_gguf_and_token2wav()
    {
        Layout();
        var paired = new GgufImporter().FindPairedModels(Text);
        Assert.Equal(2, paired.Count);
        Assert.Equal(Tts, paired[AuxiliaryRoles.SpeechGenerator]);
        Assert.Equal(Token2Wav, paired[AuxiliaryRoles.SpeechDecoder]);
        Assert.DoesNotContain(AuxiliaryRoles.SpeechGenerator, new GgufImporter().FindCompanions(Text).Keys);
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void Both_speech_models_or_none(bool token2wav, bool tts)
    {
        Layout(token2wav, tts);
        Assert.Empty(new GgufImporter().FindPairedModels(Text));
    }

    [Fact]
    public void A_llama_file_without_the_code_tensors_is_not_the_tts()
    {
        Layout(tts: false);
        WriteGguf(Path.Combine(_folder.FullName, "tts", "other.gguf"), "llama", "token_embd.weight");
        Assert.Empty(new GgufImporter().FindPairedModels(Text));
        Assert.Empty(new GgufImporter().FindPairedModels(Path.Combine(_folder.FullName, "missing.gguf")));
    }

    private string Tts26 => Path.Combine(_folder.FullName, "tts");

    private void Layout26(string ttsModelType = "conditional_chattts", bool vocos = true)
    {
        WriteGguf(Text, "qwen2", "token_embd.weight");
        Directory.CreateDirectory(Path.Combine(Tts26, "assets", "chattts_tokenizer"));
        File.WriteAllText(Path.Combine(Tts26, "config.json"), $$$"""{"architectures": ["MiniCPMO"], "tts_config": {"model_type": "{{{ttsModelType}}}"}}""");
        File.WriteAllText(Path.Combine(Tts26, "assets", "chattts_tokenizer", "tokenizer.json"), "{}");
        if (vocos)
        {
            File.WriteAllBytes(Path.Combine(Tts26, "assets", "Vocos.pt"), [0]);
        }
    }

    [Fact]
    public void Text_gguf_with_a_minicpmo26_tts_folder_pairs_the_folder_as_generator_alone()
    {
        Layout26();
        var paired = new GgufImporter().FindPairedModels(Text);
        Assert.Single(paired);
        Assert.Equal(Tts26, paired[AuxiliaryRoles.SpeechGenerator]);
        Assert.DoesNotContain(AuxiliaryRoles.SpeechGenerator, new GgufImporter().FindCompanions(Text).Keys);
    }

    [Theory]
    [InlineData("minicpmtts", true)]
    [InlineData("conditional_chattts", false)]
    public void A_tts_folder_without_the_chattts_config_or_vocos_is_not_minicpmo26s(string ttsModelType, bool vocos)
    {
        Layout26(ttsModelType, vocos);
        Assert.Empty(new GgufImporter().FindPairedModels(Text));
    }
}
