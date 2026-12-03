using System.Runtime.InteropServices;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// openbmb's MiniCPM-o 4.5 TTS GGUF (<c>openbmb/MiniCPM-o-4_5-gguf</c>, <c>tts/MiniCPM-o-4_5-tts-F16.gguf</c>: <c>MiniCPMTTS</c> of the release's
/// <c>modeling_minicpmo.py</c>, written as <c>general.architecture</c> <c>llama</c>) → canonical <c>minicpmo_tts</c> (documented on
/// <c>MiniCpmoTtsAdapter</c>). The Llama backbone's layers map as llama's (<see cref="DecoderGgufMapping"/>, q / k rows un-permuted); the TTS parts:
/// <c>emb_code.0</c> (the S3 token embedding) → <c>token_embedding.weight</c>, <c>head_code.0</c> (the weight-normed code head, folded, stored transposed
/// [768, 6562]) → <c>lm_head.weight</c> [6562, 768], <c>emb_text</c> (the LLM-vocabulary embedding) → <c>minicpmo_tts.text_embedding.weight</c>,
/// <c>projector_semantic.linear{1,2}</c> (the LLM hidden-state projector) → <c>minicpmo_tts.projector.linear{1,2}.*</c>. Left out: <c>token_embd</c> (a
/// table the generator never reads) and <c>projector_spk</c> (the 4.5 condition has no speaker rows). The separate <c>tts/MiniCPM-o-4_5-projector-F16.gguf</c>
/// holds the same four tensors as <c>projector_semantic</c>, bit for bit, so the TTS GGUF alone is the model. The release's ids that the file does not
/// store (<c>tts_config</c> of <c>config.json</c>: <c>audio_bos_token_id</c>, <c>text_eos_token_id</c>, <c>normalize_projected_hidden</c>; the
/// <c>TTSSamplingParams</c> defaults; <c>min_new_token</c>; the silence token MiniCPM-o puts before each turn's tokens) are written as
/// <c>minicpmo_tts.*</c>. Reached through <see cref="DecoderGgufMapping"/>'s <see cref="IGgufArchitectureMapping.ForLayout"/>.
/// </summary>
internal sealed class MiniCpmoTtsGgufMapping : IGgufArchitectureMapping
{
    /// <summary>The canonical architecture id.</summary>
    public const string CanonicalArchitecture = "minicpmo_tts";

    private const string Prefix = CanonicalArchitecture + ".";
    private const string CodeEmbedding = "emb_code.0.weight";
    private const string CodeHead = "head_code.0.weight";
    private const string TextEmbedding = "emb_text.weight";
    private const string Projector = "projector_semantic.";

    /// <summary>The whole mapping, shared.</summary>
    public static readonly MiniCpmoTtsGgufMapping Instance = new();

    private readonly DecoderGgufMapping _decoder = new();

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["llama"];

    /// <inheritdoc/>
    public string Architecture => CanonicalArchitecture;

    /// <summary>The tensors that tell MiniCPM-o's TTS from other <c>llama</c> files (<see cref="Matches"/>).</summary>
    public static IReadOnlyList<string> TensorNames { get; } = [CodeEmbedding, CodeHead, TextEmbedding];

    /// <summary>Whether a <c>llama</c> file is MiniCPM-o's TTS (it has the code embedding, code head and text embedding).</summary>
    /// <param name="g">The metadata view.</param>
    public static bool Matches(GgufMetadataView g)
        => g.GgufArchitecture == "llama" && g.Tensor(CodeEmbedding) is not null && g.Tensor(CodeHead) is not null && g.Tensor(TextEmbedding) is not null;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        foreach (string name in new[] { Projector + "linear1.weight", Projector + "linear1.bias", Projector + "linear2.weight", Projector + "linear2.bias", "output_norm.weight" })
        {
            if (g.Tensor(name) is null)
            {
                yield return $"The MiniCPM-o TTS GGUF lacks '{name}'.";
            }
        }

        if (g.Tensor(CodeHead) is { } head && g.Tensor(CodeEmbedding) is { } embedding && head.Shape[1].Fixed != embedding.Shape[0].Fixed)
        {
            yield return "The MiniCPM-o TTS GGUF's code head and code embedding disagree on the number of codes.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        var md = new Dictionary<string, object>(_decoder.MapHyperParameters(g), StringComparer.Ordinal);
        int codes = (int)g.Tensor(CodeEmbedding)!.Shape[0].Fixed;

        // tts_config of openbmb/MiniCPM-o-4_5's config.json.
        md[Prefix + "audio_bos"] = 151687;
        md[Prefix + "text_eos"] = 151692;
        md[Prefix + "end_token"] = codes - 1;
        md[Prefix + "llm_hidden_size"] = (int)g.Tensor(Projector + "linear1.weight")!.Shape[1].Fixed;
        md[Prefix + "normalize_hidden"] = true;

        // MiniCPMTTS.generate's min_new_token and max_new_token, and the 0.12 s of silence (three 4218 tokens) token2wav gets before each turn's tokens.
        md[Prefix + "min_tokens"] = 50;
        md[Prefix + "max_tokens"] = 2048;
        md[Prefix + "silence_token"] = 4218;
        md[Prefix + "silence_tokens"] = 3;

        // TTSSamplingParams (utils.py); the repetition penalty's window is gen_logits' 16.
        md[Prefix + "sampling.temperature"] = 0.8f;
        md[Prefix + "sampling.top_p"] = 0.85f;
        md[Prefix + "sampling.top_k"] = 25;
        md[Prefix + "sampling.repetition_penalty"] = 1.05f;
        md[Prefix + "sampling.repetition_window"] = 16;
        return md;
    }

    /// <inheritdoc/>
    public bool IgnoresTensor(string ggufName, GgufMetadataView gguf)
        => ggufName == "token_embd.weight" || ggufName.StartsWith("projector_spk.", StringComparison.Ordinal);

    /// <inheritdoc/>
    public string? MapWeightName(string ggufName, GgufMetadataView g) => ggufName switch
    {
        CodeEmbedding => "token_embedding.weight",
        CodeHead => "lm_head.weight",
        TextEmbedding => Prefix + "text_embedding.weight",
        _ when ggufName.StartsWith(Projector, StringComparison.Ordinal) => Prefix + "projector." + ggufName[Projector.Length..],
        _ => _decoder.MapWeightName(ggufName, g),
    };

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        if (weight.Name != "lm_head.weight")
        {
            return _decoder.MapWeight(weight, g);
        }

        // Stored [hidden, codes] (the transpose of a linear weight): transposed once into f32 [codes, hidden].
        int hidden = (int)weight.Shape[0].Fixed;
        int codes = (int)weight.Shape[1].Fixed;
        var source = weight;
        return WeightInfo.Derived(weight.Name, DataType.F32, new Shape(codes, hidden), () =>
        {
            var stored = WeightConversions.ReadFloats(source);
            var transposed = new float[stored.Length];
            for (int h = 0; h < hidden; h++)
            {
                for (int c = 0; c < codes; c++)
                {
                    transposed[(c * hidden) + h] = stored[(h * codes) + c];
                }
            }

            return MemoryMarshal.AsBytes(transposed.AsSpan()).ToArray();
        });
    }
}
