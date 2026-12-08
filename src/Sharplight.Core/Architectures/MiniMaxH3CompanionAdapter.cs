using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Loads a MiniMax H3 transformer file with its companions, each a stand-alone file that opens as a <c>minimax_h3</c> source of its own: the
/// video VAE (<see cref="AuxiliaryRoles.Vae"/>: weights <c>vae.*</c>, metadata <c>minimax_h3.vae.*</c>) and the audio VAE
/// (<see cref="AuxiliaryRoles.AudioVae"/>: weights <c>audio_vae.*</c>, metadata <c>minimax_h3.audio_vae.*</c>). They are merged into the
/// transformer's source, which <see cref="MiniMaxH3Adapter"/> builds.
/// </summary>
internal sealed class MiniMaxH3CompanionAdapter : DiffusionCompanionAdapter
{
    private static readonly Dictionary<string, CompanionSlot> s_slots = new(StringComparer.Ordinal)
    {
        [AuxiliaryRoles.Vae] = Part("vae"),
        [AuxiliaryRoles.AudioVae] = Part("audio_vae"),
        [AuxiliaryRoles.TextEncoder] = LanguageModel(MiniMaxH3Adapter.TextEncoderPrefix, "text_encoder_source", "decoder"),
    };

    /// <inheritdoc/>
    public override string Name => "MiniMax H3 with companion sources";

    /// <inheritdoc/>
    protected override string Architecture => MiniMaxH3Adapter.Architecture;

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, CompanionSlot> Slots => s_slots;

    /// <inheritdoc/>
    protected override ModelDefinition BuildMerged(ModelSource merged, AdapterOptions options)
        => new MiniMaxH3Adapter().Build(new ModelSourceSet { Primary = merged }, options);

    // A part of the model in its own file: weights under {key}., metadata under minimax_h3.{key}.
    private static CompanionSlot Part(string key)
        => new([MiniMaxH3Adapter.Architecture], key + ".", name => name.StartsWith(key + ".", StringComparison.Ordinal) ? name : null,
            MiniMaxH3Adapter.Architecture + "." + key + ".", key, null, []);
}
