using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The shape of a pi0 policy (<see cref="Pi0Adapter"/>): the widths and depths come from the weights, the head counts, epsilons and the flow
/// settings from the <c>pi0.*</c> hyper-parameters.
/// </summary>
/// <param name="VisionHidden">SigLIP's width.</param>
/// <param name="VisionLayers">SigLIP's layers.</param>
/// <param name="VisionHeads">SigLIP's attention heads.</param>
/// <param name="VisionEps">SigLIP's LayerNorm epsilon.</param>
/// <param name="Patch">The patch side.</param>
/// <param name="ImageSize">The side of the square camera image the tower sees.</param>
/// <param name="TextHidden">The PaliGemma language model's width.</param>
/// <param name="TextLayers">Its layers (the action expert has as many: they share attention layer by layer).</param>
/// <param name="ExpertHidden">The action expert's width.</param>
/// <param name="Heads">Query heads of both decoders.</param>
/// <param name="KvHeads">Key-value heads of both decoders.</param>
/// <param name="HeadDim">Head width of both decoders.</param>
/// <param name="NormEps">The decoders' RMS norm epsilon.</param>
/// <param name="RopeBase">The decoders' rotary base.</param>
/// <param name="Horizon">The action chunk length.</param>
/// <param name="MaxStateDim">The padded state width.</param>
/// <param name="MaxActionDim">The padded action width.</param>
/// <param name="Steps">Euler steps of the flow.</param>
/// <param name="MinPeriod">Shortest period of the sinusoidal timestep embedding.</param>
/// <param name="MaxPeriod">Longest period of the sinusoidal timestep embedding.</param>
internal sealed record Pi0Parameters(int VisionHidden, int VisionLayers, int VisionHeads, float VisionEps, int Patch, int ImageSize, int TextHidden, int TextLayers,
    int ExpertHidden, int Heads, int KvHeads, int HeadDim, float NormEps, float RopeBase, int Horizon, int MaxStateDim, int MaxActionDim, int Steps,
    double MinPeriod, double MaxPeriod)
{
    /// <summary>The image rows per camera.</summary>
    public int ImageRows => (ImageSize / Patch) * (ImageSize / Patch);

    /// <summary>Reads the parameters of a pi0 source.</summary>
    /// <param name="src">The model source.</param>
    public static Pi0Parameters From(ModelSource src)
    {
        long Rows(string name) => (src.Weight(name) ?? throw new InvalidDataException($"pi0: the weight '{name}' is missing.")).Shape[0].Fixed;
        long Columns(string name) => (src.Weight(name) ?? throw new InvalidDataException($"pi0: the weight '{name}' is missing.")).Shape[1].Fixed;
        int Count(string prefix)
        {
            int n = 0;
            while (src.Weight($"{prefix}layers.{n}.attention.q.weight") is not null)
            {
                n++;
            }

            return n;
        }

        int visionHidden = (int)Rows("vision.patch_embed.weight");
        int heads = src.Arch(Pi0Keys.HeadCount, 8);
        int headDim = (int)(Rows(Pi0Adapter.TextPrefix + "layers.0.attention.q.weight") / heads);
        int textLayers = Count(Pi0Adapter.TextPrefix);
        int expertLayers = Count(Pi0Adapter.ExpertPrefix);
        if (textLayers == 0 || expertLayers != textLayers)
        {
            throw new InvalidDataException($"pi0: the language model has {textLayers} layers, the action expert {expertLayers} (they share attention layer by layer).");
        }

        if (Rows(Pi0Adapter.ExpertPrefix + "layers.0.attention.q.weight") != (long)heads * headDim)
        {
            throw new InvalidDataException("pi0: the action expert's attention heads differ from the language model's.");
        }

        return new Pi0Parameters(
            visionHidden,
            Count("vision."),
            visionHidden / src.Arch(Pi0Keys.VisionHeadSize, 72),
            src.Arch(Pi0Keys.VisionNormEps, 1e-6f),
            src.Arch(Pi0Keys.PatchSize, 14),
            src.Arch(Pi0Keys.ImageSize, 224),
            (int)Columns(Pi0Adapter.TextPrefix + "token_embd.weight"),
            textLayers,
            (int)Rows(Pi0Adapter.ExpertPrefix + "layers.0.attention.o.weight"),
            heads,
            (int)(Rows(Pi0Adapter.TextPrefix + "layers.0.attention.k.weight") / headDim),
            headDim,
            src.Arch(Pi0Keys.NormEps, 1e-6f),
            src.Arch(Pi0Keys.RopeBase, 10000f),
            src.Arch(Pi0Keys.Horizon, 50),
            (int)Columns(Pi0Adapter.ActionPrefix + "state_proj.weight"),
            (int)Rows(Pi0Adapter.ActionPrefix + "out_proj.weight"),
            src.Arch(Pi0Keys.Steps, 10),
            src.Arch(Pi0Keys.MinPeriod, 4e-3),
            src.Arch(Pi0Keys.MaxPeriod, 4.0));
    }
}
