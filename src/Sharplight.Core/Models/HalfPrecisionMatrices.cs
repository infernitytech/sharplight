using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// Stores the F32 matrices of a model as F16 at load (<see cref="Tasks.TaskLoadOptions.WeightStorage"/>): rank ≥ 2 F32 weights
/// are converted lazily when they are uploaded; norms, biases, quantized and 16-bit weights and prebuilt (package) definitions are kept.
/// </summary>
internal static class HalfPrecisionMatrices
{
    /// <summary>Whether <paramref name="storage"/> turns the conversion on for <paramref name="devices"/>.</summary>
    public static bool Enabled(Tasks.WeightStorage storage, IEnumerable<DeviceSlot> devices) => storage switch
    {
        Tasks.WeightStorage.Half => true,
        Tasks.WeightStorage.HalfOnGpu => devices.FirstOrDefault()?.Device.Info.Kind is not (null or DeviceKind.Cpu),
        _ => false,
    };

    /// <summary>The source transform of <see cref="ModelLoader"/> that converts the primary source's matrices.</summary>
    public static ModelSourceSet Transform(ModelSourceSet sources) => new() { Primary = Convert(sources.Primary), Auxiliary = sources.Auxiliary };

    private static ModelSource Convert(ModelSource s)
    {
        if (s.Definition is not null || !s.Weights.Values.Any(IsHalved))
        {
            return s;
        }

        var weights = s.Weights.ToDictionary(kv => kv.Key, kv => IsHalved(kv.Value) ? ToHalf(kv.Value) : kv.Value);
        return new ModelSource
        {
            Format = s.Format, Architecture = s.Architecture, Metadata = s.Metadata, Weights = weights, OwnedResources = s.OwnedResources,
            FormatData = s.FormatData, Path = s.Path, Artifacts = s.Artifacts,
        };
    }

    // F32 matrices, except the short-conv kernels of recurrent layers (decision models on hybrid trunks; Hyena's hyena.conv.weight, Evo 2's hyena.filter.weight), the
    // per-state decays of Mamba-1 mixers (ssm.a / ssm_rev.a [inner, N]: Caduceus, Jamba, Falcon-Mamba) and the modal filters of Hyena layers
    // (hyena.poles / hyena.residues [C, N, 2]: StripedHyena / Evo; poles near the unit circle need f32), which backends take in f32.
    private static readonly string[] s_f32Suffixes = [".conv1d.weight", ".hyena.conv.weight", ".hyena.filter.weight", ".hyena.poles", ".hyena.residues"];

    // ESMFold's folding head (#1870) stays f32 too: 48 trunk blocks and the recycling distogram amplify f16 weights' rounding (CUDA: recycled Cα RMSD
    // 1.7 Å against transformers instead of 0.65 Å; one pass 0.049 Å); its language model is f16 in the checkpoint anyway.
    private static bool IsHalved(WeightInfo w) => w.Type == DataType.F32 && w.Shape.Rank >= 2
        && !s_f32Suffixes.Any(suffix => w.Name.EndsWith(suffix, StringComparison.Ordinal)) && !IsScanDecay(w.Name)
        && !w.Name.StartsWith(Architectures.ProteinFoldingHead.Prefix, StringComparison.Ordinal);

    private static bool IsScanDecay(string name) => name.EndsWith(".a", StringComparison.Ordinal)
        && name[..^2].Split('.')[^1] is var mixer && (mixer == "ssm" || mixer.StartsWith("ssm_", StringComparison.Ordinal));

    /// <summary>Lazily converted copy (read when the weight is uploaded).</summary>
    private static WeightInfo ToHalf(WeightInfo w) => WeightInfo.Derived(w.Name, DataType.F16, w.Shape, () =>
    {
        using var buffer = w.ReadPooled();
        var src = MemoryMarshal.Cast<byte, float>(buffer.Span);
        var dst = new byte[src.Length * 2];
        var h = MemoryMarshal.Cast<byte, Half>(dst);
        for (int i = 0; i < src.Length; i++)
        {
            h[i] = (Half)src[i];
        }

        return dst;
    });
}
