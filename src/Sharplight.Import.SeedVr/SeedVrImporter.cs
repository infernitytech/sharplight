using Sharplight.Import.PyTorch;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.SeedVr;

/// <summary>
/// Reads SeedVR2 (ByteDance-Seed's one-step video restoration and super-resolution DiT, 3B and 7B) into the canonical <c>seedvr</c> source:
/// a folder (or its DiT file) with the DiT checkpoint (<c>seedvr2_ema_3b.pth</c>, <c>seedvr2_ema_7b.pth</c>, <c>seedvr2_ema_7b_sharp.pth</c>
/// or their <c>_fp16</c> / <c>_fp8_e4m3fn</c> safetensors conversions), the causal video VAE (<c>ema_vae.pth</c> or <c>ema_vae_fp16.safetensors</c>)
/// and the precomputed text embeddings (<c>pos_emb.pt</c>, optionally <c>neg_emb.pt</c>). PyTorch files are read with the restricted unpickler,
/// which never executes code. Names and metadata as documented on <see cref="SeedVrWeights"/> and <see cref="SeedVrHyperParameters"/>.
/// </summary>
public sealed class SeedVrImporter : IModelImporter
{
    private readonly TorchCheckpointOptions? _torch;

    /// <summary>Creates the importer.</summary>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    public SeedVrImporter(TorchCheckpointOptions? torch = null)
    {
        _torch = torch;
    }

    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "seedvr";


    /// <inheritdoc/>
    public string Format => "seedvr";

    /// <inheritdoc/>
    public int Priority => 100;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts and reports its kind from the folder layout; nothing else is checked before the import.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path) ? new ModelInspection { Format = Format, Kind = ModelKinds.VideoEnhancement, Support = SupportLevel.Supported } : null;

    /// <inheritdoc/>
    public bool CanOpen(string path) => SeedVrFiles.TryLocate(path) is not null;

    /// <summary>Opens a SeedVR2 model folder or DiT file.</summary>
    /// <param name="path">The folder, or the DiT file with the VAE and the text embeddings beside it.</param>
    /// <exception cref="InvalidDataException">The files are missing or are not SeedVR2 checkpoints.</exception>
    public ModelSource Open(string path)
    {
        var files = SeedVrFiles.TryLocate(path) ?? throw new InvalidDataException(
            $"'{path}' is not a SeedVR2 model: expected a seedvr2_*.pth / .safetensors DiT, an ema_vae*.pth / .safetensors VAE and pos_emb.pt in one folder.");
        using var scope = new ImporterScope();
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var torch = TorchCheckpointOptions.With(_torch, unwrapStateDict: false);
        SeedVrWeights.MapTransformer(scope.Own(SafetensorsFile.OpenAny(files.Transformer, torch)).Tensors, weights);
        SeedVrWeights.MapVae(scope.Own(SafetensorsFile.OpenAny(files.Vae, torch)).Tensors, weights);
        SeedVrWeights.MapEmbedding(scope.Own(SafetensorsFile.OpenAny(files.PositiveEmbedding, torch)).Tensors, SeedVrWeights.PositiveEmbedding, weights);
        if (files.NegativeEmbedding is not null)
        {
            SeedVrWeights.MapEmbedding(scope.Own(SafetensorsFile.OpenAny(files.NegativeEmbedding, torch)).Tensors, SeedVrWeights.NegativeEmbedding, weights);
        }

        var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.Architecture] = Architecture,
            [CanonicalKeys.Name] = Path.GetFileNameWithoutExtension(files.Transformer),
        };
        SeedVrHyperParameters.Add(weights, metadata);
        return new ModelSource
        {
            Format = "seedvr",
            Architecture = Architecture,
            Metadata = metadata,
            Weights = weights,
            OwnedResources = scope.Complete(),
            Path = path,
        };
    }
}
