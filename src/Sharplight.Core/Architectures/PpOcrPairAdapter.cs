using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// A PP-OCR text detector with its recognizer as the <see cref="AuxiliaryRoles.TextRecognizer"/> source (#725): both sources become one (the detector's
/// <c>det.*</c> and the recognizer's <c>rec.*</c> weights and their <c>pp_ocr_det.*</c> / <c>pp_ocr_rec.*</c> metadata side by side), which
/// <see cref="PpOcrAdapter"/> builds as a page OCR model; rebuilds for other sizes and saved packages then need no auxiliary source. An optional
/// <see cref="AuxiliaryRoles.TextLineOrientation"/> PP-LCNet classifier (#806) is merged the same way (<c>cls.*</c>, <c>pp_lcnet_cls.*</c>).
/// </summary>
internal sealed class PpOcrPairAdapter : ICompositeModelAdapter
{
    /// <inheritdoc/>
    public string Name => "PaddleOCR PP-OCRv5 detector + recognizer";

    /// <inheritdoc/>
    public bool CanLoad(ModelSourceSet sources)
        => sources.Primary.Architecture == PpOcrAdapter.DetectorArchitecture
           && (Recognizer(sources) is not null || Orientation(sources) is not null)
           && (Recognizer(sources) is not null || PpOcrAdapter.HasRecognizer(sources.Primary));

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options, ArchitectureCatalog architectures)
    {
        var merged = sources.Primary;
        if (Recognizer(sources) is { } recognizer)
        {
            merged = Merge(merged, recognizer, PpOcrAdapter.RecognizerArchitecture + ".");
        }

        if (Orientation(sources) is { } orientation)
        {
            merged = Merge(merged, orientation, PpLcNetClassifierAdapter.Architecture + ".");
        }

        return new PpOcrAdapter().Build(new ModelSourceSet { Primary = merged }, options);
    }

    private static ModelSource? Recognizer(ModelSourceSet sources)
        => sources.Auxiliary.TryGetValue(AuxiliaryRoles.TextRecognizer, out var recognizer) && recognizer.Architecture == PpOcrAdapter.RecognizerArchitecture ? recognizer : null;

    private static ModelSource? Orientation(ModelSourceSet sources)
        => sources.Auxiliary.TryGetValue(AuxiliaryRoles.TextLineOrientation, out var classifier) && classifier.Architecture == PpLcNetClassifierAdapter.Architecture
            ? classifier
            : null;

    /// <inheritdoc/>
    public string? DescribeMissingSources(ModelSourceSet sources)
        => sources.Primary.Architecture == PpOcrAdapter.DetectorArchitecture && !PpOcrAdapter.HasRecognizer(sources.Primary)
            ? "A PP-OCR text detector needs its text recognizer: pass the recognizer's folder (e.g. PaddlePaddle/PP-OCRv5_mobile_rec_safetensors) as auxiliary "
              + $"source '{AuxiliaryRoles.TextRecognizer}', or put it beside the detector's folder with the same name ending in _rec instead of _det."
            : null;

    /// <summary>The detector's source with another part's weights and its metadata under <paramref name="metadataPrefix"/> added (the names are disjoint).</summary>
    internal static ModelSource Merge(ModelSource detector, ModelSource recognizer, string metadataPrefix)
    {
        var metadata = new Dictionary<string, object>(detector.Metadata, StringComparer.Ordinal);
        foreach (var (key, value) in recognizer.Metadata)
        {
            if (key.StartsWith(metadataPrefix, StringComparison.Ordinal))
            {
                metadata[key] = value;
            }
        }

        var weights = new Dictionary<string, WeightInfo>(detector.Weights, StringComparer.Ordinal);
        foreach (var (name, weight) in recognizer.Weights)
        {
            weights.Add(name, weight);
        }

        return new ModelSource
        {
            Format = detector.Format,
            Architecture = detector.Architecture,
            Metadata = metadata,
            Weights = weights,
            Path = detector.Path,
            FormatData = detector.FormatData,
            CompilationCaches = detector.CompilationCaches,
            Attachments = detector.Attachments,
            OwnedResources = [.. detector.OwnedResources, .. recognizer.OwnedResources],
        };
    }
}
