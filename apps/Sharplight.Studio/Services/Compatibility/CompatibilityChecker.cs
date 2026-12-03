using System.Globalization;
using System.Text;
using Sharplight.Cpu;
using Sharplight.Hub;
using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Studio.Services.Compatibility;

/// <summary>
/// Judges whether a model is likely to import and run from the metadata that can be read before downloading it (a GGUF header and
/// tensor table, a checkpoint's <c>config.json</c>, an ONNX model's opset imports, the Hub's search summary). The answers come from
/// the importers (<see cref="ModelInspection"/>, <see cref="ModelInspections"/>) and the CPU kernels every model can fall back to, so nothing is
/// listed here.
/// </summary>
internal static class CompatibilityChecker
{
    /// <summary>The CPU provider's weight-type capability (<see cref="Sharplight.Runtime.IExecutionProvider.SupportsWeightType"/>): the fallback of every provider.</summary>
    internal static readonly Sharplight.Runtime.IExecutionProvider CpuKernels = new CpuProvider();

    /// <summary>Tensor types named in a reason before the rest are summarized.</summary>
    private const int ListedTypes = 6;

    /// <summary>Problems named in a reason before the rest are summarized.</summary>
    private const int ListedProblemCharacters = 600;

    /// <summary>
    /// The verdict for an importer's inspection: for a GGUF file with its whole tensor table (of every shard) the tensor types must be known and
    /// have kernels and the importer's mapping must accept the file (its hyper-parameters and features and the name of every tensor); without the
    /// tensors the verdict is on the architecture alone. For a checkpoint the model type, the quantization method and the mapping's checks of the
    /// hyper-parameters decide.
    /// </summary>
    /// <param name="inspection">The inspection, or null when no importer recognized the files.</param>
    public static ModelCompatibility FromInspection(ModelInspection? inspection)
    {
        if (inspection is null)
        {
            return ModelCompatibility.Unknown("No importer recognizes these files, so the architecture is not known.");
        }

        bool gguf = inspection.Format == ModelFormats.Gguf;
        if (inspection.Unreadable is { } unreadable)
        {
            return new ModelCompatibility(CompatibilityState.UnsupportedWeightFormat, gguf ? "big-endian GGUF" : inspection.Format, unreadable);
        }

        if (inspection.Architecture is not { } architecture)
        {
            return ModelCompatibility.Unknown(gguf
                ? "The GGUF header could not be read, so the architecture is not known."
                : "The checkpoint's config.json names no model_type, so the architecture is not known.");
        }

        string what = gguf ? $"GGUF architecture '{architecture}'" : $"model type '{architecture}'";
        if (inspection.CompanionRole == AuxiliaryRoles.Audio)
        {
            return new ModelCompatibility(CompatibilityState.Projector, architecture,
                "A chat audio tower (MiniCPM-o's audio GGUF), not a model: it is loaded together with the language model beside it as its 'audio' companion.");
        }

        if (inspection.CompanionRole is not null)
        {
            return new ModelCompatibility(CompatibilityState.Projector, architecture,
                $"A multimodal projector (mmproj, {what}), not a model: it is loaded together with the language model it belongs to.");
        }

        if (inspection.Support == SupportLevel.Unsupported)
        {
            return new ModelCompatibility(CompatibilityState.UnsupportedArchitecture, architecture,
                gguf ? $"No importer mapping exists for the {what}, so importing it fails."
                    : $"No importer mapping exists for the Hugging Face {what}, so importing it fails.");
        }

        if (inspection.IsDraftModel && (!gguf || inspection.WeightTypes is null || GgufDraftByArchitecture(inspection)))
        {
            return DraftModel(architecture, what);
        }

        return gguf ? FromGgufInspection(inspection, architecture, what) : FromCheckpointInspection(inspection, architecture);
    }

    /// <summary>
    /// A GGUF drafter by its architecture: the importer then skips the mapping's checks (nothing complete, no problems); draft layers of another model
    /// (a split multi-token-prediction file) are found by those checks instead.
    /// </summary>
    private static bool GgufDraftByArchitecture(ModelInspection inspection) => inspection.Problems.Count == 0 && !inspection.IsComplete;

    private static ModelCompatibility FromGgufInspection(ModelInspection inspection, string architecture, string what)
    {
        var weightTypes = inspection.WeightTypes;
        if (weightTypes is not null && UnsupportedWeightType(weightTypes) is { } unsupported)
        {
            return new ModelCompatibility(CompatibilityState.UnsupportedWeightFormat, unsupported.Name,
                $"{Count(unsupported.Count, "tensor")} stored as {unsupported.Name}, which has no compute kernels, so loading fails. "
                + $"Tensor types: {DescribeTypes(weightTypes)}.");
        }

        if (weightTypes is not null)
        {
            if (inspection.IsDraftModel)
            {
                return DraftModel(architecture, $"multi-token-prediction layers of {what}");
            }

            if (inspection.Problems.Count > 0)
            {
                return new ModelCompatibility(CompatibilityState.UnsupportedVariant, architecture,
                    $"The {what} is mapped, but importing this file fails: {Shorten(string.Join(" ", inspection.Problems))}");
            }

            if (!inspection.IsComplete)
            {
                return ModelCompatibility.Unknown(
                    $"The {what} is mapped, but part of the import needs the weights themselves, so it is checked when the model is imported.");
            }
        }

        string types = weightTypes is null
            ? "The tensors are read when this quantization is selected."
            : $"All {weightTypes.Sum(type => type.Count)} tensors map to the importer, with kernels for every type: {DescribeTypes(weightTypes)}.";
        return inspection.Support == SupportLevel.Partial
            ? new ModelCompatibility(CompatibilityState.Partial, architecture,
                $"The {what} is partially supported: {inspection.SupportNote}. {types}", weightTypes is not null)
            : new ModelCompatibility(CompatibilityState.Supported, architecture,
                $"The {what} is supported. {types}", weightTypes is not null);
    }

    private static ModelCompatibility FromCheckpointInspection(ModelInspection inspection, string modelType)
    {
        var verdict = WithQuantization(inspection, modelType);
        // Only a verdict that says the checkpoint imports is checked against the importer (an unknown one stays unknown).
        if (verdict.State is not (CompatibilityState.Supported or CompatibilityState.Partial) || inspection.Problems.Count == 0)
        {
            return verdict;
        }

        return new ModelCompatibility(CompatibilityState.UnsupportedVariant, modelType,
            $"The model type '{modelType}' is mapped, but importing this checkpoint fails: {Shorten(string.Join(" ", inspection.Problems))}");
    }

    /// <summary>The verdict for a Hugging Face checkpoint's configuration.</summary>
    /// <param name="configJson">The text of <c>config.json</c>.</param>
    /// <param name="quantizationConfigJson">The text of <c>hf_quant_config.json</c> (ModelOpt), or null.</param>
    public static ModelCompatibility FromConfig(string configJson, string? quantizationConfigJson = null)
    {
        var files = new Dictionary<string, ReadOnlyMemory<byte>> { ["config.json"] = Encoding.UTF8.GetBytes(configJson) };
        if (quantizationConfigJson is not null)
        {
            files["hf_quant_config.json"] = Encoding.UTF8.GetBytes(quantizationConfigJson);
        }

        return FromInspection(ModelInspections.InspectAs(ModelFormats.Safetensors, ModelInspectionSource.FromFiles(files))
            ?? new ModelInspection { Format = ModelFormats.Safetensors });
    }

    /// <summary>The verdict for an ONNX model: its opset imports are reported; operators are checked at import.</summary>
    /// <param name="opsets">The opset imports, or null when they could not be read.</param>
    public static ModelCompatibility FromOnnx(IReadOnlyList<OnnxOpset>? opsets)
    {
        string imports = opsets is { Count: > 0 }
            ? "Opsets: " + string.Join(", ", opsets.Select(opset => string.Create(CultureInfo.InvariantCulture, $"{opset.Domain} {opset.Version}"))) + ". "
            : "The opset imports could not be read before downloading. ";
        return new ModelCompatibility(CompatibilityState.CheckedAtImport, null,
            imports + "ONNX models are not mapped per architecture: each operator is checked when the model is imported.", opsets is not null);
    }

    /// <summary>
    /// The verdict for a search result from what the Hub's search reports (the GGUF architecture, or a checkpoint's model type and
    /// quantization method). Weight formats of GGUF files are checked per quantization in the repository details.
    /// </summary>
    /// <param name="summary">The search result.</param>
    public static ModelCompatibility FromSummary(HubModelSummary summary)
    {
        if (summary.HasProjectorOnly)
        {
            return new ModelCompatibility(CompatibilityState.Projector, summary.GgufArchitecture,
                "The repository holds only multimodal projectors (mmproj), not models: each is loaded together with the language model it belongs to.");
        }

        if (summary.Task != ModelTask.Other && ModelKindCatalog.For(summary.Task) is { Runnable: false } kind)
        {
            return FromKind(kind);
        }

        if (summary.Formats.Contains(ModelFormat.Gguf))
        {
            return summary.GgufArchitecture is { } architecture
                ? FromInspection(ModelInspections.Catalog.Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Gguf, architecture))) with { WeightsChecked = false }
                : ModelCompatibility.Unknown("The Hub reports no GGUF architecture for this repository; it is read when the repository is opened.");
        }

        bool checkpoint = summary.Formats.Contains(ModelFormat.Safetensors) || (summary.Formats.Contains(ModelFormat.PyTorch) && summary.ModelType is not null);
        if (checkpoint)
        {
            if (summary.ModelType is not { } modelType)
            {
                return ModelCompatibility.Unknown("The Hub reports no model_type for this repository; config.json is read when the repository is opened.");
            }

            var verdict = FromInspection(ModelInspections.Catalog.Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Safetensors, modelType, summary.QuantizationMethod)));
            return verdict.IsUnsupported ? verdict : verdict with { WeightsChecked = false };
        }

        if (summary.Formats.Contains(ModelFormat.Onnx))
        {
            return FromOnnx(null) with { WeightsChecked = false };
        }

        if (summary.Formats.Contains(ModelFormat.PyTorch))
        {
            return ModelCompatibility.Unknown("A PyTorch checkpoint without a config.json the Hub reads: whether an importer reads it (SeedVR2, upscalers, "
                + "Stable Diffusion .ckpt files, ...) is known once it is downloaded.");
        }

        return summary.UnsupportedFormat is { } format
            ? new ModelCompatibility(CompatibilityState.UnsupportedWeightFormat, null, $"The repository ships {format}, which Sharplight does not read.", WeightsChecked: false)
            : ModelCompatibility.Unknown("The repository has no GGUF, safetensors, PyTorch or ONNX model files.");
    }

    /// <summary>The verdict for a model of a kind the engine cannot run yet: the kind is named, nothing else is checked.</summary>
    /// <param name="kind">The kind.</param>
    public static ModelCompatibility FromKind(ModelKindInfo kind)
        => new(CompatibilityState.UnsupportedKind, kind.Title,
            $"This is a {kind.Title.ToLowerInvariant()} model. Sharplight cannot run models of this kind yet, so it is listed but not checked further.",
            WeightsChecked: false);

    /// <summary>The verdict for a speculative-decoding drafter: it runs, but only next to the model it was trained for.</summary>
    private static ModelCompatibility DraftModel(string architecture, string what)
        => new(CompatibilityState.DraftModel, architecture,
            $"A speculative-decoding draft model ({what}), not a model of its own: it is loaded together with the model it drafts for.");

    /// <summary>The verdict for the architecture of a checkpoint's model type alone.</summary>
    private static ModelCompatibility ArchitectureOnly(ModelInspection inspection, string modelType) => inspection.Support switch
    {
        SupportLevel.Partial => new ModelCompatibility(CompatibilityState.Partial, modelType,
            $"The model type '{modelType}' is partially supported: {inspection.SupportNote}."),
        _ => new ModelCompatibility(CompatibilityState.Supported, modelType, $"The model type '{modelType}' is supported."),
    };

    private static ModelCompatibility WithQuantization(ModelInspection inspection, string modelType)
    {
        var architecture = ArchitectureOnly(inspection, modelType);
        string? method = inspection.Quantization;
        if (method is null)
        {
            return architecture with { Reason = architecture.Reason + " The weights are not quantized." };
        }

        return inspection.QuantizationSupport switch
        {
            SupportLevel.Unsupported => new ModelCompatibility(CompatibilityState.UnsupportedWeightFormat, method,
                $"The weights are quantized with {method}, which the importer does not read, so importing fails."),
            null => ModelCompatibility.Unknown($"{architecture.Reason} The weights are quantized with {method}, a method not known to this version; importing shows whether it is read."),
            _ => architecture with { Reason = architecture.Reason + $" The weights are quantized with {method}, which is read." },
        };
    }

    /// <summary>The first stored type (in the importer's order) that this version does not know or that has no kernels.</summary>
    private static WeightTypeCount? UnsupportedWeightType(IReadOnlyList<WeightTypeCount> weightTypes)
        => weightTypes.FirstOrDefault(type => type.Type is not { } known || !CpuKernels.SupportsWeightType(known));

    private static string DescribeTypes(IReadOnlyList<WeightTypeCount> weightTypes)
    {
        var listed = weightTypes.Select((type, index) => (type, index)).OrderByDescending(pair => pair.type.Count).ThenBy(pair => pair.index)
            .Select(pair => $"{(pair.type.Type is null ? pair.type.Name.Replace("ggml type id", "id", StringComparison.Ordinal) : pair.type.Name)} ({pair.type.Count})").ToList();
        return listed.Count <= ListedTypes ? string.Join(", ", listed) : string.Join(", ", listed.Take(ListedTypes)) + $" and {listed.Count - ListedTypes} more";
    }

    /// <summary>A data type as llama.cpp names it (e.g. <c>Q4_K</c>, <c>F32</c>).</summary>
    public static string TypeName(DataType type) => type.Name.ToUpperInvariant();

    private static string Count(int count, string noun) => count == 1 ? $"1 {noun} is" : $"{count} {noun}s are";

    private static string Shorten(string text) => text.Length <= ListedProblemCharacters ? text : text[..ListedProblemCharacters] + "…";
}
