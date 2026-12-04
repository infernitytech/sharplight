namespace Sharplight.Bench.GraphStats;

/// <summary>One model of <c>models.json</c>: where it lives and how to import it.</summary>
internal sealed class ModelSpec
{
    /// <summary>The short model name.</summary>
    public string Name { get; set; } = "";

    /// <summary>The path relative to the models root.</summary>
    public string Path { get; set; } = "";

    /// <summary>"onnx" (OnnxImporter with the shapes below, one main graph) or "auto" (ModelLoader: the importer and adapter the path selects, all graphs).</summary>
    public string Importer { get; set; } = "auto";

    /// <summary>The set the model belongs to: zoo (tests/Sharplight.Import.Onnx.Tests/scripts/make_zoo_refs.py), ref, plain, torch or diffusers.</summary>
    public string Group { get; set; } = "";

    /// <summary>Import with the batch size instead of the symbolic batch (OnnxExec.OptionsFor).</summary>
    public bool FixBatch { get; set; }

    /// <summary>Input shapes by input name (-1 = batch), as in the zoo manifests.</summary>
    public Dictionary<string, long[]>? Shapes { get; set; }

    /// <summary>Inputs pinned to constants at import.</summary>
    public Dictionary<string, double[]>? Constants { get; set; }
}
