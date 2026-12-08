using System.Text.Json;

namespace Sharplight.Bench.GraphStats;

/// <summary>The model list (<c>models.json</c>, next to the executable).</summary>
internal sealed class ModelsConfig
{
    /// <summary>The root the model paths are relative to (<c>~</c> = home).</summary>
    public string Root { get; set; } = "~/models";

    /// <summary>The models.</summary>
    public List<ModelSpec> Models { get; set; } = [];

    /// <summary>Reads the file.</summary>
    public static ModelsConfig Load(string path)
        => JsonSerializer.Deserialize<ModelsConfig>(File.ReadAllText(path), Json.Options) ?? new ModelsConfig();

    /// <summary>The absolute path of a model.</summary>
    public string Resolve(ModelSpec spec)
    {
        string root = Root.StartsWith('~') ? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile) + Root[1..] : Root;
        return System.IO.Path.Combine(root, spec.Path);
    }
}
