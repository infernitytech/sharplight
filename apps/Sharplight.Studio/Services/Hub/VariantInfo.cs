namespace Sharplight.Studio.Services.Hub;

/// <summary>One pullable variant of a repository (a GGUF quantization, the safetensors checkpoint, an ONNX file).</summary>
/// <param name="Tag">The tag to pull it with; empty for a single-variant repository.</param>
/// <param name="Bytes">Download size.</param>
/// <param name="FileCount">Files downloaded.</param>
/// <param name="HasProjector">A vision projector is downloaded with it.</param>
/// <param name="Recommended">The variant pulled without a tag.</param>
/// <param name="PrimaryPath">The model file (the first shard of a split GGUF) or checkpoint directory in the repository.</param>
/// <param name="ShardPaths">The second and later shards of a split GGUF, in order; empty otherwise.</param>
/// <param name="HasAudioTower">A chat audio tower (MiniCPM-o's <c>audio/*.gguf</c>) is downloaded with it.</param>
internal sealed record VariantInfo(string Tag, long Bytes, int FileCount, bool HasProjector, bool Recommended, string PrimaryPath = "",
    IReadOnlyList<string>? ShardPaths = null, bool HasAudioTower = false)
{
    /// <summary>The second and later shards of a split GGUF (never null).</summary>
    public IReadOnlyList<string> OtherShards => ShardPaths ?? [];
}
