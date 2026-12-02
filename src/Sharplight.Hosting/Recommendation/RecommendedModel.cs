namespace Sharplight.Hosting.Recommendation;

/// <summary>One recommended model.</summary>
/// <param name="Role">The <see cref="RecommendationRole.Name"/> it fills.</param>
/// <param name="Candidate">The candidate.</param>
/// <param name="DownloadBytes">Bytes to download: the candidate and its required dependencies not already counted by an earlier model.</param>
/// <param name="MemoryBytes">Memory the model needs to run (context headroom included).</param>
/// <param name="OnGpu">It runs on the GPU (else on the CPU).</param>
/// <param name="Preselected">It is ticked by default.</param>
/// <param name="DownloadTime">The estimated download time at the assumed connection speed.</param>
/// <param name="DependencyIds">The ids of the dependencies counted in <paramref name="DownloadBytes"/> (the candidate itself not included).</param>
public sealed record RecommendedModel(string Role, ModelCandidate Candidate, long DownloadBytes, long MemoryBytes, bool OnGpu, bool Preselected, TimeSpan DownloadTime,
    IReadOnlyList<string> DependencyIds);
