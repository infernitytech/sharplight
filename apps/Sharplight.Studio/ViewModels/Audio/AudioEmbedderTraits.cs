using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Studio.ViewModels.Audio;

/// <summary>What the Audio page's tagging mode offers for an audio-text embedding model (kind <c>audio-embedding</c>, CLAP), from its model description.</summary>
internal static class AudioEmbedderTraits
{
    /// <summary>
    /// True when the model has feature fusion (laion/clap-htsat-fused): its audio encoder takes several mel views of a recording
    /// (<see cref="AudioEmbedderGraphs.ViewsKey"/> above 1), so <see cref="LongAudioMode.Fusion"/> reads a long recording in one pass.
    /// </summary>
    /// <param name="client">The leased embedder; its description is found through <see cref="ITaskClient.GetService"/> (a <see cref="ModelDescription"/> or the <see cref="TaskModel"/>).</param>
    public static bool HasFusion(IAudioEmbedder client)
    {
        ArgumentNullException.ThrowIfNull(client);
        var description = client.GetService(typeof(ModelDescription)) as ModelDescription ?? (client.GetService(typeof(TaskModel)) as TaskModel)?.Description;
        return description is not null && description.TryGetComponent(ModelComponentRoles.Encoder, out var encoder) && encoder.ConfigValue(AudioEmbedderGraphs.ViewsKey, 1) > 1;
    }
}
