namespace Sharplight.Audio;

/// <summary>What an audio model that takes fixed-length clips (CLAP: 10 s) does with longer audio.</summary>
public enum LongAudioMode
{
    /// <summary>Only the first clip is used.</summary>
    First,

    /// <summary>Every clip is embedded and the embeddings are averaged.</summary>
    Average,

    /// <summary>
    /// The whole recording in one pass through the model's feature fusion (CLAP fusion models such as laion/clap-htsat-fused: the recording's mel resized to one
    /// clip plus three clip-long crops, one from each third, at the middle start of that third; transformers draws them at random). Models without feature fusion
    /// use the first clip, as with <see cref="First"/>.
    /// </summary>
    Fusion,
}
