/// <summary>When the paced feed delivered its last piece (seconds from the stream's start).</summary>
internal sealed class FeedState
{
    /// <summary>Seconds from the stream's start to the end of the recording's real-time playback.</summary>
    public double EndedAt { get; set; }
}
