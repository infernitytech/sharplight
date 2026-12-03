namespace Sharplight.AspNetCore;

/// <summary>
/// The audio quota of a live speech session (#1177): a <c>/v1/audio/conversation</c> or live <c>/v1/audio/transcriptions</c> WebSocket reports the audio it used (the
/// client's audio that reached the model plus the model's output audio) to it while it runs, about every <see cref="AudioApiOptions.LiveAudioReportInterval"/>, and ends
/// with an <c>error</c> event (code <c>quota_exceeded</c>) and close status 1008 when the budget says it is used up. An <see cref="IRequestAdmission"/> attaches one to
/// the request with <c>HttpContext.SetSharplightAudioBudget</c>; requests other than live sessions ignore it. What was reported is in
/// <see cref="SharplightUsage.MeteredAudioSeconds"/> of the request's usage, so an <see cref="IUsageObserver"/> that counts audio adds only the rest.
/// </summary>
public interface ILiveAudioBudget
{
    /// <summary>Adds audio the session used since the previous call (called from one thread at a time).</summary>
    /// <param name="audio">The audio, positive.</param>
    /// <returns><see langword="true"/> while the session may go on; <see langword="false"/> ends it.</returns>
    public bool TryConsume(TimeSpan audio);
}
