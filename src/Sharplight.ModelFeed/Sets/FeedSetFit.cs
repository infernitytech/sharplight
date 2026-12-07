namespace Sharplight.ModelFeed.Sets;

/// <summary>How a <see cref="FeedModelSet"/> fits a host (<see cref="FeedSetSelector.Evaluate(FeedModelSet, SetHardware, Resolution.CompatibilityEnvironment?)"/>).</summary>
/// <param name="Set">The set.</param>
/// <param name="Fits">The required components fit the hardware and every component is installable here.</param>
/// <param name="OptionalFits">The set with all optional components fits as well.</param>
/// <param name="Download">Bytes to download for the required components (installed packages excluded).</param>
/// <param name="Reasons">Why it does not fit; empty when it does.</param>
public sealed record FeedSetFit(FeedModelSet Set, bool Fits, bool OptionalFits, long Download, IReadOnlyList<string> Reasons);
