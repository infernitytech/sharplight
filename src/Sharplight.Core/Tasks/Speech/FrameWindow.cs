namespace Sharplight.Speech;

/// <summary>An encoder window of a frame-aligned recognizer (<see cref="FrameWindowing"/>), in feature frames.</summary>
/// <param name="Start">The first frame the window encodes.</param>
/// <param name="Frames">The frames the window encodes.</param>
/// <param name="Cut">The quiet point the next window starts at (less <see cref="FrameWindowing.LeadSeconds"/>); <see cref="int.MaxValue"/> for the last window.</param>
/// <param name="Keep">The frame words of this window must start before to be kept (<see cref="FrameWindowing.OverlapSeconds"/> past the cut; the next
/// window keeps the later ones, <see cref="FrameWordMerge"/>); <see cref="int.MaxValue"/> for the last window.</param>
internal readonly record struct FrameWindow(int Start, int Frames, int Cut, int Keep);
