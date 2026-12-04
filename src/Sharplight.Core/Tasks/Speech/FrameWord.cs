namespace Sharplight.Speech;

/// <summary>One word a frame recognizer's window decoded (see <see cref="FrameWordMerge"/>).</summary>
/// <param name="First">The index of the word's first token in the window's decoded tokens.</param>
/// <param name="Count">The word's tokens.</param>
/// <param name="Start">The recording frame the word starts at, by this window's estimate.</param>
/// <param name="End">The recording frame the word ends at, by this window's estimate.</param>
/// <param name="Key">The word's text in lower case without punctuation, to recognize the same word in the next window.</param>
internal readonly record struct FrameWord(int First, int Count, long Start, long End, string Key);
