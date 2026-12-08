namespace Sharplight.Hip;

/// <summary>
/// One top-level declaration of Slang's part of the HIP prelude, as <c>hip_prelude.index</c> lists it (<see cref="HipPreludeIndex"/>).
/// </summary>
/// <param name="FirstLine">Its first line in the prelude (0-based).</param>
/// <param name="LineCount">Its number of lines.</param>
/// <param name="Always">Kept in every kernel (preprocessor directives, declarations without a recognizable name).</param>
/// <param name="Keys">Ids of the names it defines.</param>
/// <param name="Conditions">For an operator overload: ids of the prelude names that must all be kept for it to be kept; null otherwise.</param>
/// <param name="References">Ids of the prelude names it refers to, kept with it.</param>
internal sealed record HipPreludeDeclaration(int FirstLine, int LineCount, bool Always, int[] Keys, int[]? Conditions, int[] References);
