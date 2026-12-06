namespace Sharplight.Studio.ViewModels.Bio;

/// <summary>A masked position of a prediction: the 1-based position, the most likely residue and the likeliest candidates with their probabilities.</summary>
/// <param name="Position">The 1-based position.</param>
/// <param name="Best">The most likely residue.</param>
/// <param name="Candidates">The top candidates, e.g. <c>L 82.1 % · I 7.0 % · V 4.9 %</c>.</param>
internal sealed record BioMaskRowViewModel(int Position, string Best, string Candidates);
