namespace Sharplight.Bio;

/// <summary>The zero-shot score of one variant (<see cref="IBioSequenceModel.ScoreVariantsAsync"/>).</summary>
/// <param name="Variant">The variant as given (e.g. <c>K2R</c> or <c>A4G:Y5F</c>).</param>
/// <param name="Score">The sum of log p(mutant) − log p(wild type) over the substitutions (natural log); negative values mean the model prefers the wild type.</param>
public sealed record BioVariantScore(string Variant, double Score);
