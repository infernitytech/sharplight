namespace Sharplight.Studio.Models;

/// <summary>One scored variant of a stored Bio result.</summary>
internal sealed class BioVariantRecord
{
    /// <summary>The variant as given (<c>K2R</c>, <c>A4G:Y5F</c>).</summary>
    public string Variant { get; set; } = "";

    /// <summary>The summed log-likelihood ratio (natural log; negative: the model prefers the wild type).</summary>
    public double Score { get; set; }
}
