using System.Globalization;

namespace Sharplight.Studio.ViewModels.Bio;

/// <summary>One scored variant of the Bio page's result list.</summary>
internal sealed class BioVariantRowViewModel
{
    /// <param name="variant">The variant.</param>
    /// <param name="score">Its score.</param>
    public BioVariantRowViewModel(string variant, double score)
    {
        Variant = variant;
        Value = score;
        Score = score.ToString("+0.000;-0.000;0.000", CultureInfo.InvariantCulture);
    }

    /// <summary>The variant as given.</summary>
    public string Variant { get; }

    /// <summary>The score.</summary>
    public double Value { get; }

    /// <summary>The score, signed with three decimals.</summary>
    public string Score { get; }

    /// <summary>The model prefers the wild type (negative score).</summary>
    public bool IsDeleterious => Value < 0;
}
