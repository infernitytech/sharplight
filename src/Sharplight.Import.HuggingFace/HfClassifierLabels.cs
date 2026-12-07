using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>The label names (<c>id2label</c>) and score function (<c>problem_type</c>) of Hugging Face classifier checkpoints.</summary>
internal static class HfClassifierLabels
{
    /// <summary>Whether the checkpoint is a sequence classifier (<c>*ForSequenceClassification</c>).</summary>
    public static bool IsSequenceClassifier(HfConfig c) => c.Architectures.Any(a => a.EndsWith("ForSequenceClassification", StringComparison.Ordinal));

    /// <summary>Whether the checkpoint is a token classifier (<c>*ForTokenClassification</c>).</summary>
    public static bool IsTokenClassifier(HfConfig c) => c.Architectures.Any(a => a.EndsWith("ForTokenClassification", StringComparison.Ordinal));

    /// <summary>
    /// For sequence and token classifiers: <see cref="CanonicalKeys.ClassifierLabels"/> from <c>id2label</c> (in index order) and, for
    /// <c>problem_type</c> "multi_label_classification", <see cref="CanonicalKeys.ClassifierActivation"/> "sigmoid".
    /// </summary>
    public static void Add(Dictionary<string, object> md, HfConfig c)
    {
        if (!IsSequenceClassifier(c) && !IsTokenClassifier(c))
        {
            return;
        }

        if (HfIdLabels.ReadOrNull(c) is { } labels)
        {
            md[CanonicalKeys.ClassifierLabels] = labels;
        }

        if (c.GetString("problem_type") == "multi_label_classification")
        {
            md[CanonicalKeys.ClassifierActivation] = "sigmoid";
        }
    }
}
