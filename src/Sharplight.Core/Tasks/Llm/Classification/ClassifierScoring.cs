namespace Sharplight.Llm.Classification;

/// <summary>How classifier logits become scores (the transformers pipelines' <c>function_to_apply</c>).</summary>
public enum ClassifierScoring
{
    /// <summary>The model's own: the checkpoint's classifier activation when it declares one, else sigmoid for one label or multi-label models and softmax otherwise.</summary>
    Auto,

    /// <summary>Softmax over the labels.</summary>
    Softmax,

    /// <summary>Each label's sigmoid (independent labels).</summary>
    Sigmoid,

    /// <summary>The raw logits.</summary>
    None,
}
