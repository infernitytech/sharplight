namespace Sharplight.Runtime.Experts;

/// <summary>
/// A prediction waiting for <see cref="ExpertStore"/> to submit its reads (<see cref="ExpertStore.Predict"/>). A plain prediction is submitted
/// once, at the next <see cref="ExpertStore.Acquire"/>. A first-chunk prediction (the predicted pass selects more experts than a chunk of the
/// cache) is retried at every <see cref="ExpertStore.Acquire"/> until its experts are read or its layer's own pass of a weight arrives: it may
/// only take slots that the current layer's chunks and their read-ahead do not need.
/// </summary>
/// <param name="Group">The predicted layer's placement group.</param>
/// <param name="Tensors">The predicted layer's weights whose reads are still to be submitted.</param>
/// <param name="Experts">The predicted experts, for a first-chunk prediction the lowest ids (the predicted pass's first chunk) in id order.</param>
/// <param name="FirstChunk">Whether it is a first-chunk prediction.</param>
internal sealed record PendingPrediction(string Group, List<DiskExpertTensor> Tensors, int[] Experts, bool FirstChunk);
