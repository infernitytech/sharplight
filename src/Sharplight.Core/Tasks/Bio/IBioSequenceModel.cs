using Sharplight.Tasks;

namespace Sharplight.Bio;

/// <summary>
/// Biological sequence language models (kind <see cref="Models.ModelKinds.BioSequence"/>): masked language models over protein (ESM-2, ESM-1b,
/// ESM-1v) or nucleotide sequences (Caduceus), run as bidirectional encoders (the model's <see cref="Models.WellKnown.PredictMaskedGraph"/>). Four uses: sequence embeddings (the
/// final hidden states, averaged over the residues — the special tokens left out — and optionally per residue), masked-LM predictions (the
/// log-probabilities of every vocabulary entry at every position; write the mask token, e.g. <c>&lt;mask&gt;</c>, where a residue is unknown) and
/// zero-shot variant effect scores (log-likelihood ratios of mutant against wild-type residues, <see cref="BioVariantScoring"/>; ESM-1v's five
/// checkpoints are an ensemble: score with each and average the scores) and, with a contact head, residue contact maps. Sequences are
/// tokenized the way the checkpoint's tokenizer does it (ESM: one token per residue letter, whitespace ignored, the classifier token in front and the
/// end token at the end; Caduceus: one token per base, upper-cased, [SEP] at the end; other DNA models: 6-mers (Nucleotide Transformer), BPE pieces
/// (DNABERT-2) or overlapping k-mers (DNABERT, written from a plain sequence by the client) — their positions are tokens, not nucleotides, and they
/// have no variant scores). Causal (left-to-right) DNA language models (Evo 1, StripedHyena; <see cref="IsCausal"/>) run their language-model graph
/// instead: sequence log-likelihoods (<see cref="ScoreSequencesAsync"/>), variant scores as log-likelihood ratios of the mutant against the
/// wild-type sequence (<see cref="BioVariantScoring.LogLikelihoodRatio"/>) and embeddings (the final hidden states); they have no masked-LM
/// predictions (<see cref="PredictAsync"/> throws <see cref="NotSupportedException"/>) and no mask token. Follows the task-client pattern of every model
/// kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddBioSequenceModel(o => { o.ModelPath = "facebook/esm2_t33_650M_UR50D"; o.Devices = [slot]; });
/// var esm = provider.GetRequiredService&lt;IBioSequenceModel&gt;();
/// using var embeddings = await esm.EmbedAsync(["MKTAYIAKQRQISFVKSHFSRQ"]);
/// var scores = await esm.ScoreVariantsAsync("MKTAYIAKQRQISFVKSHFSRQ", ["K2R", "A4G:Y5F"]);
/// </code>
/// </example>
public interface IBioSequenceModel : ITaskClient
{
    /// <summary>The residue alphabet the model was trained on: "protein", "dna" or "rna".</summary>
    public string Alphabet { get; }

    /// <summary>
    /// The vocabulary entries in the order of the masked-LM log-probabilities (ESM-2: <c>&lt;cls&gt;</c>, <c>&lt;pad&gt;</c>, ..., L, A, G, ...): the tokenizer's
    /// tokens. A head padded past them (ESM C: 64 rows for 33 tokens) still normalizes over every row, so the log-probabilities match the model's.
    /// </summary>
    public IReadOnlyList<string> Vocabulary { get; }

    /// <summary>The mask token's text (ESM: <c>&lt;mask&gt;</c>), to write where a residue should be predicted; empty for causal models.</summary>
    public string MaskToken { get; }

    /// <summary>Floats per embedding (the model's hidden size).</summary>
    public int EmbeddingLength { get; }

    /// <summary>
    /// Longest sequence in tokens, special tokens included: the model's limit, at most <see cref="TaskLoadOptions.MaxBatchTokens"/>; causal models
    /// (<see cref="IsCausal"/>) run longer sequences in chunks and accept up to <see cref="TaskLoadOptions.ContextLength"/> when it is longer (at most
    /// the model's context).
    /// </summary>
    public int MaxSequenceLength { get; }

    /// <summary>Embeds every sequence (batched); results are in input order.</summary>
    /// <param name="sequences">The sequences (residue letters; the mask token may appear).</param>
    /// <param name="options">Per-residue output, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One embedding per sequence; dispose the result to return its buffers.</returns>
    /// <exception cref="ArgumentException">A sequence is longer than <see cref="MaxSequenceLength"/>.</exception>
    public Task<BioSequenceEmbeddingResult> EmbedAsync(IReadOnlyList<string> sequences, BioSequenceEmbeddingOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>The masked-LM log-probabilities of every vocabulary entry at every residue position of <paramref name="sequence"/>.</summary>
    /// <param name="sequence">The sequence; mask tokens mark the residues to predict (every position gets a distribution either way).</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>The prediction; dispose it to return its buffer.</returns>
    /// <exception cref="ArgumentException">The sequence is longer than <see cref="MaxSequenceLength"/>.</exception>
    /// <exception cref="NotSupportedException">The model is causal (<see cref="IsCausal"/>): it has no masked-LM head.</exception>
    public Task<BioSequencePrediction> PredictAsync(string sequence, CancellationToken cancellationToken = default);

    /// <summary>
    /// Zero-shot effect scores of <paramref name="variants"/> of <paramref name="sequence"/>: per variant the sum over its substitutions of
    /// log p(mutant) − log p(wild type) at the substituted position (ESM-1v's scoring; higher is more likely to be tolerated); for a causal model
    /// the log-likelihood of the mutant sequence minus that of the wild type (<see cref="BioVariantScoring.LogLikelihoodRatio"/>, Evo's zero-shot
    /// fitness score).
    /// </summary>
    /// <param name="sequence">The wild-type sequence (one token per residue letter).</param>
    /// <param name="variants">
    /// Variants in the usual notation: wild-type letter, 1-based position, mutant letter (<c>K2R</c>); several substitutions joined by <c>:</c>
    /// (<c>A4G:Y5F</c>) are scored additively.
    /// </param>
    /// <param name="options">The scoring method, or <see langword="null"/> for the model's default (masked marginals; causal models: log-likelihood ratios).</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One score per variant, in input order.</returns>
    /// <exception cref="FormatException">A variant is not in the notation above.</exception>
    /// <exception cref="ArgumentException">A variant's position is outside the sequence, its wild-type letter differs from the sequence, or a letter is not in the vocabulary.</exception>
    /// <exception cref="NotSupportedException">The method does not fit the model: masked or wild-type marginals on a causal model, log-likelihood ratios on a masked one.</exception>
    public Task<IReadOnlyList<BioVariantScore>> ScoreVariantsAsync(string sequence, IReadOnlyList<string> variants, BioVariantScoringOptions? options = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Whether the model predicts residue contacts (<see cref="PredictContactsAsync"/>): ESM checkpoints with their contact head
    /// (<c>contact_head.regression</c>; ESM-2, ESM-1b).
    /// </summary>
    public bool PredictsContacts { get; }

    /// <summary>
    /// The residue-residue contact map of <paramref name="sequence"/> from the model's attention (ESM's contact head: every layer's and head's
    /// attention map, symmetrized and APC-corrected, combined by a logistic regression). The first call compiles the contact graph, which holds
    /// heads · L² attention probabilities per layer (L = the sequence's tokens), so sequences are limited to <see cref="MaxSequenceLength"/>.
    /// </summary>
    /// <param name="sequence">The sequence (one token per residue letter).</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>The L × L map over the residues; dispose it to return its buffer.</returns>
    /// <exception cref="NotSupportedException">The model has no contact head (<see cref="PredictsContacts"/> is false).</exception>
    /// <exception cref="ArgumentException">The sequence is longer than <see cref="MaxSequenceLength"/>.</exception>
    public Task<BioContactMap> PredictContactsAsync(string sequence, CancellationToken cancellationToken = default);

    /// <summary>
    /// Whether the model is a causal (left-to-right) language model over the sequence (Evo 1): it scores whole sequences
    /// (<see cref="ScoreSequencesAsync"/>) and has no masked-LM predictions.
    /// </summary>
    public bool IsCausal => false;

    /// <summary>
    /// The log-likelihood of every sequence under a causal model: the sum over its tokens after the first of log p(token | the tokens before it)
    /// (the first token has no context and is not scored), and their mean (Evo's sequence score).
    /// </summary>
    /// <param name="sequences">The sequences (one token per base for Evo).</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One likelihood per sequence, in input order.</returns>
    /// <exception cref="NotSupportedException">The model is not causal (<see cref="IsCausal"/>): masked language models have no sequence likelihood.</exception>
    /// <exception cref="ArgumentException">A sequence is longer than <see cref="MaxSequenceLength"/>.</exception>
    public Task<IReadOnlyList<BioSequenceLikelihood>> ScoreSequencesAsync(IReadOnlyList<string> sequences, CancellationToken cancellationToken = default)
        => throw new NotSupportedException("This model is not a causal language model; it has no sequence likelihood.");
}
