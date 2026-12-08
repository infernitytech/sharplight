namespace Sharplight.Models;

/// <summary>
/// Canonical metadata vocabulary of a <see cref="ModelSource"/>. Importers translate their format
/// into these keys; adapters, tokenizers and chat formatting read only these.
/// </summary>
/// <remarks>
/// This vocabulary is Sharplight's own and independent of any file format. Hyper-parameters are stored as
/// <c>{architecture}.{key}</c> (see <see cref="ModelSource.Arch{T}(string)"/>) with descriptive keys shared across
/// architectures where the concept is the same: <c>layer_count</c>, <c>hidden_size</c>, <c>ffn_hidden_size</c>,
/// <c>context_length</c>, <c>norm_eps</c>, <c>attention.head_count</c>, <c>attention.kv_head_count</c>,
/// <c>attention.head_dim</c>, <c>rope.dim</c>, <c>rope.base</c>, <c>rope.sections</c>, <c>mtp.layer_count</c>, ...
/// Weight names are hierarchical: <c>token_embedding.weight</c>, <c>layers.{i}.input_norm.weight</c>,
/// <c>layers.{i}.attention.q.weight</c>, <c>layers.{i}.mlp.down.weight</c>, <c>output_norm.weight</c>,
/// <c>lm_head.weight</c>, ... Each architecture adapter documents the exact keys, names and weight semantics
/// it expects; importers (GGUF, Hugging Face, ...) translate into them.
/// <para>Vision towers (image input) have their own canonical vocabulary — hyper-parameters <c>{architecture}.vision.*</c>
/// (<c>layer_count</c>, <c>hidden_size</c>, <c>head_count</c>, <c>patch_size</c>, <c>spatial_merge_size</c>, <c>image_mean</c>, ...)
/// and weights <c>vision.*</c> (<c>vision.patch_embed.weight</c>, <c>vision.layers.{i}.attention.qkv.weight</c>,
/// <c>vision.merger.*</c>, ...) — documented on <see cref="Vision.VisionParameters"/>. They may come in the primary
/// source (Hugging Face checkpoints) or in an auxiliary source with role <see cref="Vision.AuxiliaryRoles.Mmproj"/>
/// (<see cref="ModelLoader.Open"/>); the architecture adapter treats both alike.</para>
/// </remarks>
public static class CanonicalKeys
{
    /// <summary>Model display name (string).</summary>
    public const string Name = "general.name";
    /// <summary>Canonical architecture id (string).</summary>
    public const string Architecture = "general.architecture";
    /// <summary>
    /// The source format's own name of the architecture (string): a GGUF file's <c>general.architecture</c> (llama.cpp's name, e.g.
    /// "glm5-next", "raon1"), a Hugging Face checkpoint's <c>model_type</c> (e.g. "glm5_next", "raon1_mini"). Informational: adapters read
    /// <see cref="Architecture"/>; re-quantization uses it for llama.cpp's per-architecture mix rules. Packages converted before #320 lack it.
    /// </summary>
    public const string SourceArchitecture = "general.source_architecture";
    /// <summary>
    /// The per-layer tensors of the source GGUF file that were split into several weights of the same input (string[], each
    /// <c>tensor=weight,weight</c> below <c>blk.N.</c> and <c>layers.N.</c>, for example
    /// <c>ssm_ba.weight=linear_attention.beta.weight,linear_attention.alpha.weight</c>; absent when there are none). Importance matrix files
    /// name the source file's tensors. Packages converted before #408 lack it.
    /// </summary>
    public const string SourceFusedTensors = "general.source_fused_tensors";

    /// <summary>
    /// The KV cache quantization a checkpoint declares (string; absent when it declares none): <c>fp8</c> for an 8-bit float (E4M3) cache
    /// (NVIDIA ModelOpt <c>kv_cache_quant_algo: FP8</c>, compressed-tensors <c>kv_cache_scheme</c> with <c>num_bits 8</c> and <c>type float</c>),
    /// the checkpoint's own token for anything else. When the load does not set a KV cache type
    /// (<see cref="AdapterOptions.RequireKvCacheType"/> unset), <c>fp8</c> builds the caches as <c>f8e4m3</c> (vLLM's FP8 cache: one E4M3 code
    /// per value, #1956) when <see cref="KvCacheUnitScales"/> is true or the per-layer scales are recorded (<see cref="KvCacheKeyScales"/>,
    /// #1975), else as <c>f8e4m3_b32</c> (#1023; blocks with their own scales).
    /// </summary>
    public const string KvCacheQuantization = "general.kv_cache_quantization";

    /// <summary>
    /// With <see cref="KvCacheQuantization"/> <c>fp8</c> (bool): true when the checkpoint's static per-tensor k / v cache scales are all 1 or
    /// absent, so its declared cache is plain E4M3 codes of the values (<c>f8e4m3</c>, #1956). Absent in packages converted before #1956.
    /// </summary>
    public const string KvCacheUnitScales = "general.kv_cache_unit_scales";

    /// <summary>
    /// With <see cref="KvCacheQuantization"/> <c>fp8</c> and calibrated scales (f32[], #1975): the checkpoint's static per-tensor key cache
    /// scale of each layer (index = layer, 1 where a layer has none; per-head scales as their maximum, #1979), which an <c>f8e4m3</c> cache divides the keys by
    /// (<see cref="StateDefinition.KvScale"/>). Absent when the scales are all 1 (<see cref="KvCacheUnitScales"/>) or unusable.
    /// </summary>
    public const string KvCacheKeyScales = "general.kv_cache_k_scales";

    /// <summary>The value cache counterpart of <see cref="KvCacheKeyScales"/> (f32[], #1975).</summary>
    public const string KvCacheValueScales = "general.kv_cache_v_scales";

    /// <summary>Tokenizer family (string), for example "bpe", "spm" or "wordpiece".</summary>
    public const string TokenizerModel = "tokenizer.model";
    /// <summary>Pre-tokenizer variant of a BPE tokenizer (string).</summary>
    public const string TokenizerPre = "tokenizer.pre";
    /// <summary>Vocabulary: token text by id (string[]).</summary>
    public const string TokenizerTokens = "tokenizer.tokens";
    /// <summary>Token type by id (int[]; normal, control, byte, ...).</summary>
    public const string TokenizerTokenTypes = "tokenizer.token_type";
    /// <summary>BPE merge rules in priority order (string[], "left right").</summary>
    public const string TokenizerMerges = "tokenizer.merges";
    /// <summary>Per-token scores (float[]) of a SentencePiece-style tokenizer (<c>tokenizer.model</c> = "spm").</summary>
    public const string TokenizerScores = "tokenizer.scores";
    /// <summary>Whether SentencePiece-style tokenizers prepend a space to the text (bool).</summary>
    public const string TokenizerAddSpacePrefix = "tokenizer.add_space_prefix";
    /// <summary>
    /// Byte-level BPE ("gpt2"): whether a space is prepended to every text fragment (the text, and each piece between special / added
    /// tokens) that does not start with one (bool, absent = false): a tokenizer.json <c>ByteLevel</c> pre-tokenizer with
    /// <c>add_prefix_space</c> (RoBERTa-style encoders that set it, the Ettin encoders). Separate from <see cref="TokenizerAddSpacePrefix"/>,
    /// which llama.cpp ignores for byte-level BPE GGUFs.
    /// </summary>
    public const string TokenizerByteLevelPrefixSpace = "tokenizer.byte_level_prefix_space";
    /// <summary>
    /// BPE ("gpt2"): what a character without a vocabulary entry becomes (string): absent = nothing (dropped, as llama.cpp does with byte-level
    /// vocabularies, which cover every byte), "unk" = the unknown token (<see cref="TokenizerUnkId"/>) per character, "fused_unk" = one unknown token per
    /// run of such characters — tokenizers' character-level BPE with an <c>unk_token</c> (and <c>fuse_unk</c>), e.g. DNABERT-2.
    /// </summary>
    public const string TokenizerBpeUnknown = "tokenizer.bpe.unknown";
    /// <summary>
    /// Where SentencePiece-style tokenizers put the space prefix (string): absent = before the text and after every special token, even
    /// when the fragment already starts with a space (llama.cpp, legacy SentencePiece); "first" = only before a fragment at the start of
    /// the text that does not start with a space; "always" = before every fragment that does not start with a space.
    /// </summary>
    public const string TokenizerSpacePrefixScheme = "tokenizer.space_prefix_scheme";
    /// <summary>
    /// Ranked BPE ("bpe"): whether the text is cut before every ▁ and each piece is merged on its own (bool; absent = false, the whole
    /// fragment is one BPE unit), so that no token spans a word boundary (a Metaspace pre-tokenizer with <c>split</c>).
    /// </summary>
    public const string TokenizerSplitAtSpaceMarker = "tokenizer.split_at_space_marker";
    /// <summary>
    /// Ids (int[]) of added tokens that take the whitespace to their left into the token when they are matched in text (Hugging Face's
    /// <c>added_tokens[*].lstrip</c>, llama.cpp's <c>LLAMA_TOKEN_ATTR_LSTRIP</c>): "world [MASK]" encodes as "world", "[MASK]". Absent = none.
    /// </summary>
    public const string TokenizerLstripIds = "tokenizer.lstrip_token_ids";
    /// <summary>Ids (int[]) of added tokens that take the whitespace to their right into the token (<c>added_tokens[*].rstrip</c>). Absent = none.</summary>
    public const string TokenizerRstripIds = "tokenizer.rstrip_token_ids";
    /// <summary>
    /// Ids (int[]) of added tokens that only match as a whole word (Hugging Face's <c>added_tokens[*].single_word</c>): the characters next to
    /// the match must not be letters, digits or '_'. Absent = none.
    /// </summary>
    public const string TokenizerSingleWordIds = "tokenizer.single_word_token_ids";
    /// <summary>Beginning-of-sequence token id (int).</summary>
    public const string TokenizerBosId = "tokenizer.bos_token_id";
    /// <summary>End-of-sequence token id (int).</summary>
    public const string TokenizerEosId = "tokenizer.eos_token_id";
    /// <summary>End-of-turn token id (int).</summary>
    public const string TokenizerEotId = "tokenizer.eot_token_id";
    /// <summary>End-of-message token id (int).</summary>
    public const string TokenizerEomId = "tokenizer.eom_token_id";
    /// <summary>Padding token id (int).</summary>
    public const string TokenizerPadId = "tokenizer.padding_token_id";
    /// <summary>Unknown-token id (int).</summary>
    public const string TokenizerUnkId = "tokenizer.unknown_token_id";
    /// <summary>Whether the tokenizer prepends the beginning-of-sequence token (bool).</summary>
    public const string TokenizerAddBos = "tokenizer.add_bos_token";
    /// <summary>Whether the tokenizer appends the end-of-sequence token (bool).</summary>
    public const string TokenizerAddEos = "tokenizer.add_eos_token";
    /// <summary>Jinja chat template (string).</summary>
    public const string ChatTemplate = "tokenizer.chat_template";
    /// <summary>
    /// The release's recommended sampling temperature (float): llama.cpp's GGUF key, which its converter writes from <c>generation_config.json</c>;
    /// the Hugging Face importer writes it from there too. Read by <see cref="Llm.SamplingDefaults.FromMetadata"/> (#1407).
    /// </summary>
    public const string SamplingTemperature = "general.sampling.temp";
    /// <summary>The release's recommended top-k (int), see <see cref="SamplingTemperature"/>.</summary>
    public const string SamplingTopK = "general.sampling.top_k";
    /// <summary>The release's recommended top-p (float), see <see cref="SamplingTemperature"/>.</summary>
    public const string SamplingTopP = "general.sampling.top_p";
    /// <summary>The release's recommended min-p (float), see <see cref="SamplingTemperature"/>.</summary>
    public const string SamplingMinP = "general.sampling.min_p";
    /// <summary>The release's recommended multiplicative repetition penalty (float), see <see cref="SamplingTemperature"/>.</summary>
    public const string SamplingRepetitionPenalty = "general.sampling.penalty_repeat";
    /// <summary>Separator token id (BERT [SEP], RoBERTa &lt;/s&gt;) used between the two texts of a pair.</summary>
    public const string TokenizerSeparatorId = "tokenizer.separator_token_id";
    /// <summary>Classifier token id (BERT [CLS], RoBERTa &lt;s&gt;).</summary>
    public const string TokenizerClassifierId = "tokenizer.classifier_token_id";
    /// <summary>
    /// The residue alphabet of a biological sequence model (string: "protein", "dna" or "rna"); set by importers of protein / DNA language models
    /// (ESM-2), whose bidirectional encoders then get <see cref="WellKnown.PredictMaskedGraph"/> and serve <c>Sharplight.Bio.IBioSequenceModel</c>.
    /// </summary>
    public const string BioSequenceAlphabet = "bio.alphabet";
    /// <summary>
    /// The k of a biological sequence model that reads overlapping k-mers (int, DNABERT: 3-6): <c>Sharplight.Bio.IBioSequenceModel</c> writes a
    /// sequence given as plain letters as its overlapping k-mers separated by spaces before tokenizing it.
    /// </summary>
    public const string BioSequenceKmer = "bio.kmer";
    /// <summary>
    /// Prefix of a protein structure predictor's folding hyper-parameters (ESMFold, <c>Sharplight.Bio.IProteinStructurePredictor</c>): <c>recycles</c>,
    /// <c>blocks</c>, <c>sequence_head_width</c>, <c>pairwise_head_width</c>, <c>position_bins</c>, <c>cls_token</c>, <c>eos_token</c> and the structure
    /// module's <c>structure.blocks</c>, <c>.ipa_dim</c>, <c>.heads</c>, <c>.qk_points</c>, <c>.v_points</c>, <c>.resnet_blocks</c>,
    /// <c>.transition_layers</c>, <c>.translation_scale</c>, <c>.epsilon</c>, <c>.inf</c> (ints / floats; missing keys take esmfold_v1's values).
    /// </summary>
    public const string BioFoldingPrefix = "bio.folding.";
    /// <summary>
    /// The language model token of every residue type of a protein structure predictor (int[21]: AlphaFold's residue order ARNDCQEGHILKMFPSTWYV,
    /// then the unknown residue X).
    /// </summary>
    public const string BioFoldingResidueTokens = "bio.folding.residue_tokens";
    /// <summary>Mask token id (masked language models).</summary>
    public const string TokenizerMaskId = "tokenizer.mask_token_id";
    /// <summary>
    /// How a text pair is laid out (cross-encoders): "bert" = cls A sep B sep (second text with token type 1),
    /// "roberta" = cls A sep sep B sep (no token types). String.
    /// </summary>
    public const string TokenizerPairStyle = "tokenizer.pair_style";
    /// <summary>WordPiece / text normalization: lowercase the input (bool).</summary>
    public const string TokenizerLowercase = "tokenizer.lowercase";
    /// <summary>Greedy-match tokenizers: upper-case the text before matching (bool; Caduceus' character tokenizer).</summary>
    public const string TokenizerUppercase = "tokenizer.uppercase";
    /// <summary>Greedy-match tokenizers: every unmatched character becomes an unknown token of its own instead of one per unmatched run (bool).</summary>
    public const string TokenizerUnknownPerCharacter = "tokenizer.unknown_per_character";
    /// <summary>WordPiece / text normalization: strip accents (bool; defaults to the lowercase setting like BERT).</summary>
    public const string TokenizerStripAccents = "tokenizer.strip_accents";

    /// <summary>Characters (string) a unigram tokenizer removes before tokenizing, with the text lower-cased by <see cref="TokenizerLowercase"/>.</summary>
    public const string TokenizerStripChars = "tokenizer.strip_chars";
    /// <summary>Unigram: whitespace a <c>Strip</c> normalizer removes from each text segment (string: "left", "right" or "both"; default none).</summary>
    public const string TokenizerStripWhitespace = "tokenizer.strip_whitespace";
    /// <summary>
    /// Unigram: Unicode normalization of the text (string: "nfkc", the default approximation of SentencePiece's nmt_nfkc map, "nfc" or "none";
    /// transformers 5 builds spm-only DeBERTa-v2 tokenizers with NFC).
    /// </summary>
    public const string TokenizerUnicodeNormalization = "tokenizer.unicode_normalization";
    /// <summary>
    /// Unigram: isolate every punctuation character (ASCII punctuation and Unicode categories P*) as a word of its own before the space
    /// prefix and segmentation (bool, default false; Hugging Face's <c>Punctuation</c> pre-tokenizer with behavior "isolated", DeBERTa-v2's
    /// <c>split_by_punct</c>). With <see cref="TokenizerSpacePrefixScheme"/> "first" only a segment's first piece gets the space prefix.
    /// </summary>
    public const string TokenizerSplitPunctuation = "tokenizer.split_punctuation";
    /// <summary>Longest input in tokens the model was trained for (int; embedding / reranking models).</summary>
    public const string TokenizerMaxLength = "tokenizer.max_length";

    /// <summary>
    /// Type of the span scoring head of a decision model (string; see <see cref="WellKnown.ScoreSpansGraph"/>): "endpoint" (vllm-sr
    /// Decision 2.0) or "joint_schema" (Cloudflare Clef). Its weights are below <c>span_head.</c>.
    /// </summary>
    public const string SpanHeadType = "span_head.type";
    /// <summary>LayerNorm epsilon of the span scoring head (float, default 1e-5).</summary>
    public const string SpanHeadNormEps = "span_head.norm_eps";
    /// <summary>
    /// Prefix of the answer temperatures of a decision model (float, &gt; 0; llama.cpp <c>&lt;arch&gt;.decision.temperature.&lt;name&gt;</c>):
    /// <c>span_head.temperature.&lt;kind&gt;</c> or <c>span_head.temperature.&lt;kind&gt;.&lt;bucket&gt;</c> (kind "choice", "score", "noul";
    /// buckets of the option count "2", "3_5", "6_10", "11"), <c>span_head.temperature.image</c> for requests with media.
    /// </summary>
    public const string SpanHeadTemperaturePrefix = "span_head.temperature.";
    /// <summary>
    /// Prefix of the score biases of a decision model (float[n]; llama.cpp <c>&lt;arch&gt;.decision.score_bias.&lt;n&gt;.&lt;level&gt;</c>, Decision 2.0's
    /// <c>score_bias.json</c>): <c>span_head.score_bias.&lt;n&gt;</c> holds the offsets added to the scores of a score question with n levels.
    /// </summary>
    public const string SpanHeadScoreBiasPrefix = "span_head.score_bias.";
    /// <summary>Attention heads of the layers of a "joint_schema" span scoring head (int).</summary>
    public const string SpanHeadHeadCount = "span_head.head_count";
    /// <summary>Routing layers (options attending to the prompt) of a "joint_schema" span scoring head (int).</summary>
    public const string SpanHeadRoutingLayerCount = "span_head.routing_layer_count";
    /// <summary>Joint layers (questions attending to each other and to the prompt) of a "joint_schema" span scoring head (int).</summary>
    public const string SpanHeadLayerCount = "span_head.layer_count";

    /// <summary>
    /// Span representation of a GLiNER entity extraction head (string; see <see cref="WellKnown.ExtractEntitiesGraph"/>): "markerV0" (an MLP
    /// each on the first and last word, concatenated, ReLU, an output MLP) or "token_level" (start / end / inside logits per word and type, spans
    /// assembled on the host). Its weights are below <c>gliner.</c>.
    /// </summary>
    public const string GlinerSpanMode = "gliner.span_mode";
    /// <summary>Longest entity span in words of a GLiNER head (int, GLiNER's <c>max_width</c>).</summary>
    public const string GlinerMaxWidth = "gliner.max_width";
    /// <summary>Longest text in words a GLiNER head reads at once (int, GLiNER's <c>max_len</c>; longer texts are read in windows).</summary>
    public const string GlinerMaxWords = "gliner.max_words";
    /// <summary>Token id of the entity type marker (<c>&lt;&lt;ENT&gt;&gt;</c>, int).</summary>
    public const string GlinerEntityTokenId = "gliner.entity_token_id";
    /// <summary>Token id of the separator between the entity types and the text (<c>&lt;&lt;SEP&gt;&gt;</c>, int).</summary>
    public const string GlinerSeparatorTokenId = "gliner.separator_token_id";
    /// <summary>
    /// Whether an entity type is embedded by its marker token (bool, default true, GLiNER's <c>embed_ent_token</c>); false: by the type's
    /// first token after the marker.
    /// </summary>
    public const string GlinerEmbedEntityToken = "gliner.embed_entity_token";
    /// <summary>
    /// How a GLiNER model splits text into words (string): "whitespace" (the regex <c>\w+(?:[-_]\w+)*|\S</c>, GLiNER's WhitespaceTokenSplitter).
    /// </summary>
    public const string GlinerWordSplitter = "gliner.word_splitter";
    /// <summary>
    /// Whether every word and entity type is tokenized with a leading space (bool, default false): GLiNER tokenizes them as pre-split words
    /// (<c>is_split_into_words</c>), and a byte-level BPE whose ByteLevel pre-tokenizer has <c>add_prefix_space</c> (the Ettin encoders of
    /// knowledgator's gliner-bi-*-v2.0) prefixes each of them with a space.
    /// </summary>
    public const string GlinerWordPrefixSpace = "gliner.word_prefix_space";
    /// <summary>
    /// Prefix of the label encoder of a GLiNER bi-encoder (gliner's <c>labels_encoder</c>, e.g. a MiniLM sentence encoder): its canonical
    /// <c>encoder.*</c> hyper-parameters and <c>tokenizer.*</c> keys are stored below this prefix, its weights too (<c>gliner.labels.token_embedding.weight</c>,
    /// <c>gliner.labels.layers.0.…</c>). A model with these keys reads entity types through the label encoder instead of the <c>&lt;&lt;ENT&gt;&gt;</c>
    /// prompt (see <see cref="WellKnown.EncodeEntityTypesGraph"/>).
    /// </summary>
    public const string GlinerLabelsPrefix = "gliner.labels.";

    /// <summary>Pooling an embedding model was trained with: "mean", "cls", "last" or "none" (string).</summary>
    public const string EmbeddingPooling = "embedding.pooling";
    /// <summary>Whether the embedding model's output is L2-normalized (bool).</summary>
    public const string EmbeddingNormalize = "embedding.normalize";
    /// <summary>
    /// Named prompt prefixes of an embedding model (string[] of "name=prefix" entries, e.g. "query=Instruct: ...\nQuery:"):
    /// prepended to the input text when the caller selects the prompt.
    /// </summary>
    public const string EmbeddingPrompts = "embedding.prompts";
    /// <summary>Default prompt name (string) applied when the caller selects none.</summary>
    public const string EmbeddingDefaultPrompt = "embedding.default_prompt";
    /// <summary>
    /// Late-interaction (ColBERT) query marker (string): the token text inserted after the first (classifier) token of every query, e.g.
    /// "[unused0]" (Stanford ColBERT) or "[Q] " (PyLate). Its presence marks a multi-vector model (<c>IMultiVectorEmbedder</c>).
    /// </summary>
    public const string LateInteractionQueryMarker = "late_interaction.query_marker";
    /// <summary>Late-interaction document marker (string), e.g. "[unused1]" or "[D] ".</summary>
    public const string LateInteractionDocumentMarker = "late_interaction.document_marker";
    /// <summary>Longest query in tokens, markers and special tokens included (int; Stanford ColBERT's <c>query_maxlen</c>, default 32).</summary>
    public const string LateInteractionQueryLength = "late_interaction.query_length";
    /// <summary>Longest document in tokens (int; <c>doc_maxlen</c>, default 180).</summary>
    public const string LateInteractionDocumentLength = "late_interaction.document_length";
    /// <summary>Whether short queries are padded with mask tokens to the query length ("query augmentation"; bool, default true).</summary>
    public const string LateInteractionQueryExpansion = "late_interaction.query_expansion";
    /// <summary>Whether the other tokens attend to the expansion (mask) tokens (bool, default false).</summary>
    public const string LateInteractionAttendExpansion = "late_interaction.attend_expansion";
    /// <summary>Words whose tokens are dropped from document vectors (string[]; ColBERT's punctuation skiplist).</summary>
    public const string LateInteractionSkiplist = "late_interaction.skiplist";
    /// <summary>
    /// Visual late interaction (ColPali, ColQwen2, ColModernVBERT): the prompt of a page image (string, special tokens parsed; holds the vision tower's image
    /// placeholder), e.g. "&lt;image&gt;&lt;bos&gt;Describe the image.\n". Its presence marks a multi-vector model over images
    /// (<c>IVisualDocumentEmbedder</c>): the decoder then builds only its embed graph, which takes the image rows.
    /// </summary>
    public const string LateInteractionImagePrompt = "late_interaction.image_prompt";
    /// <summary>Visual late interaction: the special tokens in front of a query (string, special tokens parsed; default none), e.g. "&lt;bos&gt;".</summary>
    public const string LateInteractionQueryStart = "late_interaction.query_start";
    /// <summary>Visual late interaction: plain text tokenized together with the query it precedes (string; default none), e.g. "Query: ".</summary>
    public const string LateInteractionQueryPrefix = "late_interaction.query_prefix";
    /// <summary>Visual late interaction: what follows a query (string, special tokens parsed; default none): the augmentation tokens and a newline.</summary>
    public const string LateInteractionQuerySuffix = "late_interaction.query_suffix";
    /// <summary>Visual late interaction: what follows a text document (string, special tokens parsed; default the query suffix), e.g. "[SEP]".</summary>
    public const string LateInteractionDocumentSuffix = "late_interaction.document_suffix";
    /// <summary>
    /// Sparse (SPLADE) activation of the masked-LM logits before max pooling over the tokens (string): "log1p_relu" = log(1 + relu(x))
    /// (sentence-transformers' "relu"), "log1p_log1p_relu" = log(1 + log(1 + relu(x))). Its presence marks a sparse model (<c>ISparseEmbedder</c>).
    /// </summary>
    public const string SparseActivation = "sparse.activation";
    /// <summary>
    /// Activation between the masked-LM head's dense layer and its norm (string: "gelu", "gelu_tanh", "relu", "silu"); default the trunk's
    /// <c>mlp.activation</c> (BERT's transform uses hidden_act; RoBERTa's lm_head, ModernBERT's head and DistilBERT's vocab_transform name theirs).
    /// </summary>
    public const string SparseHeadActivation = "sparse.head_activation";
    /// <summary>Subtracted from the masked-LM logits before the activation (float, default 0; Linkup SparseUp's logit_shift).</summary>
    public const string SparseLogitShift = "sparse.logit_shift";
    /// <summary>Divides the shifted logits before the activation (float, default 1; Linkup SparseUp's logit_sigma).</summary>
    public const string SparseLogitScale = "sparse.logit_sigma";
    /// <summary>
    /// Keeps only each token's this many largest weights before pooling over the sequence (int, default 0 = all; Linkup SparseUp's
    /// position_top_k). The sparse graph then emits each token's top entries and the embedder pools them.
    /// </summary>
    public const string SparsePositionTopK = "sparse.position_top_k";
    /// <summary>Whether the tokens of the query / document prompt take part in the max pooling (bool, default true; false for Linkup SparseUp).</summary>
    public const string SparsePoolPrompt = "sparse.pool_prompt";
    /// <summary>Whether a space is put in front of the text (not of the prompt) before tokenizing (bool, default false; byte-level BPE models trained so).</summary>
    public const string SparseTextPrefixSpace = "sparse.text_prefix_space";
    /// <summary>
    /// The recognition tasks of a vision-language model that reads text from an image (string[] of "name=prompt" entries, the first is the default, e.g.
    /// "text=Text Recognition:", "table=Table Recognition:"): the user-turn text the model is prompted with next to the image (<c>ITextRecognizer</c>).
    /// </summary>
    public const string RecognitionTasks = "recognition.tasks";
    /// <summary>Rows a sequence classification head reads (string): "cls" (the first row, default) or "mean" (the average of the rows).</summary>
    public const string ClassifierPooling = "classifier.pooling";
    /// <summary>Activation after the dense layer of a sequence classification head (<c>classifier.pre</c>): "gelu", "gelu_tanh", "relu", "silu", "tanh" (string).</summary>
    public const string ClassifierHeadActivation = "classifier.head_activation";
    /// <summary>Activation applied to classifier logits to get a score: "sigmoid", "softmax", "none" (string).</summary>
    public const string ClassifierActivation = "classifier.activation";
    /// <summary>Label names of a classifier head (string[]).</summary>
    public const string ClassifierLabels = "classifier.labels";
    /// <summary>
    /// The host-side image preprocessing of an image model as the JSON of an <see cref="Sharplight.Images.ImageProcessorConfig"/> (string); adapters store it
    /// in the configuration of the model's feature-extractor component.
    /// </summary>
    public const string ImageProcessor = "image_processor.json";
}
