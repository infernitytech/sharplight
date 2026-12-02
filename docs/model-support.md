# Model support survey and bring-up plan

Status: survey written 2026-11-13 against llama.cpp `master` (src/llama-arch.cpp `LLM_ARCH_NAMES`, src/models/*.cpp graph builders, tools/mtmd/models) and the Sharplight tree as found in the working copy. Reference runtime for parity outputs: llama.cpp build b11177 (`llama-completion`).

Contents: 1 summary, 2 what Sharplight supports today, 3 building blocks ranked by unlock value, 4 architecture matrix, 5 bring-up waves, 6 Qwen3.8-Next (qwen4exp) deep dive, 7 multimodal projectors, 8 test assets and llama.cpp reference outputs, 9 how the references were produced, 10 the real-checkpoint sweep (round 10), 11 bring-up round 11 (the sweep's open rows), 12 text to speech, 13 speech to text; later sections: the vision, audio, image and video task layers (14-18, 22), the popularity sweeps (17, 19-21, 23, 33), bring-up rounds 2-3 (24, 25), llama.cpp additions (26), time series (27-32), GigaChat4 (34), retrieval (35) and 3D (36, VGGT multi-view reconstruction 42).

## 1. Summary

llama.cpp lists **172** architecture names (`LLM_ARCH_NAMES`, excluding `(unknown)`; `clip` is the mmproj pseudo-architecture). The matrix below counts the 172 of the pinned parity commit 8ca5a80; llama.cpp HEAD (b12798, 9fa7a33, 2026-11-27) has 182, the 10 additions are tracked in their own table at the end of section 4 and in section 26. Classification used throughout:

- **supported**: imports (GGUF and/or HF) and runs end to end on the CPU and Vulkan providers through an existing adapter, with a test or fixture behind it.
- **partial**: the graph can be expressed with ops and kernels Sharplight already has. What is missing is an importer mapping (GGUF arch name, hyper-parameters, tensor names, HF `model_type`) and/or a small adapter feature (LayerNorm, parallel residual, branch scale, routing bias, an activation). No new kernel.
- **missing**: needs a new op/kernel, a new cache kind, a new model topology (encoder, encoder-decoder) or a runtime feature (diffusion, speculative decoding).

| Status | Architectures |
|---|---|
| supported | 168 |
| partial | 1 |
| missing | 3 |
| total | 172 |

Counts as of 2026-11-14, recounted from the matrix in section 4 (the survey started at 15 / 90 / 67; before the first 2026-11-14 round the matrix stood at 79 / 39 / 54, the summary had not been updated). Of the 4 missing ones, 3 are TTS/audio-codec decoders that are out of scope for a text runtime (qwen3tts, pockettts, wavtokenizer-dec). The 2026-11-14 round moved 23 rows to supported: qwen2moe, starcoder, refact, jais, jais2, orion, codeshell, plamo, plamo3, pangu-embedded, maincoder, spark2_5, baichuan, granite_swa, mellum, dbrx, deepseek, bailingmoe, mistral4, plm and cohere2moe (importer mappings, `moe.shared_scale`, latent-decoder query temperature; tiny random models checked against transformers logits/greedy ids and llama.cpp b11177 greedy ids, `tests/Sharplight.Families.Tests/MappedFamilyCases.cs`), plus bert and nomic-bert, which the encoder adapter already ran (`Sharplight.Embeddings.Tests`). The second 2026-11-14 round moved 16 more: the embedding families eurobert, neo-bert, llama-embed, gemma-embedding, modern-bert and jina-bert-v2 (bidirectional decoder layers with symmetric sliding windows and Dense projections after pooling, encoder ALiBi; tiny models vs transformers and llama-server `/embedding`, real ModernBERT-base and EuroBERT-210m vs transformers and jina-embeddings-v2-small-en vs llama.cpp, `tests/Sharplight.Families.Tests/EmbeddingFamilyTests.cs`), and talkie, nanbeige, arctic, deci, grok, maple, step35, kolibri1, ricursive and phimoe (clamped SwiGLU, sparsemixer routing, layer loops, value residual, embedding skip, attention-free and MLP-free layers; tiny GGUFs vs llama.cpp greedy ids, real Nanbeige4.2-3B). ALiBi now runs in the Vulkan attention kernels, so bloom, mpt, refact, jais and Baichuan-13B no longer fall back to the CPU. The third 2026-11-14 round moved 10 more: lfm3, maion-coder, beam, muse-spark and clover_moe (tiny GGUFs vs llama.cpp 8ca5a80, which b11177 predates; LFM3-1.7B vs llama.cpp), t5 (new `encoder_decoder` adapter with relative position bias and cross-attention, also running the HF-only bart and mbart; flan-t5-small vs llama.cpp and transformers), qwen3vl and qwen3vlmoe (DeepStack towers and M-RoPE on the decoder's multimodal graph; Qwen3-VL-2B with an image vs transformers and llama.cpp), qwen2vl (language model, tiny models vs transformers and llama.cpp b11177) and hy_v4 (hyper-connections as the shared `StreamHyperConnections` block, attention sinks and output gate on latent attention; tiny models vs transformers); t5encoder went from missing to partial (mapped, not yet verified). The fourth 2026-11-14 round moved 3 more: gemma3n (AltUp streams, LAuReL and Gaussian activation sparsity as decoder blocks on the Gemma 4 path; tiny float32 model vs transformers, its converted GGUF vs the same ids, gemma-3n-E2B-it Q4_K_M vs llama.cpp b11177, CPU and Vulkan), paddleocr (language model: ERNIE-4.5 with sectioned M-RoPE; tiny model vs transformers and llama.cpp 11139, which has the architecture b11177 lacks) and t5encoder (tiny GGUF vs transformers' T5EncoderModel). The fifth 2026-11-14 round moved 3 more: kimi-linear and bailingmoe3 (Kimi delta attention: `GatedDeltaRule` with a decay per key channel, CPU and Vulkan, as the shared `ChannelDeltaAttention` mixer on the latent decoder; latent attention without rope and with a per-head output gate) and minimax-01 (lightning attention: the additive, decay-only form of `GatedDeltaRule` with time-invariant gates as the shared `LightningAttention` mixer on the hybrid stack, residuals from the normalized input with per-layer scales); tiny float32 models vs transformers (greedy ids and prompt logits, CPU and Vulkan, plus recurrent rollback), converted tiny GGUFs (`tools/convert_tiny_gguf.py`) vs llama.cpp b11177 greedy ids, `tests/Sharplight.Families.Tests/LinearAttentionFamilyCases.cs`. MiniMax deviation: transformers rotates the whole head of the softmax layers, the original model and llama.cpp only `rotary_dim` channels; the importers follow `rotary_dim` when the config has it. The sixth 2026-11-14 round moved deepseek32 and glm-dsa (DSA indexer in its dense regime, as for hy_v4: the context is capped at `index_topk`, where the indexer keeps every visible token; tiny models with a budget covering the test sequence vs transformers, the deepseek32 GGUF vs llama.cpp b11177; llama.cpp's glm-dsa graph leaves the transformers ids at the 4th token on the same weights, so that file is checked against transformers). The seventh 2026-11-14 round moved the masked-diffusion models dream, llada, llada-moe and rnd1 (a bidirectional `denoise` graph with logits for every row on the shared decoder, and `DiffusionGenerator` for the decoding loop: Dream's timestep schedule or LLaDA's block schedule, confidence / margin / entropy unmasking, greedy; exposed to `IChatClient` users through `DiffusionGenerationBackend`, which `SharplightChatClient` picks for diffusion models). Tiny random models (`tools/mk_tiny_diffusion.py`: transformers' forward pass with an all-visible mask plus the reference decoding loops written out from Dream's `diffusion_generate` and LLaDA's `generate.py`) and their converted GGUFs give the same 24 ids on CPU and Vulkan (`tests/Sharplight.Families.Tests/DiffusionGenerationTests.cs`). llama.cpp b11177 ships no `llama-diffusion-cli`, so the GGUFs were checked with one built from the b11139 source: its sampler always draws through a `dist` sampler, so it is deterministic only with `--top-k 1` (every confidence 1, earliest masked positions first); in that mode all four GGUFs give the same text as the same loop on transformers. LLaDA-MoE's Hugging Face checkpoints reuse LLaDA's model type `llada` with Qwen3-MoE tensor names, so only its GGUF is mapped. RND1's own sampler keeps the highest-entropy positions masked on a linear schedule; `DiffusionUnmasking.Entropy` with the timestep schedule is the closest setting. The Qwen2-VL and Qwen2.5-VL image towers now run too (windowed attention, RMS / LayerNorm, gated / quick-GELU MLPs; HF and mmproj, verified against transformers and llama.cpp with Qwen2-VL-2B and Qwen2.5-VL-3B). The eighth 2026-11-14 round added the sparse regime of the DSA indexer, so deepseek32, glm-dsa and hy_v4 are no longer capped at `index_topk`: `IndexerTopK` scores the visible keys of the indexer key cache per row (Σ_h w·relu(q·k)) and picks the k best (exact positions, ties to the lower position; a workgroup radix select shared with `TopK` on Vulkan), and `CachedAttention` with `selection` attends only to those positions; both have the multi-sequence form. The indexer runs only when the context exceeds the budget. Tiny models with `index_topk` 8 and 16 indexer heads (scores re-initialized so that torch.topk has no ties at the boundary) match transformers on CPU and Vulkan (prompt logits, 24 greedy ids, Hunyuan v4 with a shared indexer layer), batched decoding matches single-sequence decoding, and the deepseek32 GGUF matches llama.cpp b11177; llama.cpp's glm-dsa graph leaves the transformers ids at the 6th token, as in the dense regime. The masked-diffusion models are now served by the continuous-batching engine as well (and so by the serving host's chat-model loader and its OpenAI / Anthropic endpoints): `LlmModel.CreateBatchDecoder` returns a `DiffusionBatchDecoder` for them, and the engine keeps one `DiffusionSequence` (the schedule state shared with `DiffusionGenerator`) per running request, advancing all of them one denoising step per scheduler step in packed passes, streaming each block's tokens once it is final; `GenerationRequest.Diffusion` (and `ChatRequest` / `CompletionRequest.Diffusion`) carries the schedule. Requests of different lengths denoised together give exactly the single-sequence generator's ids, and the reference prompt the transformers reference, on CPU and Vulkan (`tests/Sharplight.Families.Tests/DiffusionServingTests.cs`). Sampling settings, log-probabilities and minimum lengths do not apply to diffusion decoding; output constraints are rejected. The ninth 2026-11-14 round moved jina-bert-v3 (jina-embeddings-v3: the encoder adapter's post-norm layers with rope and a fused qkv; Hugging Face `jina_embeddings_v3` and GGUF `jina-bert-v3`, tiny models vs transformers and llama.cpp b11177) and nomic-bert-moe (nomic-embed-text-v2-moe: the shared `MoeBlock` in the encoder adapter; tiny GGUF vs llama.cpp b11177). The tenth 2026-11-14 round moved chameleon (per-head q/k layer norms with a gain and bias per head, `attention.qk_norm_type`, swin-norm layers as post-norm, the image-token logits suppressed through `logits.suppressed_ranges`; HF and GGUF, tiny models vs transformers and llama.cpp 8ca5a80, whose swin-norm graph feeds the MLP the normed attention output instead of the residual stream, so the swin GGUF is checked against transformers) and gemma-embedding2 (EmbeddingGemma 2: the bidirectional decoder with per-layer head sizes, unscaled attention, v norm and per-layer embeddings computed from a projection of the token embeddings alone; HF only, tiny model vs transformers, no llama.cpp release has the architecture) to supported, and minimax-m3 and glm5-next from missing to partial: MiniMax-M3 is the decoder with per-head Gemma q/k norms, partial rope, dense and MoE layers with the clamped SwiGLU-OAI and a shared expert (HF `minimax_m3_vl` and GGUF `minimax-m3`), GLM-5.3-Flash the latent decoder with Kimi delta attention, rope-less latent attention (0 rotary dimensions), SwiGLU clamped in every MLP (`mlp.swiglu_clamp`) and DeepSeek-V4 hyper-connections averaged by the final head (HF `glm5_next` and GGUF `glm5-next`). Both select keys with indexers that differ from DSA's token indexer (MiniMax: blocks of keys per key-value group; GLM-5.3-Flash: k-pools of keys plus the current tail), and only their dense regime is implemented, so the context is capped at the indexer budget (`index_topk_blocks` x `index_block_size`, `index_topk`); tiny models whose budget covers the test sequence match transformers and llama.cpp 8ca5a80 on CPU and Vulkan, batched decoding matches single-sequence decoding (`tests/Sharplight.Families.Tests/ExtendedFamilyCases.cs`, `ExtendedFamilyServingTests.cs`). The eleventh 2026-11-14 round (bring-up round 8) moved minimax-m3 and glm5-next to supported: `IndexerTopK` now selects aligned groups of positions (`group`), scored by the best position of the group (`group_score` "max", MiniMax) or by a softmax-gated pooled key over complete groups (`group_score` "pooled", GLM-5.3-Flash, the cache rows holding key and gate), with the latest groups forced (`local`), the incomplete group appended (`tail`) and one selection per indexer head (`per_head`, output [T, H, width]); `CachedAttention` takes such a per-head selection (query head h reads selection head h / (Hq / Hs)). Both run on CPU and Vulkan (one workgroup per row and selection head, radix select over the groups) with the multi-sequence and paged forms, so neither model is capped at its budget any more. MiniMax's block indexer is the decoder's `BlockSparseIndexer` (`attention.block_indexer.*`), GLM-5.3-Flash's k-pool indexer the latent decoder's `SparseAttentionIndexer` with `pool_size` / `pool_tail`. Tiny models in the sparse regime (budgets of 12 and 8 positions, indexer weights re-initialized by `tools/mk_tiny_group_sparse.py` so that no group scores tie at the boundary) match transformers on CPU and Vulkan, HF and GGUF; the GLM-5.3-Flash GGUF also matches llama.cpp 8ca5a80, while llama.cpp's batched block-sparse MiniMax prefill continues differently from transformers (token-by-token decoding gives the transformers ids); batched decoding matches single-sequence decoding. The same round moved mistral-large4 and dots3note (GGUF only) and eagle3 to supported. Mistral Large 4 is the latent decoder with per-layer rope (`rope.layers`: rope-less layers keep the whole head in the latent), layers reading an earlier layer's latent cache (`attention.kv_source_layers`), scalable softmax (the query scaled by s_h·ln(pos+1)+b_h per head, `ScalableSoftmax`, on the attention and the indexer queries), a LayerNorm'd indexer query, learned yarn factors and final logit softcapping; dots.3 adds sliding-window layers with their own MLA geometry, head count and rope base (`attention.sliding.*`), an RMS norm on the rope key and a per-head sigmoid attention gate. Tiny GGUFs (`tools/mk_tiny_gguf.py`) match llama.cpp 8ca5a80 on CPU and Vulkan (mistral-large4: llama.cpp with flash attention or token by token, and a float64 numpy reference of its graph, `tools/ref_mistral_large4.py`; llama.cpp's batched prefill without flash attention continues differently). EAGLE-3 drafters load as the `draft` auxiliary source of their target (`LlmLoadOptions.Auxiliary`): the target's decode graphs export the inputs of the three fused layers (`hidden_taps`), and the drafter (`Eagle3DraftHead`: fc over the fused features, one decoder layer over the normed embedding and features, its own vocabulary mapped through `d2t`) becomes the draft graph that `MtpSpeculator` runs, its rows [target features | fed-back pre-norm state]. A tiny Llama target and drafter (`tools/mk_tiny_eagle3.py`, HF and converted GGUF) propose the drafts of a transformers + numpy reference, and greedy output with speculation equals output without, on CPU and Vulkan (`SpeculativeDecodingTests`). DFlash drafters (block diffusion over the target's features, with the DFlash2 and LiLiCorr variants) are still missing. The twelfth 2026-11-14 round (bring-up round 9) moved 16 missing and all 3 partial rows to supported (168 / 0 / 4). A Vulkan attention head size that is not a multiple of 8 no longer fails loading: the per-head kernel reads one key element per load for such heads (tiny Llama with head size 12 vs transformers, kernel cases with head sizes 12 and 20). Vision / OCR: deepseek2-ocr (DeepSeek-OCR, Unlimited-OCR and DeepSeek-OCR-2 from HF and GGUF + mmproj: DeepSeek-V2's MoE with multi-head attention, and a SAM ViT-B stage with windowed relative-position attention and a convolution neck over a padded 1024-pixel global view and tiles, followed by CLIP-L with newline and view-separator rows or, for OCR-2, a Qwen2 query encoder over the SAM features and learned queries; tiny checkpoints match transformers to 2.5e-5 relative; llama-mtmd-cli's global view is 2e-3 (OCR) / 9e-3 (OCR-2) from transformers, and its tile positions read the class token's position from the wrong row), hunyuan_vl (XD-RoPE as a generic per-element rope-section variant, the perceiver projector; text identical to llama.cpp 8ca5a80, its tower differs by its (n+0.1)/grid resampling and tanh GELU) and cogvlm (visual experts as the generic per-token weight-set block `TokenWeightSets`, the EVA2-CLIP tower; llama.cpp 8ca5a80 samples the first prompt row because its graph lacks output-row selection, its tower assigns the patches shifted position rows and its converter drops the visual experts, so the remote code is the reference). Tiny GGUF + mmproj pairs of all six tiny VL families are now checked end to end against transformers (`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`). Latent decoder: kimi-k3 / kimi-k31 (block attention residuals `AttentionResiduals`, the situ activation, a norm on the routed-expert sum of latent MoE, per-channel delta-attention decay; K3.1 adds a DSA indexer without rope and layers sharing the previous selection; the published MXFP4 compressed-tensors checkpoint and Kimi's tiktoken tokenizer load as is; llama.cpp's converter keeps one decay per head, so the GGUFs have their own reference, and its batched prefill differs from its token-by-token decoding, which matches), xing4_0 (manifold hyper-connections with a mixing clamp, transposed mixing and eps options of `StreamHyperConnections`; llama.cpp's fused mixing kernel has no clamp, so its ids are checked on an unclamped model) and deepseek4 (compressed KV caches as a new cache kind, `StateDefinition.Compression`, with the `WindowPool` op and a `compression` attribute on CacheWrite / CachedAttention / IndexerTopK, single-sequence, multi-sequence and paged; hash routing from `router.token_experts`; tiny model vs transformers and llama.cpp 8ca5a80 with f32 caches; Vulkan kernels for every compressed-cache op, no CPU fallback) and deepseek41 (GGUF: Engram per-layer n-gram embeddings (`EngramMemory`, `NGramHash` with `stop_cuts`), layers sharing compressed caches and selections, two-level candidate selection (`IndexerTopK` `candidate_group`); tiny GGUF `tools/mk_tiny_deepseek_v41.py` vs a float64 numpy reference of llama.cpp's graph (`tools/ref_deepseek_v41.py`) and llama.cpp 8ca5a80 decoding token by token, f32 caches; llama.cpp's batched prompt decode continues differently from its own token-by-token decoding). Decoder: grovemoe (adjugate experts in the shared `MoeBlock`; llama.cpp computes the adjugate branch differently from the remote code, which is the reference), k2-horizon (`ValueExperts`, MoVA routed value experts, RMS norms over channel groups, a softplus output gate), hrm_text (`HierarchicalCycles`: low and high stacks of shared-weight layers with per-pass KV caches), sensenova_u1 (q/k norms per part of the head, `attention.qk_norm_groups`; text only), limite (value embeddings, exclusive self attention, MUDD `DenseConnections`, a sigmoid logit cap; HF remote-code checkpoints with the converter's folds applied at import), graniteswitch (`AdapterRouter`, a one-head attention over a per-token table choosing each row's adapter, and `SwitchedLora` deltas through MatMulId) and metis16 (canonical `depth_memory`: multi-pass Mamba-2 / attention over parallel streams with `StaticStreamMixing`, a per-token `DepthMemory`, routing-feature-aware latent experts and a continuation head; GGUF only). qwen4exp's QSA indexer now runs its sparse regime (`IndexerTopK` group score "mean" with an optional pool norm and rope; the context is no longer capped). Gemma 4 assistants run as the target's draft graph (canonical `shared_kv_draft`: the target exports its final hidden state and the keys and values of its last full and sliding layers; centroid-masked head; drafts match transformers, whose sliding layers see window + 1 keys where llama.cpp's see window - 1). The decision models clef and vllm-decision2 score options of question spans through the generic `score_spans` graph and `SpanScorer` (`Sharplight.Llm.Scoring`), head chosen by `span_head.type` (`joint_schema`, `endpoint`). Every family has tiny models vs transformers, the remote code or a numpy reference of the llama.cpp graph, and vs llama.cpp 8ca5a80 where it has the architecture, on CPU and Vulkan, with batched decoding matching single-sequence decoding (case files CrossLayerFamilyCases, DeepseekOcrFamilyCases, MoeVariantFamilyCases, AdapterFamilyCases, KimiK3FamilyCases, DeepSeekV4Cases, SparseQsaCases, VisionLanguageFamilyCases; SpanScoringTests, SpeculativeDecodingTests, TinyDeepseekOcrImageTests). CPU and Vulkan segments of one compilation now share the states they touch (`StateHandoffTests`). Still missing: dflash (skipped this round) and the three TTS decoders. The 2026-11-15 round (bring-up round 10) swept released checkpoints instead of architectures (section 10): of 1138 GGUF files in 88 Hub repositories, the header-only check and the real import now agree on every one, 1051 import, and the rejections are draft files, files without an architecture, dflash / inkling, unknown fork-only ggml types, NVFP4 per-tensor scales and incomplete uploads; greedy output equals llama.cpp 8ca5a80 on Vulkan and CPU for 9 checkpoints and differs elsewhere only by rounding (f32-reference correlation ≥ 0.989). The round added latent and heterogeneous (Puzzle) experts and MTP-block handling for Nemotron-H, managed decoders for every ggml block format and the gemma-embedding2 GGUF mapping. Bring-up round 11 (section 11) moved dflash to partial (plain DFlash and DFlash2 drafters; the LiLiCorr variant is open) and worked through the sweep's open rows: HF mappings for lfm3, spark2_5, clover_moe, nemotron_h_omni, mimo_v2, llava_onevision2 and paligemma (partial), the fork architecture inkling (a row of its own in section 4, outside the 172) and the fork-only ggml types 64–66 and 144–149; the three TTS decoders remain missing.

Headline findings:

1. Qwen3.5/3.6/3.8 **dense** (`qwen35`) works. Three further Qwen architectures matter next: `qwen35moe` (Qwen3.5/3.6-35B-A3B) and `qwen3next` (Qwen3-Next-80B, Qwen3-Coder-Next) are *partial*: Qwen35Adapter plus the MoE sub-graph that DecoderAdapter already has, plus a sigmoid-gated shared expert. `qwen4exp` (what the Hub calls **Qwen3.8-Flash-Next**, HF `qwen4_exp`) is *missing*: it adds hyper-connections, a sparse-attention indexer and n-gram hash embeddings (section 6).
2. The generic decoder adapter already covers a surprising amount (sliding window, softcap, sinks, QK-norm, partial/NoPE rope, per-layer head sizes, KV sharing, PLE, sigmoid MoE with shared expert, longrope/yarn). The bulk of the 90 partial architectures needs only LayerNorm + parallel residual, branch scaling, routing bias/groups and mappings.
3. Weight formats were a second, independent gap and are now closed by quantisation track Q: F32/F16/BF16, Q4_0/1, Q5_0/1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S/IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S, IQ4_NL, IQ4_XS, TQ1_0/TQ2_0, MXFP4, NVFP4, FP8 (E4M3 / E5M2 and block-scaled E4M3, section 2.4) and the Bonsai Q1_0/Q2_0/PQ2_0/PTQ1_0 have CPU and Vulkan compute paths (dequantisation bit-exact against ggml, see `tests/Sharplight.Cpu.Tests/GgmlDequantTests.cs`). Only Q8_K (activation-only) and the GGUF `f8_e4m3` type id are registered without kernels. Unsloth `UD-*` quants mix Q2_K/Q3_K/IQ tensors, gpt-oss is MXFP4, so this gated real models regardless of architecture. Concrete example (tensor types read from the GGUF headers): Qwen3.8-Flash-Next `UD-Q4_K_XL` uses only Q8_0, Q5_1, Q4_K, Q5_K, IQ4_NL, BF16 and F32, while the other community quants of the same model contain IQ2_S, IQ3_S or IQ3_XXS tensors (and one unknown ggml type id 42) (the AtomicChat file named `4.27bpw-Q4_K_M` is in fact IQ2_S/IQ3_S/IQ4_NL/Q8_0 plus a Q5_1 table). Quant names do not predict kernel coverage: check the tensor types.

## 2. What Sharplight supports today

### 2.1 Importers and adapters

| Canonical arch | Adapter | GGUF `general.architecture` | HF `model_type` |
|---|---|---|---|
| `decoder` | DecoderAdapter | llama (incl. Mixtral), qwen2, qwen3, gemma, gemma2, gemma3, gemma4, phi2, phi3, olmoe, qwen3moe, muse-glimmer, flint, smollm3, olmo, olmo2, glm4, chatglm, ernie4_5, hunyuan-dense, exaone, exaone4, seed_oss, internlm2, qwen, xverse, openelm, granite, granitemoe, minicpm, starcoder2, command-r, cohere2, falcon, gptneox, gpt2, nemotron, stablelm, apertus, arcee, qwen2moe, starcoder, refact, jais, jais2, orion, codeshell, plamo, plamo3, pangu-embedded, maincoder, spark2_5, baichuan, granite_swa, mellum, dbrx, deepseek, bailingmoe, cohere2moe, qwen3vl, qwen3vlmoe, qwen2vl (and the families listed in GgufArchitectureMappings) | llama, mistral, mixtral, qwen2, qwen3, gemma, gemma2, gemma3_text, gemma3 (text decoder of Gemma3ForConditionalGeneration), gemma4(_text/_unified(_text)), phi, phi3, olmoe, qwen3_moe, muse_glimmer, flint, smollm3, olmo, olmo2, olmo3, glm4, ernie4_5, hunyuan_v1_dense, exaone, exaone4, seed_oss, internlm2, granite, granitemoe, minicpm, starcoder2, cohere, cohere2, falcon, gpt_neox, gptj, gpt2, nemotron, stablelm, apertus, arcee, qwen2_moe, gpt_bigcode, jais2, granite_swa, granitemoe_swa, granitemoeshared, mellum, dbrx, cohere2_moe, qwen3_vl, qwen3_vl_moe, qwen2_vl, qwen2_5_vl (and the families listed in HfArchitectureMappings) |
| `latent_decoder` | LatentDecoderAdapter | deepseek2, minicpm3, mistral4, plm, kimi-linear, bailingmoe3, deepseek32, glm-dsa, glm5-next, mistral-large4, dots3note | deepseek_v2, deepseek_v3, kimi_k2, glm4_moe_lite, minicpm3, mistral4, hy_v4, kimi_linear, bailing_hybrid, deepseek_v32, glm_moe_dsa, glm5_next |
| `encoder_decoder` | EncoderDecoderAdapter | t5, t5encoder | t5, mt5, umt5, bart, mbart |
| `encoder` | EncoderAdapter | bert, nomic-bert | bert, roberta, xlm-roberta, nomic_bert |
| `qwen3_5` | Qwen35Adapter (+ Qwen35Multimodal, VisionTowerGraph) | qwen35 (+ `clip` projector `qwen3vl_merger`) | qwen3_5, qwen3_5_text |
| `nemotron_h` | NemotronHAdapter | nemotron_h, nemotron_h_moe | nemotron_h |
| vision tower | VisionTowerGraph | clip (only `qwen3vl_merger`, with or without DeepStack layers) | embedded in Qwen3.5 and Qwen3-VL(-MoE) HF checkpoints |

Format-specific code lives only in Sharplight.Import.Gguf / Sharplight.Import.HuggingFace / Sharplight.Import.Onnx; adding a family is one `IGgufArchitectureMapping` / `IHfArchitectureMapping` class plus a `Register` call (GgufArchitectureMapping.cs, HfArchitectureMapping.cs). The ONNX importer is generic (ONNX zoo tests: detection, SAM, diffusion VAE/UNet, whisper decoder, CLIP/SigLIP, ...), so BERT-style encoders are reachable through ONNX today but not through GGUF/HF.

### 2.2 What DecoderAdapter expresses (documented in its XML remarks)

GQA/MQA; per-head QK RMS norm (weighted or unweighted), value norm; partial rotary, neox/gptj pairing, local rope base, yarn/llama3/longrope frequency factors, attention scale; sliding window with per-layer pattern; logit soft-capping and final soft-capping; attention sinks; sigmoid attention output gate; per-layer head dim / kv heads / KV sharing / NoPE layers; k = v layers; sandwich norms (`attention.out_norm`, `mlp.out_norm`); embedding scale, embedding norm, logit scale; gated or ungated MLP (silu/gelu/gelu_tanh/relu) with optional biases; MoE (softmax or sigmoid scores, renormalisation, weight scale, rank-3 expert weights through MatMulId, ungated shared expert, leading dense layers); Gemma 3n/4 per-layer embeddings. Waves 0 and 2 added: layer norm (with bias, or non-parametric), parallel residual, residual-branch scale, ReLU^2 / xIELU / SwiGLU-OAI activations, learned absolute positions, q/k norm after rope, per-layer head counts, q/k/v clamping, biased output head (`DecoderNorm`, `IMlpActivation` and the `Sequential`/`Parallel` layer topology in Sharplight.Architectures). Later rounds added routing bias and groups, ALiBi (CPU and Vulkan kernels: scalar, split-K decode and flash attention), bidirectional decoder layers (`attention.causal` = false: embedding graph only, symmetric sliding window, `embedding_projection.{i}` Dense layers after pooling), `moe.shared_scale` and query temperature on the latent decoder as well.

### 2.3 Graph ops available (Sharplight.Core StandardOps)

Attention, CachedAttention, CacheWrite, Rope, RmsNorm, LayerNorm, GroupNorm, L2Norm, Linear, MatMul, BatchMatMul, **MatMulId** (MoE), TopK, Softmax, Gather*/Scatter*, CumSum, Trilu, **CausalConv1d**, **GatedDeltaRule** (Qwen3.5 linear attention), **SelectiveScan** (Mamba-2 SSD), the ONNX-style elementwise/reduction/spatial set (Conv, Pool, Resize, GridSample, ...). **SelectiveScan** also covers Mamba-1 (A as [H, N]), **Wkv7**, **Wkv6** (RWKV recurrences); all of them have the multi-sequence form. CachedAttention takes `v_dims` (values = the first v_dims entries of each cache row, so the MLA latent cache serves as K and V). GatedDeltaRule also takes a decay per key channel ([T, H, Dk], KDA), time-invariant gates ([H]) and the additive rule (lightning attention). **IndexerTopK** (DSA lightning-indexer scoring and top-k over the indexer key cache) and CachedAttention's `selection` input (attention over given key positions) cover sparse attention. Not present: attention score bias, int hash ops.

### 2.4 Weight formats with compute kernels

CPU (Quant.cs and its partials Quant.KQuants/Iq/Fp4/Fp8/Ternary/Grouped.cs) and Vulkan (Sharplight.Shaders/Kernels/common.slang, quant_k.slang, quant_iq.slang, quant_fp8.slang, quant_group.slang; the lowering table is GraphLowerer.Support.cs): F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4; Bonsai Q1_0, Q2_0, Q2_0_G128, Tern1_G128; FP8 `f8e4m3`, `f8e5m2` (one byte per value) and the block-scaled `f8e4m3_b32` { f32 d; u8 q[32] } / `f8e4m3_b128` { f32 d; u8 q[128] } (value = d * e4m3(q), blocks along K); the group-scaled formats of quantized Hugging Face checkpoints (below): `nvfp4_gs` { f32 g; u8 d[4]; u8 qs[32] } (an NVFP4 block with its global scale), `q4z_g32` / `q4z_g128` { f16 d; f16 z; u8 qs[G/2] } and `q8z_g32` / `q8z_g128` { f16 d; f16 z; u8 q[G] } (value = (q - z) * d, 4-bit runs laid out like Q4_0), `nf4_b64` { f32 d; u8 qs[32] } (value = d * NF4[q]), `fp4_b64` (the same layout with the bitsandbytes FP4 code book), `q8a_g32` { f32 d; i8 q[32] } (value = q * d / 127, the LLM.int8 row absmax form) and `q2s_g128` { f32 d; u8 qs[32] } (ternary codes, value = (code - 1) * d, the BitNet I2_S layout). The IQ lookup grids come from ggml-common.h via tools/gen-quant-grids.py (src/Sharplight.Cpu/Grids, Kernels/grid_*.slang). Q8_K fails at load.

Quantized Hugging Face checkpoints (`HfQuantizedWeights` in Sharplight.Import.HuggingFace: `HfFp4Weights`, `HfIntegerWeights` with `HfGptqLayouts` / `HfAwqLayouts` / `HfAwqGemvFastLayouts` / `HfMarlinLayouts` / `HfCompressedIntLayouts` / `HfQuarkLayouts` / `HfQuantoLayouts` / `HfTorchAoLayouts` / `HfHqqLayouts` / `HfEetqLayouts`, `HfQuarkFloatWeights`, `HfBitsAndBytesWeights`). As with FP8, each quantized weight is re-blocked row by row while it is read, before the architecture mapping; weights stay quantized (the BF16 fallbacks are listed). Every format is checked bit for bit against the library's own dequantization on the CPU and on Vulkan (tests/Sharplight.Import.HuggingFace.Tests/QuantizedImportTests.cs, checkpoints made by the libraries with tests/Sharplight.Families.Tests/tools/mk_tiny_quantized.py, references from hf_quant_reference.py) and end to end against transformers' logits (Families QuantizedCheckpointTests).
- NVFP4: ModelOpt (`quant_algo NVFP4`; U8 `X.weight`, E4M3 `X.weight_scale` per 16 values, f32 `X.weight_scale_2`) and compressed-tensors `nvfp4-pack-quantized` (`X.weight_packed`, `X.weight_global_scale`, a divisor). A global scale that is a power of two folds exactly into the E4M3 block scales (`nvfp4`); otherwise `nvfp4_gs` keeps it per 64-value block (5.0 bits per weight instead of 4.5). GGUF NVFP4 tensors with an output multiplier `X.scale` (one per tensor or per expert, which llama.cpp multiplies into the matmul output: LFM3 NVFP4, the Nemotron-3.5 Super-VL NVFP4 and Bolt files) become `nvfp4_gs` the same way, at import in Sharplight.Import.Gguf (`GgufNvfp4Scales`); their `X.input_scale` is ignored, as in llama.cpp. ModelOpt's dequantization (fp4 * (e4m3 * scale_2) in f32) is matched bit for bit; compressed-tensors' division by the global scale is matched after its rounding to BF16. Every quantized weight carries the activation scheme its module's config declares (`HfActivationSchemes`, `WeightInfo.Activations`, stored in `.slm` packages): weight-only modules (ModelOpt `W4A16_NVFP4`, compressed-tensors groups without `input_activations`) always run on full-precision activations; W4A4 modules may take CUDA's native FP4 GEMM, which quantizes activations per row (dynamic scales; the static `input_scale` is not used). K % 64 != 0 decodes to BF16.
- MXFP4: compressed-tensors `mxfp4-pack-quantized` (U8 E8M0 `X.weight_scale` per 32 values; also when the `quantization_config` sits in `text_config`, as in Kimi-K3 and K3.1-Pro), DeepSeek's own FP4 experts (DeepSeek-V4, `expert_dtype fp4`: I8 `X.weight` with an F8_E8M0 `X.scale` per 32 values, the FP8 weights next to them with an F8_E8M0 `X.scale` per 128 x 128 block) and AMD Quark (`quant_method quark`, weight spec `fp4` / group 32 / `e8m0`: U8 `X.weight` and `X.weight_scale`; Quark FP8 E4M3 weight specs take the FP8 path), dense or MoE, map to `mxfp4` exactly (OCP MX layout, first value in the low nibble; gpt-oss checkpoints as before). Quark's own library needs a JIT-built extension, so its case is checked against a transcription of its `Pack_fp4.unpack`, which agrees with compressed-tensors' MXFP4 dequantization on the same codes.
- GPTQ (auto-gptq / gptqmodel, `quant_method gptq`): `qweight` I32 [K·b/32, N] as a little-endian bit stream along K (2, 3, 4 and 8 bits; 3-bit codes straddle words), `qzeros` packed along N, f16 `scales` [G, N], `g_idx`. `checkpoint_format gptq` (or absent) stores zero - 1, `gptq_v2` the zero itself. Group sizes 32, 64, 128 and -1 (per channel). Act-order (`desc_act`, a non-trivial `g_idx`): the input columns are sorted so that every group is contiguous, the permutation is kept as `WeightInfo.InputOrder`, and `GraphBuilder.MatMul` gathers the activations into that order (one gather per input and permutation, shared by the projections reading it). MoE experts with different permutations cannot be stacked and fail at load.
- AWQ (AutoAWQ, `quant_method awq`): GEMM packing (`qweight` [K, N/8], interleaved nibble order 0 2 4 6 1 3 5 7) and GEMV packing (`qweight` [N, K/8], sequential; zero and scale widths padded to multiples of 8 groups), 4 bits, asymmetric.
- compressed-tensors integer weights: `pack-quantized` (`weight_packed` I32 along K, codes biased by 2^(b-1), optional `weight_zero_point` packed along N, `weight_g_idx`) and `int-quantized` (I8 `weight`, per-channel or group `weight_scale`); W4A16, W4A16_ASYM, W8A16 and W8A8 (activations not quantized) schemes. Sparse (non-dense `sparsity_config`) checkpoints are rejected.
- Integer targets: `q4z_*` for 2-4 bits, `q8z_*` for 5-8 bits; `*_g128` when the group size and K are multiples of 128, else `*_g32` (the scale repeated per 32-value block of a larger group). Exact because the scales are f16 (BF16 scales are checked to be representable in f16) and the zero points integers: (q - z) * d in f32 equals the libraries' f16 / BF16 results after their rounding. Group sizes that are not a multiple of 32, scales that do not fit f16 and act-order groups that do not sort into equal contiguous runs decode to BF16.
- bitsandbytes (serialized `load_in_4bit` / `load_in_8bit` checkpoints): NF4 with or without double-quantized absmax (U8 codes with `nested_absmax` per 256 blocks, `nested_quant_map`, `nested_offset`) maps to `nf4_b64` with the f32 absmax, bit-exact with `dequantize_4bit` (the code book is read from a device constant buffer like the IQ grids). FP4 (`bnb_4bit_quant_type fp4`) maps to `fp4_b64` (same layout, FP4 code book from a device constant buffer), bit-exact with `dequantize_4bit`. LLM.int8 (I8 `weight` and `SCB`, value = q * SCB / 127) maps to `q8a_g32` (the row absmax `SCB` repeated per 32-value block), bit-exact with `int8_vectorwise_dequant`; its outlier threshold splits activations at inference time into an int8 and an f16 product, and since activations are not quantized here every column takes the precise path. References: bitsandbytes (CPU build; `hf_quant_reference.py`).
- HQQ (`quant_method hqq`, hqq 0.2.8 `HQQLinear` state: `X.W_q`, `X.scale`, `X.zero`, `X.shape`, `X.nbits`, `X.group_size`, `X.axis`, `X.packing`; value = (code - zero) * scale with a float f16 zero point): 1 to 8 bits (`8bit_u8`, `4bit_u8`, `2bit_u8`, `1bit_u8`, `3bit_32` packings), kept quantized as `q4z_*` / `q8z_*` (the block type stores an f16 zero point, so non-integer zeros are exact; 1-4 bits `q4z_*`, 5-8 `q8z_*`). `axis 1` (groups along the row) stays quantized; `axis 0` assigns every column of a row its own group (the group of a value is its flat position modulo N K / group size), which no block type expresses, so it **decodes to BF16 at import**. Scales / zero points that are themselves quantized (`quant_scale` / `quant_zero`) are rejected. Checkpoints are written by hqq itself (transformers 5.23 cannot quantize with HQQ; `mk_tiny_quantized_formats.py`), bit-exact (f32 arithmetic on the stored scale and zero, hqq's `Quantizer.dequantize`; hqq's default f16 compute dtype rounds the same products to f16).
- EETQ (`quant_method eetq`, int8 weight-only: I8 `X.weight` [K, N] preprocessed for the Ampere mixed-type GEMM, F16 `X.weight_scales` [N]): the layout reader (`HfEetqLayouts`) inverts EETQ's weight preprocessing (16-row tile permutation, transpose, 64-column tile interleave, +128 bias, byte swap), verified against EETQ's own C++ preprocessing (`tools/eetq_harness`, built with build.sh against an EETQ checkout, since the package's CUDA kernels do not run on Blackwell) and kept quantized as `q8z_*` with the zero point 128, bit-exact with the w8a16 GEMM's `half(q) * half(scale)`. K and N must be multiples of 64.
- MLX quantization (mlx-lm checkpoints: `quantization {group_size, bits[, mode]}` without a method, per-module overrides): U32 `X.weight` (each row's codes as a little-endian bit stream), per-group `X.scales`. Affine mode (`X.biases`, value = scale * q + bias; embeddings included): 2, 3 and 4-bit weights with groups of a multiple of 32 and f16-exact scales and biases become `q4_1`, 5-bit `q5_1`, both bit-exactly (checked against `mlx.core.dequantize` of the CPU build of MLX, f32, as MLX's quantized matmul accumulates; a BF16 `mx.dequantize` rounds scale * q and the bias add separately and is up to a few BF16 ulps off); 6 and 8 bits (no block type with a per-block offset and 8-bit codes) decode to BF16. The FP modes read bit-exactly: `mxfp4` (E8M0 scale per 32) to `mxfp4`, `nvfp4` (E4M3 scale per 16, no second-level scale) to `nvfp4` (BF16 when K % 64 != 0), `mxfp8` to `f8e4m3_b32` with the power-of-two scale. Other modes are not read.
- Kernels: the f32 matvecs decode through load8 (quant_group.slang); the f16 tensor-core GEMMs (gemm_cm2, the skinny GEMM) take packed-half decoders for `q4z_*` and NVFP4 / `nvfp4_gs` (load16h in matmul.slang; the others go through load8); the integer-dot matvec (`mmvq.slang`, device feature `int_dot`, 8-bit activations) serves `q4z_*`, `q8z_*`, `nvfp4` and `nvfp4_gs` for 1-8 rows (`SHARPLIGHT_MMVQ_BLOCK=0` returns them to the f32 matvec). The GPU has no FP4 cooperative-matrix type (`--devices` lists f16, bf16, fp8 and int8 matrices on Blackwell), so FP4 weights are decoded to f16 for the tensor cores: there is no counterpart to vLLM's CUTLASS W4A4 FP4 GEMM.
- AutoRound (`quant_method auto-round`, `packing_format auto_round:auto_gptq` / `auto_round:auto_awq`; the `auto_gptq` / `auto_awq` exports declare plain GPTQ / AWQ): read through the GPTQ and AWQ GEMM layouts (2/3/4/8-bit GPTQ packing with zero points stored minus one, 4-bit AWQ), checked against AutoRound's own dequantizers (auto-round 0.16.1: `dequantize_gemm`, `qlinear_torch_zp`). ExLlamaV2 / Marlin packings and FP data types are not read.
- PyTorch checkpoints: a directory without `*.safetensors` but with `pytorch_model.bin` or `pytorch_model-XXXXX-of-YYYYY.bin` shards (and `pytorch_model.bin.index.json`) imports like a safetensors checkpoint. The files are read by `Sharplight.Import.PyTorch`, a restricted unpickler: it implements only the opcodes of tensor state dictionaries and resolves only `torch._utils._rebuild_tensor_v2` / `_rebuild_tensor` / `_rebuild_parameter`, `collections.OrderedDict`, `torch.Size`, the `torch.*Storage` classes and `_codecs.encode` (latin1), all as code inside the reader; every other global (`os.system`, `eval`, `torch.load`, ...) and opcode (`INST`, `OBJ`, `NEWOBJ_EX`, ...) is refused with an `UnsafePickleException` and nothing is executed. Both the zip format (stored entries, zip64) and the legacy stream format (up to 2 GB) are read, the storages memory-mapped in place; tensors must be contiguous, dtypes f64/f32/f16/bf16/i64/i32/i16/i8/u8/bool.
- AQLM (`quant_method aqlm`, additive codebook quantization; ISTA-DASLab / BlackSamorez checkpoints): **kept codebook-quantized** (#186): products run as `CodebookMatMul` on the codes, codebooks and scales (CPU `CodebookMatMulOp`, GPU `codebook.slang` for Vulkan and CUDA; any codebook count, size, group sizes, I8 / U8 / I16 / I32 codes), so TinyLlama-1.1B AQLM 1x16 takes 0.71 instead of 2.14 GiB and decodes 1.2x faster than the dense path on CUDA and Vulkan (Blackwell; a RADV iGPU is 5x slower, §243.4; CPU: 2.3x on a Ryzen 7950X, benchmarks §245; prompts 0.6-0.96x the dense path through decoded panels, §243.5). The dense weight is still produced as the fallback (fused row slices, stacks, requantization, `SHARPLIGHT_AQLM_DENSE=1`; packages store only the codebook form (`WCBK` section, #521: TinyLlama 648 MiB instead of 2.44 GiB) and decode it on demand), in the codebook dtype (F16 or BF16): `X.codes` [out groups, in groups, codebooks] (I8 / I16 / I32, masked to the codebook width), `X.codebooks` [codebooks, size, out group size, in group size] and `X.scales` [out groups, 1, 1, 1] become `X.weight` while the weight is read (rows decoded on demand, nothing cached). Bit-identical to aqlm 1.1.7 `_dequantize_weight` (CPU) for F16 codebooks with any number of codebooks, out group sizes above 1, code widths 6 to 16 and for single-codebook BF16; several BF16 codebooks may differ by one ulp on rounding ties (PyTorch's CPU `embedding_bag` rounds BF16 sums half away from zero, the importer to nearest even). Verified on BlackSamorez/TinyLlama-1.1B-Chat AQLM 2-bit 1x16 (greedy "The capital of France is Paris. The capital of Germany is Berlin...") and synthetic 1x8, 2x8, 4x6 (out group 2), 8x8 checkpoints (`tools/mk-tiny-aqlm.py`).
- AWQ `gemv_fast` (AutoAWQ `WQLinear_GEMVFast`, 4 bits): `qweight` I16 [N/4, K] with four output rows interleaved per word and the columns of every 32 permuted for fast dequantization, F16 `scales` and `qzeros` (= -scale * zero), value = scale * code + qzeros: kept as `q4_1` (affine blocks, the f16 pair repeated per 32-value block), bit-exact with the one f16 fma of the kernel. No Python dequantizer exists (CUDA kernel only), so the reference inverts AutoAWQ 0.2.9's `pack_intweight` step by step (checked against the packer on random codes).
- Marlin repacks (GPTQ `checkpoint_format marlin`, AutoAWQ `version marlin` and the original IST-DASLab `X.B` / `X.s` names; symmetric 4 and 8 bits, also act-order): `qweight` in 16 x 16 tiles shuffled by Marlin's tensor-core permutation, scales permuted per 64 (per 32 for one group per column); the importer undoes the repack and keeps `q4z_*` / `q8z_*` with the zero point 2^(bits-1), bit-exact with vLLM 0.33's Marlin GEMM applied to an identity matrix (CUDA; `hf_quant_reference_marlin.py`) for GPTQ-Marlin (`gptq_marlin_repack`) and AutoAWQ's Marlin export. Act-order (`desc_act`, #184): vLLM's `gptq_marlin_repack(qweight, perm = g_idx_sort_indices)` stores the K rows sorted by group, so the scales are those of a plain repack and the repack's row k is input column `g_idx_sort_indices[k]` (`X.perm` is read too); the importer puts the codes back into column order and the weight keeps `q4z_*` / `q8z_*` with its input gathered in sorted order (`WeightInfo.InputOrder`, as for act-order GPTQ). No BF16 fallback is needed because every group is a contiguous run of the sorted columns. `g_idx` may be the checkpoint's (per input column) or vLLM's sorted copy; a non-trivial `g_idx` without sort indices is rejected (the row order is unknown). Bit-exact with vLLM 0.11's act-order Marlin GEMM applied to an identity matrix (vLLM 0.34 dropped `desc_act`; `hf_quant_reference_marlin.py`) on `gptq-marlin-{4,8}bit-g128-actorder` (random `g_idx`), on the CPU and on CUDA.
- AWQ `version exllama` (AutoAWQ's `WQLinear_Exllama`, transformers' `AwqConfig(version="exllama")`, #184): the files hold the GEMM layout (the module registers GEMM-shaped buffers and repacks them in `post_init`), read like `gemm` into `q4z_*`. A checkpoint saved after that repack (`unpack_reorder_pack`: `qweight` [K / 8, N] packed along K, `qzeros` packed along N in order and stored minus one) is recognized by `qweight`'s shape and read too. Bit-exact with the ExLlama kernel applied to an identity matrix (AutoAWQ's `post_init` repack, then vLLM's `gptq_shuffle` + `gptq_gemm(use_exllama)`, the same ExLlama kernel; AutoAWQ's own `exl_ext` has no build for current GPUs; `hf_quant_reference_exllama.py`), which equals AutoAWQ's `dequantize_gemm`, on `awq-exllama` and `awq-exllama-repacked`, on the CPU and on CUDA.
- AMD Quark integer weights (`int4` / `uint4` / `int8` / `uint8`; per-tensor, per-channel and per-group scheme; pack methods `reorder` and `order`): per-group weights are stored transposed [K, N/8] (AWQ GEMM nibble order when `reorder`), scales [K/group, N], zero points packed like the weights. Signed codes are re-based (+8 / +128) into `q4z_*` / `q8z_*`. Quark writes f32 scales, which are rarely f16 values: those weights **decode to BF16 at import** (the block types hold f16 scales); scales that are f16 values (as in the tiny test checkpoints) stay quantized. Float zero points (`zero_point_type float32`) are rejected. Reference: `quark.torch.utils.pack` unpackers (amd-quark 0.13), (q - zero point) * scale in f32.
- AMD Quark MXFP6 (`fp6_e3m2` / `fp6_e2m3` with an E8M0 `weight_scale` per 32, four 6-bit codes in three bytes) and the in-stream MX variant (`dtype mx`: every 32-value block is a signed exponent byte followed by its codes, MXFP4 or MXFP6): MXFP4 maps to `mxfp4` exactly; **MXFP6 has no block type of its own and is stored as `f8e4m3_b32`** (every FP6 value is an E4M3 value, so the values are exact, in 8 bits instead of 6). Reference: Quark's `Pack_fp6` / `Pack_mxfp6` unpackers.
- optimum-quanto (`quant_method quanto`; `QuantizedModelForCausalLM` state dicts `X.weight._data`, `._scale`, `._shift`; optimum-quanto 0.2.7): `qint8` keeps its codes as `q8z_*` (zero point 128; f16 scales), `qint4` / `qint2` (codes packed along the first dimension of the grouped [R, group size] matrix, scale and a float shift per group) as `q4_1` (value = scale * code - shift, bias = -shift), `qfloat8` (E4M3 + scale) through the FP8 path (`f8e4m3_b128`). Packed weights lose their [N, K] shape in the state dict, so it is recovered from N * K and the config's `hidden_size` (output-side projections `o_proj`, `down_proj`, ... are [H, N K / H], the rest [N K / H, H]); a layer that fits neither is rejected. `qfloat8` with E5M2 data is rejected. Activation scales are dropped. Bit-exact against the library's `dequantize()` with scale and shift cast to f32 (quanto computes in the module dtype, f16, which rounds scale * code and the shift subtraction separately).
- torchao (`quant_method torchao`, torchao 0.18 safetensors from transformers: `X._weight_qdata`, `_weight_scale`, `_weight_zero_point`): `Int8WeightOnlyConfig` / `Int8DynamicActivationInt8WeightConfig` (per row or per group) and `Float8WeightOnlyConfig` / `Float8DynamicActivationFloat8WeightConfig`. Int8 weights go through `q8z_*` when the scales are f16 values (those of BF16 models stored as f32 are: the tiny test checkpoints stay quantized) and **decode to BF16 at import** when not. Float8 weights take the FP8 path (`f8e4m3_b128`, exact). `IntxWeightOnlyConfig` / `Int8DynamicActivationIntxWeightConfig` (`IntxUnpackedToInt8Tensor`, int1 ... int8 per row or per group) go through `q4z_*` (up to 4 bits) or `q8z_*`; groups that are no multiple of 32 decode to BF16. `Int4WeightOnlyConfig` in the packing formats `plain` (`Int4Tensor`) and `tile_packed_to_4d` (`Int4TilePackedTo4dTensor`, tinygemm or HQQ qparams) and `Float8DynamicActivationInt4WeightConfig` (`plain`): value = (code - 8) * scale + zero with BF16 scales and zeros. Symmetric weights become `q4z_*`; asymmetric ones `q4_1` with the bias zero - 8 * scale rounded to f16 (#522): exact for tile-packed tinygemm qparams (which torchao computes in BF16), not always for the default `plain` format and HQQ, where q4_1 stays within half an f16 ulp of the bias of the f32 formula (tiny checkpoints: max 6.1e-5, mean 0.75 ... 1.5e-5, against 5.2e-5 for BF16 decoding, at 1/3 of BF16's memory). Weights **decode to BF16 at import** only where a scale is no f16 value or a bias exceeds the f16 range. CPU-packed int4 (`Int4OpaqueTensor` of `Int4WeightOnlyOpaqueTensorConfig`, `PrototypeInt4WeightOnlyConfig` since 0.18; AMD's `*-w4a16-asym-torchao-*`, #523): the same values, U8 [N, K / 2] in the nibble order of `_convert_weight_to_int4pack_for_cpu`, which differs by the CPU and platform of the builder (blocks of 64 rows on AVX-512, 32 on AVX2 and without AVX2, 16 on NEON, and adjacent rows per byte on Windows). Neither the metadata nor the shapes name it, so `HfTorchAoCpuOrder` takes the order in which the groups' mean codes lie closest to their code of 0 (8 - zero / scale), over a sample of all weights; on AMD's Qwen3.5-9B and Phi-4-reasoning-plus (both AVX-512, decoded values within 0.58 steps of the original weights, the BF16 rounding included) that mean squared distance is 0.07 against 0.96 and more in the other orders, and a checkpoint where the best order does not halve the others' is refused. `act_pre_scale` (AWQ) is folded into the weight (BF16). The tensor class, bits and unpadded shape come from the safetensors metadata, also where transformers renamed the tensors while saving (Gemma 3). `FqnToConfig` / `ModuleFqnToConfig` maps and `AWQConfig` are resolved by HfSupport. Not read: NF4 and preshuffled int4 (torchao cannot save either as safetensors), `Int4PlainInt32Tensor` (XPU / NPU), CPU-packed int4 for dynamic int8 activations (da8w4), version 1 configs (other than the CPU-packed ones) and the string `quant_type` names of old torchao releases (their layouts are `AffineQuantizedTensor` pickles). Reference: int8 and float8 (qdata - zero point) * scale in f32 from the tensors torchao holds; intx `dequantize()`; tile-packed int4 torchao's CUDA kernel on the identity matrix, CPU-packed int4 its CPU kernel (AVX-512, AVX2 and default, chosen with `ATEN_CPU_CAPABILITY`; the Windows and NEON orders are from torch's source only; torchao does not save the class as safetensors by itself, the generator adds it to the serializer's list); plain int4 codes * scale + zero in f32 (the import tests allow 2^-13 for the f16-rounded biases, plus one BF16 ulp against the HQQ kernel's BF16 output), checked against the unquantized weights only (it has no `dequantize`, and mslk's CUTLASS kernels do not initialize on sm_120). Built with torch 2.11.0+cu130, mslk 1.1.1+cu130 (the pair must match; torch 2.14 does not load mslk), torchao 0.18.0, transformers 5.24.1; artifacts `models/tiny-llama-torchao-issue-185.tar.gz`, `models/tiny-llama-torchao-cpu-issue-523.tar.gz`.
- FP-Quant (`quant_method fp_quant`, ISTA-DASLab MXFP4 / NVFP4 with a Hadamard rotation per group): **dequantized at import** to dense BF16 with the rotation folded into the weight (`HfFpQuantWeights`). `X.qweight` U8 (E2M1 pairs, low nibble first), `X.scales` (row-major E8M0 per 32 for MXFP4, E4M3 per 16 for NVFP4; QuTLASS blocks them only inside its GEMM) and `X.weight_global_scale` give `dq = e2m1 * scale / weight_global_scale` in the rotated domain; the library rotates activations by `forward_hadamard_matrix` H (`x_rot = x @ H` per group, the orthonormal Sylvester matrix), so `W[o,g,i] = sum_j H[i,j] dq[o,g,j]`. Activations are neither rotated nor FP4-quantized here (the library quantizes them too, which costs it more accuracy than the weights). Checked against the real library (transformers 5.23 + fp_quant 0.3.2 + QuTLASS 0.2.0 built for sm_120, `tools/dequantized-parity.py`): random exact-FP4 activations through QuTLASS's FP4 x FP4 GEMM with the checkpoint's codes and scales agree with the un-rotated activations times the importer's BF16 weight to 0.22 % (NVFP4) / 0.23 % (MXFP4) relative error on every projection of layers 0 and 27, which is the BF16 rounding of the weight. On the fixed parity text (176 tokens) Qwen3-1.7B scores perplexity 26.64 in BF16, the RTN checkpoints 68.1 (NVFP4) / 67.6 (MXFP4) through the library and 57.6 / 44.5 with the dense weights and unquantized activations in PyTorch; Sharplight on Vulkan scores 57.11 / 44.33 (within 1 %), and its greedy continuations match PyTorch's with the same weights. The RTN MXFP4 checkpoint answers "The capital of France is the capital of France ..." in the library too: that is the checkpoint, not the import. The importer matches `tools/fpquant-reference-dense.py` to one BF16 ulp on layers 0 and 27 of both. Not kept FP4 because the per-group rotation needs an activation-side op that the canonical graph does not have.
- HIGGS (`quant_method higgs`, IST-DASLab; Hadamard rotation of `hadamard_size`, then vector quantization of input pairs on a 256-point Gaussian-optimal grid, stored in FLUTE's packed layout): **dequantized at import** to the scales' dtype (`HfHiggsWeights`). `X.weight` I16 [N / 4, K] holds FLUTE's tiles (the tile width `tileP` of `tune_metadata[module].template_id`: 64 when id % 48 < 16, else 32), `X.tables2` the grid, `X.scales` one scale per 256 inputs; the dense weight is the orthonormal Sylvester Hadamard matrix applied to each block of grid value * scale (FLUTE rotates activations with it before its GEMM). Only 4-bit, p = 2 checkpoints (the transformers default) are read; 2 / 3-bit and scalar grids are rejected. FLUTE has no CPU dequantizer and is not built for Blackwell here, so `tools/higgs-reference-dense.py` transcribes FLUTE's packer and inverts it (checked on random codes for both tile widths); on galqiwi/Qwen3-1.7B-HIGGS-4bit the decoded weights reconstruct the original Qwen3-1.7B with 8.8 % relative error (the expected 4-bit p = 2 grid error; a wrong layout gives 140 %, a missing 1/sqrt(n) 2100 %), the importer matches the script to one f16 ulp, and the perplexity of the fixed parity text on Vulkan is within 3 % of PyTorch with the same dense weights (38.15 vs 26.64 for the original BF16 model; greedy "The capital of France is Paris. The capital of Italy is Rome...").
- VPTQ (`quant_method vptq`, Microsoft; per-module settings in `config_for_layers`): **dequantized at import** to the centroids' dtype (`HfVptqWeights`). Vector quantization along the output dimension with a main codebook, optional residual codebook, outlier columns with their own codebook, a column permutation and per-column `weight_scale` / `weight_bias`; packed (`is_indice_packed`: little-endian bit stream of index | residual index << index bits per [codebook, vector row]) or 16-bit indices. Every operation rounds to the module dtype like VPTQ's PyTorch `dequant`, so the result is bit-identical to it (`tools/vptq-reference-dense.py`, a transcription of `vptq.ops.quant_gemm.dequant` since the package's CUDA build is not available here), checked on Tiberiw/TinyLlama-1.1B VPTQ v8-k65536-256 (residual) and v8-k4096-0 (no residual), layers 0 and 21. End to end on Vulkan the v8-k65536-256 model is within 3 % of PyTorch's perplexity with the same weights (19.32 vs 16.53 for the original TinyLlama-1.1B-Chat; greedy "The capital of France is Paris. The capital of Germany is Berlin..."); the 1.5-bit v8-k4096-0 checkpoint is unusable in PyTorch too (perplexity 1062).
- ExLlamaV2 / EXL2 (no `quantization_config`; recognized by `X.q_weight`, `X.q_groups`, `X.q_scale`, `X.q_scale_max`, `X.q_invperm`): **dequantized at import** to F16 (`HfExl2Weights`). K rows sorted into groups of 2, 3, 4, 5, 6 or 8 bits (`q_groups`: bits and first packed row), per column one little-endian bit stream of codes per group, 4-bit group scales `q` (eight per word) with scale = f16((q + 1)^2) * f16(`q_scale_max` / 256), value = f16((code - 2^(bits-1)) * scale), dense input j = stored row `q_invperm[j]`; this is exllamav2's `reconstruct`. Not kept quantized: exllamav2 permutes activations instead of weights, and the bit width varies along K. Bit-identical to exllamav2 0.3.2's `reconstruct` (built from source for sm_120; `tools/exl2-reference-dense.py`, which also checks an independent PyTorch decode against it and undoes exllamav2's load-time reordering of gate / up rows by down_proj's permutation) on turboderp/TinyLlama-1B-exl2 4.0 and 2.5 bpw (2 to 8-bit groups), layers 0 and 21 and lm_head; the 4.0 bpw model on Vulkan is within 3 % of PyTorch's perplexity with the same weights (18.66). Output features are taken from q_weight, so EXL2 tensors whose N was padded to a multiple of 32 are not trimmed.
- SpQR (`quant_method spqr`, spqr_quant `QuantizedLinear` state: `X.dense_weights` I64, `X.row_offsets` I32, `X.col_vals` I32, `X.in_perm` I32; 3 bits with 16 x 16 tiles, the only form the library's kernels take): **dequantized at import** to F16 (`HfSpqrWeights`). Every tile row is one 64-bit word (3-bit first-order scale and zero codes, sixteen 3-bit weight codes, a 10-bit fragment of the tile's f16 second-order statistics, gathered from the tile's 16 words), value = f16(s * f16(q - z)) with s and z decoded the same way from the second-order statistics; the sparse f16 outliers (CSR, or PTCSR with one offset per 16-row tile row) are added in f32 and rounded to f16; stored column j is dense input `in_perm[j]` (two u16 per word, empty = identity). N and K must be multiples of 16. Not kept quantized: there is no SpQR kernel, and outliers plus an activation permutation have no block type. Bit-identical to spqr_quant 0.2.0's own `QuantizedLinear.dequantize()` (its JIT-built extension, sm_120; `tools/spqr-reference-dense.py`, which also checks the permutation convention against the library's CUDA matvec) on elvircrn/Llama-2-7b-SPQR-3Bit-16x16-red_pajama-hf layers 0 and 31 and on synthetic CSR / PTCSR / unpermuted checkpoints packed by the library (`tools/mk-tiny-spqr.py`); end to end on CUDA the 7B model scores perplexity 11.567 on the parity text against 11.564 in PyTorch with the same dense weights (`tools/dequantized-parity.py spqr-dense`), greedy "The capital of France is a city of many faces. (Photo: ..." in both.
- ExLlamaV3 / EXL3 (`quant_method exl3`; `X.trellis` I16 [K/16, N/16, 16 bits], `X.suh` / `X.svh` F16 or the packed sign bitfields `X.su` / `X.sv` of older files, codebook marker `X.mcg` / `X.mul1`): **dequantized at import** to F16 (`HfExl3Weights`, `HfExl3Decoder`). QTIP-style trellis: per 16 x 16 tile one cyclic MSB-first bit stream of 256 K-bit steps (K = 1..8, or 1.5 / 2.5 / 3.5 alternating KA / KA + 1 bits with mul1), each position's value the 16-bit window ending at its step through the procedural codebook (3INST, MCG or MUL1), placed by `tensor_core_perm`; the rotated weight goes back through the 128-point Sylvester Hadamard on both sides, `W = f16(f16(f16(H W') * suh) H) * svh` (exllamav3's `get_weight_tensor`), decoded in independent 128 x 128 tiles on all cores (#412; the FMA chains of 128 terms share their common prefixes): 8 s for kanana-1.5-8b 6.0bpw (16 GB of F16, 1.0-1.2 G values/s on a Ryzen 9 7950X), 146 s before. exllamav3 pads both features of a module, and its bias, to multiples of 128 without recording the real ones; the importer trims them (also of modules left unquantized) to the width the config declares that pads to the stored one, by the module's role (hidden, vocabulary, MLP, heads x head dim / MLA ranks; `HfExl3Padding`). A width nothing declared pads to stays, several candidates are rejected. Over the modules of 94 public EXL3 checkpoints (the shapes in their `quantization_config.json`) the rule trims only padded ones, and the trimmed weights are checked on cuts of DanyDA/Mellum-4b-base 6.0bpw (MLP 8256 stored as 8320; perplexity as PyTorch's) and gpt-oss-120b 2.00bpw (hidden 2880 stored as 2944, padded biases; its per-expert biases are not mapped yet, #419) (`Exl3PaddingTests`). Not kept quantized: no block type holds trellis codes and the activations would need the rotations. The rotated weights are bit-identical to exllamav3 1.6.7's `reconstruct` kernel and the dense ones to its `get_weight_tensor` on an RTX 4090 (float32 products as sequential FMA chains, as the GPU computes them; `Exl3ImportTests`; built from source for sm_89; `tools/exl3-reference-dense.py`, which also checks an independent PyTorch decode against it) on turboderp/Llama-3.2-1B-Instruct-exl3 4.0 and 2.0 bpw (3INST, 6-bit lm_head; layers 0 and 15) and on cuts of turboderp/MiniCPM5-1B-exl3 2.50bpw (MCG) and LFM2.5-8B-A1B-exl3 2.10bpw_mul1 (MUL1, experts) made with `tools/truncate-hf-remote.py`. End to end on CUDA and Vulkan (RTX 4090) the perplexity is within 0.02 % of PyTorch's with the same weights (`tools/dequantized-parity.py exl3-dense`: 25.32 at 4.0 bpw, 43.01 at 2.0 bpw) and the greedy text is the same. Tied-embedding models use the F16 embedding as their head, as transformers does, not the quantized `lm_head`. exllamav3's other layouts (#419, #763): per-expert modules of fused banks (gpt-oss with biases, Gemma 4, Inkling 2) are stacked, wide MLPs `X.slice.i` and DeepSeek-V4's `attn.wo_a` groups (`wo_a.slice.g`, rows) joined; quantized token embeddings (`X.trellis` [rows, G (1 + 16 K)] + `X.signs` [G, 256]: per 256-wide group a tail-biting MUL1 ring with an f16 scale, rotated back by the 256-point Walsh-Hadamard transform and the signs) and hashed n-gram tables (`X[.shard_i].trellis` [rows, 1 + D K / 16] + `head_bias` / `head_offsets`: one ring per row plus its head's bias) are decoded to F16 (`HfExl3Tables`), bit-identical to exllamav3's codec on cuts of Inkling-2-Mini, Qwen3.8-Flash-Next (PLE, 101 shards instead of the release's 128) and Hy4-flash (Engram; its per-stream tensors come joined). turboderp's `sc_*` branches add a speculative drafter to the checkpoint: Inkling 2's DSpark head (vLLM's `mtp.safetensors` form at the top level: `fuse_weight`, `mask_embed`, `norm.weight`, an rnn_hidden `markov_head.*`, draft layers with context key / value projections `k_proj_ctx` / `v_proj_ctx`) and Hy4's `model.dfly_layers.*`; both are skipped when the target imports (#822). Inkling 2's drafter, in either form, opens as `<target>/mtp.safetensors` (#918) and maps to the canonical `dflash` drafter (DSpark with context key / value projections and the rnn_hidden Markov head folded into the target's unembed, as llama.cpp's `--dspark` conversion); on a tiny drafter its weights match llama.cpp b12774's conversion and its proposals llama.cpp's own. Not checked against a checkpoint: half-integer rates, 1, 5, 7 and 8 bits (only against a scalar decode of synthetic modules) and the packed `su` / `sv` signs (implemented from exllamav3's source).
- Not supported: HIGGS other than 4-bit p = 2, torchao NF4 (HfSupport reports them before download).

FP8 Hugging Face checkpoints (the vLLM formats; `HfFp8Weights` in Sharplight.Import.HuggingFace): an `F8_E4M3` `X.weight` with a separate scale is converted while it is read (nothing cached) into a block-scaled type, before the architecture mapping runs, so fused-projection splits, V-head row reorders and expert stacking work on whole rows unchanged (transposes and column permutations that cut blocks decode to BF16 first).
- DeepSeek-V3 / Qwen FP8 (`quantization_config.quant_method = "fp8"`, `weight_block_size [128, 128]`): BF16/F32 `X.weight_scale_inv` [ceil(N/128), ceil(K/128)], a multiplier despite its name.
- ModelOpt (`hf_quant_config.json`, e.g. Nemotron-3-Nano-30B-A3B-FP8) and compressed-tensors: `X.weight_scale` per tensor, per channel or per block (also a multiplier). `X.input_scale` is ignored (activations are not statically quantized), as are KV-cache scales (`k_scale` / `v_scale`) and `kv_cache_quant_algo`: caches use the `--kv-type` setting.
- Target: `f8e4m3_b128` when K and the scale's K granularity are multiples of 128, else `f8e4m3_b32` (the scale repeated in every block it covers, e.g. Nemotron's expert down projections with K = 1856), else BF16. Modules a checkpoint does not quantize are BF16 in the file and pass through. Scale-less `F8_E4M3` / `F8_E5M2` tensors load as `f8e4m3` / `f8e5m2`.
- Kernels: the f32 matvecs decode through half bits (load8_fp8), the f16 tensor-core GEMMs (gemm_cm2, the MoE grouped GEMM) through packed halves (load16h_fp8 / load8h_fp8). Batches of 2-16 rows run on the skinny f16 tensor-core GEMM (`matmul_skinny.slang`, weights read once for all rows, for matrices with at least 1024 output rows; `SHARPLIGHT_SKINNY_GEMM=0` returns them to the multi-row f32 matvec), batches of 17+ rows (`SHARPLIGHT_FP8_GEMM_MIN_ROWS`) of the block-scaled `f8e4m3_b128` / `f8e4m3_b32` matmuls (K % 128 == 0) on the fp8 tensor-core GEMM (`gemm_fp8.slang`, device feature `matrix_fp8`: activations quantized to E4M3 with one f32 scale per 128 values, 16x16x32 f8E4m3 cooperative matrices with f32 accumulation, one scaling per weight block); `SHARPLIGHT_FP8_GEMM=0` or `--disable-features matrix_fp8` return them to the f16 GEMM. This covers every scaled HF FP8 weight (per-tensor and per-channel scales become block scales on import); unscaled `f8e4m3` / `f8e5m2` tensors and the MoE expert GEMMs stay on the f16 GEMMs. Tested: tests/Sharplight.Cpu.Tests/Fp8DequantTests.cs, Vulkan QuantFormatTests, tests/Sharplight.Import.HuggingFace.Tests/Fp8ImportTests.cs, and Families Fp8CheckpointTests (Qwen3.8-27B-FP8 vs Q8_0, Nemotron-3-Nano-30B-A3B-FP8 vs Q4_K_M; `SHARPLIGHT_TEST_LARGE=1`).
- Numerics default (2026-11-23): on CUDA devices with `block_scaled_fp8` (compute capability 12.x), `f8e4m3_b128` matrices that the hand-written FP8 GEMM reads are requantized at load to power-of-two scales per row and 128-value block and their activations get power-of-two scales (the block-scaled MMA, vLLM's default DeepGEMM form): perplexity +0.77 % on Qwen3-8B-FP8 and +0.26 % on Qwen3.8-27B-FP8 against the checkpoints' f32 scales (vLLM's own E8M0 path +0.95 %). Opt out per load with `TaskLoadOptions.BlockScaledFp8 = false` (CLI `--fp8-block-scaled off`, hosting `"blockScaledFp8": false`), for the process with `SHARPLIGHT_FP8_BLOCK_SCALED=0`. Vulkan, Metal, the CPU and CUDA devices without the feature keep the f32 scales (docs/cuda.md, "Block-scaled FP8 by default").

### 2.5 Models that are actually tested

| Test project | Models |
|---|---|
| Sharplight.Families.Tests (HF ids + GGUF text vs transformers/llama.cpp) | gemma-4-E2B-it (HF, BF16, Q8_0), NVIDIA-Nemotron-3-Nano-4B (HF, Q8_0), tiny-random-nemotron-h, NVIDIA-Nemotron-3.5-Bolt-E4B (UD-Q4_K_XL), tiny-random-muse-glimmer, Muse-Glimmer-30B (UD-Q4_K_XL), tiny-random-flint |
| Sharplight.Import.HuggingFace.Tests (HF vs GGUF canonical parity, DecoderParityTests) | Llama-3.2-1B-Instruct, Qwen2.5-0.5B-Instruct (Q8/f16), Qwen3-0.6B, SmolLM2-360M-Instruct, Phi-3.5-mini-instruct, OLMoE-1B-7B-0924-Instruct, gemma-2-2b-it, gemma-3-1b-it, gemma-4-E2B-it, gemma-4-12B-it, Nemotron-3-Nano-4B, Muse-Glimmer-30B, Bonsai-1.7B, Ternary-Bonsai-1.7B/2-2B |
| Qwen35ParityTests, Sharplight.Vision.Tests | Qwen3.5-0.8B (HF + BF16 GGUF + mmproj), Qwen3.8-27B mmproj (BF16) vs llama.cpp |
| Sharplight.Import.Gguf.Tests | metadata/tensor parsing incl. Qwen3.8-27B Q8_0 / Q4_K_M / NVFP4 files, synthetic GGUFs |
| Sharplight.Vulkan.Tests / Cpu.Tests | op-level: SSM (Nemotron-H shapes), MoE, LLM ops, IQ4, Bonsai quant, fusion, submission budget |
| Sharplight.Import.Onnx.Tests | ONNX model zoo |

Waves 0 and 2 (tests/Sharplight.Families.Tests/DecoderFamilyCases.cs): Mistral-7B-Instruct-v0.3, SmolLM3, OLMo 1/2, GLM-4, ERNIE-4.5, Hunyuan, EXAONE 3.5/4, Seed-OSS, InternLM2.5, OpenELM, Granite 3.x dense and MoE, MiniCPM4.1, Mixtral (tiny), Phi-2, StarCoder2, Command-R/Aya, Cohere2, Falcon (tiny), Pythia, GPT-J (tiny), GPT-2, Nemotron-Mini, StableLM 2, Apertus, AFM-4.5B, Gemma 1 (tiny). Not covered by any model test: Mamba/RWKV models. Wave 4 (FamilyGenerationTests): DeepSeek-V2-Lite-Chat and MiniCPM3-4B Q4_K_M, tiny-random deepseek-v3.1 / glm-4.7-flash / minicpm3.

## 3. Building blocks ranked by unlock value

Score = sum over non-supported architectures that need the block of a 1-3 popularity weight (3 = widely deployed in 2025-26, 1 = niche). Importer-only items (`MAP`, `MMPROJ`) are excluded; they are listed in the matrix.

### 3.1 Top 10 (curated from the score table below)

| # | Block | Codes | Unlocks |
|---|---|---|---|
| 1 | MoE inside the hybrid adapter + sigmoid-gated shared expert + qwen3next layouts | MOEHYB, SGATE, QKVZ | qwen3next, qwen35moe, clover_moe; first half of qwen4exp. Qwen3.6-35B-A3B and Qwen3-Coder-Next are the two real test models. Small: reuse DecoderAdapter's router/expert sub-graph. |
| 2 | Aux-loss-free routing (selection bias, sigmoid, renorm) + group-limited top-k | RBIAS, RGRP | glm4moe, ernie4_5-moe, bailingmoe2, dots1, lfm2moe, minimax-m2, hy_v3, exaone-moe, mimo2, afmoe, laguna, beam, kolibri1, smallthinker + every DeepSeek-V3 style model. NemotronH already has the bias. |
| 3 | LayerNorm + parallel residual in the decoder adapter | LN, PAR | phi2, falcon, gptj, gptneox, starcoder(2), olmo, command-r, cohere2(moe), nemotron, stablelm, orion, codeshell, jais2, dbrx, arctic. Ops exist; wiring only. |
| 4 | Multi-head latent attention (latent KV cache, decoupled rope, absorbed decode) | MLA | deepseek2 (V2/V3/R1/Kimi-K2/GLM-4.7-Flash/Moonlight), minicpm3, mistral4, plm, deepseek32, glm-dsa, kimi-linear. The single largest new kernel/cache feature. |
| 5 | Branch/residual scaling and muP multipliers (+ ReLU^2, xIELU, SwiGLU-OAI activations) | RES, ACT | granite, granitemoe, granitehybrid, falcon-h1, minicpm, arcee, jais2, nemotron, apertus, gpt-oss. Elementwise graph only. |
| 6 | Mamba-2 hybrid layer factory (generalise NemotronHAdapter) and pure Mamba-2 | M2H, ADAPTM2 | granitehybrid (Granite 4.0-H), falcon-h1, mamba2, jamba (with M1), plamo2. |
| 7 | Sparse-attention indexer (DSA/QSA) | IDX | qwen4exp, deepseek32, glm-dsa, glm5-next, kimi-k31, minimax-m3, dots3note, mistral-large4, hy_v4. Dense masked fallback first, sparse kernel later. |
| 8 | Hyper-connections | HC | qwen4exp, deepseek4/41, xing4_0, kimi-k3/k31, glm5-next, metis16. Pure graph (norm, low-rank gate, scatter). |
| 9 | Bidirectional encoder adapter with pooling heads | ENC, POOL (+ LN, APOS, ALIBI) | bert, modern-bert, nomic-bert(-moe), neo-bert, jina-bert-v2/v3, eurobert, gemma-embedding(2), t5encoder: embeddings and rerankers, the main RAG workload. |
| 10 | Quantisation kernels: Q2_K/Q3_K, IQ1-IQ3, MXFP4/NVFP4, TQ | (formats) | Every UD-quant of a large model, gpt-oss (MXFP4), BitNet (TQ2_0). Independent of architecture; unblocks the sub-100 GB Qwen3.8-Flash-Next files (IQ1/IQ2/IQ3 based, 66-94 GB). |

Next in line: the Gemma 3n MobileNetV5 vision tower and audio encoder.

### 3.2 Block catalog and score table

| Code | Block | Archs needing it | Score | Effort | Sharplight today |
|---|---|---|---|---|---|
| `LN` | **LayerNorm (mean-centred, bias) in the generic decoder adapter**. Falcon, GPT-NeoX/J, Phi-2, StarCoder(2), OLMo-1, Command-R/Cohere (no bias), Nemotron-4 (1+w), Bloom, MPT, BERT. | 26 | 34 | S | LayerNorm op exists (used by VisionTowerGraph); decoder adapter has RMS only |
| `RBIAS` | **Aux-loss-free routing: selection bias (e_score_correction_bias), sigmoid scores, optional renorm + scale**. top-k chosen on score+bias, weights taken from the unbiased score. Nemotron-H adapter has it; the generic decoder adapter only has softmax/sigmoid without bias. | 18 | 31 | S | **done** in the shared `MoeOptions`/`MoeRouter`/`MoeBlock` (decoder, hybrid, NemotronH, Qwen3.5 and latent_decoder adapters): `moe.router_activation` softmax / sigmoid / softmax_topk / sqrt_softplus, `mlp.router_bias` selection bias, `moe.normalize_weights`, `moe.weights_scale`, `moe.weights_before_experts` |
| `MLA` | **Multi-head latent attention**. q_lora / kv_lora compression, decoupled rope dims, absorbed form with a latent KV cache (llama.cpp caches kv_lora_rank + rope_dim per token) and, for prefill, the expanded MHA form; yarn mscale on the softmax scale. | 15 | 24 | L | **done** (LatentAttention block in `latent_decoder`: latent cache [kv_lora normed latent, roped k_pe], absorbed queries via per-head MatMulId, CachedAttention `v_dims`); prefill also uses the absorbed form (expanded prefill and an MQA-shaped decode kernel still to do) |
| `RGRP` | **Group-limited top-k routing (n_group / topk_group)**. experts split into groups, best groups chosen by (top-2 sum of) scores, then top-k inside them (DeepSeek-V3, Ling, Kimi-K2, GLM-4.5 n_group=1 degenerates). | 11 | 22 | S | **done** in `MoeRouter` (`moe.group_count`, `moe.group_used_count`, `moe.group_score` top2_sum / max); latent_decoder uses it too |
| `IDX` | **Sparse-attention indexer (DSA / QSA / lightning indexer)**. a small per-layer scoring attention (few heads, head_dim 128, q/k norm) picks top-k visible tokens (budget 2048; QSA pools keys in blocks of compress_ratio) and the main attention only attends to them. | 11 | 20 | L | **done** for DSA: `IndexerTopK` + CachedAttention `selection` (deepseek32, glm-dsa, hy_v4), group selection (per-head block selection, minimax-m3; softmax-gated pooled keys with tail, glm5-next); missing: QSA block selection over pooled keys (qwen4exp) |
| `RES` | **muP-style scalings: residual/branch scale, attention multiplier, embedding & logit scale**. Granite (residual_scale, attention_scale, embedding_scale, logits_scaling), MiniCPM (scale_depth/sqrt(L)), Falcon-H1 (mup multipliers), Cohere logit scale, MiniMax. | 10 | 19 | S | embedding_scale, logit_scale, attention.scale exist; residual (branch) scale missing |
| `HC` | **Hyper-connections (multi-stream residual)**. hc_count (4) parallel residual streams [hidden, hc, T]; before each mixer/MoE a grouped RMS norm + low-rank (hc_lowrank 320) gate + sigmoid collapses the streams, results are scattered back with learned inject weights; final head mixer replaces output_norm (DeepSeek-V4 uses Sinkhorn-normalised mixing instead of low-rank). | 9 | 16 | M | **done**: qwen4exp's gated low-rank form in `HyperConnections`; the per-token collapse/expansion form (Hunyuan v4, DeepSeek-V4 mHC with optional Sinkhorn mixing) as the shared block `StreamHyperConnections` (`hyper_connections.*`), used by the latent decoder |
| `POOL` | **Pooling and heads for embedding/rerank models**. mean / CLS / last-token pooling, L2 normalise, classification (rank) head, token-type embeddings. | 11 | 15 | S | missing in the runtime API (Qwen3-Embedding works as a decoder with last-token pooling only if exposed) |
| `ENC` | **Bidirectional encoder graph**. non-causal attention, post-LN BERT blocks / ModernBERT local-global rope / NomicBERT SwiGLU, no KV cache, batch of independent sequences. | 11 | 15 | M | Attention op supports non-causal use (vision tower); no text encoder adapter, no GGUF/HF text-encoder mapping |
| `PAR` | **Parallel residual (attention and MLP read the same normed input)**. x + attn(n(x)) + mlp(n(x)); Falcon, GPT-NeoX/J, Phi-2, Cohere, Command-R, StableLM-12B, Cohere2. | 9 | 12 | S | missing in DecoderAdapter (graph wiring only) |
| `ACT` | **Extra activations**. ReLU^2 ungated MLP (Arcee, Nemotron-4, Jais2, PLM), xIELU (Apertus), clamped SwiGLU-OAI with alpha (gpt-oss, MiniMax-M3, Ricursive), GELU-new variants. | 7 | 12 | S | **done**: ReLU^2, xIELU and the clamped SwiGLU-OAI (`swiglu_oai`, `mlp.swiglu_limit`) |
| `SGATE` | **Sigmoid-gated shared expert**. shared expert output multiplied by sigmoid(h . w_gate) (llama.cpp ffn_gate_inp_shexp, [hidden]). Decoder's shared expert is added ungated. | 5 | 12 | S | missing (one Linear + Sigmoid + Mul) |
| `MROPE` | **M-RoPE / interleaved M-RoPE with sections**. rope.sections over (t,h,w[,e]); Qwen35Adapter has it for its own graph, DecoderAdapter does not. | 6 | 10 | S | **done** in the decoder adapter too (`rope.sections`, `rope.sections_interleaved`; 4 position axes in the multimodal graph, plain RoPE on text-only graphs): qwen3vl, qwen3vlmoe, qwen2vl |
| `MOEHYB` | **MoE FFN inside the hybrid (gated-delta + attention) adapter**. Qwen35Adapter layers use a dense SwiGLU MLP; qwen3next/qwen35moe/qwen4exp replace it by routed experts (softmax top-k, norm-topk, 256-512 experts) plus a shared expert. The router/expert code already exists in DecoderAdapter (MatMulId, TopK, Softmax) and NemotronHAdapter. | 4 | 10 | S | ops exist; factor the MoE sub-graph out of DecoderAdapter and call it from Qwen35Adapter |
| `M2H` | **Mamba-2 inside a generic hybrid layer stack (parallel or interleaved with attention/MoE)**. Granite-4.0-H (interleaved Mamba2 + attention + MoE with shared expert), Falcon-H1 (attention and Mamba2 in parallel in one layer, multipliers), Jamba, PLaMo-2. | 5 | 8 | M | SelectiveScan + CausalConv1d exist and NemotronHAdapter composes them; needs a shared per-layer block factory |
| `KDA` | **Kimi Delta Attention (per-channel-gated delta rule) / lightning variants**. gated delta rule with a per-key-channel decay instead of a per-head scalar (Kimi-Linear, Ling-3/Ring-linear, GLM5-next, Kimi K3). | 5 | 8 | M | **done**: GatedDeltaRule with a [T, H, Dk] decay (CPU, token-serial Vulkan kernel; the chunked tensor-core form stays scalar-gate only), `ChannelDeltaAttention` |
| `TMP` | **Attention temperature tuning and chunked-local attention**. Llama 4 NoPE layers scale q by log(floor((pos+1)/floor_scale)+1)*attn_scale+1; iRoPE chunked attention mask; Mistral-3/4 use the same scale. | 3 | 6 | S | **done**: per-layer query temperature (`attention.temperature_scale/length/offset/layers`) and chunked attention (`attention.chunk_size/chunk_layers`, CachedAttention `chunk` on CPU and Vulkan) |
| `ALIBI` | **ALiBi / additive score bias in cached attention**. Bloom, MPT, Baichuan-13B, Refact, Jais, Jina-BERT-v2; same plumbing serves T5 relative-position buckets. | 5 | 5 | M | **done** as the provider-neutral attribute `alibi_slopes` (float[Hq]) on CachedAttention / Attention (`attention.alibi_max_bias` in the decoder); the CPU provider and the Vulkan attention kernels (scalar, split-K decode, flash; slopes baked in as a specialization) implement it, for causal and bidirectional (symmetric |i - j|) attention |
| `CONV` | **Gated short-conv layer (LFM2/LFM3)**. in_proj -> (B, C, x); y = C * conv_k3(B * x); out_proj; interleaved with GQA layers and (lfm2moe) MoE. | 3 | 5 | S | CausalConv1d exists; needs adapter + state plumbing |
| `YARNM` | **YaRN attention factor on MLA softmax scale**. mscale^2 folded into the MLA scale (rope.attention_scale exists for non-MLA). | 2 | 5 | S | **done** with MLA (`attention.scale` of latent_decoder) |
| `DSTACK` | **DeepStack vision injection**. Qwen3-VL adds vision-tower intermediate features to the hidden state of the first N decoder layers. ClipGgufMapping throws NotSupported for is_deepstack_layers today. | 2 | 5 | M | **done**: `vision.deepstack_layers` taps in VisionTowerGraph (merged, normed, projected, appended to the embedding row), added after decoder layer k in the multimodal graph |
| `NGRAM` | **PLE n-gram hash embeddings**. Qwen4Exp has one such layer (HF `ple_layer_ids` [2], GGUF `ple.layers` [1]): the last 3 token ids are hashed per head (16 heads = (ngram_size-1) x heads_per_ngram 8, each with its own multiplier, row offset and ~20M-row slice) into one flat [160, ~320M] table (38 GB in Q5_1), then a short causal conv (k=4) over the 4 hyper-connection streams and key/value projections add the result into the stream. Gather + CausalConv1d exist; the 64-bit hash must run host-side (row ids as an int input) or as an int64 op. | 2 | 5 | M | missing: int hash/row-id computation + conv-history state per sequence; the table must be memory-mapped, not materialised |
| `WKV7` | **RWKV-7 time-mix (generalised delta rule)**. token-shift lerps, LoRA-parametrised decay/in-context-lr/gate, WKV7 recurrence, LN, channel-mix ReLU^2. | 2 | 5 | L | missing: Wkv7 op + RWKV adapter |
| `DIFF` | **Masked-diffusion decoding loop**. bidirectional transformer + iterative unmasking sampler (Dream, LLaDA, RND1). | 4 | 4 | L | done: `denoise` graph (bidirectional, logits for every row), `DiffusionGenerator` (timestep / block schedules; confidence, margin, entropy unmasking), `DiffusionGenerationBackend` in Sharplight.Extensions.AI |
| `APOS` | **Learned absolute position embeddings**. GPT-2, StarCoder, BERT family: token + position (+ token-type) embedding sum. | 3 | 4 | S | Gather + Add exist; adapter lacks it |
| `M1` | **Mamba-1 selective scan**. per-channel A [d_inner, d_state], dt_rank low-rank dt projection, x_proj; conv k=4; Mamba, Falcon-Mamba, Jamba, Codestral-Mamba. | 3 | 4 | M | missing: SelectiveScan1 op (CPU + Slang) and its chunked prefill path |
| `SPECDEC` | **Speculative-decoding drafters (EAGLE3, DFlash, MTP assistants)**. draft graphs that consume target hidden states. | 3 | 3 | L | partial: MTP for the qwen3_5 family (incl. the hyper-connected head of Qwen3.8-Flash-Next / `qwen4exp`, `MtpDraftHead.BuildHyperConnected`, HF, GGUF and the `mtp-*.gguf` sidecar) and NextN heads of DeepSeek-V3 (`latent_decoder`) / GLM-4.5 / Qwen3-Next / MiMo-7B (`mimo`, HF: Qwen2 layers + `model.mtp_layers.0`, drafts equal a transformers-module reference on a tiny model) (`decoder`, uniform layers) from HF and GGUF (`MtpDraftHead` + `MtpSpeculator`, rollback of recurrent state, shared embedding / LM head, device-side verification); verified on tiny random checkpoints only (no real DeepSeek / GLM checkpoint was run); EAGLE3 drafters as the `draft` auxiliary source (`Eagle3DraftHead`, target layer taps, draft vocabulary map), tiny Llama target and drafter, HF and GGUF; DFlash drafters missing |
| `RELPOS` | **Relative-position bias buckets**. T5 style learned bucketed bias added to scores. | 2 | 3 | M | **done**: `position_bias` / `position_bias_range` attention attributes on CPU and Vulkan (`RelativePositionBias`) |
| `WKV6` | **RWKV-6 time-mix**. data-dependent decay with LoRA, WKV6 recurrence, token shift, group norm. | 2 | 3 | M | missing: Wkv6 op (WKV7 kernel can share structure) |
| `LOOP` | **Weight-shared layer loops**. Nanbeige (num_loops), HRM-Text (H/L cycles): the same layer repeated with distinct KV slots. | 2 | 3 | S | graph feature: reuse weights, separate cache keys |
| `QKVZ` | **qwen3next fused projection layouts**. qwen3next stores in_proj_qkvz / in_proj_ba with head-interleaved layout (llama.cpp ssm_in + ssm_beta_alpha, and a per-layer split rule in the loader); Qwen3.5 uses separate qkv/z/b/a. | 1 | 3 | S | mapping + lazy row permutation in Gguf/HF importers |
| `MXFP4` | **MXFP4 / NVFP4 weight formats**. gpt-oss ships MXFP4 experts; many 2026 checkpoints ship NVFP4. CPU and Slang decoders, matvec, GEMM and MatMulId exist and are tested against ggml (quantisation track Q); gpt-oss still needs expert bias and SwiGLU-OAI from the decoder track. | 1 | 3 | M | **done** (kernels; gpt-oss GGUF and HF MXFP4 `*_blocks`/`*_scales` experts import) |
| `EBIAS` | **Per-expert biases in MatMulId**. gpt-oss experts have gate/up/down biases. | 1 | 3 | S | **done** (`experts.{gate,up,gate_up,down}.bias` gathered per selected expert) |
| `LIN` | **Lightning / linear attention with fixed decay**. MiniMax-01/M3 lightning attention: block-wise kv state with exponential decay, softmax layer every 8th. | 2 | 2 | M | **done**: GatedDeltaRule `rule=additive` with [H] gates, `LightningAttention` (minimax-01; minimax-m3 still needs `IDX`) |
| `MOELATENT` | **MoE in a latent space (down/up projection around the experts)**. Nemotron-H MoE latent (supported), Muse-Spark, Maion-Coder. | 2 | 2 | S | exists in NemotronHAdapter |
| `ALTUP` | **Gemma 3n AltUp (4 parallel streams with predict/correct)**. plus LAuReL low-rank residual and activation sparsity; PLE and KV sharing already exist. | 1 | 2 | M | **done** (`AltUp` block over streams [T, S·H], graph code over standard ops; activation sparsity in the dense MLP): gemma3n |
| `LAUREL` | **Gemma 3n LAuReL**. low-rank learned residual. | 1 | 2 | S | **done** (sequential layer, `laurel.*` weights): gemma3n |
| `XATTN` | **Cross-attention encoder-decoder (T5)**. encoder runs once, decoder cross-attends to cached encoder K/V; relative-position bias buckets; no RoPE. | 1 | 2 | L | **done**: `encoder_decoder` adapter (T5, BART, mBART), encoder pass in InferenceSession, Vulkan cross-attention kernels |
| `ADAPTM2` | **Pure Mamba-2 model adapter**. mamba2-130m...: all layers SSM; a degenerate case of NemotronHAdapter once its mapping accepts `mamba2`. | 1 | 2 | S | adapter exists in effect; mapping + hparam names missing |
| `TQ` | **Ternary TQ1_0/TQ2_0/I2_S formats**. BitNet b1.58 official GGUFs. | 1 | 2 | M | **done** for TQ2_0 (bitnet-b1.58-2B-4T runs on CPU and Vulkan) and I2_S (`q2s_g128`, bit-exact with the reference decoder `tools/gguf_i2s_reference.py`) |
| `SUBNORM` | **BitNet sub-layer norms**. extra RMS norms before attn-out and ffn-down projections. | 1 | 2 | S | **done** (`attention.sub_norm.weight`, `mlp.sub_norm.weight`) |
| `LAYERVAR` | **Per-layer structural variation (skip attention / FFN, NAS)**. Deci / Nemotron-51B layers without attention or with linear replacement. | 1 | 1 | S | partly (per-layer arrays exist for heads/kv) |
| `SPARSEMIXER` | **Phi-3.5-MoE sparsemixer routing**. 2-step masked top-2 with jitter thresholds. | 1 | 1 | S | missing |
| `GROVE` | **GroveMoE adjugate/chunk experts**. small shared 'adjugate' experts per expert group. | 1 | 1 | M | missing |
| `VEXPERT` | **CogVLM visual-expert weights**. separate qkv/ffn for image tokens. | 1 | 1 | M | missing |
| `MOVA` | **MoVA value experts**. V = sum_k w_k silu(W_k x) routed per token. | 1 | 1 | M | missing |

Effort: S = adapter/graph wiring (days), M = new op or runtime plumbing (about a week), L = new kernel family or model topology (weeks).

Importer-only codes used in the matrix: `MAP` = GGUF arch/hparam/tensor mapping and HF model_type mapping only; `MAPMOE` = expert tensors under an existing arch name (Mixtral); `MMPROJ` = needs a projector/tower mapping (section 7).

## 4. Architecture matrix

Columns: llama.cpp arch id | representative models | llama.cpp building blocks (from src/models/<arch>.cpp and hparams loading) | status | what Sharplight lacks (block codes, section 3.2) | HF `model_type` | test assets downloaded (section 8).

Trait abbreviations: GQA/MQA/MHA, MLA (latent attention), SWA (sliding window), NoPE (layers without rope), QKN (QK norm), pRoPE (partial rope), MRoPE, Agate (attention output gate), RMS/LN (norm type), postN (sandwich norms), SwiGLU/GeGLU/ReLU2, MoE[...] (routing: sm = softmax, sg = sigmoid, bias, grp = group-limited, shared), M1/M2 (Mamba 1/2), GDN, KDA, WKV6/7, conv (short conv), par (parallel residual), lscale/rscale/escale (logit/residual/embedding scale), PLE, MTP, HC, IDX.

### Llama-like

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `llama` | Llama 1-3.x, Mistral 7B, Mixtral (experts under this arch), SmolLM2, Yi, Falcon3 | GQA, RMS, SwiGLU, rope; Mixtral: MoE softmax top-2 | **supported** | - | llama, mistral, mixtral | hf/tiny-random-MixtralForCausalLM |
| `llama4` | Llama 4 Scout/Maverick | GQA, RMS, chunked-local attn + NoPE layers, qk-l2norm, MoE sigmoid + shared, attn temperature | **supported** | - (vision tower not imported) | llama4_text | hf/tiny-random-llama-4 (incl. a 160-token prompt across the 128-token chunk) |
| `deci` | Llama-3.x-Nemotron-51B (NAS) | per-layer GQA/skip-attn/ffn-mult, RMS | **supported** (per-layer heads / kv heads / ffn widths, linear-replacement and attention-free layers; a layer without MLP keeps its attention residual as in HF, llama.cpp drops it) | - | deci | gguf/tiny-random-deci-f32 (tiny GGUF vs llama.cpp b11177 greedy ids) |
| `mistral3` | Ministral-3, Mistral-Small-3.x (+pixtral mmproj) | GQA, RMS, SwiGLU, yarn, llama4-style attn temperature | **supported** | `MMPROJ` (Pixtral) | mistral3 / ministral3 | gguf/Ministral-3-3B-Instruct-2512 (+mmproj), hf/tiny-random-mistral-3, hf/tiny-random-ministral3 |
| `llama-embed` | Llama embedding models (pooled) | llama graph + pooling head | **supported** (causal unless the file declares `attention.causal` = false, as in llama.cpp) | - | - | gguf/tiny-random-llama-embed-f32 (bidirectional, vs llama-server /embedding; tests/Sharplight.Families.Tests/EmbeddingFamilyTests.cs) |

### Qwen

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `qwen` | Qwen (v1) | MHA, RMS, SwiGLU, fused qkv | **supported (GGUF, tiny random vs llama.cpp)**| -| qwen | gguf/tiny-random-qwen1-f32 |
| `qwen2` | Qwen2/2.5, DeepSeek-R1-Distill-Qwen | GQA, qkv bias, RMS, SwiGLU | **supported** | - | qwen2 | - |
| `qwen2moe` | Qwen1.5-MoE, Qwen2-57B-A14B | MoE softmax + sigmoid-gated shared expert | **supported** | - | qwen2_moe | hf/tiny-random-qwen2-moe, gguf/tiny-random-qwen2-moe-f32.gguf |
| `qwen2vl` | Qwen2-VL / Qwen2.5-VL | GQA, M-RoPE, qkv bias; 2-D rotary ViT towers (Qwen2.5: windowed attention, RMS norms, gated SiLU MLP) | **supported** (text and images: sectioned non-interleaved M-RoPE in the decoder; towers from HF `visual.*` and from mmproj `qwen2vl_merger` / `qwen2.5vl_merger` (separate q/k/v, legacy files with swapped MLP names, `n_wa_pattern` windows). Tiny models vs transformers (embeddings, prompt logits, greedy ids) and their mmproj towers vs llama.cpp b11177 (`llama-mtmd-debug`, 1e-4); HF Qwen2-VL-2B (32 greedy ids) and Qwen2.5-VL-3B (prompt logits, 16 greedy ids; at the 17th, transformers' cached generate and its own full forward disagree) with an image vs transformers on CPU and Vulkan; GGUF Q4_K_M + f16 mmproj of both describe the test image. Deviation: the real f16 mmproj towers sit ~0.05 from llama.cpp, which rounds their large activations to f16 and moves by ~0.01 between its own flash-attention settings) | - | qwen2_vl, qwen2_5_vl | hf/tiny-random-qwen2-vl-wide, hf/tiny-random-qwen2-5-vl-wide, gguf/tiny-random-qwen2-vl-wide-f32, gguf/tiny-random-qwen2-5-vl-wide-f32 (+ mmproj), hf/Qwen2-VL-2B-Instruct, hf/Qwen2.5-VL-3B-Instruct, gguf/Qwen2-VL-2B-Instruct (+mmproj), gguf/Qwen2.5-VL-3B-Instruct (+mmproj) |
| `qwen3` | Qwen3 dense, Qwen3-Embedding/Reranker | GQA, QK-norm, RMS, SwiGLU | **supported** | - | qwen3, llava_onevision2 (Mage-VL text decoder; the OneVision tower is not imported) | - |
| `qwen3moe` | Qwen3-30B-A3B, 235B-A22B | QK-norm, MoE softmax norm-topk (no shared) | **supported** | - | qwen3_moe | - |
| `qwen3vl` | Qwen3-VL dense | qwen3 + M-RoPE (interleaved) + DeepStack injection | **supported** (text and images: DeepStack tower vs llama.cpp b11177 (`llama-mtmd-debug`, worst corner 2.7e-3), GGUF + mmproj describes the test image on CPU and Vulkan, HF Qwen3-VL-2B-Instruct with an image vs transformers: prompt logits within 0.007 and 32 greedy ids, CPU and Vulkan. Q4_K_M continuation differs from llama-mtmd-cli at step 24 where the top-2 margin is 0.28) | - | qwen3_vl | gguf/Qwen3-VL-2B-Instruct (+mmproj), hf/Qwen3-VL-2B-Instruct |
| `qwen3vlmoe` | Qwen3-VL-MoE | qwen3moe + M-RoPE + DeepStack | **supported** (HF: fused experts in either order, router, tower with DeepStack through the shared Qwen3-VL path; tiny model vs transformers greedy ids on CPU and Vulkan; GGUF through the qwen3vl mapping with `expert_count`; no real checkpoint under 4 GB) | - | qwen3_vl_moe | hf/tiny-random-qwen3-vl-moe-wide |
| `sensenova_u1` | SenseNova-U1 | qwen3 + temporal-only M-RoPE (image gen) | **supported** (text; image generation and image input out of scope) | - | neo_chat | hf/tiny-random-sensenova-u1 (numpy reference of the llama.cpp graph), gguf/tiny-random-sensenova-u1-f32 |

### Qwen hybrid

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `qwen3next` | Qwen3-Next-80B-A3B, Qwen3-Coder-Next | GDN (3/4 layers) + gated attention (1/4, partial rope 0.25, QK-norm), MoE softmax norm-topk + sigmoid-gated shared expert, conv k=4, MTP | **supported** (MTP not used) | - | qwen3_next | gguf/Qwen3-Coder-Next, hf/Qwen3-Coder-Next (config+tokenizer), hf/tiny-random-qwen3-next-moe |
| `qwen35` | Qwen3.5/3.6/3.8 dense (0.8B...27B) | GDN + gated attention, M-RoPE partial, dense SwiGLU, MTP, vision tower | **supported** | - | qwen3_5 (text) | gguf/Qwen3.5-0.8B (existing), hf/Qwen3.5-0.8B (existing) |
| `qwen35moe` | Qwen3.5-35B-A3B/122B/397B, Qwen3.6-35B-A3B | qwen35 + MoE softmax (256 experts, top-8) + sigmoid-gated shared expert | **supported** | - | qwen3_5_moe | gguf/Qwen3.6-35B-A3B (+mmproj), hf/Qwen3.6-35B-A3B (config+tokenizer), hf/tiny-random-qwen3.5-moe, hf/tiny-random-qwen3.6-moe, hf/tiny-random-qwen3.8-moe, gguf/Qwen3.5-122B-A10B (UD-IQ2_XXS), hf/Qwen3.5-122B-A10B-trunc-{FP8,GPTQ-Int4,NVFP4} (layers 0-3, experts 0-31) |
| `qwen4exp` | Qwen3.8-Flash-Next (hf: qwen4_exp, ~200B total params) | GDN + gated attention, MoE 512 experts top-10 + shared, hyper-connections (4 streams, low-rank), QSA sparse-attention indexer (top-k 2048, pooled keys), PLE n-gram hash embeddings (layer 2), M-RoPE, MTP | **supported** (HC, NGRAM, QSA block selection in the sparse regime; MTP head as draft head: HF, GGUF and the `mtp-*.gguf` sidecar, drafts equal a transformers-module reference on the tiny model, acceptance 0.78 / 0.71 / 0.58 at k = 1 / 2 / 3 on the real model) | - | qwen4_exp | gguf/Qwen3.8-Flash-Next-UD-Q4_K_XL (+mmproj), hf/Qwen3.8-Flash-Next (config+tokenizer), hf/tiny-random-qwen3.8-flash-next, hf/tiny-random-qwen3.8-flash-next-sparse (+ f32 GGUF) |
| `clover_moe` | clover-moe (qwen3-next-like) | GDN + attention + MoE shared | **supported** (GGUF through the qwen3_5 adapter: the tiny Qwen3.5-MoE checkpoint retargeted to clover_moe vs llama.cpp 8ca5a80 greedy ids on CPU and Vulkan, b11177 predates it; per-layer `attention.recurrent_layers` must be periodic; HF `clover_moe` (round 11): the remote code's causal commit pass, the block-diffusion preview tensors left out, tiny checkpoint vs the remote code and its llama.cpp GGUF vs llama.cpp 8ca5a80; not run on a real model) | - | clover_moe | gguf/tiny-random-clover-moe-f32, hf/tiny-random-clover-moe |

### Gemma

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `gemma` | Gemma 1 | MQA/MHA, RMS(1+w), GeGLU, escale | **supported**| -| gemma, paligemma (with its SigLIP tower and the bidirectional image + prompt prefix, section 7) | - |
| `gemma2` | Gemma 2 | GQA, SWA alt, attn+final softcap, sandwich norms, GeGLU | **supported** | - | gemma2, paligemma (PaliGemma 2, as for gemma) | - |
| `gemma3` | Gemma 3 (+ SigLIP mmproj) | GQA, QK-norm, SWA 5:1 local rope base, sandwich norms | **supported** | - | gemma3_text | hf/tiny-random-gemma-3 |
| `gemma3n` | Gemma 3n E2B/E4B | AltUp, LAuReL, PLE, KV sharing, sparse FFN activation | **supported** (language model on the Gemma 4 path plus the shared `AltUp` block (4 streams, predict / correct, expand / collapse), LAuReL and Gaussian activation sparsity (relu(g − mean − std·Φ⁻¹(s))); HF gemma3n / gemma3n_text and GGUF. Tiny float32 model vs transformers (prompt logits, 24 greedy ids) and its converted GGUF vs the same ids; gemma-3n-E2B-it Q4_K_M vs llama.cpp b11177 greedy ids; CPU and Vulkan. llama.cpp fixes the per-layer input width at 256 and the LAuReL rank at 64, so it cannot load small tiny models. The MobileNetV5 vision and the audio towers are not imported) | `MMPROJ` (mobilenetv5, gemma3n audio) | gemma3n, gemma3n_text | gguf/gemma-3n-E2B-it, hf/tiny-random-gemma-3n-wide, gguf/tiny-random-gemma-3n-wide-f32 |
| `gemma4` | Gemma 4 (E2B/E4B/12B/26B-A4B MoE) | PLE, KV sharing, per-layer head dims, NoPE globals, k=v, MoE next to a dense MLP | **supported** (the 26B-A4B MoE layers run a dense MLP and routed experts side by side on the decoder (`mlp.routed_in_norm` / `dense_out_norm` / `routed_out_norm`), the router on its own weight-less norm times `mlp.router.input_scale`, softmax top-k renormalized and times the per-expert `mlp.experts.output_scale`; HF `enable_moe_block` and GGUF. Tiny float32 MoE model vs transformers (prompt logits, 24 greedy ids) and its converted GGUF vs llama.cpp b11177 (the same ids); gemma-4-26B-A4B-it UD-Q4_K_XL vs llama.cpp b11177 greedy text; CPU and Vulkan) | - | gemma4 | gguf/gemma-4-26B-A4B-it, hf/tiny-random-gemma4-moe, gguf/tiny-random-gemma4-moe-f32 |
| `gemma4-assistant` | Gemma 4 MTP assistants | drafter (centroid head, KV from target) | **supported** (draft head of a Gemma 4 target) | - | gemma4_assistant, gemma4_unified_assistant | hf/tiny-random-gemma4-assistant(-target), gguf/tiny-random-gemma4-assistant(-target)-f32 (drafts vs transformers) |
| `gemma-embedding` | EmbeddingGemma | bidirectional gemma3 + pooling | **supported** (bidirectional decoder layers, symmetric window, Dense projections after pooling; embeddinggemma-300m is gated and was not run) | - | gemma3_text (`use_bidirectional_attention`, sentence-transformers Dense modules) | hf/tiny-random-embeddinggemma (vs transformers), gguf/tiny-random-gemma-embedding-f32 (vs llama.cpp) |
| `gemma-embedding2` | EmbeddingGemma 2 | bidirectional gemma + PLE + pooling | **supported** (HF: bidirectional decoder layers with a symmetric window on the sliding layers, per-layer head sizes and key/value head counts (`per_layer_config`), unscaled attention with q/k/v norms, per-layer embeddings from a projection of the token embeddings alone, `layer_scalar`, the embedding projection after mean pooling; tiny model vs transformers on CPU and Vulkan. No llama.cpp release converts it, so no GGUF mapping; the vision and audio towers are not imported) | - | embedding_gemma2, embedding_gemma2_text | hf/tiny-random-embeddinggemma2 |

### Phi

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `phi2` | Phi-1/1.5/2 | LN, parallel residual, partial rope, biased GELU MLP | **supported**| -| phi | gguf/phi-2, hf/tiny-random-PhiForCausalLM |
| `phi3` | Phi-3/3.5/4-mini (longrope), Phi-4 | fused qkv/gate-up, RMS, SwiGLU, longrope, SWA opt | **supported** | - | phi3 | gguf/Phi-4-mini-instruct, hf/tiny-random-phi3 |
| `phimoe` | Phi-3.5-MoE | LN, MoE with sparsemixer routing, longrope | **supported** (HF and GGUF: layer norms + sparsemixer routing vs transformers on CPU and Vulkan. Deviation: llama.cpp runs phimoe through its phi3 graph with RMS norms + bias and softmax top-2 routing, so its greedy ids differ from transformers and Sharplight; the GGUF mapping follows the model. llama.cpp's converter only takes the checkpoint renamed to `PhiMoEForCausalLM` with `original_max_position_embeddings`, see `tools/convert_phimoe_gguf.py`) | - | phimoe | hf/tiny-random-phimoe, gguf/tiny-random-phimoe-f32 (vs transformers) |

### Meta

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `muse-glimmer` | Muse Glimmer 30B | sandwich norms, sigmoid attn gate, SWA + NoPE, softcap | **supported** | - | muse_glimmer | - |
| `muse-spark` | Muse Spark | gated attn, norm-preserving residual, MoE in latent space | **supported** (GGUF, tiny random vs llama.cpp 8ca5a80 greedy ids on CPU and Vulkan, b11177 predates it; the 816B checkpoint was not run) | - | - | gguf/tiny-random-muse-spark-f32 |

### NVIDIA

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `nemotron` | Nemotron-4 / Minitron / Nemotron-Mini | LN(1+w), ReLU2 ungated MLP, partial rope | **supported**| -| nemotron | gguf/Nemotron-Mini-4B-Instruct |
| `nemotron_h` | Nemotron-H, Nemotron-3-Nano, Nemotron 3.5 Super-VL / Bolt (text) | Mamba2 + attention + MLP hybrid, ReLU2 | **supported** (HF `nemotron_h_omni`, round 11: the language model below `language_model.`, Bolt's Puzzle `block_configs` with per-layer expert and selection counts; the released Super-VL / Bolt checkpoints are modelopt-quantized, which is not read yet) | - | nemotron_h, nemotron_h_puzzle, nemotron_h_omni | hf/tiny-random-nemotron-h-omni(-puzzle) |
| `nemotron_h_moe` | Nemotron-3-Nano-30B-A3B | Mamba2 + attn + MoE sigmoid bias shared latent | **supported** | - | - | - |

### Cohere

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `command-r` | Command-R, Command-R+, Aya-23, Aya-Expanse | LN(no bias), parallel residual, logit scale, QK-norm (R+) | **supported**| -| cohere | gguf/aya-expanse-8b, hf/tiny-CohereForCausalLM |
| `cohere2` | Command-R7B, Command-A | LN, parallel residual, SWA 3:1 + NoPE, logit scale | **supported**| -| cohere2 | gguf/c4ai-command-r7b-12-2024, hf/tiny-Cohere2ForCausalLM |

### OLMo

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `olmo` | OLMo 1/1-0724 | non-parametric LN, SwiGLU, clip_qkv | **supported**| -| olmo | hf/tiny-random-OlmoForCausalLM |
| `olmo2` | OLMo-2, OLMo-3 (SWA) | post-norm only, full-width QK-norm, SWA (OLMo3) | **supported**| -| olmo2, olmo3 | gguf/OLMo-2-0425-1B-Instruct, hf/OLMo-2-0425-1B-Instruct, hf/tiny-random-Olmo2ForCausalLM |
| `olmoe` | OLMoE-1B-7B | QK-norm full-width, MoE softmax top-8 | **supported** | - | olmoe | - |

### Granite

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `granite` | Granite 3.x dense, 4.0 dense | GQA, mup scalings (embed/residual/attn/logit) | **supported**| -| granite | gguf/granite-3.3-2b-instruct, hf/tiny-random-granite |
| `granitemoe` | Granite 3.x MoE (1B-A400M, 3B-A800M) | granite + fused-expert MoE softmax | **supported**| -| granitemoe | gguf/granite-3.1-1b-a400m-instruct, hf/granite-3.1-1b-a400m-instruct, hf/tiny-random-granite-moe |
| `graniteswitch` | granite-switch | granite + MTP/switch heads | **supported** | - | granite_switch | hf/tiny-random-granite-switch, gguf/tiny-random-granite-switch-f32 (numpy reference of the llama.cpp graph, llama.cpp 8ca5a80) |
| `granite_swa` | granite SWA | granite + SWA + sinks | **supported** | - | granite_swa, granitemoe_swa, granitemoeshared | hf/tiny-random-granite-swa, hf/tiny-random-granitemoe-swa, gguf/tiny-random-granitemoe-swa-f32.gguf |

### GLM

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `chatglm` | ChatGLM3, GLM-4-9B-chat | MQA-ish GQA, partial interleaved rope, fused qkv | **supported (GGUF, tiny random vs llama.cpp)**| -| chatglm | gguf/tiny-random-chatglm-f32 |
| `glm4` | GLM-4-0414 (9B/32B), GLM-Z1, GLM-4.1V | GQA, sandwich norms, partial rope, fused gate-up; GLM-4.1V: M-RoPE + vision tower | **supported** (GLM-4.1V: HF glm4v with its tower, GGUF glm4 with `rope.dimension_sections` (q/k in neox order) plus a glm4v mmproj; tiny model vs transformers (text: greedy ids and prompt logits; image prompt: embeddings, logits, greedy ids; CPU and Vulkan) and vs llama.cpp b11177 (text ids, mmproj tower outputs to ~1e-3, llama.cpp's f16 attention); no real checkpoint under ~4 GB) | - | glm4, glm4v | gguf/GLM-4-9B-0414, hf/tiny-random-glm-4, hf/tiny-random-glm4v, gguf/tiny-random-glm4v-f32 (+mmproj) |
| `glm4moe` | GLM-4.5/4.6/4.7, GLM-4.5-Air | QK-norm, partial rope, MoE sigmoid + bias + groups + shared, dense lead, MTP | **supported** | - (MTP layers dropped) | glm4_moe | hf/tiny-random-glm-4-moe |
| `glm-dsa` | GLM-5 / GLM-5.2 / GLM-5.3 (DSA models) | MLA + DSA indexer, MoE | **supported** (dense and sparse regime; deviation: llama.cpp b11177's glm-dsa graph leaves the transformers ids on the tiny random weights, the tiny GGUFs are checked against transformers; real GLM-5.2 UD-Q2_K_XL, 254 GB, with experts on disk: its first 6 layers within KL 1.6e-4 of transformers in float32 (llama.cpp 9.6e-4), the full model's greedy text identical to llama.cpp b11177 for 9 tokens up to a three-way near tie, same top token at the later checked position; benchmarks section 87) | - | glm_moe_dsa | hf/tiny-random-glm-moe-dsa(-sparse), gguf/tiny-random-glm-moe-dsa(-sparse)-f32.gguf |
| `glm5-next` | GLM-5.3-Flash | MLA + indexer + HC + linear-attn layers | **supported** (latent decoder: Kimi delta attention with the bounded gate, latent attention without rotary dimensions, the k-pool indexer (softmax-gated pooled keys plus the current tail) with a shared indexer selection, SwiGLU clamped in every MLP, DeepSeek-V4 hyper-connections averaged before the output norm; HF and GGUF, tiny models (dense and sparse regime) vs transformers and llama.cpp 8ca5a80 on CPU and Vulkan; MTP layers and the vision tower not used) | - | glm5_next, glm5_next_text | hf/tiny-random-glm5-next, hf/tiny-random-glm5-next-sparse, gguf/tiny-random-glm5-next{,-sparse}-f32.gguf |

### MLA/DeepSeek-like

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `mistral4` | Mistral Large/Small 4 (MLA) | MLA, MoE, yarn (inherits deepseek2 graph) | **supported** | - | mistral4 | hf/tiny-random-mistral4, gguf/tiny-random-mistral4-f32.gguf, gguf/tiny-random-mistral4-temperature-f32.gguf |
| `mistral-large4` | Mistral Large 4 | MLA + indexer, MoE shared, yarn, attn temp | **supported** (latent decoder without q-LoRA: rope-less layers (`rope.layers`), layers reading the latent cache of an earlier layer (`attention.kv_source_layers`), scalable softmax on the attention and indexer queries, the indexer's LayerNorm'd query and gptj rope, shared indexer layers, learned yarn factors, final logit softcapping; tiny GGUF vs llama.cpp 8ca5a80 (flash attention / token by token) and a float64 numpy reference of its graph, CPU and Vulkan. HF import since #877: transformers' `mistral_large4` (`LatentDecoderHfMapping.MistralLarge4.cs`) in its own names and in the release's layout, config.json naming the native `consolidated-*.safetensors` (`transformers_weights`; block-FP8 with `qscale_weight`, the Pixtral tower and `mtp_dspark.*` skipped): both import into the canonical weights of llama.cpp b12774's `--mistral-format` conversion, bit for bit (`MistralLarge4ImportTests`), and the CPU gives transformers' float32 logits teacher-forced (`MistralLarge4HfTests`: within 2e-3 of the largest logit, measured ≤ 5e-4). A folder with params.json and the consolidated shards but no config.json (or the params.json file itself) imports as the target when params.json has no `mtp.dspark` (#928: `HfConfig.ToMistralLarge4Transformers` translates Mistral's keys into the transformers config as llama.cpp's `MistralMoeModel` / `MistralLarge4Model` do: `dim`, `n_layers`, `nope` → `no_rope_layers`, `kv_sharing.source_layers_str` → `kv_source_layers`, `dsa.*`, `softmax_tanh_gating`, `yarn.*`, `moe.*`, block-FP8 `quantization`; the tiny release folder without config.json gives the config.json form's metadata and weights); with `mtp.dspark` it stays the DSpark drafter, whose target then opens through config.json, as the release ships it) | `MLA`, `IDX`, `RGRP` | mistral_large4 | gguf/tiny-random-mistral-large4-f32.gguf, hf/tiny-random-mistral-large4-hf, hf/tiny-random-mistral-large4, gguf/tiny-random-mistral-large4-native-f32.gguf |
| `minicpm3` | MiniCPM3-4B | MLA, RMS | **supported** (latent_decoder) | - | minicpm3 | gguf/MiniCPM3-4B, hf/tiny-random-minicpm3 |
| `deepseek` | DeepSeek-LLM-MoE (v1) | MHA, MoE softmax + shared, dense lead | **supported** | - | deepseek | gguf/tiny-random-deepseek-f32.gguf |
| `deepseek2` | DeepSeek V2/V2-Lite/V3/R1, Kimi-K2, GLM-4.7-Flash, Moonlight | MLA (absorbed cache), MoE sigmoid/softmax + bias + groups + shared, yarn mscale, MTP | **supported** (latent_decoder; MTP layers loaded but unused; real DeepSeek-V3.1 Q4_K_M, 405 GB, with experts on disk: greedy identical to llama.cpp b11177 up to a near tie (0.008 logit), and its first 6 layers within KL 3.4e-4 of transformers in float32 on CPU, CUDA and Vulkan, llama.cpp 7.5e-4 to 2e-3; benchmarks section 87) | - | deepseek_v2, deepseek_v3, kimi_k2 | gguf/DeepSeek-V2-Lite-Chat, hf/tiny-random-deepseek-v3.1, hf/tiny-random-glm-4.7-flash |
| `deepseek2-ocr` | DeepSeek-OCR | deepseek2 text decoder + vision | **supported** (text and images: DeepSeek-OCR, Unlimited-OCR, DeepSeek-OCR-2) | - | deepseek_vl_v2 (OCR), deepseek_ocr2, unlimited_ocr | hf/tiny-random-{deepseek,unlimited}-ocr[-sam12], hf/tiny-random-deepseek-ocr2[-sam12, -remote-sam12], gguf/tiny-random-deepseek-ocr[2]-sam12-f32 (+mmproj) |
| `deepseek32` | DeepSeek-V3.2 | MLA + DSA lightning indexer | **supported** (dense and sparse regime) | - | deepseek_v32 | hf/tiny-random-deepseek-v32(-sparse), gguf/tiny-random-deepseek-v32(-sparse)-f32.gguf |
| `deepseek4` | DeepSeek-V4 | hyper-connections (Sinkhorn), compressed/sparse attention, sinks, MoE hash/groups | **supported** (CPU and Vulkan, single-sequence, batched and paged; real DeepSeek-V4-Flash UD-IQ1_S vs llama.cpp b11177, CPU and CUDA, also with experts on disk, section 9.1) | - | deepseek_v4 | hf/tiny-random-deepseek-v4, gguf/tiny-random-deepseek-v4-f32 (llama.cpp 8ca5a80 with f32 caches) |
| `deepseek41` | DeepSeek-V4.1 | as v4 + PLE n-gram | **supported** (GGUF; tiny model vs a numpy reference of llama.cpp's graph and llama.cpp 8ca5a80 token by token, f32 caches; CPU and Vulkan, batched decoding matches single-sequence) | - | - | gguf/tiny-random-deepseek-v41.gguf |
| `xing4_0` | xing4.0 | MLA + manifold HC + MoE | **supported** | - | xing4_0 (remote code) | hf/tiny-random-xing4-0[-unclamped] (+ f32 GGUFs; llama.cpp ids on the unclamped model) |
| `plm` | PLM-1.8B | MLA + ReLU2 | **supported** | - | - | gguf/tiny-random-plm-f32.gguf |

### MoE

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `dbrx` | DBRX | LN, clip_qkv, MoE softmax top-4 fused experts | **supported** | - | dbrx | hf/tiny-random-dbrx, gguf/tiny-random-dbrx-f32.gguf |
| `arctic` | Snowflake Arctic | dense FFN + parallel MoE residual | **supported** (dense MLP next to a separately normed expert branch, `moe_norm`) | - | - | gguf/tiny-random-arctic-f32 (tiny GGUF vs llama.cpp b11177 greedy ids) |
| `grok` | Grok-1 | MoE softmax top-2, attn softcap, escale/lscale, sandwich norms | **supported** (router logit soft cap applied as in the reference implementation; llama.cpp reads it but does not apply it) | - | grok-1 | gguf/tiny-random-grok-f32 (tiny GGUF vs llama.cpp b11177 greedy ids) |
| `exaone-moe` | EXAONE-MoE (K-EXAONE) | exaone4 + MoE sigmoid bias + shared, MTP | **supported** | - (GGUF mapping not verified on a real file) | exaone_moe | hf/tiny-random-exaone-moe |
| `bailingmoe` | Ling-lite, Ling-plus | MoE softmax + shared, dense lead | **supported** | - | - | gguf/tiny-random-bailingmoe-f32.gguf |
| `bailingmoe2` | Ling-mini-2.0, Ling-flash-2.0, Ring | QK-norm, MoE sigmoid + bias + groups + shared, MTP | **supported** | - | bailing_moe_v2 | hf/tiny-random-bailing-moe-v2-llamacpp (+ its f32 GGUF, vs llama.cpp) |
| `bailingmoe3` | Ling 3 / Ring-linear | MLA + KDA/GDN hybrid + MoE | **supported** | - | bailing_hybrid | hf/tiny-random-bailing-hybrid, gguf/tiny-random-bailing-hybrid.gguf (MTP layers not mapped) |
| `dots1` | dots.llm1 | QK-norm, MoE sigmoid + bias + shared | **supported** | - (GGUF mapping not verified on a real file) | dots1 | hf/tiny-random-dots1 |
| `dots3note` | dots.3 | MLA + indexer + SWA | **supported** (latent decoder: sliding-window layers with their own MLA geometry, head count and rope base (`attention.sliding.*`, `attention.sliding_layers`), full layers with the DSA indexer, RMS norm on the rope key, per-head sigmoid attention gate, sigmoid MoE with a shared expert; GGUF only, tiny GGUF vs llama.cpp 8ca5a80 on CPU and Vulkan; the vision tower is not imported) | `MLA`, `IDX` | - | gguf/tiny-random-dots3note-f32.gguf |
| `afmoe` | AFM-MoE (Trinity) | SWA 3:1 (rope on the sliding layers only), sigmoid attention gate, sandwich norms, mup embedding scale, MoE sigmoid + bias + shared | **supported** (not run on a real model) | - | afmoe | hf/tiny-random-afmoe, gguf/tiny-random-afmoe-f32 |
| `laguna` | Laguna (poolside) | MoE sigmoid + bias + shared, softplus out gate (per head or per channel), per-layer head counts, own rope base/width on the SWA layers, yarn on the global layers | **supported** (not run on a real model; router logit softcapping not supported) | - | laguna | hf/tiny-random-laguna, hf/tiny-random-laguna-full, gguf/tiny-random-laguna-f32, gguf/tiny-random-laguna-full-f32 |
| `ernie4_5-moe` | ERNIE-4.5-21B-A3B, 300B-A47B | MoE softmax + bias + shared, dense lead | **supported** | - | ernie4_5_moe | gguf/ERNIE-4.5-21B-A3B-PT, hf/tiny-random-ernie-4.5-moe |
| `hunyuan-moe` | Hunyuan-A13B | QK-norm, MoE + shared, dynamic NTK | **supported** | - (GGUF mapping not verified on a real file) | hunyuan_v1_moe | hf/tiny-random-hunyuan-v1-moe |
| `hy_v3` | Hunyuan v3 | MoE sigmoid + bias + shared, MTP | **supported** (MTP layers ignored; not run on a real model) | - | hy_v3 | hf/tiny-random-hy-v3, gguf/tiny-random-hy-v3-f32 |
| `hy_v4` | Hunyuan v4 | MLA-like + indexer + HC | **supported** (HF, latent_decoder: MLA with sigmoid output gate and attention sinks, clamped SwiGLU experts, hyper-connections; tiny model vs transformers on CPU and Vulkan, plus a variant with DeepSeek-V4 mHC modules (Sinkhorn stream mixing) monkeypatched into the reference. The DSA indexer runs in both regimes, shared indexer layers reuse the preceding selection (tiny model with `index_topk` 8 vs transformers). GGUF mapping not done) | - | hy_v4 | hf/tiny-random-hy-v4(-sparse), hf/tiny-random-hy-v4-mhc |
| `gpt-oss` | gpt-oss-20b/120b | MoE top-4 softmax + expert biases, clamped SwiGLU-OAI, sinks, alternating SWA, yarn, MXFP4 weights | **supported** | - | gpt_oss | gguf/gpt-oss-20b (MXFP4), hf/tiny-random-gpt-oss, hf/tiny-random-gpt-oss-mxfp4 |
| `smallthinker` | SmallThinker 4B-A0.6B/21B-A3B | MoE (sigmoid gating), SWA+NoPE | **supported** | - (HF remote code not mapped) | smallthinker | gguf/SmallThinker-4BA0.6B-Instruct |
| `grovemoe` | GroveMoE | adjugate/chunk experts, QK-norm | **supported** | - | GroveMoeForCausalLM (remote code) | hf/tiny-random-grovemoe, gguf/tiny-random-grovemoe-f32 (remote-code MoE block) |
| `minimax-m2` | MiniMax-M2/M2.5 | full-width QK-norm, partial rope, MoE sigmoid + bias | **supported** | - (GGUF mapping not verified on a real file) | minimax_m2 | hf/tiny-random-minimax-m2 |
| `mimo2` | MiMo-V2-Flash | SWA + sinks, value head size < key head size, value scale, MoE sigmoid bias, MTP | **supported** (MTP layers ignored; not run on a real model. HF `mimo_v2` (MiMo-V2.6-Pro, round 11): fused `qkv_proj`, `swa_num_key_value_heads`, vision / audio towers skipped; tiny checkpoint vs the remote code and llama.cpp 8ca5a80. The released Pro checkpoint stores FP8 / MXFP4, see section 11) | - | mimo_v2_flash, mimo_v2 | hf/tiny-random-mimo-v2-flash, gguf/tiny-random-mimo-v2-flash-f32, hf/tiny-random-mimo-v2 |
| `step35` | Step-3.5-Flash | SWA, gated attn, MoE sigmoid + shared | **supported** (clamped SwiGLU, per-layer heads, per-head gate; MTP draft layers not used; not run on a real model, 196B) | - | - | gguf/tiny-random-step35-f32 (tiny GGUF vs llama.cpp b11177 greedy ids) |
| `maion-coder` | Maion-Coder | SWA + NoPE, MoE latent | **supported** (GGUF, tiny random vs llama.cpp 8ca5a80 greedy ids on CPU and Vulkan, b11177 predates it; not run on a real model) | - | - | gguf/tiny-random-maion-coder-f32 |
| `mellum` | Mellum (JetBrains) | SWA + MoE, MTP | **supported** | - | mellum | hf/tiny-random-mellum, hf/tiny-random-mellum-llamacpp, gguf/tiny-random-mellum-llamacpp-f32.gguf |
| `k2-horizon` | K2-Horizon | MoVA value experts, MoE sigmoid + shared, yarn | **supported** | - | k2_horizon (remote code) | hf/tiny-random-k2-horizon, gguf/tiny-random-k2-horizon-f32 (llama.cpp ids) |
| `beam` | Beam | SWA + NoPE, attn temp (power form), biased per-head gate, norm-preserving residual, softcap, MoE sigmoid | **supported** (GGUF, tiny random vs llama.cpp 8ca5a80 greedy ids on CPU and Vulkan, b11177 predates it; not run on a real model) | - | - | gguf/tiny-random-beam-f32 |
| `kolibri1` | Kolibri1 | SWA + NoPE, MoE sigmoid + shared | **supported** | - | - | gguf/tiny-random-kolibri1-f32 (tiny GGUF vs a newer llama.cpp build (b11177 lacks it) greedy ids), hf/tiny-random-kolibri1 (vs transformers); Kolibri 1.1 (HF `kolibri1_1`, sparse attention, shared KV): section 37 |
| `flint` | Flint | SWA/NoPE, sigmoid MoE + shared, sinks | **supported** | - | flint | - |
| `cohere2moe` | Command-A MoE | SWA + NoPE, MoE sigmoid + shared, parallel residual, LN | **supported** | - | cohere2_moe | hf/tiny-random-cohere2-moe, gguf/tiny-random-cohere2-moe-f32.gguf |

### Other dense

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `plamo` | PLaMo 1 | parallel residual style, RMS | **supported** | - | - | gguf/tiny-random-plamo-f32.gguf |
| `plamo3` | PLaMo 3 | SWA, QK-norm, sandwich | **supported** | - | - | gguf/tiny-random-plamo3-f32.gguf |
| `internlm2` | InternLM2/2.5, InternLM3 | GQA, fused wqkv, RMS | **supported**| -| internlm2 | gguf/internlm2_5-1_8b-chat, hf/tiny-random-internlm2 |
| `minicpm` | MiniCPM 2B, MiniCPM4/4.1 | RMS, muP scalings (embed/residual/logit), rope longrope | **supported**| -| minicpm, minicpm4 | gguf/MiniCPM4.1-8B, hf/tiny-random-minicpm4 |
| `openelm` | OpenELM | per-layer heads/ffn mult, QK-norm | **supported**| -| openelm | gguf/OpenELM-270M-Instruct |
| `bitnet` | BitNet b1.58 2B/3B | ternary weights, sub-norms (attn/ffn), ReLU2 | **supported** | - (I2_S) | bitnet | gguf/bitnet-b1.58-2B-4T, hf/tiny-random-bitnet |
| `exaone` | EXAONE 3.0/3.5 | GQA, RMS, SwiGLU | **supported**| -| exaone | gguf/EXAONE-3.5-2.4B-Instruct, hf/tiny-random-exaone |
| `exaone4` | EXAONE 4.0 | QK-norm, SWA 3:1 + NoPE globals, post-norms | **supported**| -| exaone4 | gguf/EXAONE-4.0-1.2B, hf/EXAONE-4.0-1.2B |
| `chameleon` | Chameleon | QK-LN, swin norm, VQ image tokens | **supported** (text: q/k layer norms with a gain and bias per head (`attention.qk_norm_type` "layer", [heads, head_dim] weights), swin norm as post-norm layers, image-token logits suppressed (`logits.suppressed_ranges`); HF and GGUF, tiny models vs transformers and llama.cpp 8ca5a80 on CPU and Vulkan. Deviation: llama.cpp's swin-norm graph feeds the MLP the normed attention output, so the swin GGUF is checked against transformers. The VQ-GAN image tokenizer is not imported) | `VQ` (image input) | chameleon | hf/tiny-random-chameleon(-mha, -swin), gguf/tiny-random-chameleon-mha-f32.gguf, gguf/tiny-random-chameleon-swin-f32.gguf |
| `arcee` | Arcee AFM-4.5B | ReLU2 ungated MLP, yarn | **supported**| -| arcee | gguf/AFM-4.5B |
| `ernie4_5` | ERNIE-4.5 0.3B-VL, dense | GQA, interleaved rope, RMS | **supported**| -| ernie4_5 | gguf/ERNIE-4.5-0.3B-PT, hf/ERNIE-4.5-0.3B-PT, hf/tiny-random-ernie-4.5 |
| `hunyuan-dense` | Hunyuan 0.5B-7B | QK-norm, GQA, NTK-alpha rope | **supported**| -| hunyuan_v1_dense | gguf/Hunyuan-0.5B-Instruct, hf/Hunyuan-0.5B-Instruct, hf/tiny-random-hunyuan-dense-v1 |
| `hunyuan_vl` | HunyuanOCR / VL | xdrope M-RoPE + mmproj | **supported** (text and images, HF and GGUF + mmproj) | - | hunyuan_vl | hf/tiny-random-hunyuan-vl, gguf/tiny-random-hunyuan-vl-f32 (+mmproj) |
| `smollm3` | SmolLM3-3B | NoPE every 4th layer, GQA | **supported**| -| smollm3 | gguf/SmolLM3-3B, hf/SmolLM3-3B, hf/tiny-random-smollm3 |
| `seed_oss` | Seed-OSS-36B | GQA, qkv bias, RMS | **supported**| -| seed_oss | hf/tiny-random-seed-oss |
| `apertus` | Apertus 8B/70B | xIELU activation, QK-norm | **supported**| -| apertus | gguf/Apertus-8B-Instruct-2509, hf/tiny-random-apertus |
| `cogvlm` | CogVLM | visual-expert qkv/ffn | **supported** (text and images; CogVLM2 not yet) | - | CogVLMForCausalLM (remote code) | hf/tiny-random-cogvlm, gguf/tiny-random-cogvlm-f32 (+mmproj) |
| `pangu-embedded` | openPangu-Embedded | GQA, RMS | **supported** | - | - | gguf/tiny-random-pangu-embedded-f32.gguf |
| `paddleocr` | PaddleOCR-VL | ernie-like + M-RoPE | **supported** (language model: ERNIE-4.5 with sectioned non-interleaved M-RoPE, HF paddleocr_vl and GGUF paddleocr; tiny model vs transformers and its converted GGUF vs llama.cpp 11139 (b11177 lacks the architecture) greedy ids, CPU and Vulkan; image input: the SigLIP tower (learned position grid, 2-D rotary embedding, post-norm) and its `mlp_AR` projector on the shared vision tower graph, HF and mmproj (projector type paddleocr); tiny model with an image prompt vs transformers (merged-token embeddings, prompt logits, greedy ids, CPU and Vulkan), its tower converted by llama.cpp b11177 vs llama-mtmd-debug. Deviations of llama.cpp from the reference: tanh instead of exact GELU in the projector, position grid resampled without align_corners. No real checkpoint run (none under ~/models)) | - | paddleocr_vl | hf/tiny-random-paddleocr-vl, gguf/tiny-random-paddleocr-vl-f32 |
| `spark2_5` | Spark 2.5, Spark-X2.6 | SWA pattern, gated attn, GeGLU | **supported** (HF `spark2_5`, round 11: fused `q_k_v_proj`; tiny checkpoint vs the remote code and llama.cpp 8ca5a80, Spark-X2.6-4B vs transformers) | - | spark2_5 | gguf/tiny-random-spark2_5-f32.gguf, hf/tiny-random-spark2_5 |
| `maincoder` | Maincoder | QK-norm llama-like | **supported** | - | - | gguf/tiny-random-maincoder-f32.gguf |
| `talkie` | Talkie | QK-norm after rope, logit scale | **supported** (weight-less norms, per-head q gain, embedding skip) | - | - | gguf/tiny-random-talkie-f32 (tiny GGUF vs llama.cpp b11177 greedy ids) |
| `nanbeige` | Nanbeige4/4.1/4.2-3B | looped layers (shared weights, per-loop KV) | **supported** (layer loops with per-loop KV caches) | - | - | gguf/Nanbeige4.2-3B Q4_K_M (vs llama.cpp b11177 text), gguf/tiny-random-nanbeige-f32 (tiny GGUF vs llama.cpp b11177 greedy ids) |
| `ricursive` | Ricursive | SWA/NoPE, value residual, gated attn, swiglu clamp | **supported** (value residual, clamped SwiGLU, NoPE global layers) | - | - | gguf/tiny-random-ricursive-f32 (tiny GGUF vs a newer llama.cpp build (b11177 lacks it) greedy ids) |
| `maple` | Maple | SWA pattern, QK-norm, MoE | **supported** (matches the newer llama.cpp build, which clamps the gate before silu; b11177's ids differ) | - | - | gguf/tiny-random-maple-f32 (tiny GGUF vs a newer llama.cpp build (b11177 lacks it) greedy ids) |

### GPT-style

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `starcoder` | StarCoder 1, SantaCoder | MQA, LN, learned abs pos, biased GELU | **supported** | - | gpt_bigcode | hf/tiny-random-gpt-bigcode, gguf/tiny-random-gpt-bigcode-f32.gguf |
| `starcoder2` | StarCoder2 3B/7B/15B | GQA, SWA, LN, biased GELU MLP, rope | **supported**| -| starcoder2 | gguf/starcoder2-3b, hf/tiny-random-Starcoder2ForCausalLM |
| `gpt2` | GPT-2 | MHA, LN, learned abs pos, biased GELU, fused qkv | **supported**| -| gpt2 | gguf/gpt2 |
| `gptj` | GPT-J | parallel residual, interleaved partial rope, LN | **supported**| -| gptj | hf/tiny-random-GPTJForCausalLM |
| `gptneox` | Pythia, StableLM-alpha, RedPajama | parallel residual (opt), LN, partial rope, fused qkv | **supported**| -| gpt_neox | gguf/pythia-160m, hf/tiny-random-GPTNeoXForCausalLM |
| `falcon` | Falcon 7B/40B/180B | MQA/GQA, LN, parallel residual, GELU, rope | **supported**| -| falcon | hf/tiny-random-FalconForCausalLM |
| `mpt` | MPT-7B/30B | ALiBi, LN, QK-clip, GELU | **supported** (q/k layer norms (`qk_ln`) not supported; not run on a real model) | - | mpt | hf/tiny-random-mpt, gguf/tiny-random-mpt-f32 |
| `bloom` | BLOOM | ALiBi, LN, GELU | **supported** (`bloom` pre-tokenizer checked against llama.cpp) | - | bloom | gguf/bloom-560m (Q4_K_M vs llama.cpp Vulkan), hf/tiny-random-bloom, gguf/tiny-random-bloom-f32 |
| `refact` | Refact | ALiBi, RMS | **supported** | - | - | gguf/tiny-random-refact-f32.gguf |
| `baichuan` | Baichuan 1/2 (13B: ALiBi) | RMS, SwiGLU, rope (7B) or ALiBi (13B) | **supported** | - | baichuan | gguf/tiny-random-baichuan-f32.gguf, gguf/tiny-random-baichuan-alibi-f32.gguf |
| `stablelm` | StableLM 2 / 3B | LN, QK-norm (per head), partial rope, SwiGLU | **supported**| -| stablelm | gguf/stablelm-2-1_6b, hf/tiny-random-StableLmForCausalLM |
| `codeshell` | CodeShell | LN, rope, GELU | **supported** | - | - | gguf/tiny-random-codeshell-f32.gguf |
| `orion` | Orion-14B | LN, SwiGLU, rope | **supported** | - | - | gguf/tiny-random-orion-f32.gguf |
| `xverse` | XVERSE | RMS, SwiGLU, rope | **supported (GGUF, tiny random vs llama.cpp)**| -| - | gguf/tiny-random-xverse-f32 |
| `jais` | Jais | ALiBi, LN, SwiGLU | **supported** | - | jais | gguf/tiny-random-jais-f32.gguf |
| `jais2` | Jais 2 | LN, ReLU2, rope | **supported** | - | jais2 | hf/tiny-random-jais2, gguf/tiny-random-jais2-f32.gguf |

### SSM

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `mamba` | Mamba 1 (130M-2.8B), Falcon-Mamba, Codestral-Mamba(2) | Mamba1 selective scan (per-channel A, dt_rank), conv4, RMS | **supported** | - | mamba, falcon_mamba | gguf/mamba-130m-hf, hf/mamba-130m-hf, hf/tiny-random-MambaForCausalLM |
| `mamba2` | Mamba2, Codestral Mamba | Mamba2 SSD, groups, gated RMS | **supported** | - | mamba2 | gguf/mamba2-130m-hf, hf/mamba2-130m-hf |
| `jamba` | Jamba, Jamba-Reasoning-3B | Mamba1 + attention interleave + MoE | **supported** | - (MoE layers untested: the local Jamba-Reasoning-3B is dense) | jamba | gguf/AI21-Jamba-Reasoning-3B |
| `falcon-h1` | Falcon-H1 0.5B-34B | parallel attention + Mamba2 in each layer, mup multipliers | **supported** | - | falcon_h1 | gguf/Falcon-H1-0.5B-Instruct, hf/Falcon-H1-0.5B-Instruct, hf/tiny-random-falcon-h1 |
| `granitehybrid` | Granite 4.0 H micro/tiny/small | Mamba2 + attention layers + MoE shared, mup scalings | **supported** | - | granitemoehybrid | gguf/granite-4.0-h-350m, gguf/granite-4.0-h-tiny, hf/granite-4.0-h-350m, hf/tiny-random-granite-4.0-h, hf/tiny-random-granite-moe-hybrid |
| `plamo2` | PLaMo 2 | Mamba-2 style layers (own layout) + attention + sandwich norms | **supported** (GGUF, tiny random vs llama.cpp; not run on a real model) | - | - | gguf/tiny-random-plamo2-f32 |

### RNN

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `rwkv6` | RWKV v6 World | WKV6 time-mix, token-shift, LN, ChannelMix | **supported** | - | rwkv6 (remote code) | gguf/rwkv-6-world-1b6 |
| `rwkv6qwen2` | RWKV6-Qwen2 (QRWKV6) | gated linear attention (Wkv6 with zero bonus), GQA key/value heads, RMS + SwiGLU | **supported** (GGUF, tiny random vs llama.cpp; not run on a real model) | - | - | gguf/tiny-random-rwkv6qwen2-f32 |
| `rwkv7` | RWKV v7 G1 (0.1B-13B) | WKV7 (generalised delta rule), LoRA decay/a/v/g, LN | **supported** | - | rwkv7 (remote code) | gguf/rwkv7-g1h-1.5b |
| `arwkv7` | ARWKV7 (Qwen-distilled) | WKV7 + RMS + SwiGLU, optional output gate / group norm | **supported** (GGUF, tiny random vs llama.cpp; not run on a real model) | - | - | gguf/tiny-random-arwkv7-f32, gguf/tiny-random-arwkv7-nogate-f32 |

### Hybrid conv

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `lfm2` | LFM2/LFM2.5 350M-2.6B | gated short-conv (k=3) + GQA attn, QK-norm | **supported** | - | lfm2, lfm2_vl | gguf/LFM2.5-1.2B-Instruct, hf/LFM2.5-1.2B-Instruct, hf/tiny-random-lfm2 |
| `lfm2moe` | LFM2-8B-A1B, LFM2.5-8B-A1B | lfm2 + MoE sigmoid bias | **supported** | - | lfm2_moe | gguf/LFM2.5-8B-A1B, hf/tiny-random-lfm2-moe |
| `lfm3` | LFM3-1.7B, LFM3-VL/Omni (text part) | gated conv + sliding/full attention (own rope bases, partial rope via `rope_freqs`), QK-norm, per-head sigmoid gate, sandwich norms | **supported** (GGUF: tiny random and real LFM3-1.7B Q8_0 vs llama.cpp 8ca5a80 greedy ids on CPU and Vulkan; b11177 predates lfm3. The non-causal "d1" decision variant (bidirectional full-attention layers, no cache) is not supported; no transformers class. HF `lfm3` (round 11): tiny checkpoint vs the remote code and llama.cpp 8ca5a80, LFM3-1.7B bf16 vs transformers) | - | lfm3, lfm3_vl | gguf/LFM3-1.7B, gguf/tiny-random-lfm3-f32, hf/tiny-random-lfm3, hf/tiny-random-lfm3-vl, hf/LFM3-VL-2B |
| `inkling` | Inkling, Inkling-Small (Thinking Machines; text decoder) | rope-less GQA attention, sliding-window layers with their own kv head count, q/k norms with scale 1/head_dim, residual short convolutions of k / v / attention output / MLP output, query-conditioned relative position bias, log-floor query temperature, sigmoid MoE whose shared experts are scored by the router, embedding norm, padded vocabulary | **supported** (text decoder on the hybrid stack: `HybridAttention` relative bias (CachedAttention `relative_bias`, CPU and Vulkan), residual short convolutions and per-layer head counts, `MoeBlock` shared-expert sinks; HF `inkling_mm_model` in the published `model.llm.*` layout and GGUF from unsloth's fork; tiny model vs transformers and the fork's llama.cpp (same 24 ids), CPU and Vulkan, batched decoding matches single-sequence decoding; every Inkling-Small GGUF and the Inkling checkpoint pass the check and import from their headers, none runs here (the smallest file is 75 GB). The vision / audio towers and the MTP layers are not imported. Inkling 2 Mini (`inkling2_loop`) runs on the `block_residual_decoder` adapter since bring-up round 3 (section 25); `inkling2` (Small) is not mapped, see section 10) | - | inkling_mm_model | hf/tiny-random-inkling, gguf/tiny-random-inkling-f32.gguf |

### Linear attn

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `minimax-01` | MiniMax-Text-01 / M1 | lightning linear attention + softmax every 8th, MoE | **supported** | - | minimax | hf/tiny-random-minimax, hf/tiny-random-minimax-llamacpp, gguf/tiny-random-minimax-llamacpp.gguf |
| `minimax-m3` | MiniMax-M3 | block-sparse indexer + SwiGLU-OAI MoE | **supported** (decoder: per-head Gemma q/k norms, partial rope, dense and MoE layers with the clamped SwiGLU-OAI, sigmoid routing with selection bias and a shared expert, the block-sparse indexer selecting key blocks per key-value group; HF (published and transformers layouts) and GGUF, tiny models (dense and sparse regime) vs transformers on CPU and Vulkan, the dense one also vs llama.cpp 8ca5a80; the vision tower is not imported) | - | minimax_m3_vl, minimax_m3_vl_text | hf/tiny-random-minimax-m3, hf/tiny-random-minimax-m3-sparse, gguf/tiny-random-minimax-m3{,-sparse}-f32.gguf |
| `kimi-linear` | Kimi-Linear-48B-A3B | KDA (per-channel gated delta) 3:1 + MLA, MoE sigmoid + shared, conv | **supported** | - | kimi_linear | hf/tiny-random-kimi-linear-f32, gguf/tiny-random-kimi-linear-f32.gguf |
| `kimi-k3` | Kimi K3 | KDA + MLA + HC | **supported** (real UD-Q1_0, 466 GB, with experts on disk on CUDA and CPU: its first 4 layers within KL 4e-4 of llama.cpp b11177; section 9.1) | - | kimi_k3 | hf/tiny-random-kimi-k3 (original MXFP4 checkpoint), hf/tiny-random-kimi-k3-f32, gguf/tiny-random-kimi-k3-f32 |
| `kimi-k31` | Kimi K3.1 | KDA + MLA + HC + indexer | **supported** | - | kimi_k3 (with dsa_config) | hf/tiny-random-kimi-k31[-shared]-f32, gguf/tiny-random-kimi-k31[-shared]-f32 |

### Encoder

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `bert` | BERT, MiniLM, bge, e5, rerankers | bidirectional, post-LN, abs pos + token types, GELU, pooling | **supported** | - | bert, roberta, xlm-roberta | all-MiniLM-L6-v2, bge-small-en-v1.5, bge-reranker-base / -v2-m3 (Sharplight.Embeddings.Tests) |
| `modern-bert` | ModernBERT, Granite Embedding R2 | bidirectional, local/global rope, GeGLU, LN | **supported** (canonical decoder with `attention.causal` = false; llama.cpp's converter rejects the masked-LM checkpoints, so the real model was checked through the HF importer only) | - | modernbert | hf/ModernBERT-base (vs transformers), hf/tiny-random-modernbert (vs transformers), gguf/tiny-random-modern-bert-f32 (vs llama.cpp) |
| `nomic-bert` | nomic-embed-text v1/1.5 | bidirectional, rope, SwiGLU | **supported** | - | nomic_bert | nomic-embed-text-v1.5 f16 / Q8_0 GGUF (Sharplight.Embeddings.Tests) |
| `nomic-bert-moe` | nomic-embed-text-v2-moe | bidirectional + MoE | **supported** (GGUF; encoder adapter with the shared `MoeBlock`: softmax routing without renormalization, ungated GELU experts every second layer; tiny GGUF vs llama.cpp b11177 `/embedding`, CPU and Vulkan; the checkpoint's expert output bias is dropped by llama.cpp's converter, so GGUFs lack it; transformers' native `nomic_bert` has no MoE, so the HF checkpoint (remote code) is not mapped; no real checkpoint under ~/models) | - | - | gguf/tiny-random-nomic-bert-moe-f32 |
| `neo-bert` | NeoBERT | bidirectional, RMS, SwiGLU, rope | **supported** (GGUF; NeoBERT's HF code is remote-only) | - | - | gguf/tiny-random-neo-bert-f32 (vs llama.cpp) |
| `jina-bert-v2` | jina-embeddings-v2 | bidirectional, ALiBi | **supported** (GGUF; encoder adapter with ALiBi, q/k projection norms, second attention norm, GeGLU) | - | - | gguf/real-embed/jina-embeddings-v2-small-en-f32 (converted, vs llama.cpp), gguf/tiny-random-jina-bert-v2-f32 (vs llama.cpp) |
| `jina-bert-v3` | jina-embeddings-v3 | bidirectional, rope, LoRA tasks | **supported** (encoder adapter: post-norm layers with rope, fused qkv, GELU MLP; the task LoRA adapters are separate GGUF files and not applied; tiny HF model in transformers' native `jina_embeddings_v3` form vs transformers, tiny GGUF vs llama.cpp b11177 `/embedding`, CPU and Vulkan; no real checkpoint under ~/models) | - | jina_embeddings_v3 | hf/tiny-random-jina-embeddings-v3, gguf/tiny-random-jina-bert-v3-f32 |
| `eurobert` | EuroBERT | bidirectional llama-like | **supported** | - | eurobert | hf/EuroBERT-210m (vs transformers), hf/tiny-random-eurobert (vs transformers), gguf/tiny-random-eurobert-f32 (vs llama.cpp) |

### Encoder-decoder

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `t5` | T5, Flan-T5, UL2 | cross-attention, relative-position buckets, RMS(no bias), GeGLU/ReLU | **supported** (encoder_decoder adapter: encoder pass per request, cross-attention over the encoder output (CPU and Vulkan kernels), relative position bias; flan-t5-small Q4_K_M vs llama.cpp b11177, tiny T5 / T5 v1.1 and flan-t5-small f32 vs transformers, CPU and Vulkan. Deviations: llama.cpp never scales the tied LM head of the original T5 (transformers does; Sharplight follows transformers), and flan-t5-small Q4_K_M departs from the f32 HF greedy ids at step 4) | - | t5, mt5, umt5 | gguf/flan-t5-small, hf/flan-t5-small, hf/tiny-random-t5, hf/tiny-random-t5-v1_1 |
| `t5encoder` | T5 encoder (embeddings) | bidirectional + relative buckets | **supported** (GGUF mapping onto the encoder half of the encoder_decoder adapter with mean pooling; tiny-random-t5's encoder converted as T5EncoderModel vs transformers' T5EncoderModel embeddings on CPU and Vulkan. Deviation from llama.cpp: b11177's llama-server `/embedding` disagrees with transformers for this architecture (its t5 encoder, which Sharplight matches through the t5 cases, does not); GGUF has no `relative_attention_max_distance`, 128 is assumed like llama.cpp) | - | - | gguf/tiny-random-t5encoder-f32 |

### Diffusion

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `dream` | Dream-7B | masked diffusion, bidirectional qwen2-like | supported | `DIFF` | Dream | ✓ |
| `llada` | LLaDA-8B | masked diffusion, llama-like | supported | `DIFF` | llada | ✓ |
| `llada-moe` | LLaDA-MoE | masked diffusion + MoE | supported (GGUF; the HF checkpoints reuse LLaDA's model type `llada`) | `DIFF` | - | ✓ |
| `rnd1` | RND1 (Qwen3-MoE diffusion) | bidirectional qwen3moe | supported | `DIFF` | rnd1 | ✓ |

### Spec-decode

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `eagle3` | EAGLE3 drafters | drafter reading target hidden states | **supported** (`Eagle3DraftHead`: loaded as the `draft` auxiliary source of a `decoder` target, whose decode graphs then export the inputs of the three fused layers as `hidden_taps`; becomes the target's draft graph for `MtpSpeculator`, with the drafter's own vocabulary mapped through `d2t`, its own or the target's embedding; HF (EAGLE / SpecForge `midlayer.*` and speculators `layers.0.*` layouts) and GGUF; tiny Llama target and drafter: drafts equal a transformers + numpy reference, greedy output with speculation equals output without, CPU and Vulkan) | `SPECDEC` | LlamaForCausalLMEagle3 | hf/tiny-random-eagle3, gguf/tiny-random-eagle3-f32.gguf |
| `dflash` | DFlash drafters | diffusion-flash drafter | **partial**: plain DFlash and DFlash2 drafters load as the `draft` auxiliary source of a `decoder` target (`DflashDraftHead`, `BlockDraftSpeculator`): the target exports the inputs of the drafter's `target_layers` as `hidden_taps`, and one pass of the draft graph writes the new context rows (fc over the taps, `enc.output_norm`) to the drafter's KV cache and denoises a block of the pending token and mask tokens with bidirectional `CachedAttention` (`causal` false, also in the multi-sequence form), sliding layers, sinks and value scale; DFlash2 adds the grouped causal convolution of the attention and MLP inputs and the selector lattice (top-k candidates per row, scored by successor · (gate ⊙ predecessor) + logit, walked on the host). Tiny drafters over the tiny Llama target (`tools/mk_tiny_dflash.py`, a float64 numpy reference of llama.cpp's graph that matches llama.cpp 8ca5a80's drafts 24 / 24): drafts equal the reference, greedy output with speculation equals output without, several sequences batched, CPU and Vulkan; Muse-Glimmer-30B UD-Q4_K_XL with its drafter: the same 40 greedy tokens as llama.cpp, 58.5 % of the drafts accepted (llama.cpp 66.1 % over 48 tokens). The transformers form of z-lab DFlash / DFlash2 drafters (`DFlash2DraftModel`, a `qwen3` config with `dflash_config`, no tokenizer; `DflashHfMapping`, model type `dflash`, a draft model in the header check and Studio) maps onto the same description: `target_layer_ids` + 1, or as they are when they end at `num_target_layers` (Inkling 2: layer-visit ids, the last the final-norm output); `selector_softcap_mode` `after_correction` caps the lattice scores instead of the logits. `block_residual_decoder` targets (Inkling 2) export visit taps (the loop core once per pass, as llama.cpp's `inkling2_loop`) and lend the drafter their embedding norm (#193): Inkling-2-Mini IQ4_NL with incoai/Inkling-2-Mini-DFlash2 on CUDA: greedy output with speculation equals the output without, 78.0 % of the drafts accepted (32 / 41, 7 drafts per step, the raw Fibonacci prompt of `DflashDrafter_RealCheckpoint_GreedyOutput_Matches_NonSpeculativeDecoding`). DSpark drafters on the plain backbone (#512; Inkling 2's `dspark-*` GGUFs, `sample_from_anchor` false) add per-layer context K / V from each layer's own mix of the taps (`ctx_mix`, no fc), per-position mask embeddings (the sliding window then counts from the block's anchor, as llama.cpp's block-uniform mask) and the Markov head chained over the block in the draft graph (bias `markov_w2` · m + b on the logits, m from `markov_w1`[previous token] or the gated state of `joint_proj` over [state, w1[prev], hidden, mix of the last committed position's taps], soft-capped, greedy; every logits row steps from its previous row's carried state, block length − 1 steps): a tiny drafter over a tiny Qwen3 target (`tools/mk_tiny_dspark.py`, float64 numpy reference of llama.cpp HEAD's graph) proposes the reference's drafts on CPU, CUDA and Vulkan (#557, RTX PRO 6000: 44 of its 46 proposals compared, both batched prompts; greedy output with speculation equals the output without), and dspark-Inkling-2-Mini-{BF16,Q8_0} accept 33.8 % on the Fibonacci prompt (llama.cpp HEAD 33.3 %, section 33.1 row 1; Q8_0 with the IQ4_NL target on Vulkan, #557: 27 / 80, as on CUDA, greedy output identical to plain decoding). Anchor-sampling DSpark drafters (#558; `sample_from_anchor` true, the GGUF default, as deepseek-ai's `dspark_*_block7` and other SpecForge / DFlash-lineage exports: the pending token's row drafts too, so a block of n rows drafts n tokens and the Markov chain starts at the pending row), the confidence head (`conf_proj`: sigmoid over [hidden, markov], a second draft-graph column; `BlockDraftSpeculator.MinConfidence` / hosted `draftMinConfidence` end a proposal at the first draft below it, llama.cpp's `--spec-draft-p-min`) and the Markov head over a reduced vocabulary (`d2t`: argmax over the draft vocabulary, the chain reads `markov_w1` at the drafted target tokens): a tiny anchor drafter (vanilla Markov head, confidence head, 4096-token draft vocabulary; `DSPARK_VARIANT=anchor mk_tiny_dspark.py`) proposes the reference's drafts on the CPU, with and without a 0.5 confidence cutoff. Their transformers form (`Qwen3DSparkModel`, speculators' `DSparkDraftModel` with `transformer_layer_config` / `aux_hidden_state_layer_ids`, `Lfm2DSparkDraftModel`, `LingDSparkModel`) maps through `DflashHfMapping` like llama.cpp's converter (full-vocabulary drafters use the target's LM head). Qwen3-8B Q8_0 with deepseek-ai/dspark_qwen3_8b_block7 (llama.cpp HEAD converter, Q8_0), 7 drafts, the SpecBench essay prompt on the CPU: 32 % of the drafts accepted (87 / 276; llama.cpp HEAD bf062c6 `llama-speculative-simple` on the same prompt: 32.1 %, 139 / 433), 200 greedy tokens identical to plain decoding; the safetensors folder itself (bf16): 34 % (89 / 265). mgoin/Qwen3-8B-speculator.dspark (d2t, 32000-token draft vocabulary, `sample_from_anchor` false) as Q8_0 GGUF and as its safetensors folder: 10.5 % (53 / 507 both; llama.cpp 10.9 %, 86 / 789), 200 greedy tokens identical to plain decoding. On CUDA (#741, RTX PRO 4500): the tiny anchor drafter proposes the reference's drafts with and without the 0.5 cutoff and its greedy output equals plain decoding; with Qwen3-8B Q8_0, 7 drafts, the Fibonacci prompt of `DflashDrafter_RealCheckpoint_GreedyOutput_Matches_NonSpeculativeDecoding` (40 tokens identical to plain decoding), dspark_qwen3_8b_block7 accepts 65.3 % (32 / 49) as Q8_0 GGUF and as its safetensors folder (llama.cpp HEAD bf062c6 CUDA `llama-speculative-simple --spec-type draft-dspark --spec-draft-n-max 7 --temp 0`, 48 tokens: 72.7 %, 40 / 55; essay prompt, 200 tokens: 25.7 %), Qwen3-8B-speculator.dspark 12.8 % (18 / 141, both forms; llama.cpp 15.3 %, 22 / 144; essay 9.7 %). SpecBench (`--provider cuda --drafts 0,3,7`, essay prompt, depth 46 / 4096): plain 95.0 / 88.1 tok/s; block7 k = 3 182.4 / 143.5 tok/s (1.92x / 1.63x, 52-53 % accepted), k = 7 153.4 / 143.9 (1.61x / 1.63x, 32-33 %); the speculator k = 3 117.8 / 92.1 (1.24x / 1.04x, 18-23 %), k = 7 79.0 / 66.7 (0.83x / 0.76x, 9-11 %): use it with k = 3 at most. Prompt rows reach the drafter's cache through a context-only pass (`WellKnown.DraftContextGraph`, #880): a 4096-token prefill 1.09-1.2x the plain one (was 1.7x; llama.cpp 1.10x, benchmarks.md §325); the plain #512 tiny drafter's greedy case flips a token on CUDA (#879). Mistral Large 4's DSpark backbone (#740; llama.cpp `conversion/mistral4.py` / `graph_mistral_large4`: `attention.kv_lora_rank`, dense stages with multi-head latent attention on the absorbed form of `LatentAttention` (`attn_kv_a_mqa` / `attn_kv_a_norm` / `attn_k_b` / `attn_v_b`, one latent cache row per position; context rows cache the latent of the fused taps, no attention norm), interleaved rope with YaRN, the sliding window widened by one for the block's anchor, the gated Markov head without the taps mix, `sample_from_anchor` true, the soft cap on the logits before the uncapped Markov bias): a tiny drafter (`DSPARK_VARIANT=mistral4 mk_tiny_dspark.py`, over the tiny Qwen3 target; its float64 numpy reference equals llama.cpp b12774's `llama-server --spec-type draft-dspark` drafts in all 44 proposals) proposes the reference's drafts on the CPU and greedy output with speculation equals the output without. The same drafter in Mistral's own form (#814; mistralai/Mistral-Large-4-1T-A52B keeps it in `params.json` `mtp` and the `mtp_dspark.*` tensors of its last `consolidated-*.safetensors` shard; `MistralDsparkHfMapping`, model type `mistral_dspark`): the HF importer reads it from the `params.json` file of a release folder, or from a folder with `params.json` and the consolidated shard(s) but no `config.json` (only the shards that the consolidated index lists for `mtp_dspark.*` are opened, so the other shards may be absent), into the description of llama.cpp's `convert_hf_to_gguf.py --mistral-format --dspark` (`wkv_b` split per head, `target_activation_layers` + 1, window + 1, `depth`, `softmax_tanh_gating`, YaRN with `apply_scale` false = magnitude 1). `tools/mk_tiny_dspark_mistral_format.py` writes the tiny mistral4 drafter in that form: imported, it equals llama.cpp b12774's conversion of the same folder (hyper-parameters and every weight bit for bit) and, with `apply_scale` true, the hand-written GGUF, whose reference drafts it proposes on the CPU. Mistral Large 4 targets are read from GGUF and, since #877 / #928, from the HF folder (config.json, or params.json without `mtp.dspark`). DSpark's DeepSeek-V4 / V4.1 backbone (#813; llama.cpp `graph_dsv4` / `graph_dsv41`: `hyper_connection.count` streams with Sinkhorn mixing, V4.1 single-pass, DeepSeek-V4 attention at compression ratio 0 (one K = V cache row per position, per-head query norm on V4, interleaved rope on the head's tail at the plain base, sinks, grouped output), sqrt-softplus routed experts with a shared expert and clamped SwiGLU, the learned final collapse on V4, the plain Markov head and the confidence head on the pre-norm state): tiny drafters (`DSPARK_VARIANT=dsv4|dsv41 mk_tiny_dspark.py`; float64 references equal llama.cpp's drafts in 43 / 44 (V4: one expert-routing near-tie) and 44 / 44 proposals) propose the references' drafts on the CPU and Vulkan, and greedy output with speculation equals the output without, CUDA / Metal unchecked (#889). V4's sliding windows count from each block row's own position as llama.cpp's per-row mask (#888, `CachedAttention` `row_window`; V4.1 keeps the anchor's block-uniform window): with the tiny drafters' windows at 10, shorter than the contexts (11-37), both references equal llama.cpp bf062c6's `llama-server --spec-type draft-dspark` drafts in 44 / 44 proposals, and the engine proposes them on the CPU and CUDA (RTX PRO 4500). deepseek-ai's own form of these drafters (#890; DeepSeek-V4-Flash-DSpark, DeepSeek-V4-Pro-DSpark, DeepSeek-V4.1-Flash-1017: the `mtp.0..2.*` stages bundled into the target's FP8 / FP4 shards, config keys `dspark_*`; `DeepseekV4DsparkHfMapping`) opens as `<target>/mtp.safetensors` into the description of llama.cpp's `DeepseekV4DSparkModel` / `DeepseekV41DSparkModel` conversions: the tiny dsv4 / dsv41 drafters written in that form (`tools/mk_tiny_dspark_dsv4_hf.py`) import to their GGUFs bit for bit and propose the same reference drafts on the CPU. Inkling 2's own DSpark drafter (#918; vLLM's `mtp.safetensors` with `mtp_config`, or bundled at the top level of turboderp's EXL3 `sc_*` shards; `Inkling2DsparkHfMapping`) opens as `<target>/mtp.safetensors`: per-layer softmax'd `fuse_weight` mixes, context key / value projections with their key norm, the rnn_hidden Markov head (`rnn_proj` as the joint projection, `hidden_out` folded into the target's unembed as `markov.w2`). A tiny drafter over a 192-wide tiny Inkling 2 target (`tools/mk_tiny_inkling2_dspark.py`) imports to llama.cpp b12774's `--dspark` conversion (every weight, `markov.w2` within 1e-5) and, in all three forms, proposes llama-server's own drafts (73 proposals) on the CPU; greedy output with speculation equals the output without. Missing: the LiLiCorr correction head, Gemma 4 DSpark checkpoints in transformers form, taps from `qwen35` / `nemotron_h` targets | `SPECDEC` | - | gguf/tiny-random-dflash-f32.gguf, gguf/tiny-random-dflash2-f32.gguf, gguf/tiny-random-dspark-f32.gguf, gguf/tiny-random-dspark-anchor-f32.gguf, gguf/tiny-random-dspark-mistral4-f32.gguf, hf/tiny-random-dspark-mistral4-native(-noscale), gguf/tiny-random-dspark-mistral4-native-noscale-f32.gguf, gguf/tiny-random-dspark-dsv4-f32.gguf, gguf/tiny-random-dspark-dsv41-f32.gguf, hf/tiny-random-dspark-dsv4(1), hf/tiny-random-inkling2-dspark(-bundled), gguf/tiny-random-inkling2-dspark-f32.gguf |

### Multimodal

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `clip` | mmproj / vision towers | ViT encoders | **supported** | - | - | - |

### Exotic

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `clef` | clef (decision head, GDN hybrid) | GDN hybrid + decision-order scoring head | **supported** (text, through `SpanScorer`) | - | clef (joint_head_config.json) | hf/tiny-random-clef, gguf/tiny-random-clef-f32 |
| `vllm-decision2` | vllm-decision2 | LayerNorm transformer + decision head | **supported** (through `SpanScorer`) | - | Decision 2.0 package layout | hf/tiny-random-vllm-decision2, gguf/tiny-random-vllm-decision2-f32 |
| `metis16` | metis16 | Mamba2 + HC + memory/route retrieval | **supported** (GGUF) | - | - (remote code) | gguf/tiny-random-metis16-f32 (numpy reference of the llama.cpp graph, llama.cpp 8ca5a80) |
| `hrm_text` | HRM-Text 1B | alternating low/high stacks, H/L cycles | **supported** | - | hrm_text | hf/tiny-random-hrm-text, gguf/tiny-random-hrm-text-f32 |
| `limite` | Limite | XSA, MUDD cross-layer taps, value embeddings | **supported** | - | LimiteForCausalLM (remote code) | hf/tiny-random-limite, gguf/tiny-random-limite[-hf]-f32 (numpy reference of the llama.cpp graph) |

### Out of scope

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `qwen3tts` | Qwen3-TTS | speech codec LM | **supported** from the Hugging Face checkpoints (CustomVoice, Base, VoiceDesign; section 12) and from llama.cpp's GGUF pair (text GGUF + `qwen3tts_gen` mmproj, found beside it; section 12, #821) | `TTS` | `qwen3_tts` | `~/models/tts/Qwen3-TTS-12Hz-*`, `~/models/tts/qwen3-tts-gguf` |
| `pockettts` | PocketTTS | TTS flow decoder | **supported** from kyutai's safetensors language folders and from llama.cpp's GGUF pair (text GGUF + `pockettts_gen` mmproj, found beside it; section 12.4, #737) | `TTS` | - | `~/models/tts/pocket-tts`, `~/models/tts/pocket-tts-gguf` |
| `wavtokenizer-dec` | WavTokenizer decoder | audio codec decoder | **supported** (as the `vocoder` of OuteTTS, see section 12) | `TTS` | `Sharplight.Import.Gguf` mapping, `WavTokenizerGraph` | `tests/Sharplight.TextToSpeech.Tests` |

### Added by llama.cpp after 8ca5a80 (outside the 172; section 26)

| Arch | Models | llama.cpp blocks | Status | Missing in Sharplight | HF type | Test assets |
|---|---|---|---|---|---|---|
| `domynedge` | Domyn Edge 4B (Base, SFT, Teacher-IF / Code / Math / STEM / Agentic) | sandwich norms, unweighted q norm + weighted k norm, rope and a 1025-token window only on the 64-wide-head layers, 256-wide NoPE full layers, 1/sqrt(head size) per layer | **supported** (HF and GGUF, `attention.layer_scales`) | - | domynedge (remote code) | hf/tiny-random-domynedge, gguf/tiny-random-domynedge-hf-f32.gguf, hf/Domyn-Edge-Teacher-IF |
| `zaya1` | Zyphra ZAYA1-8B | CCA attention (grouped q/k conv with state, delayed value head), MLP router with EDA state and skip expert, residual scales | **missing** (#82) | CCA mixer, router | zaya1 | - |
| `hy_v4_flash` | Tencent Hy4-flash | hy_v4 trunk + pooled DSA indexer, sliding MLA, Engram, latent experts | **supported** (HF and GGUF, tiny checkpoints vs llama.cpp; the real release as AtomicChat's 85 GB IQ2 GGUF vs llama.cpp HEAD on CPU, Vulkan and CUDA, section 26; images through the `hy_v4_flash` mmproj or the safetensors' `vit.*` tower with M-RoPE, tiny VL checkpoint vs libmtmd, #127, #480) | - | hy_v4_flash (no transformers class) | hf/tiny-random-hy-v4-flash, gguf/tiny-random-hy-v4-flash-f32.gguf, gguf/tiny-random-hy-v4-flash-vl-f32.gguf (+mmproj) |
| `raon1` | KRAFTON Raon-1-mini, Raon-1-nano (KRAFTON's fork arch `raon1nano`) | RDA, gated NoPE MLA, manifold hyper-connections, PLE, MTP | **supported** for Raon-1-mini and Raon-1-nano (HF and GGUF; nano #123, with its MTP block) | — | raon1_mini, raon1_nano (remote code) | hf/tiny-random-raon1-mini(-steer), hf/tiny-random-raon1-nano, gguf/tiny-random-raon1-{mini,nano}-f32.gguf, gguf/Raon-1-mini(-preview), hf/Raon-1-nano, gguf/Raon-1-nano |
| `inkling2` | Inkling-2-Small | Inkling 2 blocks without the loop | **supported** (#85, section 26; vision tower `inkling2v` #129) | - | inkling2 | hf/tiny-random-inkling2-small, hf/tiny-random-inkling2-small-vl |
| `inkling2_loop` | Inkling-2-Mini | block attention residuals, looped layers | **supported** (section 25; GGUF #85; the same vision tower, #129, verified on the Small checkpoints) | - | inkling2_loop | hf/tiny-random-inkling2 |
| `kokoro`, `zonos3`, `tiny-voca` | Kokoro (GGUF), ZONOS3-Mini, tiny-voca | TTS front ends of llama-mtmd | out of scope here (#16; Kokoro runs through `Sharplight.Import.Kokoro`) | - | - | - |
| `moshi` | Kyutai hibiki / Moshi | full-duplex speech LM | out of scope here (#21) | - | - | - |

Notes on the matrix:

- `llama` is marked supported because plain Llama/Mistral/SmolLM work. Mixtral (arch `llama` + `llama.expert_count`) falls through the MoE keys in DecoderGgufMapping (`MAPMOE`) and the HF `mixtral` model_type is unmapped; both are quick fixes.
- Embedding/reranker variants of decoder archs (Qwen3-Embedding, Qwen3-Reranker, `llama-embed`) load as their base arch; the pooling head (`POOL`) is a runtime-level feature.
- HF-only `model_type`s without a llama.cpp architecture (e.g. RWKV v4/v5 `rwkv`, `bart`) are outside this survey.

## 5. Bring-up plan

Ordering weighs 2025-26 deployment popularity, number of architectures each wave unlocks, and risk. Every wave names its first test model from section 8; the llama.cpp output recorded there is the parity target, and each tiny-random HF checkpoint is the cheap structure/graph test (compare HF-transformers ids as Families.Tests already does for nemotron-h and flint).

**Wave 0 - importer-only quick wins (days, no new ops).** Register mappings in the Gguf and HuggingFace importers for architectures that DecoderAdapter already expresses: Mixtral (`MAPMOE`), smollm3, olmo2/olmo3, glm4 (dense), ernie4_5, hunyuan-dense, exaone, exaone4, seed_oss, internlm2, qwen (v1), xverse, gemma (1), openelm, pangu-embedded, maincoder, afm/arcee (after ACT), chatglm. Test: SmolLM3-3B, GLM-4-9B-0414, ERNIE-4.5-0.3B, Hunyuan-0.5B, EXAONE-3.5/4.0, OLMo-2-1B, InternLM2.5-1.8B and the matching tiny-random HF checkpoints. Also add the Mistral-7B-Instruct-v0.3 case that is missing from the tests.

**Wave 1 - Qwen3.x family (top priority).**

- 1a: `qwen35moe` and `qwen3next`. Factor the MoE sub-graph (softmax top-k, norm-topk, MatMulId experts, shared expert) out of DecoderAdapter, add `SGATE`, call it from Qwen35Adapter in place of the dense MLP; implement the qwen3next layouts (`QKVZ`: fused in_proj_qkvz / in_proj_ba, partial rope 0.25, no M-RoPE). Tests: tiny-random-qwen3.5-moe / qwen3.6-moe / qwen3.8-moe / qwen3-next-moe (HF), then Qwen3.6-35B-A3B UD-Q4_K_M (22 GB, fits the 96 GB GPU) and Qwen3-Coder-Next Q4_K_M (48.5 GB, the ~50 GB Next-class file). These two also exercise 256/512-expert MatMulId at scale and the Q4_K/Q5_K/Q6_K paths.
- 1b: `qwen3vl`/`qwen3vlmoe` text + DeepStack (`MROPE`, `DSTACK`, extend `qwen3vl_merger` mapping) with Qwen3-VL-2B-Instruct and its mmproj.
- 1c: `qwen4exp` (Qwen3.8-Flash-Next): `HC`, `IDX` (dense masked QSA fallback first), `NGRAM` on top of 1a. See section 6. The first target file is Unsloth `UD-Q4_K_XL` (111 GB, only kernel-covered tensor types, see 8.1); nothing at or below 50 GB exists for this model (smallest is 66 GB IQ1_S), and all of the smaller quants need IQ1/IQ2/IQ3 kernels from the quantisation track below.
- **Status (Wave 1):** one MoE block (`MoeBlock`/`MoeRouter`/`MoeOptions`: softmax or sigmoid scores, optional selection bias, normalisation, scale, separate or fused gate/up experts, ungated experts, gated/ungated/sigmoid-gated shared expert, expert activation through `IMlpActivation`) now serves Qwen35Adapter, DecoderAdapter (Mixtral, Granite-MoE, ...), HybridAdapter (Jamba, Granite 4, LFM2-MoE) and NemotronH. `qwen35moe` and `qwen3next` match transformers (tiny models) and llama.cpp (Qwen3.6-35B-A3B, Qwen3-Coder-Next) on CPU and Vulkan; `qwen3vl` text matches transformers and llama.cpp (Qwen3-VL-2B; image path with DeepStack and M-RoPE image positions not done, `qwen3_vl_moe` HF not mapped); `qwen4exp` HC + NGRAM match transformers on tiny-random-qwen3.8-flash-next (max logit diff 4e-6 CPU, 8e-6 Vulkan), with the indexer in its dense regime (context capped at the token budget, 2051) and MTP not used; the GGUF path matches transformers too (tiny model converted with llama.cpp's converter, fused tensors split back), and the 111 GB UD-Q4_K_XL matches llama.cpp with CPU offload (78 GB on the GPU, 26 GB of layers on the CPU, weights mmapped). Its 28.8 GB IQ4_NL n-gram table exposed an NVIDIA driver issue: a 64-bit `OpPtrAccessChain` index on a byte pointer is truncated to 32 bits, so `load8` now computes row starts on integers (other kernels that address single tensors beyond 4 GiB through pointer offsets would need the same). Bench (`--bench 512`, best of runs on a shared GPU; llama-bench b11177 Vulkan / CUDA): Qwen3.6-35B-A3B prefill 5.4k tok/s (7.5k / 4.2k), decode 216 tok/s (172 / 68); Qwen3-Coder-Next prefill 3.3k (5.0k / 4.4k), decode 154 (179 / 148); Qwen3-VL-2B decode 155 tok/s; Qwen3.8-Flash-Next with 33 of 48 layers on the GPU (llama-bench `-ngl 33`, p128/n32) prefill 186 tok/s (CUDA 107, Vulkan 71), decode 13.5 tok/s (CUDA 18.8, Vulkan 13.9).
- Parallel **quantisation track Q**: Q2_K, Q3_K, IQ2/IQ3/IQ1 dequant + matmul (CPU, Slang), then MXFP4/NVFP4 and TQ1_0/TQ2_0. Needed by Wave 1c and Wave 5. **Status: done** (CPU, Vulkan; MXFP4 and TQ2_0 real models still wait for their architectures). Verification: dequantisation bit-exact against llama.cpp's own decoders (`tools/gen-quant-reference.py`, `GgmlDequantTests`); matvec/GEMM/gather/MatMulId on Vulkan against the CPU oracle (`QuantFormatTests`); Qwen3-0.6B requantised to each format with llama-quantize (`tools/make-quant-test-models.py`, `QuantizedModelTests` compares next-token distributions with llama.cpp). The IQ lookup grids are device constants whose address is the first member of the kernel parameter block (`HAS_GRID`; a grid in kernel-local memory made the IQ decoders 3-5x slower). `sharplight --bench 512` against llama-bench b11177 (RTX PRO 6000, shared with other jobs, so noisy): on Qwen3-0.6B every new format prefills 23-55k tok/s and decodes 690-720 tok/s (launch bound), at or above llama.cpp CUDA/Vulkan except Q3_K_S decode on the busy GPU; on Mistral-7B requantised, Q2_K prefill 8.2k tok/s (llama.cpp CUDA 7.3k, Vulkan 7.0k) and decode 174 (285/195), Q3_K_S prefill 6.9k (9.4k/7.6k) and decode 138 (249/188), MXFP4 prefill 7.4k (16.4k/9.8k) and decode 156 (268/211); the existing Q4_K_M row of the same model is 6.3k/146 against 10.2k/212 (CUDA) and 6.5k/147 (Vulkan), so the new formats sit where Q4_K does relative to llama.cpp. CPU decode of the new formats matches Sharplight's Q4_K (about half of llama.cpp's int8 dot-product kernels).

**Wave 2 - mainstream dense families that need LayerNorm/parallel residual/scales.** `LN`, `PAR`, `RES`, `ACT` in DecoderAdapter, then: granite, granitemoe, minicpm/minicpm4, phi2, starcoder2, command-r, cohere2, falcon, gptneox/Pythia, gptj, gpt2/starcoder (`APOS`), olmo, nemotron (Nemotron-4/Mini), stablelm, apertus, arcee. Tests: granite-3.3-2b, granite-3.1-1b-a400m, phi-2, StarCoder2-3B, aya-expanse-8b, c4ai-command-r7b, Nemotron-Mini-4B, MiniCPM4.1-8B, Apertus-8B, AFM-4.5B, pythia-160m, gpt2, stablelm-2-1.6b.

**Wave 3 - routed MoE zoo.** `RBIAS` + `RGRP` lifted into the shared MoE helper: glm4moe (GLM-4.5/4.6/4.7), ernie4_5-moe (ERNIE-4.5-21B-A3B), bailingmoe2 (Ling), dots1, lfm2moe (with Wave 4 CONV), minimax-m2, hunyuan-moe, hy_v3, exaone-moe, mimo2, afmoe, laguna, smallthinker, llama4 (`TMP`) and mistral3 (`TMP`, Pixtral mmproj). Tests: ERNIE-4.5-21B-A3B-PT Q4_K_M, LFM2.5-8B-A1B, SmallThinker-4BA0.6B, Ministral-3-3B plus tiny-random glm-4-moe / bailing-moe-v2 / minimax-m2 / llama-4 / mistral-3.

**Wave 4 - MLA (DeepSeek/Kimi).** `MLA` (latent cache + absorbed decode + expanded prefill), then deepseek2 (DeepSeek-V2-Lite first, then V3/R1/Kimi-K2/GLM-4.7-Flash via the same arch), minicpm3, mistral4, plm; then `IDX` for deepseek32/glm-dsa and `KDA` for kimi-linear. Tests: DeepSeek-V2-Lite-Chat Q4_K_M (16B MoE with MLA), MiniCPM3-4B, tiny-random deepseek-v3.1 / glm-4.7-flash / deepseek_v32 / kimi-linear.

**Wave 5 - SSM, RNN and short-conv hybrids.** `M2H` factory: granitehybrid (Granite 4.0-H micro/tiny/small), falcon-h1, mamba2; `M1`: mamba, jamba, plamo2; `CONV`: lfm2/lfm3 (and lfm2moe from Wave 3); `WKV7` then `WKV6`: rwkv7 (G1 series), arwkv7, rwkv6, rwkv6qwen2. Tests: granite-4.0-h-350m (0.2 GB) and -tiny (4.2 GB), Falcon-H1-0.5B, mamba-130m / mamba2-130m, Jamba-Reasoning-3B, LFM2.5-1.2B, rwkv7-g1h-1.5B, rwkv-6-world-1.6B.

**Wave 6 - gpt-oss and format-driven models.** `MXFP4` kernels, `EBIAS`, SwiGLU-OAI (`ACT`): gpt-oss-20b/120b (alternating SWA, sinks and yarn already exist). BitNet (`TQ`, `SUBNORM`). Test: gpt-oss-20b MXFP4 (12 GB), bitnet-b1.58-2B-4T TQ2_0.

**Wave 7 - encoders, encoder-decoder, diffusion, exotic.** `ENC`+`POOL`+`LN`+`APOS`: bert, nomic-bert(-moe), modern-bert, neo-bert, jina, eurobert, gemma-embedding; `ALIBI`: bloom, mpt, jais, baichuan-13B, refact; `XATTN`+`RELPOS`: t5/t5encoder (flan-t5-small); `DIFF`: dream, llada(-moe), rnd1; `ALTUP`+`LAUREL`: gemma3n; `LOOP`: nanbeige, hrm_text; spec-decode drafters; hyper-connection DeepSeek-V4/Kimi-K3/GLM-5 family (`HC` already built in Wave 1c) when checkpoints reach a practical size. The remaining one-off architectures in the Exotic group are low priority.

Out of scope for the text runtime: qwen3tts, pockettts, wavtokenizer-dec (audio/TTS decoders), and the image/audio towers of omni models unless a product need appears.

## 6. Qwen3.8-Next (`qwen4exp`) deep dive

Naming on the Hub: `Qwen/Qwen3.8-Flash-Next` is the 'Next' hybrid of the 3.8 generation; its config says `architectures: Qwen4ExpForConditionalGeneration`, `model_type: qwen4_exp(_text)`; llama.cpp arch `qwen4exp`. The dense `Qwen3.8-27B` is plain `qwen35` and already supported. `Qwen3-Coder-Next` (80B-A3B) is `qwen3_next` / `qwen3next`; `Qwen3.5/3.6-35B-A3B` are `qwen3_5_moe` / `qwen35moe`.

Config highlights (HF config.json, text part): 48 layers, hidden 2560, `full_attention_interval` 4 (3 gated-delta layers : 1 full-attention layer), 24 attention heads / 2 KV heads / head_dim 256, partial rotary 0.25, interleaved M-RoPE sections [11,11,10], rope theta 1e7, 512 routed experts top-10 with expert width 640 plus a shared expert (640), linear attention 16 key heads x128 / 48 value heads x128, conv kernel 4, vocabulary 248320, one MTP layer, max positions 262144. Q8_0 is 188 GB (about 200B parameters total), BF16 about 400 GB over 131 safetensors shards: **no small HF checkpoint exists**, so the HF side is config + tokenizer + `model.safetensors.index.json` plus a tiny-random checkpoint.

What is new compared with `qwen35` / `qwen3next` (read from src/models/qwen4exp.cpp):

| Feature | hparams / tensors | Needed in Sharplight |
|---|---|---|
| MoE FFN on every layer | `ffn_gate_inp`, fused `ffn_gate_up_exps` (or separate), `ffn_down_exps`, shared expert with scalar sigmoid gate `ffn_gate_inp_shexp` | `MOEHYB`, `SGATE` (Wave 1a) |
| Hyper-connections, 4 streams, low-rank 320 | per layer two HC modules (`hc_attn_*`, `hc_ffn_*`: norm [hidden,hc], down+inject merged [4*hidden -> 320+4], up [320 -> 4*hidden]); final head `hc_head_{norm,down,up}` replaces `output_norm`; residual state is [hidden, hc, T] | `HC` |
| QSA sparse-attention indexer on full-attention layers | `index_q_proj` [hidden -> 4*128], `index_k_proj` [hidden -> 128], `index_{q,k}_norm`; top-k budget 2048, compress ratio 4 (pooled keys, raw+pooled rows, tail always kept) | `IDX` |
| PLE n-gram hash embedding on one linear layer | GGUF `ple.layers`=[1] (HF `ple_layer_ids`=[2]), n-gram size 3, 8 heads per n-gram order -> 16 heads, per-head offsets/vocab sizes (~20M rows each) and 3 hash multipliers, `per_layer_tok_embd` flat [160, ~320M] Q5_1 = 38 GB, `embedding_length_per_layer_input`=160, `ple_key/value/norm_*`, `ple_conv1d` (k=4 over the 4 streams), conv history in the recurrent cache | `NGRAM` |
| Gated-delta layers | same as qwen35 but 48 value heads, merged `wqkv_gate` and `ssm_beta_alpha` tensors | supported op; mapping |
| Full-attention layers | `wq` = [q | gate] interleaved per head, QK-norm, M-RoPE | present (Qwen35Adapter) |
| MTP block | `eh_proj`, `enorm`, `hnorm` per stream, own HC head | done: `MtpDraftHead.BuildHyperConnected` (reads the trunk's residual streams before the final mixer, decode output `hidden_streams`) |
| Quantised weights | Unsloth UD-Q4_K_XL 111 GB (supported tensor types), UD-IQ4_XS 94 GB / UD-Q3_K_XL 90 GB (contain IQ3_XXS and IQ2_S tensors), smallest UD-IQ1_S 66 GB; the 38 GB n-gram table is its own tensor (Q5_1) | quant track Q for everything below Q4_K_XL |

HF checkpoint layout (from `model.safetensors.index.json`, 1658 tensors): the trunk lives under `model.language_model.*`, the vision tower under `model.visual.*`, MTP under `mtp.*` (31 tensors). Per layer: `attn_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}` and the same four for `mlp_hyper_connection`; `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,conv1d,A_log,dt_bias,norm,out_proj}` (separate projections, like Qwen3.5) or `self_attn.{q,k,v,o}_proj` + `{q,k}_norm` + `indexer.{index_qk_proj,q_layernorm,k_layernorm}` (fused indexer q/k projection); `mlp.gate`, **fused 3-D expert tensors** `mlp.experts.{gate_up_proj,down_proj}` (no per-expert tensors to stack), `mlp.shared_expert.{gate,up,down}_proj` and `mlp.shared_expert_gate`; one layer additionally `ple.{key_proj,norm_key,norm_query,norm_conv,conv1d}` and `ple.ple_embedding.{layer_multipliers,ngram_embedding.shard_0..127}` (the n-gram table is split into 128 shards that the importer must concatenate; llama.cpp stores one flat `per_layer_tok_embd`). Final `hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}` replaces `model.norm`. The GGUF side is the mirror image with merged `wqkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` tensors.

Recommended order: Wave 1a first (it is also what Qwen3.6-35B-A3B needs), then `HC` (self-contained graph feature, testable on tiny-random-qwen3.8-flash-next with the HF transformers reference), then `NGRAM`, then `IDX` with a dense masked fallback that reproduces top-k selection exactly (a model-quality-neutral approximation for context <= budget 2048, where the indexer selects every token anyway).

## 7. Multimodal projectors (mmproj)

llama.cpp `tools/mtmd/models/` implements these vision/audio front ends (file names = projector families). As of 2026-11-27 (llama.cpp HEAD b12798) llama.cpp knows 99 `clip.projector_type` values; Sharplight's mmproj importer (`ClipGgufMapping`) handles 25: `qwen2vl_merger`, `qwen2.5vl_merger`, `qwen3vl_merger` (incl. DeepStack), `gemma4v`, `gemma4uv` (#867; its audio half `gemma4ua` #882), `glm4v`, `paddleocr`, `deepseekocr`, `deepseekocr2`, `hunyuanvl`, `cogvlm`, `gemma3`, `idefics3` (#86), `lfm2` (#99), `pixtral` (#87), `internvl` (#100), `minicpmv4_6` (#101, see below), `minicpmv4_7` (#140, see below), `inkling2v` (#129, section 26), `kimivl` / `kimik25` / `kimik31` (#131, see below) and `llama4` (#130, see below) and `resampler` (#141, the older MiniCPM-V releases' perceiver resampler, see below) and `hy_v4_flash` (#127, see below). The remaining SigLIP / LLaVA-like tower is #109 (lfm3vl); bidirectional image attention (Gemma 3) is done (#98), Gemma 4's sliding-layer form too (#104); pixtral (#87), llama4 (#130) and kimivl / kimik25 / kimik31 (#131) are done; the 16 types added after 8ca5a80 are almost all audio generation (#16, #21) plus `hy_v4_flash` (#127, done; its text model is #83) and `inkling2v` (#85). The status column below predates several of those rows.

| Family | llama.cpp projector files | Used by | Status |
|---|---|---|---|
| Qwen vision | qwen2vl, qwen3vl (DeepStack), qwen3.5 merger (`qwen3vl_merger`) | Qwen2-VL/2.5-VL, Qwen3-VL(-MoE), Qwen3.5/3.6/3.8 | supported: qwen3_5, Qwen3-VL (DeepStack), Qwen2-VL (`qwen2vl_merger`) and Qwen2.5-VL (`qwen2.5vl_merger`, windowed attention) |
| SigLIP / LLaVA-like | siglip, llava, internvl, minicpmv, mobilenetv5 (Gemma 3n), gemma4v/uv, kimivl, kimik25, lfm3vl, step3vl, magevl, mimovl, youtuvl, ling3vl, exaone4_5, nemotron-v2-vl, granite4-vision | Gemma 3/4, SmolVLM, InternVL, MiniCPM-V, GLM-4.xV, Kimi-VL, LFM2-VL, Step3-VL | missing (ViT tower graph exists in VisionTowerGraph; per-family resamplers/mergers and preprocessing missing; **done**: paddleocr (SigLIP tower + mlp_AR projector), glm4v (patch norm, bicubic position grid, convolution merger, GLM projector), gemma3, idefics3, lfm2 (the siglip.cpp LFM2 branch), lfm3vl (#109), internvl (#100), minicpmv4_6 (#101), minicpmv4_7 (#140) and kimivl / kimik25 / kimik31 (#131) on the shared tower graph) |
| Pixtral | pixtral | Mistral-3 / Ministral-3 / Pixtral | supported (#87): Ministral 3 / Mistral Small 3.x with the patch merger; Pixtral-12B (no merger) verified (#132); safetensors `mistral3` towers too (#132), `llava` + pixtral (pixtral-12b) and real Ministral-3-3B / pixtral-12b safetensors verified (#206) |
| Llama 4 | llama4 | Llama 4 | supported (#130): the tower verified against transformers on Scout's mmproj; end to end with the text model not run |
| OCR / document | deepseekocr(2), paddleocr, dotsocr, dots3note, hunyuanvl, cogvlm | DeepSeek-OCR, PaddleOCR-VL, dots.ocr, HunyuanOCR, CogVLM | missing |
| Audio encoders | whisper-enc, conformer, voxtral-rt, qwen3a, granite-speech, parakeet, nemotron-transcribe, mimo-audio, lfm3a, gemma4a/ua, muse-spark-audio, nemotron-omni | Ultravox/Voxtral, Qwen3-Omni, Granite-Speech, Gemma 4 audio, ASR | missing (whisper/parakeet ONNX paths exist for ASR separately) |
| TTS / generation | chatterbox, pockettts, qwen3tts, soprano, drama3, sensenova-u1, yasa2 | speech/image generation | out of scope |
| Model-native | muse-glimmer, minimax-m3, deepseek4v | Meta Muse, MiniMax-M3, DeepSeek-V4 | missing |

**hy_v4_flash (#127, 2026-11-30).** Hy4-flash's vision tower as llama.cpp HEAD's converter writes it (`HYV4FlashVisionModel`, `vit.*` of
tencent/Hy4-flash): HunyuanVL's SigLIP-shaped trunk (LayerNorm with `rms_norm_eps`, tanh GELU as llama.cpp's `FFN_GELU`) on the learned
position grid of `max_image_size / patch_size` (class row dropped by the converter), resampled as llama.cpp does: half-pixel bilinear with the
scale factor (n + 0.1) / grid (`position_embedding.scale_offset` 0.1); the `rmsnorm_mlp_adapter` projector `mm.pre_norm` (RMS) → 2×2
convolution `mm.0` → exact GELU → 1×1 convolution `mm.2` to the text width → the newline column `v.image_newline` after every row (no output
projection, no boundary rows). The chat template writes `<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>`;
the pad expands to the rows. It belongs to the `latent_decoder` (the `hy_v4_flash` text GGUF), which now takes a tower with
hyper-connections and Engram and has M-RoPE: the VL files' `rope.dimension_sections` ([12, 10, 10, 0] in the release) become
`rope.sections` with `rope.sections_interleaved` and `rope.sections_extra_time` (llama.cpp reorders the stored interleaved pairs to NeoX
halves for its IMROPE kernel and feeds the time position to the fourth axis, so stored pair i takes IMROPE's axis of i and the leftover pairs
rotate by time); the decode graphs take positions [T, 4] (the attention and indexer-query rope read all four, everything else the time
axis). Image rows sit on the Qwen M-RoPE grid with the newline as column nx (the text continues at p + max(nx + 1, ny), as libmtmd's
`MTMD_POS_TYPE_MROPE`), skip the Engram modules (llama.cpp runs none for embedding batches) and enter the n-gram window as the image placeholder id
(`engram.media_token`, #483; see below). Verified with a tiny VL checkpoint (`mk_tiny_hy_v4_flash.py --vl`:
rope 16 with sections [4, 2, 2] so a leftover pair exists, 2-layer 32-wide tower on an 8×8 grid) against libmtmd at HEAD bf062c6 on CPU and
CUDA (`TinyHyV4FlashVisionTests`): image embeddings within 4e-4 relative rms on an aligned 128×96 image (libmtmd's CPU GELU reads an f16 table)
and 9e-4 on a 150×70 one resized to 160×64 (Pillow-style vs torch-style bicubic), and (before #483, with the pad id) the 16 greedy ids after
`The picture <image> shows` identical for both; dropping either Engram mask or the time axis of the leftover pairs changes them. The batching engine gives the
single-session ids (`BatchedMultimodalTests`). The sliding window counts rows (cache
indices: the last 512 rows with the row itself), also over an image (#477). That is what the other implementations do: the transformers pull request
50903 (`create_sliding_window_causal_mask` with the text row index, `kv_idx > q_idx - window`; Tencent's ms-swift finetune patch imports a transformers class of that name),
vLLM (`hy_v4_flash/nvidia/swa.py`, 612b02ef: `position = seq_len - (end - start) + row - start`, not the M-RoPE position) and SGLang
(`hunyuan_v4_flash.py`, 7f43eb06: `seq_len - 1`), and it fits the config's flash-attn `window_size` [511, 0]. llama.cpp deviates: its mask counts
M-RoPE time positions (an image's rows share one, so text after an image sees every image row plus a window of positions). With the window at 8
(`Sliding_window_counts_rows_of_the_image` patches the tiny GGUF) the CPU and llvmpipe Vulkan ids equal the transformers port's
(`hy_v4_flash_vl_hf_reference.py`; 16 ids of the aligned image, 5 of the resized one before a 0.004 tie), prefilled in one pass and in 5-row passes;
with window 64, which covers the whole test sequence, that script reproduces libmtmd's 16 ids of both images, so the window is the only
difference. Engram n-grams after an image (#483): image rows own no n-gram anywhere, but the text rows after one hash n-grams that reach back
into it. The transformers port (`build_ngram_tokens(input_ids)`, only the row itself masked), vLLM (`requires_raw_input_tokens`, 612b02ef
`engram_ops.py` `_ngram_hash_kernel`: the history maps the raw ids, `skip_ids` = pad, image and video ids only for the row's own buckets) and SGLang
(`_restore_visual_ids` puts `image_token_id` back into the history) hash the image placeholder id `image_token_id` (120120 in the release) there,
and every image row carries it, the newline columns too (transformers' `HYV4FlashProcessor` repeats `image_token` rows × (columns + 1) times, vLLM's
`get_replacement` likewise; `image_newline_token_id` 120121 is never used). The release's `lookup_table` (all four modules alike) maps 120120 to
91922 and the pad 1 to 1, so it differs from llama.cpp, whose embedding batches are null-token cells hashed as the pad id. Sharplight follows the
reference: the canonical key `engram.media_token` (HF: `image_token_id`; GGUF: the vocabulary's `<｜hy_image▁pad:opensource｜>`, which the converter
does not store as an id) makes the multimodal graph's image rows enter the n-gram window as that token's compressed id; packages without the key
keep the pad id. With it the tiny VL model's ids equal the transformers port with `--hash-image-ids` on the CPU for both images at window 64
(16 ids; libmtmd differs from the 3rd / 4th) and at window 8 (16 / 15 ids before a 0.016 tie). On CUDA (RTX PRO 4500 Blackwell, #486) every GPU case of `TinyHyV4FlashVisionTests` (GGUF and HF, one pass and 5- / 7-row passes, window 64 / 8 and the sparse budget-8 cases) gives the CPU's ids, none of the near ties (window 64 cos steps 2-4 at 0.032 / 0.029 / 0.016, sine step 11 at 0.047, window 8 cos step 4 at 0.066) flips, and `BatchedMultimodalTests` passes for `hy-v4-flash-vl-tiny` and `hy-v4-flash-vl-sparse-tiny`, so no pinned ids were truncated for the GPU. Vulkan was not run there (no NVIDIA Vulkan ICD; #486 follow-up); on NVIDIA Vulkan (RTX PRO 6000 Blackwell, driver Vulkan ICD, #548) all 25 cases of `TinyHyV4FlashVisionTests` give the CPU's ids too, none of these near ties flips, and `BatchedMultimodalTests` passes for `hy-v4-flash-vl-tiny` and `hy-v4-flash-vl-sparse-tiny` (#553), so no pinned ids are truncated for Vulkan either. Pooled indexer keys after an image (#478):
a pool rotates at the M-RoPE positions of its first token (llama.cpp's `pool_pos` from the cell's pos / `ext.y` / `ext.x`, transformers'
`indexer_position_ids`, SGLang's `rope_store`), not at its first cache row; cache rows and time positions part after an image (the text
continues at p + max(nx + 1, ny)) and image pools rotate their row / column pairs by their own axes. Each sparse layer of an M-RoPE model keeps
a position cache next to its indexer key cache (`layers.N.indexer_position_cache`, f32 [ctx, 1, 4]: the positions the `Rope` op saw, written
by a CacheWrite, so slots and paged blocks follow the keys), and `IndexerTopK` with `pool_rope_sections` / `pool_rope_interleaved` reads a
group's first row from it (CPU, Vulkan, CUDA; `SparseAttentionTests.IndexerTopKMRopePooledKeys` single / multi-sequence / paged). This only
matters in the sparse regime (context beyond `index_topk`, 2048 in the release). Checked on the tiny VL model with index_topk 8, window 256
(over the whole sequence, so the #477 difference does not enter) and an 87-token text after the image
(`Sparse_indexer_pools_rotate_at_their_M_RoPE_positions`, GGUF and HF, CPU, CUDA and NVIDIA Vulkan (#548), one pass and 7-row passes): the ids equal the transformers
port's (`hy_v4_flash_vl_hf_reference.py 256 --hash-image-ids --index-topk 8 --suffix ...`; 16 of the aligned image, 4 of the resized one before a
0.015 tie); without `--hash-image-ids` the port gives libmtmd's 16 ids for both images (`mtmd_greedy`, GGUF patched to top_k 8 / window 256), and
rotating the pools at their cache rows instead changes every id from the first. `BatchedMultimodalTests` runs the budget-8 GGUF through the
batching engine (paged slots, prefix-cache hits) against single sessions (passes on CPU, CUDA and NVIDIA Vulkan; the five
`SparseAttentionTests.IndexerTopKMRopePooledKeys` cases select exactly as the CPU on NVIDIA Vulkan too, #548). The Hugging Face import reads the `vit.*` tower
too (`HyV4FlashVisionHfMapping`, #480: the same keys as the mmproj entry, pixel bounds and statistics from `processor_config.json`'s
`image_processor`; a `projector_type` other than `rmsnorm_mlp_adapter` loads as text): the tiny checkpoint's safetensors give the GGUF's
embeddings bit for bit on CPU and the same ids, with the text keys flat or below `text_config` as in the release
(`HyV4FlashVisionImportTests`). **Real tower (#481).** The 441 BF16 `vit.*` tensors of tencent/Hy4-flash (revision 1e3e400; `fetch_hf_vision_tensors.py ... vit.`, 933 MB,
Tencent Hy License 1.0: redistribution allowed with the license and change notices, Section 10 binds recipients; artifact
`models/hy4-flash-mmproj-issue-481.tar.gz` carries them) convert with llama.cpp e89795bf7 `convert_hf_to_gguf.py --mmproj --outtype f16` (972 MB).
On llama.cpp's `test-1.jpeg` resized to 640×480 (15 rows of 20 + newline = 315 rows) and 630×470 (preprocessing resizes to the same grid):

| relative rms | vs libmtmd CPU (640×480 / 630×470) | vs transformers PR 50903, f32, same f16 weights, tanh GELU |
| --- | --- | --- |
| Sharplight CPU | 9.7e-4 / 2.4e-3 | 1.3e-4 / 1.6e-4 |
| Vulkan | 1.2e-3 / 2.4e-3 | 9.4e-4 / 9.8e-4 |
| CUDA | 1.2e-3 / 2.4e-3 | 9.2e-4 / 9.0e-4 |

The gap to libmtmd is libmtmd's (it is 9.8e-4 / 2.4e-3 from transformers: its CPU GELU table and torch-style resize). Resampling: transformers'
image processor resizes bicubically on purpose ("config has `resample=1`, but the original implementation never uses it") and Sharplight's
bicubic resize reproduces it. GELU: the config's `hidden_act` is "gelu" and transformers, vLLM and SGLang use it (exact), llama.cpp uses tanh
(`bias_activation_fusion`); Sharplight follows llama.cpp. Exact would move the rows 2.4e-2 / 1.2e-2 rms, within the IQ2 text model's noise
(section 26). **Decision (#584): tanh.** Tencent publishes no modeling code of its own (tencent/Hy4-flash at 1e3e400 and
github.com/Tencent-Hunyuan/Hy4-flash hold only `finetune/`, which imports PR 50903's classes and freezes the ViT by default, `freeze_vit=True`),
so the weights' activation follows from how they were trained. (1) The `vision_config` is a Megatron `TransformerConfig` dump
(`bias_activation_fusion`, `hidden_dropout`, `add_patchemb_bias`; `train_vl.py` calls the internal module `model.vit`), and Megatron-core's MLP
with `bias_activation_fusion` and `activation_func == F.gelu` calls `bias_gelu_impl` (`megatron/core/transformer/mlp.py`), whose
`fused_bias_gelu.py` is the tanh form ("this function is tanh approximation of gelu"), so "gelu" + fusion trained with tanh. (2) The tower is
adapted from SigLIP2-So400m-Patch16-Res512 (model card), which was pre-trained with tanh: big_vision's `MlpBlock` calls `nn.gelu(x)`
(`jax.nn.gelu(x, approximate=True)`), and transformers' `Siglip2VisionConfig` defaults to `gelu_pytorch_tanh` (google/siglip2-so400m-patch16-512's
config names none). The ports' exact GELU reads the config key literally; llama.cpp's reading matches the training. Not measured on a
higher-precision text model (none available; the difference is below the IQ2 file's noise). `HyV4FlashVisionTests` (files in
`~/models/gguf/Hy4-flash-AD-mrope`).

**gemma3 and idefics3 (#86, 2026-11-27).** `gemma3` (Gemma 3 4B/12B/27B): the SigLIP tower on the fixed `clip.vision.image_size` square (Pillow
bilinear resize), trunk post-norm `v.post_ln`, 4×4 average pooling (`merger.pool.scale` `mean`), the soft-embedding RMS norm `mm.soft_emb_norm`
(`vision.merger.pool_norm`) and `mm.input_projection` (stored [vision, text], transposed on import); the chat template's `<start_of_image>` is the
placeholder and expands to `<start_of_image>`, the 256 rows and `<end_of_image>` (llama.cpp's layout; transformers' processor adds `\n\n` on both
sides). The rows of one image attend to each other in the language model (`image_attention` = `bidirectional`, #98), as transformers' `token_type_ids`
mask and llama.cpp's non-causal image batch (`mtmd_decode_use_non_causal`) do: the multimodal graph's CachedAttention takes the
`InputRole.AttentionLookahead` input (row t also sees the next lookahead[t] rows of its pass; its window counts back from its own position, transformers' `window AND (causal OR block)` for Gemma 3 / 4),
the session ends a pass before an image that would not fit whole and fills the entries from the image spans, the batch decoder from each input's
embedding runs, and the engine keeps an image's rows in one prefill step where it can (`IBatchDecoder.BidirectionalMediaRows`). Passes without
image rows bind the input to one ignored entry and keep the usual attention kernels; passes with them run the flash kernels (`fa`, `fe`,
the native CUDA prefill kernel) with the per-row key limit `LOOKAHEAD` on the GPU, and the per-(head, query) kernel `main` for short passes and
the forms flash does not serve (#106, docs/benchmarks.md section 130). PaliGemma's bidirectional image + prompt prefix uses the same input (see **PaliGemma (#105)** below). Verified: the tiny
Gemma 3 vs transformers with `token_type_ids` (the reference changes the top logits by 0.03-0.06 against the causal one; CPU, Vulkan, CUDA, the
session and the batch decoder: `BidirectionalImageRowsTests`, `LookaheadAttentionTests`); gemma-3-4b-it Q4_K_M + mmproj-model-f16 on the moon-landing
test image, greedy, 64 tokens: CPU, Vulkan and CUDA give the same text; it follows llama-mtmd-cli (CPU build of 8ca5a80, which has the same
non-causal rule) through "The image is a vintage newspaper" and then words it differently ("front page of *The New York Times*, dated Monday" vs
"page from *The New York Times*, specifically the front page of a late edition dated Monday"); with causal image rows it already differed at
"newspaper clipping". Rechecked after #139 (#253, `SiglipVlVisionTests`, llama-mtmd-cli b11177 CPU, ggml-org Q4_K_M + mmproj-model-f16, 64 greedy
tokens of "Describe this image."): the divergence is preprocessing, not the tower or the text model. llama.cpp letterboxes the image into
896×896 (aspect kept, black bars, `PAD_CEIL` in `img_tool::resize`), transformers' Gemma3ImageProcessor and the engine stretch it. On the
stretched 640×488 image the engine shares llama.cpp's first 23 tokens ("… The image is a vintage newspaper") and then takes " front" where
llama.cpp takes " clipping" (teacher-forced on llama.cpp's tokens, 5 of 64 steps differ, by 2.3 logits at step 23; image embeddings 0.88
relative rms apart). Given llama.cpp's own letterboxed image (Pillow bilinear to 896×684, pasted at y = 106 on black: llama.cpp's embeddings
for it are bit-identical to those of the original) the embeddings agree within 5e-3 relative rms and the 64 tokens are identical to
llama-mtmd-cli's; with llama.cpp's embeddings fed into the engine's text model the teacher-forced steps all agree. The GPU cases (#295, RTX 4090,
Vulkan and CUDA with the default int8 prompt GEMMs) give the CPU's 64 tokens on both the letterboxed and the stretched image. **Gemma 4 (#104).** The `gemma4v` mapping sets `image_attention` = `bidirectional_sliding` unless the projection width is
E2B's (1536) or E4B's (2560): the rows of one image attend to each other in the sliding-window layers only, the full-attention layers stay causal
(transformers' `create_masks_for_vision_model` for `use_bidirectional_attention` "vision", which the 12B, 26B-A4B and 31B configs set and E2B / E4B
do not; llama.cpp's `mtmd_decode_use_non_causal` with `LLAMA_NON_CAUSAL_TYPE_SWA_ONLY`). The decoder graph gives the lookahead input to the
windowed layers only. Verified: a tiny Gemma 4 VL (sliding window 8, 12 image rows) vs transformers with `mm_token_type_ids` (the mask moves the
top logits by up to 1.6 against the causal one and by 0.2 against an all-layer mask; session and batch decoder, CPU and Vulkan:
`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`, `BidirectionalImageRowsTests`); the width rule (`SyntheticImporterTests`);
gemma-4-26B-A4B-it UD-Q4_K_S + mmproj-F16 on the moon-landing image resized to 912×672 (266 tokens), greedy, 64 tokens: CPU and Vulkan give
exactly llama-mtmd-cli's text (HEAD ed2153e70, CPU, thinking off in a template copy, `--image-max-tokens 280`; `Gemma4VisionTests`), while causal
image rows differ from the 4th token ("medium shot" for "full shot") and all-layer bidirectional rows on the CPU from the 12th.
**Gemma 4 unified (`gemma4uv`, #867).** Google's own gemma-4-*-it-qat-q4_0-gguf mmproj files carry an encoder-free tower (llama.cpp's
`clip_graph_gemma4uv`, b11177): no transformer blocks; 48×48 patches (`clip.vision.patch_size` 16 times the pooling kernel 3, the projector's
`PatchScale`) of the pixels in [0, 1], LayerNorm `v.patch_norm.1` (canonical `vision.patch_input_norm`, a norm of the raw patch rows) → `v.patch_embd`
with bias → LayerNorm `v.patch_norm.2` → the x / y position tables → LayerNorm `v.patch_norm.3` (`vision.pre_norm`), torch's default eps 1e-5, then
a weightless RMS norm (the file's 1e-6) and `mm.input_projection` (bf16); merge size 1, the 280-token fit-budget resize of `gemma4v`, the same
`<|image>` / `<image|>` frame and `bidirectional_sliding` image rows (llama.cpp makes every `gemma4uv` image batch non-causal). The audio half
(`gemma4ua`, #882) is chat audio input, see "Gemma 4 unified audio chat" below. Verified on gemma-4-12b-it-qat-q4_0 (`Gemma4UnifiedVisionTests`,
CPU): the tower vs a float64 numpy port on the mmproj's weights (`tests/Sharplight.Vision.Tests/tools/gemma4uv_reference.py`) at 1.1e-6 relative
rms, vs libmtmd 1.2e-3 (libmtmd's bf16 projection; the numpy port is 1.2e-3 from it too), and 48 greedy tokens on the 912×672 moon image identical
to `mtmd_greedy.c` (285 prompt rows on both); on Metal (Apple M6, #881) the tower is 1.5e-4 from the numpy port and 1.25e-3 from libmtmd,
and the 48 greedy tokens are identical too (teacher-forced: no step prefers another token); on CUDA and Vulkan (RTX PRO 6000, #883) the
tower is 1.53e-4 from the numpy port and 1.25e-3 from libmtmd (max |diff| 8.4e-3 / 7.3e-2; the GPU bounds are 1e-3 / 2.5e-3), and the 48 free-running
greedy tokens are identical on both providers (teacher-forced: no step prefers another token, so no `GpuNearTies` allowance); a tiny synthetic file in `Gemma4UnifiedTowerTests`. `idefics3` (SmolVLM / SmolVLM2): images are
resized (Lanczos) so the longer side is `clip.vision.preproc_image_size` (default 4 · image_size, transformers' `size.longest_edge`), then to
whole tiles of `clip.vision.image_size`, cut into a tile grid plus an overview; every view is one attention window of the tower
(`VisionParameters.TileSize`), pixel shuffle (`clip.vision.projector.scale_factor`) and the linear `mm.model.fc`; the prompt layout is the
processor's (`<fake_token_around_image><row_r_col_c>` per tile, newlines between tile rows, `\n\n<fake_token_around_image><global-img>` before the
overview). Verified: tiny checkpoints vs transformers (`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers` with tiny-random-gemma3-vl and
tiny-random-idefics3: embeddings 2e-7 / 4e-7 relative RMS, logits, greedy and, for Idefics3, the processor's expanded prompt; CPU and Vulkan),
preprocessing vs transformers' PIL processors (`SiglipVlPreprocessTests`: same tile grids, pixels within one 8-bit step; both run Pillow 11+'s
resize pass order, `resize.pass_order` `pillow`, which runs some resizes vertical pass first), and SmolVLM-256M-Instruct (f16 text GGUF and mmproj converted at llama.cpp
HEAD) whose 60-token greedy description of the test image is identical to llama-mtmd-cli's on the CPU and the GPU; still identical after
#139's pass order (#253, `SiglipVlVisionTests`: mmproj converted at 98cc730cc with `preproc_image_size` 2048, 4×4 tiles + overview = 1088
image rows, llama-mtmd-cli b11177 CPU; checked on the CPU and, with #295, on an RTX 4090 with Vulkan and CUDA; assets: artifact `models/siglip-vl-issue-253.tar.gz`, the gemma GGUFs from ggml-org/gemma-3-4b-it-GGUF). The ggml-org SmolVLM mmproj
predates `preproc_image_size`; llama.cpp then slices it differently from transformers, Sharplight keeps transformers' longest edge.

**PaliGemma (#105, 2026-11-27).** The Hugging Face `paligemma` import reads the SigLIP tower (`vision_tower.vision_model.*`, or `model.vision_tower.*`
as transformers 5 saves it: patch convolution, learned positions of (image_size / patch)² rows, pre-norm tanh-GELU blocks, `post_layernorm`) and
the linear projector with bias (`multi_modal_projector.linear` → `vision.merger.out`) on the fixed square of `preprocessor_config.json`'s `size`
(Pillow bicubic, mean / std 0.5). transformers 4.x divided the projected rows by √hidden and Gemma's embedding scale multiplied them back; transformers 5
inserts them unscaled: either way the language model sees the projector's output. `image_attention` = `prefix`: the prompt assembly puts the
images' rows before every text row (PaliGemmaProcessor: image tokens, `<bos>`, prompt, `\n`) and makes the whole prompt one bidirectional block
(transformers' `token_type_ids` 0 for every prompt row), the generated rows stay causal. The block includes text rows, so it travels as an explicit
per-row lookahead: `MultimodalPrompt.Lookahead` (session; a pass ends before a block that would not fit), `SequenceInput.Lookahead` (batch decoder) and
`GenerationRequest.PromptLookahead` (engine: `PromptLayout` slices it per input, prefill chunks end before a block, and a content key over the
block's tokens and media is part of the prefix-cache key of every KV block inside it, since every row of the prefix depends on all of it). Checkpoints
without a chat template get PaliGemma's prompt format as one (`PaliGemmaHfMapping.PromptTemplate`: `<bos>`, the user text with an `<image>` per image
part, `\n`). PaliGemma 2 keeps Gemma 2's final logit soft cap (transformers 5 applies it; the earlier import removed it, which changes no greedy
choice). Verified: tiny PaliGemma and PaliGemma 2 (`mk_tiny_paligemma.py paligemma-vl / paligemma2-vl`, 16 image rows) vs transformers with
`token_type_ids` (the prefix moves the top logits by up to 11 against the causal eager path), tower embeddings within 1e-6, top logits and 16 greedy
tokens on the session path, the batch decoder next to a text sequence, and the engine (two prompts with the same image never share cached blocks,
a repeated prompt does), CPU, Vulkan and CUDA (`TinyQwenVlImageTests`, `PrefixImagePromptTests`); paligemma-3b-mix-224 (f32, the ungated mirror
fal/paligemma-3b-mix-224) on the moon-landing image, "caption en" and "answer en what is written in the headline of this newspaper?": greedy tokens
identical to transformers fp32 with `token_type_ids` ("a copy of the new york times with the headline men walk on moon." / "men walk on moon") on
the CPU, session and engine; its bf16 copy (the f32 files do not fit the 24 GB RTX 4090 next to the desktop) against transformers on the same bf16
weights on CPU, Vulkan and CUDA (`PaliGemmaVisionTests`). Catalog entry `paligemma-3b-mix-224` (#149): the f32 files of the fal mirror, which is google's gated repository at the same commit.
**Long prefixes (#148).** A block's rows need the K/V of all its rows in every layer, so the prefix is never split: a prefix model's rows per
pass (`LlmModel.BatchTokens`) are at least `PrefixPassRows`, one image's rows plus `LlmModel.PrefixTextRows` (512; 768 for the 224² releases,
1536 for 448², 4608 for 896²), also over a smaller `MaxBatchTokens`; the engine takes a block that starts its chunk whole, beyond the prefill
chunk if the step has room, and otherwise waits for a step that has; a prefix longer than a pass fails (`InvalidOperationException` in the
session, `invalid_request` at submission) instead of giving wrong logits. In sliding-window layers (PaliGemma 2, window 4096) a prefix row sees
the whole prefix even where it reaches back beyond the window: transformers' PaliGemma overlays the block on the windowed causal mask,
`(causal AND window) OR block` (Gemma 3 / 4 window the block too), so the prefix layers' CachedAttention carries `lookahead_block` (kernels
`LOOK_BLOCK`: the block's first row by a binary search over the non-decreasing row limits). Fixed-square towers compile for their own square
(4096 tokens for 896²) whatever the default image token bound. Verified: `LookaheadAttentionTests` with blocks longer than the window with and
without `lookahead_block` (CPU oracle vs a direct computation, Vulkan and CUDA vs the CPU, the native CUDA kernel included); a tiny PaliGemma 2
with window 8 < its 16 image rows (`mk_tiny_paligemma.py paligemma2-vl-window`) vs transformers with `token_type_ids` (session, batch decoder,
engine with 8-row prefill chunks; CPU, Vulkan); paligemma2-3b-mix-448 (google's release is gated: mlx-community/paligemma2-3b-mix-448-bf16
turned back into a transformers checkpoint by `convert_mlx_paligemma.py`, 1024 image rows, so the CPU's 512-row passes are raised to 1536) on
the moon-landing image, greedy tokens identical to transformers fp32 on the same bf16 weights with `token_type_ids` on the CPU and Vulkan,
session and engine ("a copy of the new york times from july 11, 1969." / "men walk on moon"; `PaliGemmaVisionTests`; its tokenizer does not
add `<bos>`, the template writes it). 896² releases are not verified (no ungated full-precision copy).

**lfm2 (#99, 2026-11-27).** LFM2-VL (`clip.projector_type` `lfm2`, the LFM2 hybrid language model, canonical `hybrid`, which now takes a vision
tower): a SigLIP 2 NaFlex tower whose 16×16 learned position grid is resampled to every view with PyTorch's antialiased bilinear interpolate
(`position_embedding.interpolation` `bilinear_antialias`: dense per-patch weights over the grid, one product with the table), trunk post-norm
`v.post_ln`, pixel unshuffle (`clip.vision.projector.scale_factor`), the LayerNorm `mm.input_norm` (eps 1e-5, `vision.merger.merged_norm`) and the
MLP `mm.1` / `mm.2` with exact GELU (transformers' `gelu`; llama.cpp runs the tanh form, the trunk's GELU is the tanh one in both). Preprocessing
(Lfm2VlImageProcessor, `tile.layout` `lfm2`): smart resize within 64..256 image tokens (llama.cpp's fixed bounds), or, for an image whose area
exceeds 2 · max (`clip.vision.preproc_max_pixels_tolerance`), the grid of 2..10 tiles of 512 px (`preproc_min_tiles` / `preproc_max_tiles` /
`preproc_tile_size`) closest to its aspect ratio plus the smart-resized thumbnail; every view, of its own size, is one attention window. The resize
filter is `clip.vision.image_resize_algo`; files without it (LiquidAI's published mmproj) resize bilinearly as llama.cpp does, transformers'
processor is bicubic. Prompt: `<|image_start|>`, per tile `<|img_row_r_col_c|>` and its 256 rows, `<|img_thumbnail|>` and the thumbnail's rows,
`<|image_end|>`; an untiled image is only its framed rows. Verified: tiny-random-lfm2-vl vs transformers
(`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`: a 2×1 tile grid and a 96×32 thumbnail whose 2×6 patch grid resamples the position grid
down and up; embeddings 6e-7 relative RMS, logits, greedy and the processor's expanded prompt; CPU and Vulkan), preprocessing vs transformers'
torchvision processor of LFM2-VL-450M (`SiglipVlPreprocessTests`: same grids and view sizes for six images up to 10 tiles, pixels within two 8-bit
steps; mmproj converted at llama.cpp HEAD, which writes the resize and tiling keys), and LFM2-VL-450M (Q8_0 and F16 with the published F16 mmproj):
60 greedy tokens identical to llama-mtmd-cli on the test image and on a 1600×1100 enlargement (6 tiles + thumbnail, 1806 prompt rows), CPU and
GPU. LFM3-VL's `lfm3vl` is its own tower (#109, below).

**lfm2_vl safetensors (#110, 2026-11-27).** The Hugging Face importer reads `Lfm2VlForConditionalGeneration` checkpoints (`model_type`
`lfm2_vl`, `Lfm2VlHfMapping`) into the same canonical `hybrid` model with tower: the text model through `Lfm2HfMapping` (`model.language_model.*`),
the SigLIP 2 tower `model.vision_tower.vision_model.*` (the patch embedding, a Linear over (row, column, channel) patches, permuted to the
canonical (channel, row, column) kernel like llama.cpp's converter; the position table widened to f32 for the dense antialiased resample; the
unused pooling head dropped), the projector `model.multi_modal_projector.{layer_norm, linear_1, linear_2}` → `vision.merger.{merged_norm, up, down}`,
and the tiling / preprocessing keys from `preprocessor_config.json` (config.json's copies as fallback): `tile_size`, `min_tiles` / `max_tiles`
(`do_image_splitting` false → no tiles), `max_pixels_tolerance`, `use_thumbnail`, `min_image_tokens` / `max_image_tokens` → min/max pixels (the
model's own bounds, 64..256 for the Hub checkpoints), `resample` (3 = bicubic), mean / std; `use_image_special_tokens` false is rejected. Verified:
`Tiny_qwen_vl_image_prompt_matches_transformers` with hf/tiny-random-lfm2-vl (embeddings 6e-7 relative RMS, logits, greedy, expanded prompt; CPU
and Vulkan), `SiglipVlPreprocessTests` `hf:LFM2-VL-450M` (the six preprocessing cases from the safetensors config) and
`Lfm2VlCheckpointTests` (LFM2-VL-450M bf16 safetensors vs the F16 GGUF + HEAD mmproj on a 1024×640 image, 2 tiles + thumbnail: embeddings 4e-6
relative RMS, the same 24 greedy tokens, CPU).

**lfm3vl (#109, 2026-11-27).** LFM3-VL (`clip.projector_type` `lfm3vl`, the LFM3 hybrid language model, canonical `hybrid`): not SigLIP but
LFM3-VL's own RMS-norm tower. Two patchifier kernels (`v.patch_embd.weight` / `.1`, a still image fills both temporal slices; stored f16 by the
converter), the RMS norm `v.embedding_norm` (`vision.patch_norm`), no position table; layers are either gated depthwise-convolution blocks
(`v.blk.i.conv2d_in_proj` → [a | b | c], a·c convolved with the 3×3 depthwise `conv2d_spatial` over the patch grid with zero padding, times b,
`conv2d_out_proj`; canonical `conv_layers` / `conv.kernel_size`, weights `conv.in_proj` / `conv.spatial` [k², hidden] / `conv.out_proj`) or grouped-query
attention (`clip.vision.attention.head_count_kv` → `head_count_kv`) with per-head q/k RMS norms and the Qwen2-VL axial 2-D rope (base 1e6); gated
SiLU MLP, no trunk post-norm; the projector `mm.input_norm` (LayerNorm per patch, eps 1e-6, `vision.merger.norm`) → 2×2 merge → `mm.0` → exact GELU →
`mm.2`. The convolution reads its k² neighbours through the graph input `conv_neighbors` [N, k²] (rows of the merge-window-ordered patches, N = the
zero row; `VisionPreprocessor` fills it from the positions), so the patches keep merge-window order and no permutation is needed before the merger.
Preprocessing: the Qwen2-VL smart resize within the file's `clip.vision.image_min_pixels` / `image_max_pixels` (65536..16777216 for LFM3-VL-2B,
64..16384 tokens), `image_resize_algo` bicubic. Prompt: the chat template frames `<|image|>` with `<|vision_start|>` / `<|vision_end|>` itself; the
image rows take the next positions like text. Verified: tiny-random-lfm3-vl vs transformers (`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`,
160×96: embeddings 8e-7 relative RMS, logits, 16 greedy tokens; CPU and Vulkan), preprocessing vs the release's torchvision Lfm3VlImageProcessor
(`SiglipVlPreprocessTests` `LFM3-VL-2B`: six sizes, pixels within two 8-bit steps), and LFM3-VL-2B (`Lfm3VlVisionTests`, the moon image at
640×480 = 300 rows) against the release's own modeling code in fp32: embeddings 1e-5 relative RMS (CPU; 2e-3 Vulkan), the logits of the image prompt
and of 64 teacher-forced steps within 1e-4 (CPU; 2e-2 Vulkan), and 64 greedy tokens identical for the F16 and the Q8_0 file on CPU and Vulkan.
llama-mtmd-cli (HEAD ed2153e70, F16 and Q8_0) agrees for the first ~30 tokens and then continues ", laid flat against a white background" where
the reference prefers "." by more than 0.6 logits. References: transformers 5.24.1's own `lfm3` / `lfm3_vl` classes drift from the release code by
~0.1 logits once a prompt exceeds the 256-row sliding window (llama.cpp and Sharplight agree with the release code to 1e-3 on a 374-token text
prompt), and `generate` applies generation_config.json's repetition_penalty 1.1, so `lfm3vl_reference.py` runs the release code with
`trust_remote_code` and greedy by full forward passes (its cached decode does not run under 5.24). Video
(`MTMD_VIDEO_TEMPLATE_LFM3*`) is out of scope.

**lfm3_vl safetensors (#155, 2026-11-28).** The Hugging Face importer reads `Lfm3VlForConditionalGeneration` checkpoints (`model_type` `lfm3_vl`,
`Lfm3VlHfMapping`) into the same canonical `hybrid` model with tower as the `lfm3vl` mmproj: the text model through `Lfm2HfMapping` as `lfm3`
(`model.language_model.*`); the tower `model.vision_tower.*`: `patchifier.weight` (or transformers' `patch_embed.weight`) [hidden, 3·2·16·16] is
already the canonical (channel, frame, row, column) kernel, `embedding_norm` → `vision.patch_norm`, per layer `operator_norm` / `ffn_norm` →
`input_norm` / `post_attention_norm`, `feed_forward.w1/w3/w2` → `mlp.gate/up/down`, `self_attn.{q,k,v,out}_proj` and `{q,k}_layernorm` →
`attention.*`, `conv.in_proj` / `conv.out_proj` as they are and `conv.spatial_conv` [hidden, 1, 3, 3] → `conv.spatial` [9, hidden] (f32); the
projector `model.multi_modal_projector.{layer_norm, linear_1, linear_2}` → `vision.merger.{norm, up, down}` (LayerNorm, eps
`projector_layer_norm_eps`, exact GELU). Keys: `conv_layers` from `vision_config.layer_types` ("conv"), `head_count_kv` from
`num_key_value_heads`, q/k norms, rope base from `rope_parameters.rope_theta`, merge `downsample_factor`; preprocessing from
`preprocessor_config.json`, else `processor_config.json`'s `image_processor` (the release has only that): `size.shortest_edge` /
`longest_edge` → min / max pixels (defaults 65536 / 16777216), `resample` (3 = bicubic), mean / std. Other layer types, kernel sizes or
activations are rejected. Verified: `Tiny_qwen_vl_image_prompt_matches_transformers` with hf/tiny-random-lfm3-vl (embeddings 8e-7 relative RMS,
logits, greedy; CPU and Vulkan) and `Lfm3VlCheckpointTests` (LFM3-VL-2B bf16 safetensors vs `reference_moon.json`: embeddings 1.2e-5 relative
RMS on the CPU, 2e-3 on Vulkan, the 64 greedy tokens of the image prompt identical on both).

**pixtral (#87, 2026-11-27).** Mistral 3 / Ministral 3 / Pixtral (`clip.projector_type` `pixtral`, the `mistral3` or `llama` text model, canonical
`decoder`): patch convolution without bias, the RMS pre-norm `v.pre_ln` (`vision.patch_norm`), RMS-norm blocks with the gated SiLU MLP, no position
table and the 2-D rotary embedding in llama.cpp's layout (`rope.layout` `interleaved`: adjacent rotation pairs, the first head_dim/4 pairs by the row
with base^(-4i/d), the others by the column with the odd frequencies base^(-(4i+2)/d); the converter permutes transformers' q/k rows into it, Mistral's
native format already has it). With `clip.vision.spatial_merge_size` (Mistral 3) the RMS norm `mm.input_norm` per patch and the m×m merger
`mm.patch_merger` (torch `unfold` order (channel, row, column), transposed on import; quantized files read their input in that order through
`WeightInfo.InputOrder`), then `mm.1` → exact GELU → `mm.2`. The `[IMG_BREAK]` embedding `v.token_embd.img_break` (`vision.merger.row_separator`)
follows every image row but the last (`merger.row_separator.last` false) and `[IMG_END]` closes the image. The embedding width is `mm.2`'s row count
(Ministral's file stores an unrelated `projection_dim` 9216). Preprocessing follows llama.cpp: the smart resize (bicubic) within 8..1024 merged tokens
(transformers' processor instead fits the longest edge into 1540 px, up to 3025 tokens) — llama.cpp letterboxes into the rounded size (PAD_CEIL),
Sharplight resizes directly like transformers, so only images whose sides are already multiples of patch·merge give identical pixels.
Verified: tiny-random-mistral3-vl vs transformers (`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`, a 64×48 image: embeddings with the break
rows 5e-7 relative RMS, logits, greedy and the processor's expanded prompt, CPU and Vulkan) and Ministral-3-3B-Instruct-2512 (Q8_0 + the BF16 mmproj,
llama.cpp's test image at 644×476): 64 greedy tokens identical to llama-mtmd-cli (HEAD b12798) on the CPU and the GPU (`MinistralVisionTests`). The
GGUF decoder mapping (`DecoderGgufMapping`, so `mistral3` and every other llama-family file with YaRN) had read `rope.scaling.yarn_log_mul` instead
of llama.cpp's `rope.scaling.yarn_log_multiplier` and so scaled YaRN's cos/sin by 1 + 0.1·ln(factor) instead of the mscale ratio (1 for Ministral 3);
fixed with #87 (`llama4` is #130, below).

**Mistral 3 safetensors and Pixtral-12B (#132, 2026-11-28).** `Mistral3VisionHfMapping` imports the Pixtral tower of
`Mistral3ForConditionalGeneration` (`mistral3` with a `vision_config` of model type `pixtral`; `model.vision_tower.*` / `model.multi_modal_projector.*`
or the older unprefixed names) onto the same canonical tower: `patch_conv` as the patch kernel, `ln_pre` → `vision.patch_norm`, the layers'
attention_norm / ffn_norm / gated feed_forward / attention q,k,v,o, the projector's `norm`, `patch_merger.merging_layer` (transposed out of the unfold
order like the GGUF one) and `linear_1` / `linear_2`. q and k rows are permuted per head from transformers' rotate-half order into the `interleaved`
layout (llama.cpp's `LlamaModel.permute`); the `[IMG_BREAK]` row is the text embedding row of that token (id from tokenizer.json). Preprocessing
follows transformers' PixtralImageProcessor (`resize.mode` `longest_edge`: shrunk to `size.longest_edge`, sides floored, then rounded up to whole
merge units; an image above the encoder's token bound, 1024 tokens unless `ImageTokens.MaxTokens` is raised, is then scaled down like the smart
resize), so it differs from the mmproj path (llama.cpp's 8..1024-token smart resize) for images that need resizing. Verified:
tiny-random-mistral3-vl vs transformers (`Tiny_qwen_vl_image_prompt_matches_transformers`: embeddings 5e-7 relative RMS, logits, greedy, CPU and
Vulkan) and `Target_size_matches_the_reference_pixtral_resize`. Pixtral-12B through the GGUF entry (ggml-org/pixtral-12b-GGUF Q4_K_M + F16 mmproj: patch 16, no merger, LLaVA
projector with biases) on llama.cpp's test image at 512×384 (`PixtralVisionTests`): image embeddings 3.4e-3 relative RMS from libmtmd's (its f16
activation rounding), 64 greedy tokens identical to llama-mtmd-cli (HEAD 15fcfc735, CPU). That needed a tokenizer fix: the GGUF has no
`tokenizer.ggml.add_bos_token`, and llama.cpp's default for the `pixtral` / `tekken` pre-tokenizers is BOS, which the engine's preset lacked (without
BOS the 8th token flipped).

**LLaVA + Pixtral safetensors and real Pixtral towers (#206, 2026-11-29).** `LlavaPixtralHfMapping` imports `LlavaForConditionalGeneration`
(`llava`) with a `vision_config` of model type `pixtral` (mistral-community/pixtral-12b): the Mistral (or Llama) text model of `DecoderHfMapping` from
`language_model.model.*` / `language_model.lm_head.*` (or transformers 5's `model.language_model.*` / `lm_head.*`) and the tower of
`Mistral3VisionHfMapping` (merge 1, no projector norm, `linear_1` → `projector_hidden_act` → `linear_2` with biases; `[IMG_BREAK]` the text embedding
row). Other LLaVA towers (CLIP) and `vision_feature_select_strategy` `default` are refused. pixtral-12b's config.json leaves most sizes at their
class defaults, so `vision_config` falls back to `PixtralVisionConfig`'s (width 1024, 24 layers, 16 heads, ffn 4096, 3 channels) and a `mistral`
`text_config` to `MistralConfig`'s (`HfConfig`'s nested text defaults: 32 heads, SiLU, untied embeddings, ...). References:
`tools/pixtral_hf_reference.py <dir> <png> <out>` (transformers 5.24 with float32 activations on the checkpoint's bf16 weights, Linear weights upcast
per call, so the 12B fits in ~30 GB; writes the image rows with the `[IMG_BREAK]` rows as `.bin` and the prompt / greedy as `.json`). Verified:
tiny-random-llava-pixtral (`mk_tiny_llava_pixtral.py`, pixtral-12b's tokenizer; `Tiny_qwen_vl_image_prompt_matches_transformers`: embeddings 4e-7
relative RMS, logits and 16 greedy tokens, CPU and Vulkan on llvmpipe) and, in `PixtralHfVisionTests` (CPU): pixtral-12b BF16 on the moon image
at 512×384 (791 rows: embeddings 4.5e-6 relative RMS, all 64 greedy tokens equal to transformers; the GGUF Q4_K_M path writes "related to space
exploration" where both say "in space exploration", quantization) and Ministral-3-3B-Instruct-2512-BF16 (`mistral3`, the first real Mistral 3
safetensors tower) on llama.cpp's test-1.jpeg resized to 644×476 (23 × 17 merged tokens + 16 breaks: embeddings 1.3e-5 relative RMS, 48 greedy
tokens equal). Assets (references, images, the tiny checkpoint): artifact `models/pixtral-hf-refs-issue-206.tar.gz` (into `~/models/hf`; the
checkpoints themselves come from the Hub; the Hub now redirects `mistral-community/pixtral-12b` to `mistral-experimental/pixtral-12b`).
On an RTX 4090 (#286, `SHARPLIGHT_TEST_PROVIDER=vulkan|cuda`), relative RMS of the embeddings and greedy tokens equal to transformers:

| Checkpoint | Vulkan | CUDA |
|---|---|---|
| tiny-random-llava-pixtral | 3.9e-7, 16 of 16 | 3.9e-7, 16 of 16 |
| Ministral-3-3B-Instruct-2512-BF16 | 4.9e-3, 48 of 48 | 2.7e-3, 48 of 48 |
| pixtral-12b BF16 | 4.0e-3, 64 of 64 | 2.5e-3, 64 of 64 |

pixtral-12b's text model (23.1 GiB of weights and state) does not fit a 24 GB card next to the tower, so 38 of its 43 placement groups ran on
the GPU and the last 5 on the CPU (the tower entirely on the GPU); the test does this only after the placement without a fallback has failed. The
test's GPU limits are 1e-2 and a near tie below 0.1 at step 16 or later.

Entirely on one GPU (#498, 2026-12-01, RTX PRO 6000 Blackwell 96 GB, driver 610.57; no fallback device, the placement without one succeeded, i.e. no
"Offloading the rest to the CPU"; device memory over the test class peaked 25.5 / 25.7 GiB above the idle level):

| Checkpoint | Vulkan | CUDA |
|---|---|---|
| Ministral-3-3B-Instruct-2512-BF16 | 5.5e-3, 48 of 48 | 3.9e-3, 48 of 48 |
| pixtral-12b BF16 | 6.3e-3, 64 of 64 | 4.2e-3, 64 of 64 |

The embeddings are further from the reference than on the RTX 4090. That is not a later change: #286's commit (bef40069) gives the same figures to
all printed digits on this card. The tower ran entirely on the GPU on both machines, so it is not the offload either; the cause was not traced further.

**kimivl / kimik25 / kimik31 (#131, 2026-11-27).** MoonViT, the tower of Kimi-VL-A3B (`kimivl`, text `deepseek2`), Kimi K2.5 (`kimik25`, text
`deepseek2`) and Kimi K3.1 (`kimik31`, text `kimi-k31`), all on the canonical `latent_decoder`, which now takes a vision tower (primary or `mmproj`
source, `decode_multimodal` graph, one position axis through `Qwen35Multimodal`). The tower: patch convolution, a learned 64×64 position grid resampled
to the image (`bicubic` as `F.interpolate` for Kimi-VL / K2.5, `bilinear_half_pixel` for K3.1; K2.5 / K3.1 files store it as [H, W, hidden]),
pre-norm blocks with the GELU-tanh MLP and 2-D rotary embedding, the trunk norm `v.post_ln`, then the 2×2 merge in row-major window order. Kimi-VL /
K2.5: LayerNorm `mm.input_norm` per patch (eps 1e-5), `mm.1` → exact GELU → `mm.2`; K3.1: RMS norms everywhere, no biases, attention
`head_count·head_dim` wide (`clip.vision.attention.head_dim`, 12 × 128 for a 1024-wide trunk; canonical `head_dim`) and patchmergerv2 (`mm.1` → exact
GELU → `mm.2` → RMS norm `mm.post_norm`, eps 1e-5). The rope: MoonViT rotates complex pairs that alternate between the column and the row (pair 2j by
the column, 2j + 1 by the row, base^(-4j/head_dim)); llama.cpp's K2.5 / K3.1 converter permutes q / k into its split layout (`rope.layout`
`pairwise`), its Kimi-VL converter does not, so `kimivl` files take the new layout `alternating`. Preprocessing (`resize.mode` `navit`, MoonViT's
navit_resize_image / KimiVLImageProcessor): no resize below the patch limit (max_pixels / 14²: 4096 patches for Kimi-VL-A3B-Instruct, whose files
store no limit; Kimi-VL-A3B-Thinking-2506's processor allows 16384; K2.5 16384 and K3.1 65536 from `clip.vision.image_max_pixels`) and 512 patches per
side, otherwise a truncating PIL-bicubic down-scale, then black padding on the right and bottom to whole 28-pixel units. The processor limits content
patches, the padding adds whole rows and columns of merged tokens, so navit towers are compiled for twice the image token limit
(`VisionParameters.PaddedTokenBound`). Prompt: the chat templates write `<|media_start|>image<|media_content|><|media_pad|><|media_end|>` (Kimi-VL)
or `<|media_begin|>…` (K2.5) themselves; `<|media_pad|>` expands to the rows. K3.1 (#167, mmproj keys `image_placeholder` /
`image_prompt` `kimi_k31`): Kimi K3's template writes the plain text `<|kimi_image_placeholder|>` for an image (no token of its own), which the
prompt text has replaced by `<|media_pad|>` before tokenization (`VisionParameters.WithImageTokens`, in `ModelService` and `Generator`); the
placeholder then becomes `<|media_begin|>`, the tokens of `image WxH` (the original image size, `PreprocessedImage.OriginalWidth` / `OriginalHeight`,
tokenized on its own through `MultimodalContext.EncodeText`), `<|media_content|>`, the rows, `<|media_end|>`, as kimi_k3_processor.py's
`make_image_prompt` and libmtmd's `has_prompt_img_size` do; a `<|media_begin|>…<|media_content|>` frame and `<|media_end|>` already around
`<|media_pad|>` are replaced. Verified (`KimiK31PromptTests`): the layouts equal libmtmd's chunks for one and two images (`mtmd_prompt_ids.c`, llama.cpp
HEAD 15fcfc735) and the greedy ids of the tiny K3.1 tower + K2.5 text pair equal `mtmd_greedy.c`'s.
Hugging Face import (#168, `KimiVlHfMapping` for `kimi_vl` / `kimi_k25`, the K3.1 tower inside the `kimi_k31` text mapping, both through
`KimiVisionHfMapping`): the published checkpoints keep MoonViT's complex-rope row order in `wqkv` (Kimi-VL and K2.5 alike, as llama.cpp's Kimi-VL
converter does), so they import as `alternating` without a permutation; transformers 5.24's native `kimi_k25` names
(`model.vision_tower.layers.N.attn.{q,k,v}_proj`, `model.mm_projector.{in_proj,out_proj}`) carry q / k rows permuted by `PermuteForRope`
(rotate-half per head, neither `pairwise` nor `alternating`), which the importer permutes back. The patch limit comes from `in_token_limit`
(Kimi-VL's preprocessor_config.json, 4096 Instruct / 16384 Thinking-2506) or `media_proc_cfg.in_patch_limit` / `patch_limit_on_one_side`
(K2.5 / K3.1); K3.1's tower is read from `vision_config` (`norm_type` `rmsnorm`, `qkv_hidden_size`, `pos_emb_interpolation_mode` `bilinear`,
`mm_projector_type` `patchmergerv2`). Tests: `Tiny_qwen_vl_image_prompt_matches_transformers` (tiny Kimi-VL, K2.5 and the native-name K2.5 copy:
embeddings 7e-7 relative rms on the CPU, prompt logits and greedy ids), `KimiVisionTests` (the PNG cases through safetensors, K3.1's tower paired
with the K2.5 text model against libmtmd) and `KimiK31VisionImportTests` (the `kimi_k31` routing; needs `hf/tiny-random-kimi-k31-f32`).
GPU rows verified on CUDA (RTX PRO 4500 Blackwell, #256) with the existing tolerances: the safetensors towers 6e-7 relative rms against
transformers (2e-6 max |diff|, as on the CPU), the PNG cases 2e-4 against libmtmd, `KimiK31VisionImportTests` passes with its fixture.
llama.cpp (HEAD ed2153e) runs `kimivl` differently from the reference: q / k unpermuted under its split rope, the position grid resampled with
antialiased bilinear instead of bicubic and the projector GELU as tanh (on the tiny tower: 9 % relative rms at the native grid size, 29 % on a
resampled grid; with q / k permuted 4e-4 on the native grid). Its K2.5 / K3.1 graphs agree with the reference to 2-4e-4 (libmtmd's own error on
these towers, also on the unresampled grid). Verified: tiny checkpoints in the published layouts (`mk_tiny_kimi_vl.py`: the tower weights from
transformers' native `kimi_k25`, written back with fused `wqkv` in the complex-rope order; DeepSeek-V3 text models), converted with llama.cpp HEAD
(`convert_tiny_gguf.py`, `convert_tiny_mmproj.py`): Kimi-VL against its remote MoonViT code and K2.5 against transformers' native `kimi_k25`
(`kimi_vl_reference.py`: embeddings 7e-7 relative rms, logits, 16 greedy tokens; `Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`, CPU and
Vulkan), the K2.5 tower from PNGs through the navit preprocessing (`KimiVisionTests`: unresized, padded, and down-scaled under a 64-patch limit, vs
transformers 7e-7 / 8e-5 relative rms and vs libmtmd 2e-4) and the K3.1 tower vs libmtmd (4e-4; K3.1 has no public modeling code).
Real model: ggml-org/Kimi-VL-A3B-Thinking-2506-GGUF (Q4_K_M, f16 mmproj; there is no ggml-org Instruct file) in `gguf/Kimi-VL-A3B-Thinking-2506/`
with llama.cpp's test image resized (Pillow bicubic) to 896×896 (the grid itself, 1024 tokens) and 640×480 (414 tokens): the tower against
Kimi-VL's remote code in float32 on the mmproj's own weights (`kimi_vl_gguf_vision_reference.py`: 5e-5 / 2.4e-5 relative rms on the CPU, 1e-3
on Vulkan and CUDA) and the greedy description through the GGUF's template, which reads the front page ("MEN WALK ON MOON", `KimiVisionTests`).
llama-mtmd-cli on the same files describes "a collage of newspaper clippings with various letters"; with the mmproj's q / k rows permuted into its
split order (as its K2.5 converter does) it reads the headline too, so llama.cpp's Kimi-VL support is broken by its converter.
Real K2.5 / K2.6 / K3.1 towers (#169; the text models are ~1T parameters, so tower only): bartowski/moonshotai_Kimi-K2.5-GGUF's f16 mmproj,
unsloth/Kimi-K2.6-GGUF's `mmproj-F16.gguf` and a K3.1 mmproj converted by llama.cpp HEAD (15fcfc735, `convert_hf_to_gguf.py --mmproj`, f16) from
moonshotai/Kimi-K3.1-Pro's vision_tower / mm_projector tensors alone (0.9 GB in the last two shards, fetched by HTTP range requests with
`fetch_hf_vision_tensors.py`), loaded next to a one-layer deepseek2 stub of width 7168 (`mk_kimi_stub_text_gguf.py`; the engine and libmtmd
both need a text model of the projector's width), on the moon image at 896×896 (the 64×64 grid itself, 1024 tokens) and 640×480 (resampled,
414 tokens). The mmproj's q / k rows are llama.cpp's split order, not transformers' native order: inverting the converter's permutation gives
back the release's own bf16 tensors exactly (2.5e-7 relative, `kimi_k25_gguf_vision_reference.py --check`), and that script loads them with
`from_pretrained`, so transformers 5.24's own conversion (PermuteForRope) runs. The engine vs transformers' native kimi_k25 in float32 on the
files' weights: K2.5 1.7-1.8e-5, K2.6 1.4-1.6e-5 relative rms (CPU and Vulkan on llvmpipe). K3.1 against the same transformers modules with
K3.1's changes (`kimi_k31_gguf_vision_reference.py`: RMS norms with eps = float32 epsilon, no biases, 12 × 128 attention, bilinear half-pixel
grid, patchmergerv2; with a kimik25 file it reproduces the transformers reference exactly): 1.4-2.3e-5. libmtmd is 3-5e-3 from transformers
on K2.5 / K2.6 (the engine the same: ggml's CPU GELU is an f16 table lookup, and its f16 matmuls round the activations), and 7e-3 / 1.4e-2
from the K3.1 references: per-layer dumps show the same 4e-4 deviation in the first layers, amplified by a few tokens that grow into
outliers (row norms 70-140 against a median of 11) from layer 19 on; an f32 mmproj or no flash attention does not change it. No catalog
entries: only the towers are verified, not the text models.

**internvl (#100, 2026-11-27).** InternVL 2.5 / 3 / 3.5 (`clip.projector_type` `internvl`, Qwen2 / Qwen3 / InternLM2 text models, canonical `decoder`):
the InternViT tower — patch convolution with bias, the class row `v.class_embd` (row 0 of `v.position_embd` is its position, the 32×32 grid the
rest), pre-norm blocks with exact GELU and the layer scales `ls1` / `ls2` (`vision.layers.N.attention.layer_scale` / `mlp.layer_scale`, per-channel
factors of the attention and MLP outputs), LayerNorm for the 300M ViT and, when the blocks' norms have no bias (the 6B ViT of the 26B..78B models),
RMS norms with full-width query / key RMS norms (`attn_q_norm` [hidden], applied before the split into heads; llama.cpp instead keys RMS on
`n_embd == 3200 && n_layer == 45`). Every view (tile or thumbnail) has its own class row: the trunk runs on S = patches + views rows, the input
`trunk_order` [S] puts each view's class row before its patches (rows of [patches | class row]), `window_spans` [S, 2] keeps each view one
attention window and `patch_rows` [N] drops the class rows before the merger (symbol `S`, `VisionParameters.ClassRowPerView`). Then pixel shuffle
by `clip.vision.projector.scale_factor` (InternVL's `pixel_shuffle` concatenates each 2×2 window row-major, which is the merge-window order the
preprocessor already uses), the projector `mm.model.mlp.0` (LayerNorm, eps 1e-5, `vision.merger.merged_norm`) → `mm.model.mlp.1` → exact GELU →
`mm.model.mlp.3`. Preprocessing (`tile.layout` `internvl`, OpenGVLab's `dynamic_preprocess`, transformers' GotOcr2 `crop_to_patches`): the grid of
`tile.min_tiles`..`tile.max_tiles` (`clip.vision.preproc_min_tiles` / `_max_tiles`, llama.cpp's defaults 1 and 12) 448-px tiles closest to the aspect
ratio, the image resized (bicubic, Pillow) to it and cut, then for more than one tile the image resized to one tile as thumbnail (last). Pillow 11+
runs the vertical resize pass first when the height shrinks by more than twice the width's pixels; `resize.pass_order` `pillow` follows it
(torchvision and the other towers keep horizontal first; #139 is about Idefics3 / Gemma 3). The -hf release's preprocessor_config.json has
`crop_to_patches` false; the model's own pipeline and llama.cpp tile. llama.cpp's grid choice differs (llava-uhd pinpoints: the candidate with the
largest effective resolution, padded; a picture within 448×448 is one stretched view), so only images on which both agree (448×448, exact
multiples like 896×448) give identical tokens. Prompt: `<img>`, all rows (tiles, then the thumbnail; 256 per view), `</img>`, the placeholder being
`<IMG_CONTEXT>`. Verified: tiny-random-internvl and tiny-random-internvl-rms (6B-style RMS + qk norms) vs transformers
(`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`, 2×1 tiles + thumbnail: embeddings 7e-7, logits, greedy and the processor's prompt; CPU and
Vulkan), preprocessing vs GotOcr2ImageProcessorPil (`SiglipVlPreprocessTests`, six sizes up to 12 tiles: same grids, pixels within one 8-bit step)
and InternVL3-1B-Instruct (ggml-org f16 text model + f16 mmproj, llama.cpp's test image at 448×448 and 896×448): 64 greedy tokens identical to
llama-mtmd-cli (HEAD a07831a) and to transformers in float32 on the files' own weights (embeddings 2e-5 relative rms on the CPU, 2e-3 on the GPU;
`InternVlVisionTests`). The ggml-org files come from OpenGVLab's checkpoint, whose weights differ from the -hf release's by f16 rounding; the tower
(its class row is an attention sink of magnitude ~200) turns that into 10 % relative rms in the embeddings, so references must use the files' weights
(`tools/internvl_reference.py --gguf --mmproj`). The Q8_0 text file is not compared token for token: llama.cpp's 8-bit activations move a near-tie
after ~15 tokens. Releases (#138, `InternVlReleaseTests`, same two images, CPU, llama-mtmd-cli 9fa7a33 `--temp 0 -n 64 --jinja`): InternVL3.5-1B / 2B
(bartowski's BF16 text + BF16 mmproj, Qwen3 text) — image embeddings within 2e-5 relative rms of transformers on the files' weights and 64 greedy
tokens identical to it; llama-mtmd-cli agrees on the single view and leaves both after 25..45 tokens of the tiled image (its CPU bf16 matmuls round
the activations to bf16), so those expectations are prefixes. InternVL2.5-1B / 4B (ggml-org F16, Qwen2.5 text): embeddings 1e-5, 64 greedy tokens
identical to transformers and to llama-mtmd-cli; ggml-org's 2.5 files carry no `tokenizer.ggml.eos_token_id`, so llama.cpp falls back to id 11 (",")
and stops at the first comma unless run with `--override-kv tokenizer.ggml.eos_token_id=int:151645` (the engine ends at the template's `<|im_end|>`).
There is no -hf release of InternVL 2.5: `tools/internvl_hf_config.py <InternVL3-*-hf dir> <text.gguf> <mmproj.gguf> <out>` writes a config dir
from the GGUFs' metadata for `internvl_reference.py`. The 6B ViT on InternVL3-38B (unsloth Q4_K_M text + F16 mmproj, 11 GB; InternViT-6B: RMS norms,
full-width q/k norms, 45 blocks of 3200): embeddings within 7e-4 relative rms of transformers in float32 on the mmproj's weights
(`internvl_reference.py --mmproj --vision-only`, the text model does not fit in float32) — the f16 tower's activations, against 1e-5 for the 300M
towers; with the Q4_K_M text model 64 greedy tokens identical to llama-mtmd-cli on the single view; on the tiled image the first token is a near-tie
("This" 24.38 / "The" 24.27 in the engine, llama.cpp takes "The"), and with that token forced the next 30 are identical before the two engines'
different 8-bit activations of the quantized text model part on another near-tie. With unsloth's BF16 text model (65 GB in two split files
under `BF16/`, #151) 64 greedy tokens are identical to llama-mtmd-cli (`--no-repack`) on both images, the tiled one included (both take "This");
it runs from the memory-mapped files on the CPU (a mapped slot, as for the 78B). InternVL 2.5 with InternLM2 text (#147; no published GGUFs,
converted from OpenGVLab's checkpoints with `tests/Sharplight.Families.Tests/tools/convert_internlm2_internvl.py <llama.cpp> <checkpoint> <converter args>`, which works around two
failures of llama.cpp 9fa7a33's converter on them: llm_config's vocab_size counts the added tokens, and the top-level config has no eos id):
InternVL2_5-2B (internlm2_5-1_8b-chat, InternViT-300M; f16 text + f16 mmproj) — embeddings within 8e-6 relative rms of transformers on the
mmproj's weights (`--vision-only` with `internvl_hf_config.py`, which maps the InternLM2 sizes onto a stand-in Qwen2 config: transformers'
InternVL has no InternLM2 text model) and 64 greedy tokens identical to llama-mtmd-cli on both images; InternVL2_5-26B (internlm2_5-20b-chat,
InternViT-6B with 45 blocks; Q8_0 text + f16 mmproj) — embeddings 6.6e-4, 64 tokens identical on the single view and 33 on the tiled image, up
to a near-tie (" a" 27.19 / " sub" 27.02 in the engine). The converted files' template is the plain InternLM2 chat template without
InternVL's system prompt (both engines use it as is). InternVL3-78B (unsloth Q4_K_M text, 45 GB, + F16 mmproj; Qwen2.5-72B text): tower within 8.5e-4 relative rms of transformers
(`--vision-only`) and 64 greedy tokens identical to llama-mtmd-cli on both images. Neither engine's weights fit in the ~40 GB available next to
the other jobs, so both read them from the memory-mapped file: llama-mtmd-cli needs `--no-repack` (its CPU repack copies the weights into
anonymous memory and gets OOM-killed), and the engine's placement planner counts weights the CPU uses in place from a mapped file against the
physical RAM instead of MemAvailable (#154; before that the test budgeted the CPU slot with the physical RAM). The 38B's BF16 text model (76 GB) does not fit in RAM next to the other jobs on
fedora-blackwell (#151). Chat templates that take text content only (the InternVL GGUFs' Qwen2 template) still need the
image token in the text (#136).

**internvl safetensors (#137, 2026-11-28).** The Hugging Face importer reads `InternVLForConditionalGeneration` (`model_type` `internvl`,
OpenGVLab's InternVL3 / InternVL3.5 -hf releases; `InternVlHfMapping` + `InternVlVisionHfMapping`) into the same canonical `decoder` model with
tower as the mmproj: the Qwen2 / Qwen3 text model of `text_config` (`model.language_model.*` + `lm_head`, or the legacy `language_model.model.*` /
`language_model.lm_head.*` the -hf releases store), `vision_tower.embeddings.{cls_token, patch_embeddings.projection, position_embeddings}`
(row 0 of the table → `vision.class_position_embedding`), `encoder.layer.N.{layernorm_before, layernorm_after, attention.{q,k,v}_proj,
attention.projection_layer, attention.q_norm / k_norm, lambda_1, lambda_2, mlp.fc1, mlp.fc2}`, `norm_type` `rms_norm` → RMS, `use_qk_norm` →
`attention.qk_norm`, the projector `multi_modal_projector.{layer_norm, linear_1, linear_2}` → `vision.merger.{merged_norm, up, down}`,
`downsample_ratio` 0.5 → merge 2, and from preprocessor_config.json `size` (the tile), `min_patches` / `max_patches` (tile bounds) and the
normalization. `crop_to_patches` is ignored and images are always tiled: the -hf releases store false, but InternVLProcessor's defaults turn it on
(`images_kwargs`), as OpenGVLab's `dynamic_preprocess` and llama.cpp tile. The -hf releases' `lm_head` differs from the embeddings although the
top-level config leaves `tie_word_embeddings` at its default (transformers loads them untied), so a stored `lm_head` is always used. InternVL3's
Qwen2.5 text config has `rope_scaling` `dynamic` (factor 2): transformers only rescales past `max_position_embeddings`, so the importer runs the
plain rope (as llama.cpp does; contexts beyond 32K differ). Verified: tiny-random-internvl and -rms read from their safetensors
(`Tiny_qwen_vl_image_prompt_matches_transformers`: embeddings 8e-7 on the CPU and on CUDA, logits, greedy and the processor's prompt),
preprocessing (`SiglipVlPreprocessTests` `hf:tiny-random-internvl`), and OpenGVLab/InternVL3-1B-hf (bf16 safetensors) against
transformers in float32 on the same checkpoint (`InternVl3_1b_hf_safetensors_match_transformers`: `internvl_reference.py` without `--gguf` /
`--mmproj`, references and the moon PNGs in `hf/InternVL3-1B-hf`): embeddings 1.5e-5 relative rms, top logits within 0.01, 64 greedy tokens
identical on 448×448 and 896×448 (CPU). GPU (#254, 2026-11-30, `SHARPLIGHT_TEST_PROVIDER=cuda` on an RTX PRO 4500 Blackwell, main 75d8f6c9):
the bf16 tower runs on the GPU without changes — InternVL3-1B-hf embeddings 1.5e-3 / 1.5e-3 relative rms (448×448 / 896×448, under the
test's 5e-3 GPU bound), top logits within 0.015, 64 greedy tokens identical on both images; tiny-random-internvl / -rms 4.4e-7 / 4.6e-7. Not run on
Vulkan (no Vulkan ICD on that machine; the f16 GGUF route of the tower passes there, #100).

**llama4 (#130, 2026-11-27).** Llama 4 Scout / Maverick (`clip.projector_type` `llama4`, the `llama4` text model, canonical `decoder`):
the patch embedding without bias (`v.patch_embd`, transformers' unfold as a linear), the class row `v.class_embd` appended after the patches (its
position is the last row of `v.position_embd`, `classRowLast` on import), LayerNorm `v.pre_ln` after the position table (`vision.pre_norm`, class
row included), LayerNorm blocks with biased q/k/v/o and the exact-GELU MLP, the 2-D rotary embedding in Llama 4's layout (`rope.layout` `pairwise`, as
Inkling 2: adjacent pairs, the first head_dim/4 pairs rotated by the column, the others by the row, the same frequencies theta^(-4i/d) for both,
patches 1-based, the class row at the origin), `v.post_ln` (`vision.merger.norm`), the class row dropped, pixel shuffle
by 2 in merge-window order, the adapter `mm.model.mlp.1` → GELU → `mm.model.mlp.2` → GELU (`merger.down_activation`) and the projection
`mm.model.fc`. Every tile is its own attention window. Preprocessing (`tile.layout` `llama4`, transformers' Llama4ImageProcessor): the canvas of up
to `tile.max_tiles` (16) 336-px tiles chosen like `get_best_fit` (smallest upscale, else largest downscale, then the smaller area; scales in float32),
the image resized without distortion into it (bilinear with antialias; transformers computes the scaled side as a float32 tensor whenever the
canvas side is smaller than max(side, tile), which sometimes gives one pixel less — mirrored), black padding right / bottom, tiles in raster order
and, for more than one tile, the whole image resized to one tile as the global view (last); pixels normalized in bfloat16 like the processor
(`normalize.bfloat16`). Prompt (Llama4Processor): `<|image_start|>`, per tile row the tiles' rows separated by `<|tile_x_separator|>` and ended by
`<|tile_y_separator|>`, then `<|image|>` and the global view's rows, `<|image_end|>`; the placeholder is `<|patch|>` (144 per tile). The engine follows
transformers; llama.cpp HEAD (b12798) differs: its pixel shuffle leaves the tokens of each view transposed (column-major), it uses the tanh GELU,
writes no tile separators and tiles by llava-uhd's candidates, so its image embeddings are not comparable row for row. HEAD's converter also
writes the blocks' `post_attention_layernorm` as `attn_post_norm` instead of `ln2` (a gemma4 name; ggml-org's published mmproj has `ln2`), and the
importer reads both. Verified: tiny-random-llama4-vl (`mk_tiny_llama4_vl.py`) vs transformers (`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`,
2×1 tiles + global view: embeddings 3e-7, logits, 16 greedy tokens and the processor's expanded prompt; CPU and Vulkan), preprocessing vs
Llama4ImageProcessor (`SiglipVlPreprocessTests`, nine sizes: same grids, pixels within one bf16 step) and the real tower of
ggml-org's `mmproj-Llama-4-Scout-17B-16E-Instruct-f16.gguf` (34 blocks) vs transformers in float32 on the mmproj's weights
(`llama4_reference.py`, `Llama4VisionTests`): llama.cpp's test image at 336×336 (one tile) within 5e-5 relative rms on the CPU, 7e-3 on Vulkan
(float16 matmuls); at 644×476 (2×2 tiles + global view) the median row within 1e-5 / 1.3e-3 — the global view's resize differs from torchvision's
by one 8-bit step at a few pixels and the tower amplifies it in a few rows (a padding row moves by 1 % between transformers' own float32 and float64
runs; fed the engine's pixels, transformers matches to 7e-6). The text model (~65 GB at Q4) was not run end to end with images.

**minicpmv4_6 (#101, 2026-11-27).** MiniCPM-V 4.6 (`clip.projector_type` `minicpmv4_6`, a Qwen3.5 text model, canonical `qwen3_5`; it has
no perceiver resampler — that is the older `minicpmv` type, #141). The tower is SigLIP-400M (27 layers, gelu_pytorch_tanh) whose 70×70 learned
position table is read by NaViT buckets (`position_embedding.interpolation` `bucket`: patch (r, c) of an h × w view takes entry (⌊70·r/h⌋, ⌊70·c/w⌋),
one tap; equal to transformers' `get_vision_nearest_position_ids` for every grid up to 299). After layer `clip.vision.wa_layer_indexes`[0] (6) the
window-attention ViT merger (`vision.vit_merger.*`, `VisionParameters.VitMergerLayer`) runs: LayerNorm, attention within every 2×2 window of
patches plus the residual, then each window merged into one row as mean(rows) + down(GELU-tanh(up(LayerNorm(concatenated rows)))); the remaining
20 layers run on the merged rows (symbol `P` = N / 4, inputs `vit_merger_spans` [N, 2] and `merged_window_spans` [P, 2]), then the post-norm
`v.post_ln` and the final DownsampleMLP `mm.input_norm` (LayerNorm over the 2×2 merged row) → `mm.up` → exact GELU → `mm.down`. Patches are ordered
by 4×4 merge window, inside it by 2×2 window, inside that in raster order, so both merges are reshapes; `spatial_merge_size` 4 counts both (16
patches per token). A "4x" file (`clip.vision.projector.scale_factor` 2, `downsample_mode` 4x) has no ViT merger. Preprocessing (`tile.layout`
`minicpmv`, MiniCPMV4_6ImageProcessorPil's llava-uhd slicing, `VisionPreprocessor.MiniCpmVLayout`): an image larger than 448² pixels
(`clip.vision.image_size`, the processor's scale_resolution) gets the grid of at most `clip.vision.max_slice_nums` (9) slices whose log aspect ratio is
closest (among ⌈area/448²⌉ − 1, + 0, + 1 slices; ties to more rows); the overview is the image resized to about 448² pixels (enlarged only without
a grid), the slices are cut from the image resized to the grid, every side rounded (half to even) to a multiple of 56; bicubic with Pillow 11+'s
pass order. Views: the overview first, then the slices, each one attention window. Prompt (`Qwen35Multimodal.MiniCpmVLayout`, the processor's with
image ids): `<image_id>i</image_id><image>` overview rows `</image>`, then per slice `<slice>` rows `</slice>`, a newline between slice rows; every
row takes the next position on the three text axes (no M-RoPE grid). Verified: tiny-random-minicpmv4_6 and -4x (mk_tiny_minicpmv.py; 96×64 overview
+ 2×1 slices of 64×96) vs transformers (`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`: embeddings 1e-6, the processor's prompt, logits,
greedy; CPU and Vulkan), preprocessing vs MiniCPMV4_6ImageProcessorPil (`SiglipVlPreprocessTests`, eight sizes up to 9 slices: same grids and view
sizes, pixels within one 8-bit step) and MiniCPM-V 4.6 (openbmb F16 text + f16 mmproj; `MiniCpmVVisionTests`): 64 greedy tokens identical to
llama-mtmd-cli (HEAD a07831a) and to transformers in float32 on the mmproj's weights (`minicpmv_reference.py --mmproj`) for the moon image at
448×448 (the overview alone) and 896×448 (a 616×336 overview + 1×2 slices), plus 700×448 against transformers; embeddings 2e-5 relative rms on the
CPU for views without a resize, ~2e-3 for resized ones (Pillow rounding ties: one 8-bit step on ~0.1 % of the values) and up to 9e-3 on the GPU.
Use the PIL image processor for references: with torchvision installed, transformers' AutoProcessor picks the torchvision one, whose resize
differs. The template turns thinking off by default (an empty `<think>` block); llama-mtmd-cli sets `enable_thinking` true, so the llama.cpp
references ran with a copy of the template that forces it off (`--chat-template "$(cat file)"`). MiniCPM-V 4.7 (#140) and
the perceiver-resampler releases (#141) are the next paragraphs.

**minicpmv4_6 safetensors (#142, 2026-11-28).** The Hugging Face importer reads `MiniCPMV4_6ForConditionalGeneration` checkpoints (`model_type`
`minicpmv4_6`, openbmb/MiniCPM-V-4.6 and -Thinking; `MiniCpmV46HfMapping`) into the same canonical `qwen3_5` model with tower as the GGUF + mmproj
pair: the text model `model.language_model.*` through `Qwen35HfMapping` (its Qwen vision keys off), the SigLIP tower `model.vision_tower.*`
(`MiniCpmVVisionHfMapping`: the patch convolution flattened to [hidden, C·p·p], the position table (image_size / patch)² rows read by `bucket`, encoder
layers, `post_layernorm` → `vision.post_norm`), the ViT merger `vision_tower.vit_merger.{layer_norm1, self_attn.*, pre_norm, linear_1, linear_2}` →
`vision.vit_merger.{input_norm, attention.*, merged_norm, up, down}` after layer `insert_layer_id`, and `merger.mlp.0.{pre_norm, linear_1, linear_2}` →
`vision.merger.{merged_norm, up, down}`. `downsample_mode` `4x` gives spatial_merge_size 2 and drops the ViT-merger tensors (transformers' default
`16x`: 4 with the merger); `merger_times` other than 1 and merge / window kernels other than 2×2 are refused. preprocessor_config.json gives
`scale_resolution` → `tile_size`, `max_slice_nums` → `tile.max_tiles` (1 without `slice_mode`), `image_mean` / `image_std`; `drop_vision_last_layer` is
ignored, as in transformers. Verified: both tiny checkpoints import to exactly the mmproj's vision parameters and tensors (`MappingTests`) and match
transformers end to end (`Tiny_qwen_vl_image_prompt_matches_transformers`, CPU and Vulkan); the release's bf16 safetensors (`MiniCpmV_safetensors_match_transformers`)
against transformers in float32 on the same weights (`minicpmv_reference.py` without `--mmproj`, references next to the checkpoint in `hf/MiniCPM-V-4.6`):
64 greedy tokens identical for the moon image at 448×448, 896×448 and 700×448, 16x and (a config copy with `downsample_mode` 4x) 4x, on the CPU and
on Vulkan (llvmpipe; this session had no GPU); embeddings 1-2e-5 relative rms for the unresized overview, ~1.5e-3 for resized views (the Pillow
rounding ties above), prompt logits within 0.01. One llvmpipe run of 4x 896×448 failed once and passed on two reruns (not reproduced).

**MiniCPM-V 4.6 on a real GPU (#260, 2026-11-29).** On an RTX 4090 (Vulkan) the 16x 896×448 case gives 1.9e-2 embeddings relative rms against
transformers (f16 mmproj 8.6e-3; llvmpipe and CPU 1.7e-3). Per-stage comparison with the CPU (graph cut after each layer): the trunk and the ViT
merger stay at ~3e-4 up to layer 16, then the error about doubles per layer in layers 16-23, on rows of the first slice. It comes from the f16 copies of
the activations the tensor-core GEMMs read for 16-bit weights (as llama.cpp's GPU backends do), not from one kernel: `matrix_f16` off, or f32
activations for every matmul of the tower (`f32_activations` on the MatMuls, the f32 SIMT GEMM), match the CPU to 1.4e-4 at 1.75x the encode time
(43 → 75 ms for the 3,104 patches); f32 activations for the attention projections alone give 2e-3 here but 5.7e-3 at 700×448 (from 4.1e-3), and
attention, `F16_RANGE` and the GEMM kernel variant change little. transformers shows the same sensitivity on this image
(`tests/Sharplight.Families.Tests/tools/minicpmv_f16_sensitivity.py`: every Linear input rounded to f16 moves the embeddings by 1.0e-2, only the
attention projections' by 1.85e-2, bf16 inputs by 6.9e-2; 2.5e-3 / 4.4e-3 with all f16 at 448×448 / 700×448). So the GPU keeps its f16 GEMMs and
the test allows 3e-2 at 896×448 (16x); the prompt logits stay within 0.04 and the 64 greedy tokens are identical.

**minicpmv4_7 (#140, 2026-11-27).** MiniCPM-V 4.7 (openbmb/MiniCPM-V-4.7-1B-gguf; `clip.projector_type` `minicpmv4_7`, the QWEN35 text model, canonical
`qwen3_5`) has the 4.6 tower, slicing and prompt; only the language-model positions differ (`image_positions` `canvas`,
`MiniCpmVCanvasPositions`, transformers' `MiniCPMV4_7Model.get_rope_index`): each image has the origin o = the position its `<image>` would take
as text and a canvas of the slice grid's size in output rows (the overview's own grid without slices); every row of the image has time o, the
overview is stretched over the canvas (row r at o + round(linspace(0, canvas − 1, h))[r], computed in float32 as torch does — it differs from the
exact value for some sizes — ties to even), each slice fills its cell, `<image>` sits at (o, o − 1, o − 1), `</image>` at the far corner,
`<slice>` / `</slice>` at their slice's first / last cell, the newline between slice rows just right of its row; other markers of the frame,
including a newline right after the image (the chat template joins list content with "\n"), stay at (o, o, o); the text after the image continues
at o + max(canvas height, width) + 1. The text GGUF's `rope.section_order` `zyxt` is llama.cpp's slot order for that canvas (time in slot z,
slot t keeps the KV-cache position); the engine writes each section's positions itself, so the importer only accepts it (and tyxz).
`v.tok_embd_sep` (the text embeddings of `</image>`, `<slice>`, `</slice>`, "\n", which llama.cpp's graph appends after the tiles; identical to
the text model's rows) is dropped: the engine keeps those tokens in the prompt. The release's `mmproj-model-f16.gguf` holds BF16 weights (the
release's own), so transformers on the safetensors is the exact reference. llama.cpp (HEAD ed2153e) lays the same chunk out with one position per
tile and per separator (`MTMD_POS_TYPE_CANVAS`): the tiles get transformers' positions, the separators and the following text do not. Verified:
tiny-random-minicpmv4_7 and -4x (`mk_tiny_minicpmv.py --v47`; references `siglip_vl_reference.py`, which also writes transformers' positions;
GGUFs from llama.cpp HEAD's converter with `--no-mtp`) vs transformers (`Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`: embeddings 1e-6,
the processor's prompt, every row's positions, logits, greedy; CPU and Vulkan) and MiniCPM-V 4.7-1B (F16 + mmproj; `MiniCpmVVisionTests`): the
positions of the whole prompt and 64 greedy tokens identical to transformers 5.24 in float32 (`minicpmv_reference.py`, `--4x` for the 4x mmproj)
for the moon image at 448×448, 896×448 and 700×448 (16x) and 448×448, 896×448 (4x), CPU, CUDA and Vulkan; with the 16x mmproj the text also equals
llama-mtmd-cli's on 448×448 and 896×448 (the GGUF's template has thinking hard-disabled, so no template copy is needed), with the 4x mmproj
llama.cpp leaves the transformers text after 41 and 5 tokens. One exception on an RTX 4090 (Vulkan): 16x 448×448 takes the other token of the near
tie at greedy step 36 ("section" over "distribution"), against transformers and llama-mtmd-cli alike (#296 below, #503). An RTX PRO 6000 Blackwell
keeps the token (Vulkan, embeddings 7.8e-3 relative rms, 1.26e-2 on the 4090; CUDA 1.9e-3), as does its host's RADV iGPU (5e-5). Both tests allow that
one token on a GPU within 0.02 logits and go on from the reference's; the rest must be equal. Not checked: MiniCPM-V 4.7 35B-A3B (QWEN35MOE).

**minicpmv4_7 safetensors (#258, 2026-11-29).** The HF checkpoints (`model_type` `minicpmv4_7`, `MiniCPMV4_7ForConditionalGeneration`) import
through the 4.6 mapping (`MiniCpmV46HfMapping`, `MiniCpmVVisionHfMapping`): transformers 5.24's `minicpmv4_7` config, processor and tower are
4.6's (the 4.7 config only adds the marker ids `image_start_id` ... `newline_id`, which the engine takes from the tokenizer, and the release's
`mrope_mode` `canvas`, which transformers ignores), so the model type alone sets `image_positions` `canvas`. MiniCPM-V-4.7-35B-A3B's text model is
`qwen3_5_moe_text` with transformers 5's fused experts (`mlp.experts.gate_up_proj` / `down_proj`), which `Qwen35HfMapping` already reads.
Verified: `MappingTests` (the tiny 4.7 safetensors give their mmproj's tower bit for bit, canvas positions included), tiny-random-minicpmv4_7, -4x
and -moe (`mk_tiny_minicpmv.py --v47 [--4x] [--moe]`; `--moe` writes the 35B-A3B's fused-expert layout) vs transformers from safetensors
(`Tiny_qwen_vl_image_prompt_matches_transformers`: embeddings 5e-7, prompt, positions, logits, greedy) and openbmb/MiniCPM-V-4.7-1B (bf16,
`hf/MiniCPM-V-4.7-1B`; `MiniCpmV_safetensors_match_transformers`) against transformers in float32 on the same weights (`minicpmv_reference.py`
without `--mmproj`): the canvas positions of the whole prompt and 64 greedy tokens identical for the moon image at 448×448, 896×448 and 700×448,
16x and 4x (a config copy with `downsample_mode` 4x), embeddings 4e-5 relative rms unresized, 1-3e-3 for resized views on the CPU. The real 35B-A3B was not run.
On an RTX 4090 (#296, 2026-11-30) the tiny -, -4x and -moe safetensors match transformers on Vulkan as on the CPU, and the real checkpoint's six
cases (448×448, 896×448, 700×448; 16x and 4x) give the prompt, positions and prompt logits of transformers and 64 identical greedy tokens on CUDA;
on Vulkan five do, and 16x 448×448 takes the other token of one near tie (greedy step 36: 7731 over 3644 by 0.027 logits in transformers, 3644 by
0.009 here; the other 63 tokens are the same when the reference token is fed there). The 1.27e-2 embeddings relative rms of that case (CUDA 1.3e-3,
CPU 3e-5) is almost all in image token 59 and comes from the f16 activation copies of the tower's GEMMs (#260): with `matrix_f16` off the tower is
at 2.8e-5 and the CPU and GPU text models keep the token, and with the Vulkan tower's embeddings all of them flip it. transformers with random
half-ulp f16 errors on every Linear input of the tower (12 seeds) moves the embeddings by 1.4e-3 to 1.0e-2 (token 59 or 56 worst each time) and the
gap to -0.001 ... 0.035, one seed flipping it. The F16 GGUF + mmproj shows the same tie (gap 0.005). `MiniCpmVVisionTests.GpuTie` allows that token there.

**MiniCPM-V perceiver resampler (#141, 2026-11-27).** The older MiniCPM-V releases (llama.cpp's legacy converter
`minicpmv-convert-image-encoder-to-gguf.py`, `clip.projector_type` `resampler`, `clip.minicpmv_version` 2 = MiniCPM-Llama3-V 2.5, 3 = 2.6, 4 =
MiniCPM-o 2.6, 5 = 4.0, 6 = 4.5 (the converter calls it o-4.0), 100045 = o 4.5; 1 = MiniCPM-V 2.0 is not covered; `clip.minicpmv_query_num`): a SigLIP-400M tower (Idefics2 for 2.5) with NaViT position buckets, then
per view a perceiver resampler (`vision.resampler.*`): Q learned queries (`resampler.query`, 64 or 96) through `ln_q`; values = `ln_kv(kv_proj(x))`,
keys = values + the 2-D sincos table of the view's patch grid ([sin(col·ω), cos(col·ω), sin(row·ω), cos(row·ω)], ω_i = 10000^(−i/(W/4)), computed
in the graph from the `positions` input); one multi-head cross-attention (heads = W / 128, `resampler.head_count` overrides) of the queries over the
view's patches (inputs `resampler_queries` [R] and `resampler_spans` [R, 2], R = views · Q; the fused `Attention` op with query rows ≠ key rows),
`out_proj`, `ln_post` and `x · proj` (the converter stores `proj` transposed). The GGUF names fc1 / fc2 `ffn_down` / `ffn_up` (the mapping takes
them by shape) and stores the patch-embedding kernel in f16 whatever `--use-f32` says. Views, slicing and the overview are MiniCPM-V 4.6's
(`tile.layout` `minicpmv`, scale_resolution 448); each view is one attention window. Prompt (`Qwen35Multimodal.MiniCpmVLayout`): version ≥ 3 as
4.6 with `<image_id>i</image_id>` (the HF processor's `use_image_id`; llama.cpp leaves it out); 2.5 (`tile.slice_frame` `image`, no image id):
`<image>` overview `</image><slice>`, every slice in `<image>` … `</image>`, newlines between slice rows, `</slice>`. The image rows are `<unk>` in
the text (the processor's placeholder). MiniCPM-Llama3-V 2.5's Idefics2 tower reads every packed view as a single row of patches, so its
position buckets come from that row (`position_embedding.interpolation` `bucket_row`: patch i of L takes table entry (0, ⌊70·i/L⌋)); llama.cpp
uses the 2-D grid there (0.3 relative rms in the embeddings), and the remote code's batched tower attends over the padding of smaller views,
which is not reproduced (each view runs on its own). MiniCPM-V 4.0's MiniCPM4 text model scales its token embeddings (`scale_emb` 12); the
surgery divides `resampler.proj` by it because llama.cpp scales the image rows too, so the engine does the same (`embeddings.text_scaled`,
`DecoderGraphBuilder` scales the media rows by the embedding scale). Buckets are ⌊70·i/n⌋ as in llama.cpp; torch's `bucketize` of NaViT's
fractional coordinates differs at exact ties (n = 25, 49, 50, 55, 77, 95, 98, 100 patches; CPU vector width dependent), which the tiny tests avoid;
2.5's 896×448 overview (one row of 1035 patches) has four tied patches, which move it by 1.8e-2 against the remote code (with floor buckets: 1e-5).
Tokens: the image id and slice newlines are the GGUF tokenizer's single tokens; MiniCPM-V 4.0's legacy HF tokenizer writes a `▁` after every
special token there (`<image_id>▁0`), which its GGUF (`add_space_prefix` false) and llama.cpp do not.
Verified: tiny-random-minicpmv4_5 (Qwen3 text, NaViT SigLIP) and tiny-random-minicpmv2_5 (Llama 3 text, Idefics2) from openbmb's remote code
(`mk_tiny_minicpmv_resampler.py`, `minicpmv_resampler_reference.py`; `Tiny_vl_gguf_mmproj_image_prompt_matches_transformers`: embeddings 1e-6, the
processor's prompt, logits and greedy on CPU and Vulkan); the real towers of MiniCPM-V 4.5, 2.6, 4.0 and MiniCPM-Llama3-V 2.5 (openbmb's f16
mmproj files) against the remote code in float32 on the mmproj's weights (`minicpmv_resampler_vision_reference.py`, `MiniCpmVResamplerTests`):
1e-5 relative rms for unresized views, ~4e-3 for resized ones (Pillow rounding ties), ≤ 5e-3 on Vulkan (2.5's tied overview above aside), and the prompt layout equal to the
processor's placeholder; end to end (Q8_0 text, CPU) against llama.cpp HEAD's libmtmd on the same prompt text (`mtmd_greedy.c`, the image id
written in front of the media marker): 48 greedy tokens identical for 4.5 and 4.0 on 448×448 and 896×448; 2.6 parts from llama.cpp at near-ties
(0.14 and 0.03 logits; teacher forced, every other step agrees). llama.cpp's own embeddings are within 2e-3 (4.5, 2.6) to 5e-3 (4.0) of the
remote code (f16 matmuls). MiniCPM-o 2.6 (#779; openbmb/MiniCPM-o-2_6-gguf `Model-7.6B-Q8_0.gguf` + `mmproj-model-f16.gguf`, minicpmv_version 4):
the same path with its own tower weights (1.2 relative rms from V-2.6's embeddings) and a Qwen2 text GGUF that also lists the audio / TTS special
tokens (`<|audio_start|>` … `<|vad_end|>`, ids 151685-151697); its placeholder text and ids equal V-2.6's. Checked on the Mac mini (CPU): tower 3e-5
(448×448), 1.8e-4 (896×448), 1.5e-3 (700×448) against the MiniCPM-o-2_6 remote code, prompt layout equal to the processor's placeholder, and against
libmtmd (llama.cpp b12774, CPU) 48 greedy tokens identical on 896×448; on 448×448 " in" / " and" / " with" lie within 0.04 logits at step 25
(llama.cpp's margin 0.003), teacher forced every other step agrees. Vulkan on MoltenVK misses these towers (0.2 relative rms here, 4-5e-3 on the tiny
resampler models; #843). Not done: MiniCPM-o's TTS (#781) and audio chat input (#777; the tower is below), video (4.5's temporal ids).

**MiniCPM-o audio tower (#171, 2026-12-02).** openbmb's MiniCPM-o 4.5 audio GGUF (`MiniCPM-o-4_5-gguf/audio/MiniCPM-o-4_5-audio-F16.gguf`, written by
their llama.cpp-omni fork: `general.architecture` `whisper` with unprefixed keys, the mel filter bank in `filters`, openai-whisper tensor names plus
`audio_projector.linear{1,2}`) maps through `MiniCpmoAudioGgufMapping` (`WhisperGgufMapping.ForLayout` picks it by its tensors) onto the canonical
tower `decoder.audio.tower` = `whisper-pooled` (`PooledWhisperAudioTowerGraph`): Whisper-medium over the real frames of each 30-s window, attention
block-causal in 1-s chunks of 50 rows (openbmb's `subsequent_chunk_mask` with `audio_chunk_length` 1), the final LayerNorm, linear1 → ReLU → average of
every `audio_pool_step` (5) rows → linear2 (pooling moved before linear2, which it commutes with). `PooledWhisperAudioEncoder` (host: Whisper log-mel
of each window zero-padded to 30 s, as `process_audio_batch`; `PooledWhisperAudioLayout`) gives the rows and the processor's placeholder groups
(`<|audio_start|>` + one `<unk>` per row + `<|audio_end|>` per 1-s chunk of 10 rows). A recording longer than 30 s is one batch of windows in the remote
code, padded to 3000 frames, with keys masked from the window's *mel frame* count on (not its row count), so the last window's real rows also see rows
computed from padding; the layout's `batched` mode mirrors that. Checked tower-only (`MiniCpmoAudioTowerTests`, CPU) against
`tests/Sharplight.Families.Tests/tools/minicpmo_audio_reference.py` (float32 on the GGUF's weights), which `minicpmo_audio_remote_check.py` checks
against openbmb's own `MiniCPMWhisperEncoder` / `get_audio_embedding` / `MiniCPMAAudioProcessor` code (1.8e-5 of 7 on a 3-s clip, 4.3e-5 of 15 on a
32-s concatenation): the engine is 5.4e-5 / 1.2e-4 from the reference, log-mel features to 1e-4. Assets: artifact
`models/minicpmo45-audio-tower-issue-171.tar.gz` (into `~/models/gguf/`). GPU cases (#778, 1e-2 of the peak): CUDA (RTX PRO 4500 Blackwell) lowers the
whole tower (symbolic frame axis, `Conv1d` row mask, `Gather` positions, block-causal `Attention` row spans, `Reshape [0, 5, 4096]` + `Reduce mean`
pooling) at 8.8e-3 of 7 and 2.2e-2 of 15 (rms 5.7e-4 / 4.9e-4); Vulkan (#886) and Metal (#887) not measured yet. Chat with audio: #777 (below); MiniCPM-o 2.6's tower
from the safetensors: #780 (below).

**MiniCPM-o 2.6 audio tower from the safetensors (#780).** openbmb ships no audio GGUF for 2.6; its tower is in `openbmb/MiniCPM-o-2_6`'s
safetensors: `apm.*` (`MiniCPMWhisperEncoder` = HF `WhisperEncoder` names, Whisper-medium, bf16) and `audio_projection_layer.linear{1,2}`.
`MiniCpmVResamplerHfMapping` (`MiniCpmVResamplerHfMapping.Audio.cs`) maps them, for `minicpmo` configs with an `audio_config` (and `init_audio` not
false), onto the same `whisper-pooled` tower next to the vision + text model: `pool_step` = `audio_pool_step` (2), `attention_chunk_rows` from
`audio_chunk_length` (1 s = 50 rows), the projector activation ReLU, `WhisperFeatureExtractor`'s front end (80 Slaney bins as the `mel-filters`
attachment, n_fft 400, hop 160, 30-s windows). The 2.6 code path is the same as 4.5's (the processor's `audio_feature_extract` instead of
`process_audio_batch`, same features and lengths). Checked tower-only (`MiniCpmoAudioTowerTests.Minicpmo26_*`, CPU; the test builds the source from the
mapping's audio part, the full checkpoint being 17 GB) against `minicpmo_audio_reference.py` given the checkpoint folder (float32 on the bf16
weights), which `minicpmo_audio_remote_check.py` checks against 2.6's own remote code (8.6e-6 of 10.5 on the 3-s clip, 7.8e-5 of 30 on the 32-s
concatenation): the engine is 2.9e-5 of 10.5, 5.5e-4 of 30 and 2.6e-4 of 29.5 (the 29-s `indian-accent` clip) from it. Assets: artifact
`models/minicpmo26-audio-tower-issue-780.tar.gz` (into `~/models/hf/`: config.json and a model.safetensors holding only the audio tensors, fetched
by byte ranges of shard 4, plus the wavs and references). GPU on CUDA (#778): 7.8e-3 of 10.5 and 5.5e-2 of 30 (rms 4.8e-4 / 9.5e-4).

**MiniCPM-o audio chat (#777, 2026-12-02).** The audio GGUF loads as the `audio` auxiliary source (`AuxiliaryRoles.Audio`; hosted `auxiliary: {audio: …}`,
`LlmLoadOptions.Auxiliary`), and `GgufImporter.FindCompanions` finds it beside a text GGUF on its own: the first `whisper` GGUF with `audio_pool_step` in
the folder's `audio/` subfolder (the Hub repo's layout) or named `*audio*` in the folder. `DecoderAdapter` merges its `decoder.audio.*` keys, mel filter
bank attachment and `audio.*` weights into the definition (so a package saved from the pair needs no companion), adds the tower as graph `audio_encode`
and the multimodal decode graph; `LlmModel.SupportsAudio` / `CreateAudioPrompts` / `EstimateAudioFootprint`. API: `AudioPrompts` (public
`IMediaEncoder` over `PooledWhisperAudioEncoder`: `WithAudio(request, AudioBuffer[])` expands each `<|audio_start|><|audio_end|>` marker into the rows'
placeholders, `AudioMedia` contents per placeholder group), `ChatPart.FromAudio(AudioData)` (WAV bytes, or decoded samples; other formats through
`ModelServiceOptions.AudioDecoder`), `ModelService(engine, template, options, images, audio)`, OpenAI `input_audio` parts on `/v1/chat/completions`,
`ChatModelOptions.AudioInput` (hosting loads the tower beside the decoder, default on). Prompt layout = openbmb's `MiniCPMO.chat` (not the streaming
paths): a message with audio is its parts joined by `\n`, each recording one group `<|audio_start|>` + `<unk>` × rows + `<|audio_end|>`
(`AudioPrompts.ChunkedPlaceholders` gives the processor's `chunk_input` layout, one group per second, instead), rendered with `use_tts_template`
(generation prompt ends in `<|tts_bos|>`) and stopped at `<|tts_eos|>` as `chat` cuts its answer there. Several recordings in one message are encoded
one by one, whereas `chat` concatenates them first (`merge_audio_from_same_content`). Checked end to end (`MiniCpmoAudioChatTests`, CPU, Q8_0 text
GGUF + F16 audio GGUF) against `tests/Sharplight.Families.Tests/tools/minicpmo_audio_chat_reference.py` (openbmb/MiniCPM-o-4_5 remote code, float32, the
README's ASR question): prompt ids equal on an 11-s clip (138 ids) and a 40-s two-window recording (432 ids), audio rows 5.6e-5 of 12.5 from the remote
code, greedy answers equal with f32 CPU activations; with the default 8-bit activations the 40-s answer flips one comma near tie and keeps the words.
`chat(do_sample=False)` is 3-beam search with repetition penalty 1.2 (`prepare_generation_config`): compare with `num_beams=1, repetition_penalty=1.0`.
References: artifact `refs/minicpmo45-audio-chat-issue-777.tar.gz` (into `~/models/gguf/MiniCPM-o-4_5/`; the GGUFs come from the Hub).

**Gemma 4 unified audio chat (`gemma4ua`, #882, 2026-12-02).** The same mmproj that holds the `gemma4uv` tower has `clip.has_audio_encoder` and
`clip.audio.projector_type` `gemma4ua`: no encoder at all (llama.cpp's `mtmd_graph_gemma4ua` / `mtmd_audio_preprocessor_gemma4ua`): the 16 kHz waveform
cut into 640-sample frames (40 ms; llama.cpp reuses `n_mel_bins` as the frame size and ignores the file's 128; the last frame zero-padded), each frame a
weightless RMS norm (eps 1e-6) and `mm.a.input_projection` (bf16 [3840, 640]): one row per frame. `ClipGgufMapping` maps the projection to
`audio.projector.weight` and writes `decoder.audio.tower` `waveform-frames` (`AudioTowerParameters.WaveformFrames`, `WaveformFramesAudioTowerGraph`,
`WaveformFramesAudioEncoder`; passes of up to 1500 frames) plus the prompt keys `decoder.audio.chat.{begin_token,row_token,end_token,marker,causal}`
(`AudioPromptLayout`). One file serves both roles: loaded as the `mmproj` auxiliary, `DecoderAdapter` takes its vision tower as before and, when it has a
chat audio tower, merges its `decoder.audio.*` keys like an `audio` source (an explicit `audio` auxiliary wins), so `LlmModel.SupportsAudio` /
`CreateAudioPrompts` work on the pair and a saved package needs no companion. Prompt: the chat template writes `<|audio|>` for an audio part (the parts go
to the template, not flattened as for MiniCPM-o; `AudioPrompts.FlattensTurns`), which `WithAudio` expands to `<|audio>` + `<|audio|>` × rows + `<audio|>`
(transformers' processor; libmtmd's `aud_beg` / `aud_end` with the rows between); the media rows enter unscaled as the image rows. Audio rows are causal
(`mtmd_decode_use_non_causal` is false for audio), while the decoder's image rows look ahead in the sliding layers, so `AudioPrompts.CausalRows` writes an
explicit `PromptLookahead` (0 for audio rows, each earlier image's span as the implicit rule would). Verified on gemma-4-12b-it-qat-q4_0
(`Gemma4UnifiedAudioTests`, CPU, Mac mini): on a 3-s clip the 75 rows are 4e-7 relative rms from a float64 numpy port
(`tests/Sharplight.Vision.Tests/tools/gemma4ua_reference.py`) and 1.34e-3 from libmtmd (its bf16 projection; the numpy port is 1.34e-3 from it too,
`mtmd_image_embeddings.c` takes audio files now), and "Transcribe this audio." through `ModelService` gives libmtmd's 95 prompt rows and its greedy answer
(`mtmd_greedy.c`, llama.cpp b12774 CPU; smallest margin 0.63). Assets: `audio-reference/` in the model folder, artifact
`refs/gemma4ua-audio-reference-issue-882.tar.gz`. GPU rows not run yet.

**Qwen2.5-Omni thinker (#869, 2026-12-02).** The HF release folders (`Qwen/Qwen2.5-Omni-3B`, `-7B`; `model_type` `qwen2_5_omni`, class
`Qwen2_5OmniModel`) import through `Qwen25OmniHfMapping` as a `decoder` chat model that takes audio and images: the thinker only (`thinker.*`);
`talker.*` and `token2wav.*` (speech output) are skipped for now, as is the audio tower's `audio_bos_eos_token` table, which only the talker reads. The
thinker's Qwen2 language model and the Qwen2.5-VL tower (`thinker.visual.*`, separate `attn.q/k/v`, placeholder `<|IMAGE|>`) go through the
Qwen2.5-VL rules (`rope.sections` from `mrope_section`). The audio tower `Qwen2_5OmniAudioEncoder` is the chat audio tower `whisper-chunked`
(`AudioTowerParameters.ChunkedWhisper`, `ChunkedWhisperAudioTowerGraph`, `ChunkedWhisperAudioEncoder`): Whisper's log-mel (128 bins) over the whole
recording (the processor pads to `n_samples` = 300 s and normalizes once; longer recordings, which the processor truncates, are encoded per 300-s window),
cut into 2-s chunks (`n_window` · 2 = 200 frames) that are convolved, positioned (the sinusoid table, computed at import: it is not in the checkpoint) and
attended each on its own; the host lays up to 15 chunks per pass into 204-frame slots (zeros between them, a conv mask, per-chunk row spans) and keeps
each chunk's real rows after the pool. Rows: mean of every two, `ln_post`, `proj`. Prompt: the chat template writes `<|audio_bos|><|AUDIO|><|audio_eos|>`
per audio part (`audio.chat.marker`, several tokens now), `AudioPrompts.WithAudio` expands it to `<|audio_bos|>` + `<|AUDIO|>` × rows + `<|audio_eos|>`.
TMRoPE without video is Qwen2.5-VL's M-RoPE with every audio row on the next text position: `WithAudio` keeps an image request's `PromptPositions`,
giving the group's rows the marker's text positions onwards and moving every later row (and `NextPosition`) by the rows it adds. Not done: video and
`use_audio_in_video` (the interleaved 2-s audio / video chunks of `get_rope_index`), the talker / token2wav (part 2), GPU runs.
Checked (`Qwen25OmniAudioChatTests`, CPU, Mac mini) against `tests/Sharplight.Families.Tests/tools/qwen25_omni_reference.py` (transformers 5.25
`Qwen2_5OmniThinkerForConditionalGeneration`, float32 activations; the 3B with `--bf16`: bf16 weights upcast per module call): rendered prompt text,
prompt ids, `get_rope_index` positions, audio rows, greedy ids and every step's top-5 log-probabilities. Qwen2.5-Omni-3B ("What does the speaker say in
this recording?" + jfk.wav, 305 prompt rows / 275 audio rows; "Transcribe the recording." + jfk × 4 = 44 s, 1126 / 1100 rows, three tower passes):
audio rows 1.0e-5 / 2.4e-5 relative RMS, greedy answers identical ("The speaker says, "And so my fellow Americans, ask not what your country can do for
you, ask what you can do for your country.""), top-5 log-probabilities within 7.1e-3 / 7.4e-3. A tiny random checkpoint (`make-tiny`; 11-s, 44-s and
2.3-s clips, the last ending in a part-filled chunk, and an image + audio turn whose positions cover the image grid): rows 3e-7, log-probabilities
3e-4, ids and positions identical. Assets: artifacts `models/tiny-random-qwen2_5-omni-issue-869.tar.gz` (into `~/models/hf`) and
`refs/qwen25-omni-3b-refs-issue-869.tar.gz` (into `~/models/hf/Qwen2.5-Omni-3B`).

**MiniCPM-V resampler safetensors (#172).** openbmb's remote-code releases (`model_type` `minicpmv`, class `MiniCPMV`: `vpm.*` tower, `resampler.*`,
`llm.*` text model) import through `MiniCpmVResamplerHfMapping` into the same canonical `decoder` + `vision.resampler.*` model as the GGUF pair. The
text model is chosen by config.json's `version`: 2.5 Llama 3, 2.6 Qwen2, 4.0 Llama with longrope (openbmb's MiniCPM-V-4 ships a plain
`LlamaForCausalLM`, no `scale_emb`), 4.5 Qwen3; other versions (2.0) are refused. MiniCPM-o 2.6 (`model_type` `minicpmo`, class `MiniCPMO`, version 2.6, #773) goes through the same mapping: MiniCPM-V 2.6's tower + Qwen2 text model, plus (#780) its `apm.*` (Whisper audio encoder) and `audio_projection_layer.*` tensors as the pooled Whisper audio tower (section 7, "MiniCPM-o 2.6 audio tower"); `tts.*` is skipped, and the chat path does not use the audio tower yet (#777). The fused `attn.in_proj_weight` / `_bias`
split into q / k / v rows, `proj` (applied as x · proj) is transposed, `drop_vision_last_layer` drops the last tower layer, slicing settings come
from preprocessor_config.json (`scale_resolution`, `max_slice_nums`, `slice_mode`, `norm_mean` / `norm_std`), then `slice_config`. The image rows
enter unscaled (`embeddings.text_scaled` false): the remote code scales only token embeddings, and only when the text config has a `scale_emb`
(none does; such a config is refused), whereas the GGUF surgery divides `proj` by `scale_emb` because llama.cpp scales every row. MiniCPM-V 4.0's
HF tokenizer (legacy SentencePiece) prepends `▁` to every text segment after a special token, so its processor writes `<image_id>▁0</image_id>`
and `▁\n` between slice rows; the layout writes such pieces as plain text when the tokenizer has no single token for them
(`Qwen35Multimodal.MiniCpmVText`). Verified: the tiny 4.5 / 2.5 checkpoints give the mmproj's vision parameters (`text_scaled` aside) and
tensors bit for bit (`MappingTests.Minicpmv_resampler_safetensors_give_the_mmproj_tower`; the generator stores the patch kernel at f16 values, as
the converter does) and pass `Tiny_qwen_vl_image_prompt_matches_transformers` (embeddings 7.6e-6 / 2.4e-6, the processor's ids, logits, greedy);
the real MiniCPM-V-4 (bf16, CPU) against the remote code in float32 on the same weights (`minicpmv_resampler_hf_reference.py`,
`MiniCpmVResamplerTests.Hf_release_matches_the_remote_code`, references `hf-reference-moon-<size>.json` in the checkpoint folder, artifact
`refs/minicpmv4-hf-reference-issue-172.tar.gz`): the assembled image block equals the processor's ids, and 48 greedy tokens are identical on 448×448
and 896×448 without teacher forcing (smallest reference margins 0.03 / 0.16). Since #774 the test feeds the engine's own tokens of the rendered
chat prompt (before, `<unk>\n` gave `\n ▁Describe` instead of the fast tokenizer's `▁ \n Describe` and the reply parted at step 3): the HF import
keeps a user-defined piece of tokenizer.model user-defined (a split point) only when tokenizer.json lists it in `added_tokens`, otherwise it becomes a
normal piece, as the fast tokenizer reaches it by BPE merges inside a segment (MiniCPM-V 4.0: 1005 of 1086, `\n`, `\t`, HTML tags; Gemma's are all
added tokens). GGUF files keep llama.cpp's user-defined split points. `SentencePieceUserDefinedTests` (Import.HuggingFace.Tests) compares with
`tokenizers` 0.22 on a synthetic model and on `~/models/hf/MiniCPM-V-4-tokenizer` (openbmb/MiniCPM-V-4's tokenizer and config files; skipped without).
Real releases (#773, bf16 on the CPU against the remote code in float32, references `refs/minicpmv-hf-references-issue-773.tar.gz`): MiniCPM-V-4_5
48 greedy tokens identical on 448×448 and 896×448 (the same texts as llama.cpp on the Q8_0 GGUF, the 896×448 one starting a thinking block);
MiniCPM-Llama3-V-2_5 identical on 448×448, on 896×448 one near tie at step 6 (reference margin 0.07, engine deficit 0.003; teacher forced, every other
step agrees; the overview carries the `torch.bucketize` tie noted for the tower); MiniCPM-o-2_6 identical on both. For 4.5, 2.5 and o-2.6 the
engine's own tokenization of the rendered chat template equals the processor's text ids (2.5's template writes `bos_token` itself; MiniCPM-o's is
Qwen2's with its default system prompt). MiniCPM-V-2_6 itself is gated (our token has no access); MiniCPM-o-2_6 has its tower and text model
layout. Reference runs: `minicpmv_resampler_hf_reference.py ... --cache` (KV cache: the plain loop costs ~2 min per step on 8B 896×448 prompts);
MiniCPM-o's remote code also imports soundfile, librosa and torchaudio (2.6 CPU in `~/venvs/minicpmv`) and needs `image_processing_minicpmv.py`
copied into `~/.cache/huggingface/modules/transformers_modules/MiniCPM-o-2_6/` (transformers 4.51 does not copy it for the processor); start the
two sizes one after the other (they race on that module cache).

mmproj assets downloaded: Qwen3.8-Flash-Next-UD-Q4_K_XL (F16), Qwen3.6-35B-A3B (F16), Qwen3-VL-2B-Instruct (F16), gemma-3-4b-it (f16), Ministral-3-3B-Instruct-2512 (BF16), LFM2-VL-450M (F16), InternVL3-1B-Instruct (f16, Q8_0), InternVL3.5-1B / 2B (BF16), InternVL2.5-1B / 4B (f16), InternVL2.5-2B (f16) / 26B (f16 mmproj, Q8_0; converted, #147), InternVL3-38B-Instruct (F16 mmproj, Q4_K_M, BF16) / 78B (F16 mmproj, Q4_K_M), MiniCPM-V-4.6 (F16 + f16), MiniCPM-V-4.7-1B (F16 + f16, 16x and 4x), MiniCPM-V-4_5 / MiniCPM-V-2_6 / MiniCPM-V-4 / MiniCPM-Llama3-V-2_5 (openbmb Q8_0 + f16 mmproj, #141). Priority: Qwen3-VL (DeepStack) with Wave 1b, then SigLIP/Gemma-3 and Pixtral.

## 8. Test assets and llama.cpp reference outputs

### 8.1 GGUF models (`~/models/gguf/<name>/`)

Reference = llama.cpp b11177 CUDA build, `llama-completion`, greedy (`--temp 0 --top-k 1 --seed 1`), 16 tokens, prompt `The capital of France is`, `-c 512 -no-cnv --no-display-prompt`. Models up to ~25 GB fully offloaded (`-ngl 99`); Qwen3-Coder-Next (48 GB) used llama.cpp's default memory fitting; Qwen3.8-Flash-Next (111 GB) ran with `-ngl 0` (CPU weights, mmap) because another process held about 50 GB of the 96 GB GPU. `\n` marks a newline in the output. Output text begins right after the prompt.

| Dir | File | Size | arch (llama.cpp) | file type | rc | llama.cpp output (16 tokens) |
|---|---|---|---|---|---|---|
| DeepSeek-V2-Lite-Chat | DeepSeek-V2-Lite-Chat-Q4_K_M.gguf | 10.36 GB | deepseek2 | Q4_K_M | 0 | ` Paris.\n\nThe official language of France is French.\n\nThe currency\n\n` |
| MiniCPM3-4B | minicpm3-4b-q4_k_m.gguf | 2.47 GB | minicpm3 | Q4_K_M | 0 | ` Paris.\n\n- Paris, the capital of France, is a city of\n\n` |
| GLM-4-9B-0414 | GLM-4-9B-0414-Q4_K_M.gguf | 6.17 GB | glm4 | Q4_K_M | 0 | ` Paris. It is one of the most beautiful cities in the world. It is\n\n` |
| granite-4.0-h-350m | granite-4.0-h-350m-Q4_K_M.gguf | 0.22 GB | granitehybrid | Q4_K_M | 0 | ` Paris. [end of text]\n\n\n` |
| granite-4.0-h-tiny | granite-4.0-h-tiny-Q4_K_M.gguf | 4.23 GB | granitehybrid | Q4_K_M | 0 | ` Paris." That's a fact. But the sample output is "Paris". So\n\n` |
| granite-3.1-1b-a400m-instruct | granite-3.1-1b-a400m-instruct-Q4_K_M.gguf | 0.82 GB | granitemoe | Q4_K_M | 0 | ` Paris.\n\nThe capital of Germany is Berlin.\n\nThe\n\n` |
| granite-3.3-2b-instruct | granite-3.3-2b-instruct-Q4_K_M.gguf | 1.55 GB | granite | Q4_K_M | 0 | ` Paris.\nThe capital of Germany is Berlin.\nThe capital of\n\n` |
| Falcon-H1-0.5B-Instruct | Falcon-H1-0.5B-Instruct-Q4_K_M.gguf | 0.31 GB | falcon-h1 | Q4_K_M | 0 | ` Paris. Paris is known for its iconic landmarks such as the Eiffel\n\n` |
| mamba-130m-hf | mamba-130m-hf.Q4_K_M.gguf | 89.9 MB | mamba | Q4_K_M | 0 | ` now part of the city of Font-les-Mines.\n\nHistory\n\n` |
| mamba2-130m-hf | mamba2-130m-hf-q8_0.gguf | 0.18 GB | mamba2 | Q8_0 | 0 | ` a city of the French people, and the capital of France is a city of\n\n` |
| rwkv-6-world-1b6 | rwkv-6-world-1.6b-Q8_0.gguf | 1.75 GB | rwkv6 | Q8_0 | 0 | ` Paris.\nThe capital of the United States is Washington, D.C.\n\n` |
| rwkv7-g1h-1.5b | rwkv7-g1h-1.5b-20260710-ctx10240.i1-Q4_K_M.gguf | 1.09 GB | rwkv7 | Q4_K_M | 0 | ` Paris.\nThe capital of France is Paris.\nThe capital of France is\n\n` |
| phi-2 | phi-2.Q4_K_M.gguf | 1.79 GB | phi2 | Q4_K_M | 0 | ` Paris.\n [end of text]\n\n\n` |
| gemma-3n-E2B-it | gemma-3n-E2B-it-Q4_K_M.gguf | 3.03 GB | gemma3n | Q4_K_M | 0 | ` Paris.\n\nThis statement is true.\n\nFinal Answer: The final answer is\n\n` |
| gemma-3-4b-it | gemma-3-4b-it-Q4_K_M.gguf | 2.49 GB | gemma3 | Q4_K_M | 0 | ` Paris.\n\nParis is a global center for art, fashion, gastronomy, and\n\n` |
| gemma-3-4b-it | mmproj-model-f16.gguf | 0.85 GB | clip | mmproj | - | (projector, no text generation) |
| c4ai-command-r7b-12-2024 | c4ai-command-r7b-12-2024-Q4_K_M.gguf | 5.06 GB | cohere2 | Q4_K_M | 0 | ` Paris, which is also the largest city in the country. The city is located\n\n` |
| aya-expanse-8b | aya-expanse-8b-Q4_K_M.gguf | 5.06 GB | command-r | Q4_K_M | 0 | ` Paris. It is located in the north-central part of the country, on\n\n` |
| starcoder2-3b | starcoder2-3b-Q4_K_M.gguf | 1.85 GB | starcoder2 | Q4_K_M | 0 | ` Paris.",\n        "The capital of Germany is Berlin.",\n        "The\n\n` |
| internlm2_5-1_8b-chat | internlm2_5-1_8b-chat-Q4_K_M.gguf | 1.17 GB | internlm2 | Q4_K_M | 0 | ` Paris. The French language is spoken in France, and also in several countries in\n\n` |
| MiniCPM4.1-8B | MiniCPM4.1-8B-Q4_K_M.gguf | 4.97 GB | minicpm | Q4_K_M | 0 | ` Paris.\n[A]. Berlin\n[B]. Madrid\n[\n\n` |
| ERNIE-4.5-0.3B-PT | ERNIE-4.5-0.3B-PT-Q4_K_M.gguf | 0.24 GB | ernie4_5 | Q4_K_M | 0 | `...\n\nThe capital of France is Paris. [end of text]\n\n\n` |
| ERNIE-4.5-21B-A3B-PT | ERNIE-4.5-21B-A3B-PT-Q4_K_M.gguf | 13.33 GB | ernie4_5-moe | Q4_K_M | 0 | ` Paris. The capital of Italy is Rome. The capital of Spain is Madrid.\n\n` |
| Hunyuan-0.5B-Instruct | tencent_Hunyuan-0.5B-Instruct-Q4_K_M.gguf | 0.35 GB | hunyuan-dense | Q4_K_M | 0 | ` " " " " " " " " " " " " " " " "\n\n` |
| SmolLM3-3B | SmolLM3-Q4_K_M.gguf | 1.92 GB | smollm3 | Q4_K_M | 0 | ` Paris. The Eiffel Tower is a famous landmark in Paris. The E\n\n` |
| EXAONE-3.5-2.4B-Instruct | EXAONE-3.5-2.4B-Instruct-Q4_K_M.gguf | 1.64 GB | exaone | Q4_K_M | 0 | ` Paris. Paris is located in northern France on the Seine River. Paris is\n\n` |
| EXAONE-4.0-1.2B | EXAONE-4.0-1.2B-Q4_K_M.gguf | 0.81 GB | exaone4 | Q4_K_M | 0 | ` is is is is is is is [end of text]\n\n\n` |
| gpt-oss-20b | gpt-oss-20b-MXFP4.gguf | 12.11 GB | gpt-oss | MXFP4_MOE | 0 | ` Paris."\n\nSure! Here's a simple example of a Python program that uses the\n\n` |
| LFM2.5-1.2B-Instruct | LFM2.5-1.2B-Instruct-Q4_K_M.gguf | 0.73 GB | lfm2 | Q4_K_M | 0 | ` the city of Paris. It is the most populous city in the country and\n\n` |
| LFM2.5-8B-A1B | LFM2.5-8B-A1B-Q4_K_M.gguf | 5.16 GB | lfm2moe | Q4_K_M | 0 | ` Paris. city of London is the capital of the United Kingdom. capital of France\n\n` |
| OLMo-2-0425-1B-Instruct | OLMo-2-0425-1B-Instruct-Q4_K_M.gguf | 0.94 GB | olmo2 | Q4_K_M | 0 | ` Paris, and the largest city in France is Lyon. Lyon is known for its\n\n` |
| Ministral-3-3B-Instruct-2512 | Ministral-3-3B-Instruct-2512-BF16-mmproj.gguf | 0.84 GB | clip | mmproj | - | (projector, no text generation) |
| Ministral-3-3B-Instruct-2512 | Ministral-3-3B-Instruct-2512-Q4_K_M.gguf | 2.15 GB | mistral3 | Q4_K_M | 0 | ` Paris. It is the largest city in France and the second largest city in Europe\n\n` |
| stablelm-2-1_6b | stablelm-2-1_6b.q4_k_m.gguf | 1.03 GB | stablelm | Q4_K_M | 0 | ` a city of great historical and cultural significance. The city is the capital of France\n\n` |
| gpt2 | gpt2.Q4_K_M.gguf | 0.11 GB | gpt2 | Q4_K_M | 0 | ` the capital of the Republic of France, and the capital of the Republic of the\n\n` |
| pythia-160m | pythia-160m.Q4_K_M.gguf | 0.11 GB | gptneox | Q4_K_M | 0 | ` located in the city of St-Germain-en-Laye. The\n\n` |
| bloom-560m | bloom-560m.Q4_K_M.gguf | 0.56 GB | bloom | Q4_K_M | 0 | ` Paris. The capital of Belgium is Brussels. The capital of Germany is Berlin.\n\n` |
| flan-t5-small | flan-t5-small.Q4_K_M.gguf | 94.5 MB | t5 | Q4_K_M | 0 | ` France [end of text]\n\n\n` |
| Nemotron-Mini-4B-Instruct | Nemotron-Mini-4B-Instruct-Q4_K_M.gguf | 2.70 GB | nemotron | Q4_K_M | 0 | ` Paris, which is also the country's largest city.\n\n- The\n\n` |
| AI21-Jamba-Reasoning-3B | jamba-reasoning-3b-Q4_K_M.gguf | 1.93 GB | jamba | Q4_K_M | 0 | ` Paris.\n\nThe capital of Germany is Berlin.\n\nThe capital of\n\n` |
| Apertus-8B-Instruct-2509 | Apertus-8B-Instruct-2509-Q4_K_M.gguf | 5.06 GB | apertus | Q4_K_M | 0 | ` Paris, which is also the country's largest city. thus, the answer is\n\n` |
| AFM-4.5B | AFM-4.5B-Q4_K_M.gguf | 2.92 GB | arcee | Q4_K_M | 0 | ` Paris," is a true statement.\n\nTrue.\n\nThe Eiffel Tower is\n\n` |
| SmallThinker-4BA0.6B-Instruct | SmallThinker-4B-A0.6B-Instruct.Q8_0.gguf | 4.55 GB | smallthinker | Q8_0 | 0 | ` Paris. actually, the capital of France is Paris. The capital of France is\n\n` |
| OpenELM-270M-Instruct | OpenELM-270M-Instruct.Q4_K_M.gguf | 0.18 GB | openelm | Q4_K_M | 0 | ` the city of Paris, which is the largest metropolis in the country. The\n\n` |
| Nanbeige4.2-3B | Nanbeige_Nanbeige4.2-3B-Q4_K_M.gguf | 2.68 GB | nanbeige | Q4_K_M | 0 | ` Paris.\n</think>\n\nHere are the **top 5 most important things\n\n` |
| Qwen3-VL-2B-Instruct | Qwen3VL-2B-Instruct-Q4_K_M.gguf | 1.11 GB | qwen3vl | Q4_K_M | 0 | ` Paris, and the capital of Germany is Berlin. If the capital of France is\n\n` |
| Qwen3-VL-2B-Instruct | mmproj-Qwen3VL-2B-Instruct-F16.gguf | 0.82 GB | clip | mmproj | - | (projector, no text generation) |
| Phi-4-mini-instruct | Phi-4-mini-instruct-Q4_K_M.gguf | 2.49 GB | phi3 | Q4_K_M | 0 | ` Paris. Paris is the capital of France. Paris is located in France. Paris\n\n` |
| Mistral-7B-Instruct-v0.3 | Mistral-7B-Instruct-v0.3-Q4_K_M.gguf | 4.37 GB | llama | Q4_K_M | 0 | ` Paris, but the largest city is Marseille.\n\nMarseille\n\n` |
| bitnet-b1.58-2B-4T | bitnet-2b4t-tq2_0.gguf | 1.20 GB | bitnet | TQ2_0 | 0 | ` the capital of France. The capital of France is the capital of France.The\n\n` |
| LFM2-VL-450M | LFM2-VL-450M-Q8_0.gguf | 0.38 GB | lfm2 | Q8_0 | 0 | ` Paris. The capital of France is Paris. [end of text]\n\n\n` |
| LFM2-VL-450M | mmproj-LFM2-VL-450M-F16.gguf | 0.19 GB | clip | mmproj | - | (projector, no text generation) |
| Qwen3.8-Flash-Next-UD-Q4_K_XL | Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf (+3 shards) | 111.33 GB | qwen4exp | Q4_K_M | 0 | ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome.\n\n` |
| Qwen3.8-Flash-Next-UD-Q4_K_XL | mmproj-F16.gguf | 0.90 GB | clip | mmproj | - | (projector, no text generation) |
| Qwen3-Coder-Next | Qwen3-Coder-Next-Q4_K_M.gguf | 48.53 GB | qwen3next | Q4_K_M | 0 | ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome.\n\n` |
| Qwen3.6-35B-A3B | Qwen3.6-35B-A3B-UD-Q4_K_M.gguf | 22.13 GB | qwen35moe | Q4_K_M | 0 | ` Paris, a city renowned for its iconic landmarks such as the Eiffel Tower,\n\n` |
| Qwen3.6-35B-A3B | mmproj-F16.gguf | 0.90 GB | clip | mmproj | - | (projector, no text generation) |

Notes: (a) The Qwen3.8-Flash-Next GGUF directory is named after its quant (`...-UD-Q4_K_XL`, 111 GB, Unsloth) while its HF config lives in `hf/Qwen3.8-Flash-Next`. No GGUF of this model at or below ~50 GB exists (smallest: 66 GB IQ1_S). An AtomicChat file labelled `4.27bpw-Q4_K_M` (94.5 GB) was downloaded first and deleted again: its tensors are IQ2_S/IQ3_S/IQ4_NL/Q8_0 plus a Q5_1 n-gram table, which Sharplight cannot run today; llama.cpp b11177 loaded it and greedy-generated ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome.` (a different quant, so not a parity reference). (b) Qwen3-Coder-Next 'Q4_K_M' is a plain 48.5 GB Unsloth file (the ~50 GB Next-class model). (c) Outputs of chat/instruct models given a raw prompt without a chat template are sometimes degenerate (EXAONE-4.0, Hunyuan-0.5B); that is what llama.cpp produces and is still a valid greedy reference. (d) rwkv-6/7, mamba, jamba, flan-t5 and the other non-transformer models all loaded and generated in b11177.

### 8.2 Hugging Face checkpoints (`~/models/hf/<name>/`)

Tiny random checkpoints (weights random, structure real) are for graph/shape/mapping tests against transformers; `config + tokenizer` entries are real model configs without weights.

| Dir | Size | Contents |
|---|---|---|
| tiny-random-qwen3.8-flash-next | 33.8 MB | model_type `qwen4_exp`, 1 safetensors |
| tiny-random-qwen3-next-moe | 21.6 MB | model_type `qwen3_next`, 1 safetensors |
| tiny-random-qwen3.5-moe | 30.1 MB | model_type `qwen3_5_moe`, 1 safetensors |
| tiny-random-qwen3.6-moe | 32.3 MB | model_type `qwen3_5_moe`, 1 safetensors |
| tiny-random-qwen3.8-moe | 36.0 MB | model_type `qwen3_5_moe_text`, 1 safetensors |
| tiny-random-qwen3-vl-moe | 22.2 MB | model_type `qwen3_vl_moe`, 1 safetensors |
| tiny-random-deepseek-v3.1 | 20.2 MB | model_type `deepseek_v3`, 1 safetensors |
| tiny-random-deepseek_v32 | 16.8 MB | model_type `deepseek_v32`, 1 safetensors |
| tiny-random-minicpm3 | 87.2 MB | model_type `minicpm3`, 1 safetensors |
| tiny-random-glm-4 | 29.7 MB | model_type `glm4`, 1 safetensors |
| tiny-random-glm-4-moe | 25.1 MB | model_type `glm4_moe`, 1 safetensors |
| tiny-random-glm-4.7-flash | 31.8 MB | model_type `glm4_moe_lite`, 1 safetensors |
| tiny-random-falcon-h1 | 26.2 MB | model_type `falcon_h1`, 1 safetensors |
| tiny-random-granite-4.0-h | 21.4 MB | model_type `granitemoehybrid`, 1 safetensors |
| tiny-random-granite-moe-hybrid | 21.4 MB | model_type `granitemoehybrid`, 1 safetensors |
| tiny-random-granite | 11.4 MB | model_type `granite`, 1 safetensors |
| tiny-random-granite-moe | 17.9 MB | model_type `granitemoe`, 1 safetensors |
| tiny-random-kimi-linear | 14.5 MB | model_type `kimi_linear`, 1 safetensors |
| tiny-random-kimi-k3 | 0.14 GB | model_type `kimi_k3`, 1 safetensors |
| tiny-random-lfm2 | 13.5 MB | model_type `lfm2`, 1 safetensors |
| tiny-random-lfm2-moe | 15.0 MB | model_type `lfm2_moe`, 1 safetensors |
| tiny-random-gpt-oss | 41.6 MB | model_type `gpt_oss`, 1 safetensors |
| tiny-random-gpt-oss-mxfp4 | 41.0 MB | model_type `gpt_oss`, 1 safetensors |
| tiny-random-smollm3 | 33.8 MB | model_type `smollm3`, 1 safetensors |
| tiny-random-seed-oss | 16.9 MB | model_type `seed_oss`, 1 safetensors |
| tiny-random-hunyuan-dense-v1 | 6.3 MB | model_type `hunyuan_v1_dense`, 1 safetensors |
| tiny-random-hunyuan-moe | 21.7 MB | model_type `hunyuan`, 1 safetensors |
| tiny-random-ernie-4.5 | 14.8 MB | model_type `ernie4_5`, 1 safetensors |
| tiny-random-ernie-4.5-moe | 14.5 MB | model_type `ernie4_5_moe`, 1 safetensors |
| tiny-random-minicpm4 | 17.4 MB | model_type `minicpm`, 1 safetensors |
| tiny-random-bailing-moe-v2 | 18.2 MB | model_type `architectures BailingMoeV2ForCausalLM (no model_type; remote code)`, 1 safetensors |
| tiny-random-mistral-3 | 36.8 MB | model_type `mistral3`, 1 safetensors |
| tiny-random-apertus | 21.5 MB | model_type `apertus`, 1 safetensors |
| tiny-random-phi-moe | 8.6 MB | model_type `phimoe`, 1 safetensors |
| tiny-random-llama-4 | 41.6 MB | model_type `llama4`, 1 safetensors |
| tiny-random-gemma-3n | 62.9 MB | model_type `gemma3n`, 1 safetensors |
| tiny-random-minimax-m2 | 28.5 MB | model_type `minimax_m2`, 1 safetensors |
| tiny-random-exaone | 21.5 MB | model_type `exaone`, 1 safetensors |
| tiny-random-internlm2 | 0.10 GB | model_type `internlm2`, 1 safetensors |
| tiny-random-phi3 | 14.9 MB | model_type `phi3`, 1 safetensors |
| tiny-Cohere2ForCausalLM | 25.6 MB | model_type `cohere2`, 1 safetensors |
| tiny-CohereForCausalLM | 24.2 MB | model_type `cohere`, 1 safetensors |
| tiny-random-T5Model | 3.2 MB | model_type `t5`, config + tokenizer only (the hub repo ships pytorch_model.bin, not downloaded; convert to safetensors if needed) |
| tiny-random-BloomForCausalLM | 0.5 MB | model_type `bloom`, 1 safetensors |
| tiny-random-GPTNeoXForCausalLM | 0.5 MB | model_type `gpt_neox`, 1 safetensors |
| tiny-random-gemma-3 | 56.4 MB | model_type `gemma3`, 1 safetensors |
| tiny-random-glm-4.5 | 25.1 MB | model_type `glm4_moe`, 1 safetensors |
| tiny-random-qwen3 | 35.5 MB | model_type `qwen3`, 1 safetensors |
| tiny-random-ernie-4.5-vl-moe | 5.9 MB | model_type `ernie4_5_moe_vl`, 1 safetensors |
| tiny-random-MambaForCausalLM | 0.2 MB | model_type `mamba`, 1 safetensors |
| tiny-random-OlmoForCausalLM | 16.5 MB | model_type `olmo`, 1 safetensors |
| tiny-random-Olmo2ForCausalLM | 35.4 MB | model_type `olmo2`, 1 safetensors |
| tiny-random-Starcoder2ForCausalLM | 0.2 MB | model_type `starcoder2`, 1 safetensors |
| tiny-random-MixtralForCausalLM | 12.6 MB | model_type `mixtral`, 1 safetensors |
| tiny-random-FalconForCausalLM | 0.3 MB | model_type `falcon`, 1 safetensors |
| tiny-random-StableLmForCausalLM | 0.8 MB | model_type `stablelm`, 1 safetensors |
| tiny-random-PhiForCausalLM | 0.4 MB | model_type `phi`, 1 safetensors |
| tiny-random-RwkvForCausalLM | 0.0 MB | model_type `rwkv`, config + tokenizer only (the hub repo ships pytorch_model.bin, not downloaded; convert to safetensors if needed) |
| tiny-random-Qwen2MoeForCausalLM | 55.1 MB | model_type `qwen2_moe`, 1 safetensors |
| tiny-random-GPTJForCausalLM | 0.1 MB | model_type `gptj`, config + tokenizer only (the hub repo ships pytorch_model.bin, not downloaded; convert to safetensors if needed) |
| tiny-random-MptForCausalLM | 0.0 MB | model_type `mpt`, config + tokenizer only (the hub repo ships pytorch_model.bin, not downloaded; convert to safetensors if needed) |
| tiny-random-ModernBertForMaskedLM | 10.4 MB | model_type `modernbert`, 1 safetensors |
| tiny-random-BartForCausalLM | 0.1 MB | model_type `bart`, config + tokenizer only (the hub repo ships pytorch_model.bin, not downloaded; convert to safetensors if needed) |
| ERNIE-4.5-0.3B-PT | 0.73 GB | model_type `ernie4_5`, 1 safetensors |
| Hunyuan-0.5B-Instruct | 1.08 GB | model_type `hunyuan_v1_dense`, 1 safetensors |
| granite-4.0-h-350m | 0.69 GB | model_type `granitemoehybrid`, 1 safetensors |
| Falcon-H1-0.5B-Instruct | 1.05 GB | model_type `falcon_h1`, 1 safetensors |
| mamba-130m-hf | 0.52 GB | model_type `mamba`, 1 safetensors |
| mamba2-130m-hf | 0.52 GB | model_type `mamba2`, 1 safetensors |
| OLMo-2-0425-1B-Instruct | 2.98 GB | model_type `olmo2`, 1 safetensors |
| granite-3.1-1b-a400m-instruct | 2.67 GB | model_type `granitemoe`, 1 safetensors |
| EXAONE-4.0-1.2B | 2.57 GB | model_type `exaone4`, 1 safetensors |
| LFM2.5-1.2B-Instruct | 2.35 GB | model_type `lfm2`, 1 safetensors |
| Qwen3-VL-2B-Instruct | 4.27 GB | model_type `qwen3_vl`, 1 safetensors |
| SmolLM3-3B | 6.17 GB | model_type `smollm3`, 2 safetensors |
| Qwen3.8-Flash-Next | 23.1 MB | model_type `qwen4_exp`, config + tokenizer + safetensors index only (weights deliberately not downloaded: too large) |
| Qwen3-Coder-Next | 18.3 MB | model_type `qwen3_next`, config + tokenizer + safetensors index only (weights deliberately not downloaded: too large) |
| Qwen3.6-35B-A3B | 23.0 MB | model_type `qwen3_5_moe`, config + tokenizer + safetensors index only (weights deliberately not downloaded: too large) |

### 8.3 Regenerating the test assets

The tests skip a case whose model file is missing, so a fresh machine only needs the files below (no network access at test time). Use a
Python venv (torch CPU, transformers 5.23, gguf, safetensors, sentencepiece, huggingface_hub, diffusers, onnx) and a llama.cpp checkout
(`LLAMA_SRC`, a build of 8ca5a80 / b11177 for the llama.cpp references). `MODELS` is `~/models`.

| Asset | How |
|---|---|
| `hf/tiny-random-*` that come from the Hub | `huggingface_hub.snapshot_download` of `hf-internal-testing/tiny-random-<Class>`, `tiny-random/<name>` (the local name is `tiny-random-<name>`), `optimum-internal-testing/` and `katuni4ka/`; `tiny-random-nemotron-h` is `optimum-intel-internal-testing/tiny-random-nemotron-h`. Repositories that ship only `pytorch_model.bin` get a safetensors file from `tools/model-assets/bin_to_safetensors.py` |
| `hf/tiny-random-*` made here | `tests/Sharplight.Families.Tests/tools/mk_tiny_*.py` (the usage line of each script), seeds fixed; they print the transformers greedy ids that the case files hold. The tokenizer-only inputs are Hub files: `Qwen2.5-0.5B-Instruct`, `ERNIE-4.5-0.3B-PT`, `gemma-4-E2B-it`, `Qwen3.5-0.8B`, `Llama-3.2-1B-Instruct`, `DeepSeek-OCR`, `HunyuanOCR`, `google/paligemma-3b-pt-224` (gated: `HF_TOKEN`) |
| remote-code generators (kimi_k3, k2_horizon, xing4_0, clef, vllm_decision2, cogvlm, `mk_tiny_remote_code.py` families) | run the model repository's own code: `tools/model-assets/stage_remote.py` downloads code and configs first, `tools/model-assets/run_remote_sandboxed.sh` then runs them in a venv of their own with an empty environment (no tokens) and offline flags |
| `gguf/tiny-random-*-f32.gguf` of HF checkpoints | `tools/model-assets/convert_all.py` (llama.cpp's converter through `convert_tiny_gguf.py`; `TINY_PRE=falcon` for the Falcon file, `TINY_PRE=auto` for the real tokenizers of glm4v, hunyuan-vl and deepseek-ocr, `TINY_CONVERT_ARGS=--mtp` for the MTP draft file of nemotron-h, `--no-mtp` for its trunk) |
| tiny Gemma 3 / Idefics3 vision-language (`hf/tiny-random-gemma3-vl`, `hf/tiny-random-idefics3` and their `gguf/` + `gguf/mmproj-*` files, #86) | `mk_tiny_siglip_vl.py <gemma3\|idefics3> <tokenizer dir> <out>` (tokenizer dirs: the json/model/txt files of `unsloth/gemma-3-4b-it` and `HuggingFaceTB/SmolVLM-256M-Instruct`), `siglip_vl_reference.py` and `siglip_vl_preprocess_reference.py` for the references (artifact `models/tiny-siglip-vl-assets-issue-98.tar.gz` holds all of these files, the Gemma 3 reference with `token_type_ids`; the older `models/tiny-siglip-vl-assets-issue-86.tar.gz` has a Gemma 3 `reference_image.json` from the causal mask, which fails `Tiny_vl_gguf_mmproj_image_prompt_matches_transformers(tiny-random-gemma3-vl)` with `logit 117491: 2.999 vs 2.971` while the embeddings check passes (#121): re-extract the #98 artifact); GGUF with llama.cpp HEAD: `convert_hf_to_gguf.py --outtype f32` (Gemma 3; Idefics3 on the Llama checkpoint `extract_idefics3_text.py` writes, since the converter only writes Idefics3's mmproj) and `convert_tiny_mmproj.py` for the mmproj |
| tiny Gemma 4 vision-language (`hf/tiny-random-gemma4-vl`, `gguf/tiny-random-gemma4-vl-f32.gguf`, `gguf/mmproj-tiny-random-gemma4-vl-f32.gguf`, #104) | `mk_tiny_siglip_vl.py gemma4 <tokenizer dir> <out>` (tokenizer.json, tokenizer_config.json, chat_template.jinja and processor_config.json of `google/gemma-4-31B-it`), `siglip_vl_reference.py` (`--mask-check` prints how far the causal and the all-layer masks move the logits); the text GGUF with HEAD's `convert_hf_to_gguf.py --outtype f32`, the mmproj with `--mmproj --outtype f32` on a copy without `lm_head.weight` (the tiny model is untied so its greedy continuation is not one repeated token; the mmproj converter cannot map that tensor). Artifact `models/tiny-gemma4-vl-assets-issue-104.tar.gz` (extract into `~/models`) |
| gemma-4-26B-A4B-it vision (`gguf/gemma-4-26B-A4B-it`, #104) | `unsloth/gemma-4-26B-A4B-it-GGUF`'s `gemma-4-26B-A4B-it-UD-Q4_K_S.gguf` and `mmproj-F16.gguf` plus `moon-912x672.png` (llama.cpp's `tools/mtmd/test-1.jpeg` resized with Pillow bicubic); the expected text is llama-mtmd-cli's: `-p "Describe this image." --temp 0 -n 64 --jinja --image-max-tokens 280 --chat-template "$(cat t.jinja)"` with `t.jinja` the GGUF's template with `enable_thinking \| default(false)` replaced by `false` (llama-mtmd-cli turns thinking on) |
| tiny Mistral 3 (`hf/tiny-random-mistral3-vl`, `gguf/tiny-random-mistral3-vl-f32.gguf`, `gguf/mmproj-tiny-random-mistral3-vl-f32.gguf`, #87) | `mk_tiny_mistral3_vl.py <tokenizer dir> <out>` (the json/jinja files of `mistralai/Ministral-3-3B-Instruct-2512`), `siglip_vl_reference.py`; the text GGUF with HEAD's `convert_hf_to_gguf.py --outtype f32`, the mmproj with `convert_tiny_mmproj.py` (which also lets the token embedding through so HEAD writes `v.token_embd.img_break` for an HF-format checkpoint). Real model: `mistralai/Ministral-3-3B-Instruct-2512-GGUF` (Q8_0, BF16 mmproj) in `gguf/Ministral-3-3B-Instruct-2512` with `moon-644x476.png` (llama.cpp's `tools/mtmd/test-1.jpeg` resized with Pillow bicubic); all but the Ministral GGUFs are in the artifact `models/tiny-mistral3-vl-assets-issue-87.tar.gz` (extract into `~/models`) |
| Pixtral-12B (`gguf/pixtral-12b/`: `pixtral-12b-Q4_K_M.gguf`, `mmproj-pixtral-12b-f16.gguf`, `moon-512x384.png`, `reference-moon-512x384.bin`, #132) | ggml-org/pixtral-12b-GGUF; the PNG is `moon-644x476.png` (above) resized to 512×384 with Pillow bicubic, the .bin libmtmd's embeddings from `mtmd_image_embeddings` (HEAD 15fcfc735); PNG and .bin are in the artifact `models/pixtral-12b-moon-issue-132.tar.gz` (extract into `~/models/gguf/pixtral-12b`) |
| tiny LFM2-VL (`hf/tiny-random-lfm2-vl`, `gguf/tiny-random-lfm2-vl-f32.gguf`, `gguf/mmproj-tiny-random-lfm2-vl-f32.gguf`, #99) and the LFM2-VL-450M preprocessing reference | `mk_tiny_siglip_vl.py lfm2_vl <tokenizer dir> <out>` (the json/jinja files of `LiquidAI/LFM2-VL-450M`), `siglip_vl_reference.py` (needs torchvision); the text GGUF from the Lfm2ForCausalLM checkpoint `extract_idefics3_text.py` writes, the mmproj with `convert_tiny_mmproj.py`. Preprocessing: `siglip_vl_preprocess_reference.py hf/LFM2-VL-450M` (the Hub checkpoint) and `convert_hf_to_gguf.py hf/LFM2-VL-450M --mmproj --outtype f16 --outfile gguf/LFM2-VL-450M/mmproj-LFM2-VL-450M-F16-head.gguf` next to `LiquidAI/LFM2-VL-450M-GGUF`'s files in `gguf/LFM2-VL-450M` |
| tiny LFM3-VL (`hf/tiny-random-lfm3-vl`, `gguf/tiny-random-lfm3-vl-f32.gguf`, `gguf/mmproj-tiny-random-lfm3-vl-f32.gguf`, #109) and LFM3-VL-2B (`hf/LFM3-VL-2B`, `gguf/LFM3-VL-2B`) | `mk_tiny_siglip_vl.py lfm3_vl <tokenizer dir> <out>` (tokenizer.json, tokenizer_config.json and chat_template.jinja of `LiquidAI/LFM3-VL-2B`; transformers >= 5.24 with `lfm3_vl`), reference `hf_image_reference.py <dir> 160 96`, the text GGUF with `convert_tiny_gguf.py` and the mmproj with `convert_tiny_mmproj.py` (llama.cpp HEAD). Real model: `LiquidAI/LFM3-VL-2B-GGUF`'s `LFM3-VL-2B-F16.gguf`, `LFM3-VL-2B-Q8_0.gguf` and `mmproj-LFM3-VL-2B-F16.gguf` plus `moon-640x480.png` (llama.cpp's `tools/mtmd/test-1.jpeg` resized bicubically with Pillow) in `gguf/LFM3-VL-2B`; the `LiquidAI/LFM3-VL-2B` checkpoint in `hf/LFM3-VL-2B` with `reference_moon.json` from `lfm3vl_reference.py hf/LFM3-VL-2B gguf/LFM3-VL-2B/moon-640x480.png hf/LFM3-VL-2B/reference_moon.json` and `reference_preprocess.json` from `siglip_vl_preprocess_reference.py hf/LFM3-VL-2B` (both need torchvision matching the torch build and run the release's remote code; ~3 min on 16 cores) |
| tiny InternVL (`hf/tiny-random-internvl`, `hf/tiny-random-internvl-rms` and their `gguf/` + `gguf/mmproj-*` files, #100) and InternVL3-1B | `mk_tiny_siglip_vl.py <internvl\|internvl_rms> <tokenizer dir> <out>` (the json/jinja/txt files of `OpenGVLab/InternVL3-1B-hf`; writes the current `model.*` tensor names and `vision_config.architectures` InternVisionModel, which llama.cpp's converter needs), `siglip_vl_reference.py`, `siglip_vl_preprocess_reference.py` (needs Pillow); HEAD's `convert_hf_to_gguf.py --outtype f32` for the text GGUF and `convert_tiny_mmproj.py` for the mmproj. Real model: `ggml-org/InternVL3-1B-Instruct-GGUF` (f16 and Q8_0 text, f16 mmproj) in `gguf/InternVL3-1B-Instruct` with `moon-448x448.png` / `moon-896x448.png` (llama.cpp's `tools/mtmd/test-1.jpeg` resized with Pillow bicubic) and `reference-moon-*.json` from `internvl_reference.py hf/InternVL3-1B-hf <png> <out> --gguf ... --mmproj ...` (the -hf checkpoint with the GGUF files' weights); all but the GGUFs and the -hf checkpoint are in the artifact `models/tiny-internvl-assets-issue-100.tar.gz` (extract into `~/models`). #137: `hf/InternVL3-1B-hf` (`OpenGVLab/InternVL3-1B-hf`) with the moon PNGs copied in and `reference-moon-*.json` from `internvl_reference.py hf/InternVL3-1B-hf <png> <out>` (transformers 5.24, the checkpoint's own weights); artifact `models/internvl3-1b-hf-references-issue-137.tar.gz` |
| tiny Llama 4 VL (`hf/tiny-random-llama4-vl`, `gguf/tiny-random-llama4-vl-f32.gguf` + `gguf/mmproj-tiny-random-llama4-vl-f32.gguf`, #130) and the Llama 4 Scout tower | `mk_tiny_llama4_vl.py <tokenizer dir> <out>` (tokenizer files of the Hub's `tiny-random/llama-4`), `siglip_vl_reference.py` and `siglip_vl_preprocess_reference.py` in a venv with torchvision (Llama4ImageProcessor has no PIL backend; torch 2.11 + torchvision 0.26 + transformers 5.24); HEAD's `convert_hf_to_gguf.py --outtype f32` and `convert_tiny_mmproj.py`. Real tower: `ggml-org/Llama-4-Scout-17B-16E-Instruct-GGUF`'s `mmproj-Llama-4-Scout-17B-16E-Instruct-f16.gguf` in `gguf/Llama-4-Scout-17B-16E-Instruct` with `moon-336x336.png` / `moon-644x476.png` (llama.cpp's `tools/mtmd/test-1.jpeg`, Pillow bicubic) and `reference-moon-*.json` from `llama4_reference.py <config dir> <png> <out> --mmproj <mmproj> --gguf-py <llama.cpp>/gguf-py` (config dir: the json files of `unsloth/Llama-4-Scout-17B-16E-Instruct`); all but the mmproj are in the artifact `models/tiny-llama4-vl-assets-issue-130.tar.gz` (extract into `~/models`) |
| tiny PaliGemma / PaliGemma 2 vision-language (`hf/tiny-random-paligemma-vl`, `hf/tiny-random-paligemma2-vl`, #105) and paligemma-3b-mix-224 | `mk_tiny_paligemma.py <paligemma-vl\|paligemma2-vl> <out>` with `TOKENIZER_DIR` set to a local copy of the ungated `fal/paligemma-3b-mix-224` (the same tokenizer files as the gated google repos), `siglip_vl_reference.py` (`--mask-check` prints the causal eager logits' distance). Real model: `fal/paligemma-3b-mix-224` in `hf/paligemma-3b-mix-224` and its bf16 copy `hf/paligemma-3b-mix-224-bf16` (`PaliGemmaForConditionalGeneration.from_pretrained(...).to(torch.bfloat16).save_pretrained(...)` plus the tokenizer / preprocessor files), each with `moon-448x448.png` (the InternVL3 one) and `reference-moon-{caption,answer}.json` from `paligemma_reference.py <dir> <png> "caption en" \| "answer en what is written in the headline of this newspaper?" <out>` (Pillow in the venv). Artifact `models/tiny-paligemma-vl-assets-issue-105.tar.gz` holds the tiny checkpoints and the moon references of both real checkpoints (extract into `~/models`). #148: `hf/tiny-random-paligemma2-vl-window` (`mk_tiny_paligemma.py paligemma2-vl-window`, window 8 < its 16 image rows) and `hf/paligemma2-3b-mix-448` (`convert_mlx_paligemma.py` on the ungated `mlx-community/paligemma2-3b-mix-448-bf16`, then the moon references as above); artifact `models/tiny-paligemma-window-assets-issue-148.tar.gz` holds the tiny checkpoint and the 448 references |
| tiny MiniCPM-V 4.6 (`hf/tiny-random-minicpmv4_6`, `hf/tiny-random-minicpmv4_6-4x` and their `gguf/` + `gguf/mmproj-*` files, #101) and MiniCPM-V-4.6 | `mk_tiny_minicpmv.py <tokenizer dir> <out> [--4x]` (the tokenizer.json / tokenizer_config.json / chat_template.jinja of `openbmb/MiniCPM-V-4.6`), `siglip_vl_reference.py`, `siglip_vl_preprocess_reference.py`; HEAD's `convert_hf_to_gguf.py --no-mtp --outtype f32` for the text GGUF (the tiny config has no MTP layers) and `convert_hf_to_gguf.py --mmproj --outtype f32` for the mmproj. Real model: `openbmb/MiniCPM-V-4.6-gguf` (F16 text, f16 mmproj) in `gguf/MiniCPM-V-4.6` with `moon-448x448.png` / `moon-896x448.png` / `moon-700x448.png` and `reference-moon-*.json` from `minicpmv_reference.py hf/MiniCPM-V-4.6 <png> <out> --mmproj ...` (the Hub checkpoint with the mmproj's tower weights; AutoProcessor needs torchvision in the venv for the model's video processor); all but the GGUFs and the Hub checkpoint are in the artifact `models/tiny-minicpmv-assets-issue-101.tar.gz` (extract into `~/models`). Safetensors import (#142): the Hub checkpoint `openbmb/MiniCPM-V-4.6` in `hf/MiniCPM-V-4.6` with the moon PNGs and `reference-moon-{,4x-}<size>.json` from `minicpmv_reference.py hf/MiniCPM-V-4.6 <png> <out> [--4x]` (no `--mmproj`), artifact `models/minicpmv4_6-hf-references-issue-142.tar.gz`; MiniCPM-V 4.7 (#258): `openbmb/MiniCPM-V-4.7-1B` in `hf/MiniCPM-V-4.7-1B` with the same PNGs and references (the reference script's video processor needs torchvision in the venv), plus `hf/tiny-random-minicpmv4_7-moe` (`mk_tiny_minicpmv.py <MiniCPM-V-4.7-1B> <out> --v47 --moe`, `siglip_vl_reference.py`), artifact `models/minicpmv47-hf-assets-issue-258.tar.gz` |
| tiny MiniCPM-V resampler releases (`hf/tiny-random-minicpmv4_5`, `hf/tiny-random-minicpmv2_5`, `gguf/tiny-random-minicpmv{4_5,2_5}-f32.gguf` + `gguf/mmproj-tiny-random-minicpmv{4_5,2_5}-f32.gguf`, #141) and the real MiniCPM-V 4.5 / 2.6 / 4.0 / Llama3-V 2.5 towers | `mk_tiny_minicpmv_resampler.py <4_5\|2_5> <release dir> <out>` (the release's code, configs and tokenizer without weights: openbmb/MiniCPM-V-4_5 or MiniCPM-Llama3-V-2_5; run sandboxed, transformers 4.51 + torchvision; it also writes the surgery outputs `minicpmv.clip`, `minicpmv.projector`, `llm/`), `minicpmv_resampler_reference.py <dir>` (writes `reference_image.json`). Text GGUF: HEAD's `convert_hf_to_gguf.py <out>/llm --outtype f32` for 4.5, `TINY_PRE=llama-bpe convert_tiny_gguf.py <llama.cpp HEAD> <out>/llm <gguf>` for 2.5; mmproj: `PYTHONPATH=gguf-py python tools/mtmd/legacy-models/minicpmv-convert-image-encoder-to-gguf.py -m <out> --minicpmv-projector <out>/minicpmv.projector --output-dir <dir> --use-f32 --minicpmv_version 6\|2`. Real models: openbmb's `MiniCPM-V-4_5-gguf` (`MiniCPM-V-4_5-Q8_0.gguf`), `MiniCPM-V-2_6-gguf`, `MiniCPM-V-4-gguf`, `MiniCPM-Llama3-V-2_5-gguf` (`ggml-model-Q8_0.gguf`), each with `mmproj-model-f16.gguf`, in `gguf/minicpmv/<release>/`, the moon images in `gguf/minicpmv/`; `vision-moon-*.json` from `PYTHONPATH=<llama.cpp>/gguf-py minicpmv_resampler_vision_reference.py <release code dir> <mmproj> <png> <out>` (the code dir of MiniCPM-o-2_6 stands in for the gated MiniCPM-V-2_6; same processor and tower). End-to-end references: `mtmd_greedy.c` (build line in the file). The tiny models and the vision references are in the artifact `models/tiny-minicpmv-resampler-assets-issue-172.tar.gz` (#141's with the HF patch kernels at f16 values; extract into `~/models`) |
| `gguf/tiny-random-*-f32.gguf` of llama.cpp-only families | `mk_tiny_gguf.py <falcon GGUF> <out dir>`; the Falcon GGUF supplies the tokenizer and **must carry the `falcon` pre-tokenizer** (otherwise every prompt tokenizes differently and the llama.cpp ids change) |
| tiny Inkling 2 Small vision-language (`hf/tiny-random-inkling2-small-vl`, `gguf/tiny-random-inkling2-small-vl-f32.gguf`, `gguf/mmproj-tiny-random-inkling2-small-vl-f32.gguf`, #129) | `mk_tiny_inkling2.py ~/models/hf 2 small-vl` (transformers 5.24; tokenizer of `hf/tiny-random-GPTNeoXForCausalLM`), `hf_image_reference.py hf/tiny-random-inkling2-small-vl 96 64 --new-tokens 16`, HEAD's `convert_tiny_gguf.py` for the text GGUF and `convert_hf_to_gguf.py --mmproj --outtype f32` for the mmproj (it keeps every tensor f32); with the rows below in the artifact `models/tiny-inkling2-vl-assets-issue-129.tar.gz` (extract into `~/models`) |
| tiny Kimi vision-language (`hf/tiny-random-kimi-vl`, `hf/tiny-random-kimi-k25-vl`, `hf/tiny-random-kimi-k31-vl` (tower only), their `gguf/` + `gguf/mmproj-*` files, #131; `hf/tiny-random-kimi-k25-vl-native` and `hf/tiny-random-kimi-k31-vl-k25text`, #168) | `mk_tiny_kimi_vl.py ~/models/hf` (then `… --native` for the two #168 directories) (transformers 5.24 with the native `kimi_k25`; tokenizer of `hf/tiny-random-GPTNeoXForCausalLM` plus the media tokens), `kimi_vl_reference.py <dir>` sandboxed with `TINY_SOURCE_DIR` = `stage_remote.py`'s stage holding `moonshotai/Kimi-VL-A3B-Instruct`'s code as `kimivl/` (Kimi-VL runs its remote MoonViT code, transformers 5 needs no more than the `is_torch_fx_available` shim the script sets), `kimi_vision_reference.py hf/tiny-random-kimi-k25-vl` and `… 64` (PNGs and `hf-kimi-*.bin`), `mtmd_image_embeddings` with the K2.5 text GGUF for the `reference-kimi-*.bin` of both towers; HEAD's `convert_tiny_gguf.py` for the text GGUFs and `convert_tiny_mmproj.py` for the mmproj files (all f32); artifact `models/tiny-kimi-vl-assets-issue-131.tar.gz` (extract into `~/models`) |
| Kimi-VL-A3B-Thinking-2506 (`gguf/Kimi-VL-A3B-Thinking-2506/`, #131) | ggml-org/Kimi-VL-A3B-Thinking-2506-GGUF's `Kimi-VL-A3B-Thinking-2506-Q4_K_M.gguf` and `mmproj-Kimi-VL-A3B-Thinking-2506-f16.gguf`, `moon-{896x896,640x480}.png` (llama.cpp's `tools/mtmd/test-1.jpeg` resized with Pillow bicubic) and `hf-moon-{size}-f16.bin` from `kimi_vl_gguf_vision_reference.py <llama.cpp> <mmproj> <png> <out>` (sandboxed, `TINY_SOURCE_DIR` as for `kimi_vl_reference.py`) |
| Kimi K2.5 / K2.6 / K3.1 real towers (`gguf/Kimi-K2.5/` with `kimi-k25-stub-text-f32.gguf`, `gguf/Kimi-K2.6/`, `gguf/Kimi-K3.1-Pro/`: mmproj, `moon-{896x896,640x480}.png`, `hf-moon-*.bin` (K3.1: `torch-moon-*.bin`), `reference-moon-*.bin`, #169) | mmproj files: bartowski/moonshotai_Kimi-K2.5-GGUF `mmproj-moonshotai_Kimi-K2.5-f16.gguf`, unsloth/Kimi-K2.6-GGUF `mmproj-F16.gguf` saved as `mmproj-Kimi-K2.6-F16.gguf`, K3.1: `fetch_hf_vision_tensors.py moonshotai/Kimi-K3.1-Pro <dir>/model.safetensors <index>` plus the repo's config.json / preprocessor_config.json, then llama.cpp HEAD `convert_hf_to_gguf.py <dir> --mmproj --outtype f16`; stub `mk_kimi_stub_text_gguf.py <llama.cpp> gguf/tiny-random-kimi-k25-vl-f32.gguf <out>`; PNGs: llama.cpp's `tools/mtmd/test-1.jpeg` resized with Pillow bicubic; references `kimi_k25_gguf_vision_reference.py <llama.cpp> <mmproj> hf- moon-*.png`, `kimi_k31_gguf_vision_reference.py <llama.cpp> <mmproj> torch- moon-*.png`, `mtmd_image_embeddings <stub> <mmproj> <png> reference-moon-<size>.bin`; everything but the K2.5 / K2.6 mmproj files is artifact `models/kimi-real-towers-issue-169.tar.gz` (extract into `~/models/gguf`) |
| tiny Hunyuan v4 Flash vision-language (`hf/tiny-random-hy-v4-flash-vl` with `sine-128x96.png`, `cos-150x70.png` and `reference-*.bin`, `gguf/tiny-random-hy-v4-flash-vl-f32.gguf` + `gguf/mmproj-tiny-random-hy-v4-flash-vl-f32.gguf`, #127; artifact `models/tiny-random-hy-v4-flash-vl-issue-127.tar.gz`) | `mk_tiny_hy_v4_flash.py --vl hf/tiny-random-hy-v4-flash <out>` (the #83 tokenizer plus the four image tokens), llama.cpp HEAD bf062c6 `convert_tiny_gguf.py` (converts the text as `HYV4FlashForCausalLM`: HEAD's text table lacks the `ForConditionalGeneration` name) and `convert_tiny_mmproj.py`; references `mtmd_image_embeddings <text gguf> <mmproj> <png> reference-<image>.bin` and `mtmd_greedy <text gguf> <mmproj> <png> prompt.txt 16` with the prompt `The picture <__media__> shows` (ids in `TinyHyV4FlashVisionTests`) |
| Inkling-2-Small vision (`gguf/Inkling-2-Small-GGUF/mmproj-{F16,BF16}.gguf`, `moon-{640x480,630x470}.png`, `hf-moon-*.bin`, `reference-moon-*.bin`, #129) | unsloth/Inkling-2-Small-GGUF's mmproj files next to the #85 cut; the PNGs are llama.cpp's `tools/mtmd/test-1.jpeg` resized bicubically with Pillow; `inkling2_vision_reference.py <llama.cpp> <mmproj> <png> hf-moon-<size>-<prec>.bin` (needs torchvision) and `mtmd_image_embeddings <cut gguf> <mmproj> <png> reference-moon-<size>-<prec>.bin` (build line in the file) |
| Inkling-2-Small cuts (`hf/Inkling-2-Small-L12-E16`, `gguf/Inkling-2-Small-GGUF/Inkling-2-Small-Q8_0-L12-E16.gguf`, #85) | `tools/truncate-hf-remote.py` / `tools/truncate-gguf-remote.py` with the arguments in the `LogprobReferenceTests` comments (about 11 and 8 GB); references `tools/inkling2-reference.py` (safetensors) and `tools/inkling2-gguf-to-hf.py` + `tools/hf-logprob-reference.py` (GGUF) |
| GGUF references | `tools/model-assets/llamacpp_ids.py <runtime dir> <gguf> <prompt> <n>` (llama-server, CPU, greedy, `return_tokens`) |
| `sd/`, `whisper.cpp/`, `audio/jfk.wav` | `ggerganov/whisper.cpp` (`ggml-*.bin`), `stable-diffusion-v1-5/stable-diffusion-v1-5` (diffusers files, `v1-5-pruned-emaonly.safetensors`), `second-state/stable-diffusion-v1-5-GGUF`, whisper.cpp `samples/jfk.wav`; the tiny SD pipeline is `tools/make-tiny-diffusion-models.py` (wip/diffusers) |
| `onnx/` | `bench/onnx/download_models.py`; the conformance data with `tools/gen-onnx-node-tests.py`, `gen-onnx-ml-tests.py`, `gen-onnx-contrib-tests.py` in a venv with onnx 1.23.2 and onnxruntime 1.31 |

The `-sparse` variants of `mk_tiny_dsa_sparse.py` and `mk_tiny_group_sparse.py` (#268; transformers 5.24.1 + torch 2.15 CPU reproduce them
byte for byte, `P` = the Families prompt, `IDS` = its ids with the tiny GPT-2 tokenizer,
`53,259,276,486,275,286,282,368,540,362,365,260,276,443,359,13,285,262,608,387,396,289,357,90,561,13,322,940,338,969,308,675,845,345,518,85`, references with
`hf_greedy_reference.py <dir> 24 "$P" --logits`):

| Model | Command (in `tests/Sharplight.Families.Tests/tools`, `H=$MODELS/hf`) |
|---|---|
| `tiny-random-deepseek-v32-sparse` | `mk_tiny_dsa_sparse.py $H/tiny-random-deepseek-v32 $H/tiny-random-deepseek-v32-sparse 8 16 $IDS =11` |
| `tiny-random-glm-moe-dsa-sparse` | `mk_tiny_dsa_sparse.py $H/tiny-random-glm-moe-dsa $H/tiny-random-glm-moe-dsa-sparse 8 16 $IDS =7` |
| `tiny-random-hy-v4-sparse` | `mk_tiny_dsa_sparse.py $H/tiny-random-hy-v4 $H/tiny-random-hy-v4-sparse 8 16 $IDS =12` (base: `mk_tiny_hy_v4.py $H/tiny-random-GPTNeoXForCausalLM $H/tiny-random-hy-v4`) |
| `tiny-random-minimax-m3-sparse` | `mk_tiny_group_sparse.py $H/tiny-random-minimax-m3 $H/tiny-random-minimax-m3-sparse "$P" =11 index_block_size=4 index_topk_blocks=3 index_local_blocks=1` |
| `tiny-random-glm5-next-sparse` | `mk_tiny_group_sparse.py $H/tiny-random-glm5-next $H/tiny-random-glm5-next-sparse "$P" =8 index_topk=8 index_kpool=4 index_n_heads=16` |

The seeds were recovered by replaying each seed until the greedy ids matched the case files (the search over seeds 1..N picks by the boundary
gap and would not necessarily land on them). The Kimi K3 / K3.1 generator (`mk_tiny_kimi_k3.py`) takes the remote code of the Hub's
`tiny-random/kimi-k3` (`configuration_kimi_k3.py`, `modeling_kimi_linear.py`: per-key-channel `A_log`, the bounded gate computed before the
kernel), not moonshotai/Kimi-K3's, whose `A_log` is per head and whose gate runs inside `chunk_kda` (`kimi_k3_reference.py`'s stub asserts on
that). CogVLM's remote code needs torchvision and einops in the venv. The GGUFs come from `convert_tiny_gguf.py` / `convert_tiny_cogvlm.py` with
llama.cpp 8ca5a80. All of these (the dense bases, the sparse variants, the three Kimi `-f32` checkpoints, the Hub's `tiny-random-kimi-k3`,
`tiny-random-cogvlm` and their GGUFs + the CogVLM mmproj) are in the artifact `models/tiny-sparse-indexer-cases.tar.gz` (extract into
`~/models`). Still not reproducible: `mk_tiny_qwen4exp_sparse.py`'s variants (arguments not recorded).

GPU results for these models (#299; RTX 4090, main ae2d6cb7): every case passes. `FamilyGenerationTests`: 27 cases each on the CPU, Vulkan and
CUDA, without a CPU fallback (the Vulkan launch list shows the `indexer scores` / `indexer select` kernels). On Vulkan also
`ExtendedFamilyServingTests`, `SparseAttentionServingTests`, and on Vulkan and CUDA `RecurrentRollbackTests` (`kimi-k3-f32`, `kimi-k31-f32`,
`kimi-k31-shared-f32`) and `TinyQwenVlImageTests` (cogvlm safetensors and GGUF, image embeddings within 7.2e-6 of the reference).
The GPU serving suites open Vulkan only.

Converter notes. A GGUF made from a checkpoint with a real tokenizer (lfm3-hf, clef, vllm-decision2, glm4v, hunyuan-vl, deepseek-ocr) needs `TINY_PRE=auto`: with the default
GPT-2 pre-tokenizer llama.cpp splits the prompt differently from transformers (clef: `\n\n` as two tokens) and every id differs; `convert_all.py` sets it per
name. `convert_tiny_gguf.py` copies sub-directories (the `backbone/` of a Decision 2.0 package). The GGUF references of the minimax-m2 file come from
llama.cpp b11177 (CPU) and those of the lfm3 files from 8ca5a80 (b11177 predates lfm3).

Still missing (cannot be rebuilt from what is recorded): `kimi_k3` / `kimi-k31*` and the `-sparse` variants (seeds unknown), `gguf/tiny-random-clover-moe*.gguf`
(the retargeting script `retarget_gguf.py` that the case comment names was never committed), and the cogvlm GGUF + mmproj (the stock converter cannot
read the original cogvlm config).

## 9. Reproducing the references

```bash
D=$LLAMA_ROOT/runtime.llama-b11177-cuda13   # or -vulkan / -cpu
LD_LIBRARY_PATH=$D $D/llama-completion -m MODEL.gguf -p 'The capital of France is' -n 16 \
    --temp 0 --top-k 1 --seed 1 -c 512 -no-cnv --no-display-prompt -t 16 --no-warmup -ngl 99 </dev/null
```

The GPU is shared with other applications: for a model that does not fit, drop `-ngl` (llama.cpp then fits automatically) or use the cpu build. Greedy outputs of 16 tokens are sensitive to quantisation and to the backend's float summation order; use them as a first parity gate (identical text expected for the same file on CPU) and compare logits/token ids for finer checks. Quantised GGUFs from different repackagers of the same model are not interchangeable references.

### 9.1 Huge mixture-of-experts checkpoints (bring-up huge-moe-r1, 2026-11-22)

Real checkpoints larger than host memory and VRAM together, run with their routed experts on disk (hardware.md, "Routed experts on disk")
on one 32 GB GPU with 62 GB of host memory; method, numbers and raw output in benchmarks.md section 87. References: the full model against
llama.cpp b11177 on the same GGUF where llama.cpp reads its architecture and types, and the first layers of the same file (real weights,
`tools/truncate-gguf.py` for local files, `tools/truncate-gguf-remote.py` fetching only the needed byte ranges from the Hub) against
transformers in float32 on the dequantized weights (`tools/latent-moe-gguf-reference.py`) or llama.cpp. The truncated files are cases of
`LogprobReferenceTests` (skipped when absent).

| Model | File | Verdict | Reference |
|---|---|---|---|
| Kimi K3 | unsloth/Kimi-K3-GGUF UD-Q1_0 (466 GB; experts in the narrow IQ1_XXXS type) | verified (truncated) | llama.cpp b11177 on the first 4 layers with the experts widened to IQ1_S (KL 4e-4 against its token-by-token decoding, as close as its own prompt pass); the full model runs (CUDA, CPU; coherent text) but has no reference on this pod: llama.cpp b11177 lacks the narrow types, the fork that has them was not built. UD-TQ1_0 / UD-TQ2_0 (509 / 551 GB) did not fit the disk budget |
| DeepSeek-V4-Flash 0731 | unsloth/DeepSeek-V4-Flash-0731-GGUF UD-IQ1_S (82.5 GB) | verified | llama.cpp b11177, full model (greedy identical for 8 tokens up to a near tie); CUDA with experts on disk once gave wrong text with `--batch 64` (fixed, below and benchmarks 87.10) |
| DeepSeek-V3.1 | unsloth/DeepSeek-V3.1-GGUF Q4_K_M (405 GB) | verified | llama.cpp b11177, full model (greedy identical up to a 0.008-logit near tie); transformers float32, first 6 layers (KL 2-3e-4 on CPU, CUDA, Vulkan; llama.cpp 7.5e-4 to 2e-3). The file has no `expert_group_count` (llama.cpp then routes over all 256 experts); since fix/huge-moe-cuda the importer defaults `deepseek2` files with 256 sigmoid experts, 8 per token, to DeepSeek-V3's group-limited routing (8 groups, best 4): KL 3.4e-4 against transformers with the groups on the 6-layer cut, 5.6e-3 without them |
| GLM-5.2 | unsloth/GLM-5.2-GGUF UD-Q2_K_XL (254 GB) | verified | llama.cpp b11177, full model (greedy identical for 9 tokens up to a three-way near tie of llama.cpp itself); transformers float32, first 6 layers (KL 1.6e-4; llama.cpp 9.6e-4). On these real weights llama.cpp's glm-dsa graph agrees with transformers within its quantization noise, unlike on the tiny random checkpoints (section 4) |

Not verified this round:

- **Kimi K3.1 (Pro)**: no unsloth GGUF; `KarLexAI/Kimi-K3.1-Pro-GGUF` exists, but llama.cpp b11177 has no `kimi-k31` and the
  safetensors checkpoint (MXFP4) is 1.5 TB. The architecture remains verified on tiny checkpoints only.
- **GLM-5.3**: same architecture and GGUF layout as GLM-5.2 (unsloth/GLM-5.3-GGUF, same quant sizes); not downloaded.
- **Mistral-Large-4-1T, Qwen3.8-2.4T-A95B, Muse-Spark-Open-816B, Nemotron-3-Ultra-550B**: not run (time; the disk was also needed by the
  feed builds). Their headers import (section 10); llama.cpp b11177 has `qwen35moe` and `nemotron_h_moe` but not `mistral-large4`.
- **CUDA device reserve** (fixed in fix/huge-moe-cuda, not re-run on Kimi-K3: the checkpoint is no longer on the pod): Kimi-K3's ~185-segment
  placement filled the GPU to 27.6 GiB and failed at the third decode step (`cuStreamCreate: out of memory`; every segment created three
  side streams for its graph capture, 548 KiB each, and its step graphs, beyond the 512 MiB reserve). The side streams are now the device's,
  lent to one capture at a time; streams and step graphs are counted against the device, a graph that does not fit is not captured (the step
  runs launch by launch) and placements keep the device's per-segment estimate free (hardware.md). `SHARPLIGHT_DEVICE_RESERVE_MIB=3072` is no
  longer needed for the failure mode above.
- **DeepSeek-V4-Flash on CUDA with experts on disk, `--batch 64`** (fixed in fix/dsv4-cuda-disk, benchmarks 87.10): not a multi-row bug
  and not specific to the model. With `--batch 64` the first placement ran out of device memory and the retry put one more layer's experts
  on the CPU, so the expert cache laid its pools out again at the first pass. The pools had been page-locked twice for the GPU and were
  released once, so the freed pools stayed registered, and the new pools at the same addresses counted as registered with the freed pages:
  the GPU's share of the split decode passes copied stale experts (wrong text, different from run to run) or failed the copy
  (`cuMemcpyHtoDAsync: invalid argument`). `--batch 1` placed without a retry. A pool is now page-locked once per device
  (`ExpertStoreTests`, and `DiskExpertRelayoutTests` on CUDA with a synthetic model whose cache is laid out again). The re-downloaded
  checkpoint stays on the pod as the huge-model demo.

## 10. Real-checkpoint sweep (bring-up round 10, 2026-11-15)

Method. `bench/ModelSweep` lists every GGUF file (every shard) of a repository, or the config and safetensors headers of a Hugging Face checkpoint, and reads only the headers through HTTP range requests. It writes them into sparse files of the real size and runs two things on them: the header-only compatibility check (`GgufSupport.Validate` / `HfSupport`, as Studio computes it) and the real import (`LlmModel.Load`: importer mapping, adapter graph build, tokenizer, chat template). Tensor data reads as zeros and is never needed for that. The repositories were the most downloaded and trending ones from unsloth, bartowski, ggml-org, the official organizations and some community quantizers. They cover dense, MoE, vision-language, embedding, decision and draft models, and every quantization mix found: UD-*, IQ1–IQ4, TQ1_0/TQ2_0, Q4_0_4_x / Q4_0_8_8, MXFP4_MOE, NVFP4, FP8, Bonsai PQ2_0/PTQ1_0 and the GSQ-RCO allocations. Greedy output was compared with llama.cpp 8ca5a80 (`llama-completion`, 16 tokens, prompt "The capital of France is") on Vulkan and on CPU, for 21 files of 18 checkpoints, each under 20 GB.

Results (after the fixes below):

- **GGUF: 1138 files in 88 repositories.** The check and the import agree on every file.
  - 1051 are accepted and import.
  - 34 are draft models: MTP files, Gemma 4 assistants and EAGLE-3. They are reported as such and load as the `draft` source of their target.
  - 32 have no `general.architecture`: imatrix files, patch files, and MiniMax-H3 pruned files that lack it.
  - 6 use an architecture that is not mapped: four `dflash` drafters, `inkling` and `inkling2`.
  - 9 use ggml type ids this version does not know: 64/65/66 in Kimi-K3 UD-TQ2_0 / UD-TQ1_0 / UD-Q1_0, and 144–148 in agentionai's Gyro TQ*_0.
  - 3 carry NVFP4 per-tensor scales (see below; they import since the HF quantization round: LFM3 NVFP4, Super-VL NVFP4 and Bolt IQ2_XXS).
  - 3 are split uploads that lack a shard.
- **Hugging Face: 72 checkpoints.**
  - 43 import.
  - 19 have a `model_type` that is not supported.
  - 5 are gated for the token used.
  - 2 have an unsupported quantization (modelopt NVFP4, mxfp8). Gemma-4-26B-A4B-NVFP4 imports since the HF quantization round (ModelOpt NVFP4, experts stored one by one); MiniMax-M3.1-Flash's mxfp8 is still unread.
  - 3 passed the check but failed the import, all on quantization formats (open items 6 and 7); Kimi-K3, K3.1-Pro and DeepSeek-V4-Flash import since the HF quantization round.

The first pass, before this round's fixes, had 987 accepted GGUF files, 48 files rejected by the mapping and 9 files the check accepted but the import rejected.

Fixed this round (each with a tiny model or header fixture, CPU and Vulkan):

| Problem found | Repositories | Fix |
|---|---|---|
| A latent-attention `kv_b` of an IQ* / Q2_K / Q3_K / TQ / MXFP4 / NVFP4 type crashed the split at load | bartowski/DeepSeek-Coder-V2-Lite IQ2_XS (and every MLA model in such a quant) | Managed decoders for every ggml block format (`GgmlBlockDecoder.LowBit`), bit-exact against ggml (`GgmlBlockDecoderTests`); greedy output now equals llama.cpp's |
| `ffn_latent_down` / `ffn_latent_up` (HF `fc1_latent_proj` / `fc2_latent_proj`) unmapped | Nemotron 3.5 Super-VL, Bolt, 3 Ultra | Latent experts in `MoeBlock` for `nemotron_h` (`tools/mk_tiny_nemotron_h_latent.py`, transformers and llama.cpp ids) |
| Per-layer `expert_used_count` and expert counts | Nemotron 3.5 Bolt (Puzzle) | Per-layer selection counts (`moe.layer_expert_used_counts`), expert count from the router rows (`tools/mk_tiny_nemotron_h_puzzle.py`, llama.cpp ids, batched decoding matches) |
| The NextN block appended after the trunk (`blk.N.nextn.*`) unmapped | Nemotron 3.5 Lightning (32 files), Super-VL MTP files | Trunk = `block_count - nextn_predict_layers`, NextN block below `mtp.layers.0.`; HF `mtp.layers.0/1` folded the same way (`tools/mk_tiny_nemotron_h_mtp.py`, `tools/mk_tiny_nemotron_h_mtp_hf.py`) |
| MTP-only files accepted by the check, then failing on a missing trunk weight | unsloth Qwen3.8-27B `MTP/`, bartowski Qwen3.6, Lightning / Super-VL `mtp-*`, Gyro `mtp-*-draft` (qwen4exp) | The check reports `IsDraftModel` from the mapped names or, when the family does not import its NextN head, from the block indices; the importer and the Nemotron-H adapter refuse such a file as a draft file (`MtpDraftHead.IsSidecar`) |
| `gemma-embedding2` unmapped | unsloth/embeddinggemma-2-GGUF | GGUF mapping on the Gemma 4 decoder path (tiny GGUF vs transformers) |
| The decision scorer stored as a vector `[W]` | ggml-org/Clef-Flash-GGUF | Reshaped to the canonical `[1, W]` (`tools/mk_clef_vector_scorer.py`) |
| BF16 n-gram convolution, `exp_probs_b_vl`, interleaved Q4_0 type 31 | Qwen3.8-Flash-Next UD-IQ1_M, DeepSeek-V4(.1)-Flash, Llama-3.2-1B Q4_0_4_4 | Header fixtures (`GgufSweepFixtureTests`) |
| A split upload without its last shard accepted by the check | ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF (shard 6 of 6 absent on the Hub) | The check compares `split.tensors.count` with the tensors of the shards present |

Greedy identity against llama.cpp 8ca5a80, 16 tokens:

- Identical on both Vulkan and CPU for 9 checkpoints: LFM2.5-1.2B IQ3_XXS, Llama-3.2-1B Q4_0, Phi-4-mini IQ4_NL, gemma-4-E4B QAT q4_0, Ministral-3-3B UD-IQ3_XXS, Qwen3-VL-4B UD-IQ2_XXS, GLM-4.7-Flash UD-TQ1_0, DeepSeek-Coder-V2-Lite IQ2_XS, and gemma-4-26B-A4B UD-Q4_K_XL with the chat template.
- Identical on one device: SmolLM3 IQ3_XS, Qwen3-0.6B IQ2_M, gemma-3-4b UD-IQ2_M and LFM2.5-8B MXFP4_MOE on Vulkan; Qwen3-30B-A3B UD-TQ1_0, MiMo-9B IQ2_M, Qwen3-4B UD-IQ1_S and the interleaved Llama Q4_0_4_4 / Q4_0_8_8 on CPU. llama.cpp read the interleaved files through a deinterleaved copy, since it repacks them only on ARM.
- Different on both: Qwen3-4B UD-Q2_K_XL, LFM2.5-8B UD-IQ2_XXS and LFM3-1.7B QAD-Q4_0, all after the first tokens.

Every divergence was checked against an f32 reference of the same file: Vulkan with `--disable-features int_dot,matrix_*,fp16,bf16`, logits compared at the first differing step. Our logits correlate with the reference at ≥ 0.989 in every case. The runtimes round differently (int8 activation dot products, f16 accumulation) and a near-tie flips. No mapping or kernel error was found.

gemma-4-26B-A4B UD-Q4_K_XL on the raw 6-token prompt is the extreme case. Vulkan continues "CAPITOL,- ,", while llama.cpp and our CPU give a chat-style "thought" answer. The logits correlate with the f32 reference at only 0.91 on prompts of 6 tokens. On prompts of 9 or more tokens they correlate at ~1.0, and the chat-templated prompt is identical on both devices. The model's very short prompts are sensitive to int8 activations: the CPU int-dot path alone gives 0.965. The defaults stay as they are, to keep the existing greedy outputs.

Open, with estimates:

1. **NVFP4 per-tensor scales in GGUF** (done in the HF quantization round: the NVFP4 tensor and its multiplier become one `nvfp4_gs` weight, `GgufNvfp4Scales`, `Nvfp4ScaleTests`; LFM3-1.7B NVFP4 generates coherent text on CPU and Vulkan, logit correlation 0.98 with its Q8_0 file; llama.cpp 8ca5a80 was not at hand to compare with). Three files: Super-VL NVFP4, LFM3 NVFP4, and Bolt IQ2_XXS (whose `ssm_in` / `ssm_out` are NVFP4).
   - Each NVFP4 matrix has a `X.scale` multiplier, per tensor or per expert, that llama.cpp applies to the matmul output (`build_lora_mm(w, x, w_s)`). The `X.input_scale` tensors are ignored.
   - The fix is a canonical `*.weight_scale` companion that `GraphBuilder.Linear` and `MoeBlock`'s MatMulId paths multiply in. It cannot be folded into the E4M3 block scales without loss.
   - About 1 day with tiny NVFP4 fixtures. It is shared with the HF NVFP4 work of the quantization workstream.
2. **dflash drafters.** Four files: Muse-Glimmer, Bonsai DFlash2, Bolt, and the Super-VL LiLiCorr variant.
   - Done (bring-up round 11): the `dflash` canonical architecture, the drafter graph over the target's taps with bidirectional cached attention, the block-draft proposer `BlockDraftSpeculator` and the DFlash2 convolution and selector lattice. All four files are reported as draft models by the check and the import. Muse-Glimmer runs with its target (greedy output equals llama.cpp, 58.5 % acceptance vs llama.cpp's 66.1 %).
   - Open: Bonsai's target is `qwen35`, whose hybrid adapter does not export taps yet (about 0.5 day: the same `hidden_taps` output on the hybrid stack, rollback of the recurrent state is already there). Bolt and Super-VL need the LiLiCorr correction head (a small transformer over the top-k candidates of every block row, with its own heads and embeddings: about 2 days with a numpy reference), plus taps from `nemotron_h` targets (0.5 day) and the NVFP4 per-tensor scales of item 1. Sliding windows of the drafter count from the end of each block run in the multi-sequence form, a deviation from llama.cpp that only matters for contexts longer than the window.
3. **inkling2** (Inkling-2-Small, HF `inkling2` and GGUF `inkling2`). Inkling (v1) is supported since bring-up round 11 (section 4).
   - Inkling 2 changes most of the v1 blocks: block attention residuals (as Kimi K3's `AttentionResiduals`), gated attention with per-token sinks, an L2 clip of q / k / r, an RMS norm on the values, short convolutions whose taps are computed per token, separate q / k / v input norms, softcapped SwiGLU (gate cap 4, up cap 25), a final logit softcap of 30 and per-expert output scales; 384 experts and no shared experts.
   - New pieces: the per-token convolution taps (a CausalConv1d variant taking the kernel as an input, CPU and Vulkan), the per-token attention sinks, the L2 clip and the softcapped SwiGLU; the rest exists. About 3–4 days with a tiny model against transformers.
   - Four of its nine GGUFs (BF16, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q8_K_XL) carry NVFP4 tensors with per-tensor scales, so they also need item 1.
   - Done for Inkling 2 Mini (`inkling2_loop`, bring-up round 3, section 25): the blocks run as the canonical `block_residual_decoder`; the
     per-token taps came out of existing ops (a causal convolution with one-hot kernels gives the window), the per-token sinks are a new
     form of CachedAttention's sinks. Inkling-2-Small (`inkling2`, no loop): HF and GGUF since #85 (section 26), the unsloth GGUFs' NVFP4
     experts with per-expert `.scale` multipliers included.
4. **ggml type ids 64–66 and 144–149.** Decoded since bring-up round 11.
   - 64 / 65 / 66 (unsloth's IQ1_XS / IQ1_XXS / IQ1_XXXS, Kimi-K3 UD-TQ2_0 / UD-TQ1_0 / UD-Q1_0) store IQ1_S blocks without some of their fields; they are widened to IQ1_S blocks as they are read (`GgufNarrowIq1Source`), bit-exact against the fork's `dequantize_row`. All nine Kimi-K3 GGUFs now pass the check and import.
   - 144–149 (agentionai's TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7) are the trellis types `trellis_v{4,2}k{5..8}_g128`, decoded by the managed decoder, the CPU dequantization and the Vulkan `load8` paths, bit-exact against a transcription of the fork's reference decoder. Every Gyro trellis tensor is a Hadamard-rotated expert, so the files import through the rotation unfolding, which dequantizes those experts to F16 at load: correct, but over 200 GB for any of them. Running them in their own size needs the rotation applied to the activations instead (x·H before the expert matmuls, a fast Walsh–Hadamard op on CPU and Vulkan) and the trellis types kept as matmul weights: about 2–3 days. Nothing was run on a real file (30–58 GB).
   - Gyro's `-noPLE` files leave out the n-gram table, which the fork loads from a separate file (`--ple`); the check and the importer report them. Loading the table as an auxiliary source is about 0.5 day.
5. **MiniMax-H3 pruned files** and the DeepSeek-V4.1 `Engram-IQ4_NL` file have no `general.architecture`. They are malformed at the source and are reported as such; nothing to do.
6. **HF compressed-tensors quantization nested in `text_config`**, in Kimi-K3 and K3.1-Pro (done in the HF quantization round: `HfConfig.TryGetQuantization` looks there after the root, for the check and every weight converter; `NestedQuantizationConfigTests`).
   - Their `quantization_config` (MXFP4 pack) sits in `text_config`.
   - `HfSupport` and `HfMxfp4Weights` read only the root config's, so the check calls the checkpoint unquantized and the import does not convert `weight_packed`.
   - The fix is to look up `quantization_config` through the merged config; about 0.5 day. It belongs to the HF quantization workstream (MXFP4), so it is recorded only.
7. **DeepSeek-V4-Flash native checkpoint (HF)** (done in the HF quantization round: F8_E8M0 block scales for the FP8 weights, the I8-packed FP4 experts as `mxfp4`; `E8m0ScaleImportTests`, and `DeepSeekNativeQuantTests` runs the tiny DeepSeek-V4 quantized this way against its own dequantization on CPU and Vulkan; the 284B checkpoint itself was only header-imported).
   - FP8 attention weights plus FP4 experts with `F8_E8M0` scales: the check sees `quant_method fp8` and accepts the checkpoint, and the import stops at the E8M0 scale dtype.
   - The fix is an E8M0 scale reader and E2M1 experts as MXFP4; about 1 day. This is HF quantization workstream territory, so it is recorded only.

Per-repository table (check and import columns count files by outcome; greedy only where compared):

| Repository | Quantizations | Check | Import | Greedy vs llama.cpp |
|---|---|---|---|---|
| unsloth/gemma-4-12b-it-GGUF | mtp-BF16, mtp-F16, mtp-Q8_0, BF16, IQ4_NL, IQ4_XS, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, ... (25 files) | 21 supported, 4 draft | 21 ok, 4 draft |  |
| unsloth/gemma-4-26B-A4B-it-GGUF | BF16, mtp-BF16, mtp-F16, mtp-Q8_0, MXFP4_MOE, Q8_0, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_S, ... (25 files) | 21 supported, 4 draft | 21 ok, 4 draft | UD-Q4_K_XL: chat prompt identical (Vulkan, CPU); raw 6-token prompt: CPU identical, Vulkan differs (int8 activations, see below) |
| unsloth/gemma-4-E2B-it-GGUF | mtp-BF16, mtp-F16, mtp-Q8_0, BF16, IQ4_NL, IQ4_XS, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, ... (25 files) | 21 supported, 4 draft | 21 ok, 4 draft |  |
| unsloth/gemma-4-E4B-it-GGUF | mtp-BF16, mtp-F16, mtp-Q8_0, BF16, IQ4_NL, IQ4_XS, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, ... (25 files) | 21 supported, 4 draft | 21 ok, 4 draft |  |
| unsloth/gemma-4-31B-it-GGUF | BF16, mtp-BF16, mtp-F16, mtp-Q8_0, IQ4_NL, IQ4_XS, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, ... (26 files) | 22 supported, 4 draft | 22 ok, 4 draft |  |
| google/gemma-4-E4B-it-qat-q4_0-gguf | gemma-4-E4B_q4_0-it | supported | ok | q4_0: identical (Vulkan, CPU) |
| google/gemma-4-12B-it-qat-q4_0-gguf | (base) | supported | ok | q4_0: CPU 4 of 5 chat prompts identical, CUDA 3 of 5; the rest split at near ties (section 10.1, #645) |
| unsloth/Qwen3.8-27B-GGUF | BF16, Q4_0, Q4_1, Q8_0, UD-IQ1_M, UD-IQ1_S, UD-IQ2_S, UD-IQ2_XS, UD-IQ2_XXS, UD-IQ3_S, ... (28 files) | 26 supported, 1 no arch, 1 draft | 26 ok, 1 no arch, 1 draft |  |
| unsloth/Qwen3.6-35B-A3B-GGUF | BF16, MXFP4_MOE, Q8_0, UD-IQ1_M, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_S, UD-IQ3_XXS, UD-IQ4_NL, ... (24 files) | 24 supported | 24 ok |  |
| unsloth/Qwen3.6-35B-A3B-MTP-GGUF | BF16, MXFP4_MOE, Q8_0, UD-IQ1_M, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_S, UD-IQ3_XXS, UD-IQ4_NL, ... (22 files) | 22 supported | 22 ok |  |
| unsloth/Qwen3-4B-Instruct-2507-GGUF | F16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, ... (26 files) | 26 supported | 26 ok | UD-IQ1_S: CPU identical, Vulkan differs; UD-Q2_K_XL: both differ late (precision) |
| unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF | BF16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, ... (27 files) | 27 supported | 27 ok | UD-TQ1_0: CPU identical; Vulkan differs (precision) |
| unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF | BF16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, ... (27 files) | 27 supported | 27 ok |  |
| unsloth/Qwen3-Coder-Next-GGUF | Q4_K_M, UD-Q4_K_M, UD-IQ2_M, UD-IQ2_XXS | 4 supported | 4 ok |  |
| unsloth/Qwen3.8-Flash-Next-GGUF | UD-Q4_K_XL, UD-IQ1_M, UD-IQ1_S, UD-Q2_K_XL | 4 supported | 4 ok |  |
| unsloth/gpt-oss-20b-GGUF | F16, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K, Q8_0, ... (16 files) | 16 supported | 16 ok |  |
| unsloth/gpt-oss-120b-GGUF | F16, Q4_K_M | 2 supported | 2 ok |  |
| unsloth/GLM-4.7-Flash-GGUF | BF16, IQ4_NL, IQ4_XS, MXFP4_MOE, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, ... (28 files) | 28 supported | 28 ok | UD-TQ1_0: identical (Vulkan, CPU) |
| unsloth/GLM-5.3-Flash-GGUF | UD-Q2_K_XL, UD-IQ1_M | 2 supported | 2 ok |  |
| unsloth/DeepSeek-V4-Flash-0731-GGUF | UD-Q2_K_XL | supported | ok |  |
| unsloth/DeepSeek-V4.1-Flash-1017-GGUF | UD-IQ1_S, UD-Q2_K_XL | 2 supported | 2 ok |  |
| unsloth/Kimi-K3-GGUF | UD-IQ1_M, UD-IQ1_S, UD-IQ2_XXS, UD-Q1_0, UD-Q2_K_XL, UD-Q4_K_XL, UD-Q8_K_XL, UD-TQ1_0, UD-TQ2_0 | 9 supported | 9 ok (types 64–66 read as IQ1_S) |  |
| unsloth/LFM2.5-24B-A2B-GGUF | BF16, Q8_0, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL | 10 supported | 10 ok |  |
| unsloth/LFM2.5-8B-A1B-GGUF | BF16, MXFP4_MOE, Q8_0, UD-IQ1_M, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_S, UD-IQ3_XXS, UD-IQ4_NL, ... (22 files) | 22 supported | 22 ok | MXFP4_MOE: Vulkan identical, CPU differs; UD-IQ2_XXS: both differ late (precision) |
| unsloth/flint-GGUF | BF16, Q8_0, UD-IQ1_M, UD-IQ2_XXS, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL | 10 supported | 10 ok |  |
| unsloth/Muse-Glimmer-30B-GGUF | BF16, Q8_0, UD-IQ2_M, UD-IQ2_XS, UD-IQ2_XXS, UD-IQ3_M, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q3_K_XL, ... (16 files) | 15 supported, 1 draft | 15 ok, 1 draft | dflash-kquant: drafter of UD-Q4_K_XL, greedy identical to llama.cpp with speculation, 58.5 % accepted (llama.cpp 66.1 %) |
| unsloth/North-Mini-Code-1.0-GGUF | BF16, MXFP4_MOE, Q8_0, UD-IQ1_M, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_S, UD-IQ3_XXS, UD-IQ4_NL, ... (22 files) | 22 supported | 22 ok |  |
| unsloth/Inkling-Small-GGUF | BF16, MXFP4_MOE, Q8_0, UD-IQ1_M, UD-IQ1_S, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_S, UD-IQ3_XXS, ... (23 files) | 23 supported | 23 ok | none under 20 GB (smallest 75 GB) |
| unsloth/Inkling-2-Small-GGUF | BF16, UD-IQ1_M, UD-IQ1_S, UD-IQ2_XXS, UD-IQ3_XXS, UD-Q2_K_XL, UD-Q3_K_XL, UD-Q4_K_XL, UD-Q8_K_XL | 9 arch unsupported (inkling2) | 9 arch unsupported | mapped since #85 (section 26; unsloth's key names) |
| unsloth/Mistral-Large-4-1T-A52B-GGUF | UD-IQ1_S | supported | ok |  |
| unsloth/Muse-Spark-Open-816B-A42B-GGUF | UD-IQ1_S | supported | ok |  |
| unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF | BF16, IQ2_XXS, UD-IQ1_M, UD-IQ1_S, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_XXS, UD-Q2_K_XL, ... (14 files) | 13 supported, 1 draft | 13 ok, 1 draft | IQ2_XXS (NVFP4 `ssm_in` / `ssm_out` with scales) imports since the HF quantization round; dflash-NVFP4: draft model with a LiLiCorr head (not supported) |
| unsloth/Llama-3.2-3B-Instruct-GGUF | BF16, F16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, ... (27 files) | 27 supported | 27 ok |  |
| unsloth/Ministral-3-3B-Reasoning-2512-GGUF | BF16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, ... (26 files) | 26 supported | 26 ok | UD-IQ3_XXS: identical (Vulkan, CPU) |
| unsloth/Qwen3-VL-4B-Instruct-GGUF | BF16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, ... (26 files) | 26 supported | 26 ok | UD-IQ2_XXS: identical (Vulkan, CPU) |
| unsloth/Qwen2.5-VL-7B-Instruct-GGUF | BF16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, ... (26 files) | 26 supported | 26 ok |  |
| unsloth/embeddinggemma-2-GGUF | BF16, F16, Q8_0, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL | 6 supported | 6 ok |  |
| unsloth/gemma-3-4b-it-GGUF | BF16, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, Q4_K_M, Q4_K_S, Q5_K_M, ... (26 files) | 26 supported | 26 ok | UD-IQ2_M: Vulkan identical; CPU differs (precision) |
| unsloth/MiniMax-H3-GGUF | minimax_h3_fl2va_pruned-Q2_K, minimax_h3_fl2va_pruned-Q3_K, minimax_h3_fl2va_pruned-Q4_K, ... (16 files) | 16 no arch | 16 no arch |  |
| bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q3_K_L, Q3_K_M, Q3_K_S, Q4_0, Q4_1, ... (23 files) | 22 supported, 1 no arch | 22 ok, 1 no arch | IQ2_M: CPU identical; Vulkan differs (precision) |
| bartowski/Qwen2.5-7B-Instruct-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ4_XS, Q2_K, Q2_K_L, Q3_K_L, Q3_K_M, Q3_K_S, Q3_K_XL, Q4_0, ... (24 files) | 24 supported | 24 ok |  |
| bartowski/thomsonreuters_Thomson-1.0-Small-GGUF | IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, ... (28 files) | 27 supported, 1 no arch | 27 ok, 1 no arch |  |
| bartowski/Meta-Llama-3.1-8B-Instruct-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_L, Q3_K_M, Q3_K_S, Q3_K_XL, ... (24 files) | 24 supported | 24 ok |  |
| bartowski/Qwen_Qwen3.6-35B-A3B-GGUF | IQ1_M, IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, ... (31 files) | 28 supported, 2 draft, 1 no arch | 28 ok, 2 draft, 1 no arch |  |
| bartowski/Kwaipilot_KAT-Coder-V2.5-Dev-GGUF | IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, ... (28 files) | 27 supported, 1 no arch | 27 ok, 1 no arch |  |
| bartowski/Qwen_Qwen3-0.6B-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_L, Q3_K_M, Q3_K_S, ... (24 files) | 24 supported | 24 ok | IQ2_M: Vulkan identical; CPU differs (precision) |
| bartowski/Llama-3.2-1B-Instruct-GGUF | IQ3_M, IQ4_XS, Q3_K_L, Q3_K_XL, Q4_0, Q4_0_4_4, Q4_0_4_8, Q4_0_8_8, Q4_K_L, Q4_K_M, Q4_K_S, ... (18 files) | 18 supported | 18 ok | Q4_0: identical (Vulkan, CPU); Q4_0_4_4 / Q4_0_8_8: CPU identical, Vulkan differs late (precision) |
| bartowski/Llama-3.2-3B-Instruct-GGUF | IQ3_M, IQ4_XS, Q3_K_L, Q3_K_XL, Q4_0, Q4_0_4_4, Q4_0_4_8, Q4_0_8_8, Q4_K_L, Q4_K_M, Q4_K_S, ... (18 files) | 18 supported | 18 ok |  |
| bartowski/Nanbeige_Nanbeige4.3-33B-GGUF | IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q3_K_L, ... (26 files) | 25 supported, 1 no arch | 25 ok, 1 no arch |  |
| bartowski/microsoft_Phi-4-mini-instruct-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_L, Q3_K_M, Q3_K_S, ... (23 files) | 23 supported | 23 ok | IQ4_NL: identical (Vulkan, CPU) |
| bartowski/HuggingFaceTB_SmolLM3-3B-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_L, Q3_K_M, Q3_K_S, ... (24 files) | 24 supported | 24 ok | IQ3_XS: Vulkan identical; CPU differs (precision) |
| bartowski/gemma-2-2b-it-GGUF | IQ3_M, IQ4_XS, Q3_K_L, Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K, Q6_K_L, Q8_0, f32 | 11 supported | 11 ok |  |
| bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF | IQ2_M, IQ2_S, IQ2_XS, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_XS, Q2_K, Q3_K_L, Q3_K_M, Q3_K_S, Q4_K_L, ... (22 files) | 22 supported | 22 ok | IQ2_XS: identical (Vulkan, CPU), after the decoder fix |
| bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF | IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, ... (30 files) | 27 supported, 2 draft, 1 no arch | 27 ok, 2 draft, 1 no arch |  |
| bartowski/LiquidAI_LFM2.5-1.2B-Instruct-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_L, Q3_K_M, Q3_K_S, ... (25 files) | 24 supported, 1 no arch | 24 ok, 1 no arch | IQ3_XXS: identical (Vulkan, CPU) |
| bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF | IQ2_M, IQ3_M, IQ3_XS, IQ4_NL, IQ4_XS, Q2_K, Q2_K_L, Q3_K_L, Q3_K_M, Q3_K_S, Q3_K_XL, Q4_0, ... (24 files) | 24 supported | 24 ok |  |
| ggml-org/gemma-3-1b-it-GGUF | Q4_K_M, Q8_0, f16 | 3 supported | 3 ok |  |
| ggml-org/gpt-oss-20b-GGUF | eagle3-BF16, eagle3-Q8_0, MXFP4 | 2 draft, 1 supported | 2 draft, 1 ok |  |
| ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF | BF16, Q4_K_M, Q8_0 | 3 supported | 3 ok |  |
| ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF | BF16, Q4_0, Q8_0, mtp-BF16, mtp-Q4_0, mtp-Q8_0 | 3 supported, 3 draft | 3 ok, 3 draft |  |
| ggml-org/Clef-Flash-GGUF | BF16, Q4_K_M, Q8_0 | 3 supported | 3 ok |  |
| ggml-org/Step-3.5-Flash-GGUF | Q4_K | supported | ok |  |
| ggml-org/GLM-4.6V-GGUF | Q4_K_M | supported | ok |  |
| ggml-org/GLM-OCR-GGUF | Q8_0, f16 | 2 supported | 2 ok |  |
| ggml-org/Qwen2.5-VL-3B-Instruct-GGUF | Q4_K_M, Q8_0, f16 | 3 supported | 3 ok |  |
| ggml-org/Qwen2.5-Omni-3B-GGUF | Q4_K_M, Q8_0, f16 | 3 supported | 3 ok |  |
| ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF | Q4_K_M, Q8_0, bf16 | 3 supported | 3 ok |  |
| ggml-org/LFM3-Omni-2B-GGUF | BF16, Q4_K_M, Q8_0 | 3 supported | 3 ok |  |
| ggml-org/embeddinggemma-300M-GGUF | Q8_0 | supported | ok |  |
| ggml-org/Flint-GGUF | BF16, Q4_K_M, Q8_0 | 3 supported | 3 ok |  |
| ggml-org/SmolLM3-3B-GGUF | Q4_K_M, Q8_0, f16 | 3 supported | 3 ok |  |
| ggml-org/bge-m3-Q8_0-GGUF | (base) | supported | ok |  |
| ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF | BF16, NVFP4, Q4_0, Q8_0, lilicorr-NVFP4, mtp-BF16, mtp-Q4_0, mtp-Q8_0 | 4 supported, 4 draft | 4 ok, 4 draft | NVFP4 (per-tensor scales) imports since the HF quantization round; lilicorr-NVFP4: draft model with a LiLiCorr head (not supported) |
| Qwen/Qwen3-VL-8B-Instruct-GGUF | F16, Q4_K_M, Q8_0 | 3 supported | 3 ok |  |
| LiquidAI/LFM3-1.7B-GGUF | BF16, F16, NVFP4, Q4_K_M, Q5_K_M, Q6_K, Q8_0, QAD-Q4_0 | 8 supported | 8 ok | QAD-Q4_0: both differ late (precision); NVFP4 (per-tensor scales) imports since the HF quantization round |
| ornith-ai/Ornith-1.5-9B-GGUF | BF16, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | 5 supported | 5 ok |  |
| ornith-ai/Ornith-1.5-35B-A3B-GGUF | BF16, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | 5 supported | 5 ok |  |
| ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF | IQ2_XS, IQ3_S, IQ3_XXS, Q2_0 | 4 supported | 4 ok |  |
| ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF | IQ1_M, IQ2_XS, IQ2_XXS, DeepSeek-V4.1-Flash-Engram-IQ4_NL | 3 shard missing, 1 no arch | 3 shard missing, 1 no arch |  |
| huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF | Huihui-Qwen3.8-Flash-Next-abliterated-patch-all, Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS, ... (11 files) | 9 supported, 2 no arch | 9 ok, 2 no arch |  |
| cdiamond/Qwen3.8-27B-iMatrix-NVFP4-MTP-GGUF | (base) | supported | ok |  |
| prism-ml/Ternary-Bonsai-2-9B-gguf | DFlash2-Q8_0, PQ2_0, PQ2_0-MTP-Q8_0, PTQ1_0, Q2_0 | 4 supported, 1 draft | 4 ok, 1 draft | DFlash2-Q8_0: draft model, maps completely; its `qwen35` target does not export taps yet |
| mixedbread-ai/mxbai-embed-large-v1 | f16 | supported | ok |  |
| huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF | ggml-model-Q2_K, ggml-model-Q3_K, ggml-model-Q4_K, ggml-model-Q5_K, ggml-model-Q6_K, ... (12 files) | 7 supported, 5 no arch | 7 ok, 5 no arch |  |
| empero-ai/Qwen3.8-35B-A3B-Distill-GGUF | BF16, IQ2_M, IQ3_M, IQ4_XS, Q2_K, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | 10 supported | 10 ok |  |
| agentionai/Qwen3.8-Flash-Next-Gyro-GGUF | L-TQ3_0, L-TQ3_0-noPLE, M-TQ2_0, M-TQ2_0-noPLE, S-TQ1_0, S-TQ1_0-noPLE, mtp-Qwen3.8-Flash-Next-draft | 3 supported, 3 separate n-gram table (-noPLE), 1 draft | 3 ok (trellis experts unfolded to F16), 3 separate n-gram table, 1 draft |  |
| Qwen/Qwen3-0.6B | safetensors | supported | ok |  |
| Qwen/Qwen3-8B | safetensors | supported | ok |  |
| Qwen/Qwen3-14B | safetensors | supported | ok |  |
| Qwen/Qwen2.5-7B-Instruct | safetensors | supported | ok |  |
| Qwen/Qwen2.5-0.5B-Instruct | safetensors | supported | ok |  |
| Qwen/Qwen3.5-0.8B | safetensors | supported | ok |  |
| Qwen/Qwen3.5-9B | safetensors | supported | ok |  |
| Qwen/Qwen3.8-27B | safetensors | supported | ok |  |
| Qwen/Qwen3.8-27B-FP8 | safetensors | supported | ok |  |
| Qwen/Qwen3.6-35B-A3B | safetensors | supported | ok |  |
| Qwen/Qwen3-Coder-30B-A3B-Instruct | safetensors | supported | ok |  |
| Qwen/Qwen3-30B-A3B | safetensors | supported | ok |  |
| Qwen/Qwen3.8-Flash-Next | safetensors | supported | ok |  |
| Qwen/Qwen3.8-Flash-Next-FP8 | safetensors | supported | ok |  |
| Qwen/Qwen3.8-2.4T-A95B | safetensors | supported | ok |  |
| meta-llama/Llama-3.1-8B-Instruct | safetensors | - | gated |  |
| meta-llama/Llama-3.2-1B-Instruct | safetensors | - | gated |  |
| HuggingFaceTB/SmolLM2-135M | safetensors | supported | ok |  |
| openbmb/MiniCPM5-2B | safetensors | supported | ok |  |
| mistralai/Mistral-7B-Instruct-v0.2 | safetensors | supported | ok |  |
| google/gemma-4-31B-it | safetensors | supported | ok |  |
| google/gemma-4-26B-A4B-it | safetensors | supported | ok |  |
| google/medgemma-1.5-4b-it | safetensors | - | gated |  |
| google/paligemma-3b-pt-224 | safetensors | supported (#105: tower and image prefix) | ok |  |
| nvidia/Gemma-4-26B-A4B-NVFP4 | safetensors | supported (modelopt NVFP4) | ok | since the HF quantization round |
| deepseek-ai/DeepSeek-V3.2 | safetensors | supported | ok |  |
| deepseek-ai/DeepSeek-V4-Flash-0731 | safetensors | supported | ok | since the HF quantization round (E8M0 scales, FP4 experts) |
| deepseek-ai/DeepSeek-V4.1-Flash | safetensors | model_type unsupported | model_type unsupported |  |
| deepseek-ai/DeepSeek-R1 | safetensors | supported | ok |  |
| zai-org/GLM-5.3-Flash | safetensors | supported | ok |  |
| zai-org/GLM-4.7-Flash | safetensors | supported | ok |  |
| zai-org/GLM-4.5-Air | safetensors | supported | ok |  |
| zai-org/GLM-5.3 | safetensors | supported | ok |  |
| zai-org/GLM-5 | safetensors | supported | ok |  |
| openai/gpt-oss-20b | safetensors | supported | ok |  |
| openai/gpt-oss-120b | safetensors | supported | ok |  |
| moonshotai/Kimi-K3 | safetensors | supported (compressed-tensors mxfp4) | ok | since the HF quantization round (quantization config in `text_config`) |
| moonshotai/Kimi-K3.1-Pro | safetensors | supported (compressed-tensors mxfp4) | ok | since the HF quantization round (quantization config in `text_config`) |
| MiniMaxAI/MiniMax-M2.5 | safetensors | supported | ok |  |
| MiniMaxAI/MiniMax-M3.1-Flash | safetensors | quantization: mxfp8 | unmapped tensors |  |
| XiaomiMiMo/MiMo-V2.6-Pro-RL | safetensors | supported (fp8; round 11) | unsupported: FP8 scale layout of the fused `qkv_proj` (and MXFP4 experts) |  |
| nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | safetensors | supported | ok |  |
| nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | safetensors | supported | ok |  |
| nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | safetensors | supported | ok |  |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 | safetensors | quantization: modelopt MIXED_PRECISION (model type mapped in round 11) | unsupported: UnsupportedWeightFormatException |  |
| nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB | safetensors | quantization: modelopt MIXED_PRECISION (model type mapped in round 11) | unsupported: UnsupportedWeightFormatException |  |
| nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | safetensors | model_type unsupported | model_type unsupported |  |
| tencent/Hy4-preview | safetensors | supported | ok |  |
| thinkingmachines/Inkling | safetensors | supported | ok |  |
| thinkingmachines/Inkling-2-Small | safetensors | model_type unsupported (inkling2) | model_type unsupported | supported since #85 (section 26) |
| LiquidAI/LFM3-1.7B | safetensors | supported (round 11) | ok | bf16 vs transformers: 16 greedy ids identical, CPU and Vulkan |
| LiquidAI/d1-2B | safetensors | model_type unsupported | model_type unsupported |  |
| baidu/ERNIE-5.5-Flash-Base | safetensors | model_type unsupported | model_type unsupported |  |
| baidu/Unlimited-OCR | safetensors | supported | ok |  |
| baidu/Unlimited-OCR-2 | safetensors | model_type unsupported | model_type unsupported |  |
| PaddlePaddle/PaddleOCR-VL-1.6 | safetensors | supported | ok |  |
| nvidia/Cosmos-Reason2-2B | safetensors | - | gated |  |
| meta-models/Muse-Glimmer-30B | safetensors | supported | ok |  |
| RecursiveSI/flint | safetensors | supported | ok |  |
| XHToken/Spark-X2.6-4B | safetensors | supported (round 11) | ok | bf16 vs transformers: 16 greedy ids identical, CPU and Vulkan |
| ibm-granite/granite-4.1-3b-llmon-preview | safetensors | supported | ok |  |
| openai-community/gpt2 | safetensors | supported | ok |  |
| EleutherAI/pythia-160m | safetensors | supported | ok |  |
| sensenova/SenseNova-Loop-9B-Preview | safetensors | model_type unsupported | model_type unsupported |  |
| KRAFTON/Raon-1-nano | safetensors | model_type unsupported | model_type unsupported | supported since #123 (section 26) |
| MinimaLabs/KLM-1.6 | safetensors | model_type unsupported | model_type unsupported |  |
| translated/Lara-4-Mini-Base | safetensors | - | gated |  |
| microsoft/Mage-VL-Cowork | safetensors | supported (round 11) | ok | bf16 vs transformers: 16 greedy ids identical, CPU and Vulkan |
| meituan-longcat/LongCat-2.5 | safetensors | model_type unsupported | model_type unsupported |  |
| Diffuspace/Clover-35B-A3B-Preview | safetensors | supported (round 11) | ok |  |
| dphn/dolphin-2.9.1-yi-1.5-34b | safetensors | supported | ok |  |
| ornith-ai/Ornith-1.0-35B | safetensors | supported | ok |  |
| farbodtavakkoli/OTel-2.0-Decision-26B-A4B-4bit | Q4_K_M, Q4_K_M_systemone, Q8_0, Q8_0_systemone | 4 supported | 4 ok |  |
| webAI-Official/TwIL-8B | F16-verbose, Q4_K_M-balanced, Q4_K_M-verbose, Q8_0-verbose | 4 supported | 4 ok |  |

### 10.1 Gemma 4 12B-it QAT q4_0 against llama.cpp (#645)

`gemma-4-12b-it-qat-q4_0.gguf` (google/gemma-4-12B-it-qat-q4_0-gguf, 6.98 GB) was compared with llama.cpp HEAD bf062c6 (CPU,
`tests/Sharplight.Families.Tests/tools/llamacpp_greedy.c`). There were five chat prompts (thinking off, the template's default) and 128 greedy tokens each.
The engine ran the CLI's `--chat ... --trace`, and llama.cpp read the trace's rendered `text`. All prompt ids were identical. Hardware: RTX PRO 4500 (CUDA) and EPYC 7663 (CPU); Vulkan is unavailable on that host.

| Prompt | CPU vs llama.cpp | CUDA vs llama.cpp |
|---|---|---|
| capital of France (one sentence) | identical | identical |
| fridge in three German sentences | identical | from step 74 ("die Wärme" / "die aufgenommene Wärme": top-2 gaps 0.12 / 0.12) |
| Python Fibonacci function | identical | identical |
| JSON extraction (name / age / city) | identical, valid JSON | identical, valid JSON |
| Romeo and Juliet in two sentences | from step 14 (gaps 0.15 / 0.14) | from step 17 |

Teacher-forced on llama.cpp's ids of the last prompt (`SHARPLIGHT_TRACE_IDS` + `SHARPLIGHT_TRACE_LOGITS`, `tools/parity/step_logits.py`), every run's
logits are about the same distance from every other's: CUDA to our CPU 0.156 RMS, CUDA to llama.cpp 0.170. Step 17 is a three-way tie:

| Step 17 | 18716 | 258883 | 15914 |
|---|---|---|---|
| CUDA | **20.231** | 20.031 | 19.953 |
| CPU | 20.126 | **20.348** | 19.985 |
| llama.cpp | 20.098 | 20.050 | **20.153** |

These are the activation-rounding differences of the q4_0 products (8-bit activations in both engines' CPU paths and on CUDA), not a model
bug. The same pattern fits the customer report (4 of 5 answers word-identical on Metal, the fifth differing in one word and a line break). With
thinking off, no answer contained a thought block, and the JSON answer parses on both providers. The model greedily emits `<image|>` (an image-end
control token) in the middle of the German answer ("auf<image|>die Außenseite"); llama.cpp does the same, so it comes from the checkpoint.
Serving, Studio and the Microsoft.Extensions.AI clients leave such control tokens out of the text since #677 (`skip_special_tokens`, as
llama-server: "aufdie Außenseite"); the CLI still prints them (docs/api-overview.md "Control tokens in the text").
`WindowKvParityTests` (and `SessionWindowKvTests`) now take `SHARPLIGHT_TEST_PROVIDER=metal`, and macos.yml's metal job runs them on the HF tiny
Cohere2-MoE and Gemma 4 MoE checkpoints it generates. The 12B on a real Mac remains open (no Mac in the swarm).

#### 10.1.1 Thinking output over `sharplight serve` (#702)

This is the real-model check of #693, where the reasoning markers come from the chat template. The run used `sharplight serve <gguf> --provider cuda --slots 1` on an RTX PRO 6000
(CUDA). The request was `"What is 17 * 3?"` at temperature 0, and the comparison was llama-server b11177 `--jinja` on the same GGUF.

| Request | Sharplight | llama-server |
|---|---|---|
| `enable_thinking` true | `reasoning_content` "The user is asking for the product of 17 and 3.\n17 * 3.\n    *   10 * 3 = 30 …The result is 51." (no `thought\n`, no markers), `content` "17 * 3 = 51" | byte-identical |
| the same, streamed | `delta.reasoning_content` / `delta.content` concatenate to the same two strings | byte-identical |
| `enable_thinking` false | `reasoning_content` null, `content` "17 * 3 = 51" | identical |
| thinking + `response_format` json_schema `{answer: integer}` | valid `{"answer": 51}`; with the default `response_format_hint` the reasoning mentions the JSON instruction | valid `{"answer": 51}` |
| the same, `response_format_hint` false | reasoning byte-identical to llama.cpp; content `{\n  "answer": 51\n}` | `{"answer": 51}` |

The one difference in whitespace has a known cause. llama.cpp's Gemma 4 grammar lets the answer open with a Markdown fence: the model writes
`` ```json\n{"answer": 51}\n``` `` (top-1 at each step) and the parser strips the fence. Sharplight's grammar starts the JSON right after `<channel|>`,
so `{` is forced (logprob −17.8) and the model then chooses `\n` and two-space indentation. Both answers are valid and identical as JSON.
Since #753 the chat grammar of a JSON format allows the same fence for every template (`` ```json\n `` or `` ```\n `` before the value, `` ``` ``
after it; `OutputFormat.AddChatAnswerTo`) and `ChatOutputParser` strips it (`ChatOutputParserOptions.StripJsonFence`), so the model's top-1 path is
no longer masked and the content is the bare JSON value. The row above was measured before that change.

## 11. Bring-up round 11 (2026-11-15): the sweep's open rows

Round 11 worked through the open items of section 10: the 19 Hugging Face `model_type` values the sweep could not map (by Hub popularity), the dflash drafters, inkling and the fork-only ggml types. Quantized formats (NVFP4, GPTQ, AWQ, MXFP4, bitsandbytes, modelopt, the FP8 / FP4 layouts of MiMo-V2.6-Pro and DeepSeek-V4-Flash) belong to the quantization workstream and were left alone.

Every new family has a tiny random checkpoint compared with transformers (logits and greedy ids, CPU and Vulkan), a llama.cpp GGUF compared with llama.cpp 8ca5a80 where llama.cpp has the architecture, the header-only check agreeing with the import, and batched multi-sequence decoding token-identical to single-sequence decoding (`HubSweepFamilyCases`, `HubSweepFamilyServingTests`, `InklingFamilyCases`, `InklingFamilyServingTests`, `SpeculativeDecodingTests.Dflash`).

Hugging Face model types added:

| `model_type` | Checkpoint (sweep row) | How | Tests |
|---|---|---|---|
| `lfm3` | LiquidAI/LFM3-1.7B | the `lfm3` hybrid-conv decoder: sliding layers and a zero-tail partial rope | tiny vs the remote code and llama.cpp; LFM3-1.7B bf16 vs transformers, 16 greedy ids identical on CPU and Vulkan |
| `spark2_5` | XHToken/Spark-X2.6-4B | fused `q_k_v_proj` split into rows | tiny vs the remote code and llama.cpp; Spark-X2.6-4B bf16 vs transformers, 16 ids identical on CPU and Vulkan |
| `clover_moe` | Diffuspace/Clover-35B-A3B-Preview | Qwen3.5-MoE layers, the causal commit pass; the block-diffusion preview tensors are not imported | tiny vs the remote code and llama.cpp (24 ids); the real checkpoint (70 GB) only through the header check |
| `nemotron_h_omni` | Nemotron 3.5 Super-VL, Bolt | the language model below `language_model.`; Bolt's Puzzle `block_configs` (per-layer expert and selection counts) | tiny omni and Puzzle checkpoints vs transformers; the released files are modelopt MIXED_PRECISION, which is not read yet |
| `mimo_v2` | XiaomiMiMo/MiMo-V2.6-Pro-RL | the MiMo-V2-Flash layers with a fused `qkv_proj` (split by the per-layer kv head counts), `swa_num_key_value_heads`; MTP, vision and audio towers skipped | tiny vs the remote code and llama.cpp; the real checkpoint stores its fused `qkv_proj` FP8 scales per part, padded to whole blocks ([216, 48]), and MXFP4 experts: quantization workstream |
| `llava_onevision2` | microsoft/Mage-VL-Cowork | the text decoder (here `qwen3`) below `model.language_model.`; the OneVision tower is not imported | tiny vs the remote code and llama.cpp; Mage-VL-Cowork bf16 vs transformers, 16 ids identical on CPU and Vulkan |
| `paligemma` | google/paligemma-3b-pt-224 | the Gemma / Gemma 2 text decoder, head_dim defaulting to 256; since #105 the SigLIP tower and the bidirectional image + prompt prefix (section 7) | tiny PaliGemma and PaliGemma 2 vs transformers' eager path, f32 KV caches; image prompts: section 7 |
| `inkling_mm_model` | thinkingmachines/Inkling | the text decoder on the hybrid stack (section 4 row `inkling`) | tiny vs transformers and the fork's llama.cpp; no file under 20 GB |

PaliGemma was partial in this round: its processor marks the image and prompt tokens as a bidirectional prefix (`token_type_ids`), and transformers' sdpa path attends bidirectionally over a prompt even without them. Text-only prompts are still decoded causally, which equals transformers' eager path; image prompts with the prefix followed in #105 (section 7).

Also in this round:

- **dflash** (section 4 row, section 10 item 2): plain DFlash and DFlash2 drafters run with their target (`DflashDraftHead`, `BlockDraftSpeculator`). Muse-Glimmer's drafter gives output identical to llama.cpp for 40 greedy tokens at 58.5 % acceptance (llama.cpp 66.1 %). Open: taps from `qwen35` targets for Bonsai (0.5 day), the LiLiCorr head of Bolt and Super-VL (about 2 days) plus `nemotron_h` taps (0.5 day) and NVFP4 per-tensor scales.
- **inkling** (GGUF and HF; section 10 item 3): all 23 Inkling-Small GGUFs pass the check and import. inkling2 is surveyed (section 10 item 3: about 3–4 days).
- **ggml types 64–66 and 144–149** (section 10 item 4): all nine Kimi-K3 GGUFs and three Gyro files import; the Gyro `-noPLE` files are reported as needing their separate n-gram table.

Sweep totals after the round: GGUF 1080 of 1138 files import (29 more: Kimi-K3 3, Inkling-Small 23, Gyro 3) and the four dflash drafters are reported as draft models; Hugging Face 49 of 72 checkpoints import (LFM3-1.7B, Spark-X2.6-4B, Mage-VL-Cowork, Clover, PaliGemma and Inkling added). Super-VL and Bolt now stop at their modelopt quantization and MiMo-V2.6-Pro at its FP8 layout, both quantization work.

Findings:

- The PaliGemma tokenizer has an added non-special token `▁▁` (id 139, `normalized: true`) that transformers decodes as two spaces and Sharplight verbatim, so the sweep's tokenizer round trip differs on it. Not fixed.
- Tiny random models with large weights are chaotic enough for f16 rounding to decide greedy ties: the Clover tiny model uses seed 1 and weight std 0.08, the PaliGemma ones keep their KV caches in f32 (their final norm scales the logits to 16).

Model types still unsupported, with estimates (none is a mapping-only job):

| Checkpoint | What it needs | Estimate |
|---|---|---|
| deepseek-ai/DeepSeek-V4.1-Flash | the HF tensor-name mapping onto the existing `deepseek41` graph; its FP8 weights and FP4 experts are quantization work | 1–1.5 days |
| sensenova/SenseNova-Loop-9B-Preview | a layer loop over layers 4–28 and two-stream hyper-connections on the qwen3_5 hybrid stack (both blocks exist separately) | 2–3 days |
| LiquidAI/d1-2B | the non-causal d1 decision variant with set attention over the options | 2–3 days |
| thinkingmachines/Inkling-2-Small | the inkling2 blocks of section 10 item 3 | 3–4 days |
| baidu/Unlimited-OCR-2 | block-sparse router attention (DASH / SR-SWA) with entmax routing and a 2-D page rope | 4–5 days |
| MinimaLabs/KLM-1.6 | GatedDeltaNet-2 channel gates, full attention residuals with a memory source, exact n-gram tables, value residual | 4–5 days |
| KRAFTON/Raon-1-nano | NoPE latent attention with a gate, RDA, four-stream hyper-connections, PLE | 4–6 days |
| nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | an nGPT (normalized) transformer with layer loops; no modeling code is published | not verifiable yet |
| baidu/ERNIE-5.5-Flash-Base | no modeling code is published | not verifiable yet |
| meituan-longcat/LongCat-2.5 | no modeling code is published | not verifiable yet |

## 12. Text to speech (task kind `speech-synthesis`)

Speech synthesizers are `.slm`-storable models of kind `speech-synthesis` run through `ISpeechSynthesizer` (docs/api-overview.md, Tasks). Acoustic models,
codecs and vocoders are graphs of generic Core ops; the host runs only the token loop (the text-generation session and sampler, or Kokoro's length regulator) and the overlap-add.

| Model | Status | Reference | Parity |
|---|---|---|---|
| OuteTTS 0.2 500M + WavTokenizer-Large-75 (GGUF pair) | supported, CPU and Vulkan | llama.cpp 8ca5a80 (`llama-completion`, libllama WavTokenizer graph + numpy iSTFT) | teacher-forced logits: no argmax disagreement beyond a 0.1 margin over 253 positions, worst logit delta 0.32 (CPU) / 0.52 (Vulkan) on logits up to 45 (Q8_0 activation rounding); decoder waveform relative RMS < 2e-3 on both |
| Kokoro-82M v1.0 (hexgrad; StyleTTS 2 style model, ALBERT text encoder, iSTFTNet decoder), all voice packs of the repository (af_heart verified) | supported, CPU and Vulkan | `kokoro` 0.9.4 on torch (CPU), excitation noise of the reference run fed to both | symbols, rounded durations and the F0 curve identical (F0 relative RMS 5e-7 CPU, 4e-7 Vulkan); decoder features before the generator 1.5e-6; conv_post output 5e-4; waveform relative RMS 1.3e-2 (CPU) / 1.3e-2 (Vulkan), which is the reproducibility floor of the sine excitation (the reference itself moves 1.0-1.2 % between an f32 and an f64 phase accumulation) |
| Orpheus 3B fine-tune (Llama decoder over SNAC codes) + SNAC 24 kHz decoder | supported, CPU and Vulkan | transformers (fp32, greedy chain of 140 tokens, teacher forced) and the `snac` package | prompt ids identical; 0 argmax disagreements over 140 positions, worst top-logit delta 0.003 (CPU and Vulkan); SNAC decoder waveform relative RMS 2.1e-6 (CPU) / 2.4e-6 (Vulkan) with the reference's noise |
| Qwen3-TTS 12Hz 0.6B CustomVoice (Qwen; talker: 28-layer Qwen3 decoder over the codec's first codebook fed with embedding rows; code predictor: 5-layer Qwen3 decoder for codebooks 1-15; 12 Hz codec in `speech_tokenizer/`), 9 built-in speakers, 10 languages + 2 dialects | supported, CPU and Vulkan | official `qwen_tts` 0.1.1 on transformers 4.57.3 (CPU, f32; greedy talker and code predictor, non-streaming text; `tests/Sharplight.TextToSpeech.Tests/tools/make_qwen3_tts_reference.py`) | text ids identical, talker prompt rows relative RMS 8e-8; teacher forced over 47 frames: 0 argmax disagreements of the talker and 0 of the code predictor (705 codes), worst top-logit delta 0.016 (CPU) / 0.015 (Vulkan); greedy frames on CPU identical for the first 21 frames (the code predictor's top two logits are often within 0.01, the reference's first such tie is at frame 1), 46 vs 47 frames; on Vulkan (bf16 GEMMs with f16 activations) greedy decoding leaves the reference at that first tie; codec decode of the reference frames relative RMS 2.6e-6 (CPU) / 2.4e-6 (Vulkan) |
| OmniVoice (k2-fsa; 600+ languages; Qwen3-0.6B backbone with bidirectional attention over text tokens and 8 audio codebooks, masked-diffusion decoding in 32 steps with classifier-free guidance; Higgs Audio v2 tokenizer in `audio_tokenizer/`), voice of a recording with its transcript, designed voices (instructions) | supported, CPU and Vulkan; licenses: weights CC-BY-NC (non-commercial), audio tokenizer Boson Higgs Audio 2 Community License (expanded license above 100k annual active users), code Apache-2.0 | the official `omnivoice` 0.2.1 on transformers 5.23 (CPU, f32; deterministic: position and class temperature 0; `tests/Sharplight.TextToSpeech.Tests/tools/make_omnivoice_reference.py`; jfk.wav as the cloning reference, plus a voice-design case) | prompt token ids and audio masks identical, unmasking schedule identical; language-model logits (conditional and unconditional) at the first and last of the 32 steps relative RMS 5.7e-7 / 6.9e-7 (CPU) and 3.1e-7 / 5.3e-7 (Vulkan), greedy codes identical over all 32 steps (0 of 1080 differ cloning, 0 of 616 designed; CPU and Vulkan); reference codes of the tokenizer's encoder 0 of 2200 differ (CPU and Vulkan); decoded audio relative RMS 2.5e-6 (CPU) / 2.8e-6 (Vulkan) cloning, 1.7e-6 designed; real-time factor 6.0 (CPU, 4 threads on a loaded machine) / 0.87 (Vulkan, shared RTX PRO 4500) for a 5.6 s cloned sentence including the 11 s reference encode (32 steps over a 457-row prompt, uncached: every step runs the whole sequence) |
| Chatterbox (ResembleAI/chatterbox, English; T3 Llama 520M over S3 speech tokens, S3Gen flow matching, HiFT vocoder), built-in voice | supported, CPU and Vulkan | the `chatterbox-tts` package 0.1.7 on torch (CPU, float32; `tests/Sharplight.TextToSpeech.Tests/tools/make_chatterbox_reference.py`) | text tokens identical; conditioning rows 7e-7 (CPU) / 4e-7 (Vulkan) relative RMS; T3 guided greedy chain teacher forced: 0 argmax disagreements over 92 steps (reference margins down to 1.5e-3); flow mel for the reference tokens and noise 4.4e-7 / 5.9e-7; HiFT F0 7.4e-7 / 7.8e-7 and waveform 5.6e-6 / 7.0e-6 with the reference's source draws; voice cloning (`tools/make_chatterbox_clone_reference.py`, LibriSpeech 1272-128104-0004): voice encoder partials 9e-7 / 1.2e-6, S3 tokens 150 of 150 (T3 prompt) and 250 of 250 (flow prompt), CAM++ x-vector 3e-6 / 2e-6, flow prompt log-mel 1.9e-7; a cloned sentence transcribed word for word by Qwen3-ASR-1.7B, its speaker similarity to the recording 0.88 against 0.71 for the built-in voice |
| F5-TTS v1 Base (SWivid; flow-matching diffusion transformer over characters) + Vocos mel 24 kHz, voice of a reference recording | supported, CPU and Vulkan | the `f5-tts` package 1.1.22 on torch (CPU, float32; `tools/make_f5tts_reference.py`, jfk.wav as the reference) | character ids and duration identical; sampled mel from the reference's log-mel and noise (32 guided Euler steps) 4.2e-6 (CPU) / 3.5e-5 (Vulkan) relative RMS; Vocos waveform 2.4e-5 / 1.8e-5; the reference log-mel within 5e-3 on a 24 kHz copy of the recording (from 16 kHz the resamplers differ in near-silent frames, which the log floor magnifies) |
| XTTS v2 (Coqui; GPT-2 over audio codes + HiFi-GAN decoder), the 58 built-in speakers, English | supported, CPU and Vulkan | coqui-tts 0.28.0 on torch (CPU, float32; `tools/make_xtts_reference.py`, speaker "Claribel Dervla") | text ids identical (abbreviations, numbers as num2words spells them, symbols); greedy codes 90 of 90 identical (repetition penalty 10); latents 6.4e-5 (CPU) / 6.8e-5 (Vulkan) relative RMS; HiFi-GAN waveform of the reference latents 1.6e-4 / 1.8e-4; sampled with the model's settings, a four-sentence passage transcribed word for word by Qwen3-ASR-1.7B; Vulkan real-time factor 0.24 (4.2 s of audio in 1.0 s, RTX PRO 4500), CPU 1.2; voice cloning: style latents 3.7e-6 / 2.7e-6, speaker embedding 2.8e-6 / 1.3e-6 |
| CosyVoice 3 (FunAudioLLM Fun-CosyVoice3-0.5B; Qwen2 0.5B over S3 speech tokens v3, DiT flow, causal HiFT), the voice of a recording (zero-shot, cross-lingual, instruct) | supported, CPU and Vulkan | FunAudioLLM's CosyVoice code (dd9105b) on torch (CPU, float32) and onnxruntime 1.32 (`tools/make_cosyvoice3_reference.py`, jfk.wav as the recording) | S3 tokenizer v3 275 of 275 tokens identical and CAM++ x-vector 3.0e-6 (CPU) / 1.8e-6 (Vulkan) vs onnxruntime; prompt log-mel 7.5e-6; text and prompt ids identical; language model teacher forced along the greedy chain: 0 argmax disagreements over 300 steps, worst logit delta 1.1e-2 / 1.2e-2; flow mel for the sampled tokens and the reference's noise 4.1e-5 / 3.3e-5; causal HiFT F0 1.5e-6 / 1.7e-6, waveform 2.2e-5 / 2.1e-5 on the reference's F0 and source noise (3.9e-3 / 1.0e-2 on its own F0, see below); a zero-shot sentence transcribed word for word by Qwen3-ASR-1.7B, CAM++ speaker similarity to the recording 0.85; Vulkan real-time factor 0.37 (9.2 s of audio in 3.4 s, RTX PRO 4500), CPU 2.8 |
| CSM-1B (Sesame; Llama 1B backbone over text tokens and frame sums, 4-layer depth decoder over codebooks 1-31, Mimi codec bundled in the checkpoint), speaker numbers 0 and 1, no audio context | supported, CPU and Vulkan | transformers 4.57.3 `CsmForConditionalGeneration` (CPU, float32; `tools/make_csm_reference.py`, greedy backbone and depth decoder) | text ids identical; teacher forced over 31 frames (992 codes): 0 argmax disagreements of the backbone and of the depth decoder, worst top-logit delta 6.3e-3 (CPU) / 5.7e-3 (Vulkan), backbone hidden state relative RMS 2.1e-4 / 3.2e-4; greedy frames identical to the reference for the first 25 (CPU) / 9 (Vulkan) of 30 (near ties); Mimi decode of the reference frames relative RMS 1.4e-6 (CPU) / 2.1e-4 (Vulkan); `.slm` round trip generates the same frames and audio |
| VibeVoice-1.5B (Microsoft; Qwen2 1.5B over a speaker-turn script, diffusion head over 64-wide continuous acoustic latents at 7.5 Hz, acoustic tokenizer decoder, semantic tokenizer encoder feeding back), multi-speaker scripts (`Speaker N: ...`), voices from reference recordings | supported, CPU and Vulkan | transformers 5.23 `VibeVoiceForConditionalGeneration` (CPU, float32, weights of the original Microsoft checkpoint renamed to transformers' layout; `tools/make_vibevoice_reference.py`) and diffusers' `DPMSolverMultistepScheduler`; greedy language model, 10 DPM-Solver steps, guidance 1.3, the reference's noise | tokenizers (section 12.1): acoustic latents 3.0e-6, semantic latents 6.9e-6, decoded waveform 1.7e-6 relative RMS (CPU); prompt ids identical (single speaker, two speakers, with a voice prompt); teacher forced along the reference's tokens and latents over 34 steps (32 frames): 0 argmax disagreements of the constrained next token, worst logit delta 1.2e-2 (CPU) / 1.2e-2 (Vulkan), language model hidden state 1.7e-3 / 1.9e-3 and context-free (CFG) run's 7.2e-4 / 8.9e-4 relative RMS, diffusion latents (own LM state, same noise and steps) 2.7e-3 / 2.5e-3, waveform of the reference's latents 3.0e-6 / 5.0e-4; two speakers (36 frames, an audio-end/audio-start pair between the turns): 1.3e-3 hidden, 1.1e-3 context-free, 3.6e-3 latents (CPU); voice prompt (4 s recording, 30 frames): acoustic latents 2.9e-6, generation 2.0e-3 hidden, 1.5e-3 latents (CPU) / 2.0e-3 / 2.1e-3 (Vulkan); free running with the reference's noise: the reference's 34 tokens, waveform 5.4e-2 relative RMS (feedback amplifies the 1e-3 latent differences); `.slm` round trip generates the same latents and audio; streamed in buffers of 4 frames |
| Dia-1.6B (Nari Labs; Apache 2.0; encoder-decoder transformer over the bytes of `[S1]`/`[S2]` dialogue text and nine delayed 44.1 kHz DAC codebooks: 12 encoder layers of width 1024, 18 decoder layers of width 2048 with grouped-query self-attention and cross-attention, one head over all codebooks; the DAC codec as the vocoder companion), dialogue with two speakers and non-verbal sounds, voices from an audio prompt with its transcript | supported, CPU and Vulkan | transformers 5.23 `DiaForConditionalGeneration` and `DiaProcessor` (CPU, float32, the original checkpoint renamed to its layout; `tools/make_dia_reference.py`; greedy with classifier-free guidance 3.0 and top-k 50; one case without and one with a 5.5 s audio prompt) | text ids and the delay table identical; teacher forced over 160 steps (no prompt) and 100 steps (audio prompt), conditional and unconditional logits of all nine codebooks: 0 argmax disagreements beyond a 0.05 margin, worst logits relative RMS 1.9e-4 (CPU) / 2.0e-4 (Vulkan) without and 2.2e-4 (CPU) with the prompt; greedy sequences identical to the reference (161 rows CPU and Vulkan, 575 rows with the prompt on the CPU), including the end tokens forced by the delay pattern; audio prompt codes 0 of 4266 differ; DAC decode of the reference frames relative RMS 3.8e-5 (CPU) / 5.9e-5 (Vulkan), 8.6e-7 with the prompt's frames; `.slm` round trip generates the same rows and audio |
| VoxCPM2 (OpenBMB; Apache 2.0; tokenizer-free diffusion autoregressive TTS, 2.3 B: MiniCPM-4 text-semantic language model (28 layers, width 2048, LongRoPE) and 8-layer residual acoustic language model, 12-layer local feature encoder and 12-layer local diffusion transformer over 4-frame patches of 64-wide latents at 6.25 patches per second, scalar quantizer, stop head; AudioVAE V2 16 kHz in, 48 kHz out), 30 languages, voice design (a parenthesized description), cloning from a reference recording, continuation of a recording with its transcript, streaming | supported, CPU, Vulkan and CUDA | the official `voxcpm` package 2.0.3 `VoxCPM2Model` (CPU, float32; `tools/make_voxcpm2_reference.py`; seeded diffusion noise, 10 Euler steps, guidance 2.0; cases zero-shot, cloning from 6 s of jfk.wav, and that recording also as a continuation prompt with its transcript) | section 12.3: prompt tokens identical; AudioVAE encoder patches 5e-6 (CPU) / 8e-6 (Vulkan) relative RMS, decoder 1.6e-6 (115.8 dB SNR) / 2.1e-6; teacher forced along the reference's patches with its noise (19-24 patches): stop decisions identical, both language models' states 1e-4 to 1e-2 (the scalar quantizer's rounding flips a level at a few half-step values), diffusion patches 3.6e-4 to 5.6e-3 (CPU) / 5.8e-3 to 1.1e-2 (Vulkan), audio 113-116 dB SNR; free running with the reference's noise: the reference's patch count, 33.7 dB (zero-shot) / 52.3 dB (cloning) audio SNR on the CPU; tiny random model (`tools/make-tiny-voxcpm2.py`) states, patches and audio within 1e-4 (CPU) / 7e-5 (Vulkan, CUDA); `.slm` round trip identical |
| Qwen3-TTS 12Hz 1.7B Base and 0.6B Base (voice cloning: ECAPA-TDNN speaker encoder over a 128-bin log-mel, the reference's 12 Hz codes as an in-context prompt with its transcript, or the speaker embedding alone), 1.7B VoiceDesign (a voice described by an instruction), 10 languages | supported, CPU, Vulkan and CUDA (2026-11-26) | official `qwen_tts` 0.1.1 on transformers 4.57.3 (CPU, f32; greedy talker and code predictor with the wrapper's default text mode, frames capped at 120; README reference recording `clone.wav`; `tests/Sharplight.TextToSpeech.Tests/tools/make_qwen3_tts_variant_reference.py`) | text, reference and instruction ids identical; prompt and interleaved text rows relative RMS 6e-8 to 1.5e-7; speaker log-mel worst absolute error 1.6e-4, speaker embedding relative RMS 1.2e-6 (0.6B) / 6e-7 (1.7B) on CPU, Vulkan and CUDA, reference codes 1616 of 1616 identical, prompt from the recording itself 3e-7 to 1e-6; teacher forced (0.6B in-context 119 frames, 0.6B speaker embedding only 43, 1.7B in-context 49, VoiceDesign 119): 0 talker and 0 code-predictor argmax disagreements on every case and provider, worst top-logit error 0.020-0.042 (CPU), 0.017-0.048 (Vulkan), 0.020-0.046 (CUDA); greedy frames identical up to the reference's first near tie everywhere (CPU: all 119 of the 0.6B in-context and VoiceDesign frames); decoded audio (reference frames cut as the wrapper) relative RMS 1e-6 to 4e-6; saved voice and `.slm` round trip identical. Greedy in-context cloning tends not to stop (also in the reference; the 0.6B continuation is near silence) |
| Pocket TTS (Kyutai; CC-BY-4.0; `kyutai/pocket-tts-without-voice-cloning`, English folder: 6-layer causal transformer of width 1024 over SentencePiece text embeddings and the previous 32-wide latent, a 6-block flow MLP with adaptive layer norms decoding each latent from Gaussian noise in one Lagrangian self-distillation step, an end-of-speech head, and Kyutai's Mimi decoder at 12.5 frames per second), the 27 predefined voices (shipped key-value caches) | supported, CPU and CUDA (2026-12-02; section 12.4) | the `pocket-tts` package 4.0.1 (CPU, f32; `tests/Sharplight.TextToSpeech.Tests/tools/make_pocket_tts_reference.py`, the reference's noise recorded per step; voices alba (one chunk) and marius (two chunks: a decimal number, a sentence sub-split at a comma)) | chunks and token ids identical; teacher forced over 73 / 95 + 124 frames: hidden state relative RMS ≤ 2.7e-6 (CPU) / 3.2e-4 (CUDA), latents ≤ 5.7e-6 / 3.8e-4, end-of-speech logit within 2.2e-5 / 9.4e-4; free running with the reference's noise ends on the reference's frame in every chunk, latents within 4.7e-5 (CPU) / 3.5e-3 (CUDA); Mimi decode of the reference latents (fresh state and 5 ms fade-in per chunk) 6.1e-6 / 5.7e-6 against the package's audio; streamed audio equals the one-shot audio; `.slm` round trip identical |

OuteTTS loading: the language model is the primary file and the WavTokenizer GGUF its `vocoder` auxiliary (`TaskLoadOptions.Auxiliary = [("vocoder", path)]`, `--vocoder` of
`samples/Sharplight.Speak`). `OuteTtsAdapter` is a composite adapter (`ICompositeModelAdapter`, `services.AddCompositeModelAdapter<T>()`): it builds the language model with the adapter of its
architecture, adds the codec weights under `codec.` and the `codec_decode` graph, and describes the model: components `text-model`, `tokenizer`, `codec-decoder`
(config: sample rate, FFT size, hop, vocabulary; symbol bound `T` = 4096 frames). Voices are `voices/<name>.json` attachments of the `text-model` component
(OuteTTS speaker profiles: words with durations and codec tokens); none ship by default.

New generic Core pieces: the `Conv1d` op (time-major `[T, C]`, symbolic `T`, stride / padding / dilation / groups; CPU and a generated Vulkan kernel), `Sharplight.Audio.Window`
and `OverlapAdd` (host side of an inverse STFT; the inverse real DFT and window stay in the graph through the existing `Dft` op), the composite-adapter hook and
`LlmModel.FromTaskModel` made public. Greedy codec chains cannot match llama.cpp token for token: runner-up logits of codec tokens are often within 1e-3 of the winner, so the
check feeds llama.cpp's tokens to both implementations (`OuteTtsTests`). The streaming form decodes each spoken word separately (the decoder attends over all frames, so
this differs slightly from the whole-utterance decode). OuteTTS 0.3 and a default speaker profile are not implemented; llama.cpp 8ca5a80 dropped its OuteTTS demo, so the
reference is the pieces above rather than `llama-tts`.

Kokoro loading: the model is a checkpoint folder (`config.json`, the `.pth` state dictionary, `voices/*.pt`, optionally `lexicon/*.json`); `Sharplight.Import.Kokoro`
(`KokoroImporter`, `services.AddKokoroImporter()`) folds the weight-normalized convolutions (`weight_g` / `weight_v`, a lazily computed effective `weight`), adds the two
LSTM bias vectors of each direction, and stores the vocabulary (`tokenizer/vocab.json`), every voice pack (`voices/{name}.f32`, f32 `[510, 1, 256]`: row `n - 1` is the style
of an utterance of `n` symbols, 128 values for the decoder and 128 for the prosody predictor) and the pronunciation lexicons (`lexicon/{us,gb}_{gold,silver}.json`, the
misaki dictionaries) as attachments, so a `.slm` package carries everything. `KokoroAdapter` (canonical architecture `kokoro`) builds two graphs: `kokoro_text` over the
symbols (ALBERT with one shared layer applied 12 times, duration encoder of bidirectional LSTMs and adaptive layer norms, duration head, convolutional text encoder with an
LSTM) and `kokoro_audio` over the decoder frames (shared LSTM, F0 and noise predictors, the decoder's adaptive residual blocks, the iSTFTNet generator with its
harmonic-plus-noise source, STFT of the source as a convolution, snake residual blocks, and the frequency-domain half of the inverse STFT). The host (`KokoroSynthesizer`)
rounds the predicted durations, expands the features to frames (the length regulator is a row copy), draws the excitation noise (a seeded generator, `Sampling.Seed`) and
overlap-adds the frames (`OverlapAdd`, `center=True` trimming). The English front end (`KokoroPhonemizer`) follows the structure of misaki, the front end the model was
trained with: sentence splitting, the gold and silver lexicons with plural, past tense, progressive and possessive endings, the article before a vowel, numbers read as
words, letter-to-sound rules for unknown words, punctuation passed through; it does not do misaki's part-of-speech dependent choices (heteronyms, the stress of function
words), so unusual sentences differ from misaki slightly (`Language = "phonemes"` bypasses it and takes Kokoro phoneme symbols). British voices (`b*`) use the `gb`
lexicons; other languages need a front end that is not implemented. `SpeechSynthesisOptions.Speed` divides the predicted durations; streaming yields one buffer per sentence
(a sentence of more than 510 symbols is split at word boundaries).

Qwen3-TTS loading: the model folder is enough; the Hugging Face importer reports its `speech_tokenizer/` folder (the 12 Hz codec, section 16) as the `vocoder`
companion (`IHfArchitectureMapping.FindCompanions`), and `Qwen3TtsAdapter` (composite) builds the talker with `DecoderAdapter` (embedding-row input), the code
predictor as a second decoder whose weights and KV caches live under `code_predictor.` (kept in f32: it reads the talker's hidden state, whose outliers near 100
lose precision in the 16-bit-weight paths on Vulkan), and the codec's decoder graph under `codec.`. `Qwen3TtsSynthesizer` follows the reference's non-streaming
`generate_custom_voice`: the projected text of `<|im_start|>assistant\n`, the codec control rows (think / no-think with the language or a speaker's dialect, the
speaker, pad, bos) under text pad / bos rows, the whole text and its end over codec pad rows; per step the talker's first codebook (repetition penalty 1.05, the
top 1024 codec ids except end suppressed, end not before the third frame), the code predictor's 15 codebooks, and the sum of the 16 codebook embeddings plus the
text pad row as the next input. Sampling defaults come from `generation_config.json` (temperature 0.9, top-k 50 for both); a request with temperature 0 is greedy
for both. Audio is decoded in chunks of 300 frames with 25 frames of context, as the reference; streaming decodes every 25 frames. Voices are the speakers
(`ryan`, `vivian`, ...), `SpeechSynthesisOptions.Language` one of the languages (or none / `auto`).

Qwen3-TTS Base and VoiceDesign (since 2026-11-26): the importer maps all three model types (`tts_model_type`); its neutral keys say whether the model reads instructions
(VoiceDesign and the 1.7B CustomVoice; the wrapper drops them for the 0.6B models) and whether the text is interleaved with the first frames (the Base models: the wrapper's
`generate_voice_clone` defaults to `non_streaming_mode=False`). A Base model also gets the ECAPA-TDNN speaker encoder (`EcapaTdnnGraph`: SE-Res2Net blocks, multi-layer
aggregation, attentive statistics pooling, reflect-padded "same" convolutions; weights under `speaker_encoder.` in f32) over a log-mel front end (`LogMelSpectrogram`: 1024-point
FFT, hop 256, 128 Slaney mels to 12 kHz, reflect edge padding 384, magnitude with 1e-9 guard, ln with a 1e-5 floor; the filter bank is an import attachment), and the codec's
Mimi encoder graph for the reference's codes. `Qwen3TtsSynthesizer` implements `IVoiceCloner`: `SpeechSynthesisOptions.ReferenceAudio` with `ReferenceText` builds the in-context
prompt (`generate_icl_prompt`: the reference's and the request's text over the reference's frames, the speaker embedding in place of a speaker's codec row), without a transcript the
speaker embedding alone (`x_vector_only_mode`); a saved voice keeps the embedding and the frames. The reference's frames are decoded with the generated ones and their share of the
audio is cut, as the wrapper does. VoiceDesign takes the voice description from `SpeechSynthesisOptions.Instructions` (`<|im_start|>user\n…<|im_end|>\n` rows before the
prompt); it has no speakers and no cloning. Greedy in-context cloning tends not to stop (the reference's voice runs on, also in the reference); the models' sampling defaults stop.

**Qwen3-TTS from llama.cpp's GGUF pair (#821).** llama.cpp b12774 converts a Qwen3-TTS checkpoint into a libllama text model (`general.architecture` `qwen3tts`: the talker
as a Qwen3 decoder with interleaved M-RoPE sections, which every text / codec position makes plain rope; `token_embd` = the 151936 text rows already through the text
projection MLP, followed by the 3072 codec rows, each named — `<|codec_N|>`, `<|codec_bos|>`, `<|codec_language_english|>`, `<|spk_ryan|>`, ...; `output` = the codec head;
`general.sampling.*` the defaults) and an mmproj (`clip` with `clip.gen.audio.projector_type` `qwen3tts_gen`: the code predictor `a.gen.code.*` with its 15 codebook embeddings
and heads stacked, the 12 Hz codec's decoder `a.gen.wav.*` with f16 convolutions and the snake parameters folded to exp(α) and 1 / (exp(β) + 1e-9), its Mimi encoder
`a.seanet.*` / `a.downsample.*` / `a.gen.enc.*` with the 16 codebooks the frames use, and for the Base models the ECAPA-TDNN speaker encoder `a.conv1d.0` / `a.blk.N` /
`a.asp_*` / `mm.a.fc`). `Qwen3TtsGgufMapping` maps the text GGUF: the codec rows become the talker's `token_embedding`, the text rows `qwen3_tts.text_rows.weight`, which
`Qwen3TtsSynthesizer` reads instead of `text_embedding` + `text_projection`; the control ids, languages and speakers come from the token names. `ClipGgufMapping.ForLayout`
hands the projector to `Qwen3TtsGenGgufMapping` (stacks split into the safetensors import's names, hyper-parameters from the shapes, the speaker encoder's mel filter bank as
an attachment; folded snakes are read as `.alpha_exp` / `.beta_inverse` by `Qwen3TtsCodecGraph`). The text GGUF finds its projector beside it (`GgufImporter.FindCompanions`;
of several pairs in one folder the projector whose name shares the longest prefix with the text model's) or takes it as auxiliary `mmproj`; `Qwen3TtsAdapter.Combine` merges
the pair and splits the `codec.` weights back off into the codec source, so a converted `.slm` holds the pair. Not in the file: the speakers' dialects (`spk_is_dialect`; Eric
and Dylan speak plain Chinese from the GGUF), and the 0.6B models' instruction flag, which the mapping infers from the talker width. llama.cpp's converter fails on the
CustomVoice / VoiceDesign mmproj ("vision_config / audio_config not found": it expects a speaker encoder); `tools/qwen3-tts-gguf/convert_qwen3tts_mmproj.py` runs it without one.

Checked (`Qwen3TtsGgufTests`, CPU; 0.6B CustomVoice and Base converted `--outtype f32` into `~/models/tts/qwen3-tts-gguf`): every canonical weight equals the safetensors
import's (797 CustomVoice, 873 Base; the 77 f16 tensors equal the f16-rounded values, the folded snakes to 1e-6), the text rows are the import's projected text embedding
within 1.2e-6 relative RMS, and so are all `qwen3_tts.*`, `decoder.*` and codec hyper-parameters but the dialects; missing are only the folded text embedding and projection,
the Mimi encoder's codebooks 16-31 and its quantizers' output projections. Against the qwen_tts references of `Qwen3TtsTests`: the prompt rows, teacher-forced talker and
code-predictor choices (no disagreement, worst top logit 1.6e-2), greedy frames up to the reference's first near tie, and the codec's decode of the reference frames
(2.3e-4, the f16 convolutions). Against llama.cpp's `llama-tts` (b12774, CPU, `--temp 0 --top-k 1 --repeat-penalty 1 -ctk f32 -ctv f32 -fa off -n 64`, codes logged by a
local build; `~/models/tts/qwen3-tts-gguf/llamacpp-ref`): llama.cpp's code predictor ignores `--temp` and samples at temperature 1 from the top k, so only `--top-k 1` is
deterministic. CustomVoice without a speaker (llama.cpp has no built-in voices for qwen3tts) gives the same 64 frames; Base cloning a recording with its transcript (the text
prefilled whole, llama.cpp's form: `Qwen3TtsSynthesizer.InterleavedText` off) the same first codes for all 64 frames and the same full frames for 17, then one code-predictor
code differs on a 0.0016 top-two margin. Greedy decoding of these 0.6B models settles into near silence in both engines (with and without the 1.05 repetition penalty), so the
audio was compared only for length.

The 1.7B pairs (#926; CustomVoice, Base and VoiceDesign, b12774 `convert_hf_to_gguf.py --outtype f32 [--mmproj]`, the CustomVoice and VoiceDesign mmprojs through
`convert_qwen3tts_mmproj.py`; ~6.9 GB text + ~1.3 GB mmproj each): the 2048-wide talker reaches the 1024-wide code predictor through `a.gen.code.proj_in`
(→ `qwen3_tts.code_predictor.projection.*`, the import's `small_to_mtp_projection`), and the code predictor's embedding table comes from its embeddings, not its first head.
Every canonical weight equals the safetensors import's (799 CustomVoice / VoiceDesign, 875 Base; the 77 f16 tensors f16-rounded), the text rows the projected text
embedding within 1.3e-7, the hyper-parameters all but the dialects; `instructions` is on for CustomVoice (talker width) and VoiceDesign (no speakers), off for Base (its
projector's speaker encoder), the VoiceDesign projector has no speaker encoder (`The_large_gguf_pairs_map_onto_the_safetensors_weights`). Against qwen_tts 0.1.1 (CPU, f32):
CustomVoice 1.7B with "ryan" and a speaking-style instruction (`make_qwen3_tts_reference.py`'s new instruction argument; `~/models/tts/qwen3-tts-ref-1.7b-customvoice`):
prompt rows (with the instruction's) 5e-8, teacher forced over 40 frames 0 talker and 0 code-predictor disagreements, worst top logit 2.3e-2 (the safetensors import 2.4e-2),
all 40 greedy frames identical (both). VoiceDesign and Base in-context cloning run `Qwen3TtsVariantTests`' cases `design-1.7b-gguf` / `base-1.7b-clone-gguf` on the
`design-1.7b` / `base-1.7b-clone` references (regenerated on fedora-blackwell for #926: VoiceDesign "A calm, warm female voice speaking slowly and clearly.", Base cloning
llamacpp-ref's `ryan-reference.wav` with its transcript): prompt and interleaved rows 4e-8 to 9e-8, speaker embedding 1.1e-6 and reference codes 752 of 752, 0 disagreements
over 119 frames each (worst top logit 1.7e-2 / 2.6e-2, the safetensors import 1.7e-2 / 2.8e-2), greedy frames as the safetensors import's (VoiceDesign 7, up to its first
near tie at frame 0; Base all 119), VoiceDesign decoded audio 1.7e-4 (f16 codec convolutions; the safetensors import 1.1e-6). Base's greedy continuation of that recording is
near silence (RMS 1e-5) in the reference too.

OmniVoice loading: the model folder is enough; the Hugging Face importer reports its `audio_tokenizer/` folder (the Higgs Audio v2 tokenizer, section 16) as the `vocoder`
companion (fine-tunes that ship only `model.safetensors`, such as tokenaii/Replica-Harf-EG / -SA, use the base model's tokenizer as the omnivoice package does: the
importer then takes k2-fsa/OmniVoice's `audio_tokenizer/` (pinned revision first) or eustlb/higgs-audio-v2-tokenizer from the Hugging Face cache, Studio's catalog installs
k2-fsa/OmniVoice's into the model folder, and without either the loader's error names that folder; #194, section 33.3), and `OmniVoiceAdapter` (composite) builds the backbone with `DecoderAdapter` as a bidirectional masked-diffusion model whose `denoise` graph takes embedding rows
(`decoder.embedding_input`; the 8 audio heads are the output projection) and the tokenizer's encoder and decoder graphs under `codec.`. `OmniVoiceSynthesizer` follows the
official `generate`: the style tokens (`<|denoise|>` with a reference, `<|lang_start|>..`, `<|instruct_start|>..`), the text (the reference's transcript first; non-verbal tags such
as `[laughter]` are tokenized on their own), the reference's codes and as many mask frames as the rule-based length estimate gives (`SpeechSynthesisOptions.Speed` divides it); each
of the 32 steps runs the conditional and the unconditional (target only) sequences packed in one pass, mixes their log-probabilities with guidance 2, reveals the scheduled number of
the most confident (code, position) pairs (confidence minus 5 per codebook index, optionally with Gumbel noise of temperature 5) and keeps the argmax of the unmasked codes. A
request with temperature 0 is deterministic (the default adds seeded position noise, which cannot reproduce torch's random stream, so the parity runs are deterministic). Text
longer than 30 s of speech is cut at punctuation and spoken in chunks of about 15 s (the first chunk's voice is the reference of the others when there is no recording) and
cross-faded. The audio is trimmed of long silences, matched to the reference's loudness and faded in and out like the package does (a port of its pydub-based silence removal).
`SpeechSynthesisOptions.Language` takes a language name or id (646 names), `Instructions` a voice design such as `female, british accent` (gender, age, pitch, whisper, an English
accent or a Chinese dialect; validated like the package). The cloning transcript is required (`ReferenceText`); there is no automatic transcription, no text normalization of the
package's optional kind beyond `NormalizeText`, and no built-in speakers; a voice can be saved (`IVoiceCloner`: the reference codes, transcript and loudness). The checkpoint is f32 (3.3 GB with the tokenizer).

Orpheus loading: the language model is the primary source (a Hugging Face Llama checkpoint, here the `unsloth/orpheus-3b-0.1-ft` mirror of the gated canopylabs release) and
the SNAC folder its `vocoder` auxiliary (`TaskLoadOptions.Auxiliary = [("vocoder", snacFolder)]`, `--vocoder` of `samples/Sharplight.Speak`). `OrpheusAdapter` is a
composite adapter like OuteTTS: the language model is built by the adapter of its architecture, `Sharplight.Import.Snac` (`SnacImporter`, `AddSnacImporter()`; priority above
the Hugging Face importer, which also matches the folder) gives the decoding half of the codec with the weight norms folded, and `SnacGraph` is the decoder as a graph of
generic ops (codebook lookups, 1x1 projections, nearest-neighbor upsampling to the finest rate, depthwise convolutions, snake activation, transposed convolutions, the
noise blocks, three dilated residual units per block, tanh). `OrpheusSynthesizer` builds the prompt `[start of human] "{voice}: {text}" [end of text, end of human]` for the
voices tara, leah, jess, leo, dan, mia, zac and zoe, generates through the text-generation machinery, regroups the audio tokens (seven per frame: one coarse, two medium,
four fine codes, each offset by its slot) and decodes; the streaming form decodes every 8 frames with 2 frames of context. The SNAC noise blocks draw random numbers: they
are inputs of the graph (seeded by default) so a decode is reproducible. The decode of one request covers at most 1024 frames (85 s).

New generic Core ops of this round (CPU and Vulkan, time-major `[T, C]` with a symbolic `T`): `ConvTranspose1d` (stride, crop, output padding, groups), `Interpolate1d`
(nearest and half-pixel linear resampling by a rational factor, with exact integer index arithmetic), `Lstm` (one direction's recurrence over precomputed input
projections; on the device one workgroup walks the steps), `Atan2` (IEEE zero handling on both providers), reflect padding for `Conv1d`, and `CumSum` accumulating in double
on the CPU and with compensated summation on the device. The angle of a complex number uses `Where` so the phase of an exactly-zero imaginary part (DC and Nyquist bins) does
not depend on the sign of that zero. `Sharplight.Import.PyTorch` reads a file written by `torch.save(tensor)` and has the shared weight-norm helpers (`TorchWeightNorm`).
Not done: OuteTTS 0.3. (The llama.cpp GGUF pairs of Qwen3-TTS load since #821, above, and Pocket TTS's since #737, section 12.4.)

CSM loading: the checkpoint folder (`Sharplight.Import.HuggingFace`, `CsmHfMapping`, model type `csm`) maps the backbone and the depth decoder like Llama checkpoints (llama3 rope
scalings become `rope.freq_factors`; the decoders take host-composed embedding rows, with the first codebook head as stand-in output), keeps the text embedding, the codebook
embedding table (tied between the backbone's input and the depth decoder's, 32 x 2051 rows), the depth decoder's input projector and its 31 codebook heads under `csm.`, and maps the
bundled Mimi codec (`codec_model.*`, through `MimiHfMapping`) under `codec.`; the Hub tokenizer is sized by `text_vocab_size`, not the 2051-entry audio `vocab_size` (a general
change of the BPE translator: `text_vocab_size` wins when a config has it). `CsmAdapter` (canonical `csm`) builds the backbone through `DecoderAdapter` (embedding input), the depth
decoder as a second decoder under `depth.` and the Mimi decode graph; `CsmSynthesizer` embeds `<|begin_of_text|>[speaker]text<|end_of_text|>`, then per frame samples codebook 0 from
the backbone (temperature 0.9, top-k 50 from the generation config; 0 is greedy), runs the depth decoder over [projected backbone hidden state, code 0, ...] for codebooks 1-31
(positions 0-31; the heads are applied on the host), feeds the sum of the 32 codebook embeddings back, and stops on a frame whose first 31 codes are zero; audio is decoded in chunks
of 250 frames with 25 frames of context, streaming every 25 frames. Not done: audio context (earlier turns with their recordings, which need the Mimi encoder to feed frame
sums into the prompt) and so voice prompting; `ReferenceAudio` is ignored. The catalog entry is documentation only: the repository is gated and its `model.safetensors` was replaced after the
verification (the verified file is no longer at a retrievable revision).


Chatterbox loading: the checkpoint folder (`Sharplight.Import.Chatterbox`, `ChatterboxImporter`, `services.AddChatterboxImporter()`): T3's Llama is
mapped like a Hugging Face Llama checkpoint to the canonical decoder weights (the speech-token embedding is the `token_embedding`, the speech head
the `lm_head`; the llama3 rope scaling becomes `rope.freq_factors`), the text embedding, the learned text and speech positions and the conditioning
encoder keep their names under `t3.`, S3Gen under `s3gen.` (weight norms folded), the voice encoder under `ve.`; the text tokenizer (a character
BPE behind tokenizers' `Whitespace` pre-tokenizer, which the Hugging Face tokenizer translator now converts generically to the byte-level form with
the new `whitespace` pre-tokenizer preset) becomes canonical tokenizer metadata, and `conds.pt` the voice attachments `voices/default/*` (its
`prompt_feat` is a transposed view: the PyTorch reader accepts dense permuted tensors with `TorchCheckpointOptions.AllowPermuted`).
`ChatterboxAdapter` (canonical `chatterbox`) builds the decoder graphs through `DecoderAdapter` (`decoder.embedding_input` adds the multimodal graph:
every T3 row is a host-computed embedding) and four graphs of generic ops: `t3_condition` (speaker projection, the perceiver resampler over the voice's
150 prompt tokens, the emotion row), `s3gen_encode` (token embedding, pre-lookahead convolutions, six conformer layers with relative-position
attention, nearest ×2 upsampling, four more layers, the projection to 80 mel bins, and the speaker condition), `s3gen_estimate` (the causal U-Net
vector field: causal residual blocks with Mish and the time embedding, 56 transformer blocks) and `hift` (F0 predictor, nine-harmonic source with
its random draws as inputs, the source STFT as a convolution, the upsampling generator with snake residual blocks, the inverse-DFT half).
`ChatterboxSynthesizer` runs T3 twice side by side for classifier-free guidance (weight 0.5; the unconditional run has zero text embeddings), applies
the repetition penalty (1.2) to the guided logits and samples (temperature 0.8, min-p 0.05 by default), encodes the voice's 157 flow prompt tokens
plus the generated ones, runs ten Euler steps of the guided flow (cosine time schedule, guidance 0.7) from Gaussian noise, and vocodes the frames after
the prompt with a 20 ms fade-in. Not done: the
multilingual and Turbo checkpoints, the watermark (the reference adds Perth's implicit watermark; Sharplight does not).

Chatterbox voice cloning: with `ve.safetensors` in the folder, `SpeechSynthesisOptions.ReferenceAudio` (`--reference` of
`samples/Sharplight.Speak`) speaks with the voice of a recording, following `prepare_conditionals`. The recording goes to 24 kHz and then
16 kHz, and four encoders, all graphs of generic ops, derive the voice from it:
- `voice_encoder` (three LSTM layers and the projection): the speaker embedding of the 16 kHz signal (librosa's 20 dB trim, 40 mel energies via the
  new `logBase: none` of `LogMelSpectrogram`, 160-frame partials at 1.3 per second, mean of the normalized partials);
- `s3_tokenizer` (the S3 tokenizer v2: strided convolutions, six blocks with rotate-half rotary attention plus the FSMN memory, the FSQ down
  projection; the host takes tanh, scales by 0.999, rounds half to even and reads the ternary digits): T3's prompt tokens from the first 6 s (at most
  150, any length now: the condition graph's prompt is symbolic) and the flow tokens of the first 10 s;
- `campplus` (CAM++: the FCM head over `SequenceConv2d`, the dense TDNN blocks with segment-pooled context masks via `SequencePool`, statistics
  pooling): the x-vector, over the new `kaldi-fbank` feature extractor (torchaudio's `compliance.kaldi.fbank` defaults, mean subtracted);
- the flow prompt's Matcha log-mel at 24 kHz (`LogMelSpectrogram` with the new `edgePadding` and `magnitudeGuard`).
The importer adds the three filter banks as attachments; the components appear only when the voice encoder's weights are present.
`ChatterboxSynthesizer.CloneVoice` / `LoadVoice` return a `ChatterboxVoice`. The last recording's voice is kept for the next request with the same
`AudioBuffer`.

F5-TTS loading: the model is the checkpoint folder (`Sharplight.Import.F5Tts`, `F5TtsImporter`: `model_*.safetensors` with the EMA transformer under
`ema_model.transformer.`, `vocab.txt`; hyper-parameters read from the weight shapes; the character vocabulary as `tokenizer/characters.json`; the
reference front end as a log-mel component: magnitude STFT, torchaudio's HTK mel bank without normalization, ln with a 1e-5 floor, the new
`magnitude` option of `LogMelSpectrogram`) and the Vocos folder its `vocoder` auxiliary (`VocosImporter`; `TaskLoadOptions.Auxiliary =
[("vocoder", vocosFolder)]`, `--vocoder` of `samples/Sharplight.Speak`). `F5Adapter` (composite, canonical `f5tts`) builds `f5_transformer` (the
text embedding with ConvNeXt V2 blocks and filler masking, the input projection with the grouped convolutional position embedding, the time MLP, 22
DiT blocks with adaptive LayerNorm modulation and interleaved-pair rotary attention, the final adaptive norm) and `vocos` (ConvNeXt backbone and the
ISTFT head up to the inverse-DFT frames). `F5Synthesizer` follows `infer_process`: the reference recording (`SpeechSynthesisOptions.ReferenceAudio`
and `ReferenceText`, new) RMS-raised to 0.1 when quieter, the characters of reference text plus text (the reference's segmenter's space insertion
between punctuation and words reproduced for text without Chinese characters), the duration from the reference's frames and the UTF-8 byte ratio,
32 Euler steps over sway-sampled times (coefficient −1) with guidance 2 (a second evaluation without reference audio and text, keeping the filler
mask), Vocos over the frames after the reference. Not done: Chinese text (pinyin conversion), automatic transcription of the reference, chunking of
long texts.

XTTS v2 loading: the model is Coqui's checkpoint folder (`Sharplight.Import.Xtts`, `XttsImporter`: `config.json` with `model_args`, Python's bare
`Infinity` read as null; `model.pth`, a training checkpoint whose config object is built inert by the restricted unpickler (`InertModulePrefixes`),
the state dictionary under `model`; `vocab.json`, a tokenizers file whose merges list repeats pairs: the Hugging Face translator now keeps each
pair's last occurrence, as tokenizers ranks them; `speakers_xtts.pth`, the built-in speakers as `voices/{name}/latents.f32` and `speaker.f32`,
permuted tensors reordered by the new `TorchPermutation`). The GPT-2 maps to canonical decoder weights (`token_embedding` the audio-code
embedding, `lm_head` with bias, XTTS's final norm as the new optional `output_norm_2` after `output_norm`), the text and position tables stay on the
host. `XttsAdapter` (canonical `xtts`) builds the decoder graphs with `decoder.embedding_input` and `xtts_vocoder` (the HiFi-GAN with the speaker
embedding's 1x1 conditioning per upsampling stage). `XttsSynthesizer` follows `Xtts.inference`: English cleaning (`XttsTextNormalizer`), the
language token and `[SPACE]`, start 261 / stop 0; prompt rows = the speaker's 32 conditioning latents, text embedding plus learned position, the
start-of-audio row; then code by code with the model's sampling settings from `config.json` (temperature 0.75, top-k 50, top-p 0.85, repetition
penalty 5 over the codes and the reference's two placeholder ids); the final hidden states (`InferenceSession.CaptureHidden`, new) at the start row
and every code are the latents, linearly interpolated ×4 and ×24000/22050 (torch `align_corners=False`) and decoded with the speaker embedding.
Text is spoken sentence by sentence (wrapped at 250 characters). Sampling: a request whose `SpeechSynthesisOptions.Sampling` is left at its defaults
(only a seed set) now gets the model's own settings in all sampling synthesizers (XTTS, Chatterbox, Orpheus, OuteTTS); `samples/Sharplight.Speak`
passes only the seed unless `--greedy` (with its former fixed settings XTTS ran to the 605-code limit on most seeds; coqui and Sharplight give
4.5 to 6.2 s for the same sentence over six seeds). Not done: the cleaners of the 16 other languages (they are lowercased only; Chinese, Japanese and Korean need their
romanizers), decimal numbers, ordinals and currency amounts as num2words spells them, the speed option.

XTTS v2 voice cloning: `SpeechSynthesisOptions.ReferenceAudio` (`--reference`) speaks with the voice of a recording, following
`get_conditioning_latents` with the model's settings (at most 30 s at 22.05 kHz):
- `xtts_conditioning`: the style encoder (the log-mel divided by `mel_stats.pth`, the conditioning encoder's group-normalized attention blocks,
  the Perceiver resampler's 32 latents with GEGLU feed forwards and the RMS norm), averaged over 4 s chunks;
- `xtts_speaker_encoder`: the decoder's speaker embedding (Coqui's ResNet with squeeze-and-excitation blocks and attentive statistics pooling) of
  the 16 kHz resampling.
Both run over `LogMelSpectrogram` front ends (new options: the Hamming `window` and the reflect `preemphasisEdge`; the torchaudio HTK filter banks
come from the new `HtkMelFilterBank`, which F5-TTS now uses too). Parity vs coqui-tts (`tools/make_xtts_clone_reference.py`, LibriSpeech
1272-128104-0004, with the real torchaudio's Python part, `SL_TORCHAUDIO_DIR`), CPU / Vulkan:
- style latents: worst of 8 chunks 3.7e-6 / 2.7e-6
- speaker embedding: 2.8e-6 / 1.3e-6
- from the reference's signals: conditioning latents 1.9e-6, speaker embedding 3.1e-6
A cloned sentence is transcribed word for word by Qwen3-ASR-1.7B; its speaker similarity to the recording is 0.62, against 0.19 for a built-in
speaker. The Perceiver's latents grow to 1e10 before its norm, beyond f16's range; the split-f16 flash attention on Vulkan scales each query row,
key row and V tile by a power of two into f16's range before splitting (docs/benchmarks.md section 39), so it runs on the tensor cores like
the other attention.

CosyVoice 3 loading: the release folder (`Sharplight.Import.CosyVoice`, `CosyVoiceImporter`, `services.AddCosyVoiceImporter()`:
`cosyvoice3.yaml`, `llm.pt`, `flow.pt`, `hift.pt`, the Qwen tokenizer in `CosyVoice-BlankEN/`, `speech_tokenizer_v3.onnx`, `campplus.onnx`). The
language model's Qwen2 backbone maps to canonical decoder weights with the speech embedding (6561 codes plus 200 control rows) as `token_embedding`
and the speech head as `lm_head`; the text embedding (`cosyvoice3.text_embedding`) stays on the host, rows read per token. The flow keeps its names
under `flow.`, HiFT under `hift.` (weight norms folded). The two ONNX models become weights of generic graphs: the exporter names folded and
transposed tensors `onnx::MatMul_1234`, so the importer names them by the module path of the node that reads them (the new
`OnnxImporter.NodeParameters`, `/blocks.0/attn/query/MatMul` → `blocks.0.attn.query.weight`, MatMul weights transposed); the S3 tokenizer v3 is
the v2 graph (`S3TokenizerGraph`) with 12 blocks, CAM++ is `CamPlusGraph`, which now takes convolutions with an exporter-folded batch norm (a bias,
no statistics). The tokenizer gets CosyVoice 3's 280 added special tokens (`<|endofprompt|>`, `[breath]`, `[laughter]`, ARPAbet and pinyin
tokens) in the release's order. `CosyVoiceAdapter` (canonical `cosyvoice3`) builds the decoder graphs with `decoder.embedding_input`,
`cosyvoice_flow_encode` (token embedding, the pre-lookahead convolutions, ×2 repetition, the speaker projection), `cosyvoice_flow_estimator` (the
DiT: the F5-TTS blocks of `F5TransformerGraph` with a causal convolutional position embedding; CosyVoice applies the rotary embedding before the
head split, which rotates only the first head's channels, `ropeHeads: 1`), `cosyvoice_hift_f0` (the causal F0 predictor) and `cosyvoice_hift` (the
causal generator: left-padded convolutions, nearest upsampling plus convolution, strided causal downsampling of the source, the look-ahead input
convolution). `CosyVoiceSynthesizer` follows `inference_zero_shot` (`ReferenceAudio` and `ReferenceText`: the system prompt, the reference text
and `<|endofprompt|>` before the text, the recording's speech tokens after the task row), `inference_cross_lingual` (`ReferenceAudio` only) and
`inference_instruct2` (the new `SpeechSynthesisOptions.Instructions`, e.g. "Please speak as fast as possible."); the voice is the recording's
speech tokens, its 24 kHz Matcha log-mel (fmax at Nyquist) and its CAM++ x-vector (`S3SpeechEncoders`, now shared with Chatterbox's cloning).
Tokens are drawn by repetition-aware sampling (`CosyVoiceRasSampler`: top-p 0.8 within the top 25, a token seen in the last 10 is redrawn from the
whole distribution), the length between 2 and 20 times the text tokens (as the reference, only the first control row is masked below the
minimum); ten Euler steps over the cosine schedule with guidance 0.7 (full attention, the non-streaming path); the causal HiFT with
`finalize=True`. The text front end is the reference's without its optional normalizers: digits spelled as inflect spells them, the text split
into utterances of up to 80 tokens; markup (`<|…|>`) passes through. Precision notes: the reference predicts F0 in float64 and accumulates the
source phase to about 1e5 rad (`2π · 480 · Σ F0 · k / rate`), where a float32 F0 rounding of 1e-6 moves a harmonic's phase by up to a radian, so
the waveform on Sharplight's own F0 differs by 4e-3 (CPU) to 1e-2 (Vulkan) relative RMS while it matches to 2e-5 on the reference's F0; the
harmonics are computed on the host (`CosyVoiceVocoderGraph.Harmonics`, the running sum in double as torch's CPU cumsum) because a device's
parallel scan and fast sine of such phases are a hundredth off. The release's random tables (the flow's starting noise, the source's uniform
noise) are seeded draws here, inputs of the graphs. Not done: built-in voices (the release has no `spk2info.pt`), the streaming path (chunked
flow with the static 50-frame chunk mask and the cached HiFT), the ttsfrd / wetext normalizers, Japanese kana conversion. The reference script
needs a transformers 5 fix: `Qwen2Encoder.forward_one_step` passes a one-element attention mask with the cache, which transformers 4.51 ignored
and transformers 5 applies (attending to the new row only); the script drops it.

### Streaming, saved voices and text normalization (speech round 4)

Streaming. `CosyVoiceSynthesizer.MelChunked` is the flow of the reference's `streaming=True`: the estimator graph `cosyvoice_flow_estimator_chunked` takes row spans (key rows
`[0, end of the query's 50-frame chunk)`, the `Attention` op's span input) so attention is block-causal over chunks of 25 tokens; the encoder sees its three look-ahead tokens
(the last three tokens of a partial run only serve as look-ahead and produce no frames); the vocoder runs over the whole mel so far and the last eight frames are held back
(`mel_cache_len`), so the chunks add up to the one-shot chunked output (bit-identical on the CPU, relative RMS 9e-2 on Vulkan where the growing prefixes run other kernel shapes and
the harmonic source amplifies rounding). XTTS emits per sentence and, within it, from the vocoder over the GPT latents so far (after 12 codes, then every 20, four rows held back;
identical to the one-shot audio). Chatterbox decodes chunks of speech tokens (15, then 25 per chunk, 8 tokens of context before and 3 after) and cross-fades them (the S3Gen flow
is not causal, so this is an approximation of one-shot synthesis rather than an equivalent). Measured on Vulkan (RTX PRO 4500, a shared and busy machine): CosyVoice 3 first audio after 1.5 s for 9.2 s of speech (whole utterance 20.3 s), XTTS 0.19 s for 6.3 s (whole 5.2 s), Chatterbox 1.2 s for 7.4 s (whole 11.9 s).

Saved voices (`IVoiceCloner`, `VoiceProfile`, `VoiceLibrary`). Tensors per family: XTTS `latents` [rows, 1024] and `speaker`; Chatterbox `speaker`, `prompt_tokens`, `flow_tokens`,
`flow_mel`, `flow_speaker`; CosyVoice 3 `speech_tokens`, `prompt_mel`, `xvector` (and the reference text); F5-TTS `reference_audio` (24 kHz mono) and the reference text. Synthesizing
with the saved voice gives exactly the samples of synthesizing with the recording (checked for XTTS, Chatterbox and CosyVoice 3 on Vulkan after a save and reload).

Text normalization (`Sharplight.Speech.Normalization`): rule-based number, ordinal, date, clock time, currency, percent and abbreviation expansion for EN, DE, FR, ES, IT, PT, ZH and
JA with the number words of each language (English without "and"; German compounds and "ein" before nouns; French soixante-dix/quatre-vingts/et un; Spanish apocope and
"mil millones"; Italian elision and the accent of tré; Portuguese "e" rules and Brazilian scales; Chinese 零 and 两; Japanese kanji numerals with 万/億). Grammatical gender and case are not
modelled (21 is always the masculine form), and these are the essentials of wetext and num2words, not their complete rule sets.

### 12.1 VibeVoice (2026-11-18)

Microsoft's VibeVoice family shares two speech tokenizers (24 kHz audio, one latent per 3200 samples = 7.5 Hz): an acoustic one (a VAE: encoder and decoder, 64-wide
continuous latents) and a semantic one (encoder only, 128-wide). Both are the same causal stack: a stem convolution (kernel 7), seven stages of ConvNeXt-style blocks (RMS norm,
depthwise convolution of kernel 7, layer scale, RMS norm, a 4x feed-forward with GELU, layer scale; 3, 3, 3, 3, 3, 3 and 8 blocks, 32 channels doubling at every stage) and
strided convolutions of kernel 2r between the stages (r = 2, 2, 4, 5, 5, 8), a head convolution; the decoder mirrors it with transposed convolutions. `VibeVoiceTokenizerGraph`
emits them as generic ops; every causal convolution reads its left context from a graph input (`acoustic.cache.N`) and writes the next run's to an output, so a stream of runs
(one frame per run in generation: `VibeVoiceConvCaches` carries the contexts) equals one run over the whole signal, the way transformers' padding cache works; the graphs
cover a fixed number of frames (1 for generation, 64 for encoding whole recordings). Verified against transformers' `VibeVoiceAcousticTokenizerModel` and the semantic encoder on 6 s
of speech (jfk.wav, normalized to -25 dBFS): acoustic latents 3.0e-6, semantic latents 6.9e-6 and the acoustic decoder's waveform 1.7e-6 relative RMS on the CPU; Vulkan 2.5e-4, 3.4e-3
(the semantic encoder's 26 blocks over 2048 channels amplify the GPU's 16-bit matrix products; its latents only feed the connectors) and 2.0e-4.

- **Text to speech** (`vibevoice`, canonical `vibevoice`, `VibeVoiceAdapter`; `Sharplight.Import.HuggingFace`, `VibeVoiceHfMapping`): the Qwen2 language model is built by
  `DecoderAdapter` over embedding rows (like CSM and Qwen3-TTS); the head (`VibeVoiceDiffusionGraph`: latent and condition projections, a timestep MLP, four adaptive-RMS-norm gated
  feed-forward layers, a final modulated layer), the tokenizers and the two connectors (linear, RMS norm, linear) are graphs of their own components; the host keeps the token
  embedding rows, the latent scale and bias, the DPM-Solver (`VibeVoiceDpmSolver`: a port of diffusers' `DPMSolverMultistepScheduler`, cosine schedule, `v_prediction`, order 2,
  midpoint, first order at the end, timesteps and sigmas identical to diffusers for 10 and 20 steps) and the classifier-free guidance (scale 1.3 by default,
  `SpeechSynthesisOptions.GuidanceScale`; steps `DiffusionSteps`, 10 by default). The prompt is the system text, one `Speaker N:` line with the speaker's acoustic latents between the audio
  start and end tokens per speaker with a voice (`SpeakerVoices`, `VoiceProfile`, `ReferenceAudio`: the recording is normalized to -25 dBFS, encoded, sampled with the
  encoder's noise (the request's seed), scaled by the model's latent scale and bias and projected by the acoustic connector), the script (`Speaker N: text` lines; lines without
  a label continue the turn before; a script without labels is speaker 0) and `Speech output:` with the audio start token. Each step takes the best of four tokens: audio start,
  audio end, audio and end of text; an audio token runs the context-free language model (one run that has seen only the audio start token and the frames so far; an audio start
  token mid-speech, as between two speakers, starts it over) and the diffusion head for the next latent, the acoustic decoder turns it into 3200 samples, and the sum of the
  acoustic connector's image of the latent and the semantic connector's image of the semantic encoder's feature of those samples is the next input. `ISpeechSynthesizer`
  (`VibeVoiceSynthesizer`), `IVoiceCloner` (`CreateVoiceAsync`), streaming in buffers of 4 frames (about half a second).
  Both layouts import to the same canonical model (`VibeVoiceHfShared.CanonicalName` maps the tensor names of either; the configurations give the same hyper-parameters, checked by
  `VibeVoiceLayoutTests` against both repositories' configurations and safetensors indexes): transformers' conversion `vibevoice/VibeVoice-1.5B-hf` (carries the Qwen2.5 tokenizer and the
  generation config with the guidance scale and steps; the catalog's variant; the tests give the same numbers as with the original) and Microsoft's `microsoft/VibeVoice-1.5B` (MIT; ships no
  tokenizer: the Qwen2.5 `tokenizer.json` and `tokenizer_config.json` must sit next to it).
- **Speech to text** (section 13.4): `VibeVoiceAsrAdapter` reuses the tokenizers' encoders and the connectors with a Qwen2 7B language model.



### 12.2 Dia (2026-11-19)

Nari Labs' Dia is a dialogue model: the text is bytes (`[S1]` and `[S2]` are the bytes 1 and 2, non-verbal sounds such as `(laughs)` are plain text the model learned), the audio
is nine codebooks of the 44.1 kHz Descript Audio Codec at 86 frames per second, and the decoder predicts all nine codebooks of a frame at once with the codebooks delayed by
`[0, 8, 9, 10, 11, 12, 13, 14, 15]` frames (a frame's codebook c is the token `delay[c]` rows after its first codebook).

- **Loading** (`dia`, canonical `dia`, `DiaAdapter`, a composite adapter; `Sharplight.Import.HuggingFace`, `DiaHfMapping`): both layouts of the network import to the same canonical
  weights: the original checkpoint of the `dia` package (Dia-1.6B: a `config.json` with `data` and `model` sections and no model type, projections as `[in, heads, head dim]`, a
  fused `wi_fused` `[in, 2, hidden]`, one embedding table per codebook; the tensors are transposed on first read, the nine embedding tables concatenated) and the transformers port
  (`model_type` `dia`, as in Dia-1.6B-0626: fused `gate_up_proj`, one embedding table; zero-copy views). The model needs no tokenizer. The DAC codec (Hugging Face `DacModel`, 44.1 kHz,
  9 codebooks of 1024 entries; the existing `DacHfMapping` and `DacGraph`) is the vocoder companion, found in a `dac/` (or `audio_tokenizer/`) folder of the model folder; the catalog
  installs `descript/dac_44khz` as the `vocoder` companion. The importer takes the `dia` package's sampling defaults (guidance 3.0, temperature 1.3, top-k 35, top-p 0.95) or the
  port's `generation_config.json`.
- **Graphs** (`DiaGraph`): the encoder (rotary attention without score scaling, RMS norm, SwiGLU, bidirectional), the decoder step (the sum of the nine codebook embeddings, grouped-query
  self-attention over a KV cache, cross-attention over the encoder rows whose keys and values are projected once per text into states and read through row spans, SwiGLU, one
  head `[9 · 1028, 2048]`), and the DAC encoder and decoder graphs (`codec.`). Text of up to 1024 bytes; the decoder takes up to 3072 + 15 rows (about 35 s).
- **Synthesis** (`DiaSynthesizer`: `ISpeechSynthesizer`, `IVoiceCloner`, streaming): two decoder streams, the conditional one on the text and the unconditional one on a text of zeros
  (classifier-free guidance, `SpeechSynthesisOptions.GuidanceScale`, 3.0 by default; `Sampling`'s temperature, top-k and top-p; temperature 0 is greedy). `DiaTokenSampler` is the
  reference's chain of logits processors: the guided scores `cond + scale · (cond - uncond)` (restricted to the top-k of the guided scores), the temperature (not below 1), only the first
  codebook may end the audio (its end token is forced when it is the best choice, suppressed otherwise), top-k and top-p, and the end tokens of the later codebooks forced after their
  delays; a codebook that has ended continues with padding. A voice is an audio prompt: the DAC codes of the recording (`CreateVoiceAsync`, or `ReferenceAudio` with
  `ReferenceText`) go into the decoder's prompt rows after the start row (delayed like generated frames), and the transcript, written with the same `[S1]`/`[S2]` tags, goes in front of the
  text. One recording gives the voices of both speakers: there is no separate voice per speaker, and the Speak page shows the tag syntax instead of the speaker list. Text that does not
  start with a speaker tag gets `[S1] `; the text is not normalized (the model was trained on raw transcripts). Streaming decodes every 86 completed frames (a frame is complete when the last
  codebook's delay has passed) with 16 frames of context before and after, since the codec's convolutions are not causal.
- Not done: the transformers port's Dia-1.6B-0626 checkpoint was not downloaded (6.4 GB; its mapping is covered by the shared canonical weights, not by a parity run), and long texts are not
  split into chunks (a request over 1024 bytes is rejected).

### 12.3 VoxCPM2 (2026-11-19)

OpenBMB's VoxCPM2 (`openbmb/VoxCPM2`, Apache 2.0) speaks without discrete audio tokens: two language models and a small diffusion transformer generate continuous
AudioVAE latents, four 25 Hz frames (one patch, 160 ms of 48 kHz audio) per step.

- **Loading** (`Sharplight.Import.VoxCpm`, `VoxCpmImporter`, `services.AddVoxCpmImporter()`): the release folder (`config.json` with `"architecture": "voxcpm2"`,
  `model.safetensors`, the AudioVAE as `audiovae.pth` or `audiovae.safetensors`, `tokenizer.json`). The text-semantic model (`base_lm`, MiniCPM-4 with `use_mup` false, so no muP
  multipliers; LongRoPE short factors) maps through the Hugging Face decoder mapping as a Llama; the residual acoustic model (`residual_lm`, 8 layers, no rotary embedding) the same way
  under `residual.` (keys `voxcpm2.residual.decoder.*`). Neither has an output vocabulary: the stop head's last layer ([2, 2048]) stands in as their output head and as the residual
  model's (unused) embedding table, so the decoders compute two logits instead of 73448. The local encoder, the diffusion transformer, the scalar quantizer, the projections and the stop
  head keep their checkpoint names; the AudioVAE goes under `audio_vae.` with the weight normalizations folded (the encoder's log-variance head is left out). The canonical architecture is
  `voxcpm2` (`VoxCpm2Adapter`); everything is storable in `.slm`.
- **Graphs**: both language models are `DecoderAdapter` decoders over embedding rows (the text-semantic one embeds text rows itself and takes the local encoder's rows for audio rows;
  their caches are the usual KV states, the residual model's under `residual.`). `VoxCpm2Graphs` adds the local encoder (a class row plus the patch's four frames per sequence, 12
  bidirectional MiniCPM-4 layers with LongRoPE inside each patch, packed with row spans, then the projection to the language model's width), the diffusion transformer (conditional and
  unconditional sequence of 11 rows each in one run: the two projections of the language models' states, the time embedding, the previous patch, the noisy patch), the junction
  (scalar quantizer `round(tanh(x) · 9) / 9` between two projections for audio rows, the fusion projection of the residual model's input) and the condition and stop logits;
  `AudioVaeV2Graph` the AudioVAE: causal convolutions with snake activations, depthwise residual units, the decoder's sample-rate conditioning (scale and bias rows of the 48 kHz bucket),
  every convolution's left context carried between runs as cache inputs and outputs (`VibeVoiceConvCaches`), so the decoder runs one patch at a time and the encoder 32 frames (1.28 s)
  at a time with results equal to a whole-signal run. No new ops.
- **Synthesis** (`VoxCpm2Synthesizer`: `ISpeechSynthesizer`, `IVoiceCloner`, streaming in buffers of two patches): the prompt is the reference's `_generate_with_prompt_cache` layout:
  an isolated reference voice `[reference start, patches, reference end]` when `ReferenceAudio` (or a saved voice) is given, the text tokens (the continuation's transcript first)
  with the audio start token, then the continuation's patches when the recording comes with its transcript (`ReferenceText`: the package's "ultimate cloning", the same recording as
  reference and continuation). Text is tokenized with multi-character CJK pieces split into characters (the package's `mask_multichar_chinese_tokens`); `Instructions` become the
  parenthesized voice description before the text (voice design, or style control of a cloned voice). Each step: the condition graph gives the diffusion condition and the stop logits; the
  flow-matching sampler runs `DiffusionSteps` (10) Euler steps over the sway-sampled schedule with classifier-free guidance `GuidanceScale` (2.0) and the zero-star rescaling, the first
  step skipped as in the reference; the patch goes back through the local encoder into both models and to the AudioVAE decoder (a continuation prompt's last three patches prime the
  decoder first and their audio is dropped). The stop head may end the speech after three patches; at most `6 · target tokens + 10` patches. Reference audio is resampled to 16 kHz and
  padded to whole patches (at the end for the reference, at the start for the continuation). A saved voice keeps both patch sets and the transcript.
- **Verification** (`VoxCpm2Tests`, `tools/make_voxcpm2_reference.py`; model in `~/models/tts/VoxCPM2`, references in `~/models/tts/voxcpm2-ref`): see the table row above. The text-semantic
  state's relative RMS of up to 1e-2 even on the CPU comes from the scalar quantizer: a value within rounding error of a half step lands in the neighbouring level (one level of one of
  512 latents moves the state by about 1e-2), and the residual state and the diffusion patches inherit a fraction of it; the clone case without such a flip stays at 1e-4. CUDA (`SHARPLIGHT_TEST_PROVIDER=cuda`):
  AudioVAE encoder patches 6.9e-6 and decoder 1.6e-6 (116.0 dB) relative RMS; teacher forced (zero-shot and continuation): stop decisions identical, states up to 9.7e-3, median patch 6e-4 with one sensitive step of the zero-shot case at 0.11 (the next patch is back at 1.3e-3; the CPU has 1.7e-3 there), audio 116.0 / 114.7 dB SNR; the tiny model within 7e-5. Free-running generation diverges slowly once a level flips (the model feeds its own patches back), so it is compared by the patch count and
  the audio SNR. `VoxCpm2TinyModelTests` runs a tiny random checkpoint (`tools/make-tiny-voxcpm2.py`, fixture `Fixtures/tiny-random-voxcpm2.json`) zero-shot and with a 2 s reference,
  streaming against the whole synthesis, and the `.slm` round trip.
- Not done: the package's optional ZipEnhancer denoiser of reference audio and its text normalizer (wetext), the bad-case retry (regenerating when the audio is over six patches per token),
  LoRA adapters, and VoxCPM 1 / 1.5 (`"architecture": "voxcpm"`: another local diffusion transformer and the AudioVAE V1; not inspected further).

### 12.4 Pocket TTS (2026-12-02, #16)

Kyutai's Pocket TTS (`kyutai/pocket-tts-without-voice-cloning`, CC-BY-4.0; ~110 M parameters, made to run on CPUs) is a continuous audio language model. The release has no
`config.json`: a language folder (`languages/english`, `french`, ...) holds `model.safetensors` (the flow language model under `flow_lm.`, the Mimi codec under `mimi.`),
`tokenizer.json` (SentencePiece unigram, 4000 pieces) and the predefined voices `embeddings/*.safetensors`. `PocketTtsImporter` (Sharplight.Import.HuggingFace, registered by
`AddHuggingFaceImporter`) opens the language folder, its `model.safetensors` or the repository folder (then `languages/english`), reads the hyper-parameters from the tensor
shapes and the reference package's per-language text settings (character replacements, semicolons), maps the Mimi decoder onto `MimiAdapter`'s canonical names under `codec.`
(the fused `in_proj` split into q / k / v, converted to f32) and stores each voice's key-value cache per layer as the attachment `voices/{name}/{layer}.f32` ([2, 1, rows, 16, 64]:
keys then values, already rotated; 74-155 rows including the `bos_before_voice` row). The Mimi encoder (all zeros in this release) and `speaker_proj_weight` are not imported:
cloning needs the gated `kyutai/pocket-tts` (#739).

`PocketTtsAdapter` (canonical `pockettts`) builds three graphs. `pocket_step`: pre-norm transformer layers (layer norms with bias, fused projection, rotary embedding over adjacent
pairs, `CachedAttention` over f32 caches, tanh-GELU MLP), the output norm and the end-of-speech head; it also takes the voice's keys and values as inputs (symbol `E`, 0 rows except
on a chunk's first pass) and writes them into the caches from row 0 before the text rows, since a compiled graph owns its states. `pocket_flow`: the flow MLP (`SimpleMLPAdaLN`:
conditioning projection plus the time conditioning, six residual blocks with shift / scale / gate modulation, the final adaptive layer). The time conditioning of the two
`TimestepEmbedder`s (cosine / sine features, two linear layers, an RMS norm over the unbiased variance) depends only on the decoding step, so the host computes it once.
`codec decode`: `MimiGraph.BuildLatentDecoder` (the quantizer's pointwise output projection 32 → 512, then Mimi's decoder; `MimiParameters.RopeStyle` "normal" for Kyutai's
original rotary layout).

`PocketTtsSynthesizer` follows `generate_audio`: the text is prepared and split as `text_chunking.py` does (`PocketTtsText`: replacements, capitalization, sentence-final
punctuation, chunks of whole sentences up to 50 tokens, sentences over the budget sub-split at `,;:`, no split after a decimal period); each chunk starts from the voice's caches,
runs the text embeddings (`conditioner.embed`, read on the host), then per frame feeds the previous latent through `input_linear` (the learned `bos_emb` first), draws noise with
variance = temperature (0.3; `SamplingOptions.Temperature` and `Seed`, Box-Muller from a seeded `Random`, so seeded runs are reproducible but not torch's draws), one LSD step
`x = noise + v(h, s=0, t=1, noise)`, and stops when the end-of-speech logit passed -4 (not in the first 6 frames) plus 3 frames (texts of up to 4 words: 5). A chunk can generate
`(tokens / 3 + 2) · 12.5` frames. Latents are denormalized (`emb_std`, `emb_mean`) and decoded with a fresh decoder per chunk and the reference's 5 ms fade-in. The Mimi
decoder is causal, so decoding in slices equals one decode as long as each slice sees enough context: the two decoder transformer layers each look 250 rows (at 16 rows per frame)
back, so an output depends on 32 earlier frames; slices get 40 (`PocketTtsAdapter.CodecContextFrames`; 25 frames gave 1 % differences). Streaming yields every 8 frames.
`SpeechSynthesisOptions.Voice` is a predefined voice name (`alba` by default, as the reference); `Speed` and `Language` are ignored (one model per language folder).

**llama.cpp's GGUF pair (#737).** llama.cpp HEAD (bf062c6) converts a language folder into a libllama text model (`general.architecture` `pockettts`:
the transformer, `token_embd` = the conditioner's 4001 rows followed by `<|bos_before_voice|>` and `<|audio_bos|>`, the latter `bos_emb` folded through `input_linear`;
q / k / v as three matrices; tokenizer `t5` = SentencePiece unigram) and an mmproj (`clip` with `clip.gen.audio.projector_type` `pockettts_gen`: flow network, `out_eos`,
`input_linear`, `emb_mean` / `emb_std`, the Mimi decoder with f16 convolutions, and the voices as `voice.{name}` [rows, 1024] — not caches but input frames the converter
fits to the shipped caches (`_voice_prompt_embd`), to be prompted after `bos_before_voice`). `PocketTtsGgufMapping` maps the text GGUF onto the canonical names (text rows,
`flow_lm.bos_before_voice`, `flow_lm.bos_row` = the start latent already projected, `self_attn.{q,k,v}_proj.weight`, which `pocket_step` takes instead of the fused
`in_proj`); `ClipGgufMapping.ForLayout` hands the projector to `PocketTtsGenGgufMapping` (canonical `pockettts` too: names as the safetensors import, hyper-parameters from
the tensor shapes, text settings from `clip.gen.audio.model_variant`, voices as attachments `voice-frames/{name}.f32`; f16 convolutions read as f32; the voice-cloning
encoder of a cloning pack is skipped). The text GGUF finds its projector beside it (`GgufImporter.FindCompanions`: a `*mmproj*.gguf` whose projector type belongs to it), or
takes it as auxiliary `mmproj` (`sharplight-speak --mmproj`, `TaskLoadOptions.Auxiliary`); `PocketTtsAdapter.Combine` merges both into one source, so a converted `.slm`
holds the pair. The synthesizer prompts a frame voice (`bos_before_voice` + frames) before each chunk's text instead of writing caches.

Checked (`PocketTtsGgufTests`, CPU; GGUFs converted `--outtype f32` into `~/models/tts/pocket-tts-gguf`): every canonical weight equals the safetensors import's (q / k / v
concatenated = `in_proj`; `bos_row` = `input_linear · bos_emb` to 1e-6; the codec's convolutions equal the f16-rounded values), and so do all `pockettts.*` hyper-parameters
and the 27 voice names; the tokenizer gives the reference's ids. With the pocket-tts package's noise the GGUF voices (frames, not the shipped caches) keep the latents
within 2.8e-3 to 4.1e-3 relative RMS teacher forced (worst frame 1.8e-2) and free-running generation ends at the reference's frame (73, 95, 124 frames); the GGUF codec
decodes the reference latents to the reference audio within 2.2e-6. Against llama.cpp's `llama-tts` at temperature 0 (no flow noise in either engine; f32 KV cache,
`--temp 0 -ctk f32 -ctv f32 -fa off`, references and commands in `~/models/tts/pocket-tts-gguf/llamacpp-ref`): the same frame count (33 and 54 frames), the first four
frames equal within 8e-3 (alba; marius' quiet start 7e-2, the WAV's 16-bit rounding) after the reference's 5 ms fade-in that llama.cpp leaves out, and the loudness per frame
within 0.08 / 0.22 dB (worst 0.3 / 0.6 dB). Later samples drift apart (whole waveforms 0.29 / 0.14 relative RMS), as decoding at temperature 0 amplifies rounding: llama.cpp
against itself with an f16 instead of an f32 KV cache gives 0.52. llama.cpp's own text preparation differs from the reference's (it turns every `;` into `,`, and picks the
end-of-speech tail by token count), so it was compared on texts where both agree. Not compared: quantized GGUFs (the mapping reads any type; host-read rows are dequantized).

Not done: voice cloning (#739), Vulkan / Metal parity runs (#738; this container has no Vulkan driver), the other language folders and the
newer English variants of the gated repository (same architecture; the importer reads their shapes, but only the English release was compared).

## 13. Speech to text (task kind `speech-recognition`)

Speech-to-text models are the first non-LLM kind on the task layer (`ModelKinds.SpeechRecognition`, docs/api-overview.md "Tasks").
They run through the same engine as everything else: the encoder and decoder are graphs of generic Core ops built by an architecture
adapter, the model knowledge lives in the importers, and only the feature extraction and the decoding loop run on the host.

| Family | Formats | Status | Verified against | Test assets |
|---|---|---|---|---|
| Whisper tiny, base, small (and `.en`), large-v3-turbo; medium, large-v1/v2/v3 map the same way but are not verified yet | Hugging Face `whisper` checkpoints; whisper.cpp ggml `.bin` (f32, f16, q4_0/q4_1/q5_0/q5_1/q8_0, k-quants); `.slm` | **supported** (CPU and Vulkan) | transformers (log-mel, encoder output, token-exact greedy ids with and without timestamps, language detection) and whisper.cpp 5922450f CPU build (segments and texts) | hf/whisper-{tiny,tiny.en,base,small}, whisper.cpp/ggml-{tiny,tiny.en,base,base.en,small,small.en}[-q5_1].bin, audio/jfk.wav |
| Whisper as GGUF (any size; tested tiny, base, large-v3-turbo) | transcribe.cpp GGUF (`general.architecture = whisper`, `stt.*` keys, `enc.*` / `dec.*` tensors: the handy-computer/whisper-*-gguf repositories, F32, F16, Q8_0, Q4_K_M ...); whisper.cpp ggml files published with a `.gguf` extension (oxide-lab/whisper-large-v3-turbo-GGUF `whisper.cpp/`) | **supported** (CPU and Vulkan) | whisper.cpp (the same model's ggml file): tiny F16 / F32 segments and texts identical, quantized files word for word; imports to the whisper.cpp file's canonical names, shapes, decoding keys, suppress lists and filter bank | whisper-gguf/handy-computer/whisper-{tiny-{F16,F32,Q8_0,Q4_K_M},base-Q4_K_M,large-v3-turbo-{Q8_0,Q4_K_M}}.gguf, whisper-gguf/oxide-lab/whisper.cpp/whisper-large-v3-turbo-q5_0.gguf |
| Whisper as Candle GGUF (oxide-lab root files, xkeyC) | GGUF with Hugging Face tensor names under `model.`, tokenizer and configuration in separate JSON files | **rejected by name** ("Candle whisper GGUF ... not supported; use the whisper.cpp or transcribe.cpp files") | - | whisper-gguf/oxide-lab/whisper-large-v3-turbo-q4_0.gguf, whisper-gguf/xkeyC/model_q4_k.gguf |
| Distil-Whisper (distil-small.en, distil-large-v3.5) | Hugging Face (`whisper` model type; f16 `model.safetensors` beside an `fp32` variant) | **supported** (CPU and Vulkan; same graph, 2-layer decoders) | transformers (encoder output, token-exact greedy ids with and without timestamps, beam search) | hf/distil-small.en, hf/distil-large-v3.5 |
| Moonshine tiny, base | Hugging Face `moonshine`; `.slm` | **supported** (CPU and Vulkan) | transformers (encoder output, token-exact greedy ids) | hf/moonshine-{tiny,base}, audio/jfk.wav, audio/librispeech-1272-128104-0004.wav |
| Parakeet CTC (parakeet-ctc-0.6b; 1.1b maps the same way) and TDT (parakeet-tdt-0.6b-v3); RNN-T maps but is not verified | Hugging Face `parakeet_ctc`, `parakeet_tdt`, `parakeet_rnnt` (transformers format); `.slm` | **supported** (CPU and Vulkan) | transformers (NeMo log-mel features, encoder output, token-exact greedy CTC / TDT ids) | hf/parakeet-ctc-0.6b, hf/parakeet-tdt-0.6b-v3 |
| GigaAM-v4 (RNN-T main revision, CTC `ctc` branch; e2e head) | Hugging Face `gigaam` (ai-sage's remote-code layout, read without the code); `.slm` | **supported** (CPU, Vulkan, CUDA) | GigaAM's remote code in float32 (torchaudio log-mel features, encoder output, token-exact greedy RNN-T / CTC ids and text) | hf/GigaAM-v4, hf/GigaAM-v4-ctc |
| GigaAM-Multilingual-v2 (21 languages, language-conditioned; e2e head) | Hugging Face `gigaam`; `.slm` | **supported** (CPU, Vulkan, CUDA; section 40.1) | GigaAM's remote code in float32 with the request's language (encoder output, token-exact greedy RNN-T ids and text) | hf/GigaAM-Multilingual-v2, audio/librivox-rotkaeppchen-de.wav |
| GigaAM-v3 (`e2e_rnnt` = main, `e2e_ctc`, `rnnt`, `ctc` branches) | Hugging Face `gigaam` (`pytorch_model.bin`, read without the code); `.slm` | **supported** (CPU, Vulkan, CUDA) | GigaAM's remote code in float32 (log-mel features, encoder output, token-exact greedy RNN-T / CTC ids and text; section 41) | hf/GigaAM-v3-{e2e-rnnt,e2e-ctc,rnnt,ctc} |
| Canary (canary-1b-v2) | Hugging Face `canary` (transformers format); `.slm` | **supported** (CPU and Vulkan; transcription and translation prompts, no timestamps) | transformers (encoder output, token-exact greedy ids of an English transcription with punctuation) | hf/canary-1b-v2 |
| Canary as GGUF (canary-1b-v2, canary-1b-flash, canary-180m-flash; the `canary2` prompt format) | transcribe.cpp GGUF (`general.architecture = canary`, `stt.canary.*` keys, `enc.*` / `dec.*` tensors: the handy-computer/canary-*-gguf repositories, F16, Q8_0, ...) | **supported** (CPU; #943) | canary-1b-v2 F16: encoder output within 2.5e-3 relative of transformers, greedy ids identical to transformers on jfk and LibriSpeech; Q8_0, canary-1b-flash Q8_0 and canary-180m-flash Q8_0 (encoder projection): text identical to transcribe.cpp's CPU run on both clips. canary-1b (the older `canary` prompt format) is rejected | speech-gguf/canary-1b-v2-{F16,Q8_0}.gguf, speech-gguf/canary-{1b,180m}-flash-Q8_0.gguf |
| Cohere Transcribe (cohere-transcribe-03-2026, 14 languages) | Hugging Face `cohere_asr` (the Hub layout with NeMo tensor names and transformers' own `save_pretrained` layout); `.slm` | **supported** (CPU, Vulkan, CUDA; transcription with punctuation, recordings over 35 s split on the waveform, no timestamps; section 13.5) | transformers' native `cohere_asr` (features, projected encoder output, token-exact greedy ids on 7 recordings in 5 languages incl. chunked 45-60 s recordings) | hf/cohere-transcribe-03-2026, hf/tiny-random-cohere-asr |
| Qwen3-ASR (1.7B), Voxtral Mini 3B: audio language models | Hugging Face (`qwen3_asr` original and `-hf` layouts, `voxtral` with `tekken.json`); transcribe.cpp `qwen3_asr` GGUF | **supported** (CPU and Vulkan), section 13.2 | transformers (token-exact greedy ids) | hf/Qwen3-ASR-1.7B[-hf], speech-gguf/Qwen3-ASR-1.7B-F16.gguf, hf/Voxtral-Mini-3B-2507 |
| Nemotron 3.5 ASR streaming 0.6B (`nemotron3_5_asr`) | Hugging Face (transformers format); `.slm` | **supported** (CPU and Vulkan; offline, default lookahead of 3 rows, 128 language prompts); round 5, section 13.3 | transformers (log-mel, encoder output, token-exact greedy RNN-T ids) | hf/nemotron-3.5-asr-streaming-0.6b |
| Voxtral Mini 4B Realtime (`voxtral_realtime`) | Hugging Face (`tekken.json`; the `consolidated.safetensors` copy is ignored); `.slm` | **supported** (CPU and Vulkan; offline mode, one window of up to about 55 s per request); round 5, section 13.3 | transformers (projected audio embeddings, token-exact greedy ids incl. pad / word markers) | hf/Voxtral-Mini-4B-Realtime-2602 |
| VibeVoice-ASR 7B (`vibevoice` original layout with `VibeVoiceForASRTraining`; two speech tokenizers and connectors feeding a Qwen2 7B decoder), speaker-diarized long-form transcripts with timestamps | Hugging Face (Microsoft's original layout; the tokenizer files of `microsoft/VibeVoice-ASR-HF` next to it); `.slm` | **supported** (CPU and Vulkan); 2026-11-18, section 13.4 | transformers 5.23 `VibeVoiceAsrForConditionalGeneration` (audio rows, token-exact greedy ids) | vibevoice/VibeVoice-ASR, jfk.wav, a 17 s two-speaker conversation |

How it is built (2026-11-15):

- **Model**: canonical architecture `encoder_decoder` with `encoder.input` "audio" (`EncoderDecoderAdapter`): the encode graph takes one
  window of log-mel features [mel bins, 3000] (`InputRole.AudioFeatures`) and runs the `AudioConvStem` (two generic time-major
  `Conv1d` ops, the op the text-to-speech codecs use, with GELU, then learned positions) and pre-norm LayerNorm layers; the decode graph has a KV cache for self-attention and caches the
  cross-attention keys and values per window (`cross_attention.cached`: projected once on the window's first pass, E = 1500, later
  passes carry no source rows). The adapter sets the model description (`SpeechRecognitionDescription`): components `encoder`,
  `decoder` (row and context bound 448), `tokenizer` (the canonical `TokenizerData` JSON as the attachment `tokenizer/tokenizer.json`)
  and `feature-extractor` (log-mel configuration, filter bank as the attachment `feature-extractor/mel-filters`).
- **Importers**: `Sharplight.Import.HuggingFace` (`WhisperHfMapping`: filter bank computed as transformers' feature extractor does,
  speech keys from `generation_config.json`) and the new `Sharplight.Import.WhisperCpp` (`WhisperCppImporter`: the legacy ggml
  container, weights zero-copy from the memory map, the stored filter bank, and the vocabulary rebuilt into a byte-level BPE tokenizer
  whose merges are recovered from the token ranks, plus Whisper's special tokens and non-speech suppression list; the rebuilt tokenizer
  encodes exactly like the transformers tokenizer and yields the same suppress lists).
- **Host**: `LogMelSpectrogram` (feature-extractor type `log-mel`, behind the internal `IAudioFeatureExtractor`; the default) or, with
  `TaskLoadOptions.AudioFeatureExtraction = Graph` (toggle `SHARPLIGHT_AUDIO_FEATURES=graph|host`, #752), `GraphLogMelSpectrogram`: framing
  (rows of one hop joined by slices, no gather table), window, the generic `Dft` op, power / magnitude, the mel filter bank MatMul and the
  logarithm as a graph on the model's devices in static passes of 2048 frames; padding and pre-emphasis before it and the parts that need
  the whole recording after it (Whisper's dynamic-range clamp against the recording's peak, the affine rescale, NeMo's per-channel
  normalization: `LogMelSpectrogram.Finish`, a second pass) stay on the host. All four speech recognizers take it; on the CPU it equals the
  host extractor to 1e-5 (Whisper, NeMo) / 4e-5 (GigaAM) with their configurations (`GraphLogMelSpectrogramTests`; real checkpoints:
  the `GraphFeatures…` theories of the Whisper / Parakeet / GigaAM parity classes). Host stays the default: on the CPU the graph is
  faster for NeMo and for long Whisper recordings (mixed-radix FFT since #820; a 30 s Whisper recording is still 0.66x), GPU parity and timing are #817 (NVIDIA) and #818 (Metal), benchmarks §301.
  Recognition: `EncoderDecoderSpeechRecognizer`: language detection,
  transcribe / translate, greedy, sampled or beam-search decoding with the timestamp rules (`SpeechRecognitionOptions.BeamSize`;
  `SpeechBeamSearch` follows transformers' `num_beams` selection and length normalization, and evaluates the beams on the single KV
  cache by rewinding it to each beam's shared prefix), no-speech detection, and long-form transcription that advances window by window
  to the last complete timestamp segment (optionally conditioned on the previous text). Temperature fallback and word timestamps: see
  "STT quality features" below.
- GGUF (2026-11-15): `WhisperGgufMapping` in `Sharplight.Import.Gguf` reads transcribe.cpp's self-describing layout (the
  `whisper-*-gguf` repositories with the most Whisper downloads on the Hub): hyper-parameters from `stt.whisper.*`, the log-mel
  settings from `stt.frontend.*`, the filter bank tensor `frontend.mel_filterbank` as the `feature-extractor/mel-filters` attachment
  (GGUF mappings can store tensors as attachments, `IGgufArchitectureMapping.MapAttachmentName`), the stored BPE vocabulary and merges
  (every id from end-of-text on typed as control), the special token ids and the transformers suppress lists. whisper.cpp ggml files
  renamed to `.gguf` open through `WhisperCppImporter` (it claims files by their magic, not their extension). Candle's whisper GGUF
  files are rejected with a message that names them.
- large-v3-turbo on jfk.wav: whisper.cpp f16, q5_0 and q8_0 files, the transcribe.cpp Q8_0 / Q4_K_M files and oxide-lab's whisper.cpp
  q5_0 `.gguf` all give whisper.cpp's transcript ("And so, my fellow Americans, ask not ...").
- Hugging Face checkpoints that ship weight variants next to `model.safetensors` (`model.fp32.safetensors`, ...) load the default file
  only, as transformers does.

Round 2 (2026-11-16): the other speech families on the same engine and task client.

- **Moonshine** (`MoonshineHfMapping` → `encoder_decoder`): a variable-length audio encoder over the raw waveform (feature extractor
  `waveform`): the `AudioConvStem` generalized to unpadded convolutions with per-convolution activations and a one-group signal norm, rotary
  attention (`attention.rope.*`, GPT-J pairs on the first 90 % / 62 % of each head) in the encoder and the decoder's self-attention, a
  SwiGLU decoder MLP (the fused `fc1` split), bias-free LayerNorms, and a decoder prompted with the start token only. The checkpoint's
  head-dimension padding only aligns the reference kernels and is not mapped. Windows are up to 30 s and not padded; the decoder's cross
  states hold the rows of the longest window and the decode graph's `RowSpans` input limits the cross-attention to the current window.
- **Parakeet** (`ParakeetHfMapping` → `conformer_asr`, `ConformerAsrAdapter` + `ConformerEncoder`): NeMo's front end on the host
  (`log-mel` with pre-emphasis, a symmetric 400-sample window, ln(mel + 2⁻²⁴), per-channel normalization), the 8× depthwise-separable
  subsampling on the new generic `SequenceConv2d` op (2-D convolution over a time-major feature map whose time axis varies per run),
  conformer blocks with Transformer-XL relative-position attention on the new generic `RelativeAttention` op (CPU and Vulkan), batch norm
  folded into a scale and shift at load, the depthwise convolution on `Conv1d` with groups. CTC models output the logits from the encode
  graph; transducers get the `predict` graph (embedding + LSTM layers from generic ops, the states kept by the host) and the `joint` graph.
  The decoding runs on the host in Core (`FrameSpeechRecognizer`): CTC greedy (merge repeats, drop blanks) or a prefix beam search
  (`BeamSize`), greedy RNN-T and TDT (duration-aware row advance, NeMo's symbols-per-step guard). Each window becomes one segment with the
  times of its first and last kept token; `TimestampGranularity.Word` gives word times from the token rows (80 ms per encoder row).
- **Canary** (`CanaryHfMapping` → `encoder_decoder` with `encoder.type` "conformer"): the Parakeet encoder in front of the pre-norm
  transformer decoder (NeMo's fixed sinusoidal positions as the position table, an embedding LayerNorm), prompted with the checkpoint's
  template (`speech.prompt_template_ids`: start of context, start of transcript, emotion, source and target language, punctuation, no ITN,
  no timestamps, no diarization); `Translate` sets the target language to English; requests without a language use English
  (`speech.default_language`, Canary has no language detection).
- **Canary as GGUF** (#943, `CanaryGgufMapping`): transcribe.cpp's `canary` files map to the same canonical model as the Hugging Face
  checkpoint (the FastConformer encoder and front end through `ParakeetGgufMapping`'s shared helpers, `dec.layer.N.*` → the decoder
  layers, `enc.proj` → `encoder.projection` for canary-180m-flash's 512-wide encoder). The prompt template, languages (`general.languages`
  or the aggregate tokenizer's `lang_codes`, each with `stt.canary.special.lang.<code>_id`) and stop token come from `stt.canary.special.*`;
  the template is the transformers one (transcribe.cpp prepends a `▁` for single-vocabulary files, as NeMo's prompt formatter renders the
  empty decoder context). The decoder position table is the file's own `dec.embed.pos_enc`, NeMo's `FixedPositionalEncoding` buffer with sin
  and cos interleaved; transformers' Canary computes [sin | cos] concatenated (same frequencies), and the Hugging Face import follows it. Both
  give the same greedy ids on jfk and LibriSpeech (follow-up: compare with NeMo itself).
- Recordings longer than a window (30 s): the frame recognizers (Parakeet, GigaAM, Nemotron ASR, wav2vec2 CTC) cut at quiet points (#941,
  `FrameWindowing`): each cut lies at the quietest 0.1 s of the 4 s before the window end less 3 s; a window encodes 3 s past its cut (so
  no sentence end is forced at its edge and a word across the cut stays whole) and the next window starts at the cut, in the pause.
  Each word belongs to the window it starts in, against the previous window's last word with a 0.25 s jitter allowance, or from its end when
  it runs past the cut (a stop closure inside a word can be quieter than a noisy pause), so a word on a cut is neither doubled nor lost.
  Each window gets the features of its own audio (as transformers and NeMo give chunks). Recordings within one window are decoded exactly
  as before. The encoder-decoder families with `speech.chunk_seconds` cut on the waveform at quiet points (`WaveformChunking`); Whisper
  keeps its timestamp-driven long-form loop.
  WER on 12 joined LibriSpeech test-clean chapters (2.5 min each, 4952 words, CPU; `FrameWindowingTests.LongRecordingWer`, recordings from
  `tests/Sharplight.Speech.Tests/tools/make_long_librispeech.py`):

  | windowing | parakeet-tdt-0.6b-v3 | parakeet-ctc-0.6b | nemotron-3.5-asr-streaming-0.6b | wav2vec2-base-960h |
  |---|---|---|---|---|
  | before #941 (hard cuts, features normalized over the recording) | 12.76 % | 2.06 % | — | — |
  | hard cuts, features per window | 11.43 % | 2.10 % | 4.30 % | 3.96 % |
  | quiet cut, no context | 2.75 % | 1.96 % | 3.27 % | 3.27 % |
  | context 1 s | 3.01 % | 1.72 % | 3.29 % | 3.21 % |
  | context 2 s | 2.93 % | 1.84 % | 3.03 % | 3.11 % |
  | **context 3 s (default)** | **2.00 %** | **1.84 %** | **3.15 %** | **3.13 %** |
  | context 2 s, cut at the latest point (no search) | 7.71 % | 2.20 % | 4.40 % | 3.39 % |
  | context 2 s before and after the cut | 4.24 % | 1.84 % | 3.49 % | 3.11 % |

  parakeet-tdt-0.6b-v3 skips whole sentences of a window that starts in the middle of speech (transformers' `ParakeetForTDT` drops the
  same sentence of the same 30.00-60.00 s slice), hence the cuts in pauses and no context before them; its numbers move by ~0.5 % with one
  skipped sentence. The default costs ~7 % more windows than back-to-back ones (78 vs 72-73 for the 1850 s). `JoinedClipsKeepEveryWordOnce`
  (all seven frame checkpoints) checks a word on the old cut: hard cuts wrote "as national as As a jingo poem". GPU rows: #968.
  ConformerAsrAdapter / Wav2Vec2CtcAdapter round `rowFrames` (Nemotron's causal subsampling gave 7 instead of 8: word times ran 12 % slow).

Parity of round 2 (fixtures from `tools/make_{moonshine,parakeet,canary}_fixtures.py`; jfk.wav and the 29.4 s LibriSpeech dev-clean
utterance 1272-128104-0004, each one window):

| Check | Result |
|---|---|
| greedy ids vs transformers `generate`: moonshine-tiny, moonshine-base | identical, CPU and Vulkan, both clips |
| greedy ids vs transformers: parakeet-ctc-0.6b (CTC), parakeet-tdt-0.6b-v3 (TDT) | identical, CPU and Vulkan, both clips |
| greedy ids vs transformers: canary-1b-v2 (English transcription with punctuation) | identical, CPU and Vulkan, both clips |
| NeMo log-mel features vs transformers' `ParakeetFeatureExtractor` | max abs error 6e-5 (values up to 3.4) |
| encoder output, Moonshine | ≤ 3.3e-5 relative (CPU: f32 sums of the 127-tap waveform convolution in another order), Vulkan ≤ 1e-5 |
| encoder output, Parakeet and Canary (24 / 32 conformer blocks) | ≤ 2.5e-5 relative, CPU and Vulkan |

Parity on jfk.wav (11 s):

| Check | Result |
|---|---|
| log-mel features vs transformers (`WhisperFeatureExtractor`) | max abs error 3.8e-6 (values up to 1.33) |
| encoder output vs transformers, f32 checkpoints | max abs error 1.1e-5 to 1.4e-4 for values up to 10 to 28 (≤ 5e-6 relative), CPU and Vulkan |
| greedy ids vs transformers `generate` (tiny, tiny.en, base, small; without and with timestamps) | identical, CPU and Vulkan |
| greedy ids vs transformers, Distil-Whisper (distil-small.en, distil-large-v3.5) | identical, CPU and Vulkan; encoder within 2e-5 relative (distil-small.en's f16 weights on Vulkan: within 2e-3, f16 matrix products) |
| 5-beam search vs transformers `generate(num_beams=5)` (tiny, tiny.en, base, small, distil-small.en; without and with timestamps) | identical ids (tiny, tiny.en and distil-small.en pick different sequences than greedy), CPU and Vulkan |
| language detection (tiny, base) | `en`, then identical ids to transformers without a language |
| whisper.cpp f16 files (6 models): segments with timestamps and `-nt` text | identical to whisper.cpp's CPU build, CPU and Vulkan |
| whisper.cpp q5_1 files (6 models) | same words; 3 of 24 runs differ in one punctuation mark. ggml multiplies quantized weights with activations quantized to 8 bits, Sharplight with the dequantized weights; whisper.cpp's own CPU and CUDA builds disagree on the same commas (e.g. small.en-q5_1) |

STT quality features (2026-12-02, issue #14):

- **Word timestamps** (`TimestampGranularity.Word`) for Whisper: the original Whisper's `timing.py` (`WordAlignment`). The adapter adds an
  `align` graph to the decoder component of fixed-window, pre-norm speech decoders (`EncoderDecoderAdapter`, `WellKnown.AlignGraph`): the
  decoder without a KV cache over prompt, no-timestamps token, text and end token, up to the last alignment layer, with the scaled
  cross-attention products of each alignment head as output ([A · T, 1500]). The heads come from `generation_config.json`'s
  `alignment_heads` (`speech.alignment_heads`); files without them (whisper.cpp, GGUF) use every head of the second half of the decoder
  layers, the original Whisper's default. On the host: softmax over the window's content rows, standardization per row, a 7-wide median
  filter, the mean over the heads, dynamic time warping (f32 costs as `dtw_cpu`), word splits as `split_to_word_tokens`, and
  `add_word_timestamps`' corrections (median durations, punctuation merging, segment start / end moved to the words); a window that does not
  end with a lone timestamp continues at its last word's end. The word probability is the token's probability among the text tokens while
  decoding (the reference reads it from the alignment pass). Packages converted before #14 have no `align` graph and give no words; convert
  them again (or `sharplight-convert rebuild`).
- **Temperature fallback** (`SpeechRecognitionOptions.TemperatureFallback`, off by default as in transformers): the original Whisper's
  `decode_with_fallback` (compression ratio of the zlib-compressed UTF-8 text > 2.4 or mean log probability < -1 → sample again at 0.2, 0.4,
  ... 1.0, best of 5 by summed log probability over length; probably silent windows are not retried; text sampled above 0.5 is dropped from
  the next window's prompt). .NET's zlib-ng compresses a few bytes differently from zlib, so ratios can differ by ~1 %.
- **Long recordings with VAD**: `UseVoiceActivityDetection` (Silero VAD, done before #14) for every recognizer.

| Check (fixtures from `tools/make_whisper_word_fixtures.py`: transformers' greedy tokens, openai-whisper 20250625's `add_word_timestamps` on the features of the audio padded to 30 s) | Result |
|---|---|
| word texts, word times, segment times: whisper-tiny, whisper-tiny.en, whisper-base, whisper-small (jfk.wav and the first window of LibriSpeech 1272-128104-0004) | identical (69 / 81 / 80 / 83 words, every time equal to the 10 ms), CPU and CUDA (Vulkan not run: no NVIDIA Vulkan on 68a2a82ba96a) |
| two-window recording (jfk + LibriSpeech, 40 s) | words in order, the second window continues at the first window's last word |
| DTW path, compression ratios | identical to `dtw_cpu`; ratios within 5 % of `zlib.compress` |

openai-whisper itself pads the window's log-mel with zeros (not the audio), which moves its attention a little: its own `transcribe` differs
from these references by up to a few rows; its decoding rules also differ slightly from transformers' (which the engine follows token for token).

Tests: `tests/Sharplight.Speech.Tests` (`MoonshineParityTests`, `ParakeetParityTests`, `CanaryParityTests`, `CtcDecodingTests`,
`WhisperWordTimestampTests`,
`WhisperTransformersParityTests`, `WhisperCppParityTests`, `WhisperGgufParityTests`, `WhisperCppVocabularyTests`,
`SpeechPackageTests`: conversion to `.slm`, loading through the DI task API with identical tokens, per-component precompilation;
`FourierTransformTests`), fixtures from `tests/Sharplight.Speech.Tests/tools/make_whisper_fixtures.py`; the audio endpoints in
`Sharplight.Serving.Tests` (`AudioApiTests`); the Studio inspector in `PackageInspectorTests.SpeechPackage_ShowsSpeechRecognitionComponents`; recognition, loading and the Transcribe page for the GGUF and whisper.cpp files in `GgufRealModelTests`.

Live transcription (2026-12-02, issue #948): `ISpeechRecognizer.TranscribeLiveAsync(IAsyncEnumerable<AudioBuffer>)` takes audio as it arrives (buffers of any
length, rate and channel count) and yields `SpeechRecognitionUpdate`s while it runs: `Partial` (the unconfirmed text after the last final update, replaced by
the next partial) and `Final` (confirmed text, appended; texts carry their leading space, the transcript is the concatenation of the finals). Settings are
`SpeechRecognitionOptions.Live` (`LiveTranscriptionOptions`: `UpdateInterval` 1 s, `MaxPendingAudio` 24 s, `AgreementPasses` 2, `PartialResults`).

- **Streaming models** step through the audio natively. Kyutai's delayed-streams STT (`MoshiSpeechRecognizer`, section 45.1) encodes each interval's new
  frames with Mimi (128 frames of encoder context, as the conversation does) and steps them through the temporal transformer; a word is final when the next
  word's end-of-padding token arrives (or the audio ends), the word in progress is the partial text. Windows are cut like `TranscribeAsync`'s (the session's
  frames less the padding), so the words and their times equal the whole recording's.
- **Every other recognizer** (Whisper, Parakeet / Canary / the transducers, Moonshine, audio language models, VibeVoice, ...) gets the default implementation
  (`LiveTranscription`, `LiveTranscriptionState`): the input is read on its own task, and every `UpdateInterval` of new audio one `TranscribeAsync` pass decodes
  the pending audio (everything after the last cut); the words that the last `AgreementPasses` hypotheses agree on (compared without case and punctuation)
  are confirmed, except words in the last second of the pending audio (passes often agree on a misheard word there; on whisper-tiny.en "And so am I fellow"
  without this guard). Confirmed speech stays in the pending audio until it is cut, and a later pass may hear it with another word count ("don't" / "do not",
  a split or merged token), so each hypothesis is aligned with the confirmed text before comparing: by time (its words centred at or before the end of the
  last confirmed word), moved to where the hypothesis repeats the last confirmed words (up to three, a single word also as another form like "asked" for
  "ask"; nearest first, within two words or 3 s, since times estimated from text length drift), and words just after the boundary that repeat the confirmed
  tail are skipped (as whisper_streaming). Agreement, the partial text and cuts only use the unconfirmed rest; once a cut removes all confirmed words, the
  cut is the boundary. Once the pending audio is longer than half of `MaxPendingAudio`, it is cut at the end of the last fully confirmed segment (or between
  confirmed words when the model gives word times); beyond `MaxPendingAudio` everything but its last segment is confirmed as it stands. A pass that takes
  longer than the interval makes the next one take all audio received meanwhile. With `ConditionOnPreviousText` each pass is prompted with the last 200
  characters of confirmed text; a detected language is kept for later passes. Segment-only recognizers spread a segment's time over its words by length.
  Streaming-trained encoders (Nemotron 3.5 ASR's cache-aware FastConformer, Voxtral Realtime's causal tower) still re-decode here: incremental encoder
  states are a follow-up.
  Over HTTP (#958): the `/v1/audio/transcriptions` WebSocket (`transcript.partial` / `transcript.final` / `transcript.done` events) and `stream=true` on
  the upload (OpenAI's `transcript.text.delta` / `.done`); docs/api-overview.md "Live transcription over HTTP".
  From C (#959): `sharplight_transcription_live_start` / `_push` / `_finish` with a callback per update; docs/c-api.md "Live transcription".

| Check | Result |
|---|---|
| `LiveTranscriptionTests` (Core.Tests, a scripted recognizer: segmented speech with and without word times, 60 s without pauses, one agreement pass, conversion, source failure; confirmed words heard later split in two or merged with a neighbour, at the start and right behind the confirmed text, with and without word times) | transcript = the script's words, each once; passes stay ≤ 24.5 s; most text confirmed while the audio runs |
| whisper.cpp tiny.en / base.en, jfk.wav in 250 ms buffers at 4x real time, CPU (`LiveTranscriptionRealTests`) | the whole recording's words; latency (confirmed − spoken) 1-2 s typical, up to 4 s |
| base.en, three jfk copies with 1 s of silence between them (35 s, beyond one Whisper window) | the three copies' words, most final updates before the audio ended; at most one word per copy may differ (under machine load passes fall elsewhere, and two of them sometimes agree on "asked" for "ask") |
| Kyutai stt-1b-en_fr, jfk.wav (24 kHz) in 250 ms buffers, 240 ms steps, CPU (`MoshiSttTests.Live_transcription_gives_the_recordings_words`) | the whole recording's words with identical times (1e-6 s); the first words final at 3 s of audio |

Whisper can hear a word in trailing silence of a short pass ("Yeah." after the last copy when the stream ended with 1 s of silence): use
`UseVoiceActivityDetection` for live input with long pauses.

### 13.1 Speech popularity sweep (2026-11-16)

The most downloaded `automatic-speech-recognition` and `text-to-speech` models of the Hub (sorted by downloads, cross-checked with the
`text-to-audio` list), tried in the formats they are distributed in. References: transformers 5.23 (greedy, float32, CPU) in a venv; clips: jfk.wav,
LibriSpeech 1272-128104-0004, and FLEURS test clips in German, Spanish and Japanese. "Same text" compares case- and punctuation-insensitively.

| Model | Format | Result |
|---|---|---|
| openai/whisper-large-v3 | HF | same text as transformers on all 5 clips (CPU of the reference, Vulkan) |
| handy-computer/whisper-large-v3-gguf | GGUF Q5_K_M | same text as transformers on all 5 clips |
| facebook/wav2vec2-base-960h | HF | **new**: CTC ids and text identical to transformers on jfk and LibriSpeech, CPU and Vulkan (`Wav2Vec2ParityTests`) |
| jonatasgrosman/wav2vec2-large-xlsr-53-japanese | HF `pytorch_model.bin` | **new**: layer-normed feature encoder and pre-norm layers; text identical to transformers on the Japanese clip |
| handy-computer/parakeet-tdt-0.6b-v3-gguf | transcribe.cpp GGUF F16, Q8_0 | **new**: F16 text identical to the HF checkpoint on 5 clips, tokens identical on jfk and LibriSpeech, CPU and Vulkan (`ParakeetGgufParityTests`); Q8_0 differs in one capital letter (German) and a few Japanese kana |
| handy-computer/parakeet-ultra-gguf | GGUF Q8_0 | **new**: the `vad.*` head is ignored; English and Spanish transcripts correct (no reference run) |
| handy-computer/parakeet-unified-en-0.6b-gguf | GGUF Q8_0 | **new**, partial: RNN-T head with biases and input scaling; transcripts match the reference text, no NeMo reference |
| handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf | GGUF | rejected with a reason: layer-norm convolution module, causal convolutions, chunked-limited attention (cache-aware streaming FastConformer); the Hugging Face checkpoint is supported since round 5 (section 13.3), the GGUF mapping is not written |
| Qwen/Qwen3-ASR-1.7B (+ transcribe.cpp GGUF) | HF, GGUF | **supported since 2026-11-16** (section 13.2): greedy ids identical to transformers |
| mistralai/Voxtral-Mini-4B-Realtime-2602 | HF | **supported since round 5** (section 13.3); the offline mistralai/Voxtral-Mini-3B-2507 since 2026-11-16 (section 13.2) |
| handy-computer/canary-1b-v2-gguf, canary-1b-flash-gguf, canary-180m-flash-gguf | transcribe.cpp GGUF | **supported since #943**: canary-1b-v2 F16 greedy ids identical to transformers (`CanaryGgufParityTests`), Q8_0 files' text identical to transcribe.cpp |
| handy-computer/cohere-transcribe-03-2026-gguf | GGUF | unsupported: the GGUF mapping of `cohere_asr` is not written (the Hugging Face checkpoint is supported since 2026-11-19, section 13.5) |
| Systran/faster-whisper-* | CTranslate2 | unsupported format (no importer) |
| Xenova/whisper-* | ONNX | graphs run through the ONNX runner (section 9), no speech-recognition task on ONNX graphs |
| coqui/XTTS-v2, ResembleAI/chatterbox, SWivid/F5-TTS | PyTorch / safetensors folders | **supported since 2026-11-16** (section 12) |
| hexgrad/Kokoro-82M | PyTorch folder | re-checked: synthesized sentence transcribed by Whisper small with one name misspelled ("Sharplugget") |
| VoxCPM2, Qwen3-TTS, CosyVoice 3, MeloTTS, SpeechT5, Indic Parler-TTS, KittenTTS | various | unsupported architectures at the time (metadata only, not downloaded); VoxCPM2 is supported since 2026-11-19 (section 12.3), Qwen3-TTS and CosyVoice 3 since earlier rounds (section 12) |

Fixes of the sweep: wav2vec2 CTC import and `Wav2Vec2CtcAdapter` (weight-normed grouped positional convolution folded at import, both
`weight_g`/`weight_v` and parametrization names; character CTC vocabularies become a Unigram tokenizer with `|` as the space); a `parakeet`
GGUF mapping (transcribe.cpp layout, the Slaney filter bank computed from the front-end parameters since the file stores none:
`IGgufArchitectureMapping.SyntheticAttachments`, `IgnoresTensor`); the Slaney mel filter bank moved from the Hugging Face importer to
`Sharplight.Audio.SlaneyMelFilterBank` in Core. Not run: Studio Transcribe page for the new formats, `.slm` of the new models.

### 13.2 Audio language models (2026-11-16)

Audio language models recognize speech with a language model: an audio tower turns the log-mel features into embedding rows, which replace
the audio placeholder tokens of a transcription prompt in the decoder's multimodal graph, the same path the image embeddings of
vision-language models take (`decode_multimodal`, rows with mask 1 take the embedding instead of the token embedding). They load as
speech-recognition models through `ISpeechRecognizer` (`AudioLanguageSpeechRecognizer`, chosen when the encoder component is an audio tower and
the decoder component carries an audio prompt), so the Transcribe page, the audio endpoints and `samples/Sharplight.Transcribe` use them unchanged.

- **Model**: canonical `decoder` with `decoder.audio.*` keys (`AudioTowerParameters`) and `audio.*` weights. Two towers: `chunked-conv2d`
  (Qwen3-ASR: 100-frame chunks through three strided 3×3 convolutions over mel bins × frames with GELU, laid out back to back in one time-major
  map with each chunk padded to 104 rows and row masks between the convolutions so a single `SequenceConv2d` per layer keeps the chunks
  independent; the flattened channels projected, the in-chunk sinusoid positions added, the valid rows gathered; pre-norm layers whose attention
  stays within 8-chunk windows (`Attention` with row spans); final LayerNorm; GELU projector) and `whisper` (Voxtral: Whisper's encoder over one
  30 s window, every four rows concatenated before the projector). `DecoderAdapter` adds the tower's `audio_encode` graph, the multimodal graph
  and the speech-recognition description (components `encoder`, `decoder`, `tokenizer`, `feature-extractor`; `AudioLanguageModelDescription`).
- **Prompt** (`AudioPromptSettings`, written by the importer and kept in the decoder component so packages carry it): a template with
  `{context}` (the request's `Prompt`), `{audio}` (one placeholder token per embedding row) and `{language}`; the language prefix
  (`language {language}<asr_text>` for Qwen3-ASR, `lang:{code}` for Voxtral) when the request names a language; the transcript marker
  (`<asr_text>`): without a language Qwen3-ASR writes `language English<asr_text>…`, the recognizer returns the text after the marker and the
  language before it (`SpeechLanguages`, ISO 639 codes to English names, in Core).
- **Host**: Whisper's log-mel front end (128 bins; 30 s of trailing silence as the reference pads to 30 s), recordings cut into 30 s windows,
  greedy decoding (or the request's sampling) until the end-of-turn token; one segment per window.
- **Importers**: `Qwen3AsrHfMapping` (both layouts of Qwen3-ASR: the original release with `thinker.*` tensors and `thinker_config`, which
  `HfConfig` now flattens, and transformers' `-hf` conversion), `Qwen3AsrGgufMapping` (transcribe.cpp's `qwen3_asr` GGUF files: `stt.qwen3_asr.*`
  keys, `enc.*` / `dec.*` tensors), `VoxtralHfMapping` (Voxtral; the tokenizer comes from `tekken.json`, translated to a byte-level BPE whose
  merges are recovered from the ranks, special tokens first, pre-tokenizer `tekken`).

| Check (fixtures from `tools/make_qwen3_asr_fixtures.py`, transformers 5.23, float32) | Result |
|---|---|
| Qwen3-ASR 1.7B, greedy ids vs transformers `generate`, language detected and English forced, jfk.wav and LibriSpeech 1272-128104-0004 | identical, CPU and Vulkan (8 of 8) |
| Qwen3-ASR 1.7B, projected audio embeddings | LibriSpeech within 2e-3 of the largest value; jfk max abs error 4.8e-4 of max 0.099 (CPU and Vulkan agree; the log-mel of jfk is within 6e-4 of transformers' near the recording's peak, LibriSpeech within 1.4e-4) |
| Qwen3-ASR 1.7B, `-hf` layout and transcribe.cpp F16 GGUF (jfk, Vulkan, language detected) | ids identical to transformers (the GGUF file types `<asr_text>` as a normal token; the mapping makes the added tokens user-defined) |
| Voxtral Mini 3B, greedy ids vs transformers (mistral-common transcription template), without a language and with English, jfk and LibriSpeech | identical, CPU and Vulkan (8 of 8) |
| Voxtral Mini 3B, projected audio embeddings (375 rows per 30 s window) | CPU within 2e-3 of the largest value; Vulkan within 1.2e-2 (bf16 weights) |

Tests: `Qwen3AsrParityTests` (features, embeddings, greedy ids, the `-hf` layout and the GGUF file), `VoxtralParityTests` (embeddings, greedy ids);
fixtures from `tools/make_qwen3_asr_fixtures.py` and `tools/make_voxtral_fixtures.py`. Not done: the Qwen3-ASR forced aligner (timestamps),
Qwen3-ASR 0.6B and Voxtral Small runs, long-form context across windows, a `.slm` round trip of these models.

### 13.3 Streaming speech models (round 5, 2026-11-18)

Two models of the hot list that are built for streaming, run here in transformers' offline mode (the whole recording as one input, which is what
the reference produces; the cache-aware chunked form computes the same values).

**Voxtral Mini 4B Realtime** (`voxtral_realtime`, `VoxtralRealtimeHfMapping`): decoder architecture with the new `causal` audio tower
(`CausalAudioTowerGraph`, `AudioTowerParameters.Causal`): two causally padded `Conv1d` layers (strides 1 and 2, GELU), 32 rotary RMS-norm
layers (SwiGLU, biases on q, v, o and the MLP's down projection, no key bias, head size 64 while the width is 1280) whose attention sees the
last 750 rows (row spans), the output RMS norm, four rows concatenated and a bias-free two-layer projector. The decoder is Mistral with
`audio.additive`: the multimodal graph adds the audio row of the step to the token embedding instead of replacing it. The model conditions its
layers on the transcription delay through adaptive RMS norms whose scale is a constant of the model (the sinusoid of the delay in tokens
through `linear2(gelu(linear1(.)))`), so the importer folds `1 + scale` into the post-attention norm weights and the decoder is an ordinary
Mistral graph. `CausalAudioSpeechRecognizer` pads the recording as mistral-common does (32 silent steps before, whole 80 ms steps, delay + 11
steps after; log-mel with the global peak `logPeak` 1.5), encodes it in one pass (one row per 80 ms step) and runs one decoder step per row:
the prompt is the start token and 38 pad tokens, every later step feeds the previous token. The output interleaves pad and word-marker tokens
with the words; the transcript is the decoded text. Recordings longer than the window (`window_frames` 6000, about 55 s of audio) are cut into
consecutive windows, one segment each, without carrying the encoder state across (the encoder is causal, so a stateful form is possible, not
done); the delay is fixed at the checkpoint's default (6 steps, 480 ms), and the importer ignores the `consolidated.safetensors` copy.

**Nemotron 3.5 ASR streaming 0.6B** (`nemotron3_5_asr`, `NemotronAsrHfMapping` onto `conformer_asr`): the Parakeet encoder with the streaming
changes as keys of `ConformerEncoder`: causal subsampling (padding of kernel - 1 before and stride - 1 after on both axes, `SequenceConv2d`
already pads asymmetrically), causal depthwise convolutions with a LayerNorm in the convolution module (`encoder.conv.norm` "layer"), and
chunk-limited attention: `RelativeAttention` got an optional sixth input of row spans (i32 [rows, 2]; CPU and Vulkan kernels), the host
(`SpeechEncoder`) fills it from the chunk of lookahead + 1 rows and 14 chunks of left context. NeMo's front end without per-channel
normalization (128 mel bins), the RNN-T prediction and joint networks, and the language prompt: the one-hot of the request's language (locale or
code, "auto" by default) goes through `prompt.linear_1` (split into the part over the encoder rows and the part over the one-hot) and
`prompt.linear_2` before the joint projection. Lookahead of 3 rows (the checkpoint's default; 0, 6 and 13 are trained too, not exposed yet).
Not done: NVIDIA's own q8_0 GGUF, the other lookaheads, feeding audio incrementally (windows are 30 s as for the other transducers).

| Check (jfk.wav 11 s, LibriSpeech 1272-128104-0004 29 s) | Result |
|---|---|
| Voxtral Realtime greedy ids vs transformers (`generate`, float32; 187 / 417 steps) | identical, CPU and Vulkan (4 of 4) |
| Voxtral Realtime projected audio embeddings | max abs error 1.8e-5 (CPU) and 1.2e-3 (Vulkan) of values up to 10.4 |
| Nemotron 3.5 encoder rows vs transformers | max abs error 2e-6 of 0.9, CPU and Vulkan |
| Nemotron 3.5 log-mel features | max abs error 1.3e-4 of values up to 16.6 |
| Nemotron 3.5 greedy RNN-T ids and text | identical, CPU and Vulkan (4 of 4) |

Tests: `VoxtralRealtimeParityTests`, `NemotronAsrParityTests`, and the two models in `SpeechPackageTests` (a `.slm` round trip transcribes like
the source); fixtures from `tools/make_voxtral_realtime_fixtures.py` and `tools/make_nemotron_fixtures.py`. CohereLabs/cohere-transcribe-03-2026 was
not reached in round 5 (the gate was not accepted yet); it is supported since 2026-11-19 (section 13.5).

### 13.4 VibeVoice-ASR (2026-11-18)

Microsoft's VibeVoice-ASR transcribes long recordings in one pass and says who speaks when: the acoustic and the semantic speech tokenizer of section 12.1 (the encoders only; the
acoustic decoder in the checkpoint is not imported) turn 24 kHz audio into 64- and 128-wide latents at 7.5 per second, the two connectors (linear, RMS norm, linear, summed) project them to the
width of a Qwen2 7B language model, and the rows replace the `<|box_start|>` placeholders of a chat prompt (`<|object_ref_start|>` ... `<|object_ref_end|>`, "This is a N seconds audio, please
transcribe it with these keys: Start time, End time, Speaker ID, Content"); the model writes `assistant` and a JSON array of `{"Start":..,"End":..,"Speaker":..,"Content":".."}` objects.

- **Model**: `VibeVoiceAsrAdapter` (canonical `vibevoice_asr`, `VibeVoiceAsrHfMapping`; config class `VibeVoiceForASRTraining` has `model_type` `vibevoice` like the synthesis model, so the importer
  reports `vibevoice_asr` for it): the language model through `DecoderAdapter` over embedding rows, the audio encoder graph `asr.encode` (64 frames per run with the convolutions'
  contexts carried from run to run, the whole of transformers' 60 s chunking with a padding cache, exactly; the recording is normalized to -25 dBFS first) as a component of its own.
  The acoustic latents are the encoder's mean: transformers adds the training-time sampling noise by default (`sample=True`), which makes transcripts vary between runs; the reference
  runs with `sample=False`.
- **Task client**: `VibeVoiceRecognizer` (`ISpeechRecognizer`, so also `ISpeechToTextClient` through `SharplightSpeechToTextClient`): greedy by default, segments as soon as each JSON object is
  complete (`TranscribeStreamingAsync`), `TranscriptionSegment.Speaker` (new: the model's speaker number as text) and, with the Microsoft.Extensions.AI client, the `speaker` additional property
  of each update; `SpeechRecognitionOptions.Prompt` is the "extra info" of the prompt. One pass covers as much audio as the session's context holds (the audio rows take at most 40 % of it: 7.5
  rows per second, so about 7 minutes at the default 8192 context; `TaskLoadOptions.ContextLength` raises it); a longer recording runs in windows whose speaker numbers are independent.
  Not done: voice activity pre-segmentation (`UseVoiceActivityDetection` is ignored), translation, word timestamps.
- **Verification** (transformers on CPU in float32 with the original checkpoint renamed to its layout, `tools/make_vibevoice_asr_reference.py`, greedy, `sample=False`): the prompt ids are identical;
  the audio rows 4.9e-6 (CPU) / 1.3e-3 (Vulkan) relative RMS on jfk.wav (83 rows) and 6.0e-6 / 2.2e-3 on a 17.2 s conversation of two speakers (129 rows; the reference run of the
  synthesis model of section 12.1 spoke it); the greedy tokens are identical (51 of 51 on jfk.wav, 142 of 142 on the conversation, CPU and Vulkan), teacher forced along them there are no
  argmax disagreements beyond a 0.05 margin and the worst top-logit delta is 4.2e-2 / 4.5e-2 (jfk.wav) and 1.5e-1 / 1.6e-1 (conversation; logits up to about 40, bf16 weights); jfk.wav
  is one segment of speaker 0 (0.0-11.0 s), the conversation four segments of speakers 0, 1, 0, 1 (0.0-5.41, 5.41-8.98, 8.98-11.86, 12.0-17.2 s) with the script's words; the model converted to a
  `.slm` package transcribes identically. End to end: a four-turn two-speaker script spoken by this repository's VibeVoice-1.5B synthesizer on Vulkan (11.9 s, no voice prompts) is
  transcribed with two speakers and a word error rate of 3.4 % ("I'm doing well" for "I am doing well").
- Layouts and catalog: both import to the same canonical model (`VibeVoiceLayoutTests`); the catalog's variant is `microsoft/VibeVoice-ASR-HF` (transformers' conversion with the Qwen2.5 tokenizer, 16 GB); the original `microsoft/VibeVoice-ASR` ships no tokenizer files (copy `tokenizer.json` and `tokenizer_config.json` next to it).

### 13.5 Cohere Transcribe (2026-11-19)

CohereLabs/cohere-transcribe-03-2026 (2 B parameters, bf16, Apache-2.0, gated with automatic approval) is NeMo's Canary design at a larger
scale: a 48-block FastConformer (width 1280, 8 heads of 160, relative-position attention, 8x depthwise-striding subsampling, batch norm) whose
output a linear layer projects to the 1024-wide pre-norm transformer decoder (8 layers, ReLU MLPs, a fixed sinusoidal position table, an
embedding LayerNorm, the head ending in a log-softmax). It transcribes 14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh),
cannot detect the language and has no timestamps or translation. transformers supports it natively (`CohereAsrForConditionalGeneration`,
transformers >= 5.4); the Hub repository also ships remote code, which is not needed.

- **Importer** (`CohereAsrHfMapping` → `encoder_decoder` with `encoder.type` "conformer"): the Hub checkpoint keeps NeMo's tensor names and
  configuration (`encoder`, `transf_decoder.config_dict`), which transformers renames when it loads; the mapping translates them to Parakeet's
  encoder names (`ParakeetHfMapping.TryMapEncoder`) and the decoder to the Canary layout. A checkpoint written by transformers' `save_pretrained`
  (the same names under `model.`, transformers' own `encoder_config` and decoder keys) imports the same way. The exported `preprocessor.featurizer.fb`
  / `window` tensors are skipped: transformers computes the slaney filter bank and the symmetric Hann window itself, as the importer does.
- **Core**: `encoder.hidden_size` (the conformer's width when it differs from the decoder's, read by `ConformerEncoder`) and the optional
  `encoder.projection.{weight,bias}` applied at the end of the encode graph (`EncoderDecoderAdapter`); no new ops.
- **Prompt**: the processor's template as `speech.prompt_template_ids`: "▁" (the decoder start token), `<|startofcontext|>`,
  `<|startoftranscript|>`, `<|emo:undefined|>`, source and target language, `<|pnc|>`, `<|noitn|>`, `<|notimestamp|>`, `<|nodiarize|>`. Requests
  without a language are English. Punctuation is always on (`<|nopnc|>` is not exposed: `SpeechRecognitionOptions` has no switch for it).
- **Long recordings** (new, generic: `SpeechKeys.ChunkSeconds`, `ChunkSearchSeconds`, `ChunkEnergyWindow`, `UnspacedLanguages`, implemented by
  `WaveformChunking` in `EncoderDecoderSpeechRecognizer`): as transformers' feature extractor does, a recording longer than 35 s is cut on the
  waveform, each cut at the start of the quietest 0.1 s (lowest RMS) in the last 5 s before the limit, and every chunk gets its own features
  (the per-channel normalization is per chunk) and is decoded on its own; chunk texts join with a space, Japanese and Chinese without one.
- **Front end**: NeMo's log-mel of Parakeet (pre-emphasis 0.97, 512-point FFT over a 400-sample symmetric window, 128 slaney mels, ln(x + 2^-24),
  per-channel normalization). transformers adds a deterministic dither (1e-5 Gaussian noise from torch's generator seeded with the length);
  Sharplight adds none. The reference fixtures are made with dither off; with the default dither and the model card's batched call the
  reference texts are the same on all 7 recordings.

Parity against transformers 5.23 (CPU, float32 upcast of the bf16 weights; `tests/Sharplight.Speech.Tests/tools/make_cohere_transcribe_fixtures.py`,
recordings from `make_cohere_transcribe_clips.py`):

| Check | Result |
|---|---|
| log-mel features (jfk.wav, LibriSpeech 1272-128104-0004) | max abs error 1.9e-4 of values up to 4.4, 6.3e-5 of 2.9 |
| projected encoder output, same clips | CPU 3.3e-6 / 4.6e-6 of max 3.6 / 4.5; Vulkan 7.2e-4 / 8.0e-4; CUDA 1.0e-3 / 8.3e-4 (bf16 weights, ≤ 2.7e-4 relative) |
| energy-based chunk boundaries (7 recordings) | identical sample positions |
| greedy ids and text: jfk.wav (11 s), LibriSpeech (29 s), Obama weekly address (45 s, 2 chunks), MLS German (60 s, 2 chunks), MLS French (49 s, 2 chunks), MLS Spanish (16 s), JSUT Japanese (55 s, 2 chunks, joined without a space) | identical on CPU, Vulkan and CUDA (21 of 21) |
| tiny random checkpoint in transformers' layout (`tools/make-tiny-cohere-asr.py`): features, encoder output, decoder logits after the prompt and 6 forced tokens | ≤ 2.8e-5 relative, CPU and Vulkan |
| `.slm` package (60 s German recording, 2 chunks) | tokens, text and segment times identical to the source |
| `/v1/audio/transcriptions` (jfk.wav, `verbose_json`) and Studio's Transcribe page | the reference text |

Against the MLS reference transcripts (lower case, no punctuation) the model writes German and Spanish in the same style; the French output
has punctuation and capitals. Tests: `CohereTranscribeParityTests` (encoder, chunks, greedy ids; the GPU cases run on CUDA with
`SHARPLIGHT_TEST_PROVIDER=cuda`), `CohereTranscribeTinyModelTests`, `SpeechPackageTests.CohereTranscribePackageChunksLikeItsSource`,
`Sharplight.Serving.Tests` `SpeechRecognitionRealTests`, Studio `SpeechRealModelTests` (kind detection and the Transcribe page). Not done: the
handy-computer GGUF conversion, the `<|nopnc|>` / `<|itn|>` prompt options, beam search parity, and the Arabic fine-tune
(`CohereLabs/cohere-transcribe-arabic-07-2026`: its gate is not approved for the machine's token, HTTP 403).

## 14. Vision models (task layer)

Vision models run through the task layer (kinds `image-classification`, `image-embedding`, `object-detection`, `depth-estimation`; see docs/api-overview.md "Tasks"). The host-side
preprocessing is the neutral `ImageProcessorConfig` stored with the model. Reference outputs come from `tools/vision-reference.py`
(transformers, CPU) on one sample image (`--size 640` for the fixed-canvas detectors); checkpoints live in `~/models/vision/<name>`.

| Model | Importer | Kind | Status | Parity vs transformers (relative rms, CPU / Vulkan) |
|---|---|---|---|---|
| ViT (`google/vit-base-patch16-224`) | HF `vit` | image-classification | supported, same top-1 | 1.2e-3 / 1.2e-3 (logits) |
| DINOv2 (`facebook/dinov2-small`, 518 px table resampled to the 224 px processor grid, LayerScale, registers) | HF `dinov2`, `dinov2_with_registers` | image-embedding | supported | 1.2e-3 / 1.2e-3 (CLS embedding) |
| CLIP (`openai/clip-vit-base-patch32`: image tower with projection, causal text tower pooled at the end-of-text token, CLIP byte-level BPE tokenizer) | HF `clip` | image-embedding (+ text) | supported: `EmbedImageAsync`, `EmbedTextAsync`, `ClassifyZeroShotAsync` | image 2.6e-3, text 1e-6, zero-shot logits 4.5e-4 (identical on both backends) |
| SigLIP (`google/siglip-base-patch16-224`: attention-pooling head, bidirectional text tower padded to 64 tokens, unigram tokenizer with SigLIP's lower-casing and punctuation removal, sigmoid scoring) | HF `siglip` | image-embedding (+ text) | supported, same API | image 2.2e-3, text 1e-6, zero-shot logits 6.3e-4 |
| DETR (`facebook/detr-resnet-50`: timm ResNet-50 with folded frozen batch norm, 6+6 layer transformer, 100 queries) | HF `detr` | object-detection | supported: same four detections, boxes within 2 px, scores within 0.02 | CPU = Vulkan (identical detections) |
| RT-DETR (`PekingU/rtdetr_r18vd`: ResNet-D backbone, hybrid encoder with AIFI and CSP-RepVGG FPN/PAN, top-k query selection with anchors, multi-scale deformable attention through `GridSample`, box refinement) | HF `rt_detr` | object-detection | supported: same five detections | CPU = Vulkan |
| Depth Anything V2 (`depth-anything/Depth-Anything-V2-Small-hf`: DINOv2 backbone with four tapped layers, DPT reassemble and feature-fusion neck, convolutional head; relative depth) | HF `depth_anything` | depth-estimation | supported: `IDepthEstimator.EstimateAsync` | depth map 1.5e-4 (CPU = Vulkan) |
| SAM 2 / SAM 2.1 (`facebook/sam2.1-hiera-tiny`: Hiera encoder with windowed attention, q-pooling and global blocks, FPN neck, Fourier prompt encoder, two-way mask decoder with high-resolution skips; image path only) | HF `sam2`, `sam2_video` | image-segmentation | supported: `IImageSegmenter` (`EncodeImageAsync` once, `SegmentAsync` per point / box prompt) | point, points with a negative one and box prompts: all three candidate masks IoU > 0.98 and predicted IoU within 0.02 of transformers, CPU and Vulkan |
| TrOCR (`microsoft/trocr-base-printed`: ViT encoder, post-norm decoder via `encoder_decoder` with `encoder.input` "image") | HF `vision-encoder-decoder` | ocr | supported (`ITextRecognizer.RecognizeAsync`, greedy) | text exactly transformers' ("SHARPLIGHT READS PRINTED TEXT FROM IMAGES."), CPU and Vulkan |
| Real-ESRGAN x4plus (RRDBNet, official `.pth` through the restricted unpickler) | `SuperResolutionImporter` | image-upscaling | supported (`IImageUpscaler.UpscaleAsync`, tiles blended) | whole image > 40 dB PSNR from the reference implementation, tiled run > 40 dB (Vulkan) |
| SwinIR classical and real-world x4 (`001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth`: Swin blocks with relative position bias and shifted windows, sub-pixel convolutions; `nearest+conv` upsampler for the real-world models) | `SuperResolutionImporter` (also reads the RRDBNet files) | image-upscaling | supported (`IImageUpscaler.UpscaleAsync`; sizes are multiples of the window of 8, the client pads edges by repetition where the reference reflects) | whole image 92.9 dB (Vulkan) / 91.6 dB (CPU) PSNR from the authors' network, tiled 61.6 dB; the real-world variant is built but not verified |
| timm ResNet (`timm/resnet18.a1_in1k`, `resnet34`, `resnet50`, `wide_resnet50_2.racm_in1k`: 7x7 stem, basic or bottleneck blocks, batch norm folded) | HF folder with a timm `config.json` (`timm_resnet`) | image-classification | supported (no label names in the repositories: indices only) | logits within 2e-3 relative rms of timm, same top-1 (CPU and Vulkan) |
| Table Transformer (`microsoft/table-transformer-detection`: DETR with a ResNet-18 backbone, pre-norm layers, final norms) | HF `table-transformer` | object-detection | supported | same detection as transformers on a synthetic table, CPU = Vulkan |
| SegFormer (`nvidia/segformer-b0-finetuned-ade-512-512`, b5 ADE 640: mix-transformer encoder with spatial-reduction attention and depthwise Mix-FFN, all-MLP decoder with the batch norm folded into the fusion convolution) | HF `segformer` | image-segmentation-semantic | supported: `ISemanticSegmenter.SegmentAsync` (label map at the input size, class names, per-class masks, optional logits; a single-channel model returns an alpha matte) | b0: logits 5.1e-4, label map 99.81 % identical; b5: logits 1.5e-6 (CPU) / 5.3e-7 (Vulkan), label map 99.998 % / 100 % |
| BiRefNet / RMBG-2.0 (`ZhengPeng7/BiRefNet`, `briaai/RMBG-2.0`: Swin encoder on the image and its half-size copy, deformable-ASPP decoder with the image's own patches injected per scale, gradient attention; batch norms folded) | HF remote-code class `BiRefNet` (`birefnet`) | image-segmentation-semantic (single-channel matte, alpha in `SemanticSegmentation.Alpha`) | supported: Studio's Semantic mode exports the alpha cut-out | matte logits 1.9e-6 (BiRefNet) / 2.3e-6 (RMBG-2.0) relative rms, CPU and Vulkan |
| Florence-2 base (`florence-community/Florence-2-base`: DaViT tower with window and channel attention, 2-D position and temporal embeddings in the projector, image rows merged into the BART encoder input) | HF `florence2` (`encoder_decoder` with `encoder.input` "image_text") | ocr (`ITextRecognizer.RecognizeAsync` with `TextRecognitionOptions.Task` / `Input`; boxes from `<loc_N>` tokens in `Regions`) | supported: `<OCR>`, `<CAPTION>`, `<DETAILED_CAPTION>`, `<OD>` and the other prompt tasks as text | image features 6.3e-4, encoder 1.1e-3; greedy text and boxes identical to transformers (num_beams=1) |
| Ultralytics YOLOv8 / YOLO11 / YOLOv10 detection and instance segmentation (`yolov8n`, `yolov8n-seg`, `yolov10n` ONNX exports: the exported graph runs as the detect graph; letterbox preprocessing, score threshold, class-aware NMS (IoU 0.7 by default) and instance masks from the prototypes in the task layer) | `UltralyticsImporter` (`Sharplight.Import.Ultralytics`, recognizes the export by its initializer names, class names from the `names` metadata, COCO names for 80-class exports without it) | object-detection (`DetectedObject.Mask` for segmentation models) | supported: `IObjectDetector.DetectAsync`; the `.pt` checkpoints pickle Ultralytics classes and are not read (export with `yolo export format=onnx`); Ultralytics weights are AGPL-3.0 licensed (enterprise license available), check the license of a checkpoint before shipping it | same detections as onnxruntime plus Ultralytics' decoding (classes, scores within 0.01, boxes within 2 px), masks IoU 0.994-1.000, CPU = Vulkan, also from an `.slm` package |
| YOLOS (`hustvl/yolos-tiny`, `yolos-small`: ViT over class, patch and 100 detection tokens, DETR heads; the small/base models add per-layer mid position tables) | HF `yolos` (`YolosHfMapping`, `YolosAdapter`) | object-detection | supported on the fixed 640 px canvas (position tables resampled bicubically at import) | same detections as transformers (boxes within 2 px, scores within 0.02), CPU = Vulkan |
| HF ResNet (`microsoft/resnet-50`, `resnet-18`: embedder, basic or bottleneck stages, ImageNet label names) | HF `resnet` (`ResNetHfMapping`, same canonical `resnet` adapter as timm) | image-classification | supported | logits within 2e-3 of transformers, same top-1 (CPU and Vulkan) |
| ConvNeXt V1 (`timm/convnext_tiny.fb_in1k`, `facebook/convnext-tiny-224`: 4x4 stem, 7x7 depthwise blocks with layer scale, layer-norm downsamplers) | HF `convnext` and timm `convnext_*` (`ConvNextHfMapping`, `ConvNextClassifierAdapter`; atto to xlarge by name) | image-classification | supported (only tiny was run; other sizes share the code) | logits within 2e-3 of timm / transformers, same top-1 (CPU and Vulkan) |
| MobileNetV3 (`timm/mobilenetv3_small_100.lamb_in1k`, `mobilenetv3_large_100.ra_in1k`: hard-swish, squeeze-excite with hard-sigmoid gates, depthwise 3x3 / 5x5 blocks, head convolution after the pooling; batch norms folded) | timm folder (`timm_mbconv`, `MbConvHfMapping`; canonical `mbconvnet`, `MbConvClassifierAdapter`; the 050 / 075 widths map the same way, not run) | image-classification | supported (no label names in the repositories) | logits 7.5e-5 (small) / 1.0e-4 (large) of timm, same top-1 (CPU and Vulkan; both also from an `.slm`) |
| EfficientNet B0 and EfficientNetV2-S (`timm/efficientnet_b0.ra_in1k`, `timm/tf_efficientnetv2_s.in21k_ft_in1k`: MBConv, fused-MBConv (edge residual) and plain 3x3 blocks, SiLU, squeeze-excite, TensorFlow "same" padding computed for the fixed 300 px input of the `tf_` models) | same mapping (b1 to b4 map by the same code, not run) | image-classification | supported | logits 8.3e-5 (B0) / 1.4e-4 (V2-S) of timm, same top-1 (CPU and Vulkan) |
| DINOv3 ViT (`facebook/dinov3-vits16-pretrain-lvd1689m`, `vitb16`: 2-D rotary positions on the patch rows (patch centers in [-1, 1], tables built into the graph), class token and 4 registers, LayerScale, optional gated MLP) | HF `dinov3_vit` (`VitHfMapping`, canonical `vit` with `vit.rope_theta`; gated repositories: accept the terms, `HF_TOKEN`) | image-embedding | supported (CLS embedding after the final norm; the larger variants (`vitl16`, `vith16plus`, `vit7b`) map the same way, not run) | CLS embedding 1.9e-6 (S) / 2.9e-6 (B) on a 224 px input (CPU), 1.4e-6 / 1.5e-6 (Vulkan); on a 640x480 photo 6.9e-3 / 8.6e-3 because the processor resizes in float where the host resize rounds to 8 bits per pass (a 1 / 255 pixel step moves this model's embedding that much; the same effect measured with PIL gives 6.8e-3) |
| Depth Anything 3 (`depth-anything/DA3-SMALL`, `DA3-LARGE`; `DA3-BASE` maps the same way, not run: DINOv2 backbone whose layers from `alt_start` alternate local and global attention with 2-D rotary positions, per-head query / key layer norms and a camera token in place of the class token; four tapped layers with local and final features concatenated; DualDPT head, depth branch only) | `Da3HfMapping` (`Sharplight.Import.HuggingFace`: the authors' `config.json` with a `config` object and no `model_type`; the 37 x 37 position table is resampled to the 504 px canvas as DINOv2 does), canonical `da3_depth` (`Da3DepthAdapter`) | depth-estimation | supported: `IDepthEstimator.EstimateAsync` on a fixed 504 px square canvas; single image (the camera encoder / decoder and the ray branch are not read); the metric and monocular variants (`DA3METRIC-LARGE`, `DA3MONO-LARGE`: plain DPT head with a sky branch) are not supported; LARGE is CC-BY-NC-4.0 | depth map 3.1e-5 (small) / 1.8e-5 (large) of the authors' network (`tools/da3-reference.py`), CPU = Vulkan, also from an `.slm` |
| GLM-OCR (`zai-org/GLM-OCR`: CogViT-style tower of 24 blocks with per-head query / key RMS norms, axial rotary positions, 2x2 merge convolution and the GLM-4V projector; GLM decoder with M-RoPE) | HF `glm_ocr` through `Glm4vHfMapping` (the multi-token-prediction layer `layers.16` becomes the NextN draft head; `eos_token_id` lists `<|endoftext|>` and `<|user|>`, the second ends the turn) | image-to-text through the chat / generator path, and `ITextRecognizer.RecognizeAsync` (round 11: `LanguageModelTextRecognizerClient`, tasks `text`, `formula`, `table` = the prompts "Text Recognition:", "Formula Recognition:", "Table Recognition:", from the canonical `recognition.tasks`; greedy, page-level text) | supported, with multi-token prediction on the serving engine (see below) | greedy text of a three-line document image identical to transformers (`tools/glm-ocr-reference.py`), and the formula and table tasks identical too (`GlmOcrTests`), CPU and Vulkan, also from an `.slm` |
| GOT-OCR 2.0 (`stepfun-ai/GOT-OCR-2.0-hf`: SAM ViT-B / ViTDet tower of 12 blocks (14x14 windows, global attention in blocks 2 / 5 / 8 / 11, decomposed relative positions) with its convolution neck, two stride-2 convolutions and a linear projector to 256 rows; Qwen2 decoder of 24 layers, width 1024) | HF `got_ocr2` through `GotOcr2HfMapping` (the tower is the DeepSeek-OCR SAM stage of `SamTowerGraph` with second stage `linear`: no CLIP / query encoder, no newline or separator rows; the image is stretched to the 1024 px square, `sam.global_view` `stretch`, never tiled: `crop_to_patches`, multi-page and the box / color prompts are not modelled; the checkpoint ships no chat template, so the importer writes GotOcr2Processor's prompt as one, and `<|im_end|>` ends the turn) | image-to-text through the chat / generator path and `ITextRecognizer.RecognizeAsync` (`LanguageModelTextRecognizerClient`, tasks `text` = the query " OCR: " and `format` = " OCR with format: " (markdown / LaTeX), from `recognition.tasks`; greedy, page-level text) | supported (CPU verified; GPU checks are a follow-up); Studio's Vision page runs it in OCR mode through the chat engine, both tasks identical to transformers (#803, `VisionRealModelTests`) | prompt ids equal to GotOcr2Processor's, the 256 projected image rows within 5e-6 relative RMS of transformers (float32 on the bf16 weights), and the greedy plain-OCR and format text of a synthetic five-line page identical to transformers, token for token, also from an `.slm` (`tools/got-ocr2-reference.py`, `GotOcr2Tests`) |
| RF-DETR (`Roboflow/rf-detr-large`: DINOv2 backbone with 2x2 windows (a class token per window, window and global layers), C2f projector over four layers, two-stage top-k query selection, 4 decoder layers with single-level deformable cross-attention and one box refinement; first of 13 query groups) | HF `rf_detr` (`RfDetrHfMapping`: the repository keeps the authors' tensor names and a fused `in_proj`), canonical `rf_detr` (`RfDetrAdapter`) | object-detection | supported on the fixed 704 px canvas; the instance-segmentation models and several feature levels are not supported | same five detections as transformers, boxes within 0.28 px, scores within 3.3e-3, CPU = Vulkan, also from an `.slm` |
| PP-DocLayoutV3 (`PaddlePaddle/PP-DocLayoutV3_safetensors`: HGNetV2-L backbone (stem with 2x2 convolutions and a max-pooled branch, light blocks with depthwise 5x5 in stages 3 and 4), RT-DETR hybrid encoder (AIFI on the last level, CSP-RepVGG FPN/PAN) plus a mask-feature pyramid merged with the stride-4 backbone features (32 prototypes), top-300 query selection whose initial boxes are the enclosing boxes of the thresholded query masks, 6 decoder layers with box heads shared across layers, a global-pointer reading-order head on the last layer's queries, per-query mask embeddings) | HF `pp_doclayout_v3` (`PpDocLayoutHfMapping`, `PpDocLayoutAdapter`, `HgNetV2Backbone`; the adapter reuses the RT-DETR builder blocks) | object-detection (`IObjectDetector`: `DetectedObject.ReadingOrder`, `DetectedObject.Mask`; objects returned in reading order; `ObjectDetectionOptions.IncludeMasks`) | supported on the fixed 800 px canvas | same ten detections in the same reading order as transformers on a synthetic page (`tools/layout-reference.py`, `LayoutDetectorTests`), boxes within 1 px, scores within 0.02, masks present; CPU, Vulkan, `.slm` |
| DPT-Large (`Intel/dpt-large`: ViT-L/16 at 384 px, layers 6 / 12 / 18 / 24 tapped without the final norm, the class token joined to every patch row through the `project` readout (linear + GELU), DPT reassemble and fusion neck, convolutional head) | HF `dpt` (`DptHfMapping`: the ViT through `VitHfMapping`), canonical `dpt_depth` (`DepthEstimationAdapter` with `tap_norm` false and `neck.readout` `project`) | depth-estimation | supported (relative inverse depth on the fixed 384 px canvas); not supported: the `add` readout, the segmentation head | depth map 4.0e-4 of transformers on a 640x480 photo, CPU = CUDA |
| Mask2Former (`facebook/mask2former-swin-tiny-ade-semantic`, `-swin-large-ade-semantic`: Swin backbone (always partitioned and shifted, as transformers' `SwinBackbone`), pixel decoder with a 6-layer multi-scale deformable-attention encoder (`GridSample`) and one FPN level, 9 masked-attention decoder layers over 100 queries, mask head after every layer) | HF `mask2former` (`Mask2FormerHfMapping`; the cross-attention's `in_proj` split into q / k / v rows; `pytorch_model.bin` for the tiny model), canonical `mask2former` (`Mask2FormerAdapter`, `SwinBackbone`) | image-segmentation-semantic | supported: `ISemanticSegmenter.SegmentAsync`; the graph's scores are transformers' `post_process_semantic_segmentation` before its resize (last mask logits at 384 px, sigmoid, weighted by the class probabilities without the null class). Instance and panoptic outputs (#723, `facebook/mask2former-swin-*-coco-instance`, `-coco-panoptic`, `-cityscapes-*`): graph `segment_queries` (class logits [Q, K + 1], mask logits [Q, 96, 96]) and `IUniversalSegmenter` (`SegmentInstancesAsync`, also `IObjectDetector.DetectAsync`: transformers' `post_process_instance_segmentation`, objects with masks and the box around each mask; `SegmentPanopticAsync`: `post_process_panoptic_segmentation` with its overlap rule and `label_ids_to_fuse` = `FuseClasses`, segment map + segments), post-processed on the host (`Mask2FormerPostProcessing`). A checkpoint does not record which task it was trained for (cityscapes semantic and panoptic configs are identical), so every model offers all three. ResNet backbones (#790; transformers' `ResNetBackbone` as `backbone_config`, basic or bottleneck blocks, `downsample_in_bottleneck`; batch norms folded into the convolutions, Core `ResNetBackbone`): no such checkpoint is published (facebook released only Swin ones), so they are checked on random checkpoints from `tools/make-tiny-mask2former-resnet.py`. DiNAT backbones and OneFormer are not supported (#971, #970) | on a 384 px image: scores 7.1e-6 / 7.2e-7 (tiny, CPU / CUDA), 2.3e-5 / 2.0e-6 (large), label maps identical, also from an `.slm`; tiny coco-instance / coco-panoptic on the CPU: class logits 5e-7, mask logits 1e-6 relative, instances (labels, scores, mask areas) and panoptic segments (plain and fused) identical, segment maps 100 % equal (`UniversalSegmenterTests`); tiny ResNet checkpoints (bottleneck, basic): class logits 6e-7, mask logits 2e-6, scores 1e-6 relative, labels and instances identical, segment maps ≥ 99.999 % (also from an `.slm`); on a 640x480 photo the host's 8-bit resize moves the scores by 0.6 % / 3 % (transformers itself moves 2.6 % / 8 % under noise of that size), labels 99.7 % / 99.9 % |
| PaddleOCR PP-OCRv5 (#725: `PaddlePaddle/PP-OCRv5_mobile_det_safetensors` + `PP-OCRv5_mobile_rec_safetensors`, `PP-OCRv5_server_rec_safetensors`; #804: `PP-OCRv5_server_det_safetensors`: DB text detector on PP-LCNetV3 (re-parameterizable layers folded into one convolution each at import) with the RSE-FPN neck and a transposed-convolution head (mobile), or on HGNetV2-L with the LKPAN neck (9 x 9 projections, top-down and bottom-up paths, an intraclass block per level whose square / vertical / horizontal kernels of each ratio are summed into one convolution at import) and the PFHead (DB head plus local refinement of its map from the upsampled stride-2 features, averaged) (server); SVTR recognizer on PP-LCNetV3 (mobile) or HGNetV2 with per-axis strides (server), CTC head over 18383 characters) | HF `pp_ocrv5_mobile_det` / `pp_ocrv5_server_det` → `pp_ocr_det` (`PpOcrDetHfMapping`; metadata `pp_ocr_det.backbone` `pp_lcnet_v3` or `hgnet_v2` with `neck` `lkpan`; the stem's input channels reversed, since transformers' processor feeds BGR), `pp_ocrv5_mobile_rec` / `pp_ocrv5_server_rec` → `pp_ocr_rec` (`PpOcrRecHfMapping`); a detector needs its recognizer as auxiliary `text-recognizer` (found beside it: the folder name with `_rec` for `_det`), `PpOcrPairAdapter` merges both into one source; `PpOcrAdapter` | ocr (`ITextRecognizer`: `PaddleOcrRecognizerClient`; with a detector `Regions` are the lines in reading order with boxes and `TextRegion.Confidence`; a recognizer alone reads one line) | supported: detector graphs per input size (PaddleOCR's side limits: short side ≥ 64, long side ≤ 4000, multiples of 32; adapter dimensions `det_height` / `det_width`), host DB post-processing (`TextDetectionPostProcessing`: components, min-area rectangles, transformers' unclip, box scores) and quad crops (perspective warp, bicubic), recognizer graphs per width bucket (`rec_width`: 320, then multiples of 160; transformers pads one line to 320 and keeps longer ones at their own width, so lines between buckets see up to 159 px more padding). Text-line orientation (#806): a PP-LCNet classifier given as auxiliary `text-line-orientation` (found beside the detector as a sibling `*textline_ori*` folder, as PaddleOCR's pipeline uses one by default) is merged into the page model (component `text-line-orientation`, graph `classify_orientation` at 80 x 160); every crop it scores as `180_degree` is turned before it is read. PP-OCRv6 recognizers (#859: `PP-OCRv6_{tiny,small,medium}_rec_safetensors`, HF `pp_ocrv6_tiny_rec` / `pp_ocrv6_small_rec` → `pp_ocr_rec` with `backbone` `pp_lcnet_v4`, `PpLcNetV4Backbone`: HGNetV2's stem (`large`) or conv-GELU-conv (`small`), blocks of a depthwise token convolution, optional SE and a GELU channel MLP with residual; `head` `svtr_v6` (1 x 1 residual and main branches, depthwise 1 x 7 added to the main one, SVTR blocks, no conv.3 / conv.4) or `conv` (tiny: depthwise 1 x 5 and 1 x 1 convolutions with hard-swish, fc1, fc2; the graph returns logits, transformers' softmax is the client's); their processor resizes without antialiasing (`ImageResampleFilter.BilinearNoAntialias`) and feeds BGR, so the importer reverses the stem's input channels), alone or as a PP-OCRv5 detector's `text-recognizer` auxiliary. Not supported: PP-OCRv6 detectors (#860, #861) | on transformers' references (`tools/paddleocr-reference.py`, `PaddleOcrTests`): recognizer CTC ids equal, best-class probabilities within 5e-5 (mobile and server, CPU); detector probability map within 2e-4 (mobile) / 5e-5 (server), boxes within 1 px, page texts identical to the model card's pipeline for both pairs, also from a `.slm` (CPU; GPUs not run yet). PP-OCRv6 recognizers (#859): CTC ids equal, probabilities within 1e-5 (tiny / small / medium, CPU), page texts with the v5 mobile detector identical (tiny: one space of "Invoice No. 2026" is a 0.63 / 0.37 near tie in transformers itself and flips with a 1 px different crop; that case compares without spaces), tiny and small also from a `.slm` |
| PaddlePaddle PP-LCNet classifiers (#806: `PaddlePaddle/PP-LCNet_x1_0_textline_ori_safetensors`, `PP-LCNet_x0_25_textline_ori_safetensors`: plain PP-LCNet, hard-swish, a 1 x 1 expansion to 1280 features and a linear head) | HF `pp_lcnet` → `pp_lcnet_cls` (`PpLcNetHfMapping`: batch norms folded, Paddle's inference dropout scale folded into the head, the stem's input channels reversed for transformers' BGR planes); `PpLcNetClassifierAdapter` (backbone through `PpLcNetV3Backbone` with an activated stem) | image-classification (`IImageClassifier`; single-pixel patches so the 80 x 160 input can be oblong), or the `text-line-orientation` component of a PP-OCR page model | supported: the processor's exact resize (`size`) or short-side resize + center crop (`resize_short` + `crop_size`, the other `pp_lcnet` classifiers; not verified) | on transformers' references (`tools/paddleocr-textline-ori-reference.py`, `PaddleOcrTests`): labels equal, logits within 7e-6 of the largest on upright and upside-down lines (CPU); the PP-OCRv5 mobile pair reads the synthetic page turned upside down with the upright page's texts |
| DPT-Hybrid (`Intel/dpt-hybrid-midas`: a BiT ResNet-50-style stem (three bottleneck stages 3 / 4 / 9, weight-standardized convolutions, group norm 32, TF "SAME" padding) whose stages 1 / 2 are the first two neck inputs without reassemble and whose stage 3 map (1024 x 24 x 24) enters a ViT-B/16 through a 1x1 projection; ViT layers 9 / 12 tapped) | HF `dpt` with `is_hybrid` (`DptHfMapping`: BiT weights under `stem.`, standardized at import), canonical `dpt_depth` with `stem` "bit" (`DepthEstimationAdapter`: the graph reads the whole 384 px image as one "patch") | depth-estimation | supported (relative inverse depth, fixed 384 px canvas); the release has only `pytorch_model.bin` on main, the catalog pins the Hub conversion bot's safetensors (refs/pr/8) | depth map 5.4e-4 of transformers (640x480 photo), CPU (#724) |
| DPT on BEiT (`Intel/dpt-beit-large-384`; `-512` and `-base-384` map the same, not run: BEiT-L/16 with a relative position bias table per layer, LayerScale, no absolute positions, no key bias; layers 6 / 12 / 18 / 24 tapped without a norm) | HF `dpt` with a `beit` `backbone_config` (`DptHfMapping`: BEiT read as a ViT by `VitHfMapping`, `lambda_1/2` → `layer_scale_1/2`, tables → `attention.relative_bias_table`), canonical `dpt_depth` | depth-estimation | supported (relative inverse depth, fixed canvas of the processor; the table must fit that grid: no resampling); not supported: a shared relative bias, BEiT's FPN | depth map 3.9e-4 of transformers, CPU (#724) |
| DPT on DINOv2 (`facebook/dpt-dinov2-small-nyu`, `-small-kitti`; the base / large / giant heads map the same, not run (giant: SwiGLU, rejected): DINOv2 layers 3 / 6 / 9 / 12 tapped without the final norm (`apply_layernorm` false), bias-free fusion convolutions, the 3x3 head projection (`add_projection`)) | HF `dpt` with a `dinov2` `backbone_config`, canonical `dpt_depth` (`head.proj`, optional fusion biases, `neck.fusion_doubling`: every fusion stage doubles, the next map is resized to it, as in transformers; this differs from Depth Anything on odd grids) | depth-estimation | supported: metric depth (NYUv2 indoor / KITTI outdoor) on a fixed 518 px square; transformers runs these heads on the unresized image padded to a multiple of 14, so results on non-square photos differ from it by the resize | depth map 6.5e-5 (NYU) / 1.0e-4 (KITTI) of transformers on the same 518 px square, CPU (#724) |
| DPT on Swin-v2 (MiDaS 3.1: `Intel/dpt-swinv2-tiny-256`, `-base-384`, `-large-384`: a hierarchical Swin-v2 backbone (4 x 4 patches, four stages of window attention with scaled cosine attention, a learned per-head logit scale clamped at ln 100, a continuous position bias MLP over log-spaced relative coordinates (16 · sigmoid), post-norm residuals, patch merging that reduces before its norm; windows 16 / 24, `pretrained_window_sizes` 12 / 12 / 12 / 6 for base and large); the four stage maps (before patch merging, no extra norm) go straight into `neck.convs`: transformers' DPTNeck has no reassemble stage for Swin-v2) | HF `dpt` with a `swinv2` `backbone_config` (`DptHfMapping`), canonical `dpt_depth` with `backbone.type` "swinv2" (`DepthEstimationAdapter` → `Swinv2Backbone`; the graph reads the whole image as one "patch") | depth-estimation | supported (relative inverse depth on the fixed 256 / 384 px canvas of the processor, `ensure_multiple_of` 1, `keep_aspect_ratio` false); the processor size must equal the backbone's `image_size`, since Swin-v2 clamps its windows by the configured grid (stages whose grid is not larger than the window use the grid as window and do not shift); not supported: absolute position embeddings | depth map 2.4e-4 (tiny) / 4.5e-4 (base) / 1.5e-4 (large) of transformers on a 640x480 photo, CPU (#793); Metal and Vulkan (MoltenVK) on the Apple M6 give the same three values (#850) |
| DPT with batch norm in the fusion units (`use_batch_norm_in_fusion_residual`) | `DptHfMapping` folds each norm into the convolution before it | depth-estimation | supported; no released depth checkpoint uses it, checked on a tiny random model (`tools/make-tiny-dpt-batchnorm.py`) | depth map 1e-6 of transformers, CPU (#724) |

### Vision popularity sweep (2026-11-16)

Models taken from the Hub's download ranking per task (image-classification, zero-shot-image-classification, image-feature-extraction, object-detection,
image-segmentation, depth-estimation, image-to-text, image-to-image), distinct architectures first, run through the task layer on CPU and Vulkan against
transformers / timm / the authors' network (tests: `ImageEncoderTests`, `ObjectDetectorTests`, `TextRecognizerTests`, `ImageUpscalerTests` in `tests/Sharplight.Vision.Tests`, references
from `tools/vision-reference.py`, `tools/timm-reference.py`, `tools/ocr-reference.py`, `tools/swinir-reference.py`). Checkpoints in `~/models/vision-sweep/<name>`.

| Model | Task | Result (relative rms of the compared outputs unless stated; CPU = Vulkan) |
|---|---|---|
| SwinIR classical x4 | upscaling | 92.9 dB (Vulkan) / 91.6 dB (CPU) PSNR whole image, 61.6 dB tiled |
| Falconsai/nsfw_image_detection (ViT) | classification | logits < 2e-3, same top-1 |
| timm resnet18 / resnet34 / resnet50 (a1_in1k), wide_resnet50_2 (racm_in1k) | classification | logits < 2e-3, same top-1 |
| openai/clip-vit-base-patch16 (`pytorch_model.bin` only), clip-vit-large-patch14 | embedding, zero-shot | image 2.1e-3 / 2.4e-3, text 1e-6, zero-shot logits 4.6e-4 / 3.3e-4 |
| laion/CLIP-ViT-B-32-laion2B-s34B-b79K (GELU CLIP) | embedding, zero-shot | image 2.7e-3, zero-shot logits 5.0e-4 |
| google/siglip2-base-patch16-224, google/siglip-so400m-patch14-384 | embedding, zero-shot | image 1.3e-3 / 1.6e-3, zero-shot logits 1.5e-4 / 1.8e-4 |
| facebook/dinov2-base, dinov2-with-registers-base, dino-vitb16 (`.bin` only), google/vit-base-patch16-224-in21k | embedding | CLS embedding < 2e-3 |
| PekingU/rtdetr_r50vd, rtdetr_r101vd_coco_o365, rtdetr_v2_r18vd | detection | same detections (R101: 2 cats, sofa, 2 remotes), boxes within 2 px, scores within 0.02 |
| microsoft/table-transformer-detection | detection | same detection as transformers |
| Depth-Anything-V2-Base-hf, Depth-Anything-V2-Large-hf, LiheYoung/depth-anything-base-hf (V1) | depth | depth map 7.4e-5 / 9.8e-5 / 1.2e-4 |
| microsoft/trocr-base-handwritten | OCR | text exactly transformers' |

The Studio Vision page loads and runs SwinIR (upscale), timm ResNet-50 (classify) and RT-DETR R50 (detect) headlessly on the real engine runtime (`VisionRealModelTests`); the library recognizes timm folders by their `architecture` / `pretrained_cfg`.

Fixes of the sweep (each with a regression test or a model in the suites above):

- **SwinIR** is a new adapter (`SwinIrAdapter`, canonical `swinir`: window attention with rebuilt relative position indices and shift masks as constants, window partition and cyclic shift as one row gather,
  sub-pixel or nearest + convolution upsamplers); `SuperResolutionImporter` reads the official `.pth` files (the int64 index and mask buffers are skipped and rebuilt).
- **Vulkan `Gather`** moved rows of 8 values only; activations with other widths (SwinIR's 180 channels) now gather one value per thread (quantized tables keep the 8-value requirement).
- **timm ResNet**: new `resnet` adapter (`ResNetClassifierAdapter`) and `TimmResNetHfMapping` for timm's `config.json` (no `model_type`; `HfConfig.ModelType` reports `timm_resnet`); the processor comes from `pretrained_cfg`
  (shortest edge `floor(size / crop_pct)`, center crop). torchvision's `CenterCrop` rounds its offsets to the nearest integer (ties to even) where Hugging Face's processors truncate, which moved the logits of the `crop_pct` 0.95
  models by 2.5-4 %: `ImageProcessorConfig.CropOffsetNearest` selects it (set for timm models).
- **RT-DETR**: ResNet-50 / 101 backbones (bottleneck blocks; the backbone configurations omit the depths), an encoder width apart from `d_model` (R101: 384 against 256), and the v2 checkpoints (`rt_detr_v2`:
  the `n_points_scale` constants are the same 1 / n per point as v1's; per-level point counts, other offset scales and the discrete sampling method are rejected by `Validate`).
- **Table Transformer**: `DetrAdapter` has a pre-norm form (`detr.pre_norm`) with the encoder's final norm.
- **DINOv2 with registers** resamples its position table with `antialias=True` (`interpolate_antialias`), plain DINOv2 without.
- **SigLIP 2** pads its prompts with the tokenizer's `<pad>` (0) where the text configuration only has the default 1 (the text embeddings were 0.46 off).
- **SigLIP so400m** (384 px, 14 px patches = a 27 x 27 grid and 6 dropped pixels): `ProcessedImage.Patchify` drops the remainder like the patch convolution.
- **laion repositories** hold the checkpoint twice (`model.safetensors` and `open_clip_model.safetensors`); the open_clip export is no longer read as a shard.

Not covered, with what is missing:

- **Florence-2** (round 6): done for the tasks that return text or boxes (`DaViTGraph`, `encoder.input` "image_text", prompts and generation settings stored with the model, `LocationTextParser`). Missing: beam search (the
  checkpoint's default is 3 beams; the client is greedy with the no-repeat n-gram rule), the polygon / segmentation tasks (`<REFERRING_EXPRESSION_SEGMENTATION>`, `<REGION_TO_SEGMENTATION>`) and region inputs given as `<loc_N>` tokens are passed through as text only.
- **GLM-OCR multi-token prediction** (done 2026-11-19 with the multimodal serving path, kv-cache.md section 2.7): the checkpoint's `layers.16` (eh_proj, enorm, hnorm, shared norm) is the NextN draft head, compiled from `mtp_draft_multimodal` so that rows before an image row see its embedding, with the target's M-RoPE positions. On the serving engine with an image prompt the output is token-identical to the single-session path, 96 % of the drafts are accepted and decoding is 1.84x faster on Vulkan, 1.70x on the CPU (one stream; `BatchedMultimodalTests`, benchmarks.md section 52). The single-session `Generator` path has no speculation.
- **TrOCR small** (`deit` encoder with a distillation token, sinusoidal decoder positions) and **large** (BEiT encoder); BLIP captioning, Donut, manga-ocr, GLM-OCR (other encoder-decoder families); PaddleOCR's Paddle-format (`.pdiparams`) checkpoints (the safetensors repositories are supported, see the table).
- **Semantic segmentation** (round 5): the per-pixel task exists now (`ISemanticSegmenter`, kind `image-segmentation-semantic`, graph `segment_semantic`: `pixels` [1, 3, H, W] in, class scores [1, K, h, w] out; the client resamples
  the scores bilinearly to the input size and takes the arg-max, as transformers' post-processing does; K = 1 is read as a matte with a sigmoid). SegFormer (`SegformerAdapter`, `SegformerHfMapping`) is the first architecture; Studio's
  Vision page has a `Semantic` mode (colored overlay with a legend of the classes by pixel share, PNG export; a matte model exports the cut-out as PNG with alpha, `PngCodec.EncodeRgba`). The graph runs on the processor's fixed square
  size (512 / 640 / 1024 px, no aspect ratio kept). Still missing: OneFormer, UperNet, CLIPSeg (BiRefNet / RMBG-2.0 matting and Mask2Former's semantic, instance and panoptic outputs are done, see the table).
- **Detection**: DETR checkpoints without the timm backbone, Ultralytics YOLO `.pt` files and the pose / oriented-box / classification heads (the detection and segmentation ONNX exports are done, see the table), RT-DETR v2 variants listed above. Studio's Detect mode draws the boxes and, for instance segmentation models, their masks under them (#723).
- **Classification**: timm / HF families other than ResNet, ConvNeXt V1, MobileNetV3 and EfficientNet B0-B4 / V2-S (EfficientNetV2 M / L and the b5+ / `tf_` variants with other stage tables, MobileNetV2 / V4, ConvNeXt V2, RepVGG, EfficientViT, Swin / SwinV2, EVA02 `timm_wrapper`, `SiglipForImageClassification`
  such as prithivMLmods' classifiers), and `open_clip`-only repositories (timm/ViT-B-16-SigLIP, Marqo fashion models).
- **Depth / pose / features**: DepthPro, Depth Anything 3, ZoeDepth, ViTPose, SuperPoint / LightGlue, SigLIP 2 NaFlex (DINOv3 embeddings are done, see the table; the dense-feature / backbone outputs are not exposed).

The residual 1e-3 of the image towers is the resize (Pillow rounds to 8 bits per pass; the sample's pixel difference is not yet bit-exact), identical on both backends. Text towers match to float rounding.

Depth Anything runs on a fixed 518 px square canvas like the detectors (the reference uses `--size 518`, `keep_aspect_ratio=False`); the map is resampled bilinearly to the input size.

Detector limits: the graphs run on a fixed square canvas (640 px, `DetrHfMapping.InputSize`; RT-DETR's own processor size): every image is resized to it without keeping the aspect ratio, where the checkpoints' own processors
resize DETR to 800/1333 px keeping the aspect ratio (a static graph cannot follow; the reference is generated with the same 640 px resize, `vision-reference.py --size 640`). Boxes are returned in pixels of the original image.
DETR needs the timm backbone layout (`use_timm_backbone`, ResNet-18/34/50/101), RT-DETR the ResNet-D backbone with one AIFI level and box refinement; others are rejected by `Validate` with a reason.
SigLIP's tokenizer removes all ASCII punctuation as transformers' `SiglipTokenizer` does (the fast tokenizer.json spares `/ < >`).

## 16. Audio models beyond speech (task layer)

Codecs and voice activity run through the task layer (kinds `audio-codec` and `voice-activity`, see docs/api-overview.md "Audio codecs and voice activity"; tests in
`tests/Sharplight.AudioModels.Tests`). References come from transformers (`EncodecModel`, `DacModel`, `MimiModel`, CPU) and onnxruntime plus the segmentation function of
the `silero-vad` package on `jfk.wav` (resampled to the codec's rate, a whole number of frames); checkpoints live in `~/models/audio-models/<name>`, reference tensors in
`~/models/audio-models/refs`.

| Model | Importer | Kind | Status | Parity |
|---|---|---|---|---|
| EnCodec 24 kHz (`facebook/encodec_24khz`: causal SEANet with reflect padding, 2-layer LSTM, 32 euclidean RVQ stages) | HF `encodec` | audio-codec | supported | codes token-exact at 6 kbps (CPU, Vulkan, CUDA); at 24 kbps the test allows 0.1 % of the codes to differ (near ties between entries of the deep stages, which round differently from the reference; 0 of 24000 differed in the 2026-12-02 run on all three); the decoder from the reference codes: relative RMS 8.1e-7 (CPU) / 8.3e-7 (Vulkan) / 8.3e-7 (CUDA) |
| EnCodec 48 kHz (`facebook/encodec_48khz`: non-causal stereo SEANet, a one-group time group norm after every convolution (transposed ones: statistics of the uncropped output), 16 RVQ stages; 1 s chunks every 0.99 s, each divided by its RMS) | HF `encodec` (`norm_type` `time_group_norm`; canonical `encodec.audio_channels`, `time_group_norm`, `chunk_length`, `chunk_stride`, `normalize`) | audio-codec | supported (#864; the per-chunk scales travel in `CodecCodes.Scales`, decoded chunks are overlap-added with transformers' triangular weights; a last chunk that is not a whole number of frames is zero-padded instead of the reference's reflect padding inside each convolution; chunking stops at the chunk that reaches the end of the audio, so every chunk but the last is whole and the frame count gives the layout back (transformers would add a chunk lying wholly in the previous one's overlap); reflect padding of a signal not longer than the padding extends it by zeros first, as transformers' `_pad1d`) | stereo clip of six chunks (the last 40 frames): codes token-exact at 3 / 6 / 24 kbps on Vulkan and CUDA, CPU 2 of 12640 at 24 kbps (deep-stage near ties; the test allows 0.2 %); scales within 1e-5; the decoder from the reference codes and scales: relative RMS 4.4e-5 (CPU) / 1.3e-6 (Vulkan, CUDA); 3- and 4-frame clips token-exact with their decoder within 1e-3; encode / decode round trips at lengths around the chunk boundaries on CPU and GPU |
| DAC 44 kHz (`descript/dac_44khz`: snake activations, 9 factorized cosine RVQ stages) | HF `dac` | audio-codec | supported | codes token-exact (3870 of 3870), decoded audio relative RMS 7.1e-7 (CPU) / 7.8e-7 (Vulkan) / 7.1e-7 (CUDA) |
| Mimi (`kyutai/mimi`: SEANet, 8+8 layer sliding-window transformers, split semantic + acoustic RVQ, 12.5 Hz) | HF `mimi` | audio-codec | supported; 32 stages, 8 by default | codes token-exact for 8 and 32 stages, decoded audio relative RMS 1.9e-6 (CPU) / 2.0e-6 (Vulkan) / 1.9e-6 (CUDA) for 8 stages, 1.5e-6 / 1.4e-6 (Vulkan / CUDA) for 32 |
| Qwen3-TTS Tokenizer 12Hz (`Qwen/Qwen3-TTS-Tokenizer-12Hz`: Mimi encoder over 16 codebooks; decoder: split RVQ, 8-layer sliding-window (72) transformer, two ConvNeXt upsampling stages, SnakeBeta vocoder, 24 kHz) | HF `qwen3_tts_tokenizer_12hz` | audio-codec | supported; 16 codebooks | codes token-exact (2000 of 2000), decoded audio relative RMS 6e-6 (CPU and Vulkan) against the official qwen_tts modeling code |
| Higgs Audio v2 tokenizer (`audio_tokenizer/` of `k2-fsa/OmniVoice`: DAC-style acoustic encoder and decoder with snake activations, HuBERT semantic encoder (layer-averaged hidden states of the audio resampled to 16 kHz) with a convolutional adapter, 8 euclidean RVQ stages with linear projections, 24 kHz at 25 Hz; license: Boson Higgs Audio 2 Community License) | HF `higgs_audio_v2_tokenizer` | audio-codec | supported; 8 codebooks | codes token-exact (2000 of 2000), decoded audio relative RMS 2.5e-6 (CPU) / 2.9e-6 (Vulkan) against transformers' `HiggsAudioV2TokenizerModel` (`tools/audio-reference/reference_higgs_audio_tokenizer.py`) |
| Silero VAD v5 (`silero_vad_16k_op15.onnx`: learned STFT, four convolutions, one LSTM step) | `Sharplight.Import.SileroVad` | voice-activity | supported (16 kHz; the 8 kHz branch of the full export is not imported) | frame probabilities within 4e-6 of onnxruntime, segments identical to `get_speech_timestamps` on two clips (CPU, Vulkan, CUDA) |
| CLAP (`laion/clap-htsat-unfused`: HTS-AT Swin audio tower with a log-mel front end, RoBERTa text tower, projections) | HF `clap` (the release's `pytorch_model.bin` is read directly) | audio-embedding | supported (10 s clips at 48 kHz; shorter audio is repeated and padded, longer audio is cut or averaged over clips) | audio embedding relative RMS 2.9e-6 (CPU) / 2.7e-6 (Vulkan, CUDA), text embeddings within 3e-6, zero-shot logits within 1e-4 of transformers (CPU, Vulkan, CUDA) |
| CLAP fused (`laion/clap-htsat-fused`: the HTS-AT patch embedding adds a crop branch (`mel_conv2d`, kernel 4 × 12) and the 2-D attentional feature fusion (AFF, batch norms folded); HTK mel filters without normalization, as the feature extractor's `truncation="fusion"`) | HF `clap` with `enable_fusion` (#865) | audio-embedding | supported (four mel views per 10 s clip; `LongAudioMode.Fusion` fuses a longer recording's resized whole mel with three 10 s crops, deterministic: the middle start of each third, where transformers draws random starts; other modes give a clip's mel four times, as transformers does for short audio) | 29.4 s recording through the fusion branch: audio embedding relative RMS 6.2e-6 (CPU) / 5.8e-6 (Vulkan, CUDA); 10 s clip 2.6e-6 / 2.4e-6 / 2.5e-6; text embeddings within 4e-6, zero-shot logits within 1e-4 of transformers with the same crop starts (`reference_clap_fused.py` patches `np.random.choice`) |
| Larger CLAP (`laion/larger_clap_general`, `_music`, `_music_and_speech`: unfused, `enable_fusion` unset; HTS-AT with 128 channels and depths 2, 2, 12, 2; Slaney filters (`truncation` "rand_trunc")) | HF `clap` (`pytorch_model.bin` read directly) | audio-embedding | supported (as the unfused CLAP) | audio embedding relative RMS 4.5e-6 / 8.5e-7 / 5.6e-6 (general / music / music and speech, CPU; Vulkan and CUDA within 6e-6), text embeddings within 3e-6, zero-shot logits within 1e-4 (CPU, Vulkan, CUDA). larger_clap_music scores the five test labels nearly alike (logits within 0.003), as transformers does |
| MusicGen small, medium and large (`facebook/musicgen-small`, `facebook/musicgen-medium`, `facebook/musicgen-large`: T5 text encoder, 24-layer (small) / 48-layer (medium, large) decoder over four EnCodec 32 kHz codebooks with the delay pattern, classifier-free guidance, non-causal EnCodec decoder) | HF `musicgen` (one canonical source holds the T5 encoder, the decoder and the codec decoder; medium's `pytorch_model.bin` is read directly, its tied T5 `embed_tokens` copy skipped; large's two `pytorch_model` shards too) | music-generation | supported (greedy and sampling, up to 40 s, streaming in windows) | greedy codes with guidance 3 token-exact against `generate` (60 steps: 57 frames, 228 codes; CPU, Vulkan, CUDA), decoded audio relative RMS 1.8e-6 / 1.9e-6 / 1.8e-6 (small) and 2.7e-6 / 3.5e-6 / 3.6e-6 (medium); large (#732): codes token-exact, audio 1.7e-6 / 1.7e-6 (CPU, CUDA) |
| MusicGen stereo small and medium (`facebook/musicgen-stereo-small`, `-stereo-medium`: eight codebooks, left and right interleaved, each pair sharing one delay of the delay pattern; each channel decoded by the mono EnCodec 32 kHz codec; f16 checkpoints) | HF `musicgen` with `decoder.audio_channels` 2 (`musicgen.audio_channels`; `codec.codebook_count` is per channel) | music-generation | supported (#732; 32 kHz stereo, interleaved `AudioBuffer`, `CodecCodes` in decoder order L0, R0, L1, R1, ...) | greedy codes with guidance 3 token-exact against `generate` (57 frames, 456 codes; CPU, CUDA), stereo audio relative RMS 1.0e-5 / 1.7e-3 (small; CUDA multiplies the f16 weights with f16 activations, 4e-6 with `MatrixPrecision.Full`) and 9.0e-7 / 1.8e-5 (medium). stereo-small's reference uses another prompt (`refs/musicgen-stereo-small_prompt.txt`): with the default prompt the guided logits of frame 27 tie within 4e-4 and float rounding flips that code |
| MusicGen melody (`facebook/musicgen-melody`: T5 text encoder, 48-layer decoder without cross-attention; the conditioning, the projected chroma of a reference melody repeated to 235 rows followed by the projected T5 states, is prepended to the decoder's sequence and attended causally; f32 safetensors shards) | HF `musicgen_melody` → canonical `musicgen` with `musicgen.chroma.{bins, rows, sample_rate, fft_size, hop_length, max_samples}` (`audio_enc_to_dec_proj` → `chroma.projection`); the step graphs take the conditioning rows as a prefix pass that fills the KV caches (code scale 0), the unconditional one transformers' null conditioning (chroma bin 0 in every row, zero text rows) | music-generation | supported (#862; `MusicGenerationRequest.Melody`: any rate / channels, mixed to mono, resampled to 32 kHz, first 30 s; without a melody the null chroma conditions both branches, as transformers; host chroma `MelodyChroma` = `MusicgenMelodyFeatureExtractor` on raw audio: centered normalized STFT 16384 / 4096, librosa chroma bank, one-hot arg max per frame) | greedy codes with guidance 3 and a synthetic 4-tone melody token-exact against `generate` (57 frames, 228 codes; CPU, Vulkan, CUDA), audio relative RMS 1.2e-6 on all three; chroma frames equal to the feature extractor's. The default prompt has a 2e-4 near-tie of the guided logits at frame 0, so the reference uses "epic orchestral soundtrack with brass and choir" (smallest margin 8e-3). `facebook/musicgen-stereo-melody` (`decoder.audio_channels` 2, the stereo path) is token-exact too (456 codes, audio 1.2e-6 / 1.3e-6 / 1.3e-6) with "a calm piano melody with soft strings" (its smallest margin 7e-3; with the orchestral prompt CUDA flipped a 4e-3 tie at frame 47). Both reference prompts are in `refs/<model>_prompt.txt` (artifact `refs/musicgen-melody-refs-issue-862.tar.gz`) |
| ACE-Step 1.5 turbo (`ACE-Step/Ace-Step1.5`: Qwen3 caption encoder (0.6 B, last hidden states), lyric embeddings, condition encoder (8-layer lyric encoder, 4-layer timbre encoder, caption projection), 24-layer diffusion transformer (2048 wide, GQA 16/8, windowed and full attention alternating, adaptive-norm blocks with cross-attention, two timestep embeddings, patch 2) trained as a flow, 48 kHz stereo Oobleck autoencoder at 25 Hz; license: MIT) | `Sharplight.Import.AceStep` (the release's folders `acestep-v15-turbo`, `vae`, `Qwen3-Embedding-0.6B`; only the distilled transformer) | audio-generation | supported: text and lyrics to music, up to 120 s per request, 8 Euler steps by default (steps and shift adjustable), `IAudioGenerator`; no reference audio, cover, repaint or lego task, no 5 Hz language-model planner, no guidance (the base and SFT transformers are rejected) | with the same noise and steps against the checkpoint's own modeling code (fp32, CPU; `tools/audio-reference/reference_acestep.py`) for a 10 s instrumental: latents within 8.1e-6 (CPU) / 2.8e-4 (Vulkan) relative RMS, decoded audio (diffusers `AutoencoderOobleck`) within 4.3e-5 (CPU) / 8.3e-4 (Vulkan); the same audio from the `.slm` package |
| Stable Audio Open 1.0 (`stabilityai/stable-audio-open-1.0`: T5-base text encoder (128 tokens, masked), timing conditioners (learned Fourier features of the start and total seconds), 24-layer diffusion transformer (1536 wide, 24 heads, partial rotary embedding on half of each head, GQA 24/12 cross-attention over the prompt and timing rows, a global row of the timing and the network's time, SwiGLU) with the v objective, 44.1 kHz stereo Oobleck autoencoder at 21.5 Hz; license: Stability AI Community License, gated) | `Sharplight.Import.Diffusers` (the diffusers `StableAudioPipeline` folders; the original stable-audio-tools single file is not read) | audio-generation | supported: text to music and sound effects up to 47.5 s, DPM-Solver++(2M) SDE over the exponential sigma schedule (100 steps and guidance 7 by default), negative prompt, seed, `IAudioGenerator`; no audio-to-audio (initial audio), the start offset is always 0 | with the same initial and step noise against diffusers' `StableAudioPipeline` (fp32, CPU; `tools/audio-reference/reference_stable_audio.py`), 8 steps, guidance 7, a 10 s clip: T5 rows 120 dB SNR, timing rows 137 dB, one transformer evaluation 121.7 dB (CPU) / 111.3 dB (Vulkan) / 123.4 dB (CUDA), final latents 92.2 / 80.2 / 89.1 dB, decoded audio 74.7 / 62.6 / 70.8 dB; a tiny random pipeline (`tools/make-tiny-stable-audio.py`) within 2e-5 relative RMS with and without a negative prompt; the same audio from the `.slm` package |
| Stable Audio 3 (`stabilityai/stable-audio-3-small-music-base`, `-small-sfx-base`, `-medium-base`; the stable-audio-3 layout: `model_config.json`, `model.safetensors`, `t5gemma-b-b-ul2/`. T5Gemma text encoder (Gemma 2 layers with bidirectional soft-capped attention, 256 tokens, no BOS/EOS, a learned padding row), a seconds conditioner (exponential Fourier features), a diffusion transformer with adaLN modulation (gates `sigmoid(1 − g)`), 64 memory rows, RMS-normed queries and keys, a partial rotary embedding, cross-attention over the prompt and seconds rows, a local additive conditioning row and SwiGLU (small: 1024 wide, 20 layers; medium: 1536 wide, 24 layers, differential attention) trained as a rectified flow, the SAME transformer autoencoder (256 latent channels at 10.8 Hz; small: chunked DynamicTanh blocks with differential attention over two-frame chunks shifted by one frame in the second half; medium: a sliding window and sine-gated blocks) over 256-sample stereo patches at 44.1 kHz; license: Stability AI Community License plus the Gemma Terms of Use for the text encoder) | `Sharplight.Import.StableAudio` | audio-generation | supported: text to music and sound effects up to 120 s (small) / 380 s (medium), Euler steps on the log-SNR-spaced schedule with adaptive projected guidance (50 steps, guidance 7 by default) for the base models, ping-pong steps for the post-trained ones (default without guidance; not run: the post-trained repositories are gated and this account has no access), negative prompt, seed, the SAME decoder's dither (`DecoderNoise`), `IAudioGenerator`; no inpainting or audio-to-audio (the SAME encoder is not imported), no LoRA | against the stable-audio-3 package (fp32, CPU; `tools/audio-reference/reference_stable_audio_3.py`) with the same initial noise, small-music-base, 8 Euler steps with guidance 7, a 10 s clip: T5Gemma rows 113 dB (CPU) / 119 dB (Vulkan, CUDA), one transformer evaluation 107.0 / 107.9 / 110.3 dB, final latents 65.8 / 56.5 / 74.1 dB, audio decoded without dither 58.6 / 49.6 / 67.4 dB, the decoder alone 92.7 / 85.4 / 85.4 dB; 8 ping-pong steps on the same weights 91.5 / 92.6 / 94.9 dB; small-sfx-base (a rain prompt) final latents 91.5 / 92.6 / 97.6 dB, audio 86.1 / 82.1 / 84.4 dB; medium-base final latents 85.6 / 81.1 / 84.6 dB, audio 81.3 / 75.9 / 79.6 dB, the SAME-L decoder alone 104.1 / 97.0 / 103.2 dB; two tiny random checkpoints (`tools/make-tiny-stable-audio-3.py`, the small and the medium options) within 3e-6 relative RMS (Euler with and without a negative prompt, ping-pong; CPU, Vulkan, CUDA); the same audio from the `.slm` package |
| Demucs (`htdemucs`: spectral and waveform U-Nets with dilated residual branches, a cross-domain transformer, complex-as-channels spectrogram output) | HF layout `htdemucs` (a safetensors conversion of the state dict with the constructor arguments as `config.json`, e.g. KeighBee/demucs; the original `.th` pickle is not read) | audio-separation | supported (4 stems, 7.8 s segments with 25 % overlap and triangular cross-fade; no Wiener filtering, no shifts, no multi-band models) | stems of a 10 s stereo mix against the demucs package's `apply_model` with the same weights: SDR on every stem and channel 49-109 dB (CPU), 81-128 dB (Vulkan, CUDA) |

ACE-Step's checkpoint is read as it is released (three folders: the `acestep` transformer and condition encoder in bf16, the diffusers-format autoencoder with its legacy weight-norm names, the Qwen3 embedding model). The reference run uses the checkpoint's modeling code
for everything but the text encoder (transformers' `Qwen3Model`) and the autoencoder (diffusers' `AutoencoderOobleck`); a text-only generation uses the model's silence latent as source audio and the chunk mask 2.0 (the "auto" mode of the official pipeline),
the caption prompt of the official `SFT_GEN_PROMPT` and the lyric prompt with the language header. The Oobleck decoder graph (snake activations with log-scale parameters, residual units with dilations 1, 3, 9, transposed convolutions) is the one
Stable Audio Open's autoencoder shares (`OobleckDecoderGraph`, weights mapped by `OobleckDecoderWeights` for both).

Stable Audio Open 1.0 runs through its own graph contract (`TimedAudioDiffusionGraphs`: `text_encode`, `timing_encode`, `denoise`, `audio_decode`) and client: the prompt's T5 rows (padding rows zero, as the pipeline masks them) and the two timing rows are the cross-attention rows,
the timing rows side by side the global row; without a negative prompt the unconditional pass sees all-zero rows (the pipeline's behaviour), with one its T5 rows and the same timing. The sampler is diffusers' `CosineDPMSolverMultistepScheduler`
(k-diffusion's DPM-Solver++(2M) SDE with the midpoint solver: exponential sigmas from 500 to 0.3 and then 0, `c_in = 1/√(σ²+1)`, network time `atan(σ)·2/π`, first-order first and last step). The SDE noise is drawn from the request's seed;
the reference's Brownian-tree samples (torchsde) cannot be reproduced bit for bit, so the parity runs pass them in (`AudioGenerationOptions.StepNoise`). The transformer always denoises its 1024-frame window (47.5 s) as the pipeline does; only the frames that
cover the requested duration are decoded. The peak of the decoded audio is limited to 1 (8 steps at guidance 7 reach 3.0 in the reference).

Stable Audio 3 uses the rectified-flow form of the same contract (`TimedAudioDiffusionGraphs.ObjectiveKey`, client `FlowAudioDiffusionClient`): the latent length follows the duration (the duration plus 6 s of headroom, rounded up to whole frames
and to the autoencoder's two-frame chunks, 174 frames for 10 s); the denoiser takes the frames followed by the 64 memory rows (positions passed in, so the frames stay a prefix of the symbolic sequence) and zeroes the values of the padding frames
after the headroom, as the package's attention does without flash-attn. The cross-attention rows are the prompt's T5Gemma rows (padding rows the learned padding row) and the seconds row; the unconditional pass sees zeros, a negative prompt its rows with zero padding
rows (the package's negative mask). The schedule is a linear ramp warped to log-SNR spacing from −6.2 to 2 with the endpoints kept (the package's default `LogSNRShift`, computed in f32 like `torch.linspace`); base models take Euler steps with adaptive projected guidance (the
guidance direction made orthogonal to the conditional denoised latents over the valid frames), post-trained ones (`rf_denoiser`) ping-pong steps, whose noise can be passed in (`StepNoise`). The SAME decoder graph has a fixed window of 128 frames and the client
decodes in the package's chunks (128 frames, 32 of overlap, the last chunk anchored at the end), so its output equals the package's chunked decode. The decoder dithers: the package adds noise to the latents (`1e-3` of their scale) and to the new tokens (`mask_noise`,
0.01 small, 0.1 medium) at every decode; the client draws it from the seed, and `DecoderNoise = 0` decodes deterministically, which the parity runs use (the dither alone moves the audio by 34.7 dB SNR in the package and 34.6 dB here). The T5Gemma layers are imported as f32:
with the checkpoint's bf16 weights the GPUs multiply in f16, and the 66 dB rows that gives turn into 27 dB latents after 8 guided steps (the guided trajectory amplifies differences about 1000-fold; the CPU's own difference to the reference grows from 3e-7 after the
first step to 5e-4 after the eighth).

CLAP, MusicGen and Demucs have their references in `tools/audio-reference` (`reference_clap.py`, `reference_clap_fused.py` (fused CLAP, larger_clap_*), `reference_musicgen.py`, `reference_demucs.py`). The CLAP checkpoint is the release's `pytorch_model.bin` (read without running pickled code; a safetensors conversion loads the same), the MusicGen decoder reuses the EnCodec decoder graph with the non-causal padding of the 32 kHz codec (`EncodecParameters.Causal`), and its delay pattern and guidance are written out in `MusicGeneratorClient` (checked first against transformers' decoder stepped by hand). Demucs' host side (spectrogram, normalization, the cross-fade of overlapping segments and the centered padding of the last one) follows `demucs.apply` and `demucs.htdemucs._spec` / `_ispec`.

Limits: the codecs run on one channel; the encoder pads the audio at the end with zeros to a whole frame (the references pad per layer, so the last frame of audio whose
length is not a frame multiple can differ), audio longer than the component's bound runs in independent segments (no overlap, a seam can be audible in the non-causal DAC).
EnCodec 48 kHz's chunking (#864) is done by `AudioCodecClient` from the component configuration (`AudioCodecGraphs.ChunkLengthKey` / `ChunkStrideKey` / `NormalizeKey`), as transformers' `EncodecModel.encode` / `decode` do it; chunks are encoded one by one, not streamed.

## 15. Image generation (2026-11-15)

Image generators are regular models of kind `image-generation` (see [api-overview.md](api-overview.md) "Image generation"): the
importer `Sharplight.Import.Diffusers` translates checkpoints into the canonical `latent_diffusion` source, `LatentDiffusionAdapter`
builds the CLIP text encoder, UNet and VAE as graphs of generic Core ops (Conv, GroupNorm, LayerNorm, Resize, batched Attention;
no new ops were needed), and Core's latent-diffusion pipeline runs them with host-side samplers and classifier-free guidance.

| family | formats | status | verified |
|---|---|---|---|
| Stable Diffusion 1.x (SD 1.5) | diffusers folder (with or without `model_index.json`), original single-file `.safetensors` or `.ckpt` (restricted unpickler, nothing executed), stable-diffusion.cpp GGUF (f16, Q8_0, Q4_0, any ggml type for linear weights) | **supported** (txt2img, negative prompts, img2img, mask-blend inpainting, any size that is a multiple of 64, `.slm` with per-component precompilation) | below |
| InstructPix2Pix (timbrooks/instruct-pix2pix), SD 1.5 / SDXL inpainting UNets (stable-diffusion-v1-5/stable-diffusion-inpainting, diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | diffusers folder, the original single files (the UNet's `input_blocks.0.0` takes 8 or 9 channels) | **supported since 2026-11-18** (an editing instruction with text and image guidance; inpainting with the mask and the masked picture as UNet inputs), see [below](#sd-editing) | below |
| Stable Diffusion 2.x (2.1 768-v, 2.1 base) | diffusers folder, original single-file `.safetensors` / `.ckpt` (OpenCLIP ViT-H tower; 768 files default to v-prediction at 768×768, files named like the 512 / base releases to epsilon at 512×512) | **supported** (as SD 1.x) | below |
| SDXL (base 1.0) | diffusers folder, original (SGM) single-file `.safetensors` (CLIP-L + OpenCLIP bigG with the text projection), stable-diffusion.cpp GGUF in both naming schemes (sd.cpp's own `cond_stage_model.1.transformer.*`, e.g. gpustack/stable-diffusion-xl-base-1.0-GGUF Q8_0 / Q4_0; the SGM names, e.g. kostakoff/stable-diffusion-xl-base-1.0-GGUF Q4_K) | **supported** (two text encoders, pooled + size conditioning, `force_zeros_for_empty_prompt`) | below |
| SDXL-Turbo, SDXL-Lightning (distilled SDXL) | the SDXL formats; stable-diffusion.cpp GGUF (OlegSkutte/sdxl-turbo-GGUF, mzwing/SDXL-Lightning-GGUF) | **supported** (single files are recognized by their published names: Turbo 512×512, Euler ancestral on trailing timesteps, 4 steps, no guidance; Lightning 1024×1024, Euler trailing, the file's step count, no guidance, the 1-step "x0" file predicts the sample) | Turbo below; Lightning maps the same way, not verified |
| FLUX.1-schnell, FLUX.1-dev, FLUX.1 Kontext dev (and fine-tunes with the same layout) | diffusers folder; original single-file `.safetensors` (Black Forest Labs names, also with ComfyUI's `model.diffusion_model.` prefix); transformer-only GGUF (city96 / stable-diffusion.cpp: any ggml type) plus companion files: CLIP-L (`clip_l.safetensors`), T5-XXL (encoder GGUF with its tokenizer, or `t5xxl_*.safetensors` with the embedded T5 vocabulary), VAE (`ae.safetensors`), given as auxiliary sources or found beside the transformer | **supported** (txt2img, img2img, inpainting; Kontext: editing with one reference image, recognized by `FluxKontextPipeline` or "kontext" in the file name; flow-matching Euler with FLUX's static / resolution-dependent shift; dev's guidance embedding; any size that is a multiple of 16; `.slm`) | [below](#flux) |
| SD3 / SD3.5 (SD3 Medium, SD3.5 Medium / Large and fine-tunes) | diffusers folder; Stability's single file (`model.diffusion_model.*`, the VAE under `first_stage_model.*`); transformer-only GGUF (city96 / stable-diffusion.cpp `sd3`, any ggml type) plus companions: CLIP-L, CLIP-G (`clip_g.safetensors`), T5-XXL (encoder GGUF, `t5xxl_*.safetensors` or a sharded `text_encoder_3` folder named by a shard), the 16-channel VAE | **supported** (txt2img, img2img, inpainting; classifier-free guidance; three text encoders; any size that is a multiple of 16 up to the position grid; `.slm`) | [below](#sd3) |
| Chroma (Chroma1-HD / Base / Flash and fine-tunes) | diffusers folder; original single file (FLUX names plus `distilled_guidance_layer.*`); transformer-only GGUF (silveroxides, any ggml type) plus companions: T5-XXL, the FLUX VAE | **supported** (txt2img, img2img, inpainting; classifier-free guidance with negative prompts; masked T5 and text attention) | [below](#chroma) |
| Z-Image (Z-Image-Turbo and fine-tunes; the undistilled Z-Image since 2026-11-18, section 21) | diffusers folder; original-name single file (ComfyUI); transformer-only GGUF (unsloth / stable-diffusion.cpp, `lumina2` architecture id, any ggml type) plus companions: the Qwen3-4B text encoder (a Qwen3-4B GGUF or the pipeline's `text_encoder` folder), the FLUX VAE | **supported** (txt2img, img2img, inpainting; 9 steps without guidance by default; `.slm`) | [below](#z-image) |
| Qwen-Image-Edit (-2509, -2511, the first Qwen-Image-Edit, FireRed-Image-Edit) | diffusers folder (`QwenImageEditPlusPipeline` / `QwenImageEditPipeline`; `transformer/` weights or a transformer-only GGUF with the folder's `text_encoder/` (Qwen2.5-VL with its vision tower) and `vae/` as companions); unsloth / QuantStack GGUF files (the -2511 files hold a `__index_timestep_zero__` marker tensor, the editing variant otherwise follows the file name: "edit", with a 25xx release for the multi-image pipeline) | **supported since 2026-11-18** (editing with up to three reference images (the first Edit: one), see [below](#qwen-image-edit)) | below |
| Qwen-Image (Qwen-Image and fine-tunes with the same layout, e.g. Qwen-Image-2512) | diffusers folder; transformer-only GGUF (city96 / QuantStack / unsloth, `qwen_image` architecture id, any ggml type) and ComfyUI single files plus companions: the Qwen2.5-VL-7B text encoder (the pipeline's `text_encoder` folder or a `qwen2vl` GGUF), the causal VAE (the pipeline's `vae` file or ComfyUI's `qwen_image_vae.safetensors` in the original Wan names) | **supported** (txt2img, img2img, inpainting; true CFG with diffusers' norm rescaling; 50 steps, guidance 4 by default) | [below](#qwen-image) |
| Qwen-Image 2.1 (and its Turbo) | diffusers folder; transformer-only GGUF (unsloth: no metadata, ComfyUI names) and ComfyUI single files plus companions: the Qwen3-VL-8B text encoder (the pipeline's `text_encoder` folder or a `qwen3vl` GGUF), the pipeline's VAE file | **supported** (text-to-image; 40 steps without guidance by default; Turbo: its 8-step schedule from the pipeline's `sample_sigmas` or the file name) | [below](#qwen-image-21) |
| FLUX.2 Klein (4B; 9B and the base models share the layout), FLUX.2 Dev (32B) | diffusers folder; original-name single file (the one in the model repository, ComfyUI's); transformer-only GGUF (unsloth / leejet, the `flux` architecture id, told apart by the shared modulations) plus companions: the Qwen3 text encoder (Klein; the pipeline's `text_encoder` folder or a `qwen3` GGUF) or Mistral Small 3.2 24B (Dev; a `llama` GGUF of Mistral-Small-3.2-24B-Instruct-2506 or the pipeline's folder), the pipeline's VAE file | **supported** (txt2img and editing with up to 10 reference images; Klein distilled: 4 steps without guidance; Klein base: 50 steps, guidance 4; Dev: 50 steps with the embedded guidance 4) | [below](#flux-2) |
| Krea 2 (Turbo, Raw and fine-tunes) | diffusers folder; the release's original-name single files (`turbo.safetensors`, `raw.safetensors`, ComfyUI's bf16 files); transformer-only GGUF (realrebelai, vantagewithai, ...: architecture `krea2`, some labelled `qwen_image`) plus companions: the Qwen3-VL-4B text encoder (the pipeline's `text_encoder` folder or a `qwen3vl` GGUF), the Qwen-Image VAE (the pipeline's file or ComfyUI's `qwen_image_vae.safetensors`) | **supported** (text-to-image; Turbo: 8 steps without guidance; Raw (file names with `raw` / `base`): 28 steps, guidance 5.5) | [below](#krea-2) |
| SDXL refiner (stabilityai/stable-diffusion-xl-refiner-1.0: the OpenCLIP bigG encoder alone, aesthetic-score conditioning; as the second stage after the SDXL base or for image to image) | diffusers folder (`text_encoder_2/` and `tokenizer_2/` only) | **supported** since 2026-11-18 ("SDXL refiner" below): base + refiner 48.3 dB against diffusers | |
| Qwen-Image 2.1 image editing, Lumina-Image-2.0, HiDream, AuraFlow, MiniMax-H3-Image | - | missing (recognized in GGUF and safetensors single files and rejected as "Not supported yet: ... (diffusion transformer)") | the graph contract (`DiffusionGraphs`), the description, the flow sampler and the companion-file loading are kind-generic |
| LoRA | kohya-ss (SD 1.x diffusers names, SDXL SGM names, FLUX original names), diffusers / PEFT, ComfyUI `.safetensors`; LyCORIS (LoCon, LoHa, LoKr, Tucker cores, full diffs) and DoRA since 2026-11-26 | **supported** for SD 1.x / 2.x / XL, SD3 / SD3.5, FLUX.1, FLUX.2, Chroma, Qwen-Image, Z-Image, Krea 2 (merged at load, role `lora[@scale]`, several at once; SD3 / Z-Image / FLUX.2 since 2026-12-02, #18) | [below](#lora), [LyCORIS / DoRA](#lycoris) |
| TAESD tiny autoencoders (madebyollin/taesd, taesdxl, taesd3, taef1) | diffusers `AutoencoderTiny` folder / file, the original `taesd*_decoder` / `_encoder` files | **supported since 2026-11-26** (role `tiny-vae`: full-size previews, optional fast decode / encode; SD 1.x / 2.x / XL, SD3, FLUX.1, Chroma, Z-Image) | [below](#taesd) |
| ControlNet (SD 1.x / 2.x / XL; lllyasviel/control_v11p_sd15_canny, diffusers/controlnet-canny-sdxl-1.0) | diffusers `ControlNetModel` folder, the original `control_model.*` files (`.pth` / `.safetensors`) | **supported since 2026-11-26** (role `controlnet`: a control image with scale and start / end) | [below](#controlnet) |
| FLUX.1 ControlNet (InstantX layout, e.g. InstantX/FLUX.1-dev-Controlnet-Canny) | diffusers `FluxControlNetModel` folder or file | **supported since 2026-12-02** (role `controlnet` on FLUX.1 models) | [below](#flux-controlnet) |
| FLUX.1 union ControlNet (InstantX/FLUX.1-dev-Controlnet-Union, Shakker-Labs Union-Pro), XLabs ControlNet (XLabs-AI/flux-controlnet-*-v3), multi-ControlNet | diffusers `FluxControlNetModel` folder or file; XLabs' original single files | **supported since 2026-12-02** (#721: `ImageGenerationOptions.ControlMode`, roles `controlnet:2`, ..., `ImageGenerationRequest.Controls`; tiny checks only) | [below](#flux-controlnet-kinds) |
| SD3 / SD3.5 ControlNet (InstantX/SD3-Controlnet-Canny / -Pose / -Tile, stabilityai/stable-diffusion-3.5-large-controlnet-{canny,depth,blur}, alimama-creative/SD3-Controlnet-Inpainting), multi-ControlNet | diffusers `SD3ControlNetModel` folder or file | **supported since 2026-12-02** (#784: role `controlnet` on SD3 models, roles `controlnet:2`, ...; inpainting ControlNet #842; tiny checks only) | [below](#sd3-controlnet) |

Verification (tools/make-diffusion-references.py writes the diffusers references; tests in `tests/Sharplight.ImageGeneration.Tests`):

- Tiny random SD 1.x pipeline (`~/models/sd/tiny-random-sd`, tools/make-tiny-diffusion-models.py): text encoder, UNet, VAE decode
  and encode within 1e-4 relative RMS of transformers / diffusers on CPU and Vulkan; whole txt2img runs from the same initial
  noise with Euler, Euler Karras, DDIM, PNDM, DPM++ 2M and DPM++ 2M Karras above 40 dB PSNR on both; the single-file checkpoint
  is bit-identical to the diffusers folder after import; the CLIP tokenizer (rebuilt from the embedded OpenAI merges) gives
  transformers' ids.
- SD 1.5 (fp32 diffusers folder) on Vulkan, 512×512, 20 steps, guidance 7.5, same initial noise as diffusers (fp32, CUDA):
  Euler 76.3 dB, Euler Karras 76.7 dB, DDIM 76.2 dB, PNDM 58.8 dB, DPM++ 2M 60.5 dB, DPM++ 2M Karras 73.8 dB PSNR; text encoder,
  UNet and VAE decode within 2e-3 / 5e-3 / 5e-3 relative RMS. The single-file checkpoint, the original `.ckpt` and the three GGUF
  files map to exactly the diffusers folder's canonical names and shapes; the `.ckpt` weights are byte-identical to the `.safetensors` ones.
- stable-diffusion.cpp 5dcfa79 (CUDA and Vulkan builds), Euler, 20 steps, `--rng cpu` (torch CPU noise, the same as the
  diffusers references): on the f16 GGUF Sharplight (Vulkan) is 48.7 dB from diffusers fp32 and 44.3 dB from sd.cpp CUDA (sd.cpp
  CUDA 43.5 dB from diffusers, sd.cpp Vulkan 28 dB from both); on Q8_0 all implementations give visually the same image but drift
  apart along the trajectory (Sharplight vs sd.cpp Vulkan 30.0 dB, vs CUDA 20.2 dB); the published Q4_0 file produces a degenerate
  image in every implementation (Sharplight vs sd.cpp CUDA / Vulkan 37.8 / 41.0 dB).
- Tiny random SD 2.x pipeline (`~/models/sd/tiny-random-sd2`, `make-tiny-diffusion-models.py --family sd2`: linear projections,
  per-level head counts, upcast attention, GELU text encoder, v-prediction, DDIM): graphs within 1e-4 and txt2img above 40 dB for
  all six samplers on CPU and Vulkan; its OpenCLIP single file (`.safetensors` and `.ckpt`, with an extra last block that the
  importer drops) imports to exactly the folder's weights. Sharplight's `pndm` is diffusers' PLMS form (`skip_prk_steps`), also for
  DDIM-configured models.
- SD 2.1 768-v (sd2-community mirror) on Vulkan, 768×768, 20 steps, same initial noise as diffusers: fp32 folder Euler 70.2 dB,
  DDIM 64.1 dB, DPM++ 2M Karras 51.8 dB, graphs within the SD 1.5 tolerances; with the fp16 files (computed in f16 on Vulkan) the
  images are visually identical but 37.8 / 34.1 / 28.1 dB from diffusers' fp32-upcast run (UNet 2.2 % relative RMS on random
  inputs). The 768-v single file maps to the diffusers folder's names, shapes and configuration.
- Tiny random SDXL pipeline (`~/models/sd/tiny-random-sdxl`, tools/make-tiny-sdxl.py): both text encoders (penultimate layers),
  the pooled projection, the UNet with added conditioning and the VAE within 1e-4, txt2img above 40 dB (Euler, DDIM, DPM++ 2M
  Karras; without a negative prompt the zero unconditional row) on CPU and Vulkan. The SDXL base single file maps to the diffusers
  folder's names, shapes and configuration. When a scheduler config omits `set_alpha_to_one`, DDIM / PNDM follow diffusers'
  per-scheduler defaults.
- SDXL base 1.0 on Vulkan (published fp16 files), 1024×1024, 20 steps, guidance 7.5, same initial noise as diffusers (fp16 files
  upcast to fp32, CUDA): UNet 5.7e-5, VAE decode 1.5e-5, second text encoder 6e-4 relative RMS; Euler 42.4 dB, DPM++ 2M Karras
  30.0 dB (visually identical; the multistep sampler drifts further). Unlike SD 2.1 (attention upcast in its config, 2.2 % UNet
  error in f16), SDXL keeps its accuracy with f16 weights.
- SDXL's VAE decoder under reduced precision (2026-11-25, §112 in benchmarks.md): its activations exceed f16's range at large sizes
  (the property `madebyollin/sdxl-vae-fp16-fix` exists for), which made the reduced-precision decode at 1024 × 1024 an 11.2 dB image.
  The image generator now measures each VAE graph's activation range once (strict products, 256 × 256 pixels, unit Gaussian latents;
  `TaskModel.CalibrateActivationPrecision`) and compiles a graph whose activations pass 1/16 of f16's largest value with bf16
  activations (f32 where the device has no bf16 matrix products): SDXL's decoder is flagged (2.0e4) and decodes at 67.8 dB (CUDA) / 67.9 dB (Vulkan) from
  the f32 decode at the same speed; FLUX.1's (1.0e3) and SD 1.5's (3.6e2) keep f16. No model names are involved; the measured range is kept with the model's
  compilation artifacts.
- SDXL as stable-diffusion.cpp GGUF (2026-11-15; `SdxlGgufTests`, `ImporterTests.SingleFileCheckpointsMapToTheDiffusersNames`): the
  gpustack Q8_0 / Q4_0, kostakoff Q4_K and OlegSkutte SDXL-Turbo Q8_0 files map to exactly the SDXL diffusers folder's names and
  shapes. Against diffusers (fp32-upcast published files, same initial noise), on Vulkan: gpustack Q8_0 text encoders 1.3e-4 /
  6e-4, pooled 4e-4, UNet 2.4e-3 relative RMS, Euler 1024×1024 27.7 dB; kostakoff Q4_K (norm scales quantized too) bigG hidden
  states 20 % off, the image visually equivalent (17.3 dB); SDXL-Turbo Q8_0 against stabilityai/sdxl-turbo (512×512, 4 Euler steps
  on trailing timesteps, no guidance; ~/models/sd/sdxl-turbo-reference): text encoders 3.5e-3 / 4e-2 (every tensor Q8_0, embeddings
  and norms included), pooled 2.8e-2, UNet 1.0e-2 relative RMS, image 28.5 dB (stable-diffusion.cpp 5dcfa79 CUDA on the same file,
  Euler, 4 steps, `--rng cpu`: 18.9 dB from diffusers; it uses the file's projection as stored, which for this file is OpenCLIP's
  orientation, and its own sigma spacing). Three file quirks: sd.cpp renames the bigG projection
  without transposing it, so its orientation follows the source (diffusers-converted files such as gpustack's: transformers'
  layout; files converted from an original checkpoint such as OlegSkutte's: OpenCLIP's), told apart by the diffusers conversion's
  mark (gpustack's files keep the upsampler of an attention level at `output_blocks.N.1`, beside the attention block, which the
  importer also maps); the Q4_K files quantize the projection and the fused q/k/v biases, which are decoded before they are
  transposed or split. An SDXL UNet without its second encoder fails on import naming it, and a package converted before this fix
  fails on load ("Import the original checkpoint again") instead of at the first image ("The denoiser needs a pooled text
  embedding"). UNet-only files (no VAE / text encoder) fail naming the missing parts; separate VAE / text-encoder files are not
  supported yet.
- Indicative speed on the shared RTX PRO 4500 (GPU 0, other agents active, not a benchmark): Sharplight denoises at about 0.1 s per
  step (CFG batch of 2, 512×512, f16 GGUF), sd.cpp sampled 20 steps in 17.1 s (Vulkan) and 22.8 s (CUDA) in the same session.
  Without a precompiled `.slm` the first load spends 50–130 s compiling the UNet kernels (Slang, CPU-bound); `sharplight-convert
  precompile` stores them in the package.

### FLUX

<a id="flux"></a>
FLUX.1 runs on the same pipeline as the UNet models (2026-11-15). Design:

- Canonical source `flux` (`Sharplight.Import.Diffusers`): `transformer.*` in the original Black Forest Labs layout (fused q/k/v,
  `img_*` / `txt_*` streams of the dual-stream blocks, `linear1` / `linear2` of the single-stream blocks; diffusers' separate
  projections are joined lazily, zero-copy for GGUF / single files), the CLIP-L encoder under `text_encoder.*`, the T5 encoder under
  `text_encoder_2.*` in the encoder vocabulary of the `encoder_decoder` architecture (so a T5 encoder GGUF read by the GGUF importer
  maps 1:1), the VAE under `vae.*`, the CLIP tokenizer under the canonical `tokenizer.*` keys and the T5 tokenizer under
  `flux.tokenizer_2.tokenizer.*`, the flow schedule (`flux.scheduler.*`: shift, dynamic shift, base / max shift and sequence lengths)
  and the defaults (schnell: 4 steps, no guidance, T5 prompts of 256 tokens; dev: 28 steps, guidance 3.5, 512 tokens).
- `FluxAdapter` (Sharplight.Architectures) builds five graphs of generic ops: the CLIP graph with only the pooled output
  (`ClipTextGraphBuilder`, final-normed end token, no projection), the T5 graph (`T5TextGraphBuilder`: the bucketed relative
  position bias gathered into a [heads, L, L] tensor and added to batched per-head score products (`BatchMatMul`, `Softmax`):
  T5-XXL's 64 × 257 bias table as the attention op's constant `position_bias` stalls the Vulkan attention kernel; projections keep
  f32 activations in the integer-dot kernels of quantized weights, gated tanh-GELU, no attention mask as in diffusers), the transformer
  (`FluxTransformerGraphBuilder`: patchify / unpatchify as reshape + permute, sinusoidal timestep / guidance embeddings, modulation
  chunks as slices of one projection, per-head RMS-normed q/k, RoPE over (0, row, column) positions through the `Rope` op's
  multi-axis sections plus per-frequency divisors that give each axis its own θ^(−2j/d) series, joint bidirectional `Attention`
  with the new `f16_products` attribute (`StandardOps.F16ProductsAttribute`: f16 products with f32 accumulation for that node, as
  `AllowReducedPrecision` would allow; FLUX is trained and run in bf16, and the exact f32 kernel for 128-wide heads is the scalar
  one because the split-precision flash tiles exceed 48 KB of workgroup memory: a 1024×1024 step took 18.6 s, 96 % in attention,
  and takes 1.04 s with it) and the existing 16-channel KL decoder / encoder (scaling 0.3611, shift 0.1159). No new op was needed.
- Core: `NoiseSchedule` describes rectified-flow schedules (`predictionType: flow`), `FlowMatchEulerSampler` follows diffusers'
  `FlowMatchEulerDiscreteScheduler` as the FLUX pipeline drives it (σ = linspace(1, 1/n), static or μ-shifted by the image token
  count, timestep = σ·1000, img2img start int(n − n·strength)); `LatentDiffusionGenerator` gained a second text-encoder component
  with its own tokenizer (`text-encoder-2`, `tokenizer-2`), per-token joining of the hidden states (encoders without them only give
  the pooled embedding), the `guidance` denoiser input, the `classifierFreeGuidance` model switch, row-by-row runs for denoisers built
  for one row, and the release of the text encoders after encoding when the weights take more than 80 % of the device memory.
- Companion files: `IModelImporter.FindCompanions` (Core) lets an importer name the files a model needs; `ModelImporterCatalog.OpenSet`
  opens them for the auxiliary roles the caller leaves out. The diffusers importer recognizes stand-alone component files by their
  tensors (CLIP text encoders, KL autoencoders in original or diffusers names, T5 encoders; configurations from a `config.json`
  beside them or from the shapes; T5 files without a tokenizer get the embedded T5 v1.1 vocabulary) and looks for them beside the
  transformer and in the sibling `clip`, `text_encoders`, `vae` folders of ComfyUI's layout. `FluxCompanionAdapter` merges the
  auxiliary sources (`text-encoder`: `clip_text_encoder`, `text-encoder-2`: any `encoder_decoder` T5, `vae`: `kl_autoencoder`) into
  the canonical source, keeping the family's VAE scaling. Studio's load panel shows the three companion fields for transformer-only
  files, filled with what was found; `sharplight-generate-image` takes `--text-encoder`, `--text-encoder-2` and `--vae`.
Verification (tools/make-tiny-flux.py, tools/make-flux-references.py; tests `TinyFluxTests`, `FluxSchnellTests`, `FluxDevTests` in
`tests/Sharplight.ImageGeneration.Tests`, `FluxImageTests` in `tests/Sharplight.Studio.Tests`; GPU 1 of the 3× RTX PRO 4500 machine,
32 GB, dedicated):

- Tiny random FLUX pipelines (`~/models/flux/tiny-random-flux/{dev,schnell}`: guidance embedding + dynamic shift / neither): CLIP
  pooled embedding, T5 hidden states, transformer (64×96 image, non-square RoPE grid), VAE decode and encode within 1e-4 relative RMS
  of diffusers / transformers on CPU and Vulkan, from the diffusers folder, the original-name single file and the Q8_0 GGUF with
  companions (the GGUF transformer within 5e-3 of diffusers on the dequantized weights: both backends quantize the activations of
  Q8_0 products); 4-step txt2img from the same latents above 40 dB PSNR in all 12 combinations; the tokenizers give transformers'
  ids; bare companion files beside the GGUF (no configuration or tokenizer) are found, configured from their shapes (the T5 one with
  the embedded vocabulary) and give the same image; a `.slm` converted from the transformer-only file holds the companions and
  generates the same image after the source files are deleted.
- FLUX.1-schnell, diffusers folder (bf16 files) on Vulkan against diffusers in f32 on the CPU: CLIP pooled 2.5–4.0e-4, T5 4–13e-6,
  transformer 1.2e-4 (512×512), VAE decode 8.6e-6 relative RMS; 4-step txt2img from the same latents 32.5 dB (512×512) and 38.8 dB
  (1024×1024) PSNR, visually identical (the attention's f16 products; without them the scalar f32 kernel makes 1024×1024 18× slower).
- FLUX.1-schnell, city96's Q8_0 GGUF with `t5-v1_1-xxl-encoder-Q8_0.gguf`, `clip_l.safetensors` and `ae.safetensors` (found beside
  it): the transformer is 1.3e-3 from the bf16 reference, the T5 GGUF 0.11–0.21 (relative RMS of the hidden states; transformers
  running the dequantized GGUF weights gives the same 0.205, so it is the file's, not the implementation's), `clip_l.safetensors`
  (f16) 3–6e-3. Images: 22.6 dB (512) / 28.9 dB (1024) from the bf16 diffusers pipeline, visually the same picture with different
  fine texture; stable-diffusion.cpp (CUDA, same files, its flux scheduler with the shift disabled to match diffusers' schnell
  schedule, `--rng cpu` = the same latents) is 21.7 / 26.3 dB from diffusers and 22.0 / 25.8 dB from Sharplight at 512 / 1024.
  Against diffusers running the very same files (dequantized GGUF transformer and T5, `clip_l.safetensors`;
  `make-flux-references.py --transformer-gguf --t5-gguf --clip-file`): Sharplight 33.4 dB (512) / 39.7 dB (1024),
  stable-diffusion.cpp 21.8 / 25.8 dB.
- FLUX.1-dev (city96 Q8_0 GGUF): the transformer with the guidance embedding is 3.3e-4 from diffusers running the dequantized GGUF;
  20 steps at 512×512 (guidance 3.5, dynamic shift) 31.7 dB from diffusers running the same files (Q8_0 transformer and T5,
  `clip_l.safetensors`); 1024×1024 28 steps in 33.2 s (below).
- Speed and memory (Vulkan, Q8_0 transformer and T5, warm runs with the conditioning reused): 512×512 0.26 s per step, decode
  0.14 s, 4 steps 1.16 s; 1024×1024 1.04 s per step (attention 26 %, Q8_0 products 55 %), decode 1.05 s, 4 steps 5.2 s; FLUX.1-dev
  1024×1024 1.15 s per step, 28 steps 33.2 s, peak 23.5 GB of device memory. stable-diffusion.cpp CUDA on the same files samples 4
  steps in 2.24 s (512) / 4.51 s (1024). The bf16 diffusers folder (33.7 GB of weights) runs on the 32 GB GPU by alternating the
  text encoders and the denoiser (4 steps at 1024×1024 5.7 s with the conditioning reused). Without a precompiled `.slm` the first
  run compiles the kernels for 70–150 s.
- Studio: the load panel recognizes the transformer-only GGUF, fills in the three companions found beside it and loads; the Image
  page generates through the loaded model (tiny pipeline and FLUX.1-schnell GGUF at 512×512).
- Later families: SD3 / SD3.5, Chroma and Z-Image below; Qwen-Image reuses the flow sampler, the companion-file loading and the
  decoder graph as its text encoder (as Z-Image does).

### SD3

<a id="sd3"></a>
SD3 / SD3.5 (2026-11-16). Design:

- Canonical source `sd3` (`Sharplight.Import.Diffusers`): `transformer.*` in the original MMDiT layout (fused q/k/v per stream;
  diffusers' separate projections are joined lazily, its (scale, shift) `norm_out` and last-block `norm1_context` halves swapped; the
  patch convolution becomes a linear weight [D, C·p²], the position grid `pos_embed` [G², D]), CLIP-L / CLIP-G under `text_encoder.` /
  `text_encoder_2.` (each with its projection), the T5 encoder under `text_encoder_3.`, the VAE, the CLIP tokenizer under the canonical
  keys (CLIP-G prompts reuse its tokens, padded with `!`) and the T5 tokenizer under `sd3.tokenizer_3.`; the family keys (both CLIP
  encoders' penultimate layer without the final norm, T5 prompts of 256 tokens, the VAE's 1.5305 / 0.0609 scaling, 28 steps,
  guidance 7, the scheduler's own noise levels with shift 3) are written by the importer, so transformer-only files and their
  companions get them too. SD3 files without q/k norms do not tell the head width: 64, as every release.
- `Sd3Adapter` builds the two CLIP graphs (hidden states and projected pooled embeddings), the T5 graph and the transformer
  (`Sd3TransformerGraphBuilder`: patch rows plus the centre crop of the position grid, timestep + pooled embedding as the
  modulation vector, joint blocks over [image, text] with the second image-only attention of SD3.5's first blocks and the
  text-stream-free last block, f16 attention products only with RMS-normed q/k (SD3.5): SD3's unnormed scores lose ~1 % in f16).
- Core: a third text encoder (`text-encoder-3`, `tokenizer-3`) whose hidden states are appended along the sequence
  (`DiffusionConfigKeys.JoinSequence`: the CLIP rows [77, 768 + 1280] zero-padded to T5's 4096 and followed by its 256 rows); pooled
  embeddings of all encoders concatenated in order; the flow sampler's `scheduler` spacing (diffusers' `set_timesteps` without
  sigmas: linspace from 1 to the shifted smallest training level, shifted again, as the scheduler's f32 / numpy arithmetic does);
  CFG row by row through the fixed-batch fallback.
- Companions: `Sd3CompanionAdapter` (roles `text-encoder` CLIP-L, `text-encoder-2` CLIP-G, `text-encoder-3` T5, `vae`) on the generic
  `DiffusionCompanionAdapter` (FLUX, SD3, Chroma and Z-Image declare their slots); stand-alone CLIP files are told apart by width (768 /
  1280, the latter with GELU); a T5 named by one shard of a sharded folder opens the whole checkpoint; a diffusers `text_encoder{N}`
  folder finds its tokenizer in `tokenizer{N}`.

Verification (tools/make-tiny-sd3.py, tools/make-sd3-references.py; `TinySd3Tests`, `Sd35MediumTests`; GPU 0 of the 3× RTX PRO 4500
machine, shared):

- Tiny random SD3 and SD3.5 pipelines (`~/models/sd3/tiny-random-sd3/{sd3,sd35}`: without q/k norms; with them and the second
  attention in blocks 0–1): both CLIP encoders (hidden states and pooled), T5, transformer, VAE decode and encode within 1e-4 of
  diffusers / transformers on CPU and Vulkan, from the diffusers folder, the original-name single file and the Q8_0 GGUF with
  companions (GGUF within 5e-3 of diffusers on the dequantized weights); guided 4-step txt2img above 40 dB in all 12 combinations;
  a `.slm` converted from the GGUF with companions holds them and generates the same image.
- SD3.5 Medium (diffusers folder, fp16 files, an ungated mirror of stabilityai/stable-diffusion-3.5-medium) on Vulkan against diffusers
  in f32 on CUDA, 28 steps, guidance 7, same latents: CLIP-L / CLIP-G hidden 1.3e-4 / 6e-4, pooled 2–4e-4, T5 5–11e-6, transformer
  1.4e-4, VAE 2.2e-4 relative RMS; images 46.6 dB (512) / 38.8 dB (1024), visually identical. city96's Q8_0 GGUF: transformer 1.5e-3
  from the fp16 reference; against diffusers running the dequantized GGUF transformer with the folder's encoders: 42.5 dB (512) / 29.4 dB (1024), visually identical (the Q8_0 products quantize the activations; the 28-step 1024 trajectory drifts).
- Speed (Vulkan, fp16 folder, warm, conditioning reused): 512×512 28 guided steps 2.8 s, 1024×1024 12.6 s (0.45 s per step for both
  rows); diffusers f32 on the same GPU ~1.1 s per step at 1024. First run compiles for 100–180 s without a precompiled `.slm`.

### Chroma

<a id="chroma"></a>
Chroma (2026-11-16): FLUX.1-schnell's layout without CLIP, with the "distilled guidance" approximator in place of the modulation
projections and embedders. Design:

- Canonical source `chroma`: the FLUX transformer vocabulary without `*_mod`, `time_in`, `vector_in`, `guidance_in`, plus
  `transformer.approximator.{in_proj, layers.{i}.in_layer|out_layer, norms.{i}.weight, out_proj}`; T5 under `text_encoder.` (its only
  text encoder, tokenizer under the canonical keys); family keys: T5 prompts of 512 tokens, the FLUX VAE scaling, static shift 3
  (Chroma1-HD's scheduler), 35 steps, guidance 5.
- `ChromaAdapter` reuses `FluxTransformerGraphBuilder`: with the approximator the modulation rows [3·single + 12·double + 2, D] come from
  the MLP over the sinusoidal timestep (16), guidance-0 (16) and row-index · 1000 (32, computed in f32 as diffusers does) channels, and
  the blocks slice their (shift, scale, gate) rows instead of projecting the conditioning vector; the T5 graph takes the prompt's key
  mask (`DiffusionGraphs.TokenMask`), the transformer a `DiffusionGraphs.ContextMask` (the prompt's tokens and the first padding token
  visible, `DiffusionConfigKeys.ContextMaskPadding` = 1) as a key bias of the joint attention.
- Masking follows the original Chroma code (and ComfyUI / stable-diffusion.cpp): padding keys excluded. diffusers' ChromaPipeline
  builds a float 0/1 mask, which `scaled_dot_product_attention` adds to the scores instead of masking (checked: none vs float mask
  differ, the boolean mask equals dropping the padding); the references use the boolean mask (`make-tiny-chroma.py`,
  `make-chroma-references.py`).

Verification (tools/make-tiny-chroma.py, tools/make-chroma-references.py; `TinyChromaTests`, `ChromaHdTests`):

- Tiny random Chroma (`~/models/chroma/tiny-random-chroma`): masked T5 (prompt rows), transformer, VAE within 1e-4 on CPU and
  Vulkan from the diffusers folder, the original-name single file and the Q8_0 GGUF with companions (5e-3); guided txt2img with a
  negative prompt above 40 dB in all 6 combinations.
- Chroma1-HD, silveroxides' Q8_0 GGUF with FLUX.1-schnell's T5 (sharded folder) and VAE as companions, on Vulkan against diffusers
  running the same files (dequantized GGUF transformer, f32 T5 / VAE, CUDA), 20 steps, guidance 4, negative prompt, same latents:
  T5 ≤ 3e-5, transformer 2.1e-3 relative RMS; images 46.3 dB (512) / 37.8 dB (1024).
- Speed (Vulkan, Q8_0, warm): 512×512 20 guided steps 12.8 s, 1024×1024 48 s (1.2 s per step and row); diffusers (GGUF dequantized on
  the fly, CUDA f32) 2.3 s / 7.7 s per guided step.

### Z-Image

<a id="z-image"></a>
Z-Image-Turbo (2026-11-16): a ~6B single-stream DiT conditioned on Qwen3-4B hidden states. Design:

- Canonical source `zimage`: `transformer.*` (fused `attention.qkv` per block of the `noise_refiner`, `context_refiner` and `layers`
  stacks, sandwich RMS norms, SwiGLU `ffn.w1|w2|w3`, the 4D-wide `mod` projections of the timestep embedding, `x_pad_token`,
  `cap_pad_token`, `cap_embedder`, `final.mod|linear`; diffusers' separate q/k/v joined lazily, the original / GGUF names mapped
  directly); the text encoder kept whole: its canonical decoder weights under `text_encoder.` and its own canonical metadata under
  `zimage.text_encoder_source.` (with its architecture), its tokenizer under the canonical keys; family keys: the Qwen3 chat template
  (`<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`, `enable_thinking=True` adds nothing), 512 prompt tokens, the
  second-to-last hidden states, shift 3, 9 steps, no guidance, the FLUX VAE scaling. Lumina-Image-2.0 GGUF files share the `lumina2`
  architecture id; Z-Image is told apart by its bare block modulation (`adaLN_modulation.0`).
- `ZImageAdapter`: the text graph is the existing decoder graph (`DecoderGraphBuilder.BuildLayerHiddenStates`: one padded prompt,
  causal packed attention, the hidden state entering a given layer; Qwen3 runs as it does for text generation). The transformer
  (`ZImageTransformerGraphBuilder`): image patches (features (row, column, channel)) padded to a multiple of 32 with the pad token;
  the caption rows (the fixed 512) with the prompt's tokens visible through `DiffusionGraphs.ContextMask` and the rest replaced by
  the caption pad token; the padded caption length c = 32·⌈n / 32⌉ is computed in the graph (ReduceSum, Ceil) and gives the key
  mask of the rows ≥ c and the image tokens' RoPE position (c + 1, row, column), so one compiled graph serves every prompt; 3-axis
  RoPE (32 + 48 + 48, θ 256) through the `Rope` op's sections and per-frequency divisors as for FLUX; tanh-gated modulation; the
  model's timestep 1 − σ and its negated output stay inside the graph. The down projections keep f32 activations in the integer-dot
  kernels of quantized weights: their inputs reach 10⁵ (the int8 path produced NaN).
- Core: prompt templates (`DiffusionConfigKeys.PromptTemplate`, the template's special tokens parsed, the prompt's not); `Reshape`
  keeps a fixed outer dimension with 0 (decoder code written for a symbolic token axis); a generator that runs out of device memory
  compiling the denoiser releases the text encoders and keeps releasing them after encoding.
- Companions: `ZImageCompanionAdapter` (roles `text-encoder`: any `decoder` source, a Qwen3-4B GGUF or the pipeline's `text_encoder`
  folder; `vae`); found beside the transformer (Qwen3 GGUF, 16-channel VAE) and in diffusers pipeline folders next to the
  transformer's folder (their `text_encoder` and `vae`). The Hugging Face importer finds a diffusers `text_encoder{N}` folder's
  tokenizer in `tokenizer{N}`.

Verification (tools/make-tiny-zimage.py, tools/make-zimage-references.py; `TinyZImageTests`, `ZImageTurboTests`,
`ZImageImageTests` in Studio.Tests):

- Tiny random Z-Image (`~/models/zimage/tiny-random-zimage`, 64×96: 24 image tokens padded to 32): prompt tokens equal transformers'
  chat-templated ids; the text encoder's hidden states (prompt rows), the transformer and the VAE within 1e-4 on the CPU (Vulkan
  2.5e-4: f16 attention products) from the diffusers folder and the original-name single file, the Q8_0 GGUF within 5e-3 (Vulkan) /
  3e-2 (CPU) of diffusers on the dequantized weights; 4-step txt2img above 40 dB in all 6 combinations.
- Z-Image-Turbo, unsloth's Q8_0 GGUF with the pipeline's Qwen3-4B `text_encoder` folder (bf16) and VAE as companions, against
  diffusers running the same files (dequantized GGUF transformer on CUDA, f32 text encoder): text encoder 1.4e-4, transformer 1.5e-3
  (Vulkan) / 9.5e-3 (CPU) relative RMS; images 49.6 dB (512) / 46.4 dB (1024), 9 steps from the same latents.
- Speed (Vulkan, Q8_0, warm): 512×512 9 steps 4.3 s, 1024×1024 14.6 s (1.6 s per step; the text encoder 8 GB bf16 + transformer 7.3 GB on the device); diffusers (GGUF dequantized on the fly, CUDA f32) 0.65 s / 2.5 s per step. Studio: the load panel shows the Qwen3-4B and VAE slots, fills them from the pipeline folder beside the GGUF folder, and the Image page generates (tiny pipeline and Z-Image-Turbo Q8_0 at 512×512).

### Qwen-Image

<a id="qwen-image"></a>
Qwen-Image (2026-11-16): a 20B dual-stream MMDiT conditioned on Qwen2.5-VL-7B hidden states, with Wan 2.1's causal VAE. Design:

- Canonical source `qwen_image`: the transformer in the FLUX transformer vocabulary (`transformer.double.{i}.{img,txt}_{mod, attn.q|k|v|proj|
  norm_q|norm_k, mlp.up|down}`, `img_in`, `txt_norm`, `txt_in`, `time_in`, `final.mod` with diffusers' (scale, shift) halves swapped,
  `final.linear`); the q / k / v projections stay separate (city96's Q4_K_M quantizes them with different types). The text encoder is kept
  whole as in Z-Image (`text_encoder.`, its metadata under `qwen_image.text_encoder_source.`; Qwen2.5-VL's vision tower is not used). The
  VAE is the Wan 2.1 layout (`vae.*` as for Wan, `qwen_image.vae.*` with the per-channel latent normalization); stand-alone VAE files open
  as `wan_autoencoder` components, in diffusers or original Wan names (`WanVaeOriginalNames`, ComfyUI's `qwen_image_vae.safetensors`).
  Family keys: the system-prompt template, 34 skipped template tokens, 512 prompt tokens, the exponential dynamic shift (0.5 to 0.9 between
  256 and 8192 image tokens) with the terminal stretch to 0.02, 50 steps, guidance 4.
- `QwenImageAdapter`: the text graph is the decoder graph with the final norm (`BuildLayerHiddenStates(..., finalNorm: true)`, transformers'
  `hidden_states[-1]`) over 34 + 512 rows; the transformer is `FluxTransformerGraphBuilder` without single-stream blocks, pooled embedding or
  guidance, with the RMS-normed text input, separate projections, the text key mask and centred RoPE positions (image rows and columns
  around 0, text token j at max(rows / 2, columns / 2) + j on all three axes, (16, 56, 56) dimensions, θ 10000); the VAE graphs are
  `WanVaeGraphBuilder`'s first-chunk graphs as image graphs (`BuildImageDecoder` / `BuildImageEncoder`).
- Core: `DiffusionConfigKeys.PromptSkip` (the generator drops the template's rows from the conditioning and the mask) and
  `DiffusionConfigKeys.GuidanceRenormalization` (true CFG rescaled per token to the conditional prediction's norm over channels and patch
  pixels, as diffusers' QwenImagePipeline). Attention takes f16 products only where the RMS norm scales bound the scores
  (max |norm_q| · max |norm_k| ≤ 50): Qwen-Image's first block scales queries and keys by up to 63 and 48 and lost 2 % of the transformer
  output in f16 (8.4e-3 with that block exact); FLUX and Chroma stay ≤ 5 everywhere. Qwen2.5-VL's slow tokenizer files (vocab.json and
  merges.txt only) are converted as transformers' Qwen2Converter does (NFC, the Qwen2 split, the added tokens of tokenizer_config.json).

Verification (tools/make-tiny-qwen-image.py, tools/make-qwen-image-references.py; `TinyQwenImageTests`, `QwenImageTests`,
`QwenImageImageTests` in Studio.Tests):

- Tiny random Qwen-Image (`~/models/qwen-image/tiny-random-qwen-image`, 64×96, non-square RoPE grid, random latent normalization): prompt
  tokens equal transformers'; text encoder (after the skipped tokens), transformer (masked padding), VAE decode and encode within 1e-4 / 1e-3
  (Vulkan) of diffusers from the diffusers folder, the ComfyUI-named single file and the Q8_0 GGUF with companions (GGUF within 5e-3 / 3e-2);
  guided 4-step txt2img above 40 dB in all 6 combinations.
- Qwen-Image, city96's Q4_K_M GGUF with the pipeline's Qwen2.5-VL text encoder (bf16) and VAE as companions, on Vulkan against diffusers running
  the same files (dequantized GGUF transformer on CUDA, f32 text encoder), 20 steps, true CFG 4, negative prompt " ", same latents: text
  encoder 4.6–6.4e-4, transformer 8.4e-3 relative RMS; images 30.9 dB (512) / 29.8 dB (1024). Qwen-Image-2512 (unsloth's Q4_K_M, same
  companions; its blocks 0, 52 and 58 exceed the f16 bound): 25.5 dB (1024), visually identical. Studio: the load panel shows the Qwen2.5-VL and
  VAE slots and fills them (with the Qwen2.5-VL-7B Q8_0 GGUF and ComfyUI's VAE beside the transformer), and the Image page generates.
- Speed (Vulkan, Q4_K_M, warm, conditioning reused; the 13 GB transformer and the 16 GB bf16 text encoder alternate on the 32 GB GPU):
  512×512 20 guided steps 34 s, 1024×1024 131 s (3.3 s per step and both rows); diffusers (GGUF dequantized on the fly, CUDA f32) 8.2 s per
  step at 1024.

### Qwen-Image 2.1

<a id="qwen-image-21"></a>
Qwen-Image 2.1 (2026-11-16, the most downloaded text-to-image family on the Hub at the time): a 7B single-stream DiT over [text, image]
conditioned on Qwen3-VL-8B, with a 64-channel 16× residual VAE that reads and writes RGBA. Design:

- Canonical source `qwen_image21`: `transformer.{img_in, txt_in.norm (the zero-centred scale + 1), txt_in.in_layer|out_layer, time_in.*,
  modulation, blocks.{i}.attn.q|k|v|o|norm_q|norm_k, blocks.{i}.mlp.gate|up|down, final.mod, final.linear}` (ComfyUI's / unsloth's fused
  `img_mlp.gate_up` split into row blocks, gate first); the Qwen3-VL text model kept whole (`text_encoder.`, the tokenizer from the
  pipeline's `processor/` folder); the VAE in the Wan names (`WanVaeConfig`, residual, 5 levels, separate decoder width). Family keys: the
  system-prompt template with its 14-token system turn skipped, 512 prompt tokens, an empty prompt read as " ", the Qwen-Image flow schedule,
  40 steps, no guidance; Turbo: the pipeline's `sample_sigmas` (8 steps; transformer-only files named `*turbo*`).
- `QwenImage21TransformerGraphBuilder`: one token per latent pixel; the text through the RMS norm and a GELU MLP; blocks with LayerNorm ·
  (1 + scale) and tanh gates from one shared modulation projection (text rows from t = 0, image rows from the step's t); block-causal
  attention as two attention ops: text rows causal over the text (row spans), image rows over all visible text and the whole image (key
  bias); SwiGLU with f32 activations in the down projection; the scale-only final norm. RoPE: text j at (j, j, j), image tokens at
  (n, centred row, centred column) with n the visible text tokens, computed in the graph from the context mask. The text graph is the decoder
  graph's last layer output before the final norm. The VAE graphs are the Wan image graphs, which now take and drop the alpha channel of
  RGBA VAEs (opaque alpha in, colour channels out).
- Core: `DiffusionConfigKeys.EmptyPrompt` (Qwen-Image 2.1: " "), `DiffusionConfigKeys.SampleSigmas` (pipeline noise levels before the shift
  for the default step count).

Verification (tools/make-tiny-qwen-image21.py, tools/make-qwen-image21-references.py; `TinyQwenImage21Tests`, `QwenImage21Tests`):

- Tiny random Qwen-Image 2.1 (64×96, 5-level RGBA VAE): prompt tokens equal transformers'; text encoder, transformer, VAE decode and encode
  within 1e-4 / 1e-3 (Vulkan) of diffusers from the diffusers folder, the ComfyUI single file and a Q8_0 GGUF without metadata (GGUF within
  5e-3 / 3e-2); guided 4-step txt2img above 40 dB in all 6 combinations.
- Qwen-Image 2.1, unsloth's Q8_0 GGUF with the pipeline's Qwen3-VL text encoder (bf16) and VAE as companions, on Vulkan against diffusers on
  the same files (dequantized GGUF transformer on CUDA, f32 text encoder; diffusers keeps the GGUF's BF16 norm scales undecoded, so the
  reference script dequantizes them first), 20 steps without guidance, same latents: text encoder 7.3–9.6e-4, transformer 1.4e-2 (random
  inputs); images 42.2 dB (512) / 37.4 dB (1024). Speed (Vulkan, warm): 1024×1024 20 steps 35.8 s (1.8 s per step), 512×512 10.6 s;
  diffusers (GGUF dequantized on the fly, CUDA f32) 2.8 s per step at 1024. Qwen-Image 2.1 Turbo (unsloth's Q8_0, its 8-step schedule from
  the file name): 34.5 dB (1024) against diffusers with the pipeline's `sample_sigmas`, 8 steps in 14.8 s.

### FLUX.2

<a id="flux-2"></a>
FLUX.2 Klein (2026-11-17): FLUX.1's MMDiT with shared modulations, SwiGLU, 4-axis RoPE and a Qwen3 text encoder, on 128-channel latents.

- Canonical source `flux2`: the FLUX transformer vocabulary (original names map 1:1; diffusers' q / k / v joined) plus `transformer.mod_img`,
  `mod_txt`, `mod_single` (the shared `double_stream_modulation_img|txt` and `single_stream_modulation` projections); the Qwen3 text model kept
  whole; the 32-channel KL VAE with `vae.bn.running_mean|running_var`. Family keys: the Qwen3 chat template with thinking disabled
  (`<think>\n\n</think>\n\n` after the assistant turn), 512 prompt tokens, the hidden states entering layers 9, 18 and 27 concatenated per
  token, FLUX.2's empirical flow shift (`DiffusionConfigKeys.EmpiricalShift`), distilled (`is_distilled` / file names without `base`): 4 steps
  without guidance.
- `Flux2Adapter`: `FluxTransformerGraphBuilder` with `SharedModulation`, `SwiGlu` and `TextPositionAxis` 3 (text j at (0, 0, 0, j), image
  tokens at (0, row, column, 0), 4 × 32 dimensions, θ 2000; `AxialRope` takes four axes); the text graph reads every one of the 512 rows (the
  pipeline passes no mask to the transformer) and gets transformers' padding mask as row spans from `DiffusionGraphs.TokenMask`, so the padding
  rows attend to the prompt only; the VAE graphs unpatchify / patchify the latents 2×2 and apply the batch-norm statistics
  (`AutoencoderHyperParameters.LatentPatch`).
- Root-cause fix: Vulkan row reductions of a rank-1 tensor launched one row per element and wrote past the one-element output (the
  mask sum above); a rank-1 input is now one row (regression test `RowOpTests.RowReduceOfAVector`).

Verification (tools/make-tiny-flux2.py, tools/make-flux2-references.py; `TinyFlux2Tests`, `Flux2KleinTests`):

- Tiny random FLUX.2 Klein (64×96): prompt tokens equal transformers'; text encoder (all 512 rows), transformer, VAE decode and encode within
  1e-4 / 1e-3 (Vulkan) of diffusers from the diffusers folder, the original-name single file and a Q8_0 GGUF (5e-3 / 3e-2); 4-step txt2img
  above 40 dB in all 6 combinations.
- FLUX.2 Klein 4B, unsloth's Q8_0 GGUF with the pipeline's Qwen3-4B text encoder (bf16) and VAE as companions, on Vulkan against diffusers on
  the same files (dequantized GGUF transformer on CUDA, f32 text encoder), 4 steps, same latents: text encoder 4.5e-4 / 1.3e-3, transformer
  1.6e-3; images 40.1 dB (512) / 41.3 dB (1024). Speed (Vulkan, warm): 1024×1024 4 steps in 3.4 s, 512×512 in 0.8 s.

FLUX.2 Dev (2026-11-17): the same transformer (8 dual- and 48 single-stream blocks, 6144 wide) with the guidance embedding of a
guidance-distilled model, conditioned on Mistral Small 3.2 24B. FLUX.2 Dev's `text_encoder` folder holds exactly Mistral-Small-3.2-24B-Instruct-2506
(the tensors hash the same; Mistral Small 3.1 differs), so any GGUF of that model serves as the companion.

- Recognized by the guidance embedding (`transformer.guidance_in`; Klein has none): the Mistral template of the pipeline
  (`<s>[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][INST]{prompt}[/INST]`, its system message, right padding with `<pad>` to 512 tokens), the hidden states
  entering layers 10, 20 and 30, 50 steps with the embedded guidance 4 and no classifier-free guidance; companions: a `llama` / `mistral3`
  GGUF 5120 wide or a `mistral3` folder.
- Mistral's hidden states carry outlier channels: with int8-quantized activations in the Q8_0 matrix products the text encoder was 5.7e-2 away
  (the padding rows, which the transformer reads, 10× worse than the prompt's), and the 1024 image 21 dB. The diffusion text graph now keeps
  f32 activations where the family asks for it (`GraphBuilder.F32MatMulActivations`, `flux2.text_encoder.f32_activations`): 4.8e-5.
- Verification (tools/make-flux2-dev-references.py; `Flux2DevTests`): unsloth's FLUX.2-dev Q4_K_M GGUF (20 GB) with unsloth's
  Mistral-Small-3.2-24B-Instruct-2506 Q8_0 GGUF and the pipeline's VAE as companions, on Vulkan against diffusers on the same files (the
  dequantized GGUF transformer on CUDA, the text encoder dequantized to f32 by transformers on the CPU), 20 steps, guidance 4, same latents:
  prompt tokens equal the pipeline's processor; text encoder 3.1–4.8e-5 (all 512 rows), transformer 1.1e-3; images 40.0 dB (512) / 49.7 dB
  (1024). Speed (Vulkan, one 32 GB GPU; the 20 GB transformer and the 25 GB text encoder alternate): 1024×1024 20 steps in 73 s (3.6 s per step),
  512×512 in 21 s; diffusers (GGUF dequantized on the fly, CUDA f32) 14 s per step at 1024.

Editing (2026-11-17): FLUX.2 (Klein and Dev) and FLUX.1 Kontext take reference images (`ImageGenerationRequest.ReferenceImages`).

- Core contract: the denoiser component's `DiffusionConfigKeys.ReferenceImages` (how many), the graph dimension `DiffusionGraphs.References`
  and the input `DiffusionGraphs.ReferenceLatent` [R, C, h, w]; `LatentDiffusionGenerator` resizes each reference to the output size (the output
  size defaults to the first reference's, rounded to the token size), encodes it with the VAE and passes the latents to every denoiser
  evaluation (both rows of a guided step). `ImageGenerationDefaults.ReferenceImages` tells front ends that a model edits.
- `FluxTransformerGraphBuilder`: the reference tokens follow the image's in the image stream (same `img_in`, no noise, the step's modulation),
  at the first position axis `reference_index_base` + `reference_index_step` · i (FLUX.2: 10 + 10 i as `Flux2Pipeline._prepare_image_ids`;
  Kontext: 1); only the image's tokens are projected out.
- The pipelines resize references by their own rules (FLUX.2: to at most 1024² and multiples of 16; Kontext: to the preferred resolution of the
  aspect ratio); Sharplight resizes them to the output size, which is the same when the reference has the output's size.
- Verification: the tiny FLUX.2 Klein pipeline with one reference against `Flux2KleinPipeline(image=[…])` from the same noise above 40 dB on CPU
  and Vulkan (`TinyFlux2Tests.EditMatchesDiffusers`). FLUX.1 Kontext dev (QuantStack's Q8_0 GGUF, recognized by its name, with the FLUX.1
  companions CLIP-L, T5-XXL Q8_0 and the VAE; tools/make-flux-kontext-references.py, `FluxKontextTests`): the transformer with a reference
  3.0e-4 relative RMS from diffusers; an edit at 1024 ("turn the horse into a zebra", 20 steps, embedded guidance 2.5, same latents) 23.9 dB
  from `FluxKontextPipeline` on the same files, the same picture (the zebra's stripe edges drift apart; 14 dB from the input), 45 s warm.
- Studio: the Image page shows an "Image to edit" input when the loaded model edits (`ImageGenerationDefaults.ReferenceImages`), hides image to
  image and inpainting while a picture is set, and keeps the picture's size (`ImageEditModeTests` with the tiny FLUX.2 pipeline).
- GGUF text encoders (2026-11-17): the encoders of Z-Image and FLUX.2 Klein 4B are exactly Qwen/Qwen3-4B, Krea 2's exactly
  Qwen/Qwen3-VL-4B-Instruct (tensor hashes), so unsloth's Q8_0 GGUFs serve as companions: against the pipelines' encoders 5.7e-3 (Z-Image),
  1.2e-2 / 2.0e-2 (Klein, all 512 rows), 1.3e-2 (Krea 2), Qwen-Image with Qwen2.5-VL-7B Q8_0 1.3e-2 (`GgufTextEncoderMatches*`). Keeping f32
  activations changed none of these materially (it does for Mistral Small 3.2 under FLUX.2 Dev, above), so only FLUX.2 Dev keeps them;
  FLUX's T5 graph always did.

### Krea 2

<a id="krea-2"></a>
Krea 2 (2026-11-17, the most downloaded text-to-image release on the Hub at the time; Krea 2 Community License, open weights): a 13B
single-stream DiT over [text, image] conditioned on twelve tapped layers of Qwen3-VL-4B, with the Qwen-Image (Wan 2.1) VAE.

- Canonical source `krea2`: `transformer.{img_in, time_in.in_layer|out_layer, time_mod, txt_in.norm|in_layer|out_layer, text_fusion.{layerwise|refiner}.{i}.*,
  text_fusion.projector, blocks.{i}.{mod [6, D], norm1, norm2, attn.q|k|v|gate|o|norm_q|norm_k, mlp.gate|up|down}, final.mod [2, D], final.norm, final.linear}`
  from the original Krea names (`first`, `tmlp`, `tproj`, `txtmlp`, `txtfusion`, `blocks.{i}.attn.wq|...|qknorm`, `prenorm` / `postnorm`, `mod.lin`, `last.*`)
  or diffusers' `Krea2Transformer2DModel` names; every norm scale is zero-centred and stored + 1. The Qwen3-VL text model kept whole (`Qwen3VLModel`'s bare
  `language_model.` names are now mapped too). Family keys: the system-prompt template with its 34-token system turn skipped, 512 prompt tokens, the
  pipeline's `text_encoder_select_layers` (2, 5, …, 35; transformer-only files: every (layers / 12)-th layer ending one before the last), the
  exponential shift (μ from the image tokens between 0.5 at 256 and 1.15 at 6400; the distilled Turbo's fixed μ = 1.15 as a dynamic shift with equal
  bounds), Turbo: 8 steps without guidance, Raw: 28 steps with guidance 5.5 (diffusers' Krea convention cond + 4.5 · (cond − uncond) is the usual
  scale 1 + 4.5). vantagewithai's GGUF files carry two extra 6144 × 6144 tensors (`last.up` / `last.down`, an embedded picture described by `egg_*`
  metadata) that no implementation reads; they are skipped.
- `Krea2TransformerGraphBuilder`: the text fusion first (two blocks across the 12 tapped layers of each token as one batched `Attention` with
  `sequence_rows` = `sequence_keys` = 12, the projector over the layer axis as a linear map, two refiner blocks across the tokens with the padding as a
  key bias), then the zero-centred RMS norm and the tanh-GELU MLP into the model width; 28 blocks over [text, image] with RMS norms modulated by the shared
  time modulation plus each block's table, grouped-query attention (48 query / 12 key-value heads) with q / k RMS norms, interleaved 3-axis RoPE (32 + 48 +
  48 dims, θ 1000; text at the origin, image tokens at (0, row, column)) and a sigmoid output gate, SwiGLU; the final norm modulated by the time embedding
  plus a table. Image tokens are 2×2 patches of the 16-channel latents. The text graph is the decoder graph's hidden states entering the 12 layers,
  concatenated per token.
- Prompt layout: the pipeline pads the system turn and the prompt and appends the assistant turn after the padding (its positions continue after the
  prompt); Sharplight tokenizes the assistant turn right after the prompt and pads after it. The valid rows get the same hidden states, and the
  transformer gives text rows no positions and masks the padding, so the result is the same; only prompts longer than 507 tokens differ (the
  pipeline keeps the assistant turn, Sharplight cuts at 546 tokens).

Verification (tools/make-tiny-krea2.py, tools/make-krea2-references.py; `TinyKrea2Tests`, `Krea2Tests`, `Krea2ImageTests` in Studio.Tests):

- Tiny random Krea 2 (64×96, GQA in both the blocks and the text fusion, 6-layer Qwen3-VL tapped at 1, 3, 5): prompt tokens equal the pipeline's valid
  tokens; text encoder, transformer (masked padding), VAE decode and encode within 1e-4 / 1e-3 (Vulkan) of diffusers from the diffusers folder, the
  original-name single file and a Q8_0 GGUF (GGUF within 5e-3 / 3e-2); guided 4-step txt2img above 40 dB in all 6 combinations.
- Krea 2 Turbo, realrebelai's Q8_0 GGUF (13.6 GB) with the Turbo pipeline's Qwen3-VL-4B text encoder (bf16) and VAE as companions, on Vulkan against
  diffusers on the same files (dequantized GGUF transformer on CUDA, f32 text encoder), 8 distilled steps, same latents: text encoder 3.3–3.8e-4,
  transformer 5.7e-3 relative RMS (random inputs at 512); images 26.9 dB (512) / 34.1 dB (1024), visually identical. Speed (Vulkan, warm, conditioning
  reused): 1024×1024 8 steps in 29.9 s (about 3.6 s per step), 512×512 in 8.6 s; diffusers (GGUF dequantized on the fly, CUDA f32) 5.7 s per step at
  1024. Studio: the load panel shows the Qwen3-VL-4B and VAE slots, fills them from the pipeline folder beside the GGUF's folder, and the Image page
  generates 1024×1024.

### SD editing (InstructPix2Pix and the inpainting UNets)

<a id="sd-editing"></a>
InstructPix2Pix, the SD 1.5 inpainting UNet and the SDXL inpainting UNet (2026-11-18) are the SD UNets with more input channels than they
predict: 8 (noisy latents + the input image's latents), 9 (noisy latents, the latent-resolution mask, the masked image's latents).

- Core: `UNetHyperParameters.ConditionChannels` (input minus output channels); the UNet graph takes the extra channels as the optional
  `condition_latent` input (`DiffusionGraphs.ConditionLatent`) and concatenates them to `latent` inside the graph, so the `.slm` keeps the
  contract; the denoiser component says what they carry (`DiffusionConfigKeys.ConditionMode`: `image` for 4 extra channels, `inpaint` for 5)
  and the model carries the default image guidance scale 1.5 (`imageGuidanceScale`) and the VAE's scaling factor.
- InstructPix2Pix: the request's `Image` is the picture and the prompt the instruction (no mask); the run starts from noise (as diffusers: the
  strength does not apply), the image's latents enter unscaled (the VAE mode, not its scaled mean), and a guided step evaluates three rows
  (instruction and image, empty prompt and image, empty prompt and zeros) combined as `uncond + gs · (text − image) + igs · (image − uncond)`.
  `ImageGenerationOptions.ImageGuidanceScale` (default 1.5; below 1 disables guidance) and `ImageGenerationDefaults.ImageGuidanceScale` expose it.
  A three-row step is one denoiser run (the denoiser's batch bound is 3 for image-conditioned UNets). Vulkan once gave wrong results for
  batches of three and more (found while verifying): the convs' split-K workspace was sized over the batches that split only (one and two
  rows for the SD UNets), so a larger batch running unsplit through it wrote past it and overwrote the time embedding; it now holds every
  batch's partials (`ConvMatrixTests.SplitKAcrossBatches`, `TinyUNetBatchTests`, the three-row case of `SdEditTests` on Vulkan).
- Inpainting UNets: `Image` and `Mask` as for the 4-channel models, but the UNet sees the mask and the masked image (grey where the mask is
  set, as diffusers' `image * (mask < 0.5)` in [-1, 1]), so there is no re-imposing of the known part after each step (diffusers does that
  only for 4-channel UNets) and a strength of 1 starts from pure noise.

Verification (tools/make-sd-edit-references.py: float32 diffusers on CUDA, Euler for InstructPix2Pix (its ancestral scheduler draws new noise
every step) and DDIM for the SD 1.5 inpainting model, shared initial noise, 512×512, 20 steps, the VAE posterior taken at its mode;
`SdEditTests`): the UNet with the extra channels 2.2e-4 relative RMS on the CPU and on Vulkan, for InstructPix2Pix and both inpainting
models; the VAE encoder against the mode of the posterior (InstructPix2Pix's image latents) within 5e-3; whole edits on Vulkan: InstructPix2Pix
**59.7 dB**, SD 1.5 inpainting **56.3 dB** and SDXL inpainting (diffusers/stable-diffusion-xl-1.0-inpainting-0.1, Euler, 512×512) **40.5 dB**. The `.slm` round trip (256×256,
Vulkan) generates the same bytes as the folder for both. Studio's Image page shows the edit input and an "Image guidance" parameter for
InstructPix2Pix-style models (`ImageEditModeTests`).

### SDXL refiner

<a id="sdxl-refiner"></a>
stabilityai/stable-diffusion-xl-refiner-1.0 (2026-11-18) is an SDXL UNet (384 / 768 / 1536 channels, four transformer blocks per level) conditioned
on OpenCLIP bigG alone and on an aesthetic score instead of the target size.

- Import: a diffusers folder without `text_encoder/` but with `text_encoder_2/` and `tokenizer_2/` puts the bigG encoder in the first encoder's
  place (`text_encoder.*`, with its `projection.weight`), as SDXL's second encoder: the penultimate layer without the final norm, the pooled
  embedding from the projection. The text-encode graph then outputs the pooled embedding itself.
- Size conditions: the UNet's added conditioning takes `class_embedding_input` = pooled width + conditions × `addition_time_dim`, so the adapter
  derives the number of conditions from the pooled projection's width (SDXL 2816 = 1280 + 6 · 256, the refiner 2560 = 1280 + 5 · 256;
  `UNetHyperParameters.SizeConditions`, nothing new stored in the `.slm`). With five the generator passes `[height, width, 0, 0, score]` per row:
  the negative prompt's row 2.5, the prompt's 6 (diffusers' `negative_aesthetic_score` / `aesthetic_score`; `ImageGenerationOptions.AestheticScore`,
  `NegativeAestheticScore`, `ImageGenerationDefaults.AestheticScore`).
- Ensemble: `ImageGenerationOptions.Refiner` (another latent-diffusion generator, e.g. the refiner's) and `RefinerStart` (default 0.8). The
  first generator runs its schedule down to the switch timestep `round(T − start · T)` (diffusers' `denoising_end`: the timesteps at or above it),
  hands its latents to the refiner, which runs the timesteps of its own schedule below it (`denoising_start`) on its own text conditioning and
  decodes with its VAE. The steps of both stages are reported as one run. The refiner alone does image to image as any SDXL model (diffusers'
  default strength 0.3).
- Studio: the Image page offers every other resident image-generation model as the refiner of the chosen one, with the "Refiner switch"
  parameter (`ImageRefinerTests`).

Verification (tools/make-sdxl-refiner-references.py: diffusers' StableDiffusionXLPipeline with `denoising_end` and StableDiffusionXLImg2ImgPipeline
with `denoising_start`, the fp16 files upcast to f32 on CUDA, Euler, 1024×1024, 20 steps cut at 0.8, guidance 5, the same initial noise;
`SdxlRefinerTests`): bigG hidden states 5.7e-4 and pooled embedding 1.9e-4 relative RMS, the refiner UNet (two rows, both scores) 4.4e-5 on
Vulkan, the whole base + refiner image on Vulkan **48.3 dB**. Not checked: the original single file (`sd_xl_refiner_1.0.safetensors`).

### Qwen-Image-Edit

<a id="qwen-image-edit"></a>
Qwen-Image-Edit (2026-11-18; `QwenImageEditPlusPipeline` for -2509, -2511 and FireRed-Image-Edit, `QwenImageEditPipeline` for the first
Qwen-Image-Edit) runs the Qwen-Image transformer (section above) with the reference images in two places:

- The language model reads them. The Qwen2.5-VL text encoder keeps its vision tower (`vision_encode` graph in the text-encoder component; the
  weights were always kept with the encoder, they were just unused) and its prompt is the edit template (64 skipped tokens) followed by
  `Picture n: <|vision_start|><|image_pad|><|vision_end|>` per image and the instruction; each image is resized to about 384 · 384 pixels at
  its aspect ratio (sides multiples of 32, Lanczos as diffusers' `VaeImageProcessor`; the first Edit: 1024 · 1024), preprocessed by the vision
  preprocessor (smart resize to multiples of 28, windowed attention) and its merged-token embeddings replace the placeholders' rows;
  the M-RoPE positions come from `Qwen35Multimodal` (text positions advance by one, an image by max(rows, columns) of its token grid).
  `DecoderGraphBuilder.BuildLayerHiddenStates(imageRows: true)` takes `positions`, `embeddings` and `embedding_mask`; the generator pads the
  prompt to 64 + 1024 rows (the first Edit 1536) and masks the padding as for text-to-image. The negative prompt (true CFG) sees the images too.
- The transformer sees their latents. The VAE-encoded references (normalized, resized to the output's size) follow the image's tokens with
  frame index 1, 2, 3 on the first RoPE axis (the existing reference mechanism of FLUX.1 Kontext and FLUX.2); -2511's `zero_cond_t`
  modulates the reference tokens' image stream at timestep 0 (`FluxHyperParameters.ZeroConditionTimestep`: a second evaluation of the timestep
  embedding at 0 for the image modulations, not the final one, and the reference rows split off for each modulation and gate). References
  of other sizes than the output are resized to it; diffusers encodes each at about one megapixel with its own aspect ratio, so the two agree
  when the references share the output's aspect ratio.
- Output size: when the request gives none, about one megapixel at the last reference image's aspect ratio (`DiffusionConfigKeys.ReferenceArea`,
  diffusers' `calculate_dimensions`). True CFG with the norm rescaling, 50 steps, guidance 4, the exponential dynamic shift (max length 8192).
- Importers: the diffusers folder's pipeline class and `zero_cond_t` pick the variant; a transformer-only file takes it from the marker tensor
  of the -2511 GGUF files (`__index_timestep_zero__`, skipped as a weight) or its file name. Metadata `qwen_image.edit.*` and
  `qwen_image.transformer.{max_references, reference_index_base, reference_index_step, zero_cond_t}` carry it into the `.slm`.

Verification (tools/make-tiny-qwen-image-edit.py, tools/make-qwen-image-edit-references.py; `TinyQwenImageEditTests`, `QwenImageEditTests`):

- Tiny random pipelines (output 64×96, references at the output size, condition pictures at the real 384 · 384 area; "edit-2509" and
  "edit-2511"): the transformer with one and two references against diffusers 1e-4 (CPU) / 1e-3 (Vulkan) relative RMS, the Q8_0 GGUF
  (with the -2511 marker tensor) within 3e-2; whole edits with one and two images **58 to 59 dB** (diffusers folder) and 56 to 59 dB (Q8_0 GGUF),
  on the CPU and on Vulkan.
- Qwen-Image-Edit-2511, unsloth's Q4_K_M GGUF with the pipeline's text encoder (bf16) and VAE as companions, on Vulkan against diffusers running
  the same files (dequantized GGUF transformer on CUDA, f32 text encoder), 512×384, 20 steps, true CFG 4, negative prompt " ", same latents,
  640×480 input pictures: one picture **40.3 dB**, two pictures **26.4 dB**. The language model's rows are sensitive to the pixels it reads: the
  vision tower alone matches transformers to 2.5e-5 relative RMS on the CPU (4.4e-3 on Vulkan) on identical pixels, but a few gray levels of
  resampling difference (PIL's Lanczos for the pipeline's resize, torch's bicubic for the processor's) move its embeddings by about 4 % and the
  text encoder's image rows by far more; diffusers itself, with PIL's bicubic instead of Lanczos for the pictures the language model reads, moves
  its own result by 45.6 dB (one picture) and 24.3 dB (two), the same size as the difference above, which is why the thresholds are 35 / 22 dB.
  Speed on Vulkan (Q4_K_M, the 13 GB transformer and 16 GB text encoder alternate on the 32 GB GPU): 74 s for one picture and 97 s for two
  (including loading, conditioning and 40 transformer evaluations at 512×384).
- Not verified numerically: the first Qwen-Image-Edit (`QwenImageEditPipeline`: one picture read at 1024 · 1024 pixels, no "Picture n" label)
  and FireRed-Image-Edit (the same pipeline as -2509 per its model index); both go through the code above (the first Edit with 1536 prompt rows),
  and -2509 through the tiny pipeline and the same transformer.

### LoRA

<a id="lora"></a>
LoRAs are merged at load (2026-11-16): a LoRA file is an auxiliary source (role `lora`, `lora:2`, ...; `lora@0.8` for strength 0.8) whose
`FormatData` is an `IWeightPatch`; `WeightPatches.Merge` (Core, before any adapter) replaces the targeted canonical weights with
W + s · α / r · up · down, computed when the weight is read (quantized weights are decoded and re-encoded as Q8_0 where the rows are multiples of 32, f16 otherwise). `DiffusionLoraPatch`
(Import.Diffusers) maps modules through the importer's own name mappings: kohya names are re-dotted by known multi-word names
(`KohyaNames`), SDXL's SGM UNet names mapped as diffusers' `_maybe_map_sgm_blocks_to_diffusers`; diffusers / PEFT names go through
`DiffusersNames` (UNet, CLIP), `FluxNames` (q / k / v and the single blocks' MLP input as row blocks of the fused projections) or
`QwenImageNames`. A module that matches no weight fails naming the module and the model family.

Verification (tools/make-tiny-lora.py, `TinyLoraTests`): random rank-4 LoRAs (α 8, strength 0.8) on the tiny SD 1.5, SDXL and FLUX.1-dev
pipelines against diffusers' `load_lora_weights` from the same noise: SD 1.5 kohya and PEFT (UNet attention / MLP, text encoder) 82 dB
(CPU) / 76 dB (Vulkan); SDXL kohya (SGM names, both text encoders) and PEFT 44 / 41 dB; FLUX kohya (original names, fused q/k/v) and PEFT
81–85 / 75 dB; the unadapted image is 11–14 dB away.

Krea 2 LoRAs (2026-11-17): diffusers / PEFT names (`transformer.transformer_blocks.{i}.attn.to_q`, `text_fusion.*`, as ComfyUI's Krea 2 style
LoRAs) and the original Krea names map through `Krea2Names`. A LoRA on every linear of a quantized transformer used to turn the merged weights
into f16 (Krea 2 Q8_0: 26 GB, more than the GPU); merged quantized weights are now re-encoded as Q8_0 (`Q8Blocks`) where the rows are
multiples of 32. ComfyUI's `krea2_darkbrush.safetensors` (rank 32, every linear incl. the text fusion) on realrebelai's Q8_0 GGUF at 1024, 8 steps,
against diffusers' `load_lora_weights` on the same files: 23.3 dB, the same picture (the brush texture keeps the PSNR low); 7.8 dB from the
image without the LoRA (`Krea2Tests.LoraMatchesDiffusers`).

SD3 / SD3.5, Z-Image and FLUX.2 LoRAs (2026-12-02, #18): diffusers / PEFT names (`transformer.transformer_blocks.{i}.attn.to_q`, ...; q / k / v
as row blocks of the fused projections, diffusers' (scale, shift) rows of SD3's `norm_out` and last `norm1_context` and of FLUX.2's `norm_out`
swapped into the canonical (shift, scale)) and the original names of kohya / ComfyUI files (Stability's MMDiT `joint_blocks.{i}.x_block.attn.qkv`,
Z-Image's `layers.{i}.attention.qkv`, Black Forest Labs' FLUX.2 names with the shared `double_stream_modulation_*.lin`) map through `Sd3Names`,
`ZImageNames` and `Flux2Names`. Verification (tools/make-tiny-lora.py `--families sd3 zimage flux2`, `TinyLoraTests`): random rank-4 LoRAs at
strength 0.8 on the tiny SD3.5 (MMDiT-X with the second attention, q/k norms; transformer and CLIP-L), Z-Image (all three stacks, attention,
FFN, modulation) and FLUX.2 Klein pipelines against diffusers' `load_lora_weights`: SD3.5 83.8 dB (CPU) / 68.5 dB (CUDA), Z-Image 79.3 / 67.5,
FLUX.2 81.2 / 75.0-78.7; the unadapted images are 8-15 dB away. diffusers reads the Z-Image and FLUX.2 kohya files itself (its FLUX.2 converter
drops modulation modules, so that file has none); it does not read kohya files in SD3's MMDiT names, so that file's reference is the PEFT
image (the same matrices, fused q/k/v and the (shift, scale) order written by the script).

Real LoRAs (2026-12-02, #719; tools/make-transformer-lora-references.py: diffusers' pipelines in f32 on CUDA (no TF32, model CPU offload),
`load_lora_weights` at strength 1, the same noise; `RealLoraTests` on CUDA, the image without the LoRA 9.6-15.2 dB away):

| LoRA | Base | Names | Setting | PSNR |
|---|---|---|---|---|
| bean980310/Tomboy_for_SD3.5_Medium_test (epoch 5, rank 16, α 32) | SD3.5 Medium diffusers folder (fp16) | kohya / sd-scripts MMDiT (`lora_unet_joint_blocks_*`, x / context blocks, MMDiT-X `attn2`) | 768², 20 steps, guidance 4.5 | **39.8 dB** |
| AlekseyCalvin/Mayakovsky_Posters_SD3.5-M_rank16 (`MayakArtIV`) | SD3.5 Medium diffusers folder | ai-toolkit: diffusers transformer names plus CLIP-L / CLIP-G modules as `lora_te1.` / `lora_te2.` with dotted names | 768², 20 steps, guidance 4.5 | **41.6 dB** |
| tarn59/pixel_art_style_lora_z_image_turbo (rank 32) | Z-Image-Turbo F16 GGUF + text encoder / VAE companions | ComfyUI / ai-toolkit (`diffusion_model.layers.{i}.attention.to_q`, q / k / v onto the GGUF's fused qkv, adaLN) | 768², 9 steps | **38.5 dB** |
| Limbicnation/pixel-art-lora `pytorch_lora_weights.safetensors` (rank 64) | FLUX.2 Klein 4B diffusers folder | diffusers / PEFT (`transformer.` + modulation, `to_qkv_mlp_proj`, embedders) | 512², 4 steps | **46.6 dB** |
| the same, `pytorch_lora_weights.comfyui.safetensors` | FLUX.2 Klein 4B diffusers folder | the same names without `transformer.` (diffusers cannot read it) | as above | **46.6 dB** |

Two differences from diffusers that the references work around (flags of the script): diffusers has no converter for SD3 kohya files
(the Tomboy file loads nothing there; `--convert-sd3-kohya` writes the diffusers names: q / k / v split, α / r folded, the last context
block's adaLN rows swapped), and it ignores ai-toolkit's `lora_te1.` / `lora_te2.` modules (`--rename lora_te1.=text_encoder.
lora_te2.=text_encoder_2.`; before #719 Sharplight refused them). PEFT metadata: the Klein LoRA's `lora_adapter_metadata` declares rsLoRA
(α 128, r 64), which diffusers applies as 128 / √64 = 16 and gets a black, noisy image; Sharplight ignores the metadata as ComfyUI does
(strength 1 = up · down, the image the model card shows; its ComfyUI strengths are 0.85-1.4), so that reference loads the bare tensors
(`--no-metadata`).

PEFT adapter metadata (decision of #770): Sharplight keeps ignoring `lora_adapter_metadata` (`lora_alpha`, `r`, `use_rslora`, `alpha_pattern`,
`rank_pattern`), as ComfyUI does; only `.alpha` tensors (kohya, LyCORIS, ai-toolkit) scale a module, and a PEFT file merges as strength · up · down.
Why: the LoRA ecosystem's strengths (model cards, workflows) are ComfyUI strengths, and the one real file with metadata we have (the Klein LoRA
above) only gives its intended picture with the metadata ignored. Honouring `lora_alpha` alone would still double it (128 / 64), and honouring
rsLoRA makes it 16× and unusable. The cost: diffusers-trained files whose metadata declares α ≠ r (no rsLoRA) come out weaker or stronger than in
diffusers by α / r; give that factor in the strength (`lora@<α / r>`) to match diffusers. Files trained with diffusers' scripts' default (α = r)
are unaffected. `TinyLoraTests.PeftAdapterMetadata*` pin it: rsLoRA metadata (α 128 on rank 4, 64× in diffusers) added to the tiny FLUX.2 PEFT
LoRA leaves every module's factor at 1 and gives the reference image written without metadata.

### LyCORIS and DoRA LoRAs

<a id="lycoris"></a>
LyCORIS and DoRA files (2026-11-26) load like plain LoRAs (role `lora[@scale]`, merged at load, kohya / LyCORIS names and PEFT / diffusers names):
every module becomes a dense weight difference ΔW (`LoraDelta`, Import.Diffusers) added as W + s · α / r · ΔW, with

- LoCon: `lora_down` / `lora_up` on convolutions (as before), plus LyCORIS' Tucker core `lora_mid` (the 1×1 down matrix spread over the kernel,
  as ComfyUI and LyCORIS rebuild it);
- LoHa: (w1a · w1b) ⊙ (w2a · w2b) (`hada_w1_a` ... `hada_w2_b`), the convolutions' Tucker form with `hada_t1` / `hada_t2`
  (`einsum('i j k l, j r, i p -> p r k l')`), α / r with r the rank of w1b;
- LoKr: kron(w1, w2) with either factor stored whole or as a product (`lokr_w1`, `lokr_w1_a/b`, `lokr_w2`, `lokr_w2_a/b`, `lokr_t2`), α divided by
  the decomposed factor's rank and not applied when both factors are whole (LyCORIS writes α = rank there);
- full differences (`diff`);
- DoRA: a LoRA module with a magnitude (`dora_scale` [out, 1] or [1, in], PEFT's `lora_magnitude_vector`): the merged weight is
  m · (W + s · α / r · ΔW) / ‖W + s · α / r · ΔW‖ per output row (per input column for [1, in] magnitudes), PEFT's merge; the strength scales the
  difference inside the norm (PEFT's `set_scale`; ComfyUI blends the renormalized weight instead, the same at strength 1).

Bias differences (`diff_b`) are ignored, as before. Verification (tools/make-tiny-lycoris.py, `TinyLycorisTests`): random LoCon, LoHa and LoKr
(Tucker cores on the 3×3 residual convolutions) and DoRA adapters of the tiny SD 1.x UNet (attention projections and residual convolutions) made
with PEFT, written in kohya / LyCORIS names (DoRA also in PEFT's), loaded at strength 0.8 against PEFT's `merge_and_unload` at that strength:
the merged weights within 8e-8 relative RMS (f32), the images **80.6 to 89 dB** (or bit-identical) on the CPU, Vulkan and CUDA, 11 to 20 dB
away from the unadapted image. Not checked: a published LyCORIS / DoRA file of a real model (the merge is per module and shape-checked; the
module names are those of the plain LoRAs).

### TAESD

<a id="taesd"></a>
The tiny autoencoders by madebyollin (2026-11-26: taesd and taesdxl for the 4-channel SD 1.x / 2.x / XL latents, taesd3 for SD3's and taef1 for
FLUX.1's 16-channel latents) are an add-on: the auxiliary role `tiny-vae` (a diffusers `AutoencoderTiny` folder or file, or the original
`taesd_decoder.safetensors` with `taesd_encoder.safetensors` beside it) adds the `tiny-vae` component beside the model's VAE.

- Core: `DiffusionAddOns` merges the add-on's namespaced weights (`tiny_vae.*`) and metadata (`tiny_autoencoder.*`) into the primary source (the
  companion adapters of transformer-only checkpoints pass it through), so a rebuild for another size and a `.slm` package keep it;
  `TinyAutoencoderGraphBuilder` builds `tiny_vae_decode` / `tiny_vae_encode` with the VAE graphs' contract (model latents in, an image in [0, 1]
  out; the clamp 3 · tanh(z / 3), ReLU residual blocks, nearest upsampling / strided convolutions; Conv, Relu, Tanh, Resize, Clip: no new
  ops). The latent channels and downscale must match the model's VAE (a taesd for FLUX fails naming TAEF1). LatentDiffusion, SD3, FLUX.1,
  Chroma and Z-Image adapters attach it.
- Generator: previews (`PreviewInterval`) are decoded by it at the full size when the model has one (otherwise the latent colours at latent
  resolution); `ImageGenerationOptions.TinyAutoencoder` decodes the result (and encodes an input image) with it; `ImageGenerationDefaults.TinyAutoencoder`.

Verification (tools/make-taesd-references.py: diffusers `AutoencoderTiny` in float32 on CUDA, 512×512, seeded latents and a test picture, the
pipelines' scaling; `TinyAutoencoderTests`): decoder / encoder relative RMS on the CPU, Vulkan and CUDA: taesd 2.3e-6 / 9e-7, taesdxl 1.6e-6 /
1.6e-5, taesd3 6.7e-7 / 7.3e-7, taef1 7e-7 / 8e-5 (the same on all three); SD 1.5 (fp32 folder) with TAESD as its VAE against
StableDiffusionPipeline with `vae=AutoencoderTiny` (Euler, 20 steps, guidance 7.5, the same noise) on Vulkan **75.1 dB**; FLUX.1-schnell's Q8_0
GGUF with its companions and taef1 decodes as the folder does; taesd's original files hold exactly the diffusers file's weights (taesdxl's
original files are a later training run with the same layout); the `.slm` round trip keeps both graphs and rebuilds them for other sizes.

### ControlNet

<a id="controlnet"></a>
ControlNets for the SD 1.x / 2.x / XL UNets (2026-11-26) are the second add-on: the auxiliary role `controlnet` (diffusers' `ControlNetModel`
folder or file with its `config.json`, or the original `control_model.*` files such as lllyasviel's `control_v11p_sd15_canny.pth`, read with the
restricted unpickler and configured from the shapes) adds the `controlnet` component with the graph `denoise_control`.

- Import: the UNet half keeps the UNet's canonical names under `controlnet.` (`controlnet.input_conv`, `.time_embedding`, `.class_embedding`,
  `.down.*`, `.mid.*`), plus `controlnet.condition_embedding.{input_conv, blocks.{i}, output_conv}`, `controlnet.zero_convs.{i}` and
  `controlnet.mid_zero_conv`; metadata `controlnet.unet.*` (the UNet keys), `controlnet.condition_channels`, `controlnet.condition_embedding_channels`.
- Graph: `UNetGraphBuilder` builds the UNet's down half for a weight prefix, so `denoise_control` runs the ControlNet's copy on the noisy
  latents plus the control image's embedding (SiLU convolutions, three stride-2 levels), passes each skip feature and the middle block's output
  through its zero convolution, scales them per row by `control_scale` and adds them to the UNet's skip features and middle output (diffusers'
  `down_block_additional_residuals` / `mid_block_additional_residual`); SDXL's ControlNet takes the same pooled and size conditioning. One graph,
  no host round trip of the residuals. A ControlNet of another family fails on load.
- Generator: `ImageGenerationRequest.ControlImage` (resized to the output size with Lanczos, as diffusers' image processor; the output size defaults
  to its size), `ImageGenerationOptions.ControlScale` (1), `ControlStart` / `ControlEnd` (diffusers' `control_guidance_start` / `_end`: the scale is 0
  outside); both rows of a guided step see the control image (no guess mode). `ImageGenerationDefaults.ControlNet`.

Verification (tools/make-controlnet-references.py: diffusers' StableDiffusionControlNetPipeline / StableDiffusionXLControlNetPipeline in float32
(fp16 files upcast) on CUDA, Euler, 20 steps, the same initial noise, the bird Canny map of the model card resized to the output size;
`ControlNetTests`): one ControlNet + UNet evaluation (two rows at scales s and s / 2, the UNet alone 1.3e-2 / 2.4e-2 away) within 1.1e-6 (CPU) / 6.5e-7
(Vulkan, CUDA) relative RMS for control_v11p_sd15_canny with SD 1.5, 1.4e-6 / 7e-6 for diffusers/controlnet-canny-sdxl-1.0 (fp16 files) with
SDXL base; whole images: SD 1.5 + Canny (512×768, guidance 7.5, scale 1) **82.8 dB** (Vulkan) / **83.1 dB** (CUDA), SDXL + Canny (768×1152,
guidance 5, scale 0.5, the model card's) **60.6 dB** / **59.7 dB**. The original `control_v11p_sd15_canny.pth` maps to exactly the diffusers folder's weights and configuration. The
`.slm` round trip keeps the ControlNet and rebuilds it for the control image's size. Not done: multi-ControlNet, guess mode, the union / XS
ControlNets (SD3 ControlNets: [below](#sd3-controlnet)), T2I adapters, a preprocessor (the control image is given).

<a id="flux-controlnet"></a>
FLUX.1 ControlNets (2026-12-02, #18): diffusers' `FluxControlNetModel` (the InstantX layout: InstantX/FLUX.1-dev-Controlnet-Canny, ...; folder or
file) loads through the same role `controlnet` onto FLUX.1 models (diffusers folder, single files, GGUF with companions).

- Import (`FluxControlNetCheckpoint`): the ControlNet's transformer copy (embedders, dual- and single-stream blocks in diffusers' names) maps through
  `FluxNames` to the FLUX canonical names under `controlnet.` (`controlnet.img_in`, `controlnet.double.{i}.*`, `controlnet.single.{i}.*`, ...), plus
  `controlnet.control_in` (`controlnet_x_embedder`) and the residual projections `controlnet.blocks.{i}` / `controlnet.single_blocks.{i}`; metadata
  `controlnet.flux.double_layers` / `single_layers`. Union and XLabs ControlNets: [below](#flux-controlnet-kinds). A ControlNet of the other
  kind fails on load in either adapter.
- Graph: `FluxTransformerGraphBuilder` builds `denoise_control` with inputs `control_latent` [1, 16, h, w] and `control_scale`: the ControlNet's own
  conditioning vector (time, guidance when it has the embedder, pooled CLIP), image tokens of the noisy latents plus the projected control
  latents, its blocks over the transformer's RoPE positions; each block's image-stream residual, times the scale, is added after transformer
  block i at ⌊i / ⌈blocks / residuals⌉⌋ (dual and single stream separately, diffusers' `interval_control`). One graph per step.
- Generator: the component's config `controlLatent` makes it encode the control image once per call with the VAE (Lanczos resize to the output
  size, the encoder's mean, shifted and scaled like img2img latents; diffusers samples the latent distribution), sizes taken from the control
  image round to multiples of 16. Scale, start and end as for the UNets.

Verification (tools/make-flux-controlnet-references.py, `TinyFluxControlNetTests`): a random ControlNet (1 dual + 1 single block, so each covers
two of the tiny transformer's blocks) on the tiny FLUX.1-dev pipeline against diffusers' `FluxControlNetPipeline` from the same noise (the
reference with the VAE's mean as control latents): scale 0.7 on every step **82.3 dB** (CPU) / **81.8 dB** (CUDA), scale 1 on the first half
(`control_guidance_end` 0.5) **83.8 / 82.3 dB**; the uncontrolled image is 17-23 dB away; the `.slm` round trip keeps it.

Real checkpoint (2026-12-02, #719; catalog entry `flux.1-dev-controlnet-canny`): InstantX/FLUX.1-dev-Controlnet-Canny (5 dual-stream blocks,
3.6 GB) on city96's FLUX.1-dev Q8_0 GGUF with its companions (T5 Q8_0 GGUF, clip_l, ae; the companion adapter takes the ControlNet since #719,
before it refused it), against diffusers' `FluxControlNetPipeline` on the very same files (tools/make-flux-controlnet-real-references.py: the GGUF
transformer and T5 dequantized by diffusers, f32 without TF32, the VAE's mean as control latents; a Canny map (cv2 100 / 200) of a cathedral
picture, `FluxDevControlNetTests`): one ControlNet + transformer evaluation at 512×512 (scale 0.6, the transformer alone 0.195 away) **3.3e-4**
relative RMS on CUDA; the whole image at 768×768, 20 steps, guidance 3.5, scale 0.6 **38.8 dB** on CUDA (the same picture; the uncontrolled
image is 10.2 dB away). Vulkan unchecked (no Vulkan on the machine with the weights). diffusers dequantizes a GGUF on every call: on the CPU a
768×768 step took 6.5 min, and with the weights dequantized up front (`--dequantize`) the f32 transformer needs ~48 GB of RAM; the reference
images ran on CUDA (`--device cuda --offload`, ~3 s per step), the graph evaluation on the CPU.

<a id="flux-controlnet-kinds"></a>
More FLUX.1 ControlNet kinds (2026-12-02, #721):

- Union ControlNets (InstantX/FLUX.1-dev-Controlnet-Union, Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro: `controlnet_mode_embedder`, `num_mode`):
  the mode table maps to `controlnet.mode_embedding.weight` (metadata `controlnet.flux.modes`); `denoise_control` gets the input `control_mode`
  (i32 per condition), whose embedding row is prepended to the ControlNet's text tokens at the first text token's RoPE position (diffusers'
  `txt_ids[:1]`; a positions constant of its own, text rows + 1 inside the ControlNet). `ImageGenerationOptions.ControlMode` (or a condition's
  `Mode`) is required for union ControlNets, numbered as the model card does; `ImageGenerationDefaults.ControlModes` lists each ControlNet's
  mode count. Union-Pro 2.0 (6 dual / 0 single-stream blocks, no mode embedding) is a plain ControlNet without single-stream residuals: the
  zero-single path is exercised by the XLabs case.
- XLabs ControlNets (XLabs-AI/flux-controlnet-{canny,depth,hed}-v3): diffusers' layout (`input_hint_block.{conv_in, blocks.{i}, conv_out}`,
  `controlnet_x_embedder`; its config's `patch_size` 2 packs the hint output) and XLabs' original single files (x-flux `ControlNetFlux`: BFL
  transformer names through `FluxNames.AddOriginal`, `input_hint_block.{0, 2, ..., 14}`, `pos_embed_input`) map to the UNet ControlNets' hint
  names `controlnet.condition_embedding.{input_conv, blocks.{i}, output_conv}` (metadata `controlnet.flux.hint`). The graph takes the control
  pixels (`control_image` [K, 3, H, W] in [0, 1], mapped to diffusers' [−1, 1]), runs the hint convolutions (SiLU after all but the last, every
  second block stride 2), packs the 16-channel output into tokens like the latents and adds `control_in` of it to the image tokens; residuals go
  to transformer block i by i mod residuals (diffusers' `controlnet_blocks_repeat`). The component config has no `controlLatent`, so the
  generator passes the resized pixels.
- Multi-ControlNet (diffusers' `FluxMultiControlNetModel`): further ControlNets by roles `controlnet:2`, `controlnet:3`, ... (numbered without
  gaps), renamed under `controlnet2.`, `controlnet3.` (weights and metadata, `ControlNetHyperParameters.PrefixOf`) by `DiffusionAddOns.Merge`, so
  a `.slm` keeps them. `ImageGenerationRequest.Controls` lists the conditions (image, own `Scale` / `Mode`); condition k runs ControlNet k
  (ControlNets without a condition idle at scale 0) or, with one ControlNet, each condition runs it (adapter dimension `controls`: the graph
  is rebuilt for that many passes). Residuals are summed over the conditions; start / end apply to all. Component config `controlNets`,
  `controlModes`. A set may not mix XLabs and latent ControlNets (diffusers decides by the first net), several UNet ControlNets are refused.
  diffusers quirk: with one net and several images, scalar `control_guidance_start` / `_end` give one keep entry per net and its `zip` drops
  every image after the first; the reference passes them per image (the engine always applies every condition).

Verification (tools/make-flux-controlnet-kinds-references.py, `TinyFluxControlNetKindsTests`; diffusers 0.43, torch 2.15 CPU, the VAE's mean as
control latents), CPU on the Mac mini: union ControlNet (num_mode 4, 1 + 1 blocks) mode 2 at 0.7 **90.8 dB**, mode 0 at 1.0 on the first half
**84.8 dB**; XLabs ControlNet (2 dual / 0 single blocks, random hint block) on a 3-dual-block tiny transformer (`dev3/`, where i mod 2 and
⌊i / 2⌋ differ) at 0.7 **86.0 dB**, first half **87.8 dB**, identical from XLabs' original names; plain + union ControlNets (0.7 / 0.5, mode 1)
**81.8 dB** (also from a `.slm`), one union ControlNet for two images (modes 0 / 3 at 0.6 / 0.8) **81.2 dB**; the uncontrolled images are
12-22 dB away. GPU runs and real checkpoints: follow-up issues.

<a id="sd3-controlnet"></a>
SD3 / SD3.5 ControlNets (2026-12-02, #784): diffusers' `SD3ControlNetModel` (folder or file) loads through the role `controlnet` (further ones by
`controlnet:2`, ...) onto SD3 models (diffusers folders, single files, GGUF with companions), following diffusers' `StableDiffusion3ControlNetPipeline`.

- Import (`Sd3ControlNetCheckpoint`, detected by `pos_embed_input` + `controlnet_blocks` + `transformer_blocks`, before the transformers): the
  transformer copy maps through `Sd3Names.AddDiffusers` (without the last-block `norm1_context` swap: all its blocks update the text stream) to
  the SD3 canonical names under `controlnet.` (`controlnet.patch_embed`, `.pos_embed`, `.txt_in`, `.time_in|vector_in.*`, `.joint.{i}.*`), plus
  `controlnet.control_in` (`pos_embed_input`, as a [D, C·p²] linear) and `controlnet.blocks.{i}`; metadata `controlnet.sd3.{layers, hidden_size,
  head_count, joint, position_grid, dual_attention_layers, zero_pooled}` (`zero_pooled` = config `force_zeros_for_pooled_projection`, diffusers'
  default true when absent as in InstantX's configs). Two layouts: InstantX's joint-attention blocks with their own patch / position embedding
  and text projection, and SD3.5 Large's image-only `SD3SingleTransformerBlock`s (`img_mod`, `img_attn`, `img_mlp` only) without patch
  embedding (`use_pos_embed` false: the pipeline lends them the transformer's) or text projection (`joint_attention_dim` null). Inpainting
  ControlNets (`extra_conditioning_channels` 1, alimama-creative, #842): `controlnet.control_in` takes 17 channels per patch, metadata
  `controlnet.sd3.extra_channels` 1; other channel counts are refused (diffusers has no pipeline for them).
- Graph: `Sd3TransformerGraphBuilder` builds `denoise_control` (inputs `control_latent` [K, 16, h, w], `control_scale` [K]): per condition the
  ControlNet's conditioning vector (timestep + pooled text, or zeros with `zero_pooled`), its image tokens (own embedding or the transformer's)
  plus the projected control latents, its blocks, and each block's image stream through `blocks.{i}` times the scale; residuals are summed over
  the conditions and added after transformer block i (not the last) by `int(i / (blocks / residuals))` (diffusers' float `interval_control`).
  The VAE encoder gives (mean − shift) · scale; ControlNets with `zero_pooled` get mean · scale (the graph adds shift · scale back), as the
  pipeline encodes for them ("instantx sd3 controlnet does not apply shift factor").
- Generation: the FLUX per-condition path of #721 (component config `controlNets` / `controlLatent`, `ImageGenerationRequest.Controls`, one
  ControlNet for several images through the adapter dimension `controls`). A ControlNet narrower or wider than the transformer is refused
  (InstantX's are for SD3 Medium, Stability's for SD3.5 Large), as are UNet / FLUX ControlNets on SD3 and SD3 ControlNets on the others.
- Inpainting ControlNets (#842, diffusers' `StableDiffusion3ControlNetInpaintingPipeline`): the request's `Image` + `Mask` (white = regenerate)
  are the condition, a control image is refused, and the ControlNet runs alone (no multi-ControlNet). `control_latent` is then [1, 17, h, w]:
  `prepare_image_with_mask` — the image resized to the output size (Lanczos) with the pixels under the mask (luma, Lanczos-resized, ≥ 0.5)
  black, its VAE latents always shifted ((mean − shift) · scale, whatever `force_zeros_for_pooled_projection` says), then the binarized mask
  sampled nearest at latent resolution and inverted (1 = keep); all 17 channels go through `control_in`, the pooled text is always zero. The run
  starts from noise and nothing outside the mask is blended back (the pipeline doesn't either; `Strength` is not used).

Verification (tools/make-sd3-controlnet-references.py, `TinySd3ControlNetTests`; diffusers 0.43, torch CPU, the VAE's mean as control latents),
fedora-blackwell, CPU / Vulkan on llvmpipe: InstantX-layout ControlNet (2 joint blocks) on the tiny SD3 pipeline at 0.7 **87.8 / 90.8 dB**, 1.0 on
the first half **83.8 / 83.0 dB**; SD3.5 Large-layout ControlNet (2 image-only blocks) on the tiny SD3.5 pipeline **86.0 / 90.8 dB**, first half
**84.8 / 86.0 dB**; two SD3.5 Large-layout ControlNets (2 and 3 blocks, 0.7 / 0.5) **87.8 / 84.8 dB** (also from a `.slm`); the uncontrolled
images are 12-20 dB away. Inpainting ControlNet (#842; `sd3/controlnet-inpaint/`, InstantX layout with `extra_conditioning_channels` 1, image +
rectangular mask off the 8-pixel grid) on the tiny SD3 pipeline, Mac mini CPU: 0.7 **86.0 dB**, 1.0 on the first half **80.0 dB** (bound 60 dB: in
diffusers a mask channel of ones or unshifted latents still give 42-46 dB); uncontrolled 15-20 dB away. Real checkpoints and NVIDIA GPU runs:
follow-up issues.

## 18. Video generation (2026-11-16)

Video generators are models of kind `video-generation` (see [api-overview.md](api-overview.md) "Video generation"): the importer
`Sharplight.Import.Diffusers` translates Wan pipeline folders into the canonical `wan` source, `WanAdapter` builds the umT5 text
encoder, the video DiT and the causal 3-D VAE as graphs of generic Core ops (no new op: a causal 3-D convolution is one 2-D
convolution over the frame windows stacked along the channels, the importer folding the kernel's time taps into its input
channels), and Core's `VideoDiffusionGenerator` runs them with the UniPC or Euler flow sampler and classifier-free guidance on the
host, decoding latent frame by latent frame with the causal caches carried between chunks.

| family | formats | status | verified |
|---|---|---|---|
| Wan 2.1 T2V (1.3B, 14B) | diffusers folder; transformer-only GGUF (city96 / QuantStack, any ggml type) and original-name `.safetensors` (also ComfyUI's `model.diffusion_model.` prefix) with a Wan diffusers folder as companion for the umT5 encoder, tokenizer and VAE | **supported** (text-to-video, negative prompts, any size that is a multiple of 16, frames 1 + 4k, UniPC (default) and Euler) | tiny pipeline; 1.3B below |
| Wan 2.2 TI2V-5B | diffusers folder; transformer-only GGUF / safetensors with companions as for Wan 2.1 | **supported** (text- and image-to-video: per-token timesteps, the residual VAE with 2×2 pixel patching, first-frame conditioning; multiples of 32) | tiny pipeline; 5B below |
| Wan 2.2 T2V-A14B, I2V-A14B (two experts) | diffusers folder with transformer_2; high- and low-noise transformer GGUFs (QuantStack / city96) with `AuxiliaryRoles.SecondTransformer` and a Wan 2.1 folder as companion | **supported** (expert switch at the boundary timestep (T2V 0.875, I2V 0.9) · 1000, `GuidanceScale2`; I2V by concatenating a first-frame mask and the encoded start-image video, streamed causal VAE encoder; optional last frame) | tiny pipelines; T2V-A14B and I2V-A14B Q4_K_M below |
| Wan 2.1 I2V-14B, FLF2V-14B (CLIP image embedding) | diffusers folder (with `image_encoder/` and `image_processor/`); transformer-only GGUF (city96) with a Wan 2.1 folder for umT5 / VAE and the I2V / FLF2V configuration folder as `AuxiliaryRoles.ImageEncoder` | **supported** (CLIP ViT-H/14 penultimate states, the image embedding and the added image key/value cross-attention; FLF2V: `VideoGenerationRequest.LastImage`, the two images' states with the learned position table, the mask 1 on the last frame) | tiny pipelines; I2V and FLF2V Q4_K_M below |
| Stand-alone umT5 / Wan VAE files (ComfyUI layout) as companions | - | missing | |
| LTX-Video 0.9.0 (2B) | diffusers folder (the T5-XXL text encoder is the one of FLUX.1 / PixArt) | **supported** (text-to-video, multiples of 32, frames 1 + 8k, flow Euler with the resolution-dependent shift and the terminal stretch) | tiny pipeline; 2B below |
| HunyuanVideo (13B, text-to-video) | diffusers folder (hunyuanvideo-community/HunyuanVideo); transformer-only GGUF (city96, any ggml type) / original-name safetensors with a HunyuanVideo folder as companion (`AuxiliaryRoles.TextEncoder` for the Llama and CLIP encoders, `AuxiliaryRoles.Vae`) | **supported** (LLaVA-Llama-3 states two layers before the last over the templated prompt, the template's 95 tokens cropped; CLIP-L pooled; guidance embedded (no classifier-free pass); flow Euler, shift 7; the causal 3-D VAE decoded in diffusers' temporal and spatial tiles; frames 1 + 4k, multiples of 16) | tiny pipeline; Q4_K_M below |
| LTX-Video 0.9.5 and later (2B) | diffusers folder | **supported** (the timestep-conditioned decoder at decode timestep 0 (diffusers' default), residual upsamplers that halve the channels, static shift 1 without the terminal stretch) | tiny 0.9.5 pipeline; 0.9.5 below |
| LTX-Video 13B (0.9.7 / 0.9.8, dev and distilled) as single files | transformer GGUF (QuantStack) or original-name safetensors, the stand-alone VAE file (`AuxiliaryRoles.Vae`), T5 from an LTX-Video diffusers folder (`AuxiliaryRoles.TextEncoder`) | **supported** (original names mapped as diffusers' single-file conversion; Lightricks' causal RoPE frame coordinates and masked T5, as diffusers' condition pipeline; distilled files (by name): the 8-step distilled schedule without guidance) | 0.9.8 distilled Q4_K_M below |
| CogVideoX 2B, 5B (text-to-video) | diffusers folder (THUDM/CogVideoX-2b, -5b; the T5 tokenizer as a bare `spiece.model`); transformer-only single safetensors / GGUF in diffusers (Kijai's CogVideoX-comfy), ComfyUI-native or original SAT names with a CogVideoX folder as companion (`AuxiliaryRoles.TextEncoder` / `Vae`, #767; also for the I2V / 1.5 models below) | **supported** (expert AdaLN over the 226 T5 rows and the 2×2 video patches, 2B sinusoidal 3-D positions, 5B 3-D RoPE; the causal VAE decoded in diffusers' batches of 2 latent frames, in diffusers' spatial tiles when the full frame does not fit; CogVideoX DDIM (default) and DPM-Solver on the SNR-shifted zero-terminal-SNR v-prediction schedule; dynamic guidance; latent RGB previews; multiples of 16, frames 1 + 4k) | tiny 2b / 5b pipelines (also single files, tiles, dynamic guidance); 2B and 5B below |
| Mochi 1 preview (10B, text-to-video) | diffusers folder (genmo/mochi-1-preview; plain f32 or the `bf16` variant files, the plain ones preferred when both are present) | **supported** (asymmetric joint-attention DiT over the masked T5-XXL rows (256) and 2×2 video patches with learned per-head RoPE, attention-pooled prompt conditioning; the strictly causal VAE decoded latent frame by latent frame; Euler on the linear-quadratic levels with inverted σ; multiples of 16, frames 1 + 6k) | tiny pipeline (CPU); real model pending (#824) |
| CogVideoX-5b-I2V, CogVideoX 1.5 (5B text-to-video and I2V) (#765) | diffusers folder (THUDM/CogVideoX-5b-I2V, THUDM/CogVideoX1.5-5B, -5B-I2V) | **supported** (I2V: the start image's VAE latents (posterior mean) as latent frame 0 of 16 extra input channels, zeros after it; 5b-I2V's learned position table at 720×480 / 49 frames, the sinusoidal table at other frame counts, other sizes refused as in diffusers; 1.5: patches of 2 latent frames, odd latent frame counts denoised with one leading frame that is dropped before decoding, RoPE on the integer grid, 81 frames at 16 fps, 1360×768 by default; 1.5 I2V: the offset embedding of ofs 2, start-image latents divided by the scaling factor) | tiny 5b-i2v / 1.5 / 1.5-i2v pipelines; real checkpoints: #826 |
| HunyuanVideo image-to-video, HunyuanVideo 1.5, LTX-Video 0.9.1 (noise-injecting decoder), LTX-Video image / video conditioning and the latent upsamplers | - | missing (LTX 0.9.1's decoder is rejected by name) | |

Design notes:

- Graph contract `VideoDiffusionGraphs`: `text_encode` (tokens and a key mask, so padding is never attended to; the pipeline zeroes
  the padding rows as the Wan pipelines do), `denoise` (latents [C, T, h, w], timestep [1] or per token, context [512, D]),
  `vae_decode_first` / `vae_decode_next` (one latent frame in, 1 or 4 frames out, cache inputs `cache_in.*` and outputs
  `cache_out.*` holding each causal convolution's last two input frames) and `vae_encode` (one image to the first latent frame).
- Transformer canonical names follow the original Wan checkpoints (`patch_embedding`, `blocks.{i}.self_attn.*`, `norm3`,
  `cross_attn.*`, `ffn.0|2`, `modulation`, `head.*`), so original-name files and GGUF can map 1:1 later. RoPE over (frame, row,
  column) uses the `Rope` op's multi-axis sections with per-axis frequency divisors (`AxialRope`, shared with FLUX).
- The first decoded chunk skips the temporal upsampling (as the reference decoder does), so a clip of T latent frames has
  1 + 4 (T − 1) frames; decoding memory does not grow with the clip length.
- Transformer-only files: `WanCheckpoint` configures the transformer from its tensor shapes (128-wide heads; 48 latent channels =
  Wan 2.2 TI2V with per-token timesteps and first-frame conditioning); `WanCompanionAdapter` takes the text encoder, tokenizer and
  VAE from complete `wan` sources given as auxiliary sources (`AuxiliaryRoles.TextEncoder`, `AuxiliaryRoles.Vae`; one diffusers folder
  serves both), and a file without them fails naming what is missing.
- LTX-Video: every latent pixel is a token; its RoPE rotates pairs of the whole width by angles linear in fractional (frame, row,
  column) coordinates (the frame axis scaled by the VAE's temporal compression over the frame rate, 25 fps), computed in the graph as
  a constant coordinate × frequency product; the text encoder runs without a mask and the cross-attention masks the padding
  (`VideoDiffusionGraphs.ContextMask`); the non-causal VAE decoder runs over the whole latent video (`vae_decode`: replicated first
  and last frames in time, depth-to-space 2×2×2 upsamplers, 4×4 unpatching).
- Two experts (Wan 2.2 A14B): a second transformer component (`transformer-2`, graph `denoise_2`) runs for the timesteps below
  `boundaryRatio` · train steps with `guidanceScale2`; the first expert is released at the switch when the model holds one stage at a time.
- Image-to-video by channel concatenation (Wan 2.2 I2V-A14B): the transformer takes more channels than the VAE gives; the pipeline
  encodes the start image followed by blank frames with the streamed causal encoder (`vae_encode`, then `vae_encode_next` per
  temporal-compression frames, the temporal downsampling over the previous chunk's last frame) and concatenates a mask that is 1 on the
  first latent frame and the encoded latents to the noisy latents of every transformer input.
- HunyuanVideo: the language model (LLaVA-Llama-3-8B) is an embedded decoder source (`hunyuan_video.text_encoder_source.*`, weights under
  `text_encoder.`) whose `text_encode` graph returns the hidden states two layers before the last for the template plus 256 prompt tokens;
  the pipeline drops the template's states (`VideoConfigKeys.PromptPrefixTokens`) and passes the key mask to the denoiser. CLIP-L
  (`text_encode_2`, component `text-encoder-2`, tokenizer `tokenizer-2`) gives the pooled vector; the guidance scale is a denoiser input
  (`VideoConfigKeys.EmbeddedGuidance`). The transformer keeps the original names (diffusers' split q/k/v are concatenated at import, so GGUF
  files map 1:1). The VAE decoder groups frames inside its causal convolutions so only one group's stacked windows exist at a time, runs
  its frame-causal mid attention frame by frame, and the pipeline decodes in diffusers' temporal tiles (5 latent frames, 3 apart, blended
  over 4 frames) and spatial tiles (32 latent pixels, 24 apart, blended over 64 pixels; `VideoConfigKeys.DecodeTileFrames`,
  `DecodeSpatialTile`), so decoding memory does not grow with the video size.
- CogVideoX (#19): `CogVideoXFolder` → `CogVideoXAdapter`. The transformer runs text and video rows as one sequence (text first,
  226 rows, T5 without a mask), each block modulated by expert AdaLN (separate shift / scale / gate for the text rows), q / k per-head
  LayerNorm; the 2B adds the sinusoidal 3-D position table to the patch embeddings, the 5B rotates the video rows by 3-D RoPE over the
  crop region of its 90×60 base grid (both computed at build time for the requested size). The VAE decoder (`CogVideoXVaeGraphBuilder`)
  is the streamed `vae_decode_first` / `vae_decode_next` pair over 2 + T mod 2 and then 2 latent frames per call
  (`VideoConfigKeys.DecodeChunkFrames`; the group norms' statistics span the batch, as in diffusers), its spatial norms' scale / shift
  maps are 1×1 convolutions of the batch's latents computed at latent resolution and resized by nearest neighbours. Those maps and the
  causal convolutions' frame groups are ordered with `After`: unordered, every norm's full-size maps were computed up front (100 GB of
  activations for the first 720×480 batch; 26 GB now). `CogVideoXSampler` (`cogvideox-ddim`, `cogvideox-dpm`) steps in the x̂₀ form on
  float64 ᾱ with the SNR shift `ᾱ / (s + (1 − s) ᾱ)` (`NoiseSchedule.SnrShiftScale`, 3 for the 2B) before the zero-terminal-SNR rescale;
  the generic DDIM's ε form is undefined at the zero-SNR first timestep. The releases ship the T5 tokenizer as `spiece.model` only:
  `HfTokenizerTranslator` converts it as transformers' `T5Converter` does (unigram vocabulary plus 100 `<extra_id_*>` tokens).
- CogVideoX image-to-video and 1.5 (#765): image-to-video folders (transformer `in_channels` = 2 × `out_channels`) also import
  `vae.encoder.*`, each causal kernel with its time taps summed (`Conv3dKernels.SumTimeTaps`: on one frame every tap sees that frame), so
  the `vae_encode` graph (`CogVideoXVaeGraphBuilder.BuildEncoder`) is a 2-D network returning the scaled posterior mean (divided by the
  scaling factor with `invert_scale_latents`, CogVideoX 1.5). The pipeline appends it as latent frame 0 of the condition channels, zeros
  after it (`VideoConfigKeys.ImageLatentConcat`); diffusers samples the posterior with the pipeline's generator, the engine takes the mean.
  The learned position table (`patch_embed.pos_embedding`, f64 in diffusers' own saves, converted to f32) covers text and video rows;
  diffusers recomputes the sinusoidal table at other frame counts and refuses other sizes, and so does the adapter. CogVideoX 1.5's
  temporal patches: the transformer's Linear patch embedding over (C, 2, 2, 2) and the matching unpatchify are two rank-6 / rank-4
  transposes each; `VideoConfigKeys.TemporalPatchSize` makes the pipeline denoise ⌈T / 2⌉ · 2 latent frames (the frames dimension stays
  T, the video's latent frames) and drop the leading extra frame before decoding, as diffusers does. In the 1.5 I2V pipeline that
  leading frame is the one carrying the start image (diffusers' padding order), so the image conditions through attention only.
- Mochi 1 (#764): `MochiFolder` → `MochiAdapter`. The transformer (`MochiTransformerGraphBuilder`) keeps a 3072-wide video stream and a
  1536-wide caption stream (the T5 states projected by `caption_proj`); each block modulates both from SiLU(timestep embedding + attention
  pool of the prompt's T5 states) with RMS norms scaled by 1 + s, RMS-normalizes the attention and feed-forward outputs before the tanh gates,
  and runs one attention over [video; text] rows whose padded text keys get −10⁹ (diffusers drops them; the padded text rows' own outputs
  are never read). RoPE angles are positions (frame, centred row / column scaled to a 192×192 grid area) × the learned `pos_frequencies`
  [3, H, 64], one MatMul at build time per size; pairs are interleaved. The last block (`context_pre_only`) queries with the video rows only.
  Mochi's scheduler is inverted (timestep (1 − σ) · 1000, prediction x₀ − ε): the graph takes σ · 1000 and returns ε − x₀, so the generic flow
  Euler sampler runs it with `FlowMatchEulerSampler.LinearQuadraticSpacing` (diffusers' `linear_quadratic_schedule(steps, 0.025)`).
  The VAE decoder (`MochiVaeGraphBuilder`) is strictly causal — group norms per frame, causal 3×3×3 convolutions with replicate padding in
  space and time, up blocks as a per-frame linear and depth-to-space (time ×3, ×2, ×1; space ×2) — so `vae_decode_first` / `vae_decode_next`
  over one latent frame each equal diffusers' one-shot decode; both undo the latent normalization (z · std / scaling + mean) and the first
  drops the first 5 decoded frames (T latent frames give 6T − 5 frames).
- CogVideoX extras (#767):
  - Transformer-only files (`CogVideoXCheckpoint`): diffusers names (Kijai's CogVideoX-comfy single files; no prefix), ComfyUI's native
    names (`blocks.N.q` / `attn_out` / `ff_proj`, `time_embedding_linear_1`) and the original SAT names (`transformer.layers.N.attention.query_key_value`
    split in thirds, `mixins.adaln_layer.adaLN_modulations.N` regrouped from 12 chunks as diffusers' `convert_cogvideox_to_diffusers.py` does), each
    also under `model.diffusion_model.`, as safetensors or GGUF (any ggml type), for every variant #765 added: the shapes give the width,
    layers, channels (image-to-video: twice the output channels in), temporal patches (1.5: a Linear patch embedding), the offset embedding
    and learned positions (a stored table, made f32; SAT stores the 2B's frozen sinusoidal table under the same name, kept only for
    image-to-video). Heads, positions (2B sinusoidal / RoPE), the sample grid, scheduler (SNR shift 3 / 1) and defaults come from a companion
    folder whose transformer has the same layout (`CogVideoXCompanionAdapter`), else from the release configs (1.0: 90 × 60 × 49, 1.5:
    170 × 96 × 81 at 16 fps). Image-to-video files need an image-to-video folder's VAE (the encoder). There are no real CogVideoX GGUFs on the
    Hub (2026-12): Kijai's `CogVideoX_GGUF` repository holds safetensors files with a custom Q4_0 packing (`*.Q4_0_qweight`, F8_E4M3 elsewhere),
    which is not read; his CogVideoX-comfy bf16 single files (1.0 I2V, 1.5 T2V / I2V) are diffusers-named and load.
  - Dynamic guidance (`VideoGenerationOptions.DynamicGuidance`, model default `VideoConfigKeys.DynamicGuidance`, off as in diffusers; CLI
    `--dynamic-cfg`): the original (SAT) ramp 1 + s (1 − cos(π ((n − i) / n)^5)) / 2 over the step index i. diffusers' `use_dynamic_cfg` evaluates the
    formula at the timestep t instead of i (`num_inference_steps - t.item()`), which makes the scale jump between 1 and 1 + s from step to step;
    Sharplight does not reproduce that.
  - Previews: [17, 3] latent RGB factors (16 channel rows and a bias row; `LatentPreview` takes an optional bias row) fitted by least squares on
    the release VAE's encodings of 8 photos and 8 colour fields (tools/fit-cogvideox-latent-rgb.py; 0.083 RMS error on targets of 0.53 RMS in
    [−1, 1]), divided by the VAE's scaling factor (2B 1.15258426, 5B 0.7). Before, no video model described latent colours, so Studio showed no
    previews for any of them.
  - Spatial decode tiles (`VideoGenerationOptions.TiledDecode`, CLI `--tiled-decode`): diffusers' `enable_tiling()` for the streamed decoder: tiles
    of half the VAE's sample size (30 × 45 latent pixels at 720 × 480, strides 25 / 36, blends 40 / 72 pixels), each streamed over all chunks with
    its own caches and graphs rebuilt per tile size (adapter dimension `VideoDiffusionGraphs.DecodeTileDimension`: only the VAE graphs at the
    tile size, frames unclamped, since diffusers blends before clamping; clamped tiles cost 40 dB against its tiled output). Tiles of one size run
    together and their graphs are released before the next size. By default the pipeline tiles only when the first chunk's estimate
    (`VideoConfigKeys.DecodeBytesPerPixel`, 26 GB / (720 · 480 · 3) from #19's measurement) exceeds the memory the device has left, so the
    32 GB / 96 GB GPUs keep the untiled decode their references were made with. The tile graphs' peak on a real GPU is not measured yet
    (no GPU in #767's session; diffusers' own estimate is 4.5 GB in fp16 against 17.8 GB untiled).
- Tokenizer fix: Hugging Face templates that start with the sequence (T5 / umT5 `$A </s>`) no longer add a BOS token when the
  tokenizer configuration names one.

Verification (tools/make-tiny-wan.py, tools/make-wan-references.py, tools/make-tiny-hunyuan-video.py, tools/make-tiny-cogvideox.py,
tools/make-cogvideox-references.py, tools/make-tiny-mochi.py, tools/make-mochi-references.py; tests `TinyWanTests`, `WanTests`,
`TinyCogVideoXTests`, `CogVideoXTests`, `TinyMochiTests`, `MochiTests`,
`WanImageToVideoTests`, `TinyHunyuanVideoTests`, `HunyuanVideoTests` in
`tests/Sharplight.ImageGeneration.Tests`):

- Tiny random Wan pipelines (`~/models/video/tiny-random-wan/{t2v,ti2v}`: Wan 2.1 layout; Wan 2.2 TI2V layout with the residual
  VAE, 2×2 patching and per-token timesteps): umT5 conditioning, transformer, the streamed VAE decode of 9 frames and the image
  encoder within 1e-4 relative RMS of diffusers / transformers on the CPU and on Vulkan; whole runs from the same initial latents
  (4 steps, guidance 5, negative prompt) above 40 dB PSNR in every frame: text-to-video with UniPC and with Euler for both
  layouts, image-to-video for TI2V.
- Tiny random LTX-Video pipeline (`~/models/video/tiny-random-ltx`, tools/make-tiny-ltx.py): T5 states, transformer (with a key mask)
  and the whole-video VAE decode of 17 frames within 1e-4 relative RMS, 4-step text-to-video above 40 dB in every frame, CPU and
  Vulkan.
- Tiny two-expert pipelines (`tiny-random-wan/a14b`: text-to-video; `tiny-random-wan/i2v`: concatenated image-to-video): both experts
  within 1e-4, whole runs above 40 dB in every frame, CPU and Vulkan.
- Real models on Vulkan (one RTX PRO 4500, 32 GB) against diffusers in f32 on CUDA, 832×480, 17 frames, 20 UniPC steps,
  guidance 5, the same initial latents: umT5-XXL (bf16 files) 3.0e-6 relative RMS; the transformer 2.4e-4 (Wan 2.1 1.3B, f32
  files), 2.8e-4 (Wan 2.2 TI2V-5B, f32 files) and 2.0e-3 (QuantStack's Wan2.2-TI2V-5B-Q8_0.gguf with the 2.2 folder as companion)
  relative RMS. Whole runs, worst frame PSNR: Wan 2.1 text-to-video 50.8 dB, Wan 2.2 TI2V image-to-video 55.1 dB, the Q8_0 GGUF
  51.1 dB (first runs including the kernel compilation of every graph: 202 s, 305 s, 460 s). The Wan 2.1 folder's f32 umT5
  (22.7 GB) is the same model as Wan 2.2's bf16 one (1.7e-3 relative weight difference = bf16 rounding); the references use the
  bf16 files.
- LTX-Video 0.9.0 (2B, f32 transformer files; T5-XXL bf16) on Vulkan against diffusers f32 on CUDA, 704×480, 25 frames, 20 Euler
  steps, guidance 3, same initial latents: T5 states 1.4e-5, transformer 1.8e-5 relative RMS, text-to-video worst frame 57.5 dB
  (134 s for the first run including kernel compilation; diffusers 1.0 s per step).
- Wan 2.2 T2V-A14B (QuantStack's HighNoise and LowNoise Q4_K_M GGUFs, the Wan 2.1 1.3B folder as companion for umT5 and the VAE;
  tools/make-wan-a14b-references.py: diffusers running the same GGUFs dequantized to f32 on CUDA, 832×480, 17 frames, 20 UniPC steps,
  guidance 4 / 3): high-noise transformer 3.4e-4, low-noise transformer 2.3e-4, umT5 3.0e-6 relative RMS; the whole run 21.3–24.9 dB per
  frame, the same scene with diverging fine detail. The two quantized 14B experts amplify any difference: moving the initial noise by
  ±1e-3 changes Sharplight's own result by 22–26 dB per frame, as much as it differs from diffusers. 14.6 s per step (both guidance
  passes) at 832×480×33 frames, decode 26 s, peak 16.1 GB (one expert resident at a time), 334 s in all; diffusers took 23 s per step at
  17 frames.
- Wan 2.1 I2V-14B-480P and FLF2V-14B-720P (city96 Q4_K_M GGUFs; umT5 and the VAE from the Wan 2.1 1.3B folder, CLIP ViT-H/14 from
  the I2V / FLF2V configuration folders; tools/make-wan-i2v-references.py: diffusers on the same GGUFs, f32 on CUDA without TF32,
  832×480, 17 frames, 20 UniPC steps, guidance 5, a start image (and a zoomed crop of it as the last image)): CLIP states 3.5e-3 / 3.4e-3
  relative RMS against transformers on the CPU (one-level pixel differences of the bicubic resize; transformers' own CUDA run with TF32
  convolutions is 1e-2 away), transformer 3.9e-4 / 1.7e-4; image-to-video 30.6–48.1 dB per frame, first-and-last-frame 50.8–60.2 dB.
- Wan 2.2 I2V-A14B (QuantStack's HighNoise and LowNoise Q4_K_M GGUFs, the Wan 2.1 folder as companion; same reference script, guidance
  3.5 / 3.5, switch at 0.9): high- / low-noise transformer 3.0e-4 / 6.2e-4 relative RMS at each expert's first step, image-to-video
  35.0–52.5 dB per frame.
- HunyuanVideo (city96's hunyuan-video-t2v-720p-Q4_K_M.gguf, the HunyuanVideo folder as companion; tools/make-hunyuan-video-references.py:
  diffusers on the same GGUF in f32 on CUDA without TF32, the Llama encoder and the VAE in f32 on the CPU with `enable_tiling()`, 832×480,
  33 frames, 20 Euler steps, embedded guidance 6): Llama states 2.5e-4, CLIP pooled 3.4e-4 (f16 files), transformer 4.1e-3 relative RMS;
  text-to-video 28.2–33.0 dB per frame, visually the same video (a ±1e-3 nudge of the initial noise gives 30–34 dB against the
  reference). 5.7 s per step (one pass, guidance embedded) at 832×480×33 frames, decoding about 45 s (45 tiles), peak 23.4 GB, 163 s in all;
  diffusers took 16.6 s per step.
- LTX-Video 0.9.5 (Lightricks/LTX-Video-0.9.5, bf16 transformer, the T5-XXL of the 0.9.0 folder) on Vulkan against diffusers f32 on CUDA
  (TF32 off), 704×480, 25 frames, 20 Euler steps, guidance 3: T5 states 1.4e-5, transformer 2.9e-4 relative RMS, text-to-video worst
  frame 45.0 dB (8.2 s including the kernel compilation; diffusers 33.5 s). At 768×512×97 frames with 40 steps: 0.75 s per step (both
  guidance passes), decode 8 s, peak 10.0 GB, 49 s in all.
- LTX-Video 13B 0.9.8 distilled (QuantStack's Q4_K_M GGUF and its VAE file, T5 from the LTX-Video folder; tools/make-ltx-single-file-references.py:
  diffusers' LTXConditionPipeline on the same files in f32 on CUDA, 704×480, 25 frames, timesteps 1000, 993, 987, 981, 975, 909, 725, 0.03,
  no guidance): transformer 2.7e-3 relative RMS, text-to-video 43.1–46.7 dB per frame; the reference's final latents decoded by Sharplight's
  VAE: 74–76 dB. At 768×512×121 frames: 2.4 s per step (one pass), decode 7 s, peak 12.3 GB, 34 s in all. diffusers' `LTXPipeline` runs T5
  without a mask and uses frame coordinates f · 8; the diffusers folders keep that behaviour (0.9.0 / 0.9.5 verification), single files follow
  Lightricks' inference.
- Tiny random CogVideoX pipelines (`~/models/video/tiny-random-cogvideox/{2b,5b}`, tools/make-tiny-cogvideox.py, `TinyCogVideoXTests`):
  tokenizer ids (spiece.model only), T5 states, transformer and the streamed VAE decode of 5 (3 + 2) and 4 (2 + 2) latent frames within
  1e-4 relative RMS of diffusers, 4-step DDIM text-to-video with guidance 6 and a negative prompt above 40 dB in every frame, CPU and Vulkan.
- #765 variants (`--variant 5b-i2v|1.5|1.5-i2v`, artifact `models/cogvideox-tiny-i2v-15-issue-765.tar.gz`): the same checks plus the
  learned table at the sample frame count and the sinusoidal one at 4 latent frames (5b-i2v), the single-image VAE encode, and
  image-to-video / 1.5 runs (5 latent frames denoised as 6) above 40 dB per frame; CPU (all pass) and Vulkan on the Mac mini's MoltenVK
  (transformer, encode and every video run pass; the VAE decode graph check misses 1e-4 nondeterministically on MoltenVK for the old 2b / 5b
  variants too, 1.1e-4 to 1.8e-3: #827). `CogVideoXTests` takes the real 5b-I2V / 1.5 / 1.5-I2V folders and their references; dry-run on
  the tiny folders (MoltenVK Vulkan): graphs 2e-7 to 3e-6, videos ≥ 52 dB.
- CogVideoX-2B (fp16 files) against diffusers f32 on CUDA (TF32 off; tools/make-cogvideox-references.py, `CogVideoXTests`), 720×480,
  49 frames, 20 DDIM steps, guidance 6, the same initial latents: token ids equal; T5 states 1.6e-5 (Vulkan) / 6.8e-3 (CUDA: its native
  f16 prompt GEMM rounds T5-XXL's large activations; 2.0e-5 with `MatrixPrecision.Full`), transformer 1.5e-4 / 1.8e-4 relative RMS;
  text-to-video worst frame 62.8 dB (Vulkan, 69.7 s) / 59.5 dB (CUDA, 64.4 s) on the RTX PRO 6000 (runs including the kernel compilation;
  diffusers f32 took 7.3 s per step).
- CogVideoX-5B (bf16 transformer, f32 VAE), same setup: transformer 1.1e-4 (Vulkan) / 1.1e-4 (CUDA) relative RMS, T5 as above;
  text-to-video worst frame 42.3 dB, mean 46.9 (Vulkan, 145.8 s) / 29.2 dB, mean 32.9 (CUDA, 131.7 s; diffusers f32 19.7 s per step).
  The CUDA gap is the trajectory's sensitivity, not a kernel: the providers' transformers agree within 1e-4 to 3.4e-4 at timesteps 999 /
  500 / 50 for both contexts, the VAE decoders within 4e-8, `MatrixPrecision.Full` changes nothing (29.1 dB), and scaling the initial
  noise by 1.001 moves Vulkan's own video by 29.6 dB (worst frame), as much as CUDA differs from Vulkan (29.1 dB).
- Tiny random Mochi pipeline (`~/models/video/tiny-random-mochi`, tools/make-tiny-mochi.py with genmo's tokenizer folder, `TinyMochiTests`):
  tokenizer ids, masked T5 states (2.7e-7), transformer with a 7-token and an empty prompt mask (2.8e-6), the VAE decode of 3 latent frames
  streamed one latent frame per call against diffusers' one-shot decode (1.2e-6 relative RMS), and 4-step text-to-video with guidance 4.5
  and the empty negative prompt (every frame above 40 dB, frame 0 at 84.8 dB) on the CPU (Mac mini). Vulkan and the real 10B checkpoint are #824.
- Decoder memory: the first 720×480 batch (3 latent frames → 9 frames) holds 26 GB of activations, a 1-frame batch 8.4 GB (CUDA); the
  2-frame batches decode 8 frames. Spatial tiling (#767) decodes 30 × 45-latent tiles instead when that does not fit (see the design notes).
- #767 on the tiny pipelines (tools/make-tiny-cogvideox-extras.py, `TinyCogVideoXTests`, CPU): the transformer from all four single files
  (diffusers / ComfyUI / SAT safetensors, SAT F16 GGUF) of all five variants (2b, 5b, 5b-i2v, 1.5, 1.5-i2v) with the folder as companion
  within 1e-4 (GGUF 3e-3) of diffusers; dynamic guidance
  against the pipeline's DDIM loop with the SAT ramp and the tiled decode against `enable_tiling()` (48 × 40-pixel tiles: 2 × 3 per frame)
  both 84-91 dB in every frame (the same as the untiled run); without the option the same folder decodes untiled on the CPU.
- Speed and memory on the 32 GB GPU (Vulkan, `sharplight-generate-video`, 832×480, 33 frames = 9 latent frames, 20 UniPC steps
  with guidance, each run a new process: the conditioning time includes loading and compiling the umT5 encoder from the kernel
  cache): Wan 2.1 1.3B (f32 transformer) 4.2 s per step (both guidance passes), decode 19 s, peak 16.3 GB; Wan 2.2 TI2V-5B (f32
  transformer, one stage resident at a time) 3.3–3.7 s per step, decode 27 s, peak 30.7 GB; Wan 2.2 TI2V-5B Q8_0 GGUF 1.6 s per step,
  decode 23 s, peak 16.4 GB. diffusers in f32 on CUDA took 3.1 s per step for Wan 2.1 at 17 frames. The decoders are not tuned yet
  (the frame windows are stacked into the channels, 3× the activation of a native 3-D convolution).

## 17. Top-20 sweep (2026-11-16)

The most downloaded text-generation models on the Hugging Face Hub (`pipeline_tag=text-generation`, sorted by downloads, cross-checked
with the trending and most-liked lists on 2026-11-16), one per model family and size, safetensors below 30 GB, skipping quantized
re-uploads (AWQ, NVFP4, FP8 copies) and non-LLM repositories. Each model was tried twice: the original safetensors through the Hugging
Face importer and the most downloaded GGUF of the same model through the GGUF importer. On request, popular models above 30 GB were
added as GGUF (and as an FP8 checkpoint where one exists): Qwen3-32B, Qwen3-30B-A3B, GLM-4.7-Flash, Qwen3.6-35B-A3B,
Llama-3.3-70B-Instruct, gpt-oss-120b, Qwen3.8-27B and Qwen3.8-Flash-Next. The meta-llama repositories are gated for the token used, so
their official unsloth mirrors were taken (same files).

Method (`bench/ParitySweep`, `tools/parity/`):

- Tokenizer: encode and decode of seven fixed texts (English, German / French / Spanish / Russian / Greek / Polish, Japanese / Chinese /
  Korean / Arabic / Hindi / Thai / Vietnamese, code with tabs and runs of spaces, emoji and symbols, leading and trailing spaces,
  contractions and digit groups) against transformers 5.23 (`AutoTokenizer`, no remote code).
- Chat template: four conversations (user only; system + multi-turn; no generation prompt; a tool definition, an assistant tool call
  and the tool result) rendered by Sharplight's Jinja engine against transformers' `apply_chat_template`, compared as text and as
  prompt ids. For a GGUF whose embedded template differs from the checkpoint's, transformers renders the GGUF's own template as the
  reference.
- Greedy: 48 tokens for two raw prompts and the rendered `user only` chat prompt. Safetensors against transformers running the
  checkpoint in fp32 on the CPU (raw logits, no logits processors: the checkpoints' `generation_config` would otherwise add a
  repetition penalty), with teacher forcing on the reference's tokens (our logits at its top-5 ids at every step). GGUF against
  llama.cpp b11177 (`llama-completion`) on Vulkan and, when the outputs differ, on the CPU as well.
- Near-ties: a first differing token whose reference logit gap is at most 0.1 counts as a near-tie. For GGUF a prompt also passes
  when one of our outputs (Vulkan, CPU) equals one of llama.cpp's backends (they split on the same near-ties, often crosswise), or
  when ours agree with llama.cpp at least as long as llama.cpp's own backends agree with each other. Remaining differences are checked
  by teacher forcing against transformers running the same GGUF dequantized (`--gguf-file`), with a tie tolerance of 0.5 for the
  int8-activation rounding of quantized matmuls.
- Studio: `TopSweepRealModelTests` loads three of the models through Studio's engine runtime (library recognition, load, greedy chat
  turn). `.slm`: four models converted to packages and every check rerun on the package (identical results).

Models above one 32 GB GPU ran over two GPUs with Sharplight's multi-device placement (`--devices 2`), gpt-oss-120b and
Qwen3.8-Flash-Next with the CPU as fallback device for the layers that did not fit; llama.cpp ran with the same two GPUs.

Results (HF = safetensors vs transformers, GGUF = vs llama.cpp unless stated):

| # | Model (downloads rank) | Architecture | Safetensors | HF result | GGUF tested | GGUF result | Issue found | Fix |
|---|---|---|---|---|---|---|---|---|
| 1 | openai-community/gpt2 | gpt2 | 0.5 GB F32 | pass: tokenizer, ids identical (3 prompts) | mradermacher/gpt2-GGUF Q8_0 | pass: Vulkan identical to llama.cpp Vulkan, CPU to llama.cpp CPU (their backends split at a near-tie) | none | |
| 2 | Qwen/Qwen3-0.6B | qwen3 | 1.5 GB | pass: tokenizer, 4 templates incl. tools, ids identical | Qwen/Qwen3-0.6B-GGUF Q8_0 | pass (cross-device near-tie, as gpt2) | none | |
| 3 | Qwen/Qwen3-14B | qwen3 | 29.5 GB | pass: ids identical (Vulkan, one whole GPU) | Qwen/Qwen3-14B-GGUF Q4_K_M | pass: identical to llama.cpp | none | |
| 4 | Qwen/Qwen2.5-7B-Instruct | qwen2 | 15.2 GB | pass: ids identical; chat identical up to the end of turn | Qwen/Qwen2.5-7B-Instruct-GGUF Q4_K_M (2 shards) | pass (cross-device near-tie); tool-call template: the GGUF's older template, rendered identically to transformers | none | |
| 5 | Qwen/Qwen3-8B | qwen3 | 16.4 GB | pass: all identical | Qwen/Qwen3-8B-GGUF Q4_K_M | pass: identical to llama.cpp | none | |
| 6 | ornith-ai/Ornith-1.5-9B-GGUF (GGUF only; Ornith-1.0-9B for safetensors) | qwen3_5 (hybrid gated delta net) | 18.8 GB | pass after fix: ids identical; tokenizer differed on Devanagari | Ornith-1.5-9B Q4_K_M | pass (cross-device near-tie) | tokenizer_config.json's `pretokenize_regex` (transformers 5 applies it over tokenizer.json) was ignored | 925ec39f |
| 7 | openai/gpt-oss-20b | gpt_oss (MXFP4 experts) | 13.8 GB | pass: harmony template, ids identical | unsloth/gpt-oss-20b-GGUF Q4_K_M | pass (cross-device near-tie) | none | |
| 8 | Qwen/Qwen2.5-1.5B-Instruct | qwen2 | 3.1 GB | pass | Qwen/Qwen2.5-1.5B-Instruct-GGUF Q8_0 | pass (template as #4) | none | |
| 9 | facebook/opt-125m | opt (pytorch .bin, slow tokenizer) | 0.3 GB | pass after fix: tokenizer and ids identical | none published (llama.cpp has no OPT) | - | `opt` unmapped; tokenizers without tokenizer.json (vocab.json + merges.txt) unsupported | 09132005 |
| 10 | meta-llama/Llama-3.1-8B-Instruct (unsloth mirror) | llama | 16.1 GB | pass: ids identical, tools template identical | bartowski Meta-Llama-3.1-8B-Instruct Q4_K_M | pass: first token is a 0.03 near-tie (" a" / " Paris"); identical to transformers running the same GGUF | none | |
| 11 | Qwen/Qwen2.5-0.5B-Instruct | qwen2 | 1.0 GB | pass | Qwen/Qwen2.5-0.5B-Instruct-GGUF Q8_0 | pass: teacher forcing vs transformers on the same GGUF, mean logit difference 0.005–0.02, no flip | none | |
| 12 | EleutherAI/pythia-160m | gpt_neox | 0.4 GB | pass | mradermacher/pythia-160m-GGUF Q8_0 | pass: ours agree with llama.cpp longer than llama.cpp's backends agree with each other | none | |
| 13 | Qwen/Qwen3-4B | qwen3 | 8.0 GB | pass | Qwen/Qwen3-4B-GGUF Q4_K_M | pass: identical | none | |
| 14 | Qwen/Qwen3-1.7B | qwen3 | 4.1 GB | pass | unsloth/Qwen3-1.7B-GGUF Q8_0 | pass (cross-device near-tie) | none | |
| 15 | HuggingFaceTB/SmolLM2-135M | llama | 0.3 GB | pass | prithivMLmods/SmolLM2-135M-GGUF Q8_0 | pass: identical | none | |
| 16 | Qwen/Qwen2.5-3B-Instruct | qwen2 | 6.2 GB | pass | Qwen/Qwen2.5-3B-Instruct-GGUF Q4_K_M | pass: identical (template as #4) | none | |
| 17 | nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 | nemotron_h (Mamba-2 hybrid) | 7.9 GB | pass | lmstudio-community NVIDIA-Nemotron-3-Nano-4B Q4_K_M | pass: identical | none | |
| 18 | meta-llama/Llama-3.2-1B-Instruct (unsloth mirror) | llama | 2.5 GB | pass | bartowski/Llama-3.2-1B-Instruct-GGUF Q8_0 | pass: identical | none | |
| 19 | mistralai/Mistral-7B-Instruct-v0.2 | mistral (SentencePiece) | 14.5 GB | pass after fix: tokenizer and chat prompt ids identical, ids identical | TheBloke Mistral-7B-Instruct-v0.2 Q4_K_M | pass: teacher forcing vs transformers on the same GGUF (max 0.21, no flip); prompt ids follow llama.cpp's space-prefix placement by design | non-legacy Metaspace `prepend_scheme: first` not honoured (`▁` after `<s>`, double `▁` before a leading space) | 1f207421 |
| 20 | openbmb/MiniCPM5-2B | llama (MiniCPM 5 pre-tokenizer) | 5.0 GB | pass | bartowski/MiniCPM5-2B-GGUF Q8_0 | pass: identical | none | |
| 21 | LiquidAI/LFM3-1.7B (trending) | lfm3 | 3.5 GB | pass | LiquidAI/LFM3-1.7B-GGUF Q8_0 | pass vs transformers by teacher forcing (llama.cpp b11177 cannot load `lfm3`): mean logit difference 0.09–0.19, only exact ties flip | none | |

Larger models (GGUF vs llama.cpp b11177; tokenizer and templates against transformers with the original repository's tokenizer files):

| Model | Architecture | Tested | Placement | Result |
|---|---|---|---|---|
| Qwen/Qwen3-32B | qwen3 | Qwen/Qwen3-32B-GGUF Q4_K_M (19.8 GB) | one GPU | pass: tokenizer and templates; greedy near-tie (ours agree with llama.cpp longer than its own backends do) |
| Qwen/Qwen3-30B-A3B | qwen3moe | Qwen/Qwen3-30B-A3B-GGUF Q4_K_M (18.6 GB) | one GPU | pass: tokenizer and templates; greedy identical to llama.cpp's CPU build (its Vulkan build did not fit beside the other users of the shared GPU) |
| zai-org/GLM-4.7-Flash | deepseek2-style MLA MoE | unsloth/GLM-4.7-Flash-GGUF Q4_K_M (18.3 GB) | one GPU | pass: tokenizer and templates; greedy cross-device near-tie |
| Qwen/Qwen3.6-35B-A3B | qwen35moe (hybrid MoE) | unsloth/Qwen3.6-35B-A3B-GGUF UD-Q4_K_M (22.1 GB) | one GPU | pass: tokenizer, templates and greedy text identical to llama.cpp |
| Qwen/Qwen3.5-122B-A10B | qwen35moe (hybrid MoE, 48 layers, 256 experts top-8) | unsloth/Qwen3.5-122B-A10B-GGUF UD-IQ2_XXS (36.6 GB, revision 51eab4d5) | one 32 GB GPU + CPU offload (the routed experts of the first 7-8 layers on the CPU, read in place from the memory-mapped file, decode split between the CPU and the GPU on CUDA; everything else on the GPU; §59 and §62 of docs/benchmarks.md) | pass (2026-11-20): 32 greedy tokens identical to llama.cpp b11177 on CUDA and Vulkan for a raw prompt and a chat turn (llama.cpp CUDA -ngl 38 and CPU agree); a story prompt matches llama.cpp's CPU text, its CUDA build leaves it at a near-tie. Decode 72 tok/s on CUDA / 67-71 on Vulkan, prefill 999 / 1071-1098 tok/s, against llama.cpp `-ncmoe 6` 70-71 / 47 and 966-973 / 752 (§62; §59: 53 / 43 and 927 / 705; before §59: 18.9-26 / 17.8 decode with whole layers on the CPU). The official FP8, GPTQ-Int4 and NVIDIA NVFP4 safetensors (127 / 79 / 84 GB) do not fit this machine: each was cut to layers 0-3 and experts 0-31 (`tools/qwen35moe-truncate.py`) and matches transformers in fp32 on its dequantized weights (prompt logits and 16 greedy ids, CPU, Vulkan and CUDA); the GPTQ check found and fixed the zero point of symmetric checkpoints (Qwen stores 8, the plus-one rule read 9) |
| unsloth/Llama-3.3-70B-Instruct | llama | bartowski Q4_K_M (42.5 GB) | 2 GPUs | pass: identical to llama.cpp CUDA; llama.cpp Vulkan differs at a near-tie in one prompt |
| openai/gpt-oss-120b | gpt_oss | ggml-org MXFP4 (63.4 GB) | 2 GPUs + CPU | pass: harmony templates; one prompt identical, the other a spacing near-tie ("a,b = 0,1" / "a,b=0,1") with identical text after |
| Qwen/Qwen3.8-27B | qwen3_5 | lmstudio-community Q8_0 (29 GB); Qwen/Qwen3.8-27B-FP8 (30.9 GB) | 2 GPUs | Q8_0: identical to llama.cpp. FP8 safetensors vs transformers on the bf16 checkpoint (fp32, CPU): raw prompts identical, chat identical to the end of turn, teacher-forced logit difference mean 0.16–0.19 |
| Qwen/Qwen3.8-Flash-Next | qwen4exp | unsloth UD-IQ1_S (66.4 GB, 3 shards) | 2 GPUs + CPU | pass: tokenizer, templates and greedy text identical to llama.cpp. The MTP draft file (`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`) loads as the draft source (CLI `--draft`): acceptance 0.78 / 0.71 / 0.58 at k = 1 / 2 / 3 (benchmarks section 17.5) |

Fixed in this sweep (each with a regression test):

| Problem | Model | Layer | Fix | Test |
|---|---|---|---|---|
| `opt` not mapped | facebook/opt-125m | HF importer | `OptHfMapping` (learned positions minus their two-row offset through the new `TryMapSpecialGlobalTensor` hook, ReLU MLP, biases; post-norm and projected-embedding OPT refused with a reason) | tiny-random-opt Families case (`tools/mk_tiny_opt.py`) |
| Tokenizers without tokenizer.json (vocab.json + merges.txt) refused | facebook/opt-125m (and every GPT2Tokenizer / RobertaTokenizer-style checkpoint) | HF tokenizer translation | the tokenizer.json transformers' GPT2Converter builds is synthesized (ByteLevel split, `add_prefix_space`, special tokens, BOS template for `add_bos_token`) | `SlowBpeTokenizerTests` |
| Metaspace `prepend_scheme: first` treated as llama.cpp's prefix: `▁` after `<s>` in every chat prompt, `▁▁` before a leading space | mistralai/Mistral-7B-Instruct-v0.2 (non-legacy Llama-2-style tokenizer.json) | Core tokenizer + HF translation | neutral `tokenizer.space_prefix_scheme` ("first" / "always"; absent = llama.cpp's placement, so GGUF keeps matching llama.cpp) | `SentencePieceTests` |
| tokenizer_config.json's `pretokenize_regex` ignored (transformers 5 applies it over tokenizer.json's split): Devanagari vowel signs split differently | ornith-ai/Ornith-1.0-9B (Qwen3.5 derivatives) | HF tokenizer translation | a known `pretokenize_regex` selects the preset | `PretokenizeRegexTests` |

Not Sharplight bugs, recorded for reference: the official Qwen2.5 GGUFs embed an older chat template whose tool instructions print a
literal `{{"name": ...}}` (transformers renders that template identically); Mistral GGUF prompt ids follow llama.cpp's space-prefix
placement and so differ from transformers' after special tokens (intended: llama.cpp is the reference for GGUF); LFM3 GGUF could not be
compared with llama.cpp b11177, which lacks `lfm3` (checked against transformers by teacher forcing instead).

Open:

1. **Row invariance of speculative verification on qwen4exp.** A verification step (2-4 rows) must compute each row exactly as a
   one-row step does. Fixed: CPU matmuls (up to 4 rows run the single-row arithmetic), the Vulkan expert matmul (row-invariant
   steps stay on the expert matvec). `SpeculativeRowInvarianceTests` pass on Vulkan for tiny Llama, Qwen3.5, Qwen3.8-MoE,
   Qwen3-Next-MoE and Qwen3.8-Flash-Next. Open: (a) tiny Qwen3.8-Flash-Next on the CPU still differs in the last bits; it is not the
   n-gram embedding, the QSA indexer, attention or the matmuls (bisected with config variants and a one-layer model; dense and MoE
   Qwen pass), which leaves the hyper-connection mixers' CPU ops (Tile, the permuted ReduceSum) and the sigmoid-gated delta rule;
   (b) the real Qwen3.8-Flash-Next (UD-IQ1_S, two GPUs, n-gram table on the CPU) still meets plain greedy output at one near-tie
   with MTP (benchmarks section 17.5.2), so some op of the real model (or its CPU table gathers) is not row-invariant yet.
2. **OPT variants.** Post-norm OPT (`do_layer_norm_before = false`, OPT-350m) and projected embeddings (`word_embed_proj_dim` other than the
   hidden size) are refused by the mapping; both are small additions to the decoder (a post-norm layer flag and in/out projections).
3. **Larger safetensors.** bf16 checkpoints above ~30 GB were not run through the HF importer (only GGUF, and FP8 for Qwen3.8-27B), by
   the sweep's disk rule.

## 19. Hot-model sweep 2026-11-17

The product owner's request: the 20 most popular models per category, current rather than all-time, because older models run but many hot new
ones were untested. Selection rules:

- **Ranking.** Hub API, `GET /api/models?pipeline_tag=<tag>&sort=trendingScore|downloads&limit=50`, queried on 2026-11-17 with the tags named in
  each section. `downloads` is the Hub's 30-day count, `trendingScore` its current trending score; the tables give the 30-day downloads (dl30)
  and likes. Models created or updated in the last ~6 months come first; where a category has few new releases (vision) the list is filled with
  the most downloaded of the last 30 days.
- **Official checkpoints only.** The developer's own repository (openai, nvidia, Qwen, mistralai, microsoft, google, facebook, ...), and
  conversions or quantizations only from the developer itself or a trusted provider (unsloth, ggml-org, onnx-community, Xenova where it is the
  de-facto official ONNX). A hot model that exists only as community conversions is listed as "community only" and not tested. The publisher is
  recorded in the catalog entry (`publisher`) and in the tables as "Publisher".
- One entry per family and size; fine-tunes and re-uploads skipped. Licenses that restrict use (non-commercial, AGPL, gated) are marked.
- Already verified models (docs/compatible-models.md, `catalog/verified-models.json`) are listed with their earlier result.
- Downloads go to `~/models/hot-b`; references run in the sandboxed venvs (transformers 5.23, float32, CPU).

Architecture descriptions in the "needs arch" cells are read from the Hub metadata (`model_type`, class names, file lists, model cards), not from
the modeling code; each needs its own read before it is estimated. "n/a" in the release / downloads cells: not queried individually.

Status legend: **verified** (this sweep or earlier: output compared with the reference), **needs arch** (the architecture is not implemented; the
column says what is missing), **community only**, **not run** (selected, not reached in this round).

### 19.1 Speech to text (`automatic-speech-recognition`, trending + downloads)

| # | Model | Publisher | Released | dl30 / likes | Format | Status |
|---|---|---|---|---|---|---|
| 1 | nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B | NVIDIA | 2026-10-07 | 85k / 3.4k | safetensors (`nemo_speechlm`, 33.7 B) | needs arch: speech-LM wrapper (`Nemotron3_5TranscribeForConditionalGeneration`); non-commercial "other" license; no GGUF/ONNX from NVIDIA |
| 2 | nvidia/nemotron-3.5-asr-streaming-0.6b | NVIDIA | 2026-05-15 | 481k / 1.3k | `.nemo`, NVIDIA's own `q8_0.gguf`, HF `nemotron3_5_asr` | **verified (round 5)**: cache-aware streaming FastConformer, token-exact vs transformers on CPU and Vulkan (section 13.3); "other" license |
| 3 | openai/whisper-large-v3 | OpenAI | 2023-11 | 3.3M / 6.8k | HF, whisper.cpp, GGUF | verified (section 13.1) |
| 4 | openai/whisper-large-v3-turbo | OpenAI | 2024-10 | 4.8M / 3.6k | HF, whisper.cpp ggml | verified |
| 5 | Qwen/Qwen3-ASR-1.7B | Alibaba (Qwen) | 2026-01-28 | 1.6M / 1.3k | HF (both layouts), GGUF | verified (section 13.2) |
| 6 | Qwen/Qwen3-ASR-0.6B | Alibaba (Qwen) | 2026-01-28 | 306k (`-hf`: 527k) / 400 | HF `-hf` | **verified this sweep**: CPU token-exact vs transformers on jfk and LibriSpeech (auto language and English forced); Vulkan: jfk identical, LibriSpeech differs at one comma (section 19.1.1) |
| 7 | nvidia/parakeet-tdt-0.6b-v3 | NVIDIA | 2025-08-04 | 529k / 1.3k | HF `parakeet_tdt`, GGUF | verified (section 13) |
| 8 | microsoft/VibeVoice-ASR | Microsoft | 2026-01-21 | 719k / 1.3k | safetensors (`vibevoice`, 8.7 B) | **verified (2026-11-18)**: acoustic + semantic tokenizers (conv encoders) feeding a Qwen2 decoder with speaker-diarized, timestamped long-form output; token-exact greedy vs transformers on jfk.wav and a two-speaker conversation, CPU and Vulkan (section 13.4); MIT |
| 9 | mistralai/Voxtral-Mini-4B-Realtime-2602 | Mistral AI | 2026-01-21 | 1.5M / 1.1k | safetensors (`voxtral_realtime`, 4.4 B) | **verified (round 5)**: causal streaming audio tower and delayed-token decoder, token-exact vs transformers on CPU and Vulkan (section 13.3) |
| 10 | CohereLabs/cohere-transcribe-03-2026 | Cohere Labs | 2026-03-24 | 94k / 1.2k | HF `cohere_asr` (gated, auto), handy-computer GGUF | **verified (2026-11-19)**: FastConformer encoder projected to a transformer decoder, token-exact greedy vs transformers on CPU, Vulkan and CUDA, 35 s waveform chunking (section 13.5); Apache-2.0. The `cohere-transcribe-arabic-07-2026` variant could not be checked (the gate is not approved for the machine's token: HTTP 403) |
| 11 | ibm-granite/granite-speech-5.0-2b | IBM | 2026-10-07 | 11k / 85 | HF `granite_speech` (2.3 B) | needs arch: conformer encoder + window Q-former projector + Granite LLM (the Granite text model is supported) |
| 12 | google/medasr | Google | 2025-12-18 | 7k / 389 | HF `lasr_ctc` (105 M, gated, auto) | needs arch: LASR conformer CTC; Health AI license |
| 13 | ai-sage/GigaAM-v3 | Sber | 2025-11-19 | 342k / 210 | `pytorch_model.bin` (`gigaam`, MIT) | **verified** (CPU, Vulkan, CUDA) in section 41 (#279): all four revisions (e2e / raw, RNN-T / CTC) |
| 14 | nvidia/parakeet-ctc-1.1b | NVIDIA | 2023-12-28 | 47k / 67 | HF `parakeet_ctc`, NVIDIA's own `q8_0.gguf` | not run (maps like the verified parakeet-ctc-0.6b) |
| 15 | moonshine-ai/moonshine-streaming-medium | Moonshine AI | 2026-01-06 | 44k / 35 | HF `moonshine_streaming` | needs arch: sliding-window streaming encoder |
| 16 | kyutai/stt-2.6b-en | Kyutai | 2025-06-06 | 0 / 128 | safetensors (moshi) | **supported** (section 45.1, #875): `MoshiImporter` + `MoshiSpeechRecognizer`; verified on kyutai/stt-1b-en_fr (CPU), the 2.6b itself is #931 |
| 17 | facebook/omniASR-LLM-7B | Meta | 2025-11-27 | 0 / 49 | fairseq2 checkpoint | needs arch: wav2vec2 encoder + LLM decoder in fairseq2 layout |
| 18 | nvidia/canary-qwen-2.5b | NVIDIA | 2025-06-26 | 25k / 474 | `.nemo` | needs a `.nemo` (tar of NeMo checkpoint) reader plus the FastConformer + Qwen3 SALM wrapper |
| 19 | openai/whisper-small | OpenAI | 2022-09 | 4.5M / 657 | HF, whisper.cpp | verified |
| 20 | facebook/wav2vec2-base-960h | Meta | 2022-03 | 1.8M / 418 | HF | verified (section 13.1) |

Community-only hot models, not tested: fluid-speech-pro (FluidVoice-Labs), SOV-Transcribe-1, moondream/parakeet-ultra and
handy-computer/*-gguf re-uploads of the NVIDIA models (the transcribe.cpp GGUF files were already run in section 13.1), indic and language
fine-tunes. Systran/faster-whisper-* (CTranslate2, 1.7-6.3M dl30) is a trusted conversion of the OpenAI models but the CTranslate2 `model.bin`
format has no importer; the same models import from the OpenAI checkpoints.

#### 19.1.1 Qwen3-ASR 0.6B

`Qwen/Qwen3-ASR-0.6B-hf` through the existing `qwen3_asr` mapping, no code change: the fixtures come from
`tests/Sharplight.Speech.Tests/tools/make_qwen3_asr_fixtures.py` (transformers 5.23, float32; `Fixtures/qwen3-asr-0.6b.json`), the test is
`Qwen3AsrParityTests.SmallModelTokensMatchTransformers`.

- CPU: greedy ids identical on jfk.wav and LibriSpeech 1272-128104-0004, language auto-detected ("English") and forced.
- Vulkan: jfk identical; LibriSpeech drops one comma ("a sort of, up guards" against "a sort of up guards"). It is a near-tie: after "a sort of" the reference
  logits of "," and "up" are 29.405 and 29.402 (gap 0.004), which the GPU path's f16 compute resolves the other way. The test leaves that one clip
  out on Vulkan.

### 19.2 Text to speech incl. voice cloning (`text-to-speech`, trending + downloads)

| # | Model | Publisher | Released | dl30 / likes | Format | Status |
|---|---|---|---|---|---|---|
| 1 | Zyphra/ZONOS3-Mini | Zyphra | 2026-11-09 | 94k / 501 (trending #1) | Zyphra repository (no `config.json`; `-hf` conversion and a GGUF by AtomicChat, community) | not run: needs inspection of the architecture; voice cloning |
| 2 | hexgrad/Kokoro-82M | hexgrad | 2024-12-26 | 13.0M / 7.4k | PyTorch folder; onnx-community ONNX (877k) | verified (section 12) |
| 3 | k2-fsa/OmniVoice | k2-fsa | 2026-03-30 | 4.2M / 1.7k | safetensors (`omnivoice`, 613 M) | **verified, voice cloning and voice design (section 12)**: masked-diffusion acoustic model (Qwen3-0.6B over 8 audio codebooks, bidirectional, 32 unmasking steps with guidance) + the Higgs Audio v2 tokenizer (section 16); logits 6e-7, greedy codes identical, audio 2.5e-6 against the official package (CPU and Vulkan). Licenses (approved by the owner, shown in Studio's Discover as the catalog entry's license and notes, and installed with the model): code Apache 2.0, pre-trained weights CC-BY-NC (non-commercial, from its Emilia training data), bundled audio tokenizer the Boson Higgs Audio 2 community license (a Llama-3-style agreement, an expanded license from Boson AI needed above 100k annual active users). Like XTTS (CPML), Studio has no accept step: the notice is the catalog entry's license badge and notes |
| 4 | coqui/XTTS-v2 | Coqui | 2023-10-31 | 5.2M / 4.0k | PyTorch folder | verified, voice cloning (section 12); CPML non-commercial license |
| 5 | ResembleAI/chatterbox | Resemble AI | 2025-04-24 | 2.5M / 1.9k | safetensors folder | verified, voice cloning |
| 6 | SWivid/F5-TTS | SWivid | 2024-10-07 | 1.4M / 1.2k | safetensors | verified, voice cloning |
| 7 | Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice (+ 0.6B-Base, 0.6B-CustomVoice, 1.7B-VoiceDesign, Qwen3-TTS-Tokenizer-12Hz) | Alibaba (Qwen) | 2026-01-21 | 1.17M (family 3.4M) / 2.2k | HF `qwen3_tts` (0.9-1.7 B), tokenizer `qwen3_tts_tokenizer_12hz` | 0.6B-CustomVoice verified (section 12); 1.7B-CustomVoice verified with an instruction from its llama.cpp GGUF pair and the safetensors import (#926, section 12); **1.7B-Base, 0.6B-Base (voice cloning: ECAPA-TDNN speaker encoder, in-context prompt with the reference's frames, or the speaker embedding alone) and 1.7B-VoiceDesign (instructions) verified 2026-11-26** (section 12; there is no 0.6B-VoiceDesign) |
| 8 | openbmb/VoxCPM2 | OpenBMB | 2026-04-03 | 980k / 1.8k | safetensors (2.3 B, BF16; `audiovae.pth` 377 MB) | **verified (2026-11-19, section 12.3)**: MiniCPM-4 text-semantic and residual language models, local encoder and diffusion transformer over 4-frame AudioVAE latent patches, AudioVAE V2 (16 kHz in, 48 kHz out); voice design, cloning, continuation prompts, streaming; teacher forced against the official `voxcpm` 2.0.3 package with its noise: audio 113-116 dB SNR on CPU, Vulkan and CUDA; Apache 2.0 |
| 9 | FunAudioLLM/Fun-CosyVoice3-0.5B-2512 | Alibaba (FunAudioLLM) | 2025-12 | n/a | PyTorch folder | verified, voice cloning |
| 10 | fishaudio/drama-3 | Fish Audio | 2026-10-01 | 44k / 1.3k (Jmica GGUF community: 559k) | safetensors | not run: architecture not inspected; license to check |
| 11 | fishaudio/s2-pro | Fish Audio | 2026-03-09 | 46k / 1.5k | safetensors | not run (Fish "dual-AR" with DAC codec; the DAC codec is supported) |
| 12 | microsoft/VibeVoice-1.5B | Microsoft | 2025-08-25 | 216k / 2.5k | safetensors (`vibevoice`, 2.7 B) | **verified (2026-11-18)**: Qwen2 LM + diffusion head over continuous acoustic latents (7.5 Hz tokenizers), multi-speaker scripts, voice prompts, streaming; teacher forced against transformers on CPU and Vulkan (section 12.1); MIT |
| 13 | OpenMOSS-Team/MOSS-TTS-Local-Transformer | OpenMOSS | 2026-02-08 | 204k / 32 | safetensors | not run |
| 14 | gradium/phonon-31m-en | Gradium | 2026-10-19 | 321k / 167 | safetensors (31 M) | not run (small; candidate for a quick bring-up) |
| 15 | KittenML/kitten-tts-nano-0.8, kitten-tts-2-mini | KittenML | 2026-02-19 / 2026-11-13 | 261k / 2.8k | ONNX (Kokoro-style StyleTTS 2) | not run (ONNX graph; the espeak phonemizer is the open part) |
| 16 | ai4bharat/indic-parler-tts | AI4Bharat | 2024-10-28 | 176k / 581 | safetensors (Parler: T5 + DAC decoder LM) | needs arch `parler_tts` (DAC codec supported) |
| 17 | microsoft/speecht5_tts | Microsoft | 2023-02-02 | 172k / 852 | safetensors | needs arch `speecht5` (+ HiFi-GAN vocoder, x-vector speaker) |
| 18 | canopylabs/orpheus-3b-0.1-ft | Canopy Labs | 2025 | n/a | safetensors (gated, auto); unsloth mirror | verified through the unsloth mirror (section 12) |
| 19 | OuteAI/OuteTTS-0.2-500M | OuteAI | 2024 | n/a | GGUF | verified (section 12) |
| 20 | sesame/csm-1b | Sesame | 2025 | n/a | safetensors (gated, auto) | verified, CPU and Vulkan (section 12; no audio context) |
| 21 | nari-labs/Dia-1.6B | Nari Labs | 2025 | n/a | safetensors (original layout, 6.4 GB) + descript/dac_44khz | **verified (2026-11-19, section 12.2)**: dialogue TTS with `[S1]`/`[S2]` tags, delay-pattern DAC codebooks, classifier-free guidance, audio-prompt voices; teacher-forced logits 2e-4, greedy sequences identical, DAC audio 4e-5 against transformers on CPU and Vulkan; Apache 2.0 |
| 22 | 2Noise/ChatTTS | 2Noise | 2024 | n/a | safetensors (`asset/`: `gpt/` Llama, `DVAE`, `Vocos`, `Decoder`, `Embed`; `spk_stat.pt`) | not run: needs arch (inspected 2026-11-19, revision 1a3c04a): a 20-layer Llama of width 768 (12 heads, `asset/gpt/`) over BERT-tokenized text (`asset/tokenizer/`, WordPiece) whose audio rows are the sum of 4 code embeddings (626 each, `Embed.safetensors`) with 4 code heads and a text head (the optional refine-text stage), a random speaker sampled from the per-dimension mean and deviation in `spk_stat.pt` and put in at the `[spk_emb]` token (not checked in the code), the DVAE decoder (`DVAE.safetensors`: GFSQ dequantization of the codes, levels 5,5,5,5 in 2 groups with 2 residual stages, 12 ConvNeXt blocks of width 512) to 100-bin mels, and Vocos (mel 100, width 512, 8 layers; the Vocos mel 24 kHz path exists for F5-TTS) at 24 kHz; the Llama decoder, WordPiece and Vocos exist, the DVAE decoder graph and the 4-head code sampler are new; sampled (temperature 0.3, top-p 0.7, top-k 20), so parity is teacher-forced logits; CC-BY-NC-4.0 (non-commercial; a `licenseNotice` would be needed) |

Community only: ampixa/sanoTTS, remsky/kokoro-inno-clone-tuner, pnnbao-ump VieNeu-TTS (a fine-tune family), drbaph/Higgs-Audio-v3-Studio,
HoppouAI/Breeze-TTS-2.cpp, audio-cpp/* GGUF collections (a third-party runtime's conversions; not tested).

### 19.3 Audio: codecs, music generation, separation, embeddings and classification, VAD (`audio-to-audio`, `audio-classification`, `voice-activity-detection`, `text-to-audio`)

| # | Model | Publisher | Released | dl30 / likes | Format | Status |
|---|---|---|---|---|---|---|
| 1 | facebook/encodec_24khz | Meta | 2023 | n/a | HF | verified (section 16; CPU, Vulkan, CUDA) |
| 2 | descript/dac_44khz | Descript | 2023 | n/a | HF | verified (CPU, Vulkan, CUDA) |
| 3 | kyutai/mimi | Kyutai | 2024 | n/a | HF | verified (CPU, Vulkan, CUDA) |
| 4 | Qwen/Qwen3-TTS-Tokenizer-12Hz | Alibaba (Qwen) | 2026-01-21 | 57k / 103 | HF `qwen3_tts_tokenizer_12hz` (171 M) | verified: codes token-exact, decode relative RMS 6e-6 (CPU and Vulkan; section 16) |
| 5 | neuphonic/neucodec | Neuphonic | 2025-06-19 | 49k / 194 | safetensors (630 M, gated auto) | not run: FSQ codec with a Wav2Vec2-BERT semantic encoder |
| 6 | nvidia/bigvgan_v2_22khz_80band_256x (+ 44khz 128band) | NVIDIA | 2024-07-15 | 1.8M, 1.7M / 43, 85 | PyTorch (`bigvgan` package) | not run: vocoder (snake activations, anti-aliased upsampling); mel to wave |
| 7 | ACE-Step/Ace-Step1.5 | ACE-Step | 2026-01-23 | 105k / 976 | safetensors + 5 Hz LM (`acestep`) | turbo transformer verified (section 16: latents 8.1e-6 CPU / 2.8e-4 Vulkan, audio 4.3e-5 / 8.3e-4); the autoencoder is Oobleck (not a DCAE), the text encoder Qwen3-Embedding; not done: the 5 Hz LM planner (Qwen3-style, audio codes through the FSQ tokenizer and detokenizer for cover and structured generation), the base and SFT transformers (guidance), reference audio |
| 8 | stabilityai/stable-audio-3-medium (small-sfx, small-music; -base variants; -optimized) | Stability AI | 2026-05-17 | 134k / 620 | safetensors (stable-audio-3 / stable-audio-tools layout: `model.safetensors` + `model_config.json` + `t5gemma-b-b-ul2/`) | **small-music-base, small-sfx-base and medium-base verified** (section 16; `Sharplight.Import.StableAudio`, arch `stable_audio_3`: final latents after 8 guided Euler steps vs the stable-audio-3 package 65.8 / 91.5 / 85.6 dB SNR on CPU, 56.5 / 92.6 / 81.1 dB on Vulkan, 74.1 / 97.6 / 84.6 dB on CUDA); the post-trained models' ping-pong sampler is implemented and checked on the base weights, but the post-trained repositories themselves are not verified (no access). Access: the post-trained `stable-audio-3-{medium, small-music, small-sfx}` are gated and this account has no access (403); the `*-base` repositories and `stable-audio-3-optimized` are open. Architecture differs from Open 1.0 in every part: T5Gemma encoder (Gemma2-style, 12 layers, 256 tokens, no BOS/EOS, learned padding row), `seconds_total` only (expo Fourier features), DiT with adaLN (gate `sigmoid(1 - g)`), 64 memory tokens, partial RoPE, qk RMS norm, SwiGLU, a constant local add-conditioning row (inpaint inputs zero), rectified flow; the "SAME" transformer autoencoder (256-dim latents at 4096 samples/frame, differential attention with DyT norms in 34-token chunks with midpoint shift, a patched 256-sample output); sampling: Euler on a LogSNR schedule (−6.2 → 2, forced endpoints) with APG guidance for the base models (50 steps, CFG 7), pingpong 8 steps for the post-trained ones. Reference: the `stable-audio-3` GitHub package (torch, runs on CPU). License as row 9 plus the Gemma Terms of Use. |
| 9 | stabilityai/stable-audio-open-1.0 | Stability AI | 2024-05-24 | 23k / 2.0k | safetensors (gated) | verified (section 16): diffusers layout, T5 rows 120 dB, final latents 92.2 dB (CPU) / 80.2 dB (Vulkan) / 89.1 dB (CUDA), audio 74.7 / 62.6 / 70.8 dB SNR vs diffusers with the same noise; same Community License as row 8 |
| 10 | facebook/musicgen-small, -medium | Meta | 2023-06-08 | 194k, 2.0M / 533, 179 | HF `musicgen` | small and medium verified (section 16; CPU, Vulkan, CUDA; CC-BY-NC, in the verified catalog); large and stereo-small / -medium verified on CPU and CUDA (#732); musicgen-melody and -stereo-melody verified on CPU, Vulkan and CUDA (#862) |
| 11 | m-a-p/YuE2-3B | M-A-P | 2026-09-09 | 21k / 1.3k | safetensors | needs arch: two-stage LM (Llama-style, supported) + xcodec-style audio codec |
| 12 | MiniMaxAI/MiniMax-Music3 | MiniMax | 2026-08-07 | 5k / 1.5k | safetensors | not run: size and architecture not inspected |
| 13 | google/magenta-realtime-2 | Google | 2026-05-28 | 18k / 267 | not inspected | not run |
| 14 | MIT/ast-finetuned-audioset-10-10-0.4593 | MIT CSAIL | 2022-11-14 | 1.9M / 392 | HF `audio-spectrogram-transformer` (87 M) | not run: ViT over fbank patches; needs an audio-classification task or reuses the CLAP audio path |
| 15 | laion/clap-htsat-fused | LAION | 2023-02-16 | 9.4M / 179 | HF `clap` | verified (#865, section 16: fusion branch for audio longer than 10 s) |
| 16 | pyannote/segmentation-3.0, pyannote/speaker-diarization-community-1 | pyannote | 2023-09-22 / 2025-04-15 | 4.7M, 4.9M / 2.7k, 4.6k | PyTorch (gated auto) | not run: PyanNet (SincNet + LSTM) segmentation; powerset decoding |
| 17 | nvidia/Nemotron-3-Diarization | NVIDIA | 2026-09-01 | 232k / 842 | safetensors (`nemotron3_diarization`, 99 M); onnx-community ONNX | not run: streaming Sortformer-style diarizer |
| 18 | snakers4/silero-vad v5 / v6 | Silero | 2025 | n/a | ONNX | v5 verified (section 16; CPU, Vulkan, CUDA); v6.2 only as handy-computer GGUF (community) |
| 19 | nvidia/NVIDIA-NemotronLabs-RE-USE | NVIDIA | 2026-07-22 | 48k / 230 | safetensors | not run: speech enhancement (ReUSE) |
| 20 | facebook/htdemucs family, m-a-p/MERT-v1-95M, audeering/wav2vec2-large-robust-24-ft-age-gender (2.4M), facebook/audiobox-aesthetics (367k) | Meta, M-A-P, audeering | various | | HF | htdemucs verified (KeighBee conversion, section 16; CPU, Vulkan, CUDA; in the verified catalog); the rest not run (wav2vec2-family encoders with heads: reuse the wav2vec2 graph) |

Community only: audio-cpp/* GGUF collections, JusperLee/TIGER-DnR (separation research code, community of the paper's authors, not tested),
chenmozhijin/BSRoformer-GGUF (500k-ish), handy-computer silero / sortformer GGUF files, RVC voice models.

### 19.4 Vision (`image-classification`, `image-feature-extraction`, `object-detection`, `image-segmentation`, `mask-generation`, `depth-estimation`, `image-to-text`, `image-to-image`, `keypoint-detection`)

Few vision models are new, so the lists mix new releases (DINOv3, SAM 3, RF-DETR, YOLO26, GLM-OCR, DA3, RMBG-3.0) with the most downloaded of the
last 30 days.

| # | Task | Model | Publisher | Released | dl30 / likes | Status |
|---|---|---|---|---|---|---|
| 1 | classification | google/vit-base-patch16-224 | Google | 2022 | 15.7M / 1.1k | verified (section 14) |
| 2 | classification | timm/mobilenetv3_small_100.lamb_in1k | Ross Wightman (timm) | 2022-12 | 8.4M / 160 | **verified round 9** (section 14): small and large, logits 7.5e-5 / 1.0e-4 of timm, CPU and Vulkan |
| 3 | classification | timm/resnet50.a1_in1k, resnet18, resnet34, wide_resnet50_2 | timm | 2023 | 0.6-1.9M | verified |
| 4 | classification | timm/efficientnet_b0.ra_in1k, tf_efficientnetv2_s | timm | 2022-12 | 0.7M, 3.6M | **verified round 9** (section 14): B0 8.3e-5, V2-S (`tf_`, same padding, 300 px) 1.4e-4, CPU and Vulkan |
| 5 | classification | Falconsai/nsfw_image_detection | Falconsai | 2023-10 | 1.6M / 1.2k | verified (ViT) |
| 6 | embedding | facebook/dinov3-vitl16 / vitb16 / vits16 / vith16plus (lvd1689m) | Meta | 2025-08 | 697k / 344k / 174k / 60k | **vits16 and vitb16 verified round 9** (section 14: CLS embedding 2e-6 on a 224 px input, CPU and Vulkan); vitl16 / vith16plus (gated MLP) map the same way, not run; Meta license, gated (`HF_TOKEN`) |
| 7 | embedding | facebook/dinov2-base, -small, -large, dinov2-with-registers | Meta | 2023 | 3.6M / 2.5M / 0.6M | base, small, with-registers verified; large maps the same, not run |
| 8 | embedding | openai/clip-vit-*, google/siglip*, siglip2 | OpenAI, Google | 2021-2025 | | verified (several) |
| 9 | detection | Ultralytics/YOLO26 | Ultralytics | 2026-01-26 | 28k / 269 | needs work: YOLO26 NMS-free end-to-end head (ONNX export import exists for v8 / v10 / 11); AGPL-3.0 |
| 10 | detection | Roboflow/rf-detr-large | Roboflow | 2026-05-11 | 2.8k / 27 | **verified round 10** (section 14: `rf_detr`, same five detections as transformers, boxes within 0.3 px, CPU and Vulkan, also from an `.slm`); Apache-2.0 |
| 11 | detection | PekingU/rtdetr_r50vd, r101vd, v2_r18vd, r18vd | PekingU / Baidu | 2024-25 | 1.2M, 232k, 173k | verified |
| 12 | detection | microsoft/table-transformer-structure-recognition | Microsoft | 2022-10 | 1.24M / 245 | **verified this sweep**: 13 detections (rows, columns, column header, table) as transformers, CPU and Vulkan |
| 13 | detection | microsoft/table-transformer-detection, hustvl/yolos-small, facebook/detr-resnet-50 | Microsoft, HUST, Meta | 2022 | 270k, 756k, 84k | verified |
| 14 | layout | PaddlePaddle/PP-DocLayoutV3_safetensors | Baidu | 2026-01-20 | 817k / 59 | needs arch `pp_doclayout_v3` (RT-DETR family with a PP-HGNetV2 backbone and mask head) | **Verified round 11** (section 14): `pp_doclayout_v3`, same ten detections in the same reading order as transformers on a synthetic 800 px page, boxes within 1 px, CPU, Vulkan and `.slm`; masks and reading order in `DetectedObject`; Apache-2.0 |
| 15 | segmentation | facebook/sam3, sam3.1 | Meta | 2025-11-07 / 2026-03-26 | 2.0M, 155k / 6.8k, 1.5k | needs arch `sam3` (gated: manual; Meta SAM license); the SAM 2 image path is verified |
| 16 | segmentation | facebook/sam2.1-hiera-large, -small, -tiny, -base-plus | Meta | 2024-09 | 272k, 171k, 163k | tiny verified; the others map the same way, not run |
| 17 | matting | ZhengPeng7/BiRefNet, briaai/RMBG-2.0 | ZhengPeng, Bria | 2024 | 1.0M, 395k | verified; briaai/RMBG-3.0 (2026-11-10, 8.1 B, "other" license) and RMBG-1.4 (SegFormer-style IS-Net, 235k) not run |
| 18 | segmentation | nvidia/segformer-b0 / b2 / b5, facebook/mask2former-swin-large-ade-semantic, CIDAS/clipseg-rd64-refined | NVIDIA, Meta, CIDAS | 2022-23 | 285k, 362k, 387k | segformer verified; Mask2Former and CLIPSeg need arch |
| 19 | depth | depth-anything/Depth-Anything-V2-Small / Base / Large-hf | TikTok / HKU | 2024-06 | 1.3M, 81k, 206k | verified |
| 20 | depth | depth-anything/DA3-SMALL / DA3-LARGE / DA3METRIC-LARGE / DA3MONO-LARGE | ByteDance | 2025-11-13 | 174k, 473k, 458k, 200k | **SMALL and LARGE verified round 10** (section 14: `da3_depth`, depth 3.1e-5 / 1.8e-5 of the authors' network, CPU and Vulkan, also from an `.slm`); BASE maps the same, not run; the METRIC and MONO variants (plain DPT head with a sky branch) need a second head; LARGE is CC-BY-NC |
| 21 | depth | apple/DepthPro | Apple | 2024-10 | 6k / 565 | needs arch (two-scale DINOv2 patches + FOV head); Apple research license |
| 22 | OCR | zai-org/GLM-OCR | Z.ai | 2026-01-30 | 1.8M / 2.2k | **verified round 10** (greedy "Text Recognition:" text identical to transformers, CPU, Vulkan and `.slm`) and **behind `ITextRecognizer` since round 11** (section 14: tasks text, formula, table identical to transformers; `DocumentReader` pairs it with PP-DocLayoutV3); no multi-token prediction yet (the engine has no image rows) |
| 23 | OCR | microsoft/trocr-base-printed, -handwritten, -small-handwritten | Microsoft | 2022 | 349k, 132k, 245k | verified |
| 24 | OCR | PaddlePaddle/PP-OCRv5_server_det, _rec, UVDoc, PP-LCNet doc-orientation | Baidu | 2025 | 432k, 156k, 452k, 330k | needs a Paddle importer (inference graphs) |
| 25 | OCR | naver-clova-ix/donut-base, facebook/nougat-base, tiiuae/Falcon-OCR | NAVER, Meta, TII | 2022-2026 | 58k, 2k, 6k | needs arch (Donut / Nougat: Swin encoder + mBART decoder; Falcon-OCR not inspected) |
| 26 | upscaling | Real-ESRGAN x4plus, SwinIR classical x4 | xinntao, JingyunLiang | 2021 | | verified |
| 27 | pose | usyd-community/vitpose-base-simple (+ plus-base, plus-large, plus-huge) | USYD (ViTPose authors) | 2025-01-08 | 317k, 55k, 28k, 47k | needs a keypoint task (ViT backbone with a deconvolution / simple head; heat-map decode) |
| 28 | pose | facebook/sapiens2-pose-0.4b / 1b / 5b | Meta | 2026-04-23 | 10k, 51k, 15k | needs arch `sapiens2` (Meta license) |

Community only: Comfy-Org/* repacks of official models (BiRefNet, Depth-Anything-3), qualcomm/* on-device exports, Arm/*, pixai taggers.

### 19.5 Results of this round (2026-11-17)

New verifications (catalog entries added, publisher recorded):

| Model | Publisher | Format | Check | Result |
|---|---|---|---|---|
| Qwen/Qwen3-ASR-0.6B-hf | Alibaba (Qwen) | safetensors | greedy ids vs transformers (fp32), jfk and LibriSpeech, auto and English | CPU identical (4 of 4); Vulkan jfk identical, LibriSpeech one comma differs (19.1.1) |
| microsoft/table-transformer-structure-recognition | Microsoft | safetensors | detections, boxes, scores vs transformers on a table image (640 px canvas) | identical detections, boxes within 2 px, scores within 0.02; CPU and Vulkan |

Not reached in this round, in the order they would be taken next (each is a new architecture, none is a quick check): DINOv3 (ViT with RoPE: the
DINOv2 path plus a rotary position op), Granite Speech (conformer encoder, section 13's `ConformerEncoder`, plus an autoregressive decoder;
Cohere Transcribe was done on 2026-11-19, section 13.5), MobileNetV3 / EfficientNet (depthwise + squeeze-excite blocks on the existing `Conv` ops), GLM-OCR, ViTPose (needs a
`keypoint-detection` task kind), Moonshine streaming (the other streaming ASR models, Nemotron 3.5 ASR streaming and Voxtral
Realtime, were done in round 5, section 13.3).

## 20. Hot-model sweep 2026-11-17 (text generation, vision-language, embeddings and rerankers)

The sweep of section 17 ranked models by all-time downloads. This one takes the currently hot models: Hugging Face `trendingScore`,
downloads of the last 30 days (`downloads` of the Hub API) and likes, released or updated in roughly the last six months, one entry per
family and size. Only official checkpoints are tested: the developer's own repositories, and quantized variants only from the developer
or trusted providers (unsloth, ggml-org, bartowski, lmstudio-community, RedHatAI / neuralmagic for FP8). A hot model that exists only as
community conversions is listed with that note and not tested. Models that fit one 32 GB GPU run as the original checkpoint (up to
about 30 GB) or GGUF Q4_K_M; larger ones as GGUF with the CPU as fallback device, otherwise they are listed with the reason.

Sources (queried 2026-11-17, `limit=100`, with `expand[]=downloads,likes,trendingScore,createdAt,safetensors,gguf`):

```
GET https://huggingface.co/api/models?pipeline_tag=text-generation&sort=trendingScore
GET https://huggingface.co/api/models?pipeline_tag=image-text-to-text&sort=trendingScore
GET https://huggingface.co/api/models?pipeline_tag=feature-extraction&sort=trendingScore      (and sentence-similarity)
GET https://huggingface.co/api/models?pipeline_tag=text-ranking&sort=trendingScore
GET https://huggingface.co/api/models?filter=base_model:quantized:<repo>&sort=downloads        (the most used quantization of a model)
```

Method: `bench/ParitySweep` and `tools/parity/` as in section 17 (tokenizer: 7 texts; chat template: 4 conversations incl. tools; greedy
48 tokens against transformers fp32 for safetensors, against llama.cpp b11177 on Vulkan and CPU for GGUF with the near-tie policy). Where
a GGUF embeds a template that differs from the original repository's, transformers renders the GGUF's template. Image inputs: the CLI
(`--image`, `--mmproj`) against `llama-mtmd-cli` b11177, greedy, one synthetic image (a red square, a blue circle, a green triangle and
the text "HELLO 42") with the same prompt and the same thinking setting. Embeddings and rerankers: `Sharplight.Embeddings.Tests`
`ReferenceTests` (cosine against sentence-transformers, rerank logits against the model's own transformers code).


### 20.1 Hot-model sweep 2026-11-17: text generation

Selection (trending rank within `pipeline_tag=text-generation` and, where marked VL, `image-text-to-text`; "dl30" = downloads in the last 30
days, "trend" = Hub trendingScore at query time):

| # | Model | Released | dl30 / likes / trend | Size and format tested | Publisher | Status |
|---|---|---|---|---|---|---|
| 1 | Qwen/Qwen3.8-27B (VL) | 2026-08-05 | 6.9 M / 20.4 k / 481 | Q8_0 and FP8 (section 17) | Alibaba Cloud (Qwen) | verified in section 17 |
| 2 | google/gemma-4-31B-it (VL) | 2026-03-11 | 6.3 M / 4.4 k / 35 | unsloth Q4_K_M 18.3 GB + mmproj | Google | see 20.1.1 |
| 3 | Qwen/Qwen3.5-9B (VL) | 2026-02-27 | 6.2 M / 2.4 k / 32 | unsloth Q4_K_M 5.7 GB + mmproj | Alibaba Cloud (Qwen) | see 20.1.1 |
| 4 | Qwen/Qwen3.5-4B (VL) | 2026-02-27 | 4.8 M / 1.2 k / 26 | BF16 safetensors 9 GB; unsloth Q4_K_M + mmproj | Alibaba Cloud (Qwen) | see 20.1.1 |
| 5 | Qwen/Qwen3.6-35B-A3B (VL) | 2026-04-15 | 3.9 M / 3.1 k / 30 | unsloth UD-Q4_K_M (section 17) | Alibaba Cloud (Qwen) | verified in section 17 |
| 6 | Qwen/Qwen3.8-Flash-Next (VL, 180 GB) | 2026-08-24 | 3.0 M / 7.3 k / 64 | unsloth UD-IQ1_S, 2 GPUs + CPU (section 17) | Alibaba Cloud (Qwen) | verified in section 17 |
| 7 | NousResearch/Arete-27B (VL) | 2026-11-06 | 10.7 k / 679 / 95 | bartowski Q4_K_M 17.2 GB + mmproj | Nous Research | see 20.1.1 |
| 8 | Nanbeige/Nanbeige4.3-33B | 2026-10-24 | 23.8 k / 1.1 k / 18 | bartowski Q4_K_M 20.8 GB | Nanbeige | see 20.1.1 |
| 9 | RecursiveSI/flint | 2026-10-21 | 59.3 k / 1.4 k / 28 | unsloth UD-Q4_K_XL 25 GB | RecursiveSI | see 20.1.1 |
| 10 | KRAFTON/Raon-1-nano | 2026-10-29 | 1.9 k / 148 / 49 | not run | KRAFTON | unsupported architecture (20.1.2); supported since #123 (section 26) |
| 11 | nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B | 2026-10-16 | 15.2 k / 265 / 18 | not run | NVIDIA | unsupported architecture (20.1.2) |
| 12 | maxwell-model/Maxwell-V1-Flash | 2026-10-13 | 287 / 124 / 122 | not run (36.8 GB bf16, remote code) | Maxwell | unsupported architecture (20.1.2) |
| 13 | LiquidAI/LFM3-1.7B | 2026-10-23 | 110 k / 1.9 k / 49 | section 17 | Liquid AI | verified in section 17 |
| 14 | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B | 2026-10-05 | 158 k / 463 / 47 | catalog entry (unsloth GGUF) | NVIDIA | verified earlier (catalog) |
| 15 | openai/gpt-oss-120b | 2025-08-04 | 2.4 M / 5.5 k / 22 | ggml-org MXFP4, 2 GPUs + CPU (section 17) | OpenAI | verified in section 17 |
| 16 | meta-llama/Llama-3.1-8B-Instruct | 2024-07-18 | 4.2 M / 9.0 k / 57 | section 17 | Meta | verified in section 17 (older, still trending) |
| 17 | ornith-ai/Ornith-1.5-35B-A3B | 2026-08-18 | 327 k / 800 / 17 | only community GGUF (mudler, peculiar-ragdoll) for the 36 GB checkpoint | Ornith | not tested: community conversions only; the architecture is qwen3_5_moe (Qwen3.6-35B-A3B passes) |
| 18 | ibm-granite/granite-4.1-8b-llmon-preview, webAI-Official/TwIL-8B | 2026-10 | 0.7 k, 62 k / 20, 436 / 20, 28 | no trusted GGUF (mradermacher, liodon-ai only); granite arch (mapped) | IBM, webAI | not tested: community conversions only |
| 19 | whittleOrg/Whittle-Next-27B-A3B | 2026-09-03 | 1.2 k / 64 / 34 | qwen4_exp; 137-file repository, only community GGUF | Whittle | not tested: community conversions only |
| 20 | zai-org/GLM-5.3-Flash (321 GB), deepseek-ai/DeepSeek-V4.1-Flash(-1017) (763 GB), MiniMaxAI/MiniMax-M3.1-Flash (220 GB), thinkingmachines/Inkling-2-Small (594 GB), moonshotai/Kimi-K3(.1-Pro) (2.8 TB) | 2026-06..11 | 0.07-6.4 M | unsloth GGUF: GLM-5.3-Flash UD-IQ1_S 93 GB, MiniMax-M3.1-Flash UD-IQ1_M 129 GB, DeepSeek-V4.1-Flash-1017 UD-IQ1_S 233 GB (not downloaded yet) | Z.ai, DeepSeek, MiniMax, Thinking Machines, Moonshot | open: the original checkpoints are far beyond one 32 GB GPU; the unsloth IQ1 GGUFs of GLM-5.3-Flash and MiniMax-M3.1-Flash are feasible on GPU 0 plus CPU offload (251 GB RAM) but were not run in this increment (machine load, local disk 56 GB free); their architectures (glm5_next, minimax_m3, deepseek_v41) are verified on tiny models (section 4) |

Hub entries that are fine-tunes, abliterations, "uncensored" or quantization re-uploads of the same families (DavidAU, huihui-ai, HauhauCS,
ISTA-DASLab GSQ-RCO, xtools-at, Jackrong, ...) were skipped by the one-per-family rule.

#### 20.1.1 Results (increment 1)

Greedy "pass" for GGUF follows section 17's near-tie policy (ours on Vulkan or CPU equals one of llama.cpp's Vulkan / CPU outputs).

| Model | Release | Popularity | Format | Result | Fix |
|---|---|---|---|---|---|
| Qwen/Qwen3.5-4B | 2026-02-27 | 4.8 M dl30 | BF16 safetensors (Qwen) | pass: 7 tokenizer texts, 4 chat templates (text and ids) and 3 x 48 greedy ids identical to transformers fp32 | none |
| unsloth/Qwen3.5-4B-GGUF Q4_K_M | | 1.6 M | GGUF + mmproj F16 | pass: ours on the CPU identical to llama.cpp on the CPU; Vulkan differs from llama.cpp Vulkan only at a spacing near-tie (`n-1` / `n - 1`); image prompt: same description as llama-mtmd-cli (thinking trace identical for 35+ tokens, then a near-tie) | none |
| Qwen/Qwen3.5-9B (unsloth GGUF Q4_K_M) | 2026-02-27 | 6.2 M | GGUF + mmproj F16 | pass: greedy identical to llama.cpp on both backends (both prompts, 4 device pairs); tokenizer identical; the GGUF's embedded template differs from the repository's (thinking off by default), compared with transformers rendering the GGUF's template | none |
| NousResearch/Arete-27B (bartowski GGUF Q4_K_M 17.2 GB) | 2026-11-06 | 10.7 k dl30, trend 95 | GGUF + mmproj | pass: greedy identical to llama.cpp on all four device pairs; tokenizer and 4 templates identical to transformers (22 checks) | none |
| google/gemma-4-31B-it (unsloth GGUF Q4_K_M 18.3 GB) | 2026-03-11 | 6.3 M | GGUF + mmproj | text pass: tokenizer and 4 templates identical to transformers; greedy identical to llama.cpp up to the end-of-turn token (llama.cpp's `--ignore-eos` masks `<turn|>`, ours emits it; the second prompt identical). Image input: the gemma4v tower (20.1.3) matches transformers' `Gemma4VisionModel` + embedder on 266 tokens (worst row cosine 1.000000, worst relative error 1.1e-4, CPU; `Gemma4TowerTests`); end to end (Vulkan, greedy, the synthetic test image) our thinking trace and llama-mtmd-cli's (b11177, `--jinja`) list the same three shapes, colors and the text, and differ in wording from the first line ("Light grey/off-white" vs "Off-white/beige"), i.e. a near-tie from the preprocessing resize, not a tower fault. Needs a free 19 GB on the GPU (a run beside other agents failed with a memory error before the shared GPU was free) | none for the 31B; the 26B-A4B, 12B and E4B mmproj files were not run |
| Nanbeige/Nanbeige4.3-33B (bartowski GGUF Q4_K_M 20.8 GB) | 2026-10-24 | 23.8 k | GGUF | partial: first prompt identical to llama.cpp; the code prompt differs at token 13, and llama.cpp's own backends give two different continuations there (Vulkan `if n <= 1`, CPU `a, b = 0, 1`), ours (Vulkan = CPU) a third, so a near-tie that cannot be settled by teacher forcing (33 B in fp32 does not fit); tokenizer differs from the repository's tokenizer.json only by llama.cpp's space-prefix placement (leading space, ids after BOS), as for Mistral in section 17 | none; not added to the catalog |

#### 20.1.2 Unsupported or open

| Model | Reason | What is missing |
|---|---|---|
| KRAFTON/Raon-1-nano (`raon1_nano`, remote code; GGUF `raon1nano` has no mapping, llama.cpp b11177 lacks it too) | new architecture: 18 recurrent-delta-attention (RDA) layers with a short conv and a full-rank gate lower bound, 6 MLA layers with output gate, 4-stream manifold hyper-connections (Helmert basis), per-layer input embeddings (dim 256), tied head, MTP head | RDA mixer, the mHC variant (`StreamHyperConnections` has the pieces but not this mixing), per-layer inputs (exist for Gemma 3n); all done in #123 (section 26) |
| nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B (`dory`, no transformers class; only community GGUF) | new architecture: looped transformer (16 input, 40 recurrent layers run twice with per-loop KV caches, 16 output layers), nGPT-style normalized weights (`ngpt_alpha_init`), attention output gate, sliding and full attention layers, MLP-only layers | `HierarchicalCycles` (hrm_text) covers looping with per-pass caches; the nGPT scaling and the layer pattern are new |
| maxwell-model/Maxwell-V1-Flash (`maxwell_moe`, 36.8 GB bf16, 256 experts, remote code; one GGUF with 0 downloads, community) | new architecture and above one GPU in bf16 | mapping from `modeling_maxwell_moe.py`; not analysed further |
| flint (RecursiveSI, `flint`, unsloth UD-Q4_K_XL 25 GB downloaded) | not run in this increment | |
| Ornith-1.5-35B-A3B, granite-4.1-8b-llmon-preview, TwIL-8B, Whittle-Next-27B-A3B | only community GGUF conversions exist (policy: not tested) | |

#### 20.1.3 Fixes

Gemma 4 vision tower (mmproj projector type `gemma4v`, which the importer now also reads from `clip.vision.projector_type`): axial position
tables, split-halves 2-D rope, q/k/v norms, sandwich norms, average pooling with standardization, a fit-budget resize and the image framing
tokens, on the shared tower graph. Verified for gemma-4-31B-it: tower and embedder vs transformers (float32, CPU) at 1.1e-4 relative error,
and end to end against llama-mtmd-cli as described in 20.1.1. gemma-4-26B-A4B-it with its mmproj is identical to llama-mtmd-cli end to end since
the bidirectional image rows (#104, section 7). Not verified: the E4B mmproj file (the same projector type; Google's official 12B QAT mmproj is `gemma4uv`, section 7) and the Hugging Face `gemma4_vision` import (the tower loads from the mmproj only).

The other findings above are open items.

### 20.2 Hot-model sweep 2026-11-17: embeddings and rerankers

Checked with `Sharplight.Embeddings.Tests` `ReferenceTests` (8 texts incl. non-Latin text and a long one, token ids, optional prompt; references
written by `Fixtures/make_reference.py` with sentence-transformers, and for the reranker the model's own transformers code). Float weights
from the Hugging Face checkpoints; every tokenization matches the reference.

| Model | Architecture | Device | Result |
|---|---|---|---|
| ibm-granite/granite-embedding-311m-multilingual-r2 | modernbert | CPU, Vulkan | tokens identical, min cosine 1.000000 |
| microsoft/harrier-oss-v1-0.6b | qwen3 (last-token pooling) | CPU, Vulkan | tokens identical, min cosine 1.000000, also with the `web_search_query` prompt |
| Qwen/Qwen3-Embedding-4B | qwen3 | Vulkan | tokens identical, min cosine 1.000000, also with the query prompt |
| Qwen/Qwen3-Reranker-4B | qwen3 (yes / no logits) | Vulkan | tokens identical, max logit error 4.3e-3 (logits 1.58 / -8.05 / -1.48 / -9.58 / 2.65 / -5.59) |

The 4B models were run on Vulkan only (CPU float32 would take minutes per test). All four are in the verified catalog (`kind` embeddings).

## 21. Hot-model sweep 2026-11-18: image generation

Same method and selection rules as section 19 (Hub API `GET /api/models?pipeline_tag=<tag>&sort=trendingScore|downloads&limit=50`, queried on
2026-11-18; official checkpoints and trusted conversions only; one entry per family and size; restrictive licenses marked), for the tags
`text-to-image` and `image-to-image` (which carries the editing models), including their GGUF variants (city96, unsloth, QuantStack, the
developer's own). The Hub lists below were taken from the union of both tags and both sort orders (160 repositories); fine-tune and LoRA
re-uploads, "uncensored" / "NSFW" variants, pruned or re-quantized community packages (PrunaAI, chatrlabs, AtomicChat, Hearthscale, ...) were
skipped as community only. dl30 is the Hub's 30-day download count. Families verified in sections 15 and 18 keep their earlier result;
the models that exist in a family but not yet as a checkpoint are run now ("verified now": output compared with diffusers from the same latents,
PSNR as in section 15). Downloads and references went to local disk and were deleted afterwards.

### 21.1 Text to image

| # | Model | Publisher / license | Released | dl30 / likes | Format | Status |
|---|---|---|---|---|---|---|
| 1 | MiniMaxAI/MiniMax-H3-Image (Comfy-Org repack 2.7M; unsloth / Abiray / Hearthscale GGUF, community conversions) | MiniMax; MiniMax H3 Image community license (other) | 2026-11-03 | 727k / 1.5k | diffusers-style folder (`minimax-h3`), ComfyUI single file, GGUF | **needs arch**: `MiniMaxH3DiTModel` (50 blocks, width 5376, 56 heads of 128, token refiner, 24 latent channels, adaLN-modulated), Qwen3-VL text encoder over 5120-wide features, its own VAE; also does editing (`tasks: t2i, edit`). Section 15 already lists it as "missing" |
| 2 | Qwen/Qwen-Image-2.1 (+ Turbo: unsloth GGUF) | Alibaba (Qwen); apache-2.0 | 2026-09-14 | 287k / 3.7k (Turbo GGUF 1.7M) | diffusers, unsloth GGUF | verified earlier (section 15, catalog `qwen-image-2.1`, `qwen-image-2.1-turbo`) |
| 3 | black-forest-labs/FLUX.1-dev, FLUX.1-schnell | Black Forest Labs; FLUX.1 non-commercial (dev, gated), apache-2.0 (schnell) | 2024-07-31 | 460k / 16k, 286k / 6.8k | diffusers, city96 GGUF | verified earlier (section 15) |
| 4 | krea/Krea-2-Turbo, krea/Krea-2-Raw | Krea; Krea 2 Community License (other, gated) | 2026-06-18 | 85k / 2.0k, 107k / 1.4k | diffusers, ComfyUI files, GGUF | Turbo verified earlier (section 15); Raw uses the same graph with classifier-free guidance (family keys and a tiny model are tested), the 26 GB Raw checkpoint was not run |
| 5 | OpenMOSS-Team/MOSS-Image-SFT, MOSS-Image-Base (lodestones/Kromoss is a fine-tune of it; unsloth GGUF is a trusted conversion) | OpenMOSS; apache-2.0 | 2026-10-11 | 22k (GGUF 237k) / 973 | diffusers-style folder, unsloth GGUF | **needs arch**: `MOSSImageTransformer` (custom pipeline code, `MOSSImageScheduler`), Qwen3.5 text encoder (`Qwen3_5Model`, a hybrid linear-attention decoder), FLUX.2 VAE (supported) |
| 6 | Tongyi-MAI/Z-Image-Turbo | Alibaba (Tongyi); apache-2.0 | 2025-11-25 | 800k / 5.6k | diffusers, unsloth / leejet GGUF | verified earlier (section 15) |
| 7 | Tongyi-MAI/Z-Image (undistilled; unsloth GGUF 251k) | Alibaba (Tongyi); apache-2.0 | 2026-01-27 | n/a (GGUF 251k) | diffusers, unsloth GGUF | **verified now** (21.3): unsloth Q8_0 GGUF, 512, 28 steps, 31.5 dB; 8 steps 28.7 dB; catalog `z-image` |
| 8 | Qwen/Qwen-Image, Qwen-Image-2512 | Alibaba (Qwen); apache-2.0 | 2025-08-02 | 368k / 2.7k, 472k (GGUF) | diffusers, city96 / unsloth GGUF | verified earlier (section 15) |
| 9 | black-forest-labs/FLUX.2-dev, FLUX.2-klein-4B | Black Forest Labs; FLUX Dev non-commercial (gated), apache-2.0 | 2025-11-22 / 2026-01-14 | 287k / 2.6k, 436k / 1.1k | diffusers, unsloth / city96 GGUF | verified earlier (section 15) |
| 10 | black-forest-labs/FLUX.2-klein-9B (unsloth: ungated mirror and GGUF 492k) | Black Forest Labs; FLUX non-commercial | 2026-01-14 | 112k / 1.9k | diffusers, unsloth GGUF | **verified now**: Q8_0 GGUF, 512, 4 steps, 29.8 dB, visually identical (21.3) |
| 11 | black-forest-labs/FLUX.2-klein-base-4B (unsloth GGUF) | Black Forest Labs; apache-2.0 | 2026-01-14 | 723k / 198 | diffusers, unsloth GGUF | **verified now**: Q8_0 GGUF, 512, 28 steps with guidance 4, 36.6 dB (21.3) |
| 12 | black-forest-labs/FLUX.2-klein-base-9B (unsloth GGUF) | Black Forest Labs; FLUX non-commercial | 2026-01-14 | 66k / 454 | unsloth GGUF | not run: the 9B transformer of 21.1 #10 with guidance; the same code path as #10 and #11 |
| 13 | black-forest-labs/flux-3-image-klein (+ `-base`, unsloth GGUF 437k, Comfy repack 1.1M) | Black Forest Labs; other, gated | 2026-10-13 | 161k / 1.0k (trending) | diffusers (gated), single file, unsloth GGUF | **needs arch**: `Flux3Transformer2DModel` (5 dual-stream + 28 single-stream blocks, 24 heads of 128, `flow_map: true` (a flow-map sampler: the transformer is conditioned on the target time as well), 128-channel conditioning `cond_in_channels`, 20480-wide joint features = 8 tapped layers of a Qwen3-VL-4B text encoder), FLUX.2 VAE. The Comfy / unsloth files are not gated, the official folder is |
| 14 | stabilityai/stable-diffusion-xl-base-1.0 and fine-tunes (RealVisXL, Juggernaut, animagine-4.0, Pony, noobai, WAI-Illustrious, Illustrious) | Stability AI and the fine-tune authors; OpenRAIL++ | 2023-07-25 | 4.8M / 8.5k | diffusers, single file, stable-diffusion.cpp GGUF | verified earlier (section 15; animagine-xl-3.1 and DreamShaper 7 are the same SDXL / SD 1.x graphs as the verified 4.0 and 8) |
| 15 | stabilityai/sdxl-turbo, SDXL-Lightning | Stability AI, ByteDance; OpenRAIL / non-commercial research | 2023-11-27 | 587k / 2.7k | diffusers, GGUF | verified earlier (section 15) |
| 16 | stabilityai/sd-turbo | Stability AI; Stability community / non-commercial (other) | 2023-11-27 | 384k / 471 | diffusers, single file | **verified now** (catalog level was "loads"): fp16 folder, 512, 1 step, no guidance, 54.0 dB; the folder defaults were wrong (21.2) |
| 17 | stabilityai/stable-diffusion-3.5-medium | Stability AI; Stability community | 2024-10-29 | 79k / 1.3k | diffusers, city96 GGUF | verified earlier (section 15) |
| 18 | stable-diffusion-v1-5/stable-diffusion-v1-5, CompVis/stable-diffusion-v1-4 | Runway / CompVis; CreativeML OpenRAIL-M | 2022 / 2024 | 1.2M / 1.4k, 438k / 7.1k | diffusers, single file | verified earlier (v1-5; v1-4 is the same graph) |
| 19 | Comfy-Org/Fibo-2.0, briaai/Fibo-2.0-edit-turbo | Bria; CC-BY-NC-4.0 / other, gated | 2026-10-19 | 457k / 238, 3.7k / 186 | ComfyUI single files, diffusers (gated) | needs arch (not inspected beyond the file lists: a Bria DiT conditioned on a structured-prompt language model; non-commercial) |
| 20 | PrunaAI P-H3-Image / P-Q-Image-2.1-*, chatrlabs Qwen-Image-2.1 Omni, AtomicChat / abenzerps / KasugaiSakura Qwen-Image-2.1 GGUF, Viggle Qwen-Image-2.1 turbo, lightx2v Lightning LoRAs, anima / HaDeS / MossYume | community | | | | community only (re-quantizations, fine-tunes and LoRAs of the models above; the Lightning LoRAs would take the LoRA path of section 15) |

### 21.2 Image to image and editing

| # | Model | Publisher / license | Released | dl30 / likes | Format | Status |
|---|---|---|---|---|---|---|
| 1 | black-forest-labs/FLUX.1-Kontext-dev (QuantStack GGUF) | Black Forest Labs; FLUX.1 non-commercial | 2025-05-28 | 186k / 3.0k (GGUF 99k) | diffusers, QuantStack GGUF | verified earlier (section 15, editing) |
| 2 | FLUX.2 Klein 4B / 9B, FLUX.2 Dev (reference-image editing) | Black Forest Labs | 2025-11 / 2026-01 | see 21.1 | | editing verified earlier on the tiny pipeline and Kontext numbers (section 15); the 9B model shares the code |
| 3 | Qwen/Qwen-Image-Edit-2511, -2509, Qwen-Image-Edit (unsloth GGUF 1.0M, QuantStack GGUF 192k, lightx2v Lightning 881k) | Alibaba (Qwen); apache-2.0 | 2025-08 to 12 | 237k / 1.6k, 595k / 1.3k, 148k / 2.6k | diffusers, GGUF | **supported since the editing round of 2026-11-18** (branch `imagegen/edit-r1`; section 15 "Qwen-Image-Edit"): `QwenImageEditPlusPipeline` runs the Qwen-Image transformer, the Qwen2.5-VL text encoder reads the reference images through its vision tower (M-RoPE image rows in the text graph) and the reference latents follow the image tokens (-2511's zero-timestep modulation); -2511 Q4_K_M verified against diffusers (40.3 dB with one picture, 26.4 dB with two, which is the size of diffusers' own sensitivity to the resampling of the pictures the language model reads), -2509 through the tiny pipeline; the first Qwen-Image-Edit shares the code (1024 · 1024 reading size, one picture) and is not verified numerically |
| 4 | FireRedTeam/FireRed-Image-Edit-1.0 | FireRed; apache-2.0 | 2026-02-12 | 45k / 358 | diffusers (`QwenImageEditPlusPipeline`) | supported with #3 (same pipeline class as -2509; its checkpoint was not run) |
| 5 | jdopensource/JoyAI-Image-Edit-Diffusers | JD; apache-2.0 | 2026-04-10 | 105k / 23 | diffusers | needs arch: `JoyImageEditTransformer3DModel` over a Wan VAE with a Qwen3-VL text encoder |
| 6 | timbrooks/instruct-pix2pix | Tim Brooks; MIT | 2023-01-20 | 80k / 1.2k | diffusers | **supported since the editing round of 2026-11-18** (section 15 "SD editing"): 8-channel UNet, text and image guidance on three rows; 59.7 dB against diffusers (Euler, 20 steps, f32, same noise) on Vulkan |
| 7 | stable-diffusion-v1-5/stable-diffusion-inpainting, stabilityai/stable-diffusion-xl-refiner-1.0 | Runway, Stability AI | 2022 / 2023 | 271k / 122, 113k / 2.1k | diffusers | the inpainting UNet is **supported since the editing round of 2026-11-18** (section 15 "SD editing": 56.3 dB against diffusers; the SDXL inpainting UNet diffusers/stable-diffusion-xl-1.0-inpainting-0.1 40.5 dB); the SDXL refiner is **supported since 2026-11-18** (section 15 "SDXL refiner": base + refiner 48.3 dB against diffusers) |
| 8 | MiniMax-H3-Image (editing mode), flux-3-image-klein (editing), Fibo-2.0-edit-turbo | | | | | needs the arch of 21.1 #1, #13, #19 |
| 9 | LoRA and adapter repositories (Qwen-Image-Edit multiple-angles, AnyPose, Anything2Real, BFS face swap, MOSS control LoRAs, krea2 anypaint / pose controlnet) | community | | | | community only |

### 21.3 Findings and fixes

- **SD-Turbo ran with guidance 7.5.** The diffusers folder carries the distillation only in its scheduler (Euler on trailing timesteps); the
  importer gave it the generic defaults, so an image without an explicit guidance came out oversaturated (10 dB from diffusers). Folders whose
  name (or `_name_or_path`) says "turbo" with such a scheduler now default to 4 steps without guidance
  (`SchedulerSettings.WithDistilledDefaults`; SDXL-Turbo single files already had it by file name). Tests: `SchedulerDistilledDefaultsTests`.
- **The undistilled Z-Image ran as the Turbo** (9 steps, no guidance, shift 3) and its prediction was NaN on Vulkan. Three fixes (`ZImageConfig`,
  `ZImageHyperParameters`): the base model is recognized by its scheduler shift (6, folders) or its file name (`z-image`, `z_image`
  without "turbo", transformer-only files) and gets classifier-free guidance, 50 steps and shift 6; its default guidance is 5 because
  diffusers' Z-Image pipeline combines `pos + g * (pos - neg)` (its default `guidance_scale` 4), the usual scale `1 + g` (as for Krea 2; with 4
  the 8-step comparison was 15.6 dB, with 5 it is 28.7 dB); and its transformer keeps f32 activations in every matrix product and f32 attention
  products (`zimage.transformer.f32_activations`): with either of the two f16 shortcuts of the Turbo path alone the prediction at the noisy
  timesteps (sigma >= 0.75) overflowed to NaN on the real prompt features (random features passed, which is why the graph test did not see it).
  The f32 paths are slower than the Turbo's (not measured). Tests: `ZImageBaseConfigTests`; the whole-image comparisons of 21.4.
- A harness for any further checkpoint: `tools/make-hot-imagegen-references.py` (diffusers reference with fixed latents for FLUX.2 Klein,
  Z-Image and SD folders) and `HotSweepTests` (manifest per model under `~/models/hot-imagegen`, `SHARPLIGHT_HOT_ROOT`,
  `SHARPLIGHT_HOT_FILTER`, `SHARPLIGHT_HOT_DEVICE`).

### 21.4 Results of this round (2026-11-18)

All on Vulkan (GPU 0, one RTX PRO 4500), 512x512, the same initial latents as the diffusers reference (f32, the GGUF transformer dequantized
on the fly where there is one), PSNR of the 8-bit images:

| Model | Files | Steps / guidance | PSNR |
|---|---|---|---|
| SD-Turbo | stabilityai/sd-turbo fp16 folder | 1 / none | 54.0 dB |
| FLUX.2 Klein base 4B | unsloth Q8_0 GGUF, text encoder and VAE of the Klein 4B folder | 28 / 4 | 36.6 dB |
| FLUX.2 Klein 9B | unsloth Q8_0 GGUF, the unsloth mirror's Qwen3-8B text encoder and VAE | 4 / none | 29.8 dB (visually identical; the 4B distilled model measured 40 dB, the 9B is 2x the transformer to accumulate the Q8_0 / bf16 differences over) |
| Z-Image (undistilled) | unsloth Q8_0 GGUF, the pipeline's text encoder and VAE | 28 and 8 / 4 (scale 5 here) with negative prompt | 31.5 dB and 28.7 dB (before the fixes the output was a gray NaN image, 8.5 dB) |

Needs a new architecture (none implemented in this branch): MiniMax-H3-Image, MOSS-Image (and Kromoss), FLUX.3 Klein (`Flux3Transformer2DModel`),
Fibo 2.0, JoyAI-Image-Edit. The pipeline work on supported transformers (Qwen-Image-Edit / -2509 / -2511, FireRed-Image-Edit, InstructPix2Pix, the
inpainting UNets) was done in the editing round of the same day (section 15 "SD editing" and "Qwen-Image-Edit"); the SDXL refiner followed later that day (section 15 "SDXL refiner").

### 21.5 Editing round (2026-11-18, branch `imagegen/edit-r1`)

Vulkan, GPU 0, the same initial latents and prompts as the diffusers reference (f32; the GGUF transformer dequantized on the fly), PSNR of the 8-bit images
(details in section 15):

| Model | Files | Steps / guidance | Result |
|---|---|---|---|
| InstructPix2Pix | timbrooks/instruct-pix2pix fp32 diffusers folder | 20 / 7.5 text, 1.5 image, Euler | 59.7 dB |
| SD 1.5 inpainting | stable-diffusion-v1-5/stable-diffusion-inpainting fp16 diffusers folder | 20 / 7.5, DDIM | 56.3 dB |
| SDXL inpainting | diffusers/stable-diffusion-xl-1.0-inpainting-0.1 fp16 diffusers folder | 20 / 7.5, Euler, 512×512 | 40.5 dB |
| Qwen-Image-Edit-2511, one picture | unsloth Q4_K_M GGUF, the pipeline's text encoder and VAE, 640×480 picture, 512×384 | 20 / true CFG 4 | 40.3 dB (diffusers against itself with PIL's bicubic for the language model's pictures: 45.6 dB) |
| Qwen-Image-Edit-2511, two pictures | as above | 20 / true CFG 4 | 26.4 dB (24.3 dB) |
| tiny Qwen-Image-Edit-2509 / -2511 (random) | diffusers folder and Q8_0 GGUF | 4 / true CFG 4 | 56 to 59 dB, CPU and Vulkan |

Not done in this round: the SDXL refiner (done afterwards in branch `fix/vk-unet-batch3`, section 15 "SDXL refiner"). Downloads and references
were deleted afterwards except the diffusers references and the tiny pipelines.

## 22. Video enhancement: SeedVR2 (2026-11-24)

Video restoration and super-resolution models are of kind `video-enhancement` (see [api-overview.md](api-overview.md) "Video enhancement"):
the frames of a clip or one image in, restored and enlarged frames out. Core only gained the model-agnostic task types (`IVideoEnhancer`,
request, options, result, updates, defaults) and one generic op (`After`, a control dependency, below). SeedVR2 lives outside Core: the importer `Sharplight.Import.SeedVr`
and the architecture package `Sharplight.Architectures.VideoEnhancement` (adapter, graph builders, pipeline and its task client factory).

| family | formats | status | verified |
|---|---|---|---|
| SeedVR2-3B | the official folder (`seedvr2_ema_3b.pth`, `ema_vae.pth`, `pos_emb.pt`, `neg_emb.pt`), the fp16 safetensors conversion (`seedvr2_ema_3b_fp16.safetensors`, `ema_vae_fp16.safetensors`) with the embeddings beside it; `.slm` | **supported** (videos and images, any output size or scale, batches of 1 + 4k frames, wavelet / AdaIN / no colour correction) | CPU, Vulkan, CUDA below |
| SeedVR2-7B, 7B-sharp | the official `.pth` (verified on the official release, 44.2 / 42.6 dB) and the fp16 safetensors conversions (the embeddings of the 3B release or the GitHub repository beside them) | **supported** | Vulkan, CUDA below |
| ComfyUI fp8 conversions (`*_fp8_e4m3fn.safetensors`, plain E4M3 casts without scales) | the file with `ema_vae_fp16.safetensors` and the embeddings beside it | **partial** (imports and runs: matrices kept as E4M3 and decoded by the matmuls; 29 dB against the official code on the fp16 conversion, the precision of a plain E4M3 cast) | tiny clip, CPU |
| GGUF conversions (AInVFX/SeedVR2_comfyUI Q4_K_M / Q8_0) | - | missing (the importer reads PyTorch and safetensors files) | |

Architecture (ByteDance-Seed/SeedVR, projects/inference_seedvr2_{3b,7b}.py):

- One-step restoration: the input clip is resized (antialiased bicubic) to the output size, padded to 1 + 4k frames with copies of its
  last frame, normalized to [−1, 1] and encoded by the causal video VAE; the latent is sampled from the encoder's distribution (mean + σ ε)
  and scaled by 0.9152. The DiT takes noise x_T, that latent and a mask channel of ones (33 channels) at timestep 1000 with the
  precomputed positive text embedding (`pos_emb.pt`, 58 × 5120; no text encoder runs, classifier-free guidance is off) and predicts the
  velocity v; the restored latent is x_T − v (`v_lerp`, the Euler sampler's endpoint). The VAE decodes it; the wavelet colour fix keeps the
  output's high frequencies over the input's low ones (five dilated 3 × 3 binomial blurs with edge padding).
- DiT (3B: `dit_v2`, 2560 wide, 32 blocks, 20 heads of 128; 7B: `dit`, 3072 wide, 36 blocks, 24 heads): 1 × 2 × 2 patches, a
  two-stream MMDiT (video and text) whose first 10 blocks (3B; all 36 of the 7B) have separate weights per stream and whose later blocks
  share one set; RMS norms without affine parameters, "AdaSingle" modulation (one timestep table [shift, scale, gate] × [attention, MLP]
  plus learned rows per block and stream, x · (scale) + shift, not 1 + scale), per-head RMS-normed queries and keys, SwiGLU (3B) or tanh-GELU
  (7B) feed-forwards. Attention runs in windows over (frames, rows, columns): the grid is rescaled to the area of the 720p token grid
  (45 × 80) and split into 4 × 3 × 3 windows (frames capped at 30), laid over the actual grid; odd blocks use the layout shifted by half a
  window. Every window attends over its video tokens and all text tokens; the text outputs are averaged over the windows. RoPE: 3B rotates
  three blocks of 21 interleaved pairs (θ 10000 per axis) at integer positions local to the window, the frames offset by the text length,
  and the text at (p, p, p); 7B rotates the video only, three blocks of 10 pairs (π · linspace(1, 128, 10)) at positions spread over
  [−1, 1] across the window. The 3B's output head RMS-norms with a weight and modulates with the attention rows of the timestep table
  (the official model's cache key reuses them); its last block passes the text stream through unmodulated.
- The official model runs its attention kernel in bf16 whatever the precision of the rest (queries, keys and values cast to bf16, the
  output rounded to bf16); the graph rounds the same way, which is what makes the f32 CPU runs match.
- VAE (s8_c16_t4, the SD3 VAE inflated to causal 3-D): 128 / 256 / 512 / 512 channels, 2 residual blocks per encoder level (3 per decoder
  level), group norms and the single-head mid-block attention per frame, causal convolutions that repeat the first frame twice in front,
  zero padding in space, spatial strided convolutions with bottom / right padding, temporal ×2 down- and up-sampling on the middle levels
  (depth-to-space upsampling from a 1 × 1 convolution; the first chunk keeps one copy of its first frame). 4 × temporal and 8 × spatial
  compression, 16 latent channels.

Implementation notes:

- One new op, generic: `After(x, y)` (StandardOps, a view): x itself, available only once y is computed, a control dependency. The shared
  GPU lowering schedules independent units by dependency level, which started all time chunks of a chunked VAE graph at once (each chunk
  one level behind the previous through the causal caches): 105 GB of activations for 33 frames at 960p. Chaining each chunk's input
  after the previous chunk's result, and each convolution piece's windows after the previous piece, keeps them sequential. CPU runs graphs in
  order and passes the value through; Vulkan, CUDA and Metal lower it as a view.
- Window attention is gathers and batched attention: the windows are grouped by size, per group the rows of its windows (video
  tokens, then the text rows) are gathered into one batch for the `Attention` op's batched form, the outputs gathered back and the text rows
  averaged with `Reduce` (`WindowAttentionPlan`). The 3B's RoPE is the `Rope` op with per-pair frequency divisors (the same trick as the
  axial RoPE of FLUX / Wan); the 7B's fractional positions rotate through constant cosine / sine tables (`WindowRotation`).
- The causal 3-D convolutions are 2-D convolutions over the frame windows stacked along the channels (the importer folds the kernel's time
  taps into its input channels, time-tap-major). The VAE graphs run the clip in chunks along time inside one graph (the encoder the first
  frame, then four frames per latent frame; the decoder one latent frame at a time), each convolution keeping its last kt − stride input
  frames for the next chunk (in f16 under reduced precision, the adapter's `half_caches` dimension), and convolve in pieces (output
  frames, then row bands with their halo) of at most 1 GB of stacked input. The windows are taken from the cache and the chunk directly
  (`PaddedFrames`), never copied into one padded tensor, and the full-resolution levels (the encoder's input convolution and first level,
  the decoder's levels after the temporal upsampling) run frame by frame. Every op of the VAE but the causal convolutions works per
  frame, so chunking changes nothing. Activations (CUDA lowering, any clip length): encoder 4.6 / 9.5 / 14.0 / 18.3 GB and decoder
  7.6 / 18.3 / 29.4 / 38.2 GB at 480p / 720p / 960p / 1080p.
- Under reduced precision on GPUs with 16-bit matrices the convolutions run on the shared channels-last kernel `conv_cl` (f16
  operands, f32 accumulation; [benchmarks.md](benchmarks.md) section §110): the stacked windows are not copied any more, the
  convolution reads its three windows in place: the chunk's frames from one channels-last f16 copy, the cached frames converted
  from the f16 cache directly.
- A fix in the shared GPU lowering came with it: a view (here `After`) closed an open fused group only when its first input came from
  that group, so an `After` whose second input did ran ahead of it and the chunks overlapped again (3 GB more per chunk).
- The pipeline encodes all batches, then restores them, then decodes them; compiled graphs stay until the device runs out of memory,
  which releases them (the f32 3B's DiT and the VAE's activations at 960p do not fit a 32 GB GPU together).
- The official 3B builds its RoPE table for a 1024 × 128 × 128 grid (8.4 GB in f32) and slices each window's corner out of it; next to
  the f32 weights that does not fit a 32 GB GPU even at 480p. tools/seedvr2-reference.py builds only the corners (the same values,
  checked bit for bit on the CPU), so the official code runs here; the graph's positions are constants per token.

Verification (tools/seedvr2-reference.py instruments the official inference: same transforms, VAE, DiT, sampler and colour fix, every
intermediate dumped; tests `SeedVr2Tests` in tests/Sharplight.ImageGeneration.Tests, CUDA with `SHARPLIGHT_TEST_CUDA=1`):

- Tiny clip in f32 on the CPU (5 frames of 104 × 56 → 208 × 112, the official fp32 run with the flash-attention semantics on the CPU):
  VAE encoder mean 3.2e-6, deviation 6.3e-6, decoder 3.1e-6 relative RMS; DiT prediction 9.6e-3 relative RMS with the DiT's matrices in f16 (7.6e-3 in f32; 2 blocks 4e-5, 8 blocks
  2.9e-4: bf16 rounding flips amplified over the depth; the official fp32 and fp64 runs differ by 1.7e-3 after 16 blocks); the whole
  enhancement 49.3 dB worst frame (50.4 dB in f32). 7B (fp16 safetensors, 2 blocks): 7.9e-5 relative RMS.
- The ComfyUI fp16 conversion of the 3B (numz/SeedVR2_comfyUI `seedvr2_ema_3b_fp16.safetensors`) is not a plain cast of the official
  weights: its tensors are 0.8-3 % (relative norm) away from `seedvr2_ema_3b.pth` (the time embedding most). The official code on those
  weights and Sharplight on the same file agree at 55.0 dB (tiny clip, CPU); parity runs therefore compare each file with the official code
  on the same file.
- GPU (`fox-480p-cuda-bf16`: 17 frames of the fox clip, 416 × 240 → 832 × 480, the official run on CUDA in bf16, its default): graphs
  on CUDA and Vulkan encoder 1.6e-2, DiT 2.7e-2, decoder 3.4e-3 relative RMS (the bf16 VAE of the reference); the whole enhancement
  48.9 dB worst frame on CUDA, 48.8 dB on Vulkan. Tiny clip: CUDA 49.0 dB, Vulkan 49.3 dB, CPU 49.3 dB (DiT 9.6e-3, encoder 3.2e-6,
  decoder 3.1e-6); the ComfyUI fp16 file 55.1 dB.
- 7B, official release (2026-11-25; `ByteDance-Seed/SeedVR2-7B` `seedvr2_ema_7b.pth` / `seedvr2_ema_7b_sharp.pth` with `ema_vae.pth` and
  the official text embeddings, against the official code on the same files; the reference holds the DiT's weights in bf16 under its
  bf16 autocast, Sharplight runs f16 matrices with f32 activations; 17 frames 416 × 240 → 832 × 480): whole enhancement 7B **44.2 dB** worst
  frame on CUDA and Vulkan (mean 45.1 dB), 7B sharp **42.7 dB** CUDA / **42.6 dB** Vulkan (mean 44.0 dB) ([benchmarks.md](benchmarks.md)
  §108.5). Catalog entry `seedvr2-7b` (variants `official` and `sharp`, the embeddings installed from the 3B repository into the same folder).
- 7B, ComfyUI conversion (`seedvr2_ema_7b_fp16.safetensors` of numz/SeedVR2_comfyUI, not the official release, against the official code on
  the same file with bf16-held weights, 17 frames 480p): DiT 7.1e-2 relative RMS, whole enhancement 43.6 dB worst frame on CUDA and Vulkan
  (44.8 dB in the benchmark's parity run): the bf16 weights of the reference account for it.
- Speed and memory against the official PyTorch inference: [benchmarks.md](benchmarks.md) section 108. In short: the DiT is as fast as
  PyTorch's (flash attention, bf16); the VAE is about as fast since section §110 (channels-last f16 convolutions: 3B at 480p 8.4 s
  against 15.1 s before, PyTorch 10.1 s, 48.9 dB); memory is lower and constant in the clip length, so 960p output runs where the official script runs out of memory on a 32 GB
  GPU. 1080p output needs 38 GB of decoder activations and does not fit 32 GB yet (spatial tiling of the VAE is not implemented).

## 23. Hot-model sweep 2026-11-25

The models that were most downloaded or trending on the Hub in the four weeks before 2026-11-25, per kind, minus those sections 10 and 17 to 21 already
cover. Selection and method:

- **Ranking.** Hub API `GET /api/models?pipeline_tag=<tag>&sort=trendingScore|downloads|createdAt&limit=60` (createdAt: 100), queried on 2026-11-25
  with `expand[]=downloads,likes,trendingScore,createdAt,config`, for `text-generation`, `image-text-to-text`, `any-to-any`,
  `automatic-speech-recognition`, `text-to-speech`, `text-to-image`, `image-to-image`, `text-to-video`, `image-to-video`, `sentence-similarity`,
  `feature-extraction` and `text-ranking`. Released or trending since about 2026-10-28; one entry per family and size; fine-tunes,
  abliterations, "uncensored" re-uploads and LoRAs skipped (community only). "dl30" is the Hub's 30-day download count.
- **Official files.** Each model is checked on its publisher's own repository at a pinned revision; conversions are extra variants only.
- **Check.** `bench/ModelSweep` (section 10: headers through HTTP range requests, the header check and the real import, tokenizer against
  transformers or llama.cpp b11177, chat template rendered). Two additions this round: a checkpoint the text-generation load rejects is built
  once more through the loader alone and reported with its task kind (speech, embeddings, image generation), and a diffusers folder is checked
  by its `model_index.json` pipeline class through the importers' `ClassifyPipeline` (what Studio's check shows), so unsupported pipelines are
  reported with a reason instead of "no config.json".
- **Status legend**: **verified** (output compared with the reference this round), **imports** (header check and import pass, output not
  compared), **fixed + imports** (a mapping fix this round, output not compared), **rejected** (with the importer's reason), **needs X**
  (what is missing, with an estimate), **lead** (owned by the lead agent's round: Inkling 2, DeepSeek V4.1 Flash HF, MiniMax M3.1 MXFP8, MiMo
  V2.6 FP8, Nemotron 3.5 ModelOpt).

Machine note: the `/workspace` volume was over its quota during this round (writes failed with "Disk quota exceeded"); downloads went to local
disk and were linked into `~/models`.

### 23.1 Text generation (`text-generation`)

| # | Model | Released | dl30 / likes / trend | Format | Status |
|---|---|---|---|---|---|
| 1 | prism-ml/Ternary-Bonsai-2.5-27B-GGUF | 2026-11-24 | 59k / 313 / 275 | GGUF PQ2_0, PTQ1_0, Q2_0 (+ `-mtp`), `qwen35` with `prism.hadamard` rotated weights | imports (4 of 4 header-checked files). Not compared: our import unfolds the Hadamard rotation into F16 weights (about 54 GB for 27B), and llama.cpp b11177 ignores `prism.hadamard` (the Q2_0 file gives garbage on it), so a reference needs PrismML's llama.cpp fork or a newer upstream. Needs: the rotation applied to the activations (x·H before the matmuls, the trellis item of section 10), about 2 days, then a truncated file against the fork |
| 2 | inclusionAI/LingSante-3.1-flash | 2026-11-19 | 1.5k / 192 / 134 | safetensors FP8 (block 128), `bailing_hybrid`, 574 GB, MIT | **fixed + imports**: the MTP layer's `final_layernorm` (the shared head norm of `BailingMoeV3MTPLayer`) had no mapping; it is now the draft head's `output_norm` (`HfNextnTensors`, `BailingMtpNamesTests`). Not run (574 GB) |
| 3 | inclusionAI/LingSante-3.1-flash-MXFP4 | 2026-11-22 | 736 / 20 / 17 | safetensors, `quant_method: fp8` in config but MXFP4 experts with F8_E8M0 scales | rejected: unsupported dtype F8_E8M0 for `weight_scale_inv` under an fp8 config (quantization workstream, about 0.5 day) |
| 4 | Aleph-Alpha/Kolibri-1.1 (+ `-GGUF`, 34k) | 2026-11-20 | 837 / 154 / 115 | HF `kolibri1_1`; GGUF `kolibri1` Q4_K_M 45 GB | HF rejected (`kolibri1_1`). The GGUF passes the header check but the import fails (`layers.9.attention.k.weight` missing): Kolibri 1.1 adds cross-layer KV sharing (`attention.kv_source_map`, 6 of 50 layers reuse another layer's KV) and a block-sparse attention indexer on some layers (`attention.indexer.types`, top-k 2048 over 16-token candidate blocks). Needs both, about 2 days; the check should reject such files until then. **Supported since #192** (section 37) |
| 5 | baidu/ERNIE-5.5-Flash-Preview (+ FP8, BF16) | 2026-11-23 | 1.2k / 302 / 95 | `ernie5_5_moe` | rejected: model_type not supported (no modeling code published, as for ERNIE-5.5-Flash-Base in section 10) |
| 6 | MemTensor/MemT-1.0-Pro, MemT-1.0-Flash | 2026-11-20 / 10-17 | 806 / 128, 21.7k / 148 | `memt_nemotron_h`, `memt_deepseek_v4` | rejected: model_type not supported. Memory-augmented variants of supported families (Nemotron-H, DeepSeek V4); needs a read of the remote code, about 1-2 days each |
| 7 | KRAFTON/Raon-1-mini (+ `-gguf`) | 2026-11-24 | 264 / 112 / 91 | HF `raon1_mini`, GGUF `raon1` | rejected (HF and GGUF): the Raon-1 architecture of section 20.1.2 (RDA, MLA, hyper-connections) |
| 8 | OVHaiLLM/Olala-v1.0-mini-7A1B (+ `-GGUF`, 21.7k) | 2026-10-30 | 64k / 349 / 63 | HF and GGUF `olala` | rejected (HF and GGUF): model_type / architecture not supported; not inspected further |
| 9 | microsoft/Aion-1.0-Instruct-2.3B | 2026-11-18 | 6.0k / 344 / 55 | safetensors BF16, `aion_instruct` (remote code), MIT | **verified** (23.8): new mapping `AionInstructHfMapping` |
| 10 | nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB | 2026-10-05 | 196k / 1.5k / 53 | NVIDIA's own GGUF Q4_K_M (6.2 GB), `gemma4` | **verified** (23.8): the earlier verification used unsloth's UD-Q4_K_XL; NVIDIA's file is now the catalog variant |
| 11 | ai-forever/OrbitLM-1.8B-Thinking | 2026-11-17 | 138 / 34 / 32 | `ouro` | rejected: the Ouro looped decoder (shared layers run several times with an exit gate) is not implemented; `HierarchicalCycles` covers the looping, the exit gate is new, about 1-2 days |
| 12 | sarvamai/sarvam-105b-1711 | 2026-11-15 | 748 / 27 / 24 | `sarvam_mla` | rejected: model_type not supported (MLA decoder, remote code; not inspected) |
| 13 | AuroraAI-Research/Aurora2-400M-A20M | 2026-11-18 | 1.5k / 87 / 18 | `aurora2` | rejected: model_type not supported (not inspected) |
| 14 | nvidia/Qwen3.8-27B-NVFP4-QAD | 2026-10-26 | 3.2k / 86 / 28.5 | ModelOpt mixed precision, `qwen3_5` | imports; tokenizer identical to transformers. Not run (no NVFP4 reference on this machine) |
| 15 | XHToken/Spark-X2.6-4B | 2026-10-19 | 37k / 1.1k / 24 | BF16 safetensors | verified earlier (section 20). Finding: the sweep's test string differs from transformers at a whitespace run (" \n\n  spaces": ours `Ġ\n\n` + `Ġ`, transformers `Ġ\n\nĠ`): the `\s+(?!\S)` branch of its custom split regex. Open, about 0.5 day |
| 16 | thinkingmachines/Inkling-2-Mini (+ unsloth GGUF 2.4M) | 2026-11-17 | 97k / 6.0k / 1316 | `inkling2_loop` | **verified** on a cut of the release (bring-up round 3, section 25); the unsloth GGUFs moved to `Old_Support/` with renamed extensions at the time of the round |

Skipped as fine-tunes or re-uploads: ccore/*, SupraLabs/*, AtomicChat/*, DavidAU/*, orcarouter/*, shinmegamiboson/*, Lucebox/*, nari-labs Qwen3.8
NariQ, harness-hub adapters.

### 23.2 Vision-language (`image-text-to-text`, `any-to-any`)

| # | Model | Released | dl30 / likes / trend | Format | Status |
|---|---|---|---|---|---|
| 1 | tencent/Hy4-flash, tencent/Hy4 | 2026-11-17 / 10-29 | 10.5k / 712 / 132, 2.9k / 335 / 70 | `hy_v4_flash`, `hy_v4_vl` | `hy_v4_flash` text model supported since #83 and verified on AtomicChat's IQ2 GGUF (#126, section 26); its vision tower runs from llama.cpp's `hy_v4_flash` mmproj since #127 and from the safetensors (`vit.*`) since #480 (`hy_v4_vl` not mapped) |
| 2 | RadixArk/DaisyRose-27B | 2026-11-18 | 3.2k / 388 / 101 | `qwen3_5` BF16 | imports (text); tokenizer identical, template renders. Not run (27B BF16) |
| 3 | sensenova/SenseNova-Loop-9B (+ GGUF 118k) | 2026-11-17 | 3.3k / 741 / 88 | `sensenova_loop` | rejected (compatible-models section 9: layer loops) |
| 4 | llamaindex/OCRia-1, Cloudflare/clairic, clairic-flash | 2026-11-13 / 10-16 / 11-12 | 419-1.2k / 85-350 | `qwen3_5` | import (text); tokenizer identical, templates render. Not run |
| 5 | baidu/Unlimited-OCR-2 | 2026-10-26 | 665k / 738 / 26 | `unlimited-ocr` | rejected (compatible-models section 9) |
| 6 | inclusionAI/LingSante-3.1-air-VL | 2026-11-19 | 4.6k / 149 / 46.5 | `bailing_moe_v3_vl` | rejected: the vision wrapper around `bailing_hybrid` is not mapped, about 1-2 days |
| 7 | voyager-so/shot-reader-8b | 2026-11-19 | 744 / 78 / 25.5 | `qwen3_vl` | imports; tokenizer identical. Not run |
| 8 | LiquidAI/LFM3-Omni-2B (+ GGUF 575k) | 2026-10-21 | 32k / 669 / 13.5 | HF `lfm3_omni`, GGUF `lfm3` + mmproj | HF rejected (`lfm3_omni`); the GGUF imports as text (section 10); audio and the omni wrapper are not implemented |
| 9 | thinkingmachines/Inkling-2-Small, DeepSeek-V4.1-Flash-1017, Kimi-K3.1-Pro | | | | lead / section 10 |

### 23.3 Speech to text (`automatic-speech-recognition`)

| # | Model | Released | dl30 / likes / trend | Format | Status |
|---|---|---|---|---|---|
| 1 | Reson8/Rumble-2-Flash | 2026-10-14 | 3.7k / 405 / 49.5 | `qwen3_asr` BF16 (a Qwen3-ASR 0.6B derivative: 14 decoder layers, 18-layer tower, vocabulary pruned to 99,630), Apache-2.0 | **verified** (23.8), no code change |
| 2 | FluidVoice-Labs/fluid-speech-pro | 2026-10-30 | 10k / 188 / 27 | `parakeet_tdt` F32 | imports (`conformer_asr`, speech recognition). Not compared |
| 3 | oruk/oruk-fourier-2b | 2026-11-20 | 2.3k / 18 / 18 | `qwen3_asr` BF16 (Qwen3-ASR 1.7B fine-tune), its own Q8_0 GGUFs, CC-BY-NC-4.0 | **verified** (23.8, greedy); the GGUFs import |
| 4 | moondream/parakeet-ultra | 2026-09-22 | 15k / 175 / 16 | `parakeet_tdt` + `vad_head.*` | **verified** (bring-up round 3, section 25): the voice-activity head is skipped |
| 5 | moondream/parakeet-redux | 2026-09-18 | 9.4k / 335 / 12 | `parakeet_tdt`, quantized pointwise convolutions (`*.scales`) | rejected: the custom int8 layout of the convolutions is not read |
| 6 | fihriaLab/fihrIA-ASR-1.7B, Musci-research/Musci-ASR-qwen-1019-hf | 2026-11-20 / 10-27 | 92, 1.0k | `qwen3_asr` | import; tokenizer identical. Not compared |
| 7 | ibm-granite/granite-speech-5.0-470m-turboctc | 2026-08-04 | 43k / 124 / 4 | `granite_speech5_ctc` | rejected: model_type not supported (CTC conformer) |
| 8 | nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B | 2026-10-07 | 98k / 2.4k / 11 | `nemo_speechlm` | rejected (section 19.1) |
| 9 | Cactus-Compute/whistle, FermionResearch/Phonon-2, Metric-AI/OhanASR | | 83k, 2.9k, 0 | Cactus / MLX formats, no files | not checked (no format Sharplight reads) |
| 10 | pyannote/speaker-diarization-community-1, -3.1 | 2025 | 4.8M, 5.9M | pyannote pipelines | section 19.3 (diarization, not run) |

### 23.4 Text to speech (`text-to-speech`)

| # | Model | Released | dl30 / likes / trend | Format | Status |
|---|---|---|---|---|---|
| 1 | software-mansion/Reverb-TTS | 2026-10-01 | 2.4k / 216 / 46.5 | `omnivoice` config, weights in `model/safetensors/<precision>/`, CC-BY-NC-4.0 | rejected (no importer opens the root folder). Needs: a pruned OmniVoice (per-layer kept KV heads `kept_kv_heads`, factorized embeddings `embedding_rank`) read from the precision sub-folder; about 1 day on top of the OmniVoice path |
| 2 | n4ze3m/tiny-voca | 2026-11-14 | 15k / 443 / 32.5 | own format (no model_type) | not checked |
| 3 | Zyphra/ZONOS3-Mini | 2026-11-09 | 196k / 665 / 25.5 | `zonos3` library, no config.json | needs arch (section 19.2) |
| 4 | fishaudio/drama-3, Aratako/Drama-3-Japanese | 2026-10-01 / 10-22 | 44k / 1.3k, 1.4k / 47 | `fish_omni` | rejected: model_type not supported |
| 5 | gradium/phonon-31m-en (+ 40m-multilingual, gated) | 2026-10-19 | 366k / 184 / 8 | HF `gradium_phonon_tts`, GGUF without `general.architecture` | rejected (HF model_type; the GGUFs are for Gradium's own runtime) |
| 6 | KittenML/kitten-tts-2-mini / -nano / -pico, KaleComputer/kale-tts-1-nano | 2026-11-13 / 11-16 | 13k, 7.8k, 4.6k, 456 | ONNX (StyleTTS 2) | not run (section 19.2: the espeak phonemizer is the open part) |
| 7 | inclusionAI/Ming-3.0-tts-0.5B | 2026-09-22 | 17.5k / 240 / 7 | `dense` (`BailingMMNativeForConditionalGeneration`, Qwen2 LM) | rejected: model_type not supported |
| 8 | bosonai/higgs-tts-3-4b, BreezeBlue/Breeze-TTS-2 | 2026-06 / 08 | 73k / 861, 25k / 1.0k | `higgs_multimodal_qwen3`, `breeze` | rejected: model_type not supported |
| 9 | hexgrad/Kokoro-82M, k2-fsa/OmniVoice, openbmb/VoxCPM2, Qwen3-TTS, XTTS-v2, chatterbox | | | | verified earlier (sections 12, 19.2) |

### 23.5 Image generation (`text-to-image`, `image-to-image`)

| # | Model | Released | dl30 / likes / trend | Format | Status |
|---|---|---|---|---|---|
| 1 | nvidia/Nemotron-Labs-Image-30B-A3B | 2026-09-24 | 218 / 151 / 124 | transformers (`nemotron_h`) | not checked (image generation through the language model; no diffusers folder) |
| 2 | MiniMaxAI/MiniMax-H3-Image (Comfy repack 4.4M) | 2026-11-03 | 1.0M / 2.6k / 56.5 | diffusers-style, `MiniMaxH3ImagePipeline` | rejected: "Not supported yet: the MiniMaxH3ImagePipeline diffusers pipeline" (section 21.1 #1) |
| 3 | OpenMOSS-Team/MOSS-Image-SFT, -Base, lodestones/Kromoss | 2026-10-11 / 10-19 | 15k / 1.0k, 57k / 516 | `MOSSImagePipeline` | rejected: pipeline not supported (section 21.1 #5) |
| 4 | black-forest-labs/flux-3-image-klein (+ `-comfy` 860k, `-base`) | 2026-10-13 | 128k / 1.1k | diffusers (gated: this token has no access) | needs arch (section 21.1 #13) |
| 5 | Pinkstack/LiliPixel-V1-190M | 2026-11-19 | 520 / 98 / 28 | custom `PixelArtDiTPipeline` | rejected: pipeline not supported |
| 6 | kandinskylab/Kandinsky-ImageSR-2.0 | 2026-11-24 | 4 / 12 / 12 | `KandinskyImageSRPipeline` | rejected: pipeline not supported |
| 7 | sensenova/SenseNova-U1.6-8B-MoT | 2026-11-16 | 297 / 55 / 44 | `neo_chat` | not checked (U1 text is supported, image generation out of scope, section 4) |
| 8 | data-archetype/dflow_2b, Retro-Diffusion/rd-flow-64, thejagstudio/tessera-small | 2026-11 | | own libraries | not checked (no diffusers folder) |
| 9 | Qwen-Image-2.1, FLUX.1, Krea 2, FLUX.2 Klein, Qwen-Image-Edit-2511 | | | | verified earlier (sections 15, 21) |

Check of the tool path: stabilityai/sd-turbo (`StableDiffusionPipeline`) and Wan-AI/Wan2.2-TI2V-5B-Diffusers (`WanPipeline`) pass the check and import.

### 23.6 Video generation (`text-to-video`, `image-to-video`)

| # | Model | Released | dl30 / likes / trend | Format | Status |
|---|---|---|---|---|---|
| 1 | Lightricks/LTX-2.5 (single files 3.0M dl30, 13.4k likes; unsloth GGUF 474k) | 2026-07-23 | 3.0M / 13.4k / 157 | single file; `-Diffusers` folder gated for this token | needs arch: the LTX-2 pipeline (`LTX2Pipeline`: audio VAE, Gemma 3 text encoder with connectors, `LTX2VideoTransformer3DModel`, video VAE, vocoder; seen in OpenMOSS-Team/VideoGym-LTX-2.3, which the check rejects as an unsupported pipeline). Large: audio and video, 22B transformer |
| 2 | Pika-Labs/Pika-H3-Flex (+ Turbo LoRA) | 2026-10-29 | 197k / 706 / 25 | `pika-h3-flex` / `minimax-h3` library files | needs arch (the MiniMax-H3 video family; no diffusers folder) |
| 3 | apple/FastFrames-L, -S | 2026-11-16 | 0 / 630, 221 | no downloadable weights at query time | not checked |
| 4 | Wan-AI/Wan2.2-TI2V-5B (native layout) | 2025-07-18 | 20k / 1.1k | Wan's own `ti2v` config | rejected (model_type `ti2v`); the `-Diffusers` repository imports and is verified (section 18) |
| 5 | MiniMax-H3 video community packs (H3-Tiny, ReDiverse, Sulphur, Cobijada, Singularity), LongCat-Video-Avatar Comfy repack | | | | community only |

### 23.7 Embeddings and rerankers (`sentence-similarity`, `feature-extraction`, `text-ranking`)

| # | Model | Released | dl30 / likes | Format | Status |
|---|---|---|---|---|---|
| 1 | hindsight-ai/hs-rerank-1 | 2026-10-28 | 2.34M / 10 | ModernBERT (mmBERT-small) cross-encoder, MIT | **verified** (23.8). Before: imported as a plain embedding model with the classifier head dropped (no rerank scores) and a different tokenization |
| 2 | Horizon-Labs/multilingual-reranker-small | 2026-10-01 | 84k / 3 | as #1, mean pooling, Apache-2.0 | **verified** (23.8) |
| 3 | google/embeddinggemma-2 | 2026-09-14 | 587k / 3.5k | HF `embedding_gemma2` with audio and vision towers | **verified** (bring-up round 3, section 25): the release stores the composite model without the `model.` prefix and keys `per_layer_config` by zero-padded indices; both are read now |
| 4 | nvidia/Nemotron-3.5-Rerank-1B-BF16 | 2026-11-13 | 894 / 2 | `mistral3` sequence classifier (`is_causal: false`, mean pooling, `score` head, sentence-transformers prompt template, remote code), NVIDIA license | rejected (`language_model.score.weight` unmapped). Needs the bidirectional Ministral 3 path plus the score head of 23.8 on a decoder, and the prompt template; about 1 day |
| 5 | tencent/OmniEVIE-4B | 2026-11-24 | 399 / 20 | `qwen3_5` with custom projection heads | rejected (`custom_text_proj`, `mlp_w1`, ... unmapped) |
| 6 | Linkup-Platform/linkup-sparseup-embed-v2 | 2026-11-18 | 224 / 15 | ModernBERT SPLADE (`vocab_fold_index`) | rejected: SPLADE output exists since #26 (section 35) for BERT MLM heads; ModernBERT MLM heads and `vocab_fold_index` are not read yet |
| 7 | perplexity-ai/pplx-embed-v2-context-0.6b, jinaai/jina-embeddings-v5-text-nano, knowledgator/EdgeCoder | 2026-10 / 01 / 10 | 2.2k, 84k, 3.3k | `pplx_contextual_qwen3_5`, `jina_embeddings_v5`, `deberta-v2` | rejected: model_type not supported (EdgeCoder: `deberta-v2` imports since #196, section 38) |
| 8 | opensearch-project/opensearch-neural-embed-v1, microsoft/harrier-oss-v1-27b, facebook/meta-encoder-v1 | 2026-11 / 03 / 11 | 615, 7.7k, 936 | `qwen3`, `gemma3_text`, `muse_glimmer` | import; tokenizers identical. Not compared |
| 9 | minishlab/blink-8M, -code-16M, -multilingual-64M | 2026-11 | 2.7k / 33 | model2vec static embeddings | not checked (no importer) |

### 23.8 Results and fixes

New verifications (catalog entries with pinned revisions; Studio's Discover lists each under its task and installs it in one click,
`VerifiedCatalogTests.CommittedEntry_IsListedUnderItsTask_AndInstallsWithOneClick`):

| Model | Files (official repository) | Reference | CPU | Vulkan | CUDA |
|---|---|---|---|---|---|
| Reson8/Rumble-2-Flash | BF16 safetensors | transformers 5.23 fp32 greedy, jfk + LibriSpeech, language detected and English forced | identical (4 of 4) | identical (4 of 4) | identical (4 of 4) |
| oruk/oruk-fourier-2b | BF16 safetensors | transformers plain greedy (as above) | identical (4 of 4) | identical (4 of 4) | identical (4 of 4) |
| microsoft/Aion-1.0-Instruct-2.3B | BF16 safetensors | transformers fp32 greedy with the checkpoint's modeling code, 17 tokens; tokenizer | identical | identical | identical |
| tiny-random-aion-instruct | `tools/mk_tiny_remote_code.py aion_instruct` | as above, 17 tokens | identical | identical | identical |
| nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB | `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` | llama.cpp b11177 greedy text, 40 tokens (CPU and Vulkan agree) | identical | identical | identical |
| hindsight-ai/hs-rerank-1 | F32 safetensors | sentence-transformers CrossEncoder logits, 6 pairs | tokens identical, max error 1.9e-6 | 2.3e-3 | 2.3e-3 |
| Horizon-Labs/multilingual-reranker-small | F32 safetensors | as above | tokens identical, 4.8e-6 | 1.7e-3 | 1.4e-3 |

Fixes:

- **ModernBERT cross-encoders** (`ModernBertForSequenceClassification`; hs-rerank-1 is the most downloaded reranker of the month). The mapping
  dropped `head.*` and `classifier.*`, so the checkpoint loaded as an embedding model. The head is now mapped (`head.dense` / `head.norm` /
  `classifier` → `classifier.pre` / `classifier.pre_norm` / `classifier.out`, with `classifier_pooling` and `classifier_activation` as the
  neutral keys `classifier.pooling` and `classifier.head_activation`), and the bidirectional branch of the decoder graph builds the classify
  graph from it (`SequenceClassifierHead`: pooled rows, dense, activation, norm, output). The masked-LM head is still not loaded.
- **Gemma-vocabulary BPE tokenizers with a Metaspace pre-tokenizer** (mmBERT and its fine-tunes): a space → ▁ normalizer followed by a
  Metaspace step with `prepend_scheme: always` and `split: true`. The prefix was missing and the text was merged as one unit (`▁▁spaces`
  instead of `▁` + `▁spaces`). The translator now takes the prefix and its scheme from the Metaspace step and sets the new neutral key
  `tokenizer.split_at_space_marker`, with which the ranked BPE merges each ▁-led piece on its own. The BPE path also reads the pair layout
  (`<bos> A <eos> B <eos>`) from the post-processor.
- **Aion 1.0** (`AionInstructHfMapping`): the Qwen3 layer with sliding layers from `layer_types` and per-type `rope_parameters` (YaRN ×16
  on the full layers, plain RoPE on the sliding ones); mapping only.
- **Ling 3 / LingSante MTP norm**: `final_layernorm` of the NextN layer maps to the draft head's `output_norm`.
- **Qwen3-ASR fixtures** (`tools/make_qwen3_asr_fixtures.py`): decoding is forced to plain greedy, since oruk's generation_config.json asks
  for beam search; `Qwen3AsrParityTests` takes the end-of-turn and transcript-marker ids per model (Rumble's pruned vocabulary).
- **Embeddings tests on CUDA**: `Sharplight.Embeddings.Tests` now uses the shared GPU switch (`SHARPLIGHT_TEST_PROVIDER=cuda`).
- **ModelSweep**: non-LLM kinds and diffusers pipelines, see the method above.

Not taken (owned elsewhere or not cheap): Inkling 2 (lead), ControlNet / TAESD / LyCORIS (image agent), Kolibri 1.1, Ternary-Bonsai 2.5 numerics,
Reverb-TTS, Nemotron-3.5-Rerank, embeddinggemma-2 HF, parakeet-ultra's VAD head, LTX-2.5, MiniMax-H3 (image and video).

## 24. Bring-up round 2 (2026-11-26): the official releases of the open quantization rows

The open rows of sections 10 and 11 that only needed the release's weight format (or a tensor-name mapping) read: MiniMax-M3.1-Flash,
MiMo-V2.6-Pro-RL, DeepSeek-V4.1-Flash, Nemotron-3.5-Bolt-74B-A9B-24GB and Nemotron-3.5-Super-VL-120B-A12B-NVFP4 now import from their official repositories at the pinned
revisions, and the header-only check agrees with the import. None of them fits this pod whole (250, 566, 510, 24 and 75 GB of weights;
Bolt fits the GPU, see below), so each was verified on a cut of the release itself: the first layers fetched by byte ranges
(`tools/truncate-hf-remote.py`, quantized tensors copied as stored, router rows cut to the kept experts), compared with the release's own
reference code in float32 on the exactly dequantized weights (`tools/dequantize-hf-checkpoint.py`, `tools/hf-logprob-reference.py`,
`tools/deepseek-v41-reference.py`). The cases are in `LogprobReferenceTests` (skipped when the cut is absent), now also on CUDA.

| Release (revision) | Weight format | What was added | Cut | Reference | Worst log-probability error, top 5 (CPU / Vulkan / CUDA) |
|---|---|---|---|---|---|
| MiniMaxAI/MiniMax-M3.1-Flash (ce7f4df) | `quant_method mxfp8`: E4M3 dense weights with U8 E8M0 exponents per 32 values (`weight_scale_inv`), NVFP4 compressed-tensors experts | MXFP8 read as `F8E4M3_B32` (exponent-row scales convert row by row, no scale array) | 4 layers (3 dense, 1 MoE), 32 of 128 experts | transformers 5.24.1 `MiniMaxM3SparseForConditionalGeneration` | 0.000 / 0.000 / 0.012 |
| XiaomiMiMo/MiMo-V2.6-Pro-RL (a066ba0) | block FP8; the fused `qkv_proj` stored as 8 slices [Q_i, K_i, V_i] (one per key-value head) quantized one by one, scales tiled per slice ([216, 48] for 27136 rows); MXFP4 experts | per-slice block scales (`HfFp8ScaleLayout.ChunkRows`); the `mimo_v2` mapping de-interleaves the slices of block-quantized checkpoints (vLLM's `mimo_v2` loader reads them so; the release's remote code splits [Q, K, V] and is fed the reordered rows) | 3 layers (1 global dense, 2 sliding MoE), 32 of 384 experts | the release's `modeling_mimo_v2.py` (two masking arguments renamed for transformers 5.24) | 0.000 / 0.001 / 0.027 |
| deepseek-ai/DeepSeek-V4.1-Flash (314113f) | FP8 E4M3 with E8M0 scales per 32 x 32 block, MXFP4 experts, Engram tables E4M3 with an E8M0 scale per 32 values | `deepseek_v41` on the `deepseek_v4` mapping (the V4.1 keys of the GGUF mapping, indexer `wk` / `k_norm`, the Engram gate `q_weight * k_weight`, the per-layer tables concatenated as `engram.table`); the Engram constants the release derives at load time (`DeepseekV41Engram`: bucket primes, head offsets, hash multipliers from numpy's PCG64 reproduced bit-exactly in `NumpyDefaultRng`, the compressed token map from `tokenizer.json`), all equal to llama.cpp's converter output in the unsloth GGUF; `**mapping` call arguments in templates (V4.1's chat template) | 3 layers (2 sliding, 1 compressing pairs with its indexer; the Engram memory of layer 1), 32 of 384 experts; the Engram buckets rebuilt above 100000 (config `engram_vocab_size`) with the table cut to their 2403994 rows | the release's `inference/model.py` on its `convert.py` output, its tilelang kernels replaced by torch code of the same arithmetic, without the simulated activation quantization | 0.004 / 0.001 / 0.002 |
| nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB (e0590ed) | ModelOpt `MIXED_PRECISION` with ggml blocks packed in safetensors (`"packing": "ggml"`: Q8_0 attention and latent projections, IQ2_XXS experts, U8 [N, K / block, block bytes]), NVFP4 Mamba projections | `HfGgmlPackedWeights`: those weights become weights of their block type over the same bytes | 8 layers (4 Mamba-2, 3 latent MoE with the Puzzle configs' 240 experts, 1 attention) | the release's `modeling_nemotron_h_puzzle.py` (torch path; mamba_ssm's gated RMS norm from its torch reference; gguf-py's dequantizers) | 0.037 / 0.003 / 0.003 (CPU: the int8 activation dot products of its ggml block kernels; CUDA with every native path, its weight-only NVFP4 off the FP4 GEMM, see below) |
| nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (ae13683) | ModelOpt NVFP4 experts (U8 codes, E4M3 scales per 16 values, an f32 second-level scale per expert), FP8 per-tensor attention, Mamba and LM-head weights | nothing new: the HF quantization round's NVFP4 and FP8 readers (the header check had already passed) | 8 layers (4 Mamba-2, 3 latent MoE with all 512 experts, 22 per token, 1 attention) | the release's `modeling_nemotron_h_omni.py` (torch path, as for Bolt) | 0.054 / 0.057 / 0.062 (CUDA with the FP4 GEMM, without the FP8 activation paths, see below; CPU and Vulkan agree to 0.003, so the difference to the reference is the same everywhere, likely a near tie in the 22-of-512 expert selection) |

The whole Bolt release (24 GB) also runs on the GPU of this pod: Vulkan, chat template, greedy, "What is the capital of Germany? Answer
in one sentence." gives a short think block and "The capital of Germany is Berlin." (95 tokens/s); it was not compared with a reference.

CUDA's native NVFP4 matmuls (`block_scaled_fp4`, docs/cuda.md) quantize the activations to FP4 and its FP8 GEMMs to E4M3. That matches
W4A4 / W8A8 checkpoints but not weight-only ones: Bolt's NVFP4 Mamba projections are `W4A16_NVFP4`, and with the native FP4 path the Bolt
cut was 0.31 off the reference. Since 2026-11-26 every quantized weight carries the activation scheme its checkpoint declares
(`WeightInfo.Activations`, read by `HfActivationSchemes` from ModelOpt's per-layer `quant_algo` or the compressed-tensors groups'
`input_activations`, stored in `.slm` packages as the `WACT` section), and weight-only weights never take a kernel that quantizes
activations to FP8 or FP4 (docs/cuda.md, "Weight-only checkpoints"). Bolt's CUDA case now runs with every native feature on: 0.003
(features on, the same as without them). Super-VL declares W4A4 for its NVFP4 experts and W8A8 (static per-tensor input scales) for its
FP8 projections, so both native paths stay: with the FP4 GEMM on its case is 0.062 off; the FP8 activation rounding moves this cut by
0.17-0.19 (dynamic per-128-value scales, ours) and its own static-scale rounding, simulated in the reference
(`tools/hf-logprob-reference.py --fp8-input-scales`), by up to 0.19 as well, the two up to 0.31 apart, so its CUDA case keeps the FP8 activation
paths off (`block_scaled_fp8`, `native_gemm_fp8`, `matrix_fp8`, `fp8`). Open: the static input scales of W8A8 checkpoints (the FP8
GEMMs quantize with dynamic scales) and a W8A16 GEMM: weight-only FP8 prompts run the f16 GEMM on decoded weights (Qwen3-8B-FP8
declared weight-only: prefill 512 tokens 5,954 against 11,145 tokens/s, decode unchanged).

Prompt "The capital of France is Paris. The capital of Germany is" (12 tokens, no BOS, as the releases' tokenizers encode it).
`ReleaseQuantLayoutsTests` covers the MXFP8 decode, the per-slice scale tiling, the ggml packing and the Engram constants and token map
(SHA-256 equal to the GGUF's) on synthetic or header data.

Not done this round:

- **Inkling-2-Small** (thinkingmachines/Inkling-2-Small, 390 GB, ModelOpt NVFP4 with a `parameter_groups` quant config): the modeling
  code is public now (transformers 5.24 `inkling2`, 1882 lines), so it is verifiable; the new blocks of section 10 item 3 remain (about
  3-4 days) plus the new ModelOpt config layout.
- The full models were not run (disk and time); MiniMax-M3.1 and DeepSeek-V4.1 need routed experts on disk on this pod (hardware.md),
  DeepSeek-V4.1's 196 GB of Engram tables are read row by row from the memory map.

## 25. Bring-up round 3 (2026-11-26): Inkling 2 Mini, Qwen3-TTS Base and VoiceDesign, EmbeddingGemma 2, Parakeet Ultra

Picked from the gaps of compatible-models.md section 9 and section 23 by Hub demand on 2026-11-26 (30-day downloads / likes):
thinkingmachines/Inkling-2-Mini (97k, its unsloth GGUF 2.4M; 6.1k likes, the most trending model of the month), Qwen/Qwen3-TTS-12Hz-1.7B-Base
(4.1M), -0.6B-Base (888k) and -1.7B-VoiceDesign (708k), google/embeddinggemma-2
(587k / 3.5k) and moondream/parakeet-ultra (15k / 175). Each is verified on its publisher's files at a pinned revision against the
publisher's reference code, has a catalog entry and installs from Studio's Discover page with one click
(`VerifiedCatalogTests.CommittedEntry_IsListedUnderItsTask_AndInstallsWithOneClick`).

| Release (revision) | What was added | Reference | CPU | Vulkan | CUDA |
|---|---|---|---|---|---|
| thinkingmachines/Inkling-2-Mini (c9d0283), cut to 32 of 128 experts with all 24 layers (`tools/truncate-hf-remote.py ... --layers 24 --experts 32 --rows 'mlp\.experts\.w(13\|2)_weight(_scale\|_amax)?$=32'`) | `block_residual_decoder` (below); ModelOpt parameter-group experts | transformers 5.24.1 `Inkling2LoopForConditionalGeneration`, float32, the experts dequantized by its own conversion op | top-5 log-probabilities within 0.001 | within 0.001 | within 0.05 (without the native FP4 / FP8 paths) |
| tiny-random-inkling2 (`tests/Sharplight.Families.Tests/tools/mk_tiny_inkling2.py`) | 8 layers, the loop over layers 2-5 run 3 times | transformers 5.24.1, float32 | prompt logits, 24 greedy ids identical | identical | identical |
| google/embeddinggemma-2 (f9972ac) | the release's tensor names and per-layer config keys | sentence-transformers 6.1 (transformers 5.24.1), float32, 8 texts and the query prompt | tokens identical, cosine 1.000000 | 1.000000 | 1.000000 |
| Qwen3-TTS 0.6B-Base, 1.7B-Base, 1.7B-VoiceDesign | speaker encoder, codec encoder, in-context / embedding-only prompts, instructions | `qwen_tts` 0.1.1 (transformers 4.57.3), float32 | 0 teacher-forced disagreements, speaker embedding 1.2e-6 | 0 disagreements | 0 disagreements |
| moondream/parakeet-ultra (73175eb) | the voice-activity head is skipped | transformers 5.24.1 `ParakeetForTDT` (parakeet-tdt-0.6b-v3's processor and tokenizer configs next to the release's weights; the release ships none) | log-mel 1.9e-4 of 4.4, encoder 9.5e-7 of 0.19, greedy TDT tokens and text identical (jfk, LibriSpeech 29 s) | encoder 1.9e-4 of 0.19, tokens and text identical | tokens and text identical |

**Qwen3-TTS Base and VoiceDesign** (official Qwen releases: 1.7B-Base fd4b2543, 0.6B-Base 5d839924, 1.7B-VoiceDesign 5ecdb673; no
0.6B-VoiceDesign exists; details in section 12). Voice cloning uses a new ECAPA-TDNN speaker encoder graph (SE-Res2Net blocks, multi-layer
aggregation, attentive statistics pooling; generic ops) over a 128-bin log-mel, plus the 12 Hz codec's Mimi encoder for the reference's
codes; it follows the reference's in-context prompt (reference and request text over the reference frames) or uses the speaker embedding
alone, with the text interleaved with the first frames (the wrapper's default for cloning). VoiceDesign reads the voice description from
`SpeechSynthesisOptions.Instructions`. Against `qwen_tts` 0.1.1 in float32: ids identical; prompt rows 6e-8 to 1.5e-7; speaker embedding
1.2e-6 (0.6B) / 6e-7 (1.7B) relative RMS on CPU, Vulkan and CUDA; reference codes 1616 of 1616 identical; teacher forced over 43-119
frames, 0 talker and 0 code-predictor argmax disagreements in all four cases on all three providers (worst top logit 0.017-0.048); greedy
frames identical up to the reference's first near tie; decoded audio 1e-6 to 4e-6; saved voices and the .slm round trip identical. The
1.7B models needed a fix of the code predictor's embedding stand-in where talker and predictor widths differ (this also lets 1.7B-CustomVoice
load; not verified). Greedy in-context cloning tends not to stop, in the reference too; the sampling defaults do.

**Inkling 2 Mini.** The canonical architecture `block_residual_decoder` (`BlockResidualDecoderAdapter`, `GatedSinkAttention`;
`Inkling2HfMapping` for the release layout `model.llm.*`):

- Block attention residuals as in Kimi K3 (`AttentionResiduals`), in the Inkling 2 variant: the mix is a one-query attention over the
  RMS-normalized checkpoints and partial sum (values normalized too, scores scaled by H^(-1/2)); full layers mix three inputs (query, key,
  value), every layer mixes its MLP input, the output head mixes the final rows. A layer at a block boundary banks its input after its
  attention input was mixed.
- Attention without rotary embeddings: per-token sinks (a projection of the query input, one logit per token and head; CachedAttention
  `sinks` [T, Hq], a new form on CPU and on the per-(head, query) GPU kernel that also serves the relative bias), a sigmoid output gate, L2
  clips of the queries (with a per-head scale), keys and relative states, weight-less value RMS norms, the query-conditioned relative bias of
  Inkling v1 (extent 1024 on both layer types), the log-floor scaling of queries and relative states on the full layers, scores scaled by
  1/sqrt(D).
- Short convolutions: static ones of the sliding layers' keys and values, `(x + conv(x)) / sqrt(K + 1)`; per-token ones of the full layers'
  keys and values, whose taps are the static kernel plus a projection of the key (value) input per head group, `(x + conv(x)) / sqrt(2K + 1)`.
  The window of the last K - 1 rows comes from a `CausalConv1d` of K - 1 copies of the rows with one-hot kernels, so the multi-sequence,
  snapshot and rollback forms of that op carry it without a new op. Residual convolutions of the attention and MLP outputs.
- Sigmoid routing with a selection bias and route scale 8, the soft-capped SwiGLU (the `situ` activation: gate cap 4, up cap 25), the final
  logit soft cap 30, the unpadded vocabulary (200058 of 201024 rows).
- The loop: layers 6-17 run 3 times with KV caches and convolution windows of their own per pass (48 layer passes); passes 2 and 3 restart
  from the core's input rows and checkpoints and gate four messages per layer (query, key, value, MLP) from the previous pass into the layer's
  inputs, `(1 - tanh(F d)) x + tanh(G d) m` with `d = D [rms(x), rms(m)]`.
- Weights: the release keeps the experts as ModelOpt parameter groups with underscore names (`w13_weight`, `w13_weight_scale`, ...): NVFP4
  in layers 0-19 with a per-expert factor `amax / outer_scale_denominator`, MXFP8 (E8M0 exponents per 32 values) in layers 20-23, BF16
  elsewhere. `HfSuffixedScaleLayouts` renames them for the FP4 and FP8 readers (the factor becomes the NVFP4 second-level scale). Its
  `hf_quant_config.json` asks for NVFP4 and MXFP8 activations; transformers dequantizes the weights only, and so do the CPU and Vulkan
  paths. CUDA's native FP4 / FP8 paths quantize activations and move the cut 1.1 off the weight-only reference, so the CUDA case runs
  without them (as for the Nemotron releases of section 24).

The whole release (20.5 GB) also runs on the GPU of this pod: Vulkan, chat template (the default system turn "Thinking effort level: 0.9"),
greedy, "What is the capital of Germany? Answer in one sentence." gives a short thinking turn and "The capital of Germany is Berlin."
(prefill 73 tokens/s for 27 tokens, decode 80 tokens/s; CUDA gives the same 76 tokens, prefill 237 tokens/s, decode 80 tokens/s). A float32 reference of the whole model needs about 100 GB, more
than this pod's 62 GB memory limit, so the catalog entry is `partial` (verified on the cut).

The tiny model's random router has near-tied expert scores; with f16 KV caches the rounding switches experts in some of its 20 layer passes,
so its generation case runs with f32 caches (the batched-decoding test, which compares the engine with itself, keeps f16).

**EmbeddingGemma 2.** The mapping existed for the text model saved alone; the release stores the composite model without the `model.`
prefix (`language_model.*` next to `audio_tower.*`, `vision_tower.*`, `embed_audio.*`, `embed_vision.*`, which are skipped) and keys
`per_layer_config` by zero-padded layer indices (`"05"`), which left the full-attention layers with the sliding layers' head size.

**Parakeet Ultra.** A post-trained parakeet-tdt-0.6b-v3 whose `vad_head.*` (a voice-activity head for moondream's own runtime) is not
used for transcription and is skipped.

Not done this round: Inkling-2-Small (`inkling2`: the mapping, per-expert output scales and a cut of the 390 GB release, about 1 day; done in
#85, section 26), the Inkling 2 GGUFs (the unsloth repository moved its files to `Old_Support/` during the round; the `inkling2_loop` GGUF
mapping came with #85), parakeet-redux's int8 convolutions, Granite
Speech TurboCTC, Nemotron 3.5 Rerank, LTX-2.5, Kandinsky Image SR, Kolibri 1.1, Sarvam 105B (transformers 5.24 now has `sarvam_mla`), ERNIE
5.5 Flash Preview (no modeling code).

## 26. llama.cpp additions after 8ca5a80 (2026-11-27, issue #22)

llama.cpp HEAD b12798 (9fa7a33, 2026-11-26) has 182 architecture names, 10 more than the pinned parity commit 8ca5a80 (section 4, last table).
References for this round come from a CPU build of that HEAD (`cmake -B build -DGGML_CUDA=OFF`, targets `llama-completion`,
`llama-quantize`; its `convert_hf_to_gguf.py` and `gguf-py` for conversions).

| Arch | Upstream commit | Status | Issue |
|---|---|---|---|
| domynedge | 55d323507 (2026-11-20) | supported, verified on Domyn-Edge-Teacher-IF | #22 |
| inkling2_loop | 29b52d398 (2026-11-20) | supported since section 25 (GGUF since #85) | #85 |
| inkling2 | 5c008e000 (2026-11-15) | supported, verified on a cut of Inkling-2-Small (HF and the unsloth Q8_0 GGUF) | #85 |
| hy_v4_flash | c94333133 (2026-11-25) | supported (tiny checkpoints; AtomicChat IQ2 GGUF vs HEAD 15fcfc7, #126) | #83, #126 |
| zaya1 | 98d67c8d5 (2026-11-18) | supported, verified on ZAYA1-8B | #82 |
| zaya (fork) | PR #23112 (May 2026, not merged) | supported, verified on Abiray/ZAYA1-8B-GGUF Q8_0 | #120 |
| raon1 | 5a09582d8 (2026-11-25) | supported, verified on Raon-1-mini(-preview); nano (`raon1nano`, KRAFTON's fork b662635) verified in #123 | #84, #123 |
| kokoro, zonos3, tiny-voca | 307e3f155, 7ae3c6b23, 3574df84b | TTS, speech workstream | #16 |
| moshi | c622f623f (2026-11-21) | speech-to-speech | #21 |

**Domyn Edge** (`domynedge`, HF remote code `DomynEdgeForCausalLM`). 36 layers: 9 full-attention layers with 256-wide heads and no
rope, 27 sliding-window layers (1025 positions including the current one) with 64-wide heads and rope; RMS norms before and after
attention and MLP (canonical `attention.out_norm` / `mlp.out_norm`), an unweighted q norm and a weighted k norm per head, SwiGLU, tied
embeddings. The only new decoder feature is `attention.layer_scales` (one attention scale per layer; here 1/sqrt of each layer's head size,
which `attention.scale` cannot express next to per-layer head sizes). Mappings `DomynEdgeHfMapping` and `DomynEdgeGgufMapping`; the GGUF
pre-tokenizer `domyn-edge` is Qwen2's.

- Tiny checkpoint (`tools/mk_tiny_remote_code.py domynedge`, 6 layers, head sizes 32/16, window 5, seed 1, weight std 0.08; smallest
  greedy margin 0.21): 24 greedy ids and prompt logits identical to the remote code on CPU, Vulkan and CUDA, HF and the converted f32
  GGUF; llama.cpp b12798 gives the same text from that GGUF; batched decoding equals single-sequence decoding
  (`LlamaCppAdditionsFamilyCases`, `HubSweepFamilyServingTests`). Dropping the per-layer scales or shrinking the window by one fails the case.
- domyn/Domyn-Edge-Teacher-IF (3f968ac): with the chat template ("Explain in a short paragraph why the sky is blue.", thinking off,
  greedy) the BF16 safetensors and BF16 GGUF give exactly llama.cpp's 78-token answer up to the end of text on CPU, Vulkan and CUDA.
  Q8_0 (own conversion and prithivMLmods/Domyn-Edge-Teacher-IF-GGUF) is identical for 68 tokens, then takes " it" where llama.cpp's
  Q8_0 takes " the" (a 0.13 near tie in float32 transformers: 30.46 vs 30.33). Q4_K_M: CPU identical to llama.cpp for 56 tokens, Vulkan
  leaves at the 18th token (transformers float32: " appears" 23.42, " contains" 23.05; Vulkan takes the float32 choice). Raw-text prompts
  degenerate into repetitions in every runtime, transformers included ("The capital of France is" → " is is is is mus mus ..."); the
  catalog note says to use the chat template.

**ZAYA1** (`zaya1`, transformers `zaya` / `ZayaForCausalLM`, Zyphra/ZAYA1-8B: 40 layers, hidden 2048, 8 query and 2 key/value heads of 128,
16 experts of 2048 plus a skip expert, top-1). It maps onto the canonical `hybrid` stack (`ZayaHfMapping`, `Zaya1GgufMapping`) with two new
pieces: `CcaAttention`, compressed convolutional attention (the raw q/k rows go through a depthwise and then a grouped causal convolution of
kernel 2, the grouped one as an expert-indexed product with one [head, 2·head] matrix per group; residual paths q_res = (q + k)/2 and
k_res = mean of q_res over the query heads of a key head; q/k L2-normalized to sqrt(head_dim), keys times a per-head temperature, rope on half
of each head; values = [current half, previous row's delayed half]) and `SkipExpertRouter` (router projection + bias, plus the previous layer's
router rows times a scale, RMS norm, two GELU layers, softmax over the experts and the skip class; top-1 among the real experts by the biased
probabilities, zero output when the skip class scores higher). Residuals use per-channel scales and a folded bias, the input rows
`(x + b) · s`. The three one-row windows of a CCA layer (raw q/k, depthwise output without its bias, delayed values) are `CausalConv1d`
states, so batching, snapshots and speculative rollback cover them like any convolution state. The skip expert never wins in the published
model: its class bias is -1 (transformers even resets it to -1 on load) and probabilities lie in [0, 1].

- Tiny checkpoint (`tools/mk_tiny_zaya1.py`, 6 layers, 4 experts, router MLP weights with std 1 for decisive top-1 choices; smallest greedy
  margin 0.087): prompt logits and 24 greedy ids identical to transformers 5.24 on CPU, Vulkan and CUDA, HF and the converted f32 GGUF;
  llama.cpp b12798's `llama-simple` gives the same text from that GGUF. KV caches are kept in f32 for these cases: f16 rounding flips a
  router near-tie on the CPU. A variant with the skip expert's class bias 0 (`TINY_SKIP_BIAS=0`, GGUF only, since only llama.cpp honours the
  stored bias) matches llama.cpp's text, which leaves the plain model's after 12 tokens. Batched decoding equals single-sequence decoding
  (`HubSweepFamilyServingTests`), rolled-back and snapshotted states equal plain decoding (`RecurrentRollbackTests`, `StepStateSnapshotTests`).
  The tokenizer's post-processor appends `<|im_end|>` to every plain encode (transformers and Sharplight do; the converted GGUF says
  `add_eos_token`), which `llama-completion` refuses; chat prompts are unaffected (the template starts with `<bos>`, nothing is added).
- Zyphra/ZAYA1-8B (67d34da): the chat answer to "Explain in a short paragraph why the sky is blue." (template defaults, thinking on, greedy,
  160 tokens). Float32 transformers has two 0.003-logit near ties, at token 36 (" how" / " the") and token 98 (" light" / " and"). The BF16
  GGUF on the CPU gives exactly llama.cpp b12798's (CPU) tokens for about 140 tokens (both take " how", then " and"), the BF16 safetensors and
  GGUF on Vulkan and CUDA are identical to them up to the first tie and take " the" there. Q8_0 (own conversion with `llama-quantize`):
  Vulkan identical to llama.cpp's Q8_0 for 31 tokens, then " about" where llama.cpp takes " to" (0.12 apart in float32 transformers).
- Community GGUFs of the pre-mainline fork (llama.cpp PR #23112; Abiray/ZAYA1-8B-GGUF e16067c, JusteLeo/ZAYA1-8B-GGUF 976ec75, May 2026;
  #120): `general.architecture` `zaya`, `block_count` 80 = attention block 2i and MoE block 2i+1 of layer i, Zyphra's original
  checkpoint layout. `ZayaGgufMapping` maps them onto `Zaya1GgufMapping`'s canonical weights: the residual scaling in front of block j
  (`blk.j.res_scale_{hs,res}`, x = (hs + b_hs)·s_hs + (r + b_res)·s_res; block 0's is the input scale, the global `res_scale_*` the one after
  the last block) becomes layer (j-1)/2's mixer residual (j odd) or layer j/2-1's feed-forward residual (j even) with the bias folded as
  mainline's converter does; `cca_val_proj1` / `cca_val_proj2` are the current / delayed value halves, `cca_k_scale` the key temperature,
  `cca_conv_grp` torch order [groups·out, in, taps] (BF16); router `ffn_gate_inp`, `ffn_norm`, `ffn_gate`, `zaya_router_mlp2/4`,
  `zaya_router_biases`, `zaya_router_eda`. The fork's converter left `<|im_start|>` and `<eos>` normal tokens (a chat prompt then tokenizes
  into 42 instead of 27 tokens) and wrote `add_eos_token` false; the mapping marks both as control and appends EOS as mainline does.
  Checked on Abiray's Q8_0 against our mainline Q8_0 conversion: every Q8_0 tensor is byte-identical and the float ones equal, except the
  three router MLP matrices, which the fork quantized to Q8_0 (mainline forces f32). With those swapped for mainline's f32 matrices
  (fork names kept), CPU prompt logits are bit-identical to the mainline Q8_0 and so is the 160-token chat answer above; as published, the
  answer equals mainline Q8_0 for 31 tokens and then takes " to do with" for " about" (the 0.12 near tie above), prompt logits within 0.66
  (rms 0.11). Tiny cases: `tools/zaya1-gguf-to-zaya-fork.py` rewrites the tiny zaya1 GGUFs in the fork layout, which give the same ids.

**Hunyuan v4 Flash** (`hy_v4_flash`, tencent/Hy4-flash; HF `HYV4FlashForCausalLM` / `...ForConditionalGeneration` without a transformers
class or shipped modeling code, so llama.cpp HEAD's `src/models/hy-v4-flash.cpp` is the reference). The Hunyuan v4 trunk (hyper-connections
without a mixing matrix, gated MLA with sinks, dense first block and sigmoid-routed MoE with clamped routed experts) plus: sparse and
sliding-window MLA layers of one latent geometry (`layer_types`; the window layers have `swa_num_attention_heads` and their own rope base,
`attention.sliding.*` as for dots.3), sandwich norms (canonical `attention.out_norm` / `mlp.out_norm`, as the decoder family's), latent routed
experts (`mlp.latent_down` / `latent_up`), DeepSeek-V4.1's Engram with per-head lookup norms, a key/value bias, an RMS-normed value times
`pre_gamma` and per-stream offsets of the gate (`EngramMemory`), and a pooled indexer on the sparse layers. The indexer caches
[W_v·k | W_g·k] of the RMS-normed token key k; a pool of 4 tokens is the per-channel softmax(gate + position bias)-weighted sum of the values,
RMS-normed and rotated at its first token's position (`IndexerTopK` with `group_score` "pooled" plus `pool_norm_eps`, `pool_rope_dims`,
`pool_rope_style` gptj and `pool_rope_last`); a query attends the best `top_k / 4 − 1` earlier pools plus its own pool, complete or not
(attribute `own_group`). Rotary pairs are interleaved (llama.cpp reads the rope rows as stored; Hy4-preview's transformers port rotates
halves). The released files carry M-RoPE sections (llama.cpp's IMROPE after a pair reorder); for text rows all position planes are equal and
that is the plain interleaved rope; image rows run on M-RoPE since #127 (section 7). Mappings: the HyV4Flash parts of `LatentDecoderGgufMapping` and `LatentDecoderHfMapping`; the HF import keeps each Engram module's
table (no 127 GB concatenation) and turns the `lookup_table` tensor and the hash multipliers into the weights `engram.token_ids` /
`engram.hash_multipliers` (the multipliers come from numpy's PCG64 seeded with `engram_seed` + 10007 · layer id: `NumpyRandom`, checked
against numpy). The MTP block and the dfly draft layers are not imported (llama.cpp skips them too); the vision tower comes from an mmproj file (`hy_v4_flash` projector, #127, section 7) or the safetensors' `vit.*` tensors (#480).

- Tiny checkpoint (`tools/mk_tiny_hy_v4_flash.py`: 5 layers, 2 sparse (index_topk 8, pools of 4, 8 indexer heads) and 3 sliding (window 8,
  twice the heads), 2 Engram modules, latent 24 < hidden 64, 3 streams), converted by llama.cpp HEAD a07831a's `convert_hf_to_gguf.py`
  (`tools/convert_tiny_gguf.py`): 19 greedy ids (up to the tokenizer's end of text) identical to llama.cpp HEAD on that GGUF
  (`tools/llamacpp_greedy.c`, against `libllama`) on CPU, Vulkan and CUDA, HF and GGUF; prompt logits of the HF checkpoint within 0.018 of
  llama.cpp's (largest 21). A dense `top_k` or a wide window changes llama.cpp's first token, so the selection and the window are covered.
  Batched decoding equals single-sequence decoding (`SparseAttentionServingTests`), and the extended `IndexerTopK` equals the CPU oracle on
  Vulkan and CUDA (`SparseAttentionTests`, "pooled-own"). With 2 indexer heads, pools often scored exactly 0 (every head's dot negative) and
  llama.cpp's `std::partial_sort` top-k broke those ties in no defined order (0.11 logit gaps with identical ids), hence the 8 heads.
- AtomicChat/Hy4-flash-GGUF (dc1525f, `Hy4-flash-AD-IQ2_S-IQ2_XXS-0000{1,2}-of-00002.gguf`, 49.06 + 35.64 GB, sha256 as on the Hub;
  converted with llama.cpp PR #32517, which HEAD 15fcfc7 loads as is; #126) on fedora-blackwell. The first shard holds the network (routed
  experts IQ2_XXS gate/up and IQ2_S down, the rest Q8_0, norms f32), the second only the Engram table `per_layer_token_embd.weight`
  (Q4_0, 660,006,416 rows of 96). Split loading, the IQ2 / Q4_0 types and the `hy_v4` pre-tokenizer need nothing new: the prompt ids equal
  llama.cpp's for a 32-token chat prompt and a 5519-token one, and the chat template (reasoning effort `high` by default, the answer starts
  in `<think:opensource>`) renders exactly as jinja2 renders it. The table is a gathered weight: on the CPU every weight stays in the
  mapped file (peak RSS 24 GB for the chat answer below, 34 GB with the long prompt), on Vulkan / CUDA the whole model is 78.9 GiB of
  device memory. On a machine with ~40 GB MemAvailable the CPU slot used to need `--gpu-mem 90`; since #154 the planner counts mapped
  weights against the physical RAM. With `--cpu-offload --gpu-mem 56` (a 64 GB-class GPU) 53.5 GiB stay on the GPU and 25.4 GiB of layers on the CPU (24.8 tok/s
  decode); that placement compiles the CPU groups' experts a second time as streamed GPU segments, and their IQ2 lookup grids (constants
  without a `WeightInfo`) made the Vulkan segment throw `ArgumentNullException` until #126 (`StreamedExpertsTests.StreamedIqExpertsMatchTheGpu`).
  Decode: 77.8 tok/s Vulkan, 94.7 CUDA, 2.2 CPU (llama.cpp HEAD CPU without repacking pages its experts in from disk here, ~0.25 tok/s).
  The release is unusually sensitive to rounding (AtomicChat reports 8 % different top tokens even between Q8_0 and BF16; a router
  near-tie moves 16 of 512 experts). Prompt logits of the 32-token chat prompt: Sharplight Vulkan vs CUDA rms 0.016 (max 0.09); the same
  Vulkan prompt as one pass vs token by token rms 0.24; Sharplight CPU vs GPU rms 0.22; llama.cpp's own CPU vs Vulkan rms 0.38
  (correlation 0.985); Sharplight CPU vs llama.cpp CPU rms 0.30 (0.990), Sharplight Vulkan / CUDA vs llama.cpp CPU 0.34 (0.988). So a
  few tenths of a logit is the noise floor of any change in summation order, and greedy texts part at the first gap of that size.
  Greedy chat answer ("Explain in a short paragraph why the sky is blue.", template defaults, 160 tokens; `tools/llamacpp_greedy.c`
  against HEAD's CPU and Vulkan builds, Sharplight's `--trace`): Sharplight CPU gives exactly llama.cpp Vulkan's 160 tokens, through
  14 steps with a gap under 0.5 (smallest 0.048); Sharplight CUDA (and Vulkan with `--cpu-offload`) equals llama.cpp CPU for 66 tokens,
  then a 0.11 / 0.12 near tie; Sharplight Vulkan equals llama.cpp Vulkan for 24 tokens (0.21 / 0.31) and llama.cpp CPU for 15 (0.35 / 0.26);
  llama.cpp CPU and Vulkan part from each other at that same 15th token. Every text explains Rayleigh scattering in the reasoning block.
- Image prompt (#481): AtomicChat's GGUF has no `hy_v4_flash.rope.dimension_sections`, without which libmtmd refuses the projector, so both
  runtimes ran a copy of the first shard with the key added ([12, 10, 10, 0], `tools/gguf_add_int_array.py`; tensor data compared equal, second
  shard symlinked; `~/models/gguf/Hy4-flash-AD-mrope`). Prompt: moon-640x480.png (315 rows) and "Describe this image in one short paragraph." through
  the template, 346 rows, + 96 greedy tokens: within the 512 window and `index_topk`, so neither of the two window / pool differences is in play (the
  Engram media id of #483 is). `mtmd_greedy` (e89795bf7) got the same text with `<__media__>`. Another process held 13.5 GB of the GPU, so
  Sharplight CUDA ran `--cpu-offload --gpu-mem 72` (69.5 GiB on the GPU), Vulkan the same flags (41.3 GiB there, all expert groups on the CPU; #585)
  and llama.cpp Vulkan 34 GPU layers (it printed all ids, then crashed at exit). All five texts read the front page
  (New York Times, "MEN WALK ON MOON"; llama.cpp CPU reads June 21 1969, the others July 21). Free-running first divergences, each with the runtime's
  own top-2 gap (first / second):
  Sharplight Vulkan = llama.cpp CPU for 19 tokens (0.061 / 0.037); Sharplight CPU = llama.cpp Vulkan for 18 (0.53 / 0.42), llama.cpp CPU for 2
  (0.98 / 0.59); Sharplight CUDA takes another first token in a 0.005 tie (llama.cpp CPU 0.62, Vulkan 1.3); llama.cpp CPU and Vulkan part after 2.
  Two of these are not near ties on llama.cpp CPU: at step 2 it prefers "provide" over "to" (the token all of llama.cpp Vulkan, Sharplight CPU and CUDA
  take) by 2.66, and at step 29 its "June" / "July" choice is 2.45 from every other runtime's. Teacher-forced on llama.cpp CPU's 96 ids, logits rms:

  | mean rms (top-1 differing of 96) | llama.cpp CPU | llama.cpp Vulkan |
  | --- | --- | --- |
  | llama.cpp Vulkan | 0.318 (3) | |
  | Sharplight CPU | 0.331 (8) | 0.304 (5) |
  | Sharplight CUDA | 0.321 (3) | 0.270 (2) |
  | Sharplight Vulkan | 0.327 (6) | 0.261 (5) |

  so Sharplight is as far from llama.cpp as llama.cpp's two backends are from each other. Hashing the pad id instead (as llama.cpp, #483) moves Sharplight
  CUDA by 0.22 and the exact GELU in the tower (section 7) by 0.28, both below that spread, so this file cannot judge either choice.
- Sparse regime (context > `index_topk` 2048, so both runtimes really select pools): docs/hardware.md plus "Summarize the document above in
  three sentences." through the template (5519 tokens). Against llama.cpp HEAD Vulkan: Sharplight Vulkan identical for 56 tokens (then
  0.05 / 0.03, "." vs ","), CUDA for 54 (0.36 / 0.05), CPU for 49 (0.12 / 0.08); the three Sharplight providers agree for 49 tokens. Decode
  at 5.5k tokens: 43 tok/s Vulkan, 48.7 CUDA, 1.7 CPU (CPU prefill 19 tok/s). llama.cpp CPU was not run at that length (paging).

**Raon-1 mini** (`raon1`, HF remote code `raon1_mini` / `Raon1MiniForCausalLM`, KRAFTON/Raon-1-mini and -preview: 25 layers, hidden 2560,
19 Raon delta attention (RDA) and 6 latent attention layers, 128 experts top 6 plus a shared expert, 4 hyper-connection streams). It maps onto
the canonical `latent_decoder` (`LatentDecoderHfMapping.Raon1`, `LatentDecoderGgufMapping.Raon1`), which had latent attention, the channel-wise
delta rule (Kimi-Linear's KDA), SiTU, sigmoid-routed MoE and `StreamHyperConnections`. New pieces:
- RDA on `ChannelDeltaAttention`: the decay `lower_bound·sigmoid(exp(A_log)·(f_b(f_a(x)) + dt_bias))` (`linear_attention.decay_bound`, −5) and a
  write gate (`linear_attention.write.weight`, HF `rda_w_proj`, GGUF `ssm_rda`) that scales the values by
  `σ(β + δ) / σ(β) = exp(softplus(−β) − softplus(−β − δ))`; separate q/k/v convolutions and the full-rank output gate already existed.
- NoPE gated latent attention: `rope.style none` (the 64 "rope" channels stay unrotated, scale 1/sqrt(192)) with the sigmoid output gate.
- Raon_mHC: `hyper_connections.chart_mixing` builds the stream mixing from a Helmert chart instead of Sinkhorn: E = Q Z Qᵀ from the (N−1)²
  logits, ρ = max(0, max(−E/B)) with B = (I + 11ᵀ/N)/2, H = I + σ(η)(B + E/(1+ρ) − I), applied transposed; the HF importer packs the ten
  parameters of each site into llama.cpp's `hc_*_{fn,base,scale}` layout. The streams are averaged before the output norm.
- Reasoning-effort steering (official Raon-1-mini, not the preview): per-layer vectors added to the MoE output times the effort's factor
  (`mlp.steering`; HF `reasoning_effort_steering`, GGUF `ffn_effort_steer` and `raon1.reasoning_effort.*`). Per request (#124): the importers
  write `reasoning_effort.{names,scales,default}` (none = thinking off at the config's `none` alpha when above 0, else the remote code's
  `NO_THINKING_ALPHA` 0.1; low 0.3, medium 0.1, high 0.05 (default), xhigh 0.02, max 0), the token graphs take every row's factor as the
  `steering_scale` input (`InputRole.SteeringScale`; the embeddings graph keeps `mlp.steering_scale`, the default's), and the model lists
  the efforts as `LlmModel.ReasoningEfforts`. Requests name one in `GenerationRequest.ReasoningEffort` (OpenAI `reasoning_effort`,
  `ChatOptions.Reasoning`, CLI `--reasoning-effort`); a chat request with thinking off (`enable_thinking` false) and no effort steers as
  `none`, as vLLM and the remote code's `set_reasoning_effort("none")` do; unknown efforts are rejected. The factor is part of the
  prefix-cache key (`CacheSalt`), so cached KV never crosses efforts. llama.cpp b12798 does not know these tensors and refuses KRAFTON's
  official GGUFs ("wrong number of tensors"); comparisons ran on a copy without them.
- Pre-tokenizer `raon` (tokenizer.json's split regex with CJK runs, NFC normalization first, llama.cpp `LLAMA_VOCAB_PRE_TYPE_RAON`).
- MXFP8 routed experts of the HF checkpoint go through `HfFp8Weights` (not run on the real safetensors this round).

- Tiny checkpoints (`tools/mk_tiny_raon1.py`, 6 layers, MLA layers 3 and 6, 8 experts top 2, every mHC parameter, norm and gate drawn away
  from its default; smallest greedy margin 0.034, steering variant `TINY_SEED=1 TINY_STEERING=1` 0.136): 24 greedy ids and prompt logits
  identical to the remote code (transformers 5.24) on CPU, Vulkan and CUDA, HF, the converted f32 GGUF and the HF steering variant;
  llama.cpp b12798 gives the same text from the GGUF. Batched decoding equals single-sequence decoding, rolled-back and snapshotted states
  equal plain decoding (`HubSweepFamilyServingTests`, `RecurrentRollbackTests`, `StepStateSnapshotTests`).
  Every effort of the steering variant (default, none, low, medium, high, xhigh, max) gives the remote code's 24 greedy ids
  (`tools/raon1_effort_reference.py`, `reference_efforts.json`; artifact `models/tiny-random-raon1-mini-steer-reference_efforts-issue-124.json`) on CPU and Vulkan, with the seven efforts decoded together, one after the
  other through one engine (prefix cache on), through a session and from a saved `.slm` (`Raon1EffortTests`).
- KRAFTON/Raon-1-mini-preview-gguf Q4_K_M (chat prompt "Explain in a short paragraph why the sky is blue.", `<think></think>` = thinking off,
  greedy): llama.cpp b12798 (CPU) answers in 87 tokens; Vulkan and CUDA are identical to it for about 70 tokens. The CPU leaves at token 16
  (" and blue" over " and shorter" by 0.012); with `--disable-features int_dot` the CPU takes " and shorter" like the GPU and llama.cpp.
  This is a near tie, not an int-dot defect (#125). Teacher-forced on llama.cpp's ids (`SHARPLIGHT_TRACE_IDS`, `tools/parity/step_logits.py`),
  the int-dot logits sit closer to the f32 path (mean RMS 0.089 over 18 steps; 0.085 over 24 steps of a second prompt) than llama.cpp
  b12798's CPU logits do (0.115 / 0.116). llama.cpp quantizes K-quant activations to q8_K, one scale per 256 values, which is coarser than our
  one scale per 32. At the step that flips, the f32 margin of 0.18 drops to -0.14 under int-dot, while llama.cpp's own drift happens to
  widen it to 0.22. Excluding groups of matmuls (`SHARPLIGHT_CPU_INT_DOT_EXCLUDE`) spreads the shift over the routed experts, RDA, MLA and
  every layer range. No single product dominates, so no layer is excluded.
- KRAFTON/Raon-1-mini-gguf Q4_K_M (84afe5c): without the steering tensors Vulkan matches llama.cpp for about 60 tokens; CUDA and the CPU
  (int_dot off) take another near-tied branch (" shorter, blue wavelengths" for " shorter wavelengths of sunlight"), the same text the
  steered file gives on every provider. Decoding runs at 165–230 tokens/s on the RTX PRO 6000 (Vulkan / CUDA).

**Raon-1 nano** (#123; HF remote code `raon1_nano` / `Raon1NanoForCausalLM`, KRAFTON/Raon-1-nano: 3.1B, 24 layers, hidden 1536, 18 RDA layers
of 16 heads and 6 NoPE MLA layers of 32 heads, a dense SiLU MLP in every layer, per-layer embeddings of 256 per layer, a tied head, and a 55M MTP
block in `mtp/`; KRAFTON/Raon-1-nano-gguf, arch `raon1nano`, which only KRAFTON's llama.cpp fork knows, branch `raon-1-nano`). The mini's RDA,
NoPE MLA and Raon_mHC carry over; new on the canonical `latent_decoder`:
- Per-layer embeddings (`per_layer.size`; the tensor names of Gemma 3n's PLE): `p = (RMSNorm_P(W_mp e) + sqrt(P)·T[token]) / sqrt(2)` from the
  unscaled embedding, and after each layer's MLP site every stream gets `RMSNorm(W_proj (gelu_tanh(W_gate Σ_s X_s) ⊙ p_l))`. The canonical gate
  reads the stream sum (the fork's form); the HF importer divides `per_layer_input_gate.gate` by the stream count (the reference's mean).
  The embeddings graph is not built for such models (the table needs token ids).
- The MTP block as the draft head (`MtpDraftHead.Build`): `eh_proj([enorm(e_{i+1}); hnorm(h_i)])` copied to fresh streams, one hyper-connected
  MLA layer without a per-layer input, the stream mean, `shared_head.norm` and the tied head; chained drafts read the head's normed output.
  Draft heads were off for hyper-connected latent decoders; chart-mixed (Raon_mHC) ones now get one. HF: `mtp/model.safetensors` is read as an
  extra shard when `mtp/mtp_config.json` is present (`HuggingFaceImportOptions.IncludeMtp`).
- The fork's folded GGUF layout (`LatentDecoderGgufMapping.Raon1Nano`): `attn_qkv` = q | k | v | output-gate rows (`linear_attention.qkvg.weight`),
  one q | k | v `ssm_conv1d`, `ssm_f_a` = [f_a | b | b + rda] rows (`linear_attention.decay_beta_write.weight`: the write logits are absolute),
  exp(A_log) folded into `ssm_f_b` / `ssm_dt` (so `linear_attention.a` = −1 is synthesized), `ffn_up` = gate | up rows (`mlp.gate_up.weight`),
  the mHC alphas folded into `hc_*_fn`, the post factor 2 into `attn_output` / `ffn_down` (magnitude 1), and η into `hc_*_chart`
  ([γ(Q⊗Q) | −1/(γB) | (1−γ)I + γB], γ = σ(η); the canonical `scale` becomes [1, 1, 1, η] from the middle block). Per-layer
  `attention.head_count` arrays: the MLA layers' count is the attention's, the RDA layers' the delta attention's.
- Tiny checkpoints (`TINY_VARIANT=nano tools/mk_tiny_raon1.py`: 6 layers, MLA layers 3 and 6 with 8 heads, 4 RDA heads, PLE dim 8, plus a random
  MTP block in `mtp/`; smallest greedy margin 0.044): 24 greedy ids and prompt logits identical to the remote code (transformers 5.24) on CPU,
  Vulkan and CUDA, HF and the fork's f32 GGUF (whose own llama-simple gives the same text); batched, rolled-back and snapshotted decoding equal
  plain decoding; the MTP head proposes the drafts of KRAFTON's `Raon1NanoMTP` (`tools/raon1_nano_mtp_reference.py`) and speculative greedy output
  equals plain decoding (`SpeculativeDecodingTests.Raon1Nano*`).
- The real model (`LlamaCppAdditionsFamilyCases`, `SHARPLIGHT_TEST_LARGE=1`, RTX 4090): the BF16 checkpoint's greedy chat answer (thinking on,
  "Explain in a short paragraph why the sky is blue.", 34 tokens to `<|im_end|>`) and its prompt logits equal the remote code in float32 on
  Vulkan and CUDA, the F16 GGUF gives the same 34 tokens; the Q8_0 GGUF equals the fork's llama-simple (CPU) on the thinking-off prompt up to its
  near-tie at token 13 (0.015, " and" over " but"; Sharplight takes " but"). The thinking answer has a near-tie at token 12 too (0.051 in BF16), which
  llama.cpp's 8-bit activations take the other way on Q8_0. MTP drafts of the BF16, F16 and Q8_0 files equal `Raon1NanoMTP`'s on three chat
  prompts. Speculative decoding (Q8_0, Vulkan, 200 tokens, thinking off) keeps the output; it accepts 46 % of single drafts (KRAFTON trained the
  block before the target's RL stage) and does not beat plain decoding on the RTX 4090 at this size (224 vs 233 tokens/s at k = 1).

**Inkling-2-Small** (`inkling2`, thinkingmachines/Inkling-2-Small, #85; transformers 5.24 `Inkling2ForConditionalGeneration`): 48 layers
(hidden 4608, 48 query and 8 key/value heads of 128, a full-attention layer every sixth), 384 experts of 2304 (top 8), the Inkling 2 Mini
blocks of section 25 without the loop. The HF side is `Inkling2HfMapping` with the model types `inkling2` / `inkling2_text` (the adapter runs
one pass when the config has no `loop_config`); the GGUF side is the new `Inkling2GgufMapping` for both `inkling2` and `inkling2_loop` (the
loop's message queries arrive per layer as `loop_msg_query` [4, H], which `BlockResidualDecoderAdapter` now also reads as
`layers.i.message_queries.weight`; the tap projections `attn_{k,v}_conv_proj` are stored like the checkpoint's and get the same reorder). The
"per-expert output scales" are the unsloth GGUFs' `ffn_{gate_up,down}_exps.scale` [E] next to the release's NVFP4 experts kept as NVFP4; they
become `NVFP4_GS` weights (`GgufNvfp4Scales`), so `MoeBlock` needed nothing new. The unsloth/Inkling-2-Small-GGUF files come from unsloth's
own converter: the same tensors as llama.cpp HEAD's, but other hyper-parameter names (`d_rel`, `qk_clip_threshold`, `rel_clip_threshold`,
`mlp_gate_softcap`, `mlp_up_softcap`, `log_scaling_n_floor`, `unpadded_vocab_size`, `shortconv_kernel`), which HEAD does not read and the
mapping takes as fallbacks; their `log_scaling_n_floor` is 128000 where the release's config.json says 8192 (Sharplight follows the file;
the two only differ past position 8192). Every layout-sensitive tensor of the Q8_0 file (tap projections, flipped static kernels, the
transposed relative bias, the de-interleaved gate/up rows, NVFP4 codes times `.scale`) was checked against the release's tensors.

- Tiny checkpoint (`tests/Sharplight.Families.Tests/tools/mk_tiny_inkling2.py <dir> 3 small`: the tiny Mini's 8 layers without the loop,
  seed 3, smallest greedy margin 0.054): 24 greedy ids identical to transformers 5.24.1 and to llama.cpp HEAD a07831a on the converted f32
  GGUF (`tools/convert_tiny_gguf.py`, `tools/llamacpp_greedy.c`; prompt logits within 0.005), on CPU, Vulkan and CUDA, HF and GGUF; batched
  decoding equals single-sequence decoding (`InklingFamilyServingTests`). The tiny Mini's GGUF (`inkling2_loop`) gives transformers' 24 ids
  too; llama.cpp HEAD's `inkling2_loop` itself does not on that checkpoint (other ids from step 5, prompt logits 2.7 off, with f16 or f32
  KV caches), while its `inkling2` agrees, so the difference is in its loop path; not investigated further.
- thinkingmachines/Inkling-2-Small (885d78b, 390 GB) cut to 12 layers, layers 0-5 (NVFP4 experts) and 42-47 (MXFP8 experts) renumbered as two
  attention-residual blocks, and 16 of 384 experts (`tools/truncate-hf-remote.py` with the new `--select-layers` / `--layer-index`; command in
  `LogprobReferenceTests`): top-5 next-token log-probabilities within 0.003 of transformers' float32 reference (`tools/inkling2-reference.py`:
  the experts dequantized by transformers' own Inkling2LoopDequantizeExperts) on CPU, Vulkan and CUDA (CUDA without the native FP4 / FP8
  activation paths, as for Mini).
- unsloth/Inkling-2-Small-GGUF Q8_0 (42593c6; NVFP4 experts with per-expert `.scale` in layers 0-39, Q8_0 elsewhere) cut the same way
  (`tools/truncate-gguf-remote.py` with the new `--select-layers` / `--experts`): against transformers in float32 on exactly the file's weights
  (`tools/inkling2-gguf-to-hf.py`) within 0.003 on Vulkan, 0.015 on CUDA and 0.076 on the CPU (8-bit activations of the Q8_0 matmuls). The
  file's quantization moves it about 0.2 from the safetensors case; llama.cpp HEAD on a copy with its key names (`tools/inkling2-gguf-rekey.py`)
  is another 0.3 off on one of the five tokens.
- Not run: the whole model (390 GB safetensors, 170-530 GB GGUFs).

**Inkling 2 vision tower** (`inkling2v`, #129; transformers 5.24 `Inkling2VisionModel`, llama.cpp `tools/mtmd/models/inkling2v.cpp`): a 23-layer ViT
(hidden 1024, 16 heads, patch 20) with a class row (`class_embedding` + `cls_position_embedding`) in front of the patches, the learned 32×32
position grid resampled half-pixel bilinearly to each image, a LayerNorm over every trunk input row (`ln_pre`, canonical `vision.pre_norm`),
pre-norm blocks with layer scales and exact GELU, transformers' `rotate_pairwise` axial rope (canonical `rope.layout` `pairwise`: adjacent pairs,
columns on the first half, rows on the second; the class row at the origin, patches 1-based), the class row dropped, then the 2×2 merge and the
bias-free MLP to the text width 4608. Images are not resized, only padded on the right and bottom to whole 40-pixel merge units with the pixel
value −1 (canonical `resize.mode` `pad`, `resize.pad_value`); llama.cpp resizes images above 4096 tokens (here: above the encoder's token limit).
The class row runs through the trunk-order inputs of the tiled InternViT (`VisionParameters.ClassRowPerView` for an untiled tower without output
layout). GGUF: `ClipGgufMapping` entry `inkling2v`; HF: `Inkling2VisionHfMapping` (release names `model.visual.*` and transformers' module names).
The text adapter `block_residual_decoder` gained the `decode_multimodal` graph (image rows skip the embedding norm, as transformers scatters them
after it and llama.cpp skips it for embedding input) and `Qwen35Multimodal`'s single-axis layout; the chat template writes
`<|content_image|><|unused_200054|><|end_message|>`, the placeholder expanding to the image rows.

- Tiny checkpoint (`mk_tiny_inkling2.py ~/models/hf 2 small-vl`: the tiny Small plus a 2-layer tower, patch 8, grid 4; the placeholder replaces
  token 999): image embeddings within 1.5e-6 of transformers, prompt logits and 16 greedy ids identical on CPU and Vulkan, HF and the converted
  f32 GGUF + mmproj (`TinyQwenVlImageTests`).
- unsloth/Inkling-2-Small-GGUF `mmproj-F16.gguf` / `mmproj-BF16.gguf` on llama.cpp's test image resized to 640×480 and to 630×470 (padded), from
  the PNG on: 8e-6 relative rms from transformers in float32 on the mmproj's own weights through its image processor
  (`tools/inkling2_vision_reference.py`) on the CPU, 1.3-2.1e-3 on Vulkan; libmtmd of llama.cpp HEAD (ed2153e, `tools/mtmd_image_embeddings.c`)
  is 3e-3 (F16) / 1.3e-2 (BF16) from both, its own rounding of the f16 / bf16 matmul activations (`Inkling2VisionTests`). The 12-layer cut of the
  text model gives no meaningful text with an image (llama-mtmd-cli neither), so the chat path is only checked for its layout and that it decodes.

Not done this round: the architectures of the table above other than Domyn Edge, ZAYA1, Hunyuan v4 Flash, Raon-1 mini and Inkling-2-Small (issues listed), the `domyn-small` pre-tokenizer (escaped
whitespace, llama.cpp `LLAMA_VOCAB_PRE_TYPE_DOMYN_SMALL`; no Domyn Small checkpoint was run) and the mmproj projectors of section 7 (#86, #87).


## 27. Time series: Chronos-Bolt and Chronos (2026-11-27, issue #25)

Kind `time-series`, client `ITimeSeriesForecaster` (api-overview.md "Time series"), Studio page "Time series". Models under `~/models/timeseries/<name>`
(Hub downloads of `amazon/<name>`), references in `~/models/timeseries/refs/<name>.json` from `tools/timeseries-reference/reference_chronos.py`
(chronos-forecasting 2.3.2, torch CPU, f32); tests in `tests/Sharplight.TimeSeries.Tests` (skip without the files).

| model | architecture | params | CPU | GPU (Vulkan) | `.slm` |
|---|---|---|---|---|---|
| chronos-bolt-tiny / mini / small / base | `chronos_bolt` | 9M / 21M / 48M / 205M | quantiles within 1e-6 of the forecast range | same | yes |
| chronos-t5-tiny / mini / small / base / large | `chronos` | 8M / 20M / 46M / 200M / 710M | greedy paths identical (within float rounding) | same | yes |

**Chronos-Bolt** (`ChronosBoltModelForForecasting`): the input residual block embeds patches of 16 values plus their observation mask, a register token
row follows, the T5 encoder runs over 129 rows, and one decoder step from the start token cross-attends to it; the output residual block gives
9 quantiles x 64 steps. The graph is built for the full 2048-value context; shorter histories are left-padded with missing values and their
patches masked out of the attention, which is exact (T5's position bias depends only on distances). Longer horizons use the reference's
heuristic (each quantile forecast extends its own context, the 81 forecasts per step are reduced to quantiles again).

**Chronos** (`T5ForConditionalGeneration` with the `MeanScaleUniformBins` tokenizer): the existing `encoder_decoder` graphs with the decoder's
cross-attention cached per context (`encoder.variable_rows` adds the source-span input for contexts shorter than 513 tokens). The host
mean-scales, quantizes into 4093 bins (`torch.bucketize` semantics), samples every path (temperature, top-k 50 by default, the end token
suppressed) and maps tokens back to the bin centers; longer horizons continue from the median path (`torch.median`: the lower middle
sample). Sampled paths are not comparable with torch's RNG, so the parity cases decode greedily; seeded sampling is reproducible.

Missing values: leading ones are dropped, which is exact. Missing values inside the context become padding tokens that the encoder masks like the
reference's `attention_mask` (#93): `encoder.key_bias` gives the encode graph an f32 key-bias input [T] (0 observed, -1e9 missing; the fused Attention op adds
it next to T5's position bias, so masked rows keep their positions), and the host passes the decoder's cross-attention only the encoder rows of observed
values, which is exact. The `gaps` case matches greedily like the others. Chronos graphs stored in `.slm` files before #93 have no key-bias input; their
padding tokens stay visible to the encoder. Chronos-Bolt handles missing values exactly.

Not done: batching several series in one pass, an HTTP forecasting endpoint (TimesFM is section 28, Moirai section 29, Chronos-2 with multivariate
series and covariates section 30).

## 28. Time series: TimesFM 2.0 and 2.5 (2026-11-27, issue #89)

Kind `time-series` like section 27; models under `~/models/timeseries/<name>` (Hub downloads of `google/<name>`), references from
`tools/timeseries-reference/reference_timesfm.py` (transformers 5.24 for 2.0, the timesfm package 3.0.2 for 2.5; torch CPU, f32; the same synthetic cases as
Chronos plus a 300-step horizon and a signed series); tests `TimesFmTests` in `tests/Sharplight.TimeSeries.Tests`.

| model | architecture | params | CPU | GPU (Vulkan, RADV iGPU) | GPU (Vulkan and CUDA, RTX 4090) | `.slm` |
|---|---|---|---|---|---|---|
| timesfm-2.0-500m-pytorch (transformers `TimesFmModelForPrediction`) | `timesfm` | 500M | quantiles and mean within 2e-6 of the forecast range | within 1e-6 | within 1.5e-6 | yes |
| timesfm-2.5-200m-pytorch (timesfm package layout) | `timesfm2_5` | 230M | quantiles and point forecast within 4e-6 | within 5e-6 | within 3.4e-6 | yes |
| timesfm-2.5-200m-transformers (`TimesFm2_5ModelForPrediction`) | `timesfm2_5` | 230M | the package's forecasts of the checkpoint above, same errors | same | same | yes |

The discrete-GPU runs (issue #103, fedora-ws RTX 4090: Vulkan with `SHARPLIGHT_VK_DEVICES=0`, CUDA with `SHARPLIGHT_TEST_PROVIDER=cuda`) used references
regenerated there with the versions above (torch 2.15 CPU, transformers 5.24.1, timesfm 3.0.2); the largest errors are the 2600-value context of TimesFM 2.5 (2.7e-6 quantiles,
3.3e-6 point) and, as on CPU, the constant series' point forecast (6e-5 of its tiny range, inside the 1e-4 bound).

A third graph form, the patch decoder (`TimeSeriesGraphs.PatchDecoderGraph`): TimesFM is a decoder-only transformer over patches of 32 values, so neither
the patch-quantile graph (fixed context, one pass) nor the token form fits. The graph takes the series' patches with symbolic rows (only real patches, aligned
to the series' end), runs causal attention over them and returns the next output patch of the last row (128 steps x the point / mean head and 9 quantiles,
plus TimesFM 2.5's 1024-step continuous quantile head); the host normalizes, de-normalizes and loops. Without padded patches neither the key mask nor the
rotary offset of the references' left padding is needed (both make padded patches invisible, so the forecasts are the same). Longer horizons re-run the whole
sequence with the fed-back forecast instead of TimesFM 2.5's KV cache (causal, so the result is the same; the cost is one full pass per 128 steps).

- **TimesFM 2.0**: the residual-block tokenizer embeds the 32 normalized values and their padding indicators, the frequency embedding (row 0, high
  frequency; `timesfm.frequency`) is added, 50 layers of RMS-normed attention with the learned per-dimension query scale (softplus · 1.44 / √80, no
  position embedding) and a LayerNorm-ed ReLU feed-forward block. Normalization: the mean and deviation of the first patch with at least 3 values scale
  every patch. Longer horizons append the mean forecast and keep the last 2048 values (the timesfm 1.x decoding loop; transformers' forward predicts one
  output patch).
- **TimesFM 2.5**: 20 layers with rotary positions, query / key RMS norms after the rotation, RMS norms before and after attention and the SiLU
  feed-forward block; per-patch running mean and deviation (patch i is scaled by the statistics of patches 0 ... i; the output by the last patch's).
  The host applies the model card's `ForecastConfig` (`normalize_inputs`, `use_continuous_quantile_head`, `force_flip_invariance` (a second decode of the
  negated series), `infer_is_positive`, `fix_quantile_crossing`); the point forecast is the median column, fed back for longer horizons. Context 15360 (the
  16384 limit less the quantile head's 1024 steps); the sequence with fed-back forecasts grows up to 16384 values, then slides.
- Both layouts of 2.5 import as `timesfm2_5`: the package's config says `model_type` `timesfm` (told apart by `quantile_horizon_length`), its fused
  `qkv_proj` stays fused in the graph.

Deviations: missing values are filled as the timesfm package does (leading ones dropped, the others linearly interpolated), also for 2.0, whose transformers
port takes none (the reference fills them the same way). `normalize_inputs` uses the package's statistics of the context zero-padded to the context length
(15360), so forecasts equal the package at `max_context` 15360; the package's result for an exactly constant series rests on float32 rounding (its running
deviation of the constant lands just above the 1e-6 floor, which collapses every level onto the constant), here the deviation is exactly 0 and the levels
keep the model's own spread of about 0.15 % around it (the test bounds that case separately). Not done: TimesFM 1.0 (sinusoidal position embedding, package
checkpoint), the 2.0 frequency as a request option, covariates (`forecast_with_covariates`), batching several series in one pass.

## 29. Time series: Moirai 1.1, 2.0 and Moirai-MoE (2026-11-27, issues #90, #108)

Kind `time-series` like section 27; models under `~/models/timeseries/<name>` (Hub downloads of `Salesforce/<name>`: config.json and model.safetensors),
references from `tools/timeseries-reference/reference_moirai.py` (uni2ts at GitHub main of 2026-11-27, torch 2.15 CPU, f32; the cases of section 28);
tests `MoiraiTests` in `tests/Sharplight.TimeSeries.Tests`. Moirai is not a transformers model: config.json holds the uni2ts module's keyword arguments
without a `model_type`, so the importer recognizes the forms by their keys (`distr_output` + `patch_sizes`: `moirai`, or `moirai_moe` when the
safetensors header holds `encoder.centroid`; `quantile_levels` + `num_predict_token`: `moirai2`). Licence CC BY-NC 4.0 (the catalog entries carry a notice).

| model | architecture | params | CPU | GPU (Vulkan, RADV iGPU) | `.slm` |
|---|---|---|---|---|---|
| moirai-2.0-R-small | `moirai2` | 11M | quantiles within 1.1e-6 of the forecast range | within 9e-7 | yes |
| moirai-1.1-R-small | `moirai` | 14M | mixture parameters within 3e-6 (relative, at least 1); sampled quantiles statistically equal | parameters within 2e-6 | yes |
| moirai-1.1-R-base | `moirai` | 91M | mixture parameters within 2e-5 | not run | not run (same importer path as small) |
| moirai-1.1-R-large | `moirai` | 311M | mixture parameters within 1.2e-5 | not run | not run (same importer path as small) |
| moirai-1.1-R-small, `patch_size="auto"` | `moirai` | | validation losses within 1e-5, the same patch size in all 8 cases (16, 32, 64, 128 chosen), then that size's parameters within 3e-6 | same | |
| moirai-1.1-R-base, `patch_size="auto"` | `moirai` | | validation losses within 2e-6, the same patch size in all 8 cases | not run | |
| moirai-moe-1.0-R-small | `moirai_moe` | 117M (11M active) | mixture parameters of every forecast patch within 4e-6 along a fixed fed path; sampled quantiles statistically equal | parameters within 3e-6 | yes |
| moirai-moe-1.0-R-base | `moirai_moe` | 935M (86M active) | mixture parameters within 8e-6 | not run | not run (same importer path as small) |

Both share uni2ts' encoder: pre-norm layers with RMS norms (eps 1e-5), per-head query / key RMS norms, rotary time positions on the first half of every
head (GPT-J pairs, base 10000), a SiLU-gated feed-forward block and a final RMS norm. The binary variate attention bias is not in the graph: for one
series it adds the same value to every score of a head. Time ids follow uni2ts: leading patches without an observed value share id 0 with the first
observed patch. The host does uni2ts' packed standard scaler (mean and sample deviation of the observed context values, `sqrt(var + 1e-5)`); missing
values are 0 with a false observation flag, which is what uni2ts' imputation leaves for a univariate series (its `CausalMeanImputation` zero-fills
2-D input), and the left padding to whole patches is 0 too (both scaled to −loc / scale).

- **Moirai 2.0** (`TimeSeriesGraphs.QuantileDecoderGraph`, the quantile-decoder form): residual-block input projection of the 16 scaled values and their
  observation mask, attention causal in time (spans: a row sees the rows whose time id is at most its own), and a residual-block head whose rows predict
  the next 4 patches at 9 levels (64 steps per pass). Longer horizons follow `Moirai2Forecast`: every level's forecast extends its own sequence (each
  re-scaled with statistics that include the fed-back values), the 9 sequences run packed in one pass, and the levels of all 81 forecasts per step give
  the next block. The point forecast is the median. Context 1680 (the uni2ts notebook's).
- **Moirai 1.1** (`TimeSeriesGraphs.MaskedEncoderGraph(p)`, the masked-encoder form, one graph per patch size 8 ... 128): the linear input projection
  of patch size p, the learned mask embedding on the horizon's patches, bidirectional attention over context and horizon, and the distribution head of
  p on the horizon rows. The importer splits the multi-size layers per patch size and fuses the 12 parameter heads into one matrix per size, keeping
  the module's mixture-logit layout (component c at step t is row c · 128 + t of a head masked from 4 · p on, so for p < 128 three of the four
  logits are trained biases). The host applies the domain maps and samples the mixture (Student-t, normal with scale 1e-3, negative binomial as a
  gamma-Poisson draw, log-normal), 100 paths by default (`SampleCount`), seeded with `Seed`; quantiles are the samples' empirical quantiles, the mean
  their mean. Patch size 32 by default (the notebook's), any of the five per request (`TimeSeriesForecastOptions.PatchSize`); context 1000, the whole
  horizon (up to `maxHorizon`, 2048) in one pass, `PredictionLength` 64 is only the default horizon.
  `PatchSize = TimeSeriesForecastOptions.AutoPatchSize` (0; HTTP `"patch_size": "auto"`) is uni2ts' `patch_size="auto"`: every patch size forecasts
  the last `horizon` steps of the history's last 1000 + horizon steps from the steps before them (one extra pass per size), the host scores the
  held-out observed values with the mixture's mean negative log density (`MixtureDistribution.LogProb`: torch's Student-t, normal, log-normal and uni2ts'
  negative-binomial densities, a component outside its support contributing nothing, the affine scaler's log-Jacobian; `SampleNLLLoss`), and the
  size with the lowest loss (the first of equal ones) forecasts. Horizon patches that are pure padding (a history shorter than the horizon) are left
  out, as uni2ts keeps them apart as another sample.
- **Moirai-MoE** (`TimeSeriesGraphs.MixtureDecoderGraph`, the mixture-decoder form, `MixtureDecoderForecasterClient`): decoder-only at patch size 16.
  The input is `feat_proj(silu(in_proj(x))) + res_proj(x)` of the scaled patch (no mask embedding), attention is causal in time through the spans
  (leading patches without observations share time id 0 and see each other), and every layer's feed-forward block is a mixture of 32 SiLU-gated
  experts routed by `torch.cdist` to the layer's centroids (`encoder.centroid`, cast to f32): the 2 experts at the largest Euclidean distance, mixed
  by the softmax of the two distances (uni2ts' `MoEFeedForward`; the graph computes sqrt(max(|x|² + |c|² − 2 x·c, 0)) as cdist's matrix-product form
  does, then `TopK` and `MoeBlock` with the given route). The last context row's mixture (the Moirai 1.x head of size 16) is the next patch:
  `MoiraiMoEForecast` samples it per path, writes the draw into the path's context as observed values (so the next pass re-scales with them) and
  predicts the next patch, so every path runs its own pass per forecast patch; up to 100 paths run packed in one pass (`MaxPathsPerPass`, one causal
  block each), the first patch comes from one shared pass. Context 1000 (as Moirai 1.1), up to 2048 steps, 100 paths by default. Parity: per
  forecast patch the scaler and the 16 steps' mixture parameters after the context plus a fixed fed path (the reference's Student-t locations), and
  the sampled forecast in probability space (8000 seeded paths against 4000 torch paths, every reference quantile at level l between the forecast's
  quantiles at l ± 0.04).

Verification of the sampling model: the mixture parameters of every step are compared with uni2ts' distribution object; the sampled forecast (20000
seeded paths) is compared in probability space with the quantiles of 20000 torch samples: every reference quantile at level l lies between the
forecast's quantiles at l ± 0.025 (about five standard errors), which holds for all 6 748 checks of the eight cases (torch's RNG is not reproduced, and
level-space bounds fail in heavy tails, where torch's own seeds differ by up to a quarter of the forecast range on the constant series). Not done:
batching several independent series in one pass, a KV
cache for Moirai-MoE's patch-by-patch decoding (every pass re-scales the path, so the reference re-runs the whole sequence too).

### 29.1 Multivariate series and covariates (2026-11-28, issue #112)

Moirai 1.1 and 2.0 implement `ForecastAsync(TimeSeriesForecastRequest)` natively (`SupportsCovariates` true), as uni2ts packs `target_dim` > 1,
`feat_dynamic_real` and `past_feat_dynamic_real`. Every series is a variate (`MoiraiVariates`): the targets, then the covariates with a known future (uni2ts'
`feat_dynamic_real`), then the past-only ones (`past_feat_dynamic_real`), up to 128 per request. All take the last context-length steps, left-padded to
whole patches, and share the time ids, which follow the patches where any target is observed (uni2ts reduces the observation mask over the targets; the
covariates do not count). Each variate has its own standard scaler (`PackedStdScaler` groups by sample and variate) over its observed values outside the
prediction rows: a known-future covariate's horizon values are not prediction rows, so they enter its scaler. A request with one target and no covariates
takes the univariate path unchanged.

The variate attention bias (`encoder.layers.{i}.self_attn.var_attn_bias.emb.weight` [2, heads]: row 1 for keys of the same variate, row 0 for others)
is exact: graphs rebuilt with the adapter dimension `variateColumns` = C (`TimeSeriesGraphs.VariateColumnsDimension`, C = the variate count rounded up to
a multiple of 8, through `TaskModel.DefinitionFor`, so `.slm` packages work too) take an f32 input `variates` [rows, C] with the one-hot variate id of every
row. After the rotary embedding the keys get the C one-hot columns and the queries per head `(w0 + onehot · (w1 − w0)) · √d`, so the score scale
1 / √d turns their product into exactly the pair's bias. Univariate graphs are unchanged (the bias is a per-head constant there). The multivariate graphs
compile on first use per C (and patch size), with the row bound the request needs (doubled when a larger one comes).

- **Moirai 1.1**: one pass; rows in uni2ts' order (targets' context patches, targets' horizon patches with the mask embedding, the known-future
  covariates' context and horizon patches with their values, the past-only covariates' context patches), attention over all rows. Every target is
  sampled from its own mixtures (one seeded generator for all targets).
- **Moirai 2.0**: rows ordered by time id (per patch the rows of all variates), so uni2ts' mask, causal in time across variates, is a span per row; a
  known-future covariate's horizon rows join a pass once the fed rows reach their time (the first pass reads the last context row of every target, which
  sees none of them). Longer horizons feed every target its level's forecast in one sequence per level and pool the levels × levels forecasts per target,
  as the univariate path does.

Reference: `reference_moirai.py --multivariate <model>` (refs/<model>-multivariate.json, the format of section 30) feeds uni2ts' forward directly (whole
history as the context, missing values 0 with a false flag in every series): Moirai2Forecast.predict imputes with CausalMeanImputation and slices
`feat_dynamic_real` to the context length, which does not fit covariates with a future. uni2ts' Moirai2Forecast.forward breaks on several targets once the
horizon needs a second pass (the first fed block is rearranged with `predict_token = num_predict_token` though the rows of all targets are predicted
together, an einops shape error); the script patches that one argument to the assigned row count, as the later blocks already use. Seven cases: two and
three targets, two targets with leading and inner gaps, two targets over 150 steps (three passes on 2.0), one target with a past-only and two known-future
covariates (one with gaps), one target with a covariate over 200 steps, two targets with a known-future covariate. Moirai 2.0 matches every quantile within
1.3e-6 of the forecast's range (CPU and GPU, `Moirai2_multivariate_forecasts_match_the_reference`); Moirai 1.1 (patch size 32) every scaler and mixture
parameter within 6e-6 (`Moirai1_multivariate_distributions_match_the_reference`), and the sampled quantiles pass the probability-space check of 20000
samples (`Moirai1_multivariate_sampled_quantiles_match_the_reference_statistically`).

### 29.2 Moirai-MoE multivariate, automatic patch size for multivariate requests (2026-11-28, issue #218)

- **Moirai-MoE** implements `ForecastAsync(TimeSeriesForecastRequest)` too (uni2ts' `MoiraiMoEForecast` with `target_dim`, `feat_dynamic_real`,
  `past_feat_dynamic_real`): `MoiraiGraph.BuildMixtureDecoder` takes the variate columns like the other forms, and the rows of a path are ordered by
  time id as for Moirai 2.0 (per context patch the rows of all variates, per fed patch the rows of the targets and the known-future covariates). The
  last row of every target gives its next patch; every path draws all targets' next patches from one pass and feeds them back together (re-scaling
  each target with its drawn values), so a pass per forecast patch serves every target. The first patch comes from one shared pass; later passes pack
  as many paths as fit the univariate graph's row bound (at most 100), the multivariate graph compiles once per variate column count for that bound.
- **Moirai 1.1, `AutoPatchSize` on multivariate requests**: `MoiraiForecast._val_loss` with several targets and covariates. The request's last
  `horizon` steps are held out: every series' history before them is the context (its last 1000 steps), a known-future covariate's held-out steps are
  its horizon values (they enter its scaler, as `feat_dynamic_real[context_length:]` does in uni2ts), past-only covariates keep the context only.
  `SampleNLLLoss` divides every element's loss by the observed prediction elements of its (sample, variate) and sums, so the loss is the sum over
  targets of each target's mean negative log density (a target without observed held-out values adds 0). The size with the lowest loss (the first of
  equal ones) forecasts the whole request. A history not longer than the horizon leaves no validation context and is refused (`ArgumentException`;
  pass a patch size).

References: `reference_moirai.py --multivariate moirai-moe-1.0-R-{small,base}` (the seven cases of 29.1; per forecast patch and target the scaler and
mixture parameters after a fixed fed path, every target fed its Student-t locations; plus 4000 seeded `forward()` paths for small) and
`reference_moirai.py --auto --multivariate moirai-1.1-R-small` (refs/<model>-auto-multivariate.json: per case the validation loss of every patch size
computed with `context_length` = history − horizon, so the whole history is the validation window without gluonts padding, the chosen size and that
size's distribution on the whole history; the case whose history equals its horizon is skipped). Results: Moirai-MoE small every scaler and mixture
parameter within 4e-6 on the CPU and the GPU (`MoiraiMoe_multivariate_step_distributions_match_the_reference`), base within 9.3e-6 (CPU), the sampled
quantiles pass the probability-space check of the univariate MoE (8000 seeded paths against 4000 torch paths, all reference quantiles of the seven cases inside the l ± 0.04 bracket; `MoiraiMoe_multivariate_sampled_quantiles_match_the_reference_statistically`);
Moirai 1.1 small validation losses within 1.2e-6, the same patch size in all six cases (8, 64 and 128 chosen), then that size's parameters as in 29.1
(`Moirai1_multivariate_auto_patch_size_matches_the_reference`, CPU and GPU).

## 30. Time series: Chronos-2, multivariate series and covariates (2026-11-27, issue #91)

Kind `time-series` like section 27; `amazon/chronos-2` under `~/models/timeseries/chronos-2` (config.json + model.safetensors), references from
`tools/timeseries-reference/reference_chronos2.py` (chronos-forecasting 2.3.2, torch 2.15 CPU, transformers 5.24, f32; `Chronos2Pipeline.predict_quantiles`);
tests `Chronos2Tests` in `tests/Sharplight.TimeSeries.Tests`. The config is a T5-style config (`model_type` `t5`) with a `chronos_config`; the
`architectures` class `Chronos2Model` maps it to `chronos2` (`Chronos2HfMapping`). Licence Apache 2.0.

| model | architecture | params | CPU | GPU (Vulkan, RADV iGPU) | `.slm` |
|---|---|---|---|---|---|
| chronos-2 | `chronos2` | 120M | quantiles within 7.8e-6 of the forecast range (10 cases) | within 2e-6 | yes |

The cases: the univariate ones of section 27 (missing values with whole empty patches, a 21-value series, a constant, an 8500-value context beyond the
8192 limit, a 1100-step horizon that unrolls, interpolated levels 0.025 / 0.975 outside the native range), two related targets forecast jointly, a target
with a past-only covariate and two known-future covariates (one with gaps), and a known-future covariate over a 1050-step horizon (the unroll replaces the
covariate's fed-back forecast with its known values).

API: `ITimeSeriesForecaster.ForecastAsync(TimeSeriesForecastRequest, options)` takes several targets (aligned, equal length) and covariates
(`TimeSeriesCovariate`: a history and, for known-future covariates, the values over the horizon); all series of one request are one group. Models with
`SupportsCovariates` (Chronos-2, Moirai 1.1 / 2.0 since #112, section 29.1, Moirai-MoE since #218, 29.2) forecast the group jointly; the others get a default implementation that forecasts every target on its own and rejects
covariates (`NotSupportedException`). Without a horizon option, the known futures' length is the horizon. Categorical covariates (the pipeline's ordinal /
target encoding of string columns) are not supported; encode them as numbers.

Graph (`TimeSeriesGraphs.GroupEncoderGraph`, the group-encoder form): every series is one sequence of its context patches (16 values; per row the time
encoding (step − context end) / 8192, the standardized-then-arcsinh values and the observation mask), a register token row and the horizon patches (time
encoding from 0, the covariate's known future values or zeros, their mask). The input residual block embeds the rows; each of the 12 layers runs
time attention (within a sequence, rotary positions over the whole 64-dim head, NeoX pairs, unscaled scores, keys of empty patches masked), group
attention (across the series of a group at each row position, no positions) and a ReLU feed-forward block, all pre-RMS-norm; the output residual block
turns every horizon row into 21 levels × 16 steps. Both attentions are packed-span `Attention` ops over all rows of a pass: the time attention in the
series-major row order, the group attention in the group order (`group_order` / `group_inverse` gathers); the key mask rides in an extra query / key
column (query 1, key the 0 / −1e9 bias, padded to 8 columns), which adds it to the scores exactly. The client compiles for one series at the longest
context and horizon and recompiles with doubled row bounds for larger groups.

Host (`GroupEncoderForecasterClient`, as `Chronos2Pipeline`): instance normalization per series (mean and population deviation of the observed context
values, 1e-5 for a constant) and arcsinh; one pass predicts up to 64 patches (1024 steps). Longer horizons unroll: every series' context (targets and
covariates) is extended by its forecast at each of the levels 0.1 … 0.9 (interpolated as `interpolate_quantiles`), one group per level, the groups run
packed in one pass, and the next block is the weighted quantiles (`weighted_quantile`, trapezoid probability mass per level) of all 9 × 21 forecasts per
step. Requested levels outside the native ones are interpolated as `interpolate_quantiles` (flat beyond 0.01 / 0.99); the point forecast is the median.

Not done: categorical covariates, the pipeline's cross-learning mode (several requests as one group) and batching several requests in one pass (section 31 batches
Chronos-Bolt only),
TimesFM's covariates (Moirai's multivariate path is section 29.1).

## 31. Time series: forecasting endpoint and batched Chronos-Bolt (2026-11-27, issue #92)

HTTP: `POST /v1/timeseries/forecast` in Sharplight.AspNetCore (`TimeSeriesApi`, api-overview.md "Time series" has the request and response), mapped by
`MapSharplightServer` when forecasters are registered (`AddSharplightTimeSeriesForecaster`) or the server serves the host's task models; `sharplight serve`
serves them whenever a `task=` model is hosted (or `--on-demand`). The enterprise server does not map it (its endpoints serve chat, embedding and rerank only).

Batching: `ITimeSeriesForecaster.ForecastBatchAsync(histories, options)` forecasts independent series of any lengths. Chronos-Bolt's `forecast` graph now has a
symbolic series axis `S` on its inputs (`patches` [S, patches, 2p], `patch_mask` [S, patches]) and output ([S, levels, 64]): the encoder attention runs as
[S, heads, rows, rows] batched products with the T5 position bias [heads, rows, rows] plus each series' key mask [S, 1, 1, rows]; the register and decoder-start
rows broadcast over S. The client compiles for 9 series (the per-level context copies of one long-horizon series), grows the bound in powers of two up to 64
contexts per pass and splits larger batches; a long horizon batches all series' copies. `.slm` packages converted before #92 keep the rank-2 graph and run
one context per pass (detected from the input rank). Tests: the reference cases batched vs one by one (within 1e-5 of the range) and vs the reference;
70 affine copies of a series (more than one pass) give the affine forecasts; the endpoint over fakes and over chronos-bolt-tiny hosted like `sharplight serve`.

Discrete NVIDIA GPU (#118, RTX 4090, Vulkan and CUDA via `SHARPLIGHT_TEST_PROVIDER=cuda`): `ChronosBoltTests` (all four sizes against the reference,
`A_batch_matches_the_reference_and_the_series_one_by_one(gpu: True)`) and `VulkanInterleavingTests` pass on both providers; the GPU lowering of the
4-D batched attention needed no fix. Speed (`Batch_speed`, explicit; 64 series = the reference histories in turn, horizon 64, best of 3; the CPU column
is the Ryzen 9 7950X of the same machine, from the Vulkan run):

| model | CPU one by one → batch | Vulkan one by one → batch | CUDA one by one → batch |
|---|---|---|---|
| chronos-bolt-tiny  | 223 → 156 ms (1.4x)   | 46 → 5 ms (8.4x)   | 40 → 5 ms (7.5x)   |
| chronos-bolt-small | 1227 → 1075 ms (1.1x) | 80 → 20 ms (4.0x)  | 101 → 19 ms (5.3x) |
| chronos-bolt-base  | 4820 → 3130 ms (1.5x) | 215 → 74 ms (2.9x) | 199 → 69 ms (2.9x) |

Batch bound growth (a fresh client compiled for 9 series, then 16, 32 and 64 series, each first call recompiling): the first call costs
0.16-0.25 s (tiny) / 0.5-1.0 s (small, base) on Vulkan and 0.05-0.1 s / 0.2-0.6 s on CUDA, against 2-111 ms for the same call again; so a server sees
at most three such compiles per model (9 → 16 → 32 → 64). On the CPU the recompile adds 20-350 ms.

Not done (follow-ups): batching for TimesFM / Moirai / Chronos-2, the endpoint in the enterprise server. Batched Chronos (T5 token) sample paths: section 32.

## 32. Time series: batched Chronos (T5 token) sample paths (2026-11-27, issue #116)

`TokenForecasterClient` used to decode one sample path at a time (20 paths × 64 steps = 1280 decoder passes per forecast block). It now compiles the stored
`decode` graph rewritten by `TokenPathBatching` (so `.slm` packages of any age get it): the self-attention KV caches take the multi-sequence slot form
(`CacheWrite` with the `SequenceRows` table, `CachedAttention` with the rows and `SequenceRuns` tables, attribute `slots`), while the cross-attention states,
which `MultiSequence` cannot rewrite (a plain `Attention` reads them), stay shared and grow to N contexts × `encoder.rows`. One pass draws the next token of
up to 64 paths (lanes, one KV slot each), of up to 8 series of a `ForecastBatchAsync` call: the first pass of a group writes the encoder rows of its series
back to back, and each lane's `source_spans` row selects its own series' rows. Lanes and contexts are sized so that each adds at most 256 MiB of state
(1 GiB on a discrete GPU since #122; at least the default sample count of lanes), capped at 256 lanes (64 before #122) and 8 contexts: chronos-t5-small gets
256 lanes and 8 contexts everywhere, chronos-t5-base / -large 256 / 168 lanes and 8 contexts on a discrete GPU (112 / 42 lanes and 7 / 2 contexts on the CPU).

Seeded sampling: every series draws from `new Random(seed)` as a single `ForecastAsync` does, hands each path of a 64-step block its own generator
(`new Random(series.Next())`, in path order), and the path draws only from that, in parallel with the other lanes. A seed therefore gives the same paths
however the lanes are grouped into passes (lane cap, other series in the batch), up to float differences in the batched logits (none seen on the CPU),
but not the draws of the one-path client before #116.

Tests (`ChronosTests`): the greedy parity cases now run through the batched decoder (one lane); every reference case batched with the others
(`ForecastBatchAsync`, 3 greedy paths each) matches the reference (CPU, GPU); 256 batched paths against 256 drawn one path per pass (other seeds): the
largest two-sample Kolmogorov-Smirnov statistic over 12 steps is 0.094 (critical value at 1e-4: 0.2; the same statistic separates temperature 0.15 at 0.28);
a seed gives 100 % equal paths in 1-, 7- and 64-lane passes and inside a two-series batch (a 70-step horizon, so two blocks).

Speed (`Batched_sampling_speed`, explicit; chronos-t5-small, default 20 paths × 64 steps, best of 3, Ryzen 9 9950X CPU): one path per pass 2449 ms,
batched 239 ms (10.3x). 8 series: 1849 ms one forecast after another, 1384 ms in one `ForecastBatchAsync` call (1.3x; at 64 lanes per pass the CPU
matmuls are already compute bound; 2.0x with the 256-lane cap of #122, Ryzen 9 7950X under load).

On a discrete NVIDIA GPU (#122, RTX 4090, `SHARPLIGHT_VK_DEVICES=0`, best of 3; all `ChronosTests` parity cases incl. the batched several-series case pass on
Vulkan and with `SHARPLIGHT_TEST_PROVIDER=cuda`). Batched paths, and the 8-series batch before and after the caps of #122:

| model | provider | one path per pass | batched (20 paths) | 8 series one after another | 8 series in one batch, before | after (lanes, contexts) |
|---|---|---|---|---|---|---|
| chronos-t5-small | Vulkan | 811 ms | 68 ms (11.9x) | 487 ms | 331 ms (1.5x) | 192 ms (2.8x; 256, 8) |
| chronos-t5-small | CUDA | 624 ms | 80 ms (7.8x) | 513 ms | 334 ms (1.5x) | 190 ms (2.8x; 256, 8) |
| chronos-t5-base | Vulkan | 1687 ms | 144 ms (11.7x) | 1103 ms | 543 ms (2.0x; 112, 7) | 382 ms (2.9x; 256, 8) |
| chronos-t5-base | CUDA | 1374 ms | 138 ms (9.9x) | 1061 ms | 529 ms (2.0x; 112, 7) | 378 ms (2.9x; 256, 8) |
| chronos-t5-large | Vulkan | 4324 ms | 331 ms (13.1x) | 2603 ms | 1583 ms (1.6x; 42, 2) | 906 ms (2.9x; 168, 8) |
| chronos-t5-large | CUDA | 3533 ms | 325 ms (10.9x) | 2492 ms | 1604 ms (1.6x; 42, 2) | 862 ms (3.0x; 168, 8) |

(base and large "before" columns were measured with the 256-lane cap and the 256 MiB budget, i.e. the budget alone limited them.) Series batching pays on the
GPU, more so once a whole 8-series batch of default forecasts (160 paths) fits one pass per step: at 64 lanes it took three. The wider cap costs a single
20-path forecast nothing (64-69 ms Vulkan at 64, 160 and 256 lanes). The 160 / 256-lane runs of chronos-t5-small: 219 / 194 ms (Vulkan), 214 / 182 ms (CUDA).

## 33. Popularity sweep 2026-11-28 (issue #24)

The Hub's most downloaded and trending models of the three days since section 23, per kind, minus what sections 10 to 25 already cover.
Ranking as in section 23 (`GET /api/models?pipeline_tag=<tag>&sort=trendingScore|downloads|createdAt&limit=60`, queried 2026-11-28, created
since 2026-10-25) for the text, vision-language, speech, vision, image-generation and embedding tags; fine-tunes and re-uploads skipped unless
they are the most downloaded file of the model. Check: `bench/ModelSweep` (header check + real import + tokenizer, as in section 10); output
compared where the fix touched it. Machine: an RTX PRO 4500 Blackwell (32 GB) whose container has no working Vulkan driver, so the GPU runs
are on the CUDA provider; the llama.cpp reference is upstream HEAD 115deee (2026-11-28) built for CUDA here (`-DGGML_CUDA=ON
-DCMAKE_CUDA_ARCHITECTURES=120`), since no b11177 / 8ca5a80 runtime is on the machine and only HEAD has `inkling2`.

### 33.1 Results

| # | Model | Kind | dl30 / likes | Format | Status |
|---|---|---|---|---|---|
| 1 | ggml-org/Inkling-2-Mini-GGUF (873k), ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF (98k) | text | 873k / 121 | GGUF `inkling2_loop`, BF16 / Q8_0 / IQ4_NL / NVFP4; GSQ-RCO IQ2–IQ3 mixes | **fixed + verified** (IQ4_NL): every file passed the header check and then failed loading with "Pre-tokenizer 'inkling2' is not supported". Upstream llama.cpp's converter writes `tokenizer.ggml.pre = inkling2` (o200k split, `ignore_merges`, no BOS, as tokenizer.json). Now: 32 greedy tokens identical to llama.cpp 115deee on CUDA for both raw prompts of `tools/parity/spec.json`, the spec's 7 tokenizer texts identical to `llama-tokenize`, the sweep text identical to transformers. The GSQ-RCO files import, and their `dspark-Inkling-2-Mini-{BF16,Q8_0}` drafters run as the `draft` source of Inkling-2-Mini (#512, CUDA): greedy output with speculation equals the output without, 33.8 % of the drafts accepted with either file (27 / 80, 7 drafts per step, the raw Fibonacci prompt of `DflashDrafter_RealCheckpoint_*`; llama.cpp HEAD bf062c6's `llama-speculative-simple` with the Q8_0 drafter on the same prompt: 33.3 %, 29 / 87, same text). On this prompt the DFlash2 drafter accepts 78.0 % |
| 2 | ai-sage/GigaChat4-37B-A4B (+ `-GGUF` 33k, 708B-A41B) | text | 815 / 108 | HF / GGUF `gigachat4` | **supported** since section 34 (#191): hybrid Gated DeltaNet + MLA with an indexer + 192-expert MoE, GatedNorm sandwich norms; not in upstream llama.cpp |
| 3 | Aleph-Alpha/Kolibri-1.1-GGUF | text | 50k / 37 | GGUF `kolibri1` | **check fixed**: the header check accepted every file and the import then failed on a missing k weight; Kolibri 1.1's `attention.kv_source_map` and `attention.indexer.types` are now rejected from the header with that reason. Support: #192 |
| 4 | taronaeo/Gemma-4-E4B-IT-BE-GGUF | text | 111k / 0 | big-endian GGUF (s390x) | **check fixed**: the probe found no header (ModelSweep overflowed its range loop, Studio read 64 MiB and showed "header could not be read"); big-endian files are now rejected with that reason after the first read (`GgufHeaderProbe.IsBigEndian`, `GgufFile.Open`) |
| 5 | KRAFTON/Raon-1-mini (+ `-gguf` 32k) | text | 2.0k / 208 | HF MXFP8, GGUF `raon1` | imports (supported since section 23 by the Raon-1 work); the GGUF's `dflash-raon-1-mini` is reported as a draft file |
| 6 | tencent/WeMM-Ecom-35B-A3B, migtissera/Tess-4.5-26B-A3B, Akahsizrr/voltron-1.1-mini | text | 2.2k, 108, 483 | `qwen3_5_moe`, `inkling2_loop` NVFP4, `lfm3` | import; tokenizers identical to transformers. Not run |
| 7 | LiquidAI/LFM3-Audio-2B-GGUF | any-to-any | 360k / 50 | GGUF `lfm3` | imports as text (the audio parts are not implemented, as LFM3-Omni in 23.2) |
| 8 | incoai/Inkling-2-Mini-DFlash2 | drafter | 9k / 39 | HF `DFlash2DraftModel` (`qwen3`) | **fixed + verified** (#193): imports as a `dflash` draft model (`DflashHfMapping`), the `draft` source of Inkling-2-Mini (IQ4_NL, CUDA): greedy output with speculation equals the output without, 78.0 % of the drafts accepted |
| 9 | eltokh7/inkling-2-mini-decision | decision | 511 / 111 | `inkling2_loop_text` | rejected: 693 `attn_res.*` tensors unmapped (a text-only Inkling export with another layout); not inspected further |
| 10 | gustavecortal/PhiloLM, internlm/Sage-Interaction | text, omni | 1.5k, 435 | `philolm`, `minicpmo` | rejected: model_type not supported (MiniCPM-o: audio tower from the GGUF done in #171, from its safetensors in #780; vision + text safetensors import #773) |
| 11 | ai-sage/GigaAM-v4, GigaAM-Multilingual-v2 | speech to text | 1.8k / 50 | `gigaam` | GigaAM-v4 **verified** (CPU, Vulkan, CUDA) in section 40 (#195); Multilingual-v2 **verified** (CPU, Vulkan, CUDA) in section 40.1 (#270) |
| 12 | tokenaii/Replica-Harf-EG / -SA | text to speech | 166k, 103k | `omnivoice` fine-tunes without `audio_tokenizer/`, TokenAI custom non-commercial licence | **fixed + verified** (EG; SA loads): the codec folder was missing (the omnivoice package takes the base model's); section 33.3. #194 |
| 13 | Ekam/Libra-TTS, n4ze3m/tiny-voca, Zyphra/ZONOS3-Mini, KittenML/kitten-tts-2 | text to speech | | `libra-tts`, own formats, ONNX | rejected / not checked (as section 23.4) |
| 14 | hindsight-ai/hs-embed-1 | embeddings | 39k / 10 | ModernBERT (mmBERT-small) F32, mean pooling | **verified**, no code change: 8 texts tokenized identically, cosine to sentence-transformers above 0.9999995 on CPU and CUDA (`ReferenceTests.Embeddings`, new fixture); catalog entry `hs-embed-1` (companion of hs-rerank-1) |
| 15 | knowledgator/EdgeCoder-Multilingual-61M, -31M | embeddings | 3.5k / 31 | `deberta-v2` | **verified** (-31M, section 38, #196): last hidden states match transformers on CPU and Vulkan |
| 16 | laion/clap2-large-audioxl-s1B, tencent/OmniEVIE-4B, Nemotron-3.5-Rerank-1B | embeddings | 3.7k, 861, 1.7k | `clap2`, `qwen3_5` + heads, `mistral3` | rejected (`clap2` model_type; the other two as in 23.7) |
| 17 | apple/DepthPro2 (+ -H / -L / -B / -S), llamaindex/OCRia-nano-1, Remtir/AksonOCR-Lite | vision | 0–28k / 1.4k | no safetensors / GGUF in the repositories (Core ML, LiteRT or own formats) | not checked |
| 18 | briaai/RMBG-3.0 | vision (matting) | 623 / 692 | gated | not checked (this token has no access; RMBG-2.0 is verified, section 14) |
| 19 | JustANormalTinkerer/hayai-ocr-v2.7-supernova | vision (OCR) | 5.7k / 13 | `hayai` | rejected: model_type not supported |
| 20 | inclusionAI/Ming-Image-0.2-Design, kandinskylab/Kandinsky-ImageSR-2.0, MiniMax-H3-Image | image generation | 714, 974, 1.1M | `bailingmm_moe_v2_lite`, `KandinskyImageSRPipeline`, `MiniMaxH3ImagePipeline` | rejected (pipelines not supported; MiniMax-H3 as section 23.5) |

### 33.2 Fixes

- **`inkling2` pre-tokenizer** (`PreTokenizerPreset`): the o200k pattern with `ignore_merges` and no default BOS, as upstream llama.cpp maps it
  (`PreTokenizerPresetTests.Inkling2_SplitsAsO200k_IgnoringMerges`).
- **Header check = import for tokenizers** (`GgufSupport.Validate`): a byte-level BPE file (`tokenizer.ggml.model` gpt2) whose
  `tokenizer.ggml.pre` has no preset is rejected with the import's message (`GgufValidationTests.ByteLevelPreTokenizer_IsChecked`).
- **Kolibri 1.1** files are rejected from the header (`Kolibri1GgufMapping.Validate`, `GgufValidationTests.Kolibri11_SharedKvAndIndexer_AreProblems`).
  Superseded by #192: Kolibri 1.1 is supported (section 37) and the rejection is gone (`GgufValidationTests.Kolibri11_SharedKvAndIndexer_AreAccepted`).
- **Big-endian GGUF** files: a clear reason in the importer, the header check, Studio's variant probe (one read instead of 64 MiB;
  `CompatibilityTests.Gguf_BigEndian_IsRejectedWithItsReason`) and ModelSweep, whose growing range loop also overflowed an `int` at 2 GiB.
- **Tools**: `bench/ParitySweep --cuda` runs on the CUDA provider (machines without a working Vulkan driver); `bench/ModelSweep` with
  `SWEEP_IDS=1` prints the token ids for a reference run outside the sweep.

- **Composite models in ModelSweep** (#194): the sweep skipped every nested non-safetensors file, so a TTS model's codec folder (`audio_tokenizer/config.json`)
  was never fetched and even the verified k2-fsa/OmniVoice reported "No adapter for architecture 'omnivoice'"; it now fetches the small files of every folder
  holding a safetensors file and reports `ok omnivoice (speech-synthesis)`.

Catalog: `inkling-2-mini` gained the ggml-org IQ4_NL GGUF variant (17.6 GB, text decoder; the entry stays partial), `hs-embed-1` is new.

### 33.3 OmniVoice fine-tunes without their audio tokenizer (#194)

tokenaii/Replica-Harf-EG (Egyptian Arabic, revision 85ea014) and -SA (Saudi / Najdi Arabic, f7f8ce8) are OmniVoice fine-tunes with k2-fsa/OmniVoice's config
and tokenizer that ship only `model.safetensors`; the omnivoice package then loads eustlb/higgs-audio-v2-tokenizer, whose files are identical to k2-fsa/OmniVoice's
`audio_tokenizer/` (same sha256). Sharplight now:

- takes the tokenizer from the Hugging Face cache when the model folder has none (`OmniVoiceHfMapping.FindCompanions`: k2-fsa/OmniVoice's `audio_tokenizer/`,
  pinned revision c5fdb5c first, then eustlb/higgs-audio-v2-tokenizer; `HF_HUB_CACHE`, `HF_HOME/hub` or `~/.cache/huggingface/hub`);
- otherwise fails with a message naming that folder (`ICompositeModelAdapter.DescribeMissingSources`, which the architecture catalog asks before "No adapter");
- installs k2-fsa/OmniVoice's `audio_tokenizer/` into the model folder from Studio's catalog (entries `replica-harf-eg`, `replica-harf-sa`, companion
  `intoVariantFolder`).

Verification (Replica-Harf-EG, CPU, float32, greedy; `make_omnivoice_reference.py` with `OMNIVOICE_TEXT` = an Egyptian Arabic sentence and `OMNIVOICE_LANGUAGE` =
`egyptian arabic`; `OmniVoiceTests` with `SHARPLIGHT_OMNIVOICE` / `SHARPLIGHT_OMNIVOICE_REF` and the tokenizer found in the cache): prompt ids identical (language
tag `arz`), logits at the first / last of 32 steps 5.8e-7 / 6.2e-7 (cloning from jfk.wav) and 5.8e-7 / 7.2e-7 (designed voice) relative RMS, greedy codes identical
(0 of 1736, 0 of 992), reference codes 0 of 2200 differ, decoded audio 2.8e-6 / 3.6e-6. References: artifact `refs/omnivoice-replica-harf-eg-issue-194.tar.gz`.
(The test helper passed the language name to `BuildPrompt` unresolved; `SynthesizeAsync` always resolved it, so only the test changed.) -SA has the same
config and tokenizer and imports; it was not compared. Licence: TokenAI's custom non-commercial licence (no commercial use, including hosting; the name and
the TokenAI / OmniVoice attribution must be kept), on top of OmniVoice's CC-BY-NC weights and the Boson Higgs Audio 2 Community License of the tokenizer;
shown as the catalog entries' licence notice.

## 34. GigaChat4 (2026-11-28, issue #191)

`ai-sage/GigaChat4-37B-A4B` (HF `gigachat4`, remote code, block-scaled FP8) and its `-GGUF` repository (`general.architecture gigachat4`, written
by ai-sage's own converter; llama.cpp 115deee has no such architecture), and the 708B-A41B sibling (same model type), run on the latent decoder:

- **Layers**: Gated DeltaNet at every layer outside `full_attention_layers` (Qwen3-Next's layout: fused `in_proj_qkvz` / `in_proj_ba`, value heads
  grouped by key head, a scalar decay per value head; output RMS norm gated by sigmoid(z) and scaled by `linear_sigmoid_gate_scale` 2), as the new
  `GatedDeltaNetAttention` mixer next to the per-channel `ChannelDeltaAttention`; DeepSeek MLA at the others with a per-channel sigmoid output gate
  (`gated_attention`), the compressed query and latent scaled by sqrt(hidden / rank) after their norms (`use_mla_scaling_factor`;
  `attention.q_latent_scale` / `attention.latent_scale`, the indexer reads the scaled query latent) and a DSA indexer (top-2048, rope-first neox
  pairs, key RMS norm without bias). Every norm is a `GatedNorm` (RMS norm · 2 · sigmoid(W_down · silu(W_up · n)), rank 16; `GatedRmsNorm`,
  canonical `{norm}.gate_up.weight` / `{norm}.gate_down.weight`, `norm.gate_scale`), with sandwich norms after both sub-layers, SwiGLU clamped at
  10 in every MLP (gate before the SiLU, up symmetric), DeepSeek-V3 sigmoid routing (192 experts, top 8, one shared expert, scale 2.5) and logits
  soft-capped at 30. The NextN layer is the `--speculate-mtp` draft head (#201, below).
- **GGUF**: llama.cpp's qwen3next names for the delta layers (`attn_qkv` = [q | k | v], `attn_gate` = z, `ssm_*`), deepseek2's for MLA (`attn_k_b` /
  `attn_v_b`, `attn_gate` the output gate), `{norm}_gate_up` / `{norm}_gate_down` for the gates, `attention.recurrent_layers` marking the delta
  layers. The files store none of the gating factors or the latent scaling, and the converter folds none of them into the weights (every norm,
  gate, convolution, `ssm_a` and `ssm_dt` tensor of the Q4_K_M file equals the safetensors one; the quantized projections correlate 0.997 with
  scale 1), so the mapping takes GigaChat4's fixed values (2, 2, sqrt(hidden / rank); the same in the 708B config). Pre-tokenizer `gigachat4` is
  the o200k split (`gpt-4o`).
- **Header check** (`bench/ModelSweep`): the four GGUF variants of both sizes (Q4_K_M, Q6_K, Q8_0, BF16), the FP8 releases, `-bf16` and `-base`
  checkpoints all pass the check and import (`latent_decoder`; the base checkpoints have no chat template).
- **Tiny models**: `mk_tiny_remote_code.py gigachat4` (8 layers, full attention at 3 and 7, indexer top-4 so prompts select; the dense
  regime gives another first id and moves the prompt logits by 14) and `mk_tiny_gigachat4_gguf.py` (the same weights in ai-sage's layout): 21
  greedy ids and the prompt logits of the remote code (transformers 5.24, float32) on CPU and Vulkan (llvmpipe); the GGUF case reads the HF
  checkpoint's logits from `tiny-random-gigachat4-f32.reference_logits.json` beside it (`LinearAttentionFamilyCases`). The first checkpoint
  (seed 0, weight std 0.15) failed the logit check on Vulkan and CUDA on the RTX 4090 (3.24 of 16.4) because of the checkpoint itself:
  the layer-3 indexer's top-4 at prompt row 19 had a 0.001 near-tie. Rounding every Linear's weight and input to f16 in transformers
  (`tools/f16_robustness.py`) moves the logits by 3.20 and flips that selection and later expert routings. llvmpipe has no tensor-core
  GEMMs, computes in f32 and passed. Seed 24 with weight std 0.08, picked from a search over 32 seeds × 2 stds, has no top-k ties. The
  same rounding moves its logits by 0.06 (0.35 %) and keeps all 24 ids.
- **Real weights**: the Q4_K_M cut to blocks 0-3 and 7 with 16 experts (`truncate-gguf-remote.py ... --select-layers 0-3,7 --experts 16`,
  artifact `models/gigachat4-q4km-cut-issue-191.tar.gz`) against transformers in float32 on exactly the cut's weights (`tools/gigachat4-gguf-to-hf.py`):
  prompt logits within 1.3e-3 (rms 2.8e-4) and 24 of 24 greedy ids with f32 activations; with the default CPU int-dot path (8-bit activations,
  29 prompt rows) the logits are within 0.2 (rms 0.04, correlation 0.9997) and the ids agree for 8 tokens until a 0.05 margin. The full Q4_K_M
  (mapped, `--cpu --gpu-mem 60` on a host with 8 GB free) answers "What is the capital of France?" correctly in its thinking at 0.8 tok/s.
- **CUDA** (#200, RTX PRO 4500 Blackwell): the tiny HF and GGUF cases give the 21 ids and pass the prompt-logit check; the cut gives all 24 ids
  of transformers (the case now compares 24, with the int-dot matvec off as in every family case; with it on, CUDA leaves them at the 9th
  token like the CPU int-dot path) and its prompt logits are within 0.022 of transformers (largest logit 10.7; 0.053 with int-dot; the
  artifact now holds `GigaChat4-37B-A4B-Q4_K_M-L0-3,7-E16.reference_logits.json` so the case checks them). The full Q4_K_M fits the 32 GB
  GPU and answers "What is the capital of France? Answer in one sentence." with "The capital of France is Paris." after its thinking, at
  147 tok/s decode. `RecurrentRollbackTests` (both tiny models) and `HubSweepFamilyServingTests` (the f32 GGUF) pass on CPU and CUDA
  (`SHARPLIGHT_TEST_PROVIDER=cuda`, now honoured by both suites). The HF checkpoint's bf16 weights take f16 tensor-core GEMMs for batched
  rows and the matvec for single rows, which moves one random prompt's 23rd greedy id; it passes with `matrix_f16` disabled, so the HF
  checkpoint stays out of the serving test. So the `GatedRmsNorm` and grouped-head (`Tile`) paths agree with transformers on CUDA.
- **NVIDIA Vulkan** (#219, RTX PRO 6000 Blackwell Max-Q): the tiny HF and GGUF cases give the 21 ids and pass the prompt-logit check, and
  `RecurrentRollbackTests` (both tiny models) and `HubSweepFamilyServingTests` (the f32 GGUF) pass, so `GatedRmsNorm` and the `Tile` head
  repeat are right on Vulkan too. The cut's prompt logits are within 0.022 of transformers with 2048 rows per pass (CUDA 0.021). With the
  test's 256 rows they are within 0.082 (CUDA 0.083 on this GPU). Its 7th greedy step, a 0.0013 margin in float32, then picks 6412 by 0.003
  on both providers. This is not a Vulkan difference. At 256-1024 rows the four MoE routers (f32 [2560 → 16]) run the exact f32 SIMT GEMM;
  at 2048 they run the split-f16 GEMM. Combined with the native K-quant decode GEMM's f16 rounding elsewhere, the first lands on the other
  side of an expert near tie (0.020-0.021 with `native_gemm_kquant` off at either row count; all-f32 GEMMs give 0.0014 with either). The
  RTX PRO 4500's pass in #200 was luck. On GPUs the cut case is therefore checked teacher-forced on transformers' 24 ids
  (`Case.GpuNearTies`): the 7th may be another token within 0.01 of the top, and every other step (margins ≥ 0.035) has to match. The
  CPU keeps the plain greedy comparison. The full Q4_K_M on Vulkan answers the one-sentence prompt with "The capital of France is Paris."
  after its thinking, at 154 tok/s decode (95 tokens).
- **MTP draft head** (#201): the NextN layer (`num_nextn_predict_layers` 1; HF `model.layers.{num_hidden_layers}.*`, GGUF `blk.32.*` with
  `nextn.*`) maps below `mtp.layers.0.` like DeepSeek-V3's: a latent-attention layer with the output gate, sandwich GatedNorms and a dense MLP
  (clamped at the trunk's limit, `mtp.mlp.swiglu_clamp`). Its `enorm` / `hnorm` / `shared_head.norm` are GatedNorms too, so `MtpDraftHead.Build`
  applies a norm's gate when the norm has one (`normGateScale`) and soft-caps the draft logits like the trunk's. The layer's DSA indexer is
  dropped (`nextn_is_sparse` false: the draft attends densely), and so are its embedding / LM head copies, which equal the trunk's bit for bit
  in ai-sage/GigaChat4-37B-A4B (checked by ranged reads of the safetensors); a recurrent NextN block (`nextn_is_linear`, `recurrent_layers`)
  stays unimported. The remote code has no MTP forward, so the tiny reference is built from its own modules: `mk_tiny_gigachat4_mtp.py` adds
  a random NextN layer in the release's layout to tiny-random-gigachat4 (→ `tiny-random-gigachat4-mtp`; `mk_tiny_gigachat4_gguf.py` writes
  it as `blk.8.nextn.*`) and drafts with `GigaChat4DecoderLayer` and `GigaChat4GatedNorm` on the trunk's final-norm hidden states. The engine
  proposes those drafts (3 prompts × 3 chained drafts, smallest top-2 gap 0.096) and speculative greedy output equals plain greedy output,
  HF and GGUF, on CPU and Vulkan (llvmpipe) (`SpeculativeDecodingTests.GigaChat4MtpHead_*`). On an RTX 4090
  (#284, Vulkan and CUDA) the same cases pass with one slot; with three, the first prompt's second token moved between 79708 (transformers) and
  43125 with the step composition, with and without drafts: layer 3's indexer scores its fourth and fifth pick 0.03040 and 0.03017, and
  swapping them in transformers gives exactly 43125. The trunk's verification rows equal plain single rows bit for bit. Dropping the head's gates fails every reference
  case. The random head is accepted 0 of 444 times. Assets: artifact `models/tiny-random-gigachat4-mtp-issue-201.tar.gz`.
  Real weights (#280; ai-sage/GigaChat4-37B-A4B-GGUF Q4_K_M, which carries `blk.32.nextn.*`; RTX PRO 4500 Blackwell, CUDA; raw data in
  `bench/results/gigachat4_mtp_280`): the head as wired (final-norm hidden state into `hnorm`, eh_proj input embedding | hidden, dense
  draft attention) is accepted well, so the wiring needed no change.
  SpecBench (`--provider cuda`, essay prompt, 128 new tokens, median of 5; tok/s, acceptance):

  | k | depth 49 | depth 4096 |
  |---|---|---|
  | 0 | 153.4 | 118.9 |
  | 1 | 213.6 (+39 %), 77 % | 165.9 (+40 %), 77 % |
  | 2 | 263.0 (+71 %), 83 % | 136.6 (+15 %), 67 % |
  | 3 | 226.4 (+48 %), 64 % | 162.7 (+37 %), 52 % |

  The speculative runs spread widely (k = 3 at depth 49: 197-303 tok/s); the plain ones do not (153-157). CLI `--chat -n 256`, three prompts
  (binary search, Python palindrome function, a Russian history question): plain 150-151 tok/s; k = 1 227 / 227 / 207 tok/s with 93 / 93 / 75 %
  accepted; k = 3 259 / 276 / 196 tok/s with 72 / 79 / 44 %. Greedy text: the first two prompts give identical text at k = 0 / 1 / 3. The
  Russian prompt and SpecBench's essay change at a near-tie: plain decoding's step 43 picks " импер" over " империя" by a logit gap of 0.32
  (`--trace`). The essay changes at "1440" vs "1440,". The speculative texts for k = 1, 2 and 3 equal one another, so on CUDA the
  speculative compile's single rows of this model are not bit-identical to the plain compile's (see CLAUDE.md on row invariance). The
  draft head itself cannot change verified tokens.
  Follow-up #485: both cases already match on main. A bisect of the Russian prompt (CLI, k = 0 / 1) puts the fix at #438 (explicit fma taps
  in the causal conv1d of the Gated DeltaNet layers, whose plain sums NVRTC contracted differently in the session, multi-sequence and
  rollback compiles); SpecBench's essay (49 prompt tokens, `--dump`) is identical at k = 0-3 as well. `VerificationRowInvarianceTests` on the
  cut Q4_K_M (layers 0-3 and 7, 16 experts) then found two more session vs speculative-decoder differences in the prompt's logits on CUDA,
  both fixed: multi-sequence compiles split the keys of `fa_mqa` (latent attention) for steps up to 64 rows and the session only up to 4,
  so prompt chunks of 33-64 rows (more than one 32-key tile) rounded differently (now both split up to 64 rows); and with 7 drafts (8 invariant rows) the q / gate /
  kv_down projections of the latent layers shared one f16 activation copy (their first GEMM rows all became 9; 5 / 5 / 9 in the session),
  which formed a multi-output K-quant GEMM with another K split. Prompts of 9-700 tokens with 1, 3 and 7 drafts are now bit-identical to the
  session. Vulkan was not available on the RTX PRO 4500 machine: #555.
  NVIDIA Vulkan (#555, RTX PRO 6000 Blackwell Max-Q, driver 610.57, `SHARPLIGHT_VK_DEVICES=0`): `VerificationRowInvarianceTests` 17 passed
  (6 large-model cases skipped), all GigaChat4 cases among them: tiny f32 40 / 3, the cut Q4_K_M at 40 / 3, 40 / 7, 64 / 7 and 700 / 3, so
  `fa_mqa`'s split rows and the plain-keyed f16 activation copies agree between session and speculative decoder there too, nothing to profile.
  `SpeculativeDecodingTests.GigaChat4MtpHead_*` 8 / 0 failed (HF and GGUF, CPU and Vulkan); Sharplight.Vulkan.Tests `RowInvarianceTests` 396,
  `StatefulTests` 99 and `PagedAttentionTests` 23, all passed. On this machine index 1 is the RADV iGPU (the test takes the first discrete
  device, so `SHARPLIGHT_VK_DEVICES=1` runs it on RADV): there the GigaChat4 cases pass as well, but 8 Qwen3-0.6B cases differ (session vs
  plain decoder, up to 0.46 at every position; also at the #517 commit, so not a regression of later changes): #885.
- Catalog: `gigachat4-37b-a4b` (Q4_K_M, non-commercial licence notice).

## 35. Retrieval: late interaction (ColBERT) and sparse (SPLADE) (2026-11-28, issue #26)

Two task kinds next to text embeddings and rerankers (docs/api-overview.md section 5): `multi-vector-embedding`
(`IMultiVectorEmbedder`, also an `ITextReranker` by MaxSim) and `sparse-embedding` (`ISparseEmbedder`).

- Import: Stanford ColBERT checkpoints (`architectures` `HF_ColBERT`; `artifact.metadata` gives the query / document lengths, markers,
  `attend_to_mask_tokens`, `mask_punctuation`; `linear.weight` becomes `embedding_projection.0`), PyLate models (`config_sentence_transformers.json`
  with `similarity_fn_name` MaxSim; the PyLate Dense module is the projection) and sentence-transformers SparseEncoder folders with a
  `SpladePooling` module (BertForMaskedLM; `cls.predictions.*` becomes `mlm_head.*`, PyTorch `.bin` weights through the restricted unpickler).
  The canonical keys are `late_interaction.*` and `sparse.activation` (CanonicalKeys).
- Graphs: ColBERT runs the per-token `embed` graph (pooling "none", projection, L2 norm). Query expansion pads with [MASK] and, unless
  the model attends to them, gives every row of the query only the real tokens as keys (packed row spans). SPLADE has its own
  `sparse_embed` graph (MLM transform, vocabulary projection, max over the sequence, relu, log1p; at most 2048 tokens per pass).
- References: `tests/Sharplight.Embeddings.Tests/Fixtures/make_retrieval_reference.py` (PyLate 1.6 encode, cross-checked against a
  colbert-ai-style re-implementation with transformers for the Stanford checkpoints; sentence-transformers 5.3 SparseEncoder), venv with torch
  CPU, transformers, sentence-transformers and pylate (fedora-ws: `~/venvs/retrieval`). Tests: `RetrievalReferenceTests`.

| Model | Kind | Reference | CPU | GPU lowering (Vulkan on llvmpipe) | `.slm` (CPU) |
|---|---|---|---|---|---|
| colbert-ir/colbertv2.0 | ColBERT (BERT-base, 128 dims, query expansion) | PyLate = colbert-ai | tokens identical, min cos 1.000000, MaxSim err 1e-5 | identical, 1e-5 | identical |
| answerdotai/answerai-colbert-small-v1 | ColBERT (MiniLM, 96 dims) | PyLate = colbert-ai | identical, 1e-5 | identical, 1e-5 | - |
| lightonai/GTE-ModernColBERT-v1 | PyLate (ModernBERT, no query expansion) | PyLate | identical, 0 | identical, 0 | identical |
| naver/splade-cocondenser-ensembledistil | SPLADE (BERT MLM, `.bin`) | ST SparseEncoder | tokens identical, max weight err 1e-5 | 1e-5 | identical |
| prithivida/Splade_PP_en_v1 | SPLADE (BERT MLM, `.bin`) | ST SparseEncoder | 1e-5 | 2e-5 | - |

One early run took the Vulkan rows on an RTX 4090 (F16 matrices): MaxSim within 0.003, sparse weights within 0.0023, min cosine
0.999998. CUDA was not run. ColPali / ColQwen2: section 35.2. Not done yet (follow-up issues): the Studio Search page with
ColBERT / SPLADE indexes, HTTP endpoints for multi-vector and sparse embeddings, and DistilBERT / ModernBERT SPLADE models (opensearch inference-free sparse, linkup-sparseup).

### 35.1 More sparse models, CUDA and NVIDIA Vulkan runs (2026-11-30, issues #223, #444)

- DistilBERT (`distilbert`, `DistilBertForMaskedLM` / `DistilBertModel`) imports as `encoder` (`transformer.layer.N.attention.q_lin` ...,
  `vocab_transform` / `vocab_layer_norm` / `vocab_projector` as the MLM head). RoBERTa / XLM-R `lm_head.*` (always GELU) and ModernBERT's
  `head.*` + `decoder.*` (decoder family, `sparse_embed` from `DecoderGraphBuilder.BuildPackedSparse`) are kept as `mlm_head.*` for sparse
  models; `SparseHead` builds the output for both. `sparse.head_activation` names the head's activation.
- sentence-transformers `Router` (`router_config.json`): the document route's modules are read like `modules.json`; a query route that is one
  `SparseStaticEmbedding` becomes `sparse_query.weight` [V] (read on the host). `SparseEmbeddingOptions.Query` (HTTP `input_type` `query`,
  Studio's search queries) then tokenizes without special tokens and weights each distinct token by that table, without a model pass.
  Queries and documents also get the model's `query` / `document` prompt (`embedding.prompts`).
- Linkup SparseUp (`SpladeModel` remote code; read without running it): `sparse.logit_shift` / `sparse.logit_sigma`, `sparse.position_top_k`
  (the graph emits each token's top-k logits and indices, the embedder activates, folds by `sparse_fold.index` = `vocab_fold_index` and
  max-pools them), `sparse.pool_prompt` false (the `[Q]` / `[D]` row is attended but not pooled), `sparse.text_prefix_space`.
- naver/splade-v3 is gated and was not tested; no XLM-R SPLADE checkpoint was found (granite-embedding-30m-sparse covers the RoBERTa head).

CPU and CUDA (RTX PRO 4500, `SHARPLIGHT_TEST_PROVIDER=cuda`) against sentence-transformers 6.3 (raw lines: bench/results/s223):

| Model | Kind | CPU max weight err | CUDA max weight err (min cos) | `.slm` |
|---|---|---|---|---|
| opensearch-neural-sparse-encoding-doc-v3-distill | DistilBERT, Router, double log1p | 1e-5 (queries 1e-5) | 0.0011 (0.999999) | identical |
| opensearch-neural-sparse-encoding-doc-v2-mini | BERT, Router | 1e-5 (queries 1e-5) | - | - |
| opensearch-neural-sparse-encoding-multilingual-v1 | BERT (105K vocab), Router | 1e-5 | 0.0024 (0.999998) | - |
| ibm-granite/granite-embedding-30m-sparse | RoBERTa lm_head | 1e-5 | 0.0022 (0.999999) | - |
| capemox/splade-ettin-encoder-17m-gooaq | ModernBERT MLM | 2e-5 | 0.0089 (0.999997) | identical |
| Linkup-Platform/linkup-sparseup-embed-v2 | ModernBERT, shift / top-12 / fold, prompts | 3e-5 (queries 3e-5) | 0.0090 (0.999999) | identical |

#26's models on CUDA (same run): colbertv2.0 MaxSim within 0.0028, answerai-colbert-small 0.0003, GTE-ModernColBERT 0.0002, the two SPLADE
models' weights within 0.0020, min cosine ≥ 0.999999. NVIDIA Vulkan was not run there (68a2a82ba96a's NVIDIA ICD does not initialize).

NVIDIA Vulkan (#444, RTX PRO 6000, driver 610.57.04, `SHARPLIGHT_VK_DEVICES=1`; two runs with identical summaries) and CUDA on the same GPU:
28 of 28 cases pass on both, so the per-position `TopK` over the 50K vocabulary works on Vulkan. Queries through a Router's static table
are read on the host (1e-5). Max error (MaxSim for ColBERT, weights for sparse; larger of documents / queries), min cos in parentheses:

| Model | Vulkan | CUDA |
|---|---|---|
| opensearch-neural-sparse-encoding-doc-v3-distill | 0.0009 (0.999999) | 0.0010 (0.999999) |
| opensearch-neural-sparse-encoding-doc-v2-mini | 0.0010 (0.999999) | 0.0011 (0.999999) |
| opensearch-neural-sparse-encoding-multilingual-v1 | 0.0020 (0.999998) | 0.0026 (0.999999) |
| granite-embedding-30m-sparse | 0.0019 (0.999999) | 0.0022 (0.999999) |
| splade-ettin-encoder-17m-gooaq | 0.0105 (0.999997) | 0.0089 (0.999997) |
| linkup-sparseup-embed-v2 | 0.0088 (0.999999) | 0.0088 (0.999999) |
| splade-cocondenser-ensembledistil | 0.0023 (0.999997) | 0.0018 (0.999999) |
| Splade_PP_en_v1 | 0.0026 (1.000000) | 0.0034 (1.000000) |
| colbertv2.0 | 0.0020 (0.999998) | 0.0019 (0.999998) |
| answerai-colbert-small-v1 | 0.0004 (1.000000) | 0.0003 (1.000000) |
| GTE-ModernColBERT-v1 | 0.0003 (1.000000) | 0.0003 (1.000000) |

### 35.2 Visual late interaction: ColPali, ColQwen2, ColQwen2.5, ColModernVBERT and ColQwen3 (2026-11-30, issues #221, #529, #560, #561, #571, #577)

Document pages as images: `IVisualDocumentEmbedder : IMultiVectorEmbedder` adds `EmbedImagesAsync(images)`; queries and scoring as for ColBERT.

- Import: HF `colpali` and `colqwen2` (`VisualRetrievalHfMapping`: the vision-language model in `vlm_config` / `vlm.*` through the PaliGemma or
  Qwen2-VL / Qwen2.5-VL mapping, `embedding_proj_layer` as `embedding_projection.0`).
  The processors' prompts are the keys `late_interaction.image_prompt`, `query_start`, `query_prefix` and `query_suffix` (ten padding tokens and a
  newline). The query prefix is `processor_config.json`'s, else `sentence_bert_config.json`'s `processor_kwargs` ("Query: " for colpali-v1.3-hf),
  else the class default ("Question: " for ColPali, "Query: " for ColQwen2). A text's own special-token spellings stay text.
- Graph: the packed `embed` graph with media inputs (`embeddings`, `embedding_mask`) and the model's position axes; no decode graphs. ColPali
  attends bidirectionally (`attention.causal` false: the processor's `token_type_ids` are 0 for pages and queries), ColQwen2 causally. A page is a whole
  sequence (ColPali 1030 rows, ColQwen2 up to about 780), several per pass up to `MaxBatchTokens`.
- ColQwen2 positions: M-RoPE, as colpali-engine trained it. transformers 5.24's `ColQwen2ForRetrieval` gives the language model only `inputs_embeds`, so it
  numbers the image rows consecutively; the reference passes `position_ids` from `get_rope_index`. Page vectors differ between the two (MaxSim 15.78 vs 16.56
  on one pair), so an index built by transformers with its default positions should not be mixed with Sharplight's.
- Text documents have no prompt in these processors; `EmbedDocumentsAsync` encodes them like queries. The MaxSim `ITextReranker` works on texts the same way.

Against transformers 5.24 (CPU f32, `Fixtures/make_visual_retrieval_reference.py`; four drawn pages, four queries, every 16th page row, `VisualRetrievalTests`; RTX PRO 6000, colqwen2.5's CUDA rows on the RTX PRO 4500; "rest": the mean without the rows below 0.99):

| Model | Run | Query min cos | Page min / mean cos | Min cos, page without resize | Max MaxSim error |
|---|---|---|---|---|---|
| colpali-v1.3-hf | CPU | 1.000000 | 0.995173 / 0.999961 | 1.000000 | 0.0034 |
| colpali-v1.3-hf | Vulkan / CUDA, F32 products | 1.000000 | 0.9953 / 0.999962 | 1.000000 | 0.0033 |
| colpali-v1.3-hf | Vulkan, default (F16 products) | 0.999999 | 0.981914 / 0.999846 | 0.998908 | 0.0087 |
| colpali-v1.3-hf | CUDA, default | 1.000000 | 0.985925 / 0.999889 | 0.995334 | 0.0057 |
| colqwen2-v1.0-hf | CPU | 1.000000 | 0.999987 / 1.000000 | 1.000000 | 0.0007 |
| colqwen2-v1.0-hf | Vulkan / CUDA, F32 products | 1.000000 | 0.999994 / 1.000000 | 1.000000 | 0.0010 |
| colqwen2-v1.0-hf | Vulkan, default (F16 products) | 1.000000 | 0.250085 / 0.991427 | 0.987869 | 0.0431 |
| colqwen2-v1.0-hf | CUDA, default | 1.000000 | 0.252996 / 0.991397 | 0.986314 | 0.0376 |
| colqwen2.5-v0.2-hf | CPU | 1.000000 | 0.491565 / 0.996140 (rest 0.999934) | 1.000000 | 0.0030 |
| colqwen2.5-v0.2-hf | CUDA, F32 products | 1.000000 | 0.489204 / 0.996115 (rest 0.999926) | 1.000000 | 0.0029 |
| colqwen2.5-v0.2-hf | CUDA, default | 0.999983 | 0.433968 / 0.994738 (rest 0.999949) | 0.999753 | 0.0116 |
| colqwen2.5-v0.2-hf | Vulkan, F32 products | 1.000000 | 0.488487 / 0.996112 (rest 0.999928) | 1.000000 | 0.0028 |
| colqwen2.5-v0.2-hf | Vulkan, default (F16 products) | 0.999970 | 0.552986 / 0.996195 (rest 0.999924) | 0.999550 | 0.0168 |

Token ids are identical everywhere, every query ranks its own page first, and the `.slm` packages give the numbers of the HF folder (Vulkan, CUDA).
Single page rows are sensitive: torch itself in bf16 against f32 has min cosine −0.06 and 120 of 649 rows below 0.99 on ColQwen2's first page (mean 0.959), so
the F16 products of the GPUs are the milder case; `DisabledFeatures` `matrix_f16` (with `HalfPrecisionMatrices` false) gives the F32 rows. ColPali's
0.995 on resized pages is the bicubic resize (with pages resized beforehand: 0.999999 on the CPU). The GPU tests therefore bound the mean cosine and the MaxSim error, the F32 and CPU runs the minimum.
Page images over HTTP (`/v1/embeddings`, `/v1/multi-vector`: `{"image": ...}` items) and in Studio's Search page: #528, with the catalog entries
`colpali-v1.3` (Gemma licence, inherited from PaliGemma) and `colqwen2-v1.0` (Apache-2.0), kind `multi-vector-embedding`.

ColQwen2.5 (#529): vidore/colqwen2.5-v0.2 is released as a LoRA adapter (r 32, alpha 32, language model and projection) on vidore/colqwen2.5-base
(colpali-engine names, a `vision_config` without the tower's defaults). `Fixtures/merge_colqwen_adapter.py BASE ADAPTER OUT [COMPARE]` merges it
into a transformers `colqwen2` folder (W + B·A in f32, stored as bf16, transformers' names, the resolved `vision_config`, the adapter's tokenizer
files); the result is bit-identical to the third-party merge Sahil-Kabir/colqwen2.5-v0.2-hf (rev 6a3a696d), which also imports as downloaded
(no `tokenizer_config.json`: the padding token falls back to `<|endoftext|>`, the release's) and gives the same numbers. Measured on the RTX PRO
4500 (68a2a82ba96a, CUDA; its Vulkan ICD does not initialize), its Vulkan rows on the RTX PRO 6000 (#562; the `.slm` package gives the HF folder's numbers there too): pages 2 and 3 (no resize, and
700 px = 25 merged units, not a multiple of the 4-unit attention window) match at 1.000000 on the CPU and with F32 products, so the windowed
Qwen2.5 tower is exact on partial windows. One sampled row of page 0 hinges on the resampler: transformers itself, given the page pre-resized by
PIL's bicubic filter instead of resizing it with torchvision, moves that row to cosine 0.492 (Sharplight: 0.4916); with pre-resized pages every
row is ≥ 0.99 here too. `VisualRetrievalTests` allows that one row on ColQwen2.5 and bounds the mean of the rest. Its default (F16) products are
milder than ColQwen2's (other pages ≥ 0.9997 on CUDA, ≥ 0.9993 on Vulkan; MaxSim error 0.012 / 0.017 vs 0.038 / 0.043; on Vulkan one more
row of page 0 falls below 0.99, the resampler row itself is at 0.553 there). The base model is Qwen2.5-VL-3B-Instruct (Qwen Research licence,
non-commercial), so no catalog entry was added.

ColModernVBERT (#560, MIT, 250M parameters): `ColModernVBertHfMapping` (the `ModernBertHfMapping` text model, bidirectional; the SigLIP tower on
Idefics3 tiles with pixel shuffle and a linear projection, `ModernVBertVisionHfMapping`, the first HF import of such a tower) reads two layouts:
the release ModernVBERT/colmodernvbert-merged (sentence-transformers: a `modernvbert` config, the projection in `1_Dense` and again as
`custom_text_proj.*`) and transformers' `colmodernvbert` (`vlm.*`, `embedding_proj_layer.*`; `Fixtures/convert_colmodernvbert.py` renames the release
into it, transformers loads the result strictly). Other `modernvbert` folders (the base model, the single-vector retrievers) are refused.

- Prompts (ColModernVBertProcessor): pages `[CLS]<|begin_of_text|>User:` the tiled image `Describe the image.<end_of_utterance>\nAssistant:[SEP]`
  (`<|begin_of_text|>` is no token here and stays text), queries `[CLS]` text, ten `<end_of_utterance>`, `[SEP]`, without a prefix. Text
  documents have no augmentation tokens (the release's sentence-transformers chat template): key `late_interaction.document_suffix`.
- Every page is resized to a longest side of 2048 (Pillow's Lanczos), so even small pages take up to 17 views of 64 rows (1149 rows for a square
  page). The reference uses `Idefics3ImageProcessorPil`; torchvision has no Lanczos for tensors.
- ModernBERT normalizes its input rows after the image rows replaced the placeholders, so the media rows take `embedding_norm` too
  (`decoder.embedding_norm.media`). Without it text is exact and page rows are at cosine 0.2.

| Model | Run | Query min cos | Page min cos | Max MaxSim error |
|---|---|---|---|---|
| colmodernvbert-merged | CPU | 1.000000 | 1.000000 | 0.0001 |
| colmodernvbert-merged | CPU, `.slm` | 1.000000 | 1.000000 | 0.0001 |
| colmodernvbert-hf | CPU | 1.000000 | 1.000000 | 0.0001 |
| colmodernvbert-merged | GPU lowering, Vulkan on llvmpipe (F32 products) | 1.000000 | 1.000000 | 0.0001 |
| colmodernvbert-merged | Vulkan / CUDA, F32 products | 1.000000 | 1.000000 | 0.0001 |
| colmodernvbert-merged | Vulkan / CUDA, `.slm` (default) | 1.000000 | 1.000000 | 0.0001 |
| colmodernvbert-merged | Vulkan, default (F16 products) | 0.999984 | 0.999921 (mean 0.999998) | 0.0163 |
| colmodernvbert-merged | CUDA, default (F16 products) | 0.999989 | 0.999923 (mean 0.999998) | 0.0148 |

Token ids of queries, text documents and pages are identical. GPU rows (#564): NVIDIA RTX PRO 6000 (fedora-blackwell), Vulkan and
`SHARPLIGHT_TEST_PROVIDER=cuda`; every query ranks its own page first, the page without resize and one page embedded alone are at cosine ≥ 0.99998. The
release stores f32 weights, so the `.slm` package keeps them and computes like the F32-product runs; the HF folder's default F16 products
move no sampled page row below 0.9999 (unlike ColQwen2's), and the MaxSim error of ~0.015 is 0.1 % of the scores (11.7-17.9). Catalog
entry `colmodernvbert` (MIT, the release's files, f32 safetensors).

ColQwen3 (#561): TomoroAI/tomoro-colqwen3-embed-4b (Apache-2.0, base Qwen3-VL-4B-Instruct; the 8b has the same layout) is `colqwen3` with
remote code (`modeling_colqwen3.py`, `processing_colqwen3.py`), read without running it. `VisualRetrievalHfMapping` builds the `qwen3_vl` config
the remote code builds from the top-level `text_config` / `vision_config` and maps `vlm.model.*` through `Qwen3VlHfMapping`.

- Prompts: pages `visual_prompt_prefix` + `visual_prompt_suffix` (the ColQwen2 page prompt), queries `query_prefix` ("") + text + ten
  `<|endoftext|>`, without a newline. Pages are resized to at most `max_num_visual_tokens` (1280) merged patches.
- DeepStack: the tower's three DeepStack blocks travel in the media rows of the packed `embed` graph ([T, H·4]) and are added to the hidden state
  after decoder layers 0-2 at the image rows, as in the chat graph (`DecoderGraphBuilder.VisualDeepstackLayers`). The tower's hyper-parameters must
  be in the model's own source (an mmproj tower is refused for visual retrievers).
- Positions: M-RoPE from `get_rope_index`, as the remote code gets them (it passes `mm_token_type_ids` to Qwen3-VL).
- Reference: transformers 5.24 has no `colqwen3`, so `make_visual_retrieval_reference.py` rebuilds the remote code's forward on transformers'
  `Qwen3VLModel` (the checkpoint's tensors, `embedding_proj_layer`, L2 norm) and its processor (Qwen2VLImageProcessorFast, the prompt above).

| Model | Run | Query min cos | Page min / mean cos | Min cos, page without resize | Max MaxSim error |
|---|---|---|---|---|---|
| tomoro-colqwen3-embed-4b | CPU | 1.000000 | 0.999988 / 1.000000 | 1.000000 | 0.0005 |
| tomoro-colqwen3-embed-4b | CUDA, F32 products | 1.000000 | 0.999987 / 1.000000 | 1.000000 | 0.0005 |
| tomoro-colqwen3-embed-4b | CUDA, default (HF folder and `.slm`) | 0.999996 | 0.999445 / 0.999981 | 0.999995 | 0.0026 |
| tomoro-colqwen3-embed-4b | Vulkan, F32 products | 1.000000 | 0.999987 / 1.000000 | 1.000000 | 0.0005 |
| tomoro-colqwen3-embed-4b | Vulkan, default (F16 products; HF folder and `.slm`) | 0.999996 | 0.999410 / 0.999978 | 0.999987 | 0.0026 |

CUDA rows: RTX PRO 4500 (68a2a82ba96a); Vulkan rows: RTX PRO 6000 (fedora-blackwell, #577). Token ids are identical and every query ranks its own page first (MaxSim 11.8-13.9 against
3.5-5.6). Unlike ColQwen2, the default F16 products move no page row noticeably.

#### 35.2.1 `qwen3_vl`-typed ColQwen3 retrievers (2026-12-01, issues #571, #577)

Three retrievers declare `model_type: qwen3_vl`, so they used to import as a Qwen3-VL *chat* model. `HfArchitectureMappings.Find(HfConfig)` now
sends a `qwen3_vl` folder to `VisualRetrievalHfMapping` when `VisualRetrievalHfMapping.IsQwen3VlRetriever` holds: `modules.json` lists a
sentence-transformers `MultiVectorMask` module, or `architectures` (of the config or its `text_config`) name colpali-engine's `ColQwen3`. The
Qwen3-VL tensors (Qwen3VLModel's `language_model.*` / `visual.*` or the conditional-generation `model.*` names) go through `Qwen3VlHfMapping`
as they are; `lm_head.weight` is dropped.

| Model | Layout | Projection | Prompts |
|---|---|---|---|
| goodman2001/colqwen3-v0.2 (Apache-2.0) | colpali-engine `ColQwen3`, bf16, 2B | `custom_text_proj` (2048 → 128, bias) | ColQwen3Processor (0.3.18): pages the ColQwen2 page prompt, queries text + ten `<\|endoftext\|>` (no prefix, no newline); `max_pixels` 602112 |
| VAGOsolutions/SauerkrautLM-ColQwen3-2b-v0.1 (Apache-2.0; 4b / 8b same layout) | sentence-transformers MultiVectorEncoder, f32 (8.5 GB) | `1_Dense` (bias; the identical `custom_text_proj` in model.safetensors is skipped) | `additional_chat_templates/sentence_transformers.jinja`: queries `Query: ` + text + ten `<\|endoftext\|>`, pages the ColQwen2 page prompt; pixels 65536 .. 1310720 |
| tomaarsen/ColQwen3-VL-Embedding-2B-vdr (no license stated: not in the catalog) | sentence-transformers MultiVectorEncoder, bf16, `Qwen3VLModel` names | `1_Dense` (no bias) | the model's chat template with `add_generation_prompt` (default system message "Represent the user's input.", the empty query / document prompts add none) and the tokenizer post-processor's trailing `<\|endoftext\|>`; pixels 784 .. 360000 from `processor_config.json`'s `image_processor` |

- sentence-transformers prompts (`HfMessagePrompts`): for models whose Transformer module takes chat messages (`modality_config.message.format`
  "structured"), the importer renders the template the way sentence-transformers does (the named template of `processing_kwargs.chat_template`,
  `add_generation_prompt`, `task` = "query" / "document" in the context, a non-empty task prompt as a system message, the tokenizer's
  `TemplateProcessing` special tokens around it) once with a marker as the text, and splits it: up to the last special token before the text →
  `late_interaction.query_start`, the plain text after it → `query_prefix` (tokenized with the query), the rest → `query_suffix`; an image part
  gives `image_prompt`. Text documents rendered with another prefix than queries keep the query's (no key holds a document prefix).
- Qwen-VL towers read the image processor nested in `processor_config.json` (transformers 5) before `preprocessor_config.json`.
- References (`make_visual_retrieval_reference.py`, 68a2a82ba96a venv `~/venvs/colpali` + sentence-transformers 6.3): the two
  MultiVectorEncoders run through sentence-transformers itself (token ids from its Transformer module's input); colpali-engine pins torch < 2.14,
  so colqwen3-v0.2 is rebuilt on transformers' `Qwen3VLModel` + `Qwen3VLProcessor` (`ColpaliEngineQwen3Reference`). All three use M-RoPE positions
  (the processors return `mm_token_type_ids`).

| Model | Run | Query min cos | Page min / mean cos | Min cos, page without resize | Max MaxSim error |
|---|---|---|---|---|---|
| colqwen3-v0.2 | CPU | 1.000000 | 0.999999 / 1.000000 | 1.000000 | 0.0002 |
| colqwen3-v0.2 | CUDA, F32 products | 1.000000 | 0.999999 / 1.000000 | 1.000000 | 0.0002 |
| colqwen3-v0.2 | CUDA, default (HF folder and `.slm`) | 0.999999 | 0.999914 / 0.999998 | 0.999999 | 0.0010 |
| colqwen3-v0.2 | Vulkan, F32 products | 1.000000 | 0.999999 / 1.000000 | 1.000000 | 0.0002 |
| colqwen3-v0.2 | Vulkan, default (F16 products; HF folder and `.slm`) | 0.999999 | 0.999920 / 0.999997 | 0.999999 | 0.0009 |
| SauerkrautLM-ColQwen3-2b-v0.1 | CPU | 1.000000 | 0.999256 / 0.999992 | 1.000000 | 0.0006 |
| SauerkrautLM-ColQwen3-2b-v0.1 | CUDA, F32 products (and `.slm` default: f32 weights) | 1.000000 | 0.999231 / 0.999992 | 1.000000 | 0.0005 |
| SauerkrautLM-ColQwen3-2b-v0.1 | CUDA, default (HF folder) | 0.999920 | 0.995105 / 0.999872 | 0.999997 | 0.0079 |
| SauerkrautLM-ColQwen3-2b-v0.1 | Vulkan, F32 products | 1.000000 | 0.999240 / 0.999992 | 1.000000 | 0.0005 |
| SauerkrautLM-ColQwen3-2b-v0.1 | Vulkan, `.slm` default (f32 weights) | 1.000000 | 0.999247 / 0.999992 | 1.000000 | 0.0005 |
| SauerkrautLM-ColQwen3-2b-v0.1 | Vulkan, default (F16 products; HF folder) | 0.999995 | 0.995649 / 0.999889 | 0.999969 | 0.0160 |
| ColQwen3-VL-Embedding-2B-vdr | CPU | 1.000000 | 0.999974 / 1.000000 | 1.000000 | 0.0009 |
| ColQwen3-VL-Embedding-2B-vdr | CUDA, F32 products | 1.000000 | 0.999974 / 1.000000 | 1.000000 | 0.0009 |
| ColQwen3-VL-Embedding-2B-vdr | CUDA, default (HF folder and `.slm`) | 0.999997 | 0.997524 / 0.999964 | 0.997524 | 0.0049 |
| ColQwen3-VL-Embedding-2B-vdr | Vulkan, F32 products | 1.000000 | 0.999973 / 1.000000 | 1.000000 | 0.0009 |
| ColQwen3-VL-Embedding-2B-vdr | Vulkan, default (F16 products; HF folder and `.slm`) | 0.999997 | 0.999144 / 0.999979 | 0.999144 | 0.0036 |

CUDA rows: RTX PRO 4500 (68a2a82ba96a); Vulkan rows: RTX PRO 6000 (fedora-blackwell, #577; `SHARPLIGHT_VK_DEVICES=0`). Token ids of queries and
pages are identical and every query ranks its own page first. On Vulkan the default F16 products of SauerkrautLM's f32 HF folder give a MaxSim error
of 0.016 (CUDA 0.008), still 0.1 % of its scores; its `.slm` keeps the f32 weights and matches the F32-product run. The catalog has
tomoro-colqwen3-embed-4b and SauerkrautLM-ColQwen3-2b-v0.1 (CPU, CUDA, Vulkan).

## 36. 3D: TripoSR (2026-11-28, issue #27)

The first `3d-generation` model (task contract and Studio page: #188). `stabilityai/TripoSR` (MIT) as downloaded: `config.yaml` and `model.ckpt`
(1.6 GB, float32, read by the restricted unpickler).

| Model | Importer / adapter | Kind | Status | Verified |
|---|---|---|---|---|
| TripoSR (DINO ViT-B/16 at 512 px → 1025 tokens; a 16-layer transformer over 3·32² learned triplane tokens with cross-attention to the image tokens and GEGLU; 2×2 transposed convolution to three 40-channel 64² planes; a 10-layer SiLU NeRF MLP for density and colour; marching cubes at threshold 25 in a cube of radius 0.87) | `TripoSrImporter` (`Sharplight.Import.PyTorch`: the folder or `model.ckpt`; sizes from the tensors, heads / radius / density bias from `config.yaml`; the 14² DINO position table resampled to 32² as transformers 4.35, TripoSR's pin, does it: bicubic with scale factor 32.1 / 14), canonical `triposr` (`TripoSrAdapter`) | 3d-generation | supported: `IMeshGenerator.GenerateAsync` with an image → coloured triangle mesh (`TriplaneMeshGeneratorClient`); options `Resolution` (marching-cubes grid, default 256, 8-1024), `RemoveBackground` (default on), `ForegroundRatio` (default 0.85); no prompt, no denoising | triplanes 1.7e-6 relative rms of the authors' code (`tools/triposr-reference.py`), 64³ density grid: no grid point on the other side of the surface, max \|Δ log density\| 2.2e-4; the 256³ mesh has the reference's vertex and triangle counts (42078 / 84160 on `examples/chair.png`) at a chamfer distance of 3e-7; CUDA = CPU, also from an `.slm` |

- **Graphs.** `triplane` (image patches → triplanes), `triplane_density` and `triplane_points` (the decoder). The decoder's first layer is linear
  in the concatenated plane features, so on the marching-cubes grid it splits into one term per plane: the host samples each plane on the grid
  lattice once (PyTorch's `grid_sample`, bilinear, zero padding, `align_corners=False`; `TriplaneSampler`) and the density graph adds the
  three projected terms by broadcasting (`[S, R, 1, 64] + [S, 1, R, 64] + [1, R, R, 64]`) before the remaining layers, S slices of the R³ grid
  per pass (2^20 points). A resolution other than the built one rebuilds that graph (adapter dimension `resolution`). Vertex colours run the
  point graph on host-sampled features. Marching cubes (`Sharplight.ThreeD.MarchingCubes`, the classic tables, shared edge vertices) and the
  exponential / threshold run on the host.
- **Output.** Turned the way TripoSR's demo shows the object (its +z up becomes +Y up: (x, y, z) → (−y, z, −x)); triangles wind
  counter-clockwise from outside; colours are `round(sigmoid · 255)` (trimesh truncates, so the reference's mean colour is 0.5 lower).
- **Input preparation** (`TriplaneImagePreparation`): TripoSR's `run.py` removes the background with rembg (U²-Net) unless the image already has
  an alpha channel. The client stays format-agnostic and bundles no segmentation model: the caller hands it the cut-out as an 8-bit alpha matte,
  `MeshGenerationRequest.ForegroundAlpha` (one byte per pixel; #231), typically BiRefNet's / RMBG-2.0's matte (`SemanticSegmentation.Alpha`, section 14,
  rounded to bytes) or the alpha channel of a cut-out file. Studio's 3D page chains a resident matting model this way. With `RemoveBackground` on and
  an alpha, the crop box is the pixels with nonzero alpha and the blend is run.py's `rgb · a + (1 − a) · 0.5` in float32, truncated to 8 bits
  (bit-identical with numpy for every value / alpha pair, `MarchingCubesTests.Preparation_WithAnAlphaMatte_BlendsOnGrayLikeRunPy`). Without an alpha the
  fallback heuristic takes the pixels connected to the border within a colour tolerance of the border's median colour as background (works for product
  shots on plain backgrounds, not for photos; with no common border colour the image is used as it is). `RemoveBackground` off ignores the alpha and
  uses the image as it is (run.py's `--no-remove-bg`). Then the crop / pad of `resize_foreground` (numpy's slicing included) and 50 % gray compositing
  in 8 bits, then PyTorch's antialiased bilinear resize to 512 and ImageNet normalization. Not checked end to end against rembg's own cut-out:
  rembg's U²-Net matte differs from BiRefNet's anyway, so the mesh depends on the matting model chosen.
- **Photo through a matting model** (#288, `TripoSrTests.PhotoMattedByBiRefNet_MatchesRunPyOnTheSameCutOut`): TripoSR's `examples/captured.jpeg`
  (a plush toy on a textured office chair, where the border-colour fallback finds nothing) at 768×1024, matted by `ZhengPeng7/BiRefNet` through
  `ISemanticSegmenter` (`~/models/vision/BiRefNet`, CPU; 16 % of the pixels foreground) and rounded to bytes as Studio does, against run.py's path
  fed the same RGBA cut-out (`tools/triposr-reference.py … cutout.png`, CPU, transformers 4.46.3). The prepared image is byte-identical, the
  triplanes 1.4e-6 relative rms, and the 256³ mesh from `GenerateAsync(photo, ForegroundAlpha)` has 45728 / 91452 vertices / triangles
  (reference 45729 / 91454) at a chamfer distance of 3e-7, mean colour 0.5 above trimesh's truncated one. Assets: artifact
  `models/triposr-photo-reference-issue-288.tar.gz` (`sharplight-photo/` with the photo, `matte.u8`, `cutout.png` and the reference; extract into
  `~/models/3d/TripoSR`); `SHARPLIGHT_TRIPOSR_WRITE_CUTOUT=1` rewrites the matte / cut-out, `SHARPLIGHT_TRIPOSR_MATTING=RMBG-2.0` takes another
  folder under `~/models/vision`. On a GPU the test computes the matte there (3 levels of difference from the stored CPU matte allowed) and
  generates the mesh from that matte. Measured on an RTX 4090 (#300, 2026-11-30; two runs per provider with identical numbers apart from the times;
  no bound changed):

  | Provider | Matte vs `matte.u8` (786432 pixels) | Image prepared from it (1461612 bytes) | Triplanes (reference's prepared image) | 256³ mesh, vertices / triangles (reference 45729 / 91454) | Chamfer | Matte, 1st / 2nd call | Photo + matte to mesh, 1st / 2nd call |
  |---|---|---|---|---|---|---|---|
  | Vulkan | 2 pixels, 1 level | 1 byte, 1 level | 1.2e-6 | 45720 / 91436 | 1.05e-5 | 0.54-0.62 / 0.43-0.47 s | 0.51-0.53 / 0.50-0.52 s |
  | CUDA | identical | identical | 1.2e-6 | 45728 / 91452 | 1.9e-7 | 0.38-0.39 / 0.50-0.51 s | 0.56-0.58 / 0.55 s |

  Vulkan's larger chamfer comes from the matte, not from the generation: the CPU provider fed the Vulkan matte gives the same 45720 / 91436 at
  1.05e-5. The crop box is the same, so a single byte of the prepared image moved by one level is what moves the surface. The mean
  colour is 0.5 above trimesh's on both, as on the CPU. The times exclude loading the models (the first calls include graph compilation that is not
  cached); other jobs were using the CPU (load 18-23 on 32 threads), which the host's share (preprocessing, sampling, marching cubes) sees.
  RTX PRO 6000 Blackwell (#449, 2026-11-30): the matte and the image prepared from it are identical to the stored ones on both providers; Vulkan
  triplanes 1.0e-6, 45728 / 91452, chamfer 1.6e-7, matte 0.40 / 0.53 s, mesh 0.78 / 0.50 s; CUDA 9.9e-7, 45728 / 91452, 1.6e-7, 0.43 / 0.56 s, 2.70 / 0.58 s
  (one run each with Vulkan pinned to this GPU, CPU of a Ryzen 9950X).
  RTX 4090 again after the `Alpha` change of #364 / #456 (#459, 2026-11-30, main at 5745ab1a, two runs per provider): the GPU rows of the table
  above reproduce (matte, prepared image, triplanes, mesh counts, chamfer), no bound changed; the CPU provider's triplanes are at
  1.7e-6 (reference's prepared image). Times were up to about twice the table's, at a CPU load of 32-38.
- **Timing** (RTX PRO 4500, CUDA; image to 256³ mesh after warm-up): 1.1 s; CPU (EPYC 7663): 6.8 s. RTX 4090 (chair, #300, with
  other jobs on the CPU): Vulkan 0.50-0.53 s, CUDA 0.65-0.79 s; CPU (Ryzen 7950X, same load): 14.8-21.8 s.
- **References**: `tools/triposr-reference.py SRC MODEL_DIR IMAGE` (a checkout of github.com/VAST-AI-Research/TripoSR; torch, transformers
  4.x (5.x renamed the ViT modules), omegaconf, einops, trimesh, scikit-image; torchmcubes and rembg are stubbed) writes
  `sharplight-reference/` next to the weights; `Sharplight.Vision.Tests` `TripoSrTests` reads it (`~/models/3d/TripoSR`). The chair reference is the
  artifact `models/triposr-reference-issue-27.tar.gz` (`multiclaude artifact get … ~/models/3d/TripoSR -x`).
- **Open**: the catalog entry (#230), texture baking. VGGT (#229) is section 42, Hunyuan3D (#228) section 43.

## 37. Kolibri 1.1 (2026-11-28, issue #192; GPUs 2026-11-29, #259)

Aleph-Alpha/Kolibri-1.1 (HF `kolibri1_1`, transformers main) and Aleph-Alpha/Kolibri-1.1-GGUF (`kolibri1`, llama.cpp PR 32891) load. Kolibri 1.1
is Kolibri 1 with two dense leading layers, and with sparse attention in its NoPE global layers (every 5th):

- **Key indexer** (`AttentionKeyIndexer`, decoder keys `attention.key_indexer.*`): a weightless indexer. A key's score is the mean over the
  query heads of key head 0 (12) of relu(q·k)/√D. A query attends its 8 sink positions, its 128 latest positions and the 2048 best other keys
  of its pool; a query that sees at most 2184 keys attends all of them. Once a query sees more than 16384 keys, its pool is the best 1024
  complete blocks of 16 positions, scored by their mean key. The `index_layers` (GGUF `attention.indexer.types`) select pools, and the other
  sparse layers reuse the latest pool with their own queries and keys. On the graph side, the pool is `IndexerTopK` "mean" groups and the
  selection is a plain `IndexerTopK` with the new `sink` / `local` attributes over the pool's blocks (`candidate_group`; always-picked
  positions count as candidates even outside the listed blocks). The selection is only built when the context exceeds 2184, the pool only
  when it exceeds 16384.
- **NVFP4** (`kv_cache_qat`): the sparse layers attend keys and values rounded to NVFP4 (new op `RoundNvfp4`: E2M1 with one E4M3 scale per
  16 values, as transformers' `nvfp4_fake_quantize`). They also score with rounded queries and keys. The indexer's own cache keeps key head 0
  as [rounded | raw] rows (`IndexerTopK` `nvfp4`), so that block means are taken over the raw keys and then rounded, as in transformers and
  training. llama.cpp averages the rounded keys, and its commit message notes this deviation.
- **Shared KV**: `kv_source_layers` (GGUF `attention.kv_source_map`) uses the decoder's `attention.kv_source_layers`. The indexer cache is
  shared the same way, and the HF checkpoint's unused k / v projections of those layers are dropped.

Verification:
- **Tiny checkpoints** (`tools/mk_tiny_kolibri11.py`, transformers main):
  - `tiny-random-kolibri1_1` uses small budgets: top 4 plus 2 sink and 4 latest positions, and pools of 4 blocks of 4, so rows beyond the
    10th are sparse and rows beyond the 16th are pooled. It has two pool layers, reindexers and a layer reading another layer's keys. It
    matches transformers (24 greedy ids and prompt logits).
  - Its GGUF (`tools/convert_tiny_kolibri11_gguf.py`, adding `attention.indexer.sink_tokens` / `local_tokens`, which llama.cpp fixes at
    8 / 128) matches the same ids.
  - `tiny-random-kolibri1_1-llamacpp` uses llama.cpp's constants and a 237-token prompt. Its HF checkpoint and its PR-converter GGUF match
    transformers and llama.cpp PR 32891, which agree with each other.
  - All of this is on the CPU (`LlamaCppAdditionsFamilyCases`). Batched decoding equals single-sequence decoding
    (`ExtendedFamilyServingTests`).
- **llama.cpp setting**: llama.cpp's CPU flash attention rounds the queries to f16, which the NVFP4 rounding amplifies to different ids, so
  references use `tools/llamacpp_greedy.c` with `LLAMA_GREEDY_FA=0`.
- **Real model, CPU**: Kolibri-1.1-IQ2_XXS-GSQ-RCO (18.9 GB, 16.6 tok/s on the EPYC 7663) against llama.cpp PR 32891:
  - A 62-token chat prompt (dense regime) matches for 30 tokens, up to a 0.074 near tie; llama.cpp uses 8-bit activations on the CPU.
  - A 3442-token prompt (sparse selection) matches all 48 tokens.
  - A 19913-token prompt (pools of blocks) matches all 32 tokens; its smallest margin is 0.06. On the CPU, Sharplight takes 5 min and
    llama.cpp without flash attention 17 min.
- **GPU** (#259, RTX 4090, CUDA and Vulkan):
  - The kernels compile to SPIR-V, CUDA C++, Metal and PTX (`IndexerKernelCodeTests`, `IndexerCodeTests`, `Nvfp4Tests`, `Nvfp4CodeTests`).
  - The oracle tests pass on both providers: `Nvfp4Tests.MatchesTheCpu`, `SparseAttentionTests.IndexerTopKPoolAndForcedAcrossSteps` and the
    older `IndexerTopKGroupsAcrossSteps` / `IndexerTopKAcrossSteps`.
  - The four tiny family cases match transformers on CUDA and on Vulkan (`FamilyGenerationTests`).
  - Batched decoding equals single-sequence decoding on Vulkan (`ExtendedFamilyServingTests`), with the f16 matrix units off for these two
    models. The f16 GEMMs of prompt-sized passes move a few of the tiny model's values across an NVFP4 rounding step, and its indexer picks
    then flip. A 37-row prompt pass is then 1.2 logits off token-by-token decoding, and 1e-3 off with f32 GEMMs. The two runs split the
    prompts into different rows per pass, so only f32 GEMMs make the comparison a check of the multi-sequence and paged indexer kernels.
  - The DeepSeek-V4 / V4.1, MiniMax-M3, GLM-5.3-Flash, DSA (DeepSeek-V3.2, GLM-MoE-DSA) and Hy-v4 cases present on fedora-ws still pass
    on both providers. Their sparse-regime tiny models (`*-sparse`) and the Kimi K3 / K3.1 ones are on no machine of the swarm, so those
    cases were skipped.
- **Real model, GPU**: Kolibri-1.1-IQ2_XXS on one RTX 4090 (24 GB; 17.8 GiB weights and state at a 4K context, 18.1 GiB at 32K):
  - Decoding runs at 152 tok/s on CUDA at a 73-token prompt, 116 tok/s at 3395 tokens and 105 tok/s at 23335 tokens.
  - Vulkan decodes at 107 tok/s at 3395 tokens and 84 tok/s at 23335 tokens.
  - A 23335-token prompt takes 7.6 s on CUDA and 11.6 s on Vulkan, and 535 s on the CPU (Ryzen 9 7950X, shared).
  - The reference is the CPU trace, which matched llama.cpp PR 32891 above. Each GPU run is fed the CPU's 48 ids (`SHARPLIGHT_TRACE_IDS`) and
    its top token compared with the CPU's at every step:

    | Prompt | Regime | CUDA top = CPU | Vulkan top = CPU | Largest deficit of the CPU's token |
    |---|---|---|---|---|
    | 73 tokens | dense | 46 / 48 | 47 / 48 | 0.24 |
    | 3395 tokens | sparse selection | 47 / 48 | 47 / 48 | 0.06 |
    | 23335 tokens | pools of blocks | 47 / 48 | 45 / 48 | 0.24 |

  - Free-running, CUDA and Vulkan give the same 31 tokens at 23335 tokens and leave the CPU together at a step where the CPU's own margin is
    0.057. The other free-running divergences are at margins of 0.02 to 0.24 too. These are near ties of a 2-bit model: the CPU uses 8-bit
    activations, the GPUs f16 GEMMs.
  - The llama.cpp PR was not built on fedora-ws, so the GPU runs are compared with the CPU trace only. The traces are in the artifact
    `reports/kolibri11-gpu-issue-259.tar.gz`.
- **Assets**: the tiny assets are the artifact `models/tiny-kolibri11-issue-192.tar.gz` (extract into `~/models`).

## 38. DeBERTa-v2 / v3 encoders (2026-11-29, issue #196)

HF `deberta-v2` (DeBERTa-v2 / v3 and their fine-tunes) imports into the canonical `encoder` (`DebertaV2HfMapping`):

- **Disentangled attention** (`DisentangledPositions`): the c2p / p2c terms use the shared `rel_embeddings` after their LayerNorm
  (`norm_rel_ebd`), projected by the layer's key / query projection (`share_att_key`) or by `pos_key_proj` / `pos_query_proj`. They use
  exact distances or log `position_buckets` (`make_log_bucket_position` in float32, checked for every distance up to ±1024), and the scale
  1 / √(d · (1 + terms)). The projected tables do not depend on the tokens, so they are computed on the host once per load (derived f32
  weights `layers.{i}.attention.relative_{keys,queries}`). Each pass multiplies its q / k rows with them (`MatMulId`, the head as the
  expert) into a [T, H, 2 · 2 span] bias. The `Attention` op adds the bias by distance through the `disentangled_index` column table
  (`DisentangledAttention`): the CPU AttentionOp (not the tiled path) and the GPUs' per-(head, query) kernel (`DIS_BIAS`) do this.
  There is no flash-kernel path yet.
- **Heads**: `…ForSequenceClassification` (ContextPooler with `pooler_hidden_act` → `classifier.pre` / `.out`, the `classify` graph, so
  `TextRerankerClient` scores pairs) and `…ForTokenClassification` (`token_classifier`, the new `classify_tokens` graph, per-row
  logits). `id2label` goes into `classifier.labels`. `embed_proj` (embedding_size below hidden_size, EdgeCoder) is the
  `token_embedding_projection`.
- **Tokenizer**: tokenizer.json Unigram with the `Strip` normalizer (`tokenizer.strip_whitespace`) and NFC (`tokenizer.unicode_normalization`).
  Checkpoints with only `spm.model` (microsoft/deberta-v3-base, -xsmall) get the tokenizer.json that transformers 5's DebertaV2Tokenizer
  builds (`HfTokenizerTranslator.DebertaSpm.cs`). `split_by_punct` (#276) adds the `Punctuation` (isolated) pre-tokenizer before Metaspace;
  the unigram tokenizer isolates ASCII punctuation and Unicode P* characters (`tokenizer.split_punctuation`), and with Metaspace's prepend
  scheme "first" (`add_prefix_space` false) only a segment's first piece gets the ▁ (`tokenizer.space_prefix_scheme`). A tokenizer.json
  with such a `Punctuation` step imports the same way.
- **Convolution layer** (#276, DeBERTa-v2 xlarge / xxlarge and their fine-tunes): `encoder.conv` (Conv1d over the embedding output,
  `conv_act`, residual with layer 0's output, LayerNorm) becomes `conv.weight` (the [H, H, K] weight read as [H, H·K]), `conv.bias`,
  `conv_norm`, keys `encoder.conv.kernel_size` / `encoder.conv.activation`. The encoder builds it after layer 0 from K gathers of the
  embedding rows at offsets −pad .. +pad within each packed sequence (rows outside it zeroed: the zero padding at a sequence's ends), one
  [T, H·K] matmul. Odd kernels with `conv_groups` 1 only (every published checkpoint).
- **Not supported**: attention_head_size ≠ hidden / heads; even `conv_kernel_size` or `conv_groups` > 1. GLiNER (span heads on
  DeBERTa-v3 backbones) is section 44. microsoft/deberta-v2-xlarge's legacy (non-zip) `pytorch_model.bin` of 1.7 GB trips the 1 GiB pickle
  limit (#772): convert it to safetensors (`torch.load` + `safetensors.torch.save_file`) until then.

Verification (`DebertaTests`, references from `tests/Sharplight.Embeddings.Tests/Fixtures/make_deberta_reference.py`, transformers 5.24.1;
all sequences of a model packed into one pass). The GPU column runs on llvmpipe (#196), then on an RTX 4090 with NVIDIA Vulkan
(`SHARPLIGHT_VK_DEVICES=<index>`, driver 610.57) and CUDA (`SHARPLIGHT_TEST_PROVIDER=cuda`; the test's `vulkan` rows are the GPU under test), #273:

| Model | Check | CPU | llvmpipe | RTX 4090 Vulkan | RTX 4090 CUDA |
|---|---|---|---|---|---|
| microsoft/deberta-v3-base (spm.model only) | 7 texts, tokens identical; last hidden states, max rel. error | 9.7e-6 | 8.3e-4 | 7.6e-4 | 7.1e-4 |
| microsoft/deberta-v3-xsmall | as above | 3.2e-6 | 6.6e-4 | 8.1e-4 | 6.9e-4 |
| knowledgator/EdgeCoder-31M (buckets 512, embed_proj) | as above (min cos on the GPUs 0.999996 / 0.999998) | 3.8e-6 | 3.1e-3 | 4.5e-3 | 2.8e-3 |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | NLI pair logits, max abs. error, same labels | 5.3e-6 | 9.3e-4 | 2.4e-3 | 1.8e-3 |
| tiny random (v3 classifier, v2 token classifier with exact distances / pos_k / pos_q / position_biased_input, c2p only) | logits / rows | ≤ 1.5e-6 | ≤ 1e-3 | ≤ 9.6e-4 | ≤ 9.6e-4 |
| microsoft/deberta-v2-xlarge (conv layer, kernel 3, gelu; safetensors converted from the .bin), #276 | as above | 2.8e-5 | 1.5e-5 | | |
| tiny random conv (kernel 3 gelu with spm-only split_by_punct; kernel 5 tanh token classifier with a split_by_punct tokenizer.json, prepend "first"), #276 | rows / logits, tokens identical | ≤ 2.9e-6 | ≤ 2.7e-6 | | |

No kernel or lowering errors were found on the NVIDIA GPUs: the `DIS_BIAS` path of the per-(head, query) kernel passes on SPIR-V and NVRTC
with no changes, and the f16 GEMMs leave EdgeCoder well inside the limits (rows cos > 0.9999, rel. error < 1e-2; logits < 2e-2). The CPU rows
of a run can fail with "Model does not fit ... has no room" when the shared host is low on MemAvailable (other jobs' processes); that comes
from the placement planner's RAM budget, not from DeBERTa.
microsoft/deberta-v3-base / -xsmall ship only `pytorch_model.bin` (loaded directly); download with `hf download ... --exclude` once per pattern.

The catalog lists the two backbones (`deberta-v3-base`, `edgecoder-31m`, level partial: feature extractors, not trained sentence
embeddings). The task clients over `classify` / `classify_tokens` and the NLI classifier's catalog entry came with #274 (section 39).

## 39. Text, zero-shot and token classification (2026-11-29, issue #274)

Task clients over the encoders' classifier heads (`Sharplight.Llm.Classification`, docs/api-overview.md section 5):

- **Kinds**: `text-classification` (`ITextClassifier`), `zero-shot-classification` (`IZeroShotTextClassifier`, NLI heads with an "entailment"
  label), `token-classification` (`ITokenClassifier`). Encoders import as `text-generation`, so the factories serve that kind too; a decoder's
  `classify` graph (vocabulary logits) is not a classifier.
- **Heads**: `*ForSequenceClassification` of bert / roberta / xlm-roberta / deberta-v2 / modernbert (the `classify` graph, as before) and now
  `*ForTokenClassification` of all of them: BERT / RoBERTa's `classifier` becomes `token_classifier` (EncoderAdapter), ModernBERT's
  `head` (dense, `classifier_activation`, norm) + `classifier` become `token_classifier.pre` / `.pre_norm` / `token_classifier`
  (`TokenClassifierHead` on every row after the final norm, decoder adapter). `id2label` → `classifier.labels` for every architecture
  (`HfClassifierLabels`); `problem_type` multi_label_classification → `classifier.activation` sigmoid.
- **Scores** follow the transformers pipelines: text classification softmax, sigmoid for one label or multi-label (`function_to_apply`);
  zero-shot `entailment_id` = the first label starting with "entail", contradiction = label 0 (or the last when entailment is 0), the text
  truncated `only_first`; token classification softmax per token, `aggregate` / `aggregate_words` / `group_entities` reproduced
  (`TokenEntityAggregation`).
- **Offsets**: the tokenizers have no offset mapping, so `TokenOffsets` finds each token's decoded text in the input in order (case and
  combining marks ignored for uncased vocabularies, unknown / byte pieces share the gap between their neighbours). Spans never include
  the leading space (transformers keeps it for tokenizers with `trim_offsets` false, ModernBERT). Entity `Text` is the input slice, not
  the tokenizer's detokenized string (lowercase for uncased models in transformers). Subwords: WordPiece `##`, else no space before the token.
- **Long texts**: token classification reads consecutive windows of the model's length (no stride); text classification truncates
  (longest-first for pairs).

Verification (`ClassificationTests`, references from `tests/Sharplight.Embeddings.Tests/Fixtures/make_classification_reference.py`,
transformers 5.24.1). The GPU columns are llvmpipe Vulkan (#274), then an RTX PRO 6000 Blackwell (driver 610.57.04) with NVIDIA Vulkan
(`SHARPLIGHT_VK_DEVICES=<index>`) and CUDA (`SHARPLIGHT_TEST_PROVIDER=cuda`; the test's `vulkan` rows are the GPU under test), #281:

| Model | Check | CPU | llvmpipe | RTX PRO 6000 Vulkan | RTX PRO 6000 CUDA |
|---|---|---|---|---|---|
| tiny random BERT token classifier (HF; CPU also `.slm`) | 6 texts: tokens and offsets identical; per-token logits, max abs. error | ≤ 4.5e-6 | ≤ 3.7e-6 | 2.3e-3 | 2.3e-3 |
| tiny random RoBERTa token classifier (HF) | as above | ≤ 4.5e-6 | ≤ 3.7e-6 | 2.6e-3 | 2.6e-3 |
| tiny random ModernBERT token classifier (HF; CPU also `.slm`) | as above | ≤ 4.5e-6 | ≤ 3.7e-6 | 7.4e-3 | 7.4e-3 |
| Babelscape/wikineural-multilingual-ner | as above (logits up to 11.8) | 1.1e-5 | 8.6e-6 | 2.2e-3 | 2.5e-3 |
| | entities equal to the pipeline (CPU: none / simple / first / average / max; GPU: simple / first); scores, max abs. error | 1.8e-7 | < 2e-3 (limit) | 3.8e-5 | 3.7e-5 |
| SamLowe/roberta-base-go_emotions (28 labels, multi-label) | text-classification pipeline scores, max abs. error | 1.2e-6 | 7.2e-7 | 2.0e-4 | 4.8e-4 |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | zero-shot pipeline scores (single- and multi-label), max abs. error | 5.6e-6 | 2.2e-6 | 2.3e-4 | 2.7e-4 |

All 22 tests pass on both NVIDIA providers, no test skipped, limits unchanged (GPU: logits 2e-2 relative to the largest, entity scores 2e-3,
class scores 5e-3). DeBERTa runs on the `fa` flash kernel (#275); the per-(head, query) kernel (`SHARPLIGHT_ATTN_DIS_FLASH=0`)
passes too, with 6.5e-4 (Vulkan) / 4.8e-4 (CUDA). `DebertaTests` pair logits of the same model: 8.8e-4 / 2.3e-3.

HTTP: `/v1/classify`, `/v1/classify/zero-shot`, `/v1/classify/tokens` (`ClassificationApi`); Studio: *Text* → *Classify*.

## 40. GigaAM-v4 (2026-11-29, issue #195)

ai-sage/GigaAM-v4 (MIT, released 2026-11-26) is a Russian-first ASR model with English support: a **Zapformer** encoder (not the
conformer of GigaAM-v3) and two heads, `e2e` (punctuated, cased text) and `raw` (normalized text). The main revision has RNN-T heads
with SentencePiece tokenizers, the `ctc` branch CTC heads over characters. The HF layout is remote code (`model_type: gigaam`,
`GigaAMModel`, a Hydra tree under `cfg`); `GigaAmHfMapping` reads the configuration and tensors without running the code and maps
to `conformer_asr` with `encoder.type` "zapformer" (`ZapformerEncoder`, behind `ISpeechEncoderGraph` beside `ConformerEncoder`).

- **Front end**: torchaudio's log-mel spectrogram (n_fft 320, hop 160, periodic Hann, HTK filters 0-8 kHz, 64 bins, frames not
  centered, ln(max(mel, 1e-9)), no normalization): `audio.center` / `audio.drop_last_frame` are new `SpeechRecognitionDescription`
  keys (default true, NeMo's behaviour); the filter bank is the `feature-extractor/mel-filters` attachment.
- **Encoder**: a causal convolution front end (three 3×3 convolutions, two of stride 2, and a ConvNeXt block), then stacks of
  Zapformer layers (v4: 4 / 11 / 4 layers at widths 768 / 1024 / 768, the middle stack at half rate): gated attention with rotary
  positions from the checkpoint's own tables, a gated depthwise convolution module with a learned mean term, two feed-forwards,
  each layer ending in `rmsnorm(x + 0.25 · (h − x))`; every stack adds back a weighted sum of its layers' outputs through its
  (orthogonal, rescaled) projection; a scaled RMS norm ends the encoder. Inference is full-context (the checkpoint is dual-mode; its
  chunked streaming mode is not implemented). Windows of up to 30 s, as GigaAM's `transcribe`.
- **Heads**: the e2e head only (RNN-T: one-layer LSTM prediction network and joint; CTC: a kernel-1 convolution); blank is the last
  class. The `raw` head, the VAD model (`vad.safetensors`) and the long-form VAD segmentation of GigaAM's `transcribe_longform` are
  not imported (long recordings go window by window).
- **Rejected** with a message: streaming-only encoders. GigaAM-v3's conformer encoder is section 41; language-conditioned encoders
  (GigaAM-Multilingual-v2) are supported since 40.1.

Parity on the CPU against the remote code in float32 (fixtures `tests/Sharplight.Speech.Tests/tools/make_gigaam_fixtures.py`, venv
`~/venvs/gigaam` on fedora-ws) on jfk.wav, the 29 s LibriSpeech recording and GigaAM's Russian example (11 s), one window each:

| Check | GigaAM-v4 (RNN-T, 180301a) | GigaAM-v4-ctc (5b81216) |
|---|---|---|
| log-mel features (max abs error, values up to 21) | 9e-5 - 3.5e-3 (jfk's silent start: ln of tiny mels) | same front end |
| encoder output (max abs error, values up to 4-6) | 6e-6 - 9e-6 | 4e-5 - 1.7e-4 |
| greedy e2e ids and text | identical on all three clips | identical on all three clips |
| `.slm` package transcribes like its source | yes | yes |

GPUs (#271, RTX PRO 6000 Blackwell, Vulkan and CUDA): greedy e2e ids and text are identical on all three clips for both revisions. Encoder
max abs error (values up to 4-6; the same three clips):

| Encoder run | v4 (RNN-T) Vulkan / CUDA | v4-ctc Vulkan / CUDA |
|---|---|---|
| default (f16 weights → tensor-core GEMMs with f16 activations) | 1.1e-3 - 1.5e-3 / 1.2e-3 - 1.7e-3 | 1.0e-2 - 0.114 / 9.3e-3 - 0.147 |
| `matrix_f16` disabled (f32 products) | 2.9e-6 - 4.8e-6 / 3.0e-6 - 4.3e-6 | 5.8e-5 - 7.0e-5 / 4.4e-5 - 1.1e-4 |

The drift of the CTC revision (up to 3.1 % of the largest value, on the 29 s clip) comes from the f16 GEMM activations, which it amplifies far
more than the RNN-T revision; the graph itself is as exact as the CPU's. **Decision (#455):** the
Zapformer's matmuls are not marked `f32_activations`. Callers who want f32-accurate encoder values use the existing `MatrixPrecision.Full`
(`TaskLoadOptions`, hosting `matrixPrecision`, CLI `--matrix-precision`), which runs the 16-bit weights on the split-f16 GEMM on both providers; CUDA's
native f16 GEMM stands back there, so it needs no rule of its own. The measurements (RTX PRO 6000, CTC revision; encoder pass ms is the mean of 50):

| | Vulkan error | Vulkan 11 s (jfk) / 29 s pass | CUDA error | CUDA 11 s (jfk) / 29 s pass |
|---|---|---|---|---|
| default | 1.0e-2 - 0.114 | 4.9 / 9.0 ms | 9.3e-3 - 0.147 | 7.9 / 8.2 ms |
| all matmuls marked, native f16 GEMM still serving them (as #420) | 4.9e-5 - 8.6e-5 | 5.8 / 12.2 ms | 5.9e-3 - 4.7e-2 | 7.9 / 9.0 ms |
| all matmuls marked, native f16 GEMM refusing them | same | same | 3.9e-5 - 7.1e-5 | 6.9 / 11.9 ms |
| `MatrixPrecision.Full` | 4.9e-5 - 8.6e-5 | 5.7 / 12.5 ms | 3.9e-5 - 7.1e-5 | 6.8 / 11.9 ms |

- Text: 100 variants of each of jfk, LibriSpeech, the Russian example and the German clip (the clean clip, then white noise at 5 - 27.5 dB SNR,
  random gain; 400 per revision and provider). Against `Full` the default changes 3 of 400 CTC texts per provider (one character each) and
  1 (Vulkan) / 3 (CUDA) of 400 RNN-T texts; the character error rate against the clean clip's text is the same (CTC 4.243 % vs 4.244 %,
  RNN-T 6.309 / 6.317 % vs 6.308 %). `Full` gives identical texts on Vulkan and CUDA for all 800.
- Cost end to end (features, encoder, decoding; median): CTC 29 s window 13.7 → 17.4 ms (Vulkan) and 13.3 → 16.3 ms (CUDA), 11 s window
  6.9 → 7.8 and 10.0 → 8.8 ms; RNN-T 29 s 74.1 → 74.5 and 45.9 → 49.8 ms. A mark would also take int8 activations away from q8 packages.
- A partial mark does not help: the drift comes from everywhere. On the 29 s clip (0.114 unmarked), marking only one group of projections
  leaves 0.028 (attention `o`) to 0.14 (both feed-forwards), whichever group it is.
- The native f16 GEMM also serves marked products whose plan is the f32 SIMT GEMM (grids too small for the split form, here attention `o`
  and the convolution module's `out`), so gating it by `SplitActivationsOnly` alone is not enough; on CUDA's 11 s window it is slower than
  the GEMMs it replaces (default precision 7.9 → 6.2 ms without it, from 600 rows it wins), a threshold question of its own (#559).

`EncoderMatchesReference` therefore keeps 5e-2 for the CTC revision on GPUs (5e-3 for the other GigaAM checkpoints, #278);
`GpuEncoderMatchesReferenceAtFullPrecision` and
`GpuEncoderMatchesReferenceWithF32Products` check 1e-4 relative. #278 repeated it on CUDA on an RTX PRO 4500 Blackwell: ids and text identical
on all clips, encoder 1.1e-3 - 1.3e-3 (v4) and 9.3e-3 - 4.4e-2 (v4-ctc) at the default precision, 3.0e-6 - 5.2e-6 and 3.9e-5 - 1.4e-4 with f32
products; the `.slm` packages of v4, v4-ctc and Multilingual-v2 transcribe jfk like their sources on CUDA too.
Tests: `GigaAmParityTests`, `SpeechPackageTests.OtherFamiliesPackageAndTranscribeLikeTheirSources` (CPU and GPU rows). Catalog:
`gigaam-v4`, `gigaam-v4-ctc` (pinned revisions).

### 40.1 GigaAM-Multilingual-v2 (2026-11-29, issue #270)

ai-sage/GigaAM-Multilingual-v2 (MIT, 21 languages, revision c9d7aee, f16 safetensors, 1.6 GB) has the same Zapformer encoder (three
stacks: 7 / 12 / 6 layers at 1024 / 1280 / 1024, the middle one at half rate with a kernel-3 convolution module, head dims 64) and
RNN-T heads (e2e vocabulary 4026 + blank, `max_symbols_per_step` 3), plus `cfg.language_conditioning`:

- **Language prompt**: a tag becomes the release's normalized slot vector over 32 slots ("auto" = 0, then the configured languages
  ru, en, kk, ... from 1; "kz" is an alias of "kk"; a mix such as "ru-en" averages its slots). `GigaAmHfMapping` writes it as the
  encoder's language prompt (`prompt.count`, `prompt.default_id` from `default_tag`, null → auto as in the release,
  `prompt.dictionary`, `prompt.mix`); `SpeechEncoder.SelectLanguage` fills the `prompt` input from `SpeechRecognitionOptions.Language`
  (parts separated by '-', '+' or ','), and unknown languages throw `NotSupportedException` (the release's `unknown_policy` "raise").
- **Encoder**: `embedding = prompt · language_embedding` (inside the encode graph); FiLM after the layers `every_n` 4 picks (3, 7, ...,
  23, counted across the stacks): `h · (1 + γ) + β` with `[γ, β] = Linear(128 → 2·width)(embedding)`, before the layer enters its
  stack's weighted sum and the next layer; after the output norm the late fusion `x + MLP([x, embedding])` (Linear(1152 → 2048), ReLU,
  Linear(2048 → 1024)), whose first layer is split into the rows' and the language's columns (`ZapformerEncoder`).
- **Tokenizer**: the e2e SentencePiece model declares its punctuation and a bare "▁" word separator as user-defined pieces (no
  dummy prefix); SentencePiece decodes them like normal pieces, so the import stores them as normal ones.

Parity against the remote code in float32 (`make_gigaam_fixtures.py ... <wav>@<language>`), one window each, e2e head:

| Clip @ language | encoder max abs error, CPU / Vulkan llvmpipe (values up to 3-5) | greedy e2e ids and text (both) |
|---|---|---|
| jfk @ en | 1.7e-5 / 2.4e-5 | identical |
| jfk @ ru-en (mix) | 4.0e-5 / 5.6e-5 | identical |
| gigaam-example-ru @ ru | 1.9e-5 / 1.8e-5 | identical |
| librivox-rotkaeppchen-de @ de | 1.6e-5 / 1.4e-5 | identical ("so wohl stand") |
| librivox-rotkaeppchen-de @ auto | 1.0e-5 / 1.4e-5 | identical ("so wohlstand": the language changes the text) |

The German clip is 12 s from 0:25 of LibriVox's *Ausgewählte Märchen der Brüder Grimm*, *Rotkäppchen* (public domain,
archive.org `maerchen_grimm_1406_librivox`, `grimm_10_rotkaeppchen_64kb.mp3`, `ffmpeg -ss 25 -t 12 -ac 1 -ar 16000`) in
`~/models/audio/librivox-rotkaeppchen-de.wav` (artifact `audio/librivox-rotkaeppchen-de-issue-270.wav`). Vulkan ran on llvmpipe
(`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`, f32 GEMMs).

CUDA (#278, RTX PRO 4500 Blackwell): greedy e2e ids and text identical on all five cases. Encoder max abs error at the default precision
(f16 GEMM activations) 2.3e-3 - 2.5e-3, jfk @ ru-en 4.4e-3 (1.2e-3 of the largest value; an RTX 4090 on Vulkan gave up to 2.1e-3 relative in
the #270 review), with `matrix_f16` disabled 6.5e-6 - 1.7e-5; the GPU bound of `EncoderMatchesReference` is 5e-3 relative.

Vulkan (#489, RTX PRO 6000 Blackwell, driver 610.57): greedy e2e ids and text identical on all five cases, and the `.slm` package transcribes
jfk like its source. Encoder max abs error at the default precision 2.4e-3 - 5.1e-3 (at most 1.4e-3 of the largest value, jfk @ ru-en), with
`matrix_f16` disabled 6.6e-6 - 2.1e-5, with `MatrixPrecision.Full` 1.1e-5 - 3.0e-5. Tests: `GigaAmParityTests` (also `UnknownLanguageIsRejected`: "ja" throws,
"kz" decodes like "kk"), `SpeechPackageTests.OtherFamiliesPackageAndTranscribeLikeTheirSources`. Catalog: `gigaam-multilingual-v2`.

## 41. GigaAM-v3 (2026-11-29, issue #279)

ai-sage/GigaAM-v3 (MIT, 2025-11-19) is GigaAM's conformer generation: one head per revision, `e2e_rnnt` (= `main`) and `e2e_ctc`
(punctuated, cased text, SentencePiece) and `rnnt` / `ctc` (normalized lower-case Russian characters). The weights are `pytorch_model.bin`
in f16 (read through the restricted unpickler, matrices kept as f16, vectors widened); the Hydra tree sits under `cfg.model.cfg`, the head and
its decoding under `head` / `decoding` (v4: `heads.e2e` / `decodings.e2e`). `GigaAmHfMapping` (`GigaAmHfMapping.Conformer.cs`) maps it to
`conformer_asr` with the FastConformer encoder (`ConformerEncoder`), which got two switches for it:

- `encoder.subsampling.type` "conv1d": GigaAM's `StridingSubsampling` is log₂(factor) 1-D convolutions over time (kernel 5, stride 2, padding 2,
  the mel bins as input channels, ReLU after each) whose last output is the encoder width, no projection. They run as `SequenceConv2d` over
  [T, C, 1] with a kernel width of 1.
- `encoder.attention.position` "rotary": GigaAM rotates the LayerNorm output per head (rotated halves, base `pos_emb_max_len` = 5000, head
  size 48) **before** the query and key projections; the values come from the unrotated input, then plain softmax attention.

The rest is the conformer layer as in NeMo (half-step feed-forwards, LayerNorm in the convolution module: `conv_norm_type` "layer_norm",
kernel 5; batch norm maps too). Front end as v4's (uncentered torchaudio log-mel), except that the checkpoints store the filter bank
and the periodic Hann window as **bf16-rounded** buffers, which the remote code uses as they are (up to 2e-3 off the exact values, 1-7
log units on quiet frames): the mapping rounds both the same way and ships the window as the new optional `feature-extractor/window`
attachment (`ModelComponentAttachments.Window`, read by `LogMelSpectrogram`). Windows of up to 30 s (the release's `transcribe` stops at
25 s and segments longer audio with pyannote's VAD, which is not imported). Rejected with a message: `rel_pos` attention and `conv2d`
subsampling (older GigaAM releases; GigaAM-v3 uses neither).

Parity on the CPU against the remote code in float32 (fixtures `tests/Sharplight.Speech.Tests/tools/make_gigaam_v3_fixtures.py`, which
repeats the release's greedy loops to keep the ids; venv `~/venvs/gigaam` on 68a2a82ba96a: torch 2.15 CPU, torchaudio 2.11, transformers
4.57, omegaconf, hydra-core, sentencepiece, plus an empty `pyannote` package so the remote code's import check passes) on GigaAM's Russian
example, jfk.wav and the 29 s LibriSpeech recording, one window each:

| Check | e2e_rnnt (7655ad7) | e2e_ctc (cec030b) | rnnt (c7f128b) | ctc (15ef3b5) |
|---|---|---|---|---|
| log-mel features (max abs error, values up to 21) | 4.4e-5 - 3.2e-4 | same front end | same | same |
| encoder output (max abs error, values up to 1.2-2.4) | 2.9e-6 - 5.3e-6 | 3.6e-6 - 2.1e-5 | 2.3e-6 - 3.4e-6 | 1.7e-6 - 1.9e-5 |
| greedy ids and text | identical on all three clips | identical | identical | identical |
| `.slm` package (window attachment kept), Russian example | identical | - | - | identical |

The models are Russian: the English clips give phonetic guesses (Cyrillic for the raw revisions; the raw RNN-T emits nothing for the
LibriSpeech recording), still token-exact.

CUDA (#278, RTX PRO 4500 Blackwell): greedy ids and text identical on all three clips for all four revisions. Encoder max abs error:

| Encoder run on CUDA | e2e_rnnt | e2e_ctc | rnnt | ctc |
|---|---|---|---|---|
| default (f16 GEMM activations) | 7.6e-4 - 1.1e-3 | 9.2e-4 - 4.8e-3 | 5.8e-4 - 8.7e-4 | 1.2e-3 - 2.3e-3 |
| `matrix_f16` disabled (f32 products) | 2.3e-6 - 4.0e-6 | 4.2e-6 - 1.6e-5 | 1.9e-6 - 3.6e-6 | 3.2e-6 - 2.0e-5 |

As with v4-ctc, the CTC revisions amplify the f16 activations most (up to 2.0e-3 of the largest value): `EncoderMatchesReference` allows
5e-3 relative on GPUs, `GpuEncoderMatchesReferenceWithF32Products` 1e-4.

Vulkan (#489, RTX PRO 6000 Blackwell, driver 610.57): greedy ids and text identical on all three clips for all four revisions. Encoder max
abs error:

| Encoder run on Vulkan | e2e_rnnt | e2e_ctc | rnnt | ctc |
|---|---|---|---|---|
| default (f16 GEMM activations) | 8.1e-4 - 9.7e-4 | 1.1e-3 - 1.9e-3 | 5.4e-4 - 9.3e-4 | 7.6e-4 - 4.4e-3 |
| `matrix_f16` disabled (f32 products) | 3.4e-6 - 9.6e-6 | 6.0e-6 - 7.3e-5 | 2.7e-6 - 5.9e-6 | 4.5e-6 - 8.6e-5 |

The 29 s LibriSpeech recording on the ctc revision is the closest to both bounds: 3.8e-3 and 7.3e-5 of the largest value (that revision's other
clips at most 9.1e-4 and 8.4e-6). Tests: `GigaAmV3ParityTests`. Catalog: `gigaam-v3`, `gigaam-v3-e2e-ctc`, `gigaam-v3-rnnt`, `gigaam-v3-ctc` (pinned revisions).

## 42. 3D: VGGT multi-view reconstruction (2026-11-30, issue #229)

The first multi-view `3d-generation` model. `facebook/VGGT-1B` (CC BY-NC 4.0; `facebook/VGGT-1B-Commercial` is gated behind Meta's licence form and has the same
layout, so the mapping takes it too, untested here) as downloaded: `config.json` (the hub mixin's `img_size` / `patch_size` / `embed_dim`, no model type) and
`model.safetensors` (f32, 5.0 GB).

| Model | Import | Kind | Status | Parity |
|---|---|---|---|---|
| VGGT-1B (DINOv2 ViT-L/14 with 4 registers per view, its position table resampled to the view grid (bicubic, antialiased, exact size); 24 pairs of frame / global attention blocks (2-D RoPE base 100 with the special tokens at (0, 0), q / k LayerNorm, LayerScale) over camera + 4 register + patch tokens per view, the first view's own special tokens; camera head: 4 trunk blocks over the views' camera tokens, adaLN modulation from the embedded encoding, 4 refinement iterations; two DPT heads (features 256, layers 4 / 11 / 17 / 23 of the concatenated frame / global tokens, UV position embeddings with the image's aspect ratio) for depth and the world point map) | `VggtHfMapping` (`Sharplight.Import.HuggingFace`; the config is recognized by its three keys, `HfConfig.ModelType` → `vggt`; the tracking head too since #448), canonical `vggt` (`VggtAdapter`) | 3d-generation | supported: `ISceneReconstructor.ReconstructAsync` (also an `IMeshGenerator`) with 1-32 views (`MeshGenerationRequest.Images`) → per view depth, depth confidence, world points, point confidence and the camera (`CameraParameters`: OpenCV [R \| t], focal lengths, pose encoding), plus a coloured point cloud (`Mesh3D` without triangles); options `ConfidencePercentile` (default 50), `PointSource` (depth + cameras, default, or the point map), `ViewFit` (crop, default, or pad); query-point tracks (`MeshGenerationRequest.TrackQueries` → `SceneReconstruction.Tracks`, #448) | 2 / 4 kitchen views (518 x 350, crop) and 3 fern views (518 x 518, pad) against the authors' code in float32 (`tools/vggt-reference.py`): pose encodings within 1.5e-6, depth 2.4e-6 and world points 1.6e-5 relative rms, confidences ≤ 8.4e-6; CUDA (RTX PRO 4500), Vulkan (RTX PRO 6000) and CPU alike, also from an `.slm` and from the PNGs through the public API |

- **Graph** (`ReconstructionGraphs.Reconstruct`): one graph over all views, built for the view count and image size (adapter dimensions `views`, `height`,
  `width`; the stored graph is 2 x 518 x 518, others are rebuilt through `TaskModel.DefinitionFor`, the last one stays compiled). Frame attention is the
  batched form of `Attention` (`sequence_rows` = tokens per view), global attention one pass over all views. The heads' activations (exp, inverse log,
  1 + exp, the fields of view's ReLU) and the camera decoding (quaternion x, y, z, w → R; f = (side / 2) / tan(fov / 2), principal point at the centre)
  run on the host. The residual units of VGGT's DPT fusion use an in-place ReLU, so their skip adds the rectified input (DA3's does not).
- **Input preparation** (`MultiViewPreparation`) follows `load_and_preprocess_images`: Pillow bicubic resize (width 518, height to a multiple of 14 by
  Python's rounding; with pad the longer side 518), centre crop to 518 (crop) or white padding to the square (pad), views of different sizes padded
  with white to the largest. Against the reference's tensors at most 1 / 255 in 0.01 % of the values (Pillow's rounding).
- **Point cloud**: every pixel of every view whose confidence reaches the percentile over all views (numpy's linear percentile, plus > 1e-5 as the demo
  filters), unprojected from depth with its camera (VGGT's more accurate branch) or taken from the point map, coloured from the prepared view, turned from
  OpenCV axes to +Y up ((x, y, z) → (x, −y, −z)); the per-view maps keep OpenCV axes with the first camera as the world frame.
- **Speed** (RTX PRO 4500, compiled, 4 views of 518 x 350): 0.5 s on CUDA, 12.8 s on the CPU (112 cores). Memory grows with the square of the views in the
  global attention; 32 views is the request limit.
- **Vulkan** (#447; RTX PRO 6000 Blackwell Max-Q, driver 610.57.04, default settings, tolerances unchanged): `VggtTests` pass, also from an `.slm` and
  from the PNGs. Errors against the reference, Vulkan then (CUDA on the same card); pose is max abs, the rest relative rms:

  | Case | Pose encoding | Depth | Depth confidence | World points | Point confidence |
  |---|---|---|---|---|---|
  | kitchen2 (2 x 518x350) | 7.15e-7 (6.85e-7) | 1.90e-6 (2.03e-6) | 7.29e-6 (8.31e-6) | 7.75e-6 (8.39e-6) | 4.94e-6 (5.58e-6) |
  | kitchen4 (4 x 518x350) | 1.43e-6 (1.46e-6) | 2.37e-6 (2.34e-6) | 7.91e-6 (8.19e-6) | 1.48e-5 (1.62e-5) | 4.86e-6 (5.00e-6) |
  | fern3 (3 x 518x518) | 1.07e-6 (1.07e-6) | 1.58e-6 (1.61e-6) | 6.57e-6 (6.68e-6) | 2.97e-6 (3.07e-6) | 4.00e-6 (4.01e-6) |

  One compiled reconstruction (a single timing per process): kitchen4 307-315 ms on Vulkan (6 runs), 319-330 ms on CUDA (3 runs); fern3 334 ms on
  Vulkan (1 run), 6.3 s on the CPU (Ryzen 9 9950X, 1 run).
- **References**: `tools/vggt-reference.py SRC MODEL_DIR OUT_DIR MODE IMAGE...` (a checkout of github.com/facebookresearch/vggt on `sys.path`; torch,
  torchvision, Pillow, safetensors; 68a2a82ba96a runs it in `~/venvs/triposr` with the checkout in `~/src/vggt`) writes the preprocessed views, patch
  tokens, pose encodings, cameras, depth / point maps and confidences. `Sharplight.Vision.Tests` `VggtTests` reads `~/models/3d/VGGT-1B/sharplight-reference/`
  (`kitchen2`, `kitchen4`, `fern3` and the input PNGs from the repository's examples in `images/`); the references are the artifact
  `models/vggt-reference-issue-229.tar.gz` (`multiclaude artifact get … ~/models/3d/VGGT-1B -x`). `SHARPLIGHT_TEST_VGGT_CASES` picks cases,
  `SHARPLIGHT_TEST_VGGT_CPU=0` skips the CPU.
- **Tracking** (#448): `MeshGenerationRequest.TrackQueries` (pixels of the first view's input image) → `SceneReconstruction.Tracks`, per view the
  positions in the prepared view and in the view's input image (`ViewFrame`: the fit's resize, crop and padding), visibility and confidence (after the
  sigmoid); `MeshGeneratorCapabilities.MaxTrackQueries` (4096; 0 for packages imported without `track_head.*`). The track head's DPT feature extractor
  (features 128, no position embeddings, output at half the image) and the tracker's `fmap_norm` are an extra output of `reconstruct` (adapter dimension
  `tracking` = 1, `ReconstructionGraphs.TrackFeaturesOutput`, channels last). The tracker (`BaseTrackerPredictor`, 4 iterations) runs its loop on the host
  (`MultiViewTracking`: the 7-level correlation pyramid sampled in a 9 x 9 window per level, where all samples share the bilinear weights so one 10 x 10 grid
  of dot products serves each level; the motion and 2-D sine / cosine embeddings) and its network part as the graph `track_update` (correlation MLP,
  `EfficientUpdateFormer` with 64 virtual tracks: six time blocks over each track's views and six space rounds over each view's points, the feature
  update and the visibility / confidence predictors), built per view and query count (adapter dimensions `views` / `queries`; rows point-major).
  `nn.MultiheadAttention`'s packed projections are imported as `q_proj` / `k_proj` / `v_proj`; a sequence with one key takes its value row directly.
  Host inputs of the first iteration equal the authors' `CorrBlock.corr_sample` / `sample_features4d` / `get_2d_sincos_pos_embed` to 8e-5 (of 12.5).
  **The tracker is chaotic where its confidence is low**: the authors' own code moves such tracks by up to 16 px between its GPU run and a CPU run
  on the same feature maps (0.07 px at confidence 0.5), so `VggtTests.Tracks_MatchTheAuthorsTrackHead` bounds tracks with confidence > 0.3 at 0.5 px
  and the median of the later views' tracks at 1 px. On CUDA (RTX PRO 4500): track features 3.3e-6 to 4.7e-6 relative rms; confident tracks within
  0.14 (kitchen2, 60 queries), 0.07 (fern3, 5) and 0.12 px (kitchen4, 3); medians 0.08 / 0.06 / 0.25 px; visibility within 0.042, confidence within 0.013.
  CPU alike (features ≤ 5.0e-6, confident tracks ≤ 0.15 px, medians 0.07 / 0.06 / 0.35 px). From the PNGs through the public API, confident tracks are within 0.2 px;
  compiled, kitchen2 from the PNGs with 60 tracks takes 480 ms on CUDA (each new view / query count compiles `track_update` again).
  References: `tools/vggt-reference.py … MODE --queries "x,y x,y …" IMAGE...` (`kitchen2-track`, `fern3-track`, `kitchen4-track`; artifact
  `models/vggt-track-reference-issue-448.tar.gz`, into `~/models/3d/VGGT-1B`).
- **Open**: bundle adjustment / COLMAP export, the catalog entry (#230), Vulkan on an RTX 4090, tracking on Vulkan and in Studio's 3D page.

## 43. 3D: Hunyuan3D 2.0 / 2mini / 2mv / 2.1 shape generation (2026-11-30, issues #228, #457)

`tencent/Hunyuan3D-2`, `tencent/Hunyuan3D-2mini`, `tencent/Hunyuan3D-2mv` and `tencent/Hunyuan3D-2.1` (image to uncoloured mesh; texture painting is out
of scope) as released: a `hunyuan3d-dit-*` folder with `config.yaml` and one checkpoint holding the DiT, the ShapeVAE and the DINOv2 conditioner
(`model.fp16.safetensors` or the pickle `model.fp16.ckpt`; 2.1 ships only the pickle, and its `hunyuan3d-vae-v2-1` folder is not needed). **License**: the Tencent Hunyuan 3D 2.0 Community License does not apply in the European Union, the United Kingdom and South
Korea; there is no catalog entry, and neither weights nor the authors' code are in this repository or the artifact store.

| Model | Importer / adapter | Kind | Status | Verified |
|---|---|---|---|---|
| Hunyuan3D 2mini (0.6B), 2mini-turbo, 2.0 (1.1B) (DINOv2 ViT-g/14 with SwiGLU at 518 px, turbo at 1022 px → image tokens; a FLUX-style flow-matching DiT without positions over 512 / 3072 latent tokens (8 or 16 double, 16 or 32 single blocks); the ShapeVAE's 16-layer decoder; a cross-attention block that evaluates the occupancy logit at Fourier-embedded points) | `Hunyuan3DImporter` (Import.HuggingFace: the folder, its checkpoint, or a repository folder with one such folder), canonical `hunyuan3d` (`Hunyuan3DAdapter`) | 3d-generation | supported: `IMeshGenerator` (`ShapeDiffusionMeshGeneratorClient`, `Denoises = true`); options `Steps` (default 50, consistency-distilled models 5), `GuidanceScale` (5), `Seed`, `Resolution` (256, 8-768), `RemoveBackground`, `ForegroundRatio` (0.85); `.slm` round trip | per step, field and mesh against the authors' code (below); CUDA, Vulkan and CPU |
| Hunyuan3D-2mv (1.1B; the 2.0 DiT and VAE, `DinoImageEncoderMV`: 1 to 4 views, front / left / back / right) | same; `MeshGeneratorCapabilities.MaxImages` 4, the views in `MeshGenerationRequest.Images` with `Sides` (`ObjectSide`) and per-view cut-outs `ForegroundAlphas`; the denoiser is built per view count (adapter dimension `views`) | 3d-generation | supported, as 2.0; `.slm` round trip (the package rebuilds the denoiser per view count) | as 2.0, on 3 views (#457; CUDA on an RTX PRO 4500) |
| Hunyuan3D 2.1 (3.3B `HunYuanDiTPlain`: 21 blocks of self-attention, cross-attention and MLP, U-Net skips, top-2-of-8 MoE plus a shared expert in the last 6; DINOv2 ViT-L/14 with GELU MLPs at 518 px; 4096 latent tokens; the 2.0 ShapeVAE decoder) | same (`dit.type` `plain`) | 3d-generation | supported, as 2.0 | per step, field and mesh against the authors' hy3dshape code (#457; CUDA on an RTX PRO 4500) |

- **Graphs.** `shape_condition` (patches → tokens), `shape_denoise` (velocity; run twice per step for classifier-free guidance, the unconditional run
  with a zero context; guidance-distilled models take `guidance` instead), `shape_decode` (latents → the point cross-attention's keys and values) and
  `shape_query` (32768 points per pass).
- **A quirk the weights depend on**: the authors call `timestep_embedding(t, 256, self.time_factor)`, whose third parameter is `max_period`, so the
  time and guidance frequencies run over a period of 1000 (not 10000), on t · 1000. 2.1 is different (#457): diffusers-style `Timesteps(2048)` with
  max_period 10000, sin before cos, on t in [0, 1] itself (the pipeline divides by the training steps and nothing scales it back), then
  Linear → GELU → Linear; the result is an extra first token beside the latents (dropped after the final norm), not a modulation.
- **2mv** (#457): every view runs through the DINOv2 encoder on its own (1370 tokens), gets its side's 1-D sin-cos view embedding (MAE's
  `get_1d_sincos_pos_embed_from_grid` over the hidden size, sin half first; front 0, left 1, back 2, right 3) added, and the views are concatenated
  in side order (the authors' processor sorts them), so the denoiser's context is views · 1370 rows; the unconditional context is zeros of the same
  length. Requests name each view's side (`MeshGenerationRequest.Sides`; null = front, left, back, right in order); a single-image request is the
  front alone. The authors' tags "left" / "right" are the front turned 90 / 270 degrees clockwise.
- **2.1** (#457): q / k / v (self-attention) and k / v (cross-attention) are concatenated and split per head (`view(1, -1, heads, 3 · head dim)`),
  so head h takes the h-th group of 3 · 128 (2 · 128) columns of the concatenation, not the h-th head of each projection; the importer fuses the
  projections (`attn1.qkv`, `attn2.kv`) and the graph splits like the ShapeVAE's `c_qkv`. Queries and keys are RMS-normed per head (eps 1e-6).
  Blocks 11-20 first take `skip_norm(skip_linear([skip, x]))` with the outputs of blocks 9 … 0 (block 10 neither gives nor takes one). The MoE
  gate is a softmax over 8 experts, top 2, weights not renormalized, plus a shared expert; it runs on the decoders' `MoeBlock` (MatMulId).
- **Schedules.** σ runs from 0 (noise) to 1 (data). `FlowMatchEulerDiscreteScheduler` takes linspace(0, 1, steps), so its last step has length 0
  (skipped here); `ConsistencyFlowMatchEulerDiscreteScheduler` (turbo) takes every (`pcm_timesteps` / steps)-th distilled timestep.
- **Turbo configuration**: `image_size` occurs twice (518 in the nested DINOv2 configuration, 1022 for the encoder; the outer one counts); the 37²
  position table is resampled to 73² as transformers does (bicubic, exact size, no antialiasing).
- **Grid.** `ShapeVolume` evaluates coarse to fine as the authors' `HierarchicalVolumeDecoding` (the whole coarsest grid, then only points near the
  surface; unevaluated points keep the coarse value). On every case below the mesh equals the one of the dense grid.
- **Output.** Vertices sit at the grid's true positions (index · 2.02 / R − 1.01); the authors divide by R + 1, which shrinks their mesh by 1 / (R + 1).
  +Y is up and the front faces +Z; triangles wind counter-clockwise from outside. Their mesh post-processing (floaters, face reduction) is not applied.
- **Input preparation** (`ShapeImagePreparation`, the authors' `ImageProcessorV2`): crop to the alpha's box (numpy slicing), OpenCV `INTER_AREA` to the
  foreground ratio of a square, white background, OpenCV `INTER_CUBIC` to 512 (1022) px. The framed image is byte-identical, the resized one differs by
  at most 1 level in 1 % of the bytes. Without an alpha the border-colour heuristic of section 36 applies.
- **Parity** (`Hunyuan3DTests`; `assets/demo.png`, the authors' code in f32 on the CPU, same noise, guidance 5). *Step* is the worst relative rms of the guided
  velocity evaluated on the reference's own latents; *free* the latents after all steps from the same noise; the *f32* rows disable f16 matrix products:

  | Model, steps | Backend | Tokens | Step | Free (reference with 1e-5 noise) | Field 65³ | Mesh of the reference's latents |
  |---|---|---|---|---|---|---|
  | 2mini, 10 | CPU | 8.6e-5 | 7.1e-5 | 0.0071 (0.027) | 9.7e-7 | |
  | 2mini, 10 | CUDA f32 | 4.4e-5 | 1.7e-5 | 0.0068 (0.027) | 4.9e-7 | 38638 / 77272, identical counts |
  | 2mini, 10 | CUDA | 1.5e-3 | 9.1e-3 | 0.108 (0.027) | 5.4e-5 | 38640 / 77276 |
  | 2mini-turbo, 5 | CPU | 1.2e-5 | 1.6e-5 | 2.1e-4 (3.3e-4) | 6.9e-7 | |
  | 2mini-turbo, 5 | CUDA f32 | 1.1e-5 | 3.3e-5 | 6.5e-4 (3.3e-4) | 4.3e-7 | 38910 / 77828 (reference 38913 / 77838) |
  | 2mini-turbo, 5 | CUDA | 4.7e-4 | 1.4e-3 | 0.0053 (3.3e-4) | 3.8e-5 | 38910 / 77828 |
  | 2.0, 5 | CPU | 8.6e-5 | 1.4e-4 | 0.037 (0.075) | 2.1e-6 | |
  | 2.0, 5 | CUDA f32 | 4.4e-5 | 1.7e-4 | 0.045 (0.075) | 2.3e-6 | 11574 / 23196 (reference 11591 / 23282) |
  | 2.0, 5 | CUDA | 1.5e-3 | 3.7e-2 | 0.253 (0.075) | 2.9e-4 | 11574 / 23196 |
  | 2mv, 3 views, 10 | CUDA f32 | 6.1e-6 | 4.2e-4 | 0.159 (0.167) | 5.7e-7 | 34836 / 69680 (reference 34838 / 69684) |
  | 2mv, 3 views, 10 | CUDA | 2.9e-4 | 4.6e-2 | 0.246 (0.167) | 4.5e-5 | 34836 / 69680 |
  | 2.1, 10 | CUDA f32 | 5.8e-6 | 3.7e-4 | 0.024 (0.035) | 5.5e-7 | 37302 / 74604 (reference 37302 / 74632) |
  | 2.1, 10 | CUDA | 7.2e-4 | 1.6e-2 | 0.091 (0.035) | 3.9e-5 | 37304 / 74608 |

  2mv and 2.1 (#457) were measured on an RTX PRO 4500 (Blackwell) with the authors' code in f32 on the same GPU (no TF32) as the reference; the 2mv
  case is `assets/example_mv_images/1` (front, left, back) of the authors' repository, 2.1 `assets/demo.png`. 2mv on three views drifts as much under
  1e-5 noise as the engine does, so its free-running bound is twice (default kernels three times) the authors' drift; the end-to-end meshes still
  agree (chamfer 0.0016 / 0.0024 at a cell of 0.016, volume within 0.2 %; 2.1: 0.0004 / 0.0014).

  The sampler amplifies rounding by three to four orders of magnitude over a few guided steps (the authors' own f32 code drifts by the bracketed amount
  when the noise changes in the sixth digit), so free-running latents agree loosely with the default f16 kernels; the object is the same (2mini end to end:
  38498 vertices against 38638, chamfer 0.0017 at a cell of 0.016). Vertex counts differ in the last per mille where Lewiner's tables (scikit-image) and
  the classic ones resolve ambiguous cells differently.
- **Timing** (RTX 4090, CUDA, 2mini, image to 256-cell mesh at 50 steps after loading): 3.5 s (Vulkan 3.6 s). RTX PRO 4500, CUDA, 10 guided steps
  (20 denoiser passes): 2.1 3.7 s, 2mv on three views 5.4 s (#457).
- **References**: `tools/hunyuan3d-reference.py SRC MODEL_DIR IMAGE [OUT] [STEPS] [GUIDANCE] [RES]` (a checkout of github.com/Tencent-Hunyuan/Hunyuan3D-2; torch,
  transformers 4.46, diffusers, einops, opencv, scikit-image, trimesh) writes `sharplight-reference/` into the model folder; tests read
  `~/models/3d/Hunyuan3D-2mini/hunyuan3d-dit-v2-mini[-turbo|-fast]`, `~/models/3d/Hunyuan3D-2/hunyuan3d-dit-v2-0`,
  `~/models/3d/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv` and `~/models/3d/Hunyuan3D-2.1/hunyuan3d-dit-v2-1`. For 2mv, IMAGE is `front=a.png,left=b.png,...`;
  for 2.1, SRC is a checkout of github.com/Tencent-Hunyuan/Hunyuan3D-2.1 (its `hy3dshape`; also needs timm). 68a2a82ba96a has the venv
  `~/venvs/hunyuan3d` (torch 2.14 cu130, transformers 4.49, diffusers 0.35; `HUNYUAN3D_CUDA=1` runs it in f32 on the GPU) and both checkouts in `~/src`. `SHARPLIGHT_TEST_HUNYUAN3D_CPU=0` skips the CPU,
  `=1` runs it for every model.
- **Open**: the 2mini-fast / 2.0-turbo / 2.0-fast and 2mv-fast / 2mv-turbo folders (same code, not run), the stand-alone turbo VAEs and FlashVDM's
  top-k decoding, texture painting (2.1's PBR paint model included).

## 44. GLiNER zero-shot entity extraction (2026-12-02, issue #771)

GLiNER models (the `gliner` package's span models: urchade/gliner_small-v2.1, -medium, -large, gliner_multi-v2.1 and fine-tunes with span mode
`markerV0`) import with `GlinerImporter` (Import.HuggingFace, registered by `AddHuggingFaceImporter`): a folder with `gliner_config.json` and
`pytorch_model.bin` / `model.safetensors` and no `config.json`. They become the canonical `encoder` with a head below `gliner.`
(`GlinerSpanHead`) and the new `extract_entities` graph; the task is `IEntityExtractor` (kind `entity-extraction`, section 39's namespace).

- **Backbone**: `token_rep_layer.bert_layer.model.*` goes through `DebertaV2HfMapping` (section 38) with `encoder_config` from
  gliner_config.json (newer releases; its `architectures` / `id2label` are dropped) or the backbone's own config.json. The tokenizer is the
  backbone's (`model_name`, e.g. microsoft/deberta-v3-small, spm.model only) unless the model folder has tokenizer files: the importer looks in
  the model folder, `model_name` as a local path, a sibling folder named like the repository (`deberta-v3-small` or `microsoft--deberta-v3-small`)
  and the Hugging Face hub cache. GLiNER's added tokens (`[FLERT]`, `<<ENT>>`, `<<SEP>>`) follow the vocabulary; their ids come from the
  tokenizer when it has them, else `class_token_index` (+1), else the last two embedding rows (`gliner.entity_token_id`, `gliner.separator_token_id`).
- **Graph** (`extract_entities`, one sequence per pass): the encoder's final rows, the optional projection to the head width, the rows of every
  word's first token and of every type (`word_rows` [W], `type_rows` [64], fixed capacity, `WellKnown.ExtractEntitiesGraph`), the optional
  bidirectional LSTM over the words (two `Lstm` ops, `bias_hh` added to the gates), the markerV0 span representation
  `out(relu(start(w[i]) ‖ end(w[j])))` of every candidate span (`spans` [N, 2], N = W x max_width less those past the end), the prompt MLP on
  the types and the dot products → logits [N, 64].
- **Host** (`EntityExtractorClient`): GLiNER's prompt `[CLS] <<ENT>> type ... <<SEP>> words [SEP]`, every type and word tokenized on its own;
  words from the whitespace splitter `\w+(?:[-_]\w+)*|\S` with Python's `\w` (letters, numbers, `_`; offsets are UTF-16 indices, GLiNER's
  are code points); sigmoid scores; `greedy_search` (flat: no overlap; nested: overlap only by nesting; `MultiLabel`). Texts longer than
  `max_len` words (384) or the token limit are read in consecutive word windows (GLiNER truncates).
- **HTTP**: `POST /v1/classify/entities` (`model`, `input`, `labels`, `threshold`, `flat_ner`, `multi_label` → `entities`
  `[{"label", "score", "text", "start", "end"}]`); hosted models need `task: entity-extraction`.
- **Not supported yet**: token-level models (knowledgator gliner-multitask-*, `span_mode` `token_level`), bi-encoders (`labels_encoder`),
  `fuse_layers`, post-fusion layers, other subtoken poolings and word splitters, more than one LSTM layer.

Verification (`GlinerTests`, references from `tests/Sharplight.Embeddings.Tests/Fixtures/make_gliner_reference.py`, gliner 0.2.30 on
transformers 5.22.2; models in `~/models/hf/gliner` with the backbone folders `deberta-v3-small` / `mdeberta-v3-base` beside them). Six
cases (English, German, an empty result), prompt ids and word rows identical; logits of every candidate span and type, max error relative to the
largest logit; `predict_entities` at thresholds 0.5 / 0.3, flat and nested: the same spans and labels, scores within 1e-4.

| Model | CPU logits |
|---|---|
| tiny random (LSTM, projection 32 → 24, max_width 4; also as `.slm`) | 1.3e-6 |
| tiny random (`embed_ent_token` false, no LSTM, no projection) | 4.1e-6 |
| urchade/gliner_small-v2.1 | 1.2e-6 |
| urchade/gliner_multi-v2.1 (mDeBERTa-v3-base) | 1.5e-5 |

The GPU rows of the tests (Vulkan / `SHARPLIGHT_TEST_PROVIDER=cuda`) were not run (no GPU in the session); see the follow-up issue.

## 45. Speech to speech: Moshi (2026-12-02, issue #21)

New task kind `speech-to-speech` (`ModelKinds.SpeechToSpeech`): `Sharplight.Speech.ISpeechConversation` takes the user's audio and returns the model's spoken reply and
its text. `RespondAsync(AudioBuffer)` runs a whole recording plus `SpeechConversationOptions.ListenAfter` (5 s) of silence and returns the model's audio on the input's timeline
(`SpeechConversationResult`: audio, text, `SpeechConversationText` pieces with their times); `ConverseAsync(IAsyncEnumerable<AudioBuffer>)` takes the user's audio in buffers of
any length (a microphone's) and yields `SpeechConversationUpdate`s of `ChunkFrames` (4) frames as they are produced. Hosting maps the kind to the client
(`TaskKindClients`); Studio lists the kind but has no page for it yet.

**Moshi** (Kyutai, CC-BY-4.0; `kyutai/moshiko-pytorch-bf16`, the moshi package's layout: `model.safetensors`, the Mimi codec `tokenizer-e351c8d8-checkpoint125.safetensors`,
the SentencePiece unigram text tokenizer `tokenizer_spm_32k_3.model`, no `config.json`). `MoshiImporter` (Sharplight.Import.HuggingFace, registered by
`AddHuggingFaceImporter`) opens the folder or its `model.safetensors` and checks the tensor shapes against the package's `loaders._lm_kwargs` (the hyper-parameters, which the
release does not store): a 32-layer temporal transformer of width 4096 (32 heads of 128, gated SiLU MLP of 11264, RMS norms with eps 1e-8 on the `alpha` weights, rotary
embedding over interleaved pairs, context 3000) over the sum of the embeddings of 17 delayed streams (text: 32000 tokens + the initial token; Moshi's 8 Mimi codebooks;
the user's 8; 2048 codes + the initial code each; delays 0 for text and the semantic codebooks, 1 for the acoustic ones), the text head `text_linear`, and the depformer:
6 layers of width 1024 (16 heads of 64, gated MLP of 2816, no positional embedding) with one weight set per step (`weights_per_step`: the fused projections hold the 8 steps'
rows, `gating.{k}`), a per-step input projection of the temporal output (`depformer_in.{k}`), the previous token's embedding (`depformer_text_emb` at step 0,
`depformer_emb.{k-1}`) and a head per codebook (`linears.{k}`). The temporal transformer maps to canonical decoder weights (q / k rows reordered to rotate-half order per
head, `linear_in` split into gate and up, `text_linear` also standing in as the token embedding since the inputs are host-composed rows); the depformer keeps
`depth.{k}.*` per step and shares `depth.layers.{i}.*_norm`; Kyutai's Mimi names map onto `MimiAdapter`'s (codebooks from the EMA sums, `rvq_first` semantic, `rvq_rest`
acoustic). Conditioned or cross-attending variants on the same code (Kyutai TTS, #930; Hibiki) are rejected; `moshika` is not verified. Releases with the package's
`config.json` (the delayed-streams models) are read from it: section 45.1.

`MoshiAdapter` (canonical `moshi`, kind `speech-to-speech`) builds the temporal transformer with `DecoderAdapter` (`decoder.embedding_input`), one depformer graph per step
(`MoshiDepformerGraph`, `depth.step{k}`: inputs the temporal output row, the previous token, the key span and the frame's earlier keys / values per layer, which go in and
out as tensors since only 8 rows exist; outputs the step's logits and its keys / values) and the Mimi encode and decode graphs. `MoshiConversation` follows `LMGen`: per
frame the user's codes go into their streams at `offset + delay`, the 17 streams' tokens at `offset` (the initial tokens until a stream's delay has passed) are embedded and
summed on the host, the temporal transformer gives the text logits and its output (after `out_norm`), the depformer the 8 codes one after the other (each step fed the
previous token, the text token first), and Moshi's frame is read back undelayed one step later (the first step yields nothing). Sampling defaults are the package's
(audio: temperature 0.8, top-k 250; text: 0.7, top-k 25; `SpeechConversationOptions.AudioSampling` / `TextSampling`). Text tokens 0 and 3 are padding and are not
decoded. The codec graphs see windows, not streaming state: the user's audio is encoded with up to 128 frames of earlier audio (`EncodeContextFrames`; Mimi's encoder
transformer looks 250 rows = 125 frames back; with 48 frames 4 of 60 streamed frames had other codes), Moshi's frames are decoded with 32 frames of context
(`DecodeContextFrames`); a streaming Mimi (conv and transformer state, one frame per run) is #955. Conversations have no length limit (#872): the package's attention
`context` (3000) is a sliding window (`RingKVCache`: keys with `0 <= pos_q - pos_k < 3000`, i.e. the frame itself and 2999 before it), which the importer writes as
`decoder.attention.sliding_window` 3000. `LlmModel.CreateUnboundedSession` compiles the temporal transformer's one-slot paged form with window-sized rings
(`SessionKvLayout.WindowOnly`: every cache is read by window attention only; ring = window + one pass's rows, whole 16-row blocks = 3024 rows) over a block table
of two rings; when a pass would run past it, `InferenceSession` moves its cache positions back by one ring (`WrapsCachePositions`: position `p` and `p - ring`
address the same rows, and at least the window stays above 0) while the rotary positions go on. Without window-sized caches (`window_kv` / `paged_kv` disabled) or with
a package written before #872 (no window) the session holds 3000 frames and a conversation stops with an error there. The CPU's general attention kernel kept its scores by absolute key
position in a buffer sized by the cache rows, which a ring's positions outrun (heap corruption past 1024 / the ring's rows); it now keeps them relative to the first visible key.

References: `tests/Sharplight.TextToSpeech.Tests/tools/make_moshi_reference.py` (moshi 0.2.13, CPU, f32, greedy `LMGen` over 60 frames of jfk.wav: Mimi codes of the whole
clip and of a frame-by-frame streaming encode (identical), the decoded audio, per step the 17 input tokens, the text logits, the temporal output, the depformer logits and
`LMGen`'s outputs) on 68a2a82ba96a with torch from `~/venvs/diffusers-cuda` and `PYTHONPATH=~/venvs/moshi-pkgs` (`uv pip install --target ~/venvs/moshi-pkgs --no-deps moshi
sphn einops sentencepiece`, `NO_TORCH_COMPILE=1`); `tools/make-tiny-moshi.py` writes a tiny random LM (2 x 256, depformer 2 x 128) in the release layout with the real Mimi and
tokenizer. `MoshiTests` (Sharplight.TextToSpeech.Tests; `~/models/s2s/{moshiko-pytorch-bf16,moshiko-ref,tiny-moshi,tiny-moshi-ref}`):

| check | CPU | CUDA (RTX PRO 4500) |
|---|---|---|
| Mimi codes, whole clip / streamed frame by frame (60 frames x 8) | 0 / 0 differ | 0 / 0 differ |
| Mimi decode of the reference codes, relative RMS | 2.6e-6 | 2.1e-6 |
| teacher forced over 60 steps: input tokens, text / depformer argmax disagreements | identical, 0 / 0 | identical, 0 / 0 |
| worst top text / depformer logit error | 4.7e-3 / 8.3e-3 | 5.5e-3 / 1.4e-2 |
| temporal transformer output, relative RMS | 2.1e-3 | 3.7e-3 |
| tiny random model (40 steps): text / depformer logit error, output relative RMS | 6.8e-4 / 2.1e-3, 3.6e-4 | 6.8e-4 / 2.4e-3, 4.7e-4 |
| greedy run (`RespondAsync`) vs the reference's frames | | 59 of 59 identical, text "Hey what's up?" |
| streamed (`ConverseAsync`, 1000-sample input buffers, 3-frame chunks) vs `RespondAsync`, seeded sampling | | same text, audio relative RMS 9.8e-5 |
| speed (`RespondAsync`, encode + steps + decode) | | 23.5 ms per 80 ms frame; 14.5 ms on an RTX PRO 6000 with the ring session (#872) |
| past the context (#872): tiny model teacher forced along LMGen's 9600 greedy steps (two ring wraps), text / depformer disagreements, output relative RMS | 0 / 0, 8.8e-5 (3.6e-4 before frame 3000) | 0 / 0, 1.4e-4 (4.8e-4 before; RTX PRO 6000) |

The undelayed frames of the teacher-forced run equal `LMGen.step`'s outputs; the tiny model's `.slm` round trip gives the same conversation (text and audio).
Tiny model and references: artifact `models/moshi-tiny-and-refs-issue-21.tar.gz` (extract into `~/models/s2s`); the long-conversation reference
(`tools/make_moshi_long_reference.py`: LMGen greedy over 9600 frames on the tiny model, the user's codes cycling through the tiny reference's 40 frames; ~10 min on the CPU)
is artifact `refs/tiny-moshi-long-ref-issue-872.tar.gz` (into `~/models/s2s`). Served over HTTP on `/v1/audio/conversation`
(#876: a WAV by POST, live over a WebSocket; docs/api-overview.md "Spoken conversation over HTTP"). Studio's *Audio* → *Converse* page talks to it live from the microphone or answers a clip (#871, docs/studio.md "Converse"). Follow-ups: Vulkan (#873), Kyutai's delayed-streams STT on the same code (#875, section 45.1) and TTS (#930), Qwen2.5-Omni thinker audio input (#869) and talker / token2wav (#870).

### 45.1 Kyutai delayed-streams STT (2026-12-02, issue #875)

**Kyutai STT** (CC-BY-4.0; `kyutai/stt-1b-en_fr`: 16 layers of width 2048 (16 heads of 128), English and French, 0.5 s delay; `kyutai/stt-2.6b-en`: 48 layers of
width 2048 (32 heads of 64), English, 2.5 s delay and 1 s of silence before the audio) runs on the moshi package's `LMModel` without a depformer (`dep_q` 0): 33 streams
(text and the user's 32 Mimi codebooks, all delays 0), one text token per 80 ms frame. The releases carry the package's `config.json`: `lm_kwargs` plus `moshi_name` /
`mimi_name` / `tokenizer_name`, `model_type` `stt`, `lm_gen_config` (greedy) and `stt_config` (`audio_delay_seconds`, `audio_silence_prefix_seconds`), as
`loaders.CheckpointInfo.from_hf_repo` reads it. `MoshiImporter` now reads it where present (`MoshiConfig`; a transformers `config.json` with `architectures`, such as the
`-trfs` ports, is left to the HF importer): width, heads, layers, `context`, `max_period` (rotary base 100000 for STT), `norm`, `delays`, `existing_text_padding_id`, the
sampling defaults and the STT settings, checked against the tensor shapes; options the code does not run (layer scale, biases, a second text stream, depformer step schedules,
low-rank embeddings, extra heads, conditioners, cross-attention) are rejected. moshiko's release has no `config.json` and keeps the package's `_lm_kwargs`. The package's
attention `context` is a sliding window (keys up to `context - 1` frames back: 750 frames for the 1b, 375 for the 2.6b); it becomes `decoder.attention.sliding_window`, and
sessions hold 3000 frames.

`MoshiAdapter` without a depformer gives a `speech-recognition` model (text model, tokenizer, Mimi encoder; no depformer or codec decoder), served by `MoshiSpeechRecognizer`
(`ISpeechRecognizer`), as delayed-streams-modeling's `scripts/stt_from_file_pytorch.py` runs the package. The recording gets the prefix silence before it and the delay's
silence after it, Mimi encodes it (32 codebooks, windows with 128 frames of context), and `LMGen`'s stream logic runs one step per frame (all streams read their initial
token at step 0). Text: tokens above the padding id 3; word timestamps (`TimestampGranularity.Word`) follow the script's `tokens_to_timestamped_text`: end-of-padding
tokens (0) bound words, times are frames / 12.5 less (whole seconds of the prefix + the delay), several words between two bounds share the frames by their token counts,
and the last word ends at `</s>` or one second after its start. Recordings longer than the session (3000 frames less the padding, ~4 min) are cut into consecutive windows,
one segment each. `UseVoiceActivityDetection` presegments as for the other recognizers. The package's VAD extra heads (`extra_heads`, `-candle` releases only) are not
read.

References: `tests/Sharplight.TextToSpeech.Tests/tools/make_moshi_stt_reference.py` (moshi 0.2.13, CPU, f32, jfk.wav: the padded recording, the whole and streaming
32-codebook codes, per step the 33 input tokens, the text logits, the temporal output and the greedy token, and the script's words with times). On the Mac mini:
`~/models/s2s/stt-1b-en_fr` with `stt-1b-en_fr-ref`, torch from `~/venvs/diffusers`. `MoshiSttTests` (Sharplight.TextToSpeech.Tests; `SHARPLIGHT_MOSHI_STT` /
`SHARPLIGHT_MOSHI_STT_REF` for another model):

| check (stt-1b-en_fr, jfk.wav, 145 frames) | CPU (Apple M6) |
|---|---|
| Mimi codes of the padded recording (32 codebooks) vs the package's whole encode / streaming encode | 0 / 3 frames differ (the package's own two encodes differ in the same 3, deep acoustic codebooks) |
| teacher forced: input tokens, text argmax disagreements | identical, 0 |
| worst top text logit error, temporal output relative RMS | 1.8e-3, 3.8e-4 |
| `TranscribeAsync` (greedy, word timestamps) | the reference's text and all 22 word times |
| speed (first run, compiles included) | 135 ms per 80 ms frame |

The reference's smallest top-2 text margin is 0.012. `kyutai/stt-2.6b-en` and the GPU rows are #931.
