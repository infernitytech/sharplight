using System.Globalization;
using Sharplight.Models;

namespace Sharplight.Vision;

/// <summary>
/// Canonical vision-tower vocabulary, shared by every importer, architecture adapter and the image
/// preprocessor. Independent of any file format (llama.cpp "mmproj", Hugging Face <c>vision_config</c>, ONNX, ...).
/// </summary>
/// <remarks>
/// <para><b>Hyper-parameters</b> are stored in a <see cref="ModelSource"/> as <c>{architecture}.vision.{key}</c>
/// (the architecture being the text model the tower belongs to, e.g. <c>qwen3_5.vision.layer_count</c>) and in a built
/// <see cref="ModelDefinition.Properties"/> as <c>vision.{key}</c>; keys:</para>
/// <list type="bullet">
/// <item><c>layer_count</c>, <c>hidden_size</c>, <c>ffn_hidden_size</c>, <c>head_count</c>, <c>norm_eps</c> (ViT trunk); <c>head_dim</c> (default
/// hidden_size / head_count; Kimi K3.1's wider attention: q / k / v are head_count·head_dim wide, <c>attention.o</c> maps them back to hidden_size);
/// <c>activation</c> (<c>gelu_tanh</c> | <c>gelu</c> | <c>silu</c> | <c>quick_gelu</c> = x·sigmoid(1.702·x); trunk MLP, the gate's activation when the MLP is gated);
/// <c>norm.type</c> (<c>layer</c>, the default: LayerNorm with weight and bias | <c>rms</c>: RMS norm with a weight; every norm of the tower and merger);
/// <c>norm.placement</c> (<c>pre</c>, the default: x + attn(input_norm(x)), x + mlp(post_attention_norm(x)) | <c>post</c>: x + input_norm(attn(x)),
/// x + post_attention_norm(mlp(x)); EVA2-CLIP, CogVLM); <c>class_token</c> (bool: a learned class row, <c>vision.class_embedding</c> plus
/// <c>vision.class_position_embedding</c>, joins the patches in the trunk; it is not part of the output; a tiled tower (<c>tile_size</c>) has one class row
/// per view and an untiled tower without output layout one class row in front of its patches, see <see cref="TrunkOrderInput"/>; with rotary embedding
/// (Inkling 2) the class row sits at rotary position (0, 0) and the patches at (row + 1, col + 1));</item>
/// <item><c>head_count_kv</c> (default 0 = <c>head_count</c>): grouped-query attention, keys and values of fewer heads each shared by a group of query
/// heads (separate projections; optional per-head query / key RMS norms with <c>attention.qk_norm</c>); <c>conv_layers</c> (int[], ascending trunk layers,
/// default none) with <c>conv.kernel_size</c> (k, odd, default 3): those layers are gated depthwise-convolution blocks instead of attention (LFM3-VL):
/// <c>conv.in_proj</c> [3·hidden, hidden] of the normed row gives [a | b | c], the gated a·c is convolved over the patch grid with the depthwise k×k
/// kernel <c>conv.spatial</c> (zero padding, optional: without it the gated row passes as is), times b, through <c>conv.out_proj</c> [hidden, hidden],
/// then the residual and the MLP as in an attention layer; the convolution reads its neighbours through <see cref="ConvNeighborsInput"/>, so patches keep
/// merge-window order;</item>
/// <item><c>attention.window</c> (side of the square attention windows in merged tokens; 0 = none, the default) with <c>attention.full_layers</c>
/// (int[], ascending layers that attend over the whole image): windowed attention (Qwen2.5-VL). The merged-token grid is cut into windows of
/// window×window merged tokens (the last row/column of windows is smaller when the grid is not a multiple), patches are ordered window by
/// window and a patch of a windowed layer only attends to the patches of its window;</item>
/// <item><c>image_size</c> (side of the square every image is resized to, ignoring its aspect ratio; 0, the default: the aspect-preserving
/// resize within <c>min_pixels</c> / <c>max_pixels</c>);</item>
/// <item><c>patch_size</c>, <c>temporal_patch_size</c> (frames per patch; a still image is repeated), <c>in_channels</c>,
/// <c>spatial_merge_size</c> (m: m×m neighbouring patches are merged into one output token);</item>
/// <item><c>position_embedding_count</c> (learned absolute position grid of g×g entries, g² = count, resampled to the image grid; 0 = none),
/// <c>position_embedding.interpolation</c> (<c>bilinear</c>, the default: align_corners, 4 taps | <c>bilinear_half_pixel</c>: PyTorch's bilinear
/// resize with align_corners off, the patch centres sampled, 4 taps; with <c>position_embedding.scale_offset</c> o the scale factor is
/// (count + o) / side instead of count / side, llama.cpp's Hunyuan v4 Flash resample with o = 0.1 | <c>bicubic</c>: PyTorch grid_sample of the patch centres, 16 taps),
/// <c>rope.base</c> (axial 2-D rotary position embedding over (row, col), 0 = none);</item>
/// <item><c>out_hidden_size</c> (width of the produced embeddings = hidden size of the language model),
/// <c>merger.activation</c> (<c>gelu</c> | <c>gelu_tanh</c> | <c>silu</c>), <c>merger.norm_eps</c> (epsilon of the merger norms; default
/// <c>norm_eps</c>), <c>merger.norm.type</c> (kind of the merger norms; default <c>norm.type</c>);</item>
/// <item><c>merger.row_separator</c> (bool: a learned row is appended after every row of merged tokens, HunyuanVL's newline column;
/// <c>merger.row_separator.last</c> false: after every row but the last, Pixtral's <c>[IMG_BREAK]</c>) and
/// <c>merger.boundary</c> (bool: learned begin and end rows frame the image); the image then occupies
/// <see cref="OutputTokenCount"/> rows of the language model, in the order begin, each grid row followed by its separator, end;</item>
/// <item><c>image_positions</c>: the language model's M-RoPE positions of an image's rows. <c>mrope</c> (the default, Qwen-VL): row r, column c
/// of an image starting at position p get (p, p + r, p + c, 0) and the text after it continues at p + max(rows, columns); <c>sequential</c>
/// (HunyuanVL's XD-RoPE): every row advances the first axis by one like text, a grid row (separators included, at column = columns) gets
/// (column, row, image ordinal) on the other three axes, the begin and end rows carry their sequential position on every axis; <c>grouped</c>
/// (CogVLM): the begin row, all grid rows together and the end row take one position each, on every axis;</item>
/// <item><c>media_weight_rows</c>: which rows of an image use the language model's media weight set (layers with <c>media.</c> weights, visual
/// experts): <c>all</c> (the default) | <c>all_but_last</c> (CogVLM: the end row uses the text weights);</item>
/// <item><c>image_token</c> (text of the prompt placeholder that expands to the image rows; default <c>&lt;|image_pad|&gt;</c>);</item>
/// <item><c>image_placeholder</c> (default none): plain text the chat template writes for an image (Kimi K3's
/// <c>&lt;|kimi_image_placeholder|&gt;</c>, no token of its own); the prompt text has it replaced by <c>image_token</c> before tokenization
/// (<see cref="WithImageTokens"/>);</item>
/// <item><c>image_prompt</c> (default none): <c>kimi_k31</c> (<see cref="KimiK31ImagePrompt"/>) writes an image as
/// <c>&lt;|media_begin|&gt;image WxH&lt;|media_content|&gt;</c>, its rows, <c>&lt;|media_end|&gt;</c> with the original image size, as Kimi K3.1's
/// processor (<c>make_image_prompt</c>) and llama.cpp do; a frame already around the placeholder is replaced;</item>
/// <item><c>deepstack_layers</c> (int[], ascending tower layer indices; default none): DeepStack (Qwen3-VL). The output of each listed
/// layer is merged like the final hidden states and projected by its own merger; the results are appended to the embedding row, which is
/// then <see cref="EmbeddingWidth"/> = out_hidden_size·(1 + count) wide. The language model adds the k-th appended block to the hidden
/// state after its k-th layer;</item>
/// <item>Gemma 4 towers: <c>position_embedding.axial</c> (bool: <c>vision.position_embedding.weight</c> is [2·count, hidden], the x table (columns)
/// followed by the y table (rows), summed per patch; <c>position_embedding_count</c> is the rows of one table), <c>rope.layout</c> (<c>paired</c>, the
/// default, or <c>split</c>: the first half of every head rotates by the column, the second by the row, each half in rotate-half order;
/// <c>interleaved</c>, Pixtral as llama.cpp stores it: rotation pairs (2i, 2i + 1), the first head_dim/4 pairs by the row with the frequencies
/// base^(-4i/head_dim), the others by the column with base^(-(4i + 2)/head_dim); <c>pairwise</c>, Inkling 2 and Llama 4: rotation pairs (2i, 2i + 1), the first
/// head_dim/4 pairs by the column, the others by the row, both with base^(-4i/head_dim); <c>alternating</c>, Kimi-VL: rotation pairs (2i, 2i + 1), pair 2j by
/// the column and pair 2j + 1 by the row, both with base^(-4j/head_dim)),
/// <c>attention.scale</c> (0, the default, = 1/√head_dim), <c>attention.qk_norm</c> (bool: RMS norms of every head's query and key,
/// <c>attention.q_norm.weight</c> / <c>attention.k_norm.weight</c> [head_dim]; weights of [hidden] norm the whole query and key rows instead,
/// InternViT-6B), <c>attention.v_norm</c> (bool: an RMS norm without weight on the values),
/// <c>norm.placement</c> <c>sandwich</c> (x + post_norm(attn(input_norm(x))), x + post_norm(mlp(pre_norm(x))): <c>input_norm</c>, <c>attention.post_norm</c>,
/// <c>post_attention_norm</c> and <c>mlp.post_norm</c>), <c>merger.pool</c> (bool: the m×m patches of a merge unit are averaged instead of concatenated and the
/// mean is scaled by √hidden), <c>standardize</c> (bool: <c>vision.std_bias</c> is subtracted from and <c>vision.std_scale</c> multiplies every pooled row),
/// then an RMS norm without weight and <c>vision.merger.out</c> (no bias) project to the language model's width; <c>resize.mode</c> (<c>smart</c>, the default, or
/// <c>fit_budget</c>: the image is scaled so that it just fits max_pixels, sides rounded down to a multiple of patch_size·merge_size, also enlarged;
/// <c>pad</c>, Inkling 2: the image keeps its size and is padded on the right and bottom to multiples of patch_size·merge_size with the pixel value
/// <c>resize.pad_value</c> (0-255 scale, default 0), only an image whose padded area exceeds max_pixels is first resized (aspect preserved, sides
/// rounded to multiples of patch_size·merge_size); <c>navit</c>, Kimi-VL / K2.5 / K3.1: scaled by min(1, √(P / (max(1, ⌊w/p⌋)·max(1, ⌊h/p⌋))), S·p / w,
/// S·p / h) with P = max_pixels / patch_size² patches and S = <c>resize.side_limit</c> (default 512) patches per side, the sides truncated (at least 1, at
/// most S·p), then padded like <c>pad</c>; <c>longest_edge</c>, transformers' Pixtral processor: shrunk (never enlarged) so that the longer side fits
/// <c>resize.longest_edge</c> (sides floored), then both sides rounded up to multiples of patch_size·merge_size; an image still above max_pixels
/// (the encoder's token bound) is then resized as <c>smart</c> does),
/// <c>image_begin_token</c> / <c>image_end_token</c> (texts of tokens that frame the image rows of the prompt);</item>
/// <item>Gemma 3 towers: <c>merger.pool</c> with <c>merger.pool.scale</c> <c>mean</c> (the plain average; the default <c>sqrt_hidden</c> is Gemma 4's
/// √hidden-scaled mean), no standardization, then the RMS norm with the weight <c>vision.merger.pool_norm.weight</c> when present (the soft-embedding
/// norm) and <c>vision.merger.out</c>; a fixed square <c>image_size</c> and <c>resize.filter</c> (<c>bicubic</c>, the default | <c>bilinear</c> |
/// <c>lanczos</c>: Pillow's antialiased filters) and <c>resize.pass_order</c> (<c>horizontal</c>, the default: the horizontal pass first, as torchvision
/// and Pillow before 11 | <c>pillow</c>: the vertical pass first when the height shrinks by more than twice as many pixels as the width, Pillow 11+;
/// every resize of the tower's preprocessing);</item>
/// <item>Idefics3 / SmolVLM towers: <c>tile_size</c> (side of the square tiles in pixels; 0 = none, the default) with <c>resize.longest_edge</c>: the
/// image is resized (aspect preserved, the longer side to longest_edge, the shorter rounded up to even), then to the next multiples of tile_size
/// (aspect preserved again, sides rounded up), and cut into a grid of tiles; the overview is that image resized to one tile. Every tile and the
/// overview are encoded on their own (each one attention window over its patches, the position grid resampled to the tile) and the output rows
/// are the tiles' in raster order, then the overview's. An image that already fits one tile is encoded as the overview alone. The merger then
/// may consist of <c>vision.merger.out</c> only (a linear map of the merged rows, pixel shuffle + projection). The prompt layout
/// (<c>tile.layout</c> <c>idefics3</c>): per tile row, per tile <c>&lt;fake_token_around_image&gt;&lt;row_r_col_c&gt;</c> and its rows, a newline
/// after every tile row but the last; then <c>\n\n&lt;fake_token_around_image&gt;&lt;global-img&gt;</c>, the overview's rows and
/// <c>&lt;fake_token_around_image&gt;</c> (the texts come from <c>image_begin_token</c> and <c>tile.global_token</c>);</item>
/// <item>LFM2-VL towers (<c>tile.layout</c> <c>lfm2</c>, Lfm2VlImageProcessor): an image is smart-resized within <c>min_pixels</c> / <c>max_pixels</c>
/// (the model's own bounds, not the encoder's token limits); one whose area, rounded to whole merge units, exceeds max_pixels ·
/// <c>tile.max_pixels_tolerance</c> (default 2) is instead resized to the tile grid of <c>tile.min_tiles</c>..<c>tile.max_tiles</c> tiles (defaults 2, 10)
/// closest to its aspect ratio, cut into tiles of <c>tile_size</c> and, with <c>tile.use_thumbnail</c> (default true), followed by the smart-resized
/// image as thumbnail. Every view (tile or thumbnail, of its own size) is one attention window with the position grid resampled to it
/// (<c>position_embedding.interpolation</c> <c>bilinear_antialias</c>); after the merge an optional LayerNorm <c>vision.merger.merged_norm</c>
/// (epsilon <c>merger.norm_eps</c>) precedes the MLP. Prompt: <c>image_begin_token</c>, per tile <c>&lt;|img_row_r_col_c|&gt;</c> and its rows,
/// <c>tile.global_token</c> and the thumbnail's rows, <c>image_end_token</c>; an untiled image is only its framed rows;</item>
/// <item>InternVL towers (<c>tile.layout</c> <c>internvl</c>, the model's dynamic tiling, transformers' GotOcr2 <c>crop_to_patches</c>): the tile grid of
/// <c>tile.min_tiles</c>..<c>tile.max_tiles</c> tiles (defaults 1, 12 there) closest to the image's aspect ratio (fewest tiles first; a tie goes to the
/// later grid when the image covers more than half of its area), the image resized to it and cut into tiles of <c>tile_size</c>, then, when there is
/// more than one tile, the whole image resized to one tile as thumbnail; every view has its own class row (<c>class_token</c>). Prompt:
/// <c>image_begin_token</c>, all rows, <c>image_end_token</c>;</item>
/// <item>MiniCPM-V 4.6 towers (<c>tile.layout</c> <c>minicpmv</c>, MiniCPMV4_6ImageProcessor's llava-uhd slicing): an image larger than <c>tile_size</c>² pixels
/// (the processor's scale_resolution) gets the slice grid of <c>tile.max_tiles</c> (max_slice_nums) slices at most whose log aspect ratio is closest
/// to the image's (among ⌈area / tile_size²⌉ − 1, + 0 and + 1 slices); the overview is the image resized to about tile_size² pixels (enlarged
/// only when there is no grid), the slices are cut from the image resized to the grid (each slice about tile_size² pixels), every side rounded
/// to a multiple of patch_size·spatial_merge_size. The views are the overview first, then the slices in raster order, each one attention window;
/// <c>position_embedding.interpolation</c> <c>bucket</c> (NaViT: patch (r, c) of an h × w view reads grid entry (⌊g·r/h⌋, ⌊g·c/w⌋), one tap).
/// <c>vit_merger.layer</c> (default −1, none): after that trunk layer a window-attention merger (<c>vision.vit_merger.*</c>: LayerNorm
/// <c>input_norm</c>, attention <c>attention.{q,k,v,o}</c> within every 2×2 window of patches plus the residual, then the 2×2 windows merged: the
/// mean of the four rows plus <c>down</c>(GELU-tanh(<c>up</c>(LayerNorm <c>merged_norm</c>(concatenated rows))))) halves both sides of the grid; the
/// later layers run on the merged rows (symbol <see cref="VitMergedSymbol"/>) and the final merger merges the remaining (m/2)×(m/2) windows
/// (<c>spatial_merge_size</c> m counts both merges). Prompt: <c>&lt;image_id&gt;i&lt;/image_id&gt;</c> (the image's ordinal in the prompt),
/// <c>image_begin_token</c>, the overview's rows, <c>image_end_token</c>, then per slice <c>&lt;slice&gt;</c> its rows <c>&lt;/slice&gt;</c> with a
/// newline between slice rows; every row takes the next position like text (MiniCPM-V 4.6) or, with <c>image_positions</c> <c>canvas</c> (MiniCPM-V
/// 4.7), a position on the image's canvas. The older MiniCPM-V releases (2.5, 2.6, 4.0, 4.5, MiniCPM-o) slice the same way
/// with <c>spatial_merge_size</c> 1 and end in a perceiver resampler (<c>resampler.queries</c> Q > 0, see <see cref="ResamplerQueries"/>): every view
/// becomes Q rows. <c>tile.image_id</c> (bool, default true) writes the image id; <c>tile.slice_frame</c> <c>image</c> (MiniCPM-Llama3-V 2.5) frames
/// all slices by one <c>&lt;slice&gt;</c> … <c>&lt;/slice&gt;</c> and every slice by <c>image_begin_token</c> / <c>image_end_token</c> instead;</item>
/// <item>Llama 4 towers (<c>tile.layout</c> <c>llama4</c>, Llama4ImageProcessor): among the canvases of whole tiles with at most <c>tile.max_tiles</c>
/// (max_patches, 16) tiles, the one that needs the smallest enlargement, else the least shrinking (ties: the smaller canvas); the image is resized
/// without distortion to fit it (enlarged only up to one tile side), padded with black on the right and bottom and cut into tiles; with more than one
/// tile the whole image resized to one tile follows as global view. Every view has its own class row (<c>class_token</c>; the class row of the
/// position table is its last row) and attends on its own; <c>normalize.bfloat16</c> (bool) rounds the rescaled and the normalized pixels to bfloat16
/// as the processor does; <c>vision.pre_norm</c> norms every trunk row after the position embedding; <c>merger.down_activation</c> (bool) applies
/// the merger activation after <c>vision.merger.down</c> too, before <c>vision.merger.out</c>. Prompt: <c>image_begin_token</c>, for a tiled image per
/// tile row its tiles' rows with <c>&lt;|tile_x_separator|&gt;</c> between two tiles and <c>&lt;|tile_y_separator|&gt;</c> after the row, then
/// <c>tile.global_token</c>, the global view's rows and <c>image_end_token</c>;</item>
/// <item>preprocessing: <c>image_mean</c>, <c>image_std</c> (float[in_channels]), <c>min_pixels</c>, <c>max_pixels</c>
/// (long; 0 = unlimited; bounds of the resized image area).</item>
/// </list>
/// <para><b>Weights</b> (<c>.weight</c>/<c>.bias</c> pairs unless noted; linear weights are [out, in]):
/// <c>vision.patch_embed.{weight,bias}</c> — weight [hidden, in_channels·temporal_patch_size·patch_size²], the patch
/// convolution flattened in (channel, frame, row, col) order; <c>vision.position_embedding.weight</c> [count, hidden]; with <c>class_token</c>
/// <c>vision.class_embedding</c> and <c>vision.class_position_embedding</c> [hidden] (their sum is the class row);
/// per layer <c>vision.layers.{i}.</c>: <c>input_norm</c> and <c>post_attention_norm</c> (LayerNorm weight+bias), optionally the layer scales
/// <c>attention.layer_scale</c> and <c>mlp.layer_scale</c> [hidden] (per-channel factors of the attention and MLP outputs before their residuals; InternViT),
/// <c>attention.qkv</c> (fused [3·hidden, hidden], rows ordered q | k | v, each head-major) or separate <c>attention.q</c>, <c>attention.k</c>,
/// <c>attention.v</c>, then <c>attention.o</c>, <c>mlp.up</c>, <c>mlp.down</c> and optionally <c>mlp.gate</c> (gated MLP: act(gate)·up); norms
/// without <c>.bias</c> when <c>norm.type</c> is <c>rms</c>; the patch embedding's bias is optional; optionally <c>vision.patch_input_norm</c> (a norm of the flattened pixel patches [patch_dim], before the patch
/// embedding; Gemma 4 unified), <c>vision.patch_norm</c> (a norm of the patch embeddings, before the position embedding is added),
/// <c>vision.pre_norm</c> (a norm of every trunk input row, position embedding and class row included, before the first layer; Inkling 2, Llama 4, Gemma 4 unified) and <c>vision.post_norm</c> (a norm of
/// the trunk output, before the merger); the patch merger: optionally <c>vision.merger.norm</c> (applied per patch before merging, epsilon
/// <c>merger.norm_eps</c>), optionally <c>vision.merger.downsample</c> [out_hidden, m²·hidden] (a linear map of the merged row, with bias) and
/// <c>vision.merger.proj</c> + <c>vision.merger.proj_norm</c> (linear, LayerNorm with weight and bias, exact GELU), then the MLP
/// <c>vision.merger.up</c>, optional <c>vision.merger.gate</c> (gated: act(gate)·up) and <c>vision.merger.down</c>, then optionally
/// <c>vision.merger.row_separator</c> [width of down's output] (with <c>merger.row_separator</c>), <c>vision.merger.out</c> (a linear map to
/// out_hidden, with bias, applied to the merged rows and the separator), <c>vision.merger.begin</c> and <c>vision.merger.end</c> [out_hidden]
/// (with <c>merger.boundary</c>) and <c>vision.merger.out_norm</c> (a norm of every output row, merger norm type and epsilon); the Qwen merger has
/// <c>vision.merger.up</c> [m²·hidden, m²·hidden] and <c>vision.merger.down</c> [out_hidden, m²·hidden]; per DeepStack layer i
/// <c>vision.deepstack.{i}.norm</c> (LayerNorm over m²·hidden, applied after merging), <c>vision.deepstack.{i}.up</c> and
/// <c>vision.deepstack.{i}.down</c> (shapes of the merger's; same activation).</para>
/// <para><b>Graph contract</b> (<see cref="WellKnown.VisionEncodeGraph"/>): inputs <see cref="PatchesInput"/> [N, K],
/// <see cref="PositionsInput"/> i32 [N, 2] (row, col), <see cref="EmbeddingIndexInput"/> i32 [N, taps],
/// <see cref="EmbeddingWeightInput"/> f32 [N, taps] (<see cref="PositionTaps"/>), and with windowed attention <see cref="WindowSpansInput"/> i32 [N, 2] (first patch and patch count
/// of each patch's window) and <see cref="WindowOrderInput"/> i32 [M] (for each output row in merge-window raster order, its row in window order); symbols <c>N</c> = patches, <c>M</c> = N / m² (the merger reshapes N → M); output <see cref="EmbeddingsOutput"/> f32 [M, <see cref="EmbeddingWidth"/>]. Patches are ordered in merge-window
/// order, or window by window with windowed attention (see <see cref="VisionPreprocessor"/>); the output rows are always in merge-window raster order.
/// With a row separator or boundary rows the graph also takes <see cref="LayoutInput"/> i32 [R] (symbol <see cref="OutputSymbol"/>): for each output
/// row, its row in the table [merged rows (M) | class row | separator | begin | end] (the entries the model has, in that order); the output is then
/// [R, width]. A tiled tower with a class token (InternVL) or an untiled one without output layout (Inkling 2; one view) runs its trunk on S = N + views rows: <see cref="TrunkOrderInput"/> i32 [S] (symbol
/// <see cref="TrunkSymbol"/>) gives each trunk row's row in [patches (N) | class row], <see cref="PatchRowsInput"/> i32 [N] each patch's trunk row (the
/// class rows are dropped before the merger), and for tiled towers <see cref="WindowSpansInput"/> is then [S, 2] in trunk rows (each view with its class row first).
/// A tower with a ViT merger (<c>vit_merger.layer</c>) also takes <see cref="VitMergerSpansInput"/> i32 [N, 2] (the 2×2 window of each patch; patches
/// are then ordered by merge window, inside it by 2×2 window, inside that in raster order) and <see cref="MergedSpansInput"/> i32 [P, 2] (each merged
/// row's view, symbol <see cref="VitMergedSymbol"/> P = N / 4).
/// A tower with a perceiver resampler (<c>resampler.queries</c> Q) ends in it instead of the patch merger (<c>vision.resampler.*</c>): keys and values
/// are the LayerNorm <c>kv_norm</c> of <c>kv_proj</c>(trunk rows) (no bias), the keys plus the 2-D sincos embedding of each patch's (row, col) in its view
/// (width W = the output width: [sin(col·ω), cos(col·ω), sin(row·ω), cos(row·ω)], ω_i = 10000^(−i / (W/4))); the queries are the learned
/// <c>query</c> rows [Q, W] after the LayerNorm <c>q_norm</c>; multi-head cross-attention (<c>attention.{q,k,v,o}</c>, <c>resampler.head_count</c> heads,
/// default W / 128) of each output row over its view's patches, then the LayerNorm <c>post_norm</c> and <c>proj</c> (no bias). Its inputs are
/// <see cref="ResamplerQueriesInput"/> i32 [R] (each output row's query) and <see cref="ResamplerSpansInput"/> i32 [R, 2] (each output row's view; symbol
/// <see cref="OutputSymbol"/> R = views · Q).
/// Inputs are produced by <see cref="VisionPreprocessor"/>.</para>
/// </remarks>
internal sealed record VisionParameters
{
    internal const string PropertyPrefix = "vision.";
    /// <summary>Name of the patches input of the vision-encode graph, f32 [N, <see cref="PatchDim"/>].</summary>
    public const string PatchesInput = "patches";
    /// <summary>Name of the (row, col) positions input of the vision-encode graph, i32 [N, 2].</summary>
    public const string PositionsInput = "positions";
    /// <summary>Name of the position-embedding tap indices input, i32 [N, 4].</summary>
    public const string EmbeddingIndexInput = "position_embedding_index";
    /// <summary>Name of the position-embedding tap weights input, f32 [N, 4].</summary>
    public const string EmbeddingWeightInput = "position_embedding_weight";
    /// <summary>Name of the windowed-attention spans input, i32 [N, 2]: first patch and patch count of the window of each patch.</summary>
    public const string WindowSpansInput = "window_spans";
    /// <summary>Name of the window-order input, i32 [M]: the window-ordered row of each output row (merge-window raster order).</summary>
    public const string WindowOrderInput = "window_order";
    /// <summary>Name of the output-layout input, i32 [R]: per output row, its row in [merged rows | separator | begin | end].</summary>
    public const string LayoutInput = "output_layout";
    /// <summary>Name of the trunk-order input of a tiled tower with a class token, i32 [S]: per trunk row, its row in [patches | class row].</summary>
    public const string TrunkOrderInput = "trunk_order";
    /// <summary>Name of the patch-rows input of a tiled tower with a class token, i32 [N]: per patch, its trunk row.</summary>
    public const string PatchRowsInput = "patch_rows";
    /// <summary>Name of the ViT merger's window-spans input, i32 [N, 2]: first patch and patch count (4) of each patch's 2×2 window.</summary>
    public const string VitMergerSpansInput = "vit_merger_spans";
    /// <summary>Name of the attention-spans input of the layers after the ViT merger, i32 [P, 2]: first merged row and row count of each row's view.</summary>
    public const string MergedSpansInput = "merged_window_spans";
    /// <summary>
    /// Name of the convolution-neighbours input of a tower with convolution layers, i32 [N, k²]: per patch, the rows of the patches under the k×k
    /// kernel (taps in raster order, centred on the patch), N for a tap outside the patch's view (the zero padding).
    /// </summary>
    public const string ConvNeighborsInput = "conv_neighbors";
    /// <summary>Name of the perceiver resampler's query input, i32 [R]: per output row, its learned query.</summary>
    public const string ResamplerQueriesInput = "resampler_queries";
    /// <summary>Name of the perceiver resampler's spans input, i32 [R, 2]: first patch and patch count of each output row's view.</summary>
    public const string ResamplerSpansInput = "resampler_spans";
    /// <summary>MiniCPM-V 2.5's slice framing (one &lt;slice&gt; block, every slice framed like the overview), see <see cref="SliceFrame"/>.</summary>
    public const string ImageSliceFrame = "image";
    /// <summary>Name of the output of the vision-encode graph, f32 [M, <see cref="EmbeddingWidth"/>].</summary>
    public const string EmbeddingsOutput = "embeddings";
    /// <summary>
    /// <see cref="ImagePrompt"/> of Kimi K3.1: <c>&lt;|media_begin|&gt;</c>, the text <c>image {width}x{height}</c> of the original image size,
    /// <c>&lt;|media_content|&gt;</c>, the image rows, <c>&lt;|media_end|&gt;</c>.
    /// </summary>
    public const string KimiK31ImagePrompt = "kimi_k31";
    /// <summary>The image placeholder of the Qwen-VL chat templates, the default <see cref="ImageToken"/>.</summary>
    public const string DefaultImageToken = "<|image_pad|>";
    /// <summary>Symbol of the patch count N.</summary>
    public const string PatchSymbol = "N";
    /// <summary>Symbol of the merged token count M (N divided by <see cref="MergeUnit"/>).</summary>
    public const string MergedSymbol = "M";
    /// <summary>Symbol of the row count P = N / 4 after the ViT merger (<see cref="VitMergerLayer"/>).</summary>
    public const string VitMergedSymbol = "P";
    /// <summary>Symbol of the output row count R of a tower with a <see cref="LayoutInput"/>.</summary>
    public const string OutputSymbol = "R";
    /// <summary>Symbol of the trunk row count S (patches plus one class row per view) of a tiled tower with a class token.</summary>
    public const string TrunkSymbol = "S";
    /// <summary>Rotation pairs (i, i + head_dim/2), the default <see cref="RopeLayout"/>.</summary>
    public const string PairedRopeLayout = "paired";
    /// <summary>One half of the head per axis, each rotated on its own (Gemma 4), see <see cref="RopeLayout"/>.</summary>
    public const string SplitRopeLayout = "split";
    /// <summary>Rotation pairs (2i, 2i + 1), rows on the first half of the pairs, columns on the second (Pixtral), see <see cref="RopeLayout"/>.</summary>
    public const string InterleavedRopeLayout = "interleaved";
    /// <summary>
    /// Rotation pairs (2i, 2i + 1), columns on the first half of the pairs, rows on the second, both with the frequencies base^(-4i/head_dim)
    /// (Inkling 2, transformers' rotate_pairwise; Llama 4), see <see cref="RopeLayout"/>.
    /// </summary>
    public const string PairwiseRopeLayout = "pairwise";
    /// <summary>
    /// Rotation pairs (2i, 2i + 1) alternating between the axes: pair 2j by the column, pair 2j + 1 by the row, both with base^(-4j/head_dim) (MoonViT's
    /// complex rope as Kimi-VL stores it), see <see cref="RopeLayout"/>.
    /// </summary>
    public const string AlternatingRopeLayout = "alternating";
    /// <summary>The aspect-preserving resize within <c>min_pixels</c> / <c>max_pixels</c>, the default <see cref="ResizeMode"/>.</summary>
    public const string SmartResize = "smart";
    /// <summary>The largest image within <c>max_pixels</c> (Gemma 4), see <see cref="ResizeMode"/>.</summary>
    public const string FitBudgetResize = "fit_budget";
    /// <summary>No resize, the image padded to whole merge units with <see cref="PadValue"/> (Inkling 2), see <see cref="ResizeMode"/>.</summary>
    public const string PadResize = "pad";
    /// <summary>
    /// MoonViT's navit resize (Kimi-VL / K2.5 / K3.1), see <see cref="ResizeMode"/>: scaled down (never up) so that it has at most max_pixels / patch_size² patches
    /// and at most <see cref="ResizeSideLimit"/> patches per side, then padded like <see cref="PadResize"/>.
    /// </summary>
    public const string NavitResize = "navit";
    /// <summary>
    /// transformers' PixtralImageProcessor resize (Hugging Face Mistral 3 / Pixtral), see <see cref="ResizeMode"/>: the longer side shrunk to
    /// <see cref="LongestEdge"/>, both sides rounded up to whole merge units.
    /// </summary>
    public const string LongestEdgeResize = "longest_edge";
    /// <summary>The Qwen-VL M-RoPE image positions, the default <see cref="ImagePositions"/>.</summary>
    public const string MropeImagePositions = "mrope";
    /// <summary>HunyuanVL's sequential image positions (see <see cref="ImagePositions"/>).</summary>
    public const string SequentialImagePositions = "sequential";
    /// <summary>CogVLM's grouped image positions (see <see cref="ImagePositions"/>).</summary>
    public const string GroupedImagePositions = "grouped";
    /// <summary>MiniCPM-V 4.7's canvas positions (see <see cref="ImagePositions"/>; <see cref="MiniCpmVTileLayout"/> only).</summary>
    public const string CanvasImagePositions = "canvas";
    /// <summary>The √hidden-scaled mean of a pooled merge unit (Gemma 4), the default <see cref="PoolScale"/>.</summary>
    public const string SqrtHiddenPoolScale = "sqrt_hidden";
    /// <summary>The plain mean of a pooled merge unit (Gemma 3), see <see cref="PoolScale"/>.</summary>
    public const string MeanPoolScale = "mean";
    /// <summary>The Idefics3 / SmolVLM prompt layout of a tiled image, see <see cref="TileLayout"/>.</summary>
    public const string Idefics3TileLayout = "idefics3";
    /// <summary>The LFM2-VL tiling and prompt layout, see <see cref="TileLayout"/>.</summary>
    public const string Lfm2TileLayout = "lfm2";
    /// <summary>The horizontal resize pass first (torchvision, Pillow before 11), the default <see cref="ResizePassOrder"/>.</summary>
    public const string HorizontalResizePassOrder = "horizontal";
    /// <summary>Pillow 11+'s pass order (vertical first when the height shrinks by more than twice the width's pixels), see <see cref="ResizePassOrder"/>.</summary>
    public const string PillowResizePassOrder = "pillow";
    /// <summary>Pillow's 8-bit fixed point (22 fraction bits), the default <see cref="ResizeArithmetic"/>.</summary>
    public const string PillowResizeArithmetic = "pillow";
    /// <summary>torchvision / PyTorch's uint8 fixed point (int16 taps, per-axis fraction bits; horizontal pass first), see <see cref="ResizeArithmetic"/>, the default <see cref="VideoResizeArithmetic"/>.</summary>
    public const string TorchvisionResizeArithmetic = "torchvision";
    /// <summary>The InternVL dynamic tiling (tiles, then the thumbnail) and its framed prompt, see <see cref="TileLayout"/>.</summary>
    public const string InternVlTileLayout = "internvl";
    /// <summary>MiniCPM-V's llava-uhd slicing (the overview, then the slices) and its prompt, see <see cref="TileLayout"/>.</summary>
    public const string MiniCpmVTileLayout = "minicpmv";
    /// <summary>Llama 4's tiling (the best-fit tile canvas, padded; tiles, then the global view) and its prompt, see <see cref="TileLayout"/>.</summary>
    public const string Llama4TileLayout = "llama4";
    /// <summary>NaViT's nearest bucket of the learned position grid (one tap per patch), see <see cref="PositionInterpolation"/>.</summary>
    public const string BucketInterpolation = "bucket";
    /// <summary>NaViT's bucket of a view seen as one row of patches (MiniCPM-Llama3-V 2.5's packed views), see <see cref="PositionInterpolation"/>.</summary>
    public const string BucketRowInterpolation = "bucket_row";
    /// <summary>
    /// PyTorch's <c>interpolate(mode="bilinear", align_corners=False, antialias=True)</c> of the learned grid to the patch grid (SigLIP 2 NaFlex), see
    /// <see cref="PositionInterpolation"/>: every patch has a dense row of weights over the whole grid.
    /// </summary>
    public const string AntialiasedBilinearInterpolation = "bilinear_antialias";
    /// <summary>Every row of an image uses the media weight set, the default <see cref="MediaWeightRows"/>.</summary>
    public const string AllMediaWeightRows = "all";
    /// <summary>Every row of an image but its last uses the media weight set (CogVLM, see <see cref="MediaWeightRows"/>).</summary>
    public const string AllButLastMediaWeightRows = "all_but_last";
    /// <summary>The language model attends causally over an image's rows, the default <see cref="ImageAttention"/>.</summary>
    public const string CausalImageAttention = "causal";
    /// <summary>The rows of one image attend to each other in the language model (Gemma 3), see <see cref="ImageAttention"/>.</summary>
    public const string BidirectionalImageAttention = "bidirectional";
    /// <summary>
    /// The rows of one image attend to each other in the language model's sliding-window layers only, the full-attention layers stay causal
    /// (Gemma 4 26B-A4B / 31B), see <see cref="ImageAttention"/>.
    /// </summary>
    public const string SlidingBidirectionalImageAttention = "bidirectional_sliding";
    /// <summary>
    /// A prefix language model (PaliGemma): the prompt's images go before all of its text rows and every row of the assembled prompt, image or
    /// text, attends to every other row of the prompt; the rows after it stay causal. See <see cref="ImageAttention"/>.
    /// </summary>
    public const string PrefixImageAttention = "prefix";

    /// <summary>Number of transformer layers in the tower.</summary>
    public int LayerCount { get; init; }
    /// <summary>Width of the tower's hidden states; a multiple of <see cref="HeadCount"/>.</summary>
    public int HiddenSize { get; init; }
    /// <summary>Width of the feed-forward hidden layer.</summary>
    public int FfnHiddenSize { get; init; }
    /// <summary>Attention heads per layer.</summary>
    public int HeadCount { get; init; }
    /// <summary>Key <c>head_dim</c>: the width of one attention head when it is not hidden_size / head_count (Kimi K3.1); 0 = hidden_size / head_count.</summary>
    public int HeadDimension { get; init; }
    /// <summary>Epsilon of the layer norms.</summary>
    public float NormEps { get; init; } = 1e-6f;
    /// <summary>Activation of the trunk MLP: "gelu_tanh", "gelu", "silu" or "quick_gelu".</summary>
    public string Activation { get; init; } = "gelu_tanh";
    /// <summary>Kind of every norm of the tower and merger: "layer" (LayerNorm with bias) or "rms".</summary>
    public string NormType { get; init; } = "layer";
    /// <summary>Where the trunk's norms sit: "pre" (normed sub-layer input) or "post" (normed sub-layer output, EVA2-CLIP).</summary>
    public string NormPlacement { get; init; } = "pre";
    /// <summary>Whether a learned class row joins the patches in the trunk (dropped before the merger output).</summary>
    public bool ClassToken { get; init; }
    /// <summary>Side of the fixed square images are resized to, or 0 for the aspect-preserving resize within the pixel bounds.</summary>
    public int ImageSize { get; init; }
    /// <summary>Side of the square attention windows in merged tokens, or 0 for attention over the whole image in every layer.</summary>
    public int WindowSize { get; init; }
    /// <summary>With <see cref="WindowSize"/>: the layers that attend over the whole image (ascending).</summary>
    public int[] FullAttentionLayers { get; init; } = [];
    /// <summary>Side of a square patch in pixels.</summary>
    public int PatchSize { get; init; }
    /// <summary>Frames per patch; a still image is repeated to fill it.</summary>
    public int TemporalPatchSize { get; init; } = 1;
    /// <summary>Colour channels of the input (3 for RGB).</summary>
    public int InChannels { get; init; } = 3;
    /// <summary>Side m of the window of neighbouring patches merged into one output token.</summary>
    public int SpatialMergeSize { get; init; } = 1;
    /// <summary>Entries of the learned absolute position grid (a perfect square), or 0 for none.</summary>
    public int PositionEmbeddingCount { get; init; }
    /// <summary>
    /// How the learned position grid is resampled to the image grid: "bilinear" (align_corners, 4 taps per patch), "bilinear_half_pixel"
    /// (PyTorch's bilinear resize to the patch grid with align_corners off, 4 taps per patch; HunyuanVL), "bicubic" (PyTorch
    /// grid_sample at the patch centres, align_corners off, border padding, A = −0.75; 16 taps per patch; GLM-4V) or
    /// <see cref="AntialiasedBilinearInterpolation"/> (the antialiased bilinear resize, as dense weights over the grid; LFM2-VL) or
    /// <see cref="BucketInterpolation"/> (NaViT's nearest bucket, MiniCPM-V) or <see cref="BucketRowInterpolation"/> (the bucket of a view packed into one
    /// row of patches, MiniCPM-Llama3-V 2.5).
    /// </summary>
    public string PositionInterpolation { get; init; } = "bilinear";
    /// <summary>
    /// With "bilinear_half_pixel": an offset added to the image grid's side in the scale factor, (count + offset) / side (llama.cpp's Hunyuan v4 Flash
    /// resample, PyTorch's interpolate with scale_factor (count + 0.1) / side); 0, the default, is the plain resize to the patch grid.
    /// </summary>
    public float PositionScaleOffset { get; init; }
    /// <summary>Base of the axial 2-D rotary position embedding, or 0 for none.</summary>
    public float RopeBase { get; init; }
    /// <summary>
    /// Rotary layout: <see cref="PairedRopeLayout"/> (rotation pairs (i, i + head_dim/2)), <see cref="SplitRopeLayout"/> (Gemma 4: one half per axis) or
    /// <see cref="InterleavedRopeLayout"/> (Pixtral: adjacent pairs, the even frequencies on the rows, the odd ones on the columns) or
    /// <see cref="PairwiseRopeLayout"/> (Inkling 2, Llama 4: adjacent pairs, the first half by the column, the second by the row, the same frequencies).
    /// </summary>
    public string RopeLayout { get; init; } = PairedRopeLayout;
    /// <summary>Whether the position embedding is two tables (x then y) summed per patch instead of a resampled grid (Gemma 4).</summary>
    public bool AxialPositionEmbedding { get; init; }
    /// <summary>Attention scale; 0 = 1/√head_dim.</summary>
    public float AttentionScale { get; init; }
    /// <summary>Whether every head's query and key are RMS-normed (<c>attention.q_norm</c>, <c>attention.k_norm</c>).</summary>
    public bool QkNorm { get; init; }
    /// <summary>Key / value heads of grouped-query attention; 0 = <see cref="HeadCount"/>.</summary>
    public int KvHeadCount { get; init; }
    /// <summary>Trunk layers that are gated depthwise-convolution blocks instead of attention (ascending; LFM3-VL).</summary>
    public int[] ConvLayers { get; init; } = [];
    /// <summary>Side of the depthwise kernel of the convolution layers (odd).</summary>
    public int ConvKernelSize { get; init; } = 3;
    /// <summary>Whether the values are RMS-normed without a weight.</summary>
    public bool ValueNorm { get; init; }
    /// <summary>Whether a merge unit is averaged (and scaled by √hidden) instead of concatenated.</summary>
    public bool MergerPool { get; init; }
    /// <summary>Scale of a pooled merge unit: <see cref="SqrtHiddenPoolScale"/> (Gemma 4) or <see cref="MeanPoolScale"/> (Gemma 3).</summary>
    public string PoolScale { get; init; } = SqrtHiddenPoolScale;
    /// <summary>Filter of the image resize (antialiased when shrinking).</summary>
    public ImageResampleFilter ResizeFilter { get; init; } = ImageResampleFilter.Bicubic;
    /// <summary>Pass order of the separable resize: <see cref="HorizontalResizePassOrder"/> or <see cref="PillowResizePassOrder"/>.</summary>
    public string ResizePassOrder { get; init; } = HorizontalResizePassOrder;
    /// <summary>
    /// Fixed-point arithmetic of the image resize: <see cref="PillowResizeArithmetic"/> (Hugging Face's slow processors, PIL) or
    /// <see cref="TorchvisionResizeArithmetic"/> (fast processors, which resize uint8 tensors with torchvision; takes the horizontal pass order).
    /// </summary>
    public string ResizeArithmetic { get; init; } = PillowResizeArithmetic;
    /// <summary>
    /// Fixed-point arithmetic of the video frame resize: <see cref="TorchvisionResizeArithmetic"/> (Hugging Face's video processors and qwen-vl-utils
    /// resize uint8 frames with torchvision) or <see cref="PillowResizeArithmetic"/> (with <see cref="ResizePassOrder"/>; image processors that took
    /// videos as PIL frames).
    /// </summary>
    public string VideoResizeArithmetic { get; init; } = TorchvisionResizeArithmetic;

    /// <summary>The image resize's semantics (<see cref="ResizeArithmetic"/> and <see cref="ResizePassOrder"/>).</summary>
    internal ImageResizeReference ImageResizeReference => Reference(ResizeArithmetic);

    /// <summary>The video frame resize's semantics (<see cref="VideoResizeArithmetic"/> and <see cref="ResizePassOrder"/>).</summary>
    internal ImageResizeReference VideoResizeReference => Reference(VideoResizeArithmetic);
    /// <summary>Side of the square tiles a tiled tower (Idefics3) cuts the image into, in pixels; 0 = no tiling.</summary>
    public int TileSize { get; init; }
    /// <summary>With <see cref="TileSize"/>: the longer side of the image before it is fitted to whole tiles; with <see cref="LongestEdgeResize"/>: the longest side of a resized image.</summary>
    public int LongestEdge { get; init; }
    /// <summary>
    /// Tiling and prompt layout of a tiled image: <see cref="Idefics3TileLayout"/>, <see cref="Lfm2TileLayout"/>, <see cref="InternVlTileLayout"/>,
    /// <see cref="MiniCpmVTileLayout"/> or <see cref="Llama4TileLayout"/>, or empty without tiling.
    /// </summary>
    public string TileLayout { get; init; } = "";
    /// <summary>With <see cref="TileLayout"/>: text of the token that precedes the overview's rows.</summary>
    public string TileGlobalToken { get; init; } = "";
    /// <summary>LFM2 and InternVL tiling: fewest tiles of a tile grid.</summary>
    public int MinTiles { get; init; } = 2;
    /// <summary>LFM2 and InternVL tiling: most tiles of a tile grid; MiniCPM-V: most slices.</summary>
    public int MaxTiles { get; init; } = 10;
    /// <summary>LFM2 tiling: an image is tiled when its area (rounded to whole merge units) exceeds max_pixels times this factor.</summary>
    public float MaxPixelsTolerance { get; init; } = 2f;
    /// <summary>LFM2 tiling: whether a tiled image is followed by its thumbnail (the smart-resized image).</summary>
    public bool UseThumbnail { get; init; } = true;
    /// <summary>Whether the pooled rows are standardized with <c>vision.std_bias</c> / <c>vision.std_scale</c>.</summary>
    public bool Standardize { get; init; }
    /// <summary>Whether the normalized pixels are rounded to bfloat16 as the processor computes them (Llama 4: rescale and normalize in bfloat16).</summary>
    public bool NormalizeBfloat16 { get; init; }
    /// <summary>
    /// How images are resized: <see cref="SmartResize"/>, <see cref="FitBudgetResize"/>, <see cref="PadResize"/>, <see cref="NavitResize"/> or
    /// <see cref="LongestEdgeResize"/>.
    /// </summary>
    public string ResizeMode { get; init; } = SmartResize;
    /// <summary>With <see cref="NavitResize"/>: the most patches per side (the processor's patch_limit_on_one_side).</summary>
    public int ResizeSideLimit { get; init; } = 512;
    /// <summary>With <see cref="PadResize"/>: the pixel value (0-255 scale, before normalization; may lie outside it) of the padding.</summary>
    public float PadValue { get; init; }
    /// <summary>Text of the token that precedes an image's rows in the prompt; empty for none.</summary>
    public string ImageBeginToken { get; init; } = "";
    /// <summary>Text of the token that follows an image's rows in the prompt; empty for none.</summary>
    public string ImageEndToken { get; init; } = "";
    /// <summary>Width of the produced embeddings; equals the hidden size of the language model.</summary>
    public int OutHiddenSize { get; init; }
    /// <summary>Trunk layer after which the ViT window-attention merger halves the grid (MiniCPM-V 4.6), or −1 for none.</summary>
    public int VitMergerLayer { get; init; } = -1;
    /// <summary>Learned queries of the perceiver resampler that ends the tower (MiniCPM-V 2.5 … 4.5; output rows per view), or 0 for none.</summary>
    public int ResamplerQueries { get; init; }
    /// <summary>Attention heads of the perceiver resampler; 0: the output width / 128.</summary>
    public int ResamplerHeads { get; init; }
    /// <summary>MiniCPM-V layout: whether the prompt writes <c>&lt;image_id&gt;i&lt;/image_id&gt;</c> before the image.</summary>
    public bool ImageId { get; init; } = true;
    /// <summary>
    /// MiniCPM-V layout: "slice" (default) frames every slice by <c>&lt;slice&gt;</c> / <c>&lt;/slice&gt;</c>; <see cref="ImageSliceFrame"/> (2.5) puts
    /// all slices in one <c>&lt;slice&gt;</c> … <c>&lt;/slice&gt;</c> block and frames each by the image begin / end tokens.
    /// </summary>
    public string SliceFrame { get; init; } = "slice";
    /// <summary>
    /// <c>embeddings.text_scaled</c>: the embeddings are divided by the language model's embedding scale (llama.cpp's MiniCPM-V surgery, as llama.cpp
    /// scales image rows with the token embeddings), so the language model multiplies its media rows by that scale too.
    /// </summary>
    public bool TextScaled { get; init; }
    /// <summary>Tower layers whose outputs feed DeepStack mergers (ascending); empty for none.</summary>
    public int[] DeepstackLayers { get; init; } = [];
    /// <summary>Activation of the patch merger MLP: "gelu", "gelu_tanh" or "silu".</summary>
    public string MergerActivation { get; init; } = "gelu";
    /// <summary>Whether the merger activation also follows <c>vision.merger.down</c> (Llama 4's adapter: GELU after both of its layers).</summary>
    public bool MergerDownActivation { get; init; }
    /// <summary>Epsilon of the patch merger's norms; null = <see cref="NormEps"/>.</summary>
    public float? MergerNormEps { get; init; }
    /// <summary>Kind of the patch merger's norms ("layer" or "rms"); null = <see cref="NormType"/>.</summary>
    public string? MergerNormType { get; init; }
    /// <summary>Whether a learned row follows every row of merged tokens in the output (HunyuanVL).</summary>
    public bool RowSeparator { get; init; }
    /// <summary>With <see cref="RowSeparator"/>: whether the last row of merged tokens is followed by the separator too (false: Pixtral's <c>[IMG_BREAK]</c>).</summary>
    public bool RowSeparatorAfterLast { get; init; } = true;
    /// <summary>Whether learned begin and end rows frame the image's output (HunyuanVL).</summary>
    public bool ImageBoundary { get; init; }
    /// <summary>
    /// How the language model positions an image's rows: <see cref="MropeImagePositions"/>, <see cref="SequentialImagePositions"/>,
    /// <see cref="GroupedImagePositions"/> or <see cref="CanvasImagePositions"/> (MiniCPM-V 4.7, with <see cref="MiniCpmVTileLayout"/>: the overview and
    /// the slices of an image share one canvas of M-RoPE positions, see <see cref="Architectures.Qwen35Multimodal"/>).
    /// </summary>
    public string ImagePositions { get; init; } = MropeImagePositions;
    /// <summary>Which image rows use the language model's media weight set: <see cref="AllMediaWeightRows"/> or <see cref="AllButLastMediaWeightRows"/>.</summary>
    public string MediaWeightRows { get; init; } = AllMediaWeightRows;
    /// <summary>
    /// How the language model's attention treats an image's rows (key <c>image_attention</c>): <see cref="CausalImageAttention"/>, or
    /// <see cref="BidirectionalImageAttention"/>, where every row of an image also sees the image's later rows (each still sees all earlier
    /// context; transformers' Gemma 3 <c>token_type_ids</c> mask, llama.cpp's non-causal image batches), or
    /// <see cref="SlidingBidirectionalImageAttention"/>, the same in the sliding-window layers only (transformers' Gemma 4
    /// <c>create_masks_for_vision_model</c> with <c>use_bidirectional_attention</c> "vision", llama.cpp's <c>LLAMA_NON_CAUSAL_TYPE_SWA_ONLY</c>), or
    /// <see cref="PrefixImageAttention"/>: the images go first and the whole prompt is one bidirectional block (transformers' PaliGemma
    /// <c>token_type_ids</c> 0 for image and prompt tokens; <see cref="MultimodalPrompt.Lookahead"/>). The multimodal graph then takes the <see cref="Models.InputRole.AttentionLookahead"/> input.
    /// </summary>
    public string ImageAttention { get; init; } = CausalImageAttention;
    /// <summary>Text of the prompt placeholder that expands to one row per merged image token.</summary>
    public string ImageToken { get; init; } = DefaultImageToken;
    /// <summary>
    /// Plain text the chat template writes for an image instead of <see cref="ImageToken"/> (Kimi K3's <c>&lt;|kimi_image_placeholder|&gt;</c>,
    /// which the tokenizer splits into ordinary tokens); empty for none. <see cref="WithImageTokens"/> replaces it before tokenization.
    /// </summary>
    public string ImagePlaceholder { get; init; } = "";
    /// <summary>The prompt layout of an image's rows: empty (the architecture's own) or <see cref="KimiK31ImagePrompt"/>.</summary>
    public string ImagePrompt { get; init; } = "";

    /// <summary>
    /// Text of the prompt placeholder that expands to a video's rows (key <c>video.token</c>: Qwen2-VL / Qwen2.5-VL <c>&lt;|video_pad|&gt;</c>, Qwen2.5-Omni
    /// <c>&lt;|VIDEO|&gt;</c>); empty when the model takes no video. A video is its frames in groups of <see cref="TemporalPatchSize"/> (one slice each, encoded
    /// like an image of those frames, <see cref="VisionPreprocessor.ProcessVideo"/>); the slices' rows follow each other, slice by slice.
    /// </summary>
    public string VideoToken { get; init; } = "";
    /// <summary>Lower bound of a resized video frame's area in pixels (key <c>video.min_pixels</c>; the Qwen2-VL video processor's 128 · 28²).</summary>
    public long VideoMinPixels { get; init; } = DefaultVideoMinPixels;
    /// <summary>Upper bound of a resized video frame's area in pixels (key <c>video.max_pixels</c>; the Qwen2-VL video processor's 768 · 28²).</summary>
    public long VideoMaxPixels { get; init; } = DefaultVideoMaxPixels;
    /// <summary>
    /// M-RoPE time positions per second of video (key <c>video.positions_per_second</c>): slice t of a video whose slices last s seconds takes time position
    /// ⌊t · s · this⌋ (float32, as transformers; Qwen2.5-VL's <c>tokens_per_second</c>, Qwen2.5-Omni's <c>position_id_per_seconds</c>); 0 gives slice t the
    /// time position t (Qwen2-VL).
    /// </summary>
    public float VideoPositionsPerSecond { get; init; }
    /// <summary>
    /// A video's audio track interleaved with its rows (Qwen2.5-Omni's <c>use_audio_in_video</c>, keys <c>video.audio.*</c>): the chunk length in
    /// seconds (<c>seconds_per_chunk</c>); 0 when the model takes no audio in video. See <see cref="Architectures.Qwen35Multimodal"/>.
    /// </summary>
    public float VideoAudioChunkSeconds { get; init; }
    /// <summary>The token that opens a video's interleaved video / audio rows (key <c>video.audio.begin_token</c>, Qwen2.5-Omni <c>&lt;|audio_bos|&gt;</c>).</summary>
    public string VideoAudioBeginToken { get; init; } = "";
    /// <summary>The token that closes a video's interleaved video / audio rows (key <c>video.audio.end_token</c>, Qwen2.5-Omni <c>&lt;|audio_eos|&gt;</c>).</summary>
    public string VideoAudioEndToken { get; init; } = "";
    /// <summary>The placeholder token of one audio row inside a video (key <c>video.audio.row_token</c>, Qwen2.5-Omni <c>&lt;|AUDIO|&gt;</c>).</summary>
    public string VideoAudioRowToken { get; init; } = "";

    /// <summary>The Qwen2-VL video processor's lower frame bound, 128 · 28² pixels.</summary>
    public const long DefaultVideoMinPixels = 128L * 28 * 28;

    /// <summary>The Qwen2-VL video processor's upper frame bound, 768 · 28² pixels.</summary>
    public const long DefaultVideoMaxPixels = 768L * 28 * 28;

    /// <summary>Whether the model takes video (a <see cref="VideoToken"/>).</summary>
    public bool TakesVideo => VideoToken.Length > 0;

    /// <summary>Whether the model takes a video's audio track interleaved with its rows (<see cref="VideoAudioChunkSeconds"/>).</summary>
    public bool TakesAudioInVideo => TakesVideo && VideoAudioChunkSeconds > 0;

    /// <summary>
    /// <paramref name="prompt"/> with every <see cref="ImagePlaceholder"/> replaced by <see cref="ImageToken"/>, as the model's processor
    /// replaces the template's placeholder text before tokenization; unchanged without an <see cref="ImagePlaceholder"/>.
    /// </summary>
    /// <param name="prompt">The rendered prompt text.</param>
    public string WithImageTokens(string prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        return ImagePlaceholder.Length > 0 ? prompt.Replace(ImagePlaceholder, ImageToken, StringComparison.Ordinal) : prompt;
    }
    /// <summary>Per-channel mean of the input normalization.</summary>
    public float[] ImageMean { get; init; } = [0.5f, 0.5f, 0.5f];
    /// <summary>Per-channel standard deviation of the input normalization.</summary>
    public float[] ImageStd { get; init; } = [0.5f, 0.5f, 0.5f];
    /// <summary>Lower bound of the resized image area in pixels; 0 = unlimited.</summary>
    public long MinPixels { get; init; }
    /// <summary>Upper bound of the resized image area in pixels; 0 = unlimited.</summary>
    public long MaxPixels { get; init; }
    /// <summary>
    /// A convolutional first stage whose feature map replaces the patch embedding (keys <c>sam.*</c>, DeepSeek-OCR); null for a plain ViT.
    /// With it the image is encoded as fixed-size views by <see cref="SamParameters.PixelsInput"/> graphs instead of patches.
    /// </summary>
    public SamParameters? Sam { get; init; }

    /// <summary>Width of one row of the encoder output: the embedding followed by one DeepStack block per DeepStack layer.</summary>
    public int EmbeddingWidth => OutHiddenSize * (1 + DeepstackLayers.Length);
    /// <summary>Width of one attention head: <see cref="HeadDimension"/>, or hidden_size / head_count when that is 0.</summary>
    public int HeadDim => HeadDimension > 0 ? HeadDimension : HiddenSize / HeadCount;
    /// <summary>Width of the queries, keys and values of all heads (head_count · <see cref="HeadDim"/>).</summary>
    public int AttentionWidth => HeadCount * HeadDim;
    /// <summary>Values per patch: in_channels · temporal_patch_size · patch_size².</summary>
    public int PatchDim => InChannels * TemporalPatchSize * PatchSize * PatchSize;
    /// <summary>Whether the output rows are composed through <see cref="LayoutInput"/> (row separators or boundary rows).</summary>
    public bool HasLayout => RowSeparator || ImageBoundary;
    /// <summary>
    /// Whether the class rows join the trunk through <see cref="TrunkOrderInput"/>: every view of a tiled tower has its own (InternVL), an untiled tower
    /// without output layout has one (Inkling 2). Towers with an output layout (CogVLM) append their class row instead.
    /// </summary>
    public bool ClassRowPerView => ClassToken && (TileSize > 0 || !HasLayout);

    /// <summary>Rows an image of <paramref name="mergedHeight"/> × <paramref name="mergedWidth"/> merged tokens occupies in the language model.</summary>
    /// <param name="mergedHeight">Rows of merged tokens.</param>
    /// <param name="mergedWidth">Columns of merged tokens.</param>
    public int OutputTokenCount(int mergedHeight, int mergedWidth)
        => mergedHeight * (mergedWidth + (RowSeparator ? 1 : 0)) - (RowSeparator && !RowSeparatorAfterLast ? 1 : 0) + (ImageBoundary ? 2 : 0);

    /// <summary>
    /// Taps per patch of the position-embedding resampling (<see cref="PositionInterpolation"/>): 4 or 16; 2 for axial tables; the grid size for
    /// <see cref="AntialiasedBilinearInterpolation"/>.
    /// </summary>
    public int PositionTaps => AxialPositionEmbedding ? 2 : PositionInterpolation == "bicubic" ? 16 : PositionInterpolation is BucketInterpolation or BucketRowInterpolation ? 1
        : PositionInterpolation == AntialiasedBilinearInterpolation ? PositionEmbeddingCount : 4;
    /// <summary>Whether the position embedding is the dense product <c>EmbeddingWeight</c> · table (no tap indices, see <see cref="AntialiasedBilinearInterpolation"/>).</summary>
    public bool DensePositionWeights => !AxialPositionEmbedding && PositionInterpolation == AntialiasedBilinearInterpolation;
    /// <summary>Side of the learned position grid.</summary>
    public int PositionGridSide => (int)Math.Round(Math.Sqrt(PositionEmbeddingCount));
    /// <summary>Tiled towers: output rows of the largest tile grid (the longest edge in whole tiles on both sides) plus the overview.</summary>
    public int MaxTiledTokens
    {
        get
        {
            if (TileSize <= 0)
            {
                return 0;
            }

            if (TileLayout == Lfm2TileLayout)
            {
                // The largest grid's tiles plus the thumbnail (at most max_pixels).
                int tileTokens = TileSize / (PatchSize * SpatialMergeSize);
                long unit = (long)PatchSize * SpatialMergeSize * PatchSize * SpatialMergeSize;
                return MaxTiles * tileTokens * tileTokens + (int)(MaxPixels / unit);
            }

            if (TileLayout == MiniCpmVTileLayout)
            {
                // The overview and the slices, each about tile_size² pixels; the rounding of the sides to whole merge units can add a row and a column.
                // With a resampler (merge size 1) these are the patches; its output rows (views × queries) are fewer.
                int viewSide = TileSize / (PatchSize * SpatialMergeSize) + 1;
                return (MaxTiles + 1) * viewSide * viewSide;
            }

            if (TileLayout is InternVlTileLayout or Llama4TileLayout)
            {
                // The largest grid's tiles plus the thumbnail (Llama 4: the global view).
                int tileTokens = TileSize / (PatchSize * SpatialMergeSize);
                return (MaxTiles + 1) * tileTokens * tileTokens;
            }

            int side = (Math.Min(LongestEdge, 4096) + TileSize - 1) / TileSize;
            int perView = TileSize / (PatchSize * SpatialMergeSize);
            return (side * side + 1) * perView * perView;
        }
    }

    /// <summary>
    /// The most merged tokens of an image whose content is limited to <paramref name="tokens"/> merged tokens: <see cref="NavitResize"/> limits the content's
    /// patches as the processor does and the padding to whole merge units adds rows and columns on top, so such towers are compiled for twice the limit;
    /// other modes for the limit itself.
    /// </summary>
    /// <param name="tokens">The token limit of the resize.</param>
    public int PaddedTokenBound(int tokens) => ResizeMode == NavitResize ? 2 * tokens : tokens;

    /// <summary>Patches merged into one output token (m²).</summary>
    public int MergeUnit => SpatialMergeSize * SpatialMergeSize;

    /// <summary>Reads <c>{prefix}{key}</c> entries; null when <c>layer_count</c> is absent (no vision tower).</summary>
    public static VisionParameters? FromMetadata(IReadOnlyDictionary<string, object> md, string prefix)
    {
        if (!md.ContainsKey(prefix + "layer_count"))
        {
            return null;
        }

        T Get<T>(string k, T d) => md.TryGetValue(prefix + k, out var v) ? Convert<T>(v) : d;
        var p = new VisionParameters
        {
            LayerCount = Get<int>("layer_count", 0),
            HiddenSize = Get<int>("hidden_size", 0),
            FfnHiddenSize = Get<int>("ffn_hidden_size", 0),
            HeadCount = Get<int>("head_count", 1),
            HeadDimension = Get("head_dim", 0),
            NormEps = Get("norm_eps", 1e-6f),
            Activation = Get("activation", "gelu_tanh"),
            NormType = Get("norm.type", "layer"),
            NormPlacement = Get("norm.placement", "pre"),
            ClassToken = Get("class_token", false),
            ImageSize = Get("image_size", 0),
            WindowSize = Get("attention.window", 0),
            FullAttentionLayers = Get("attention.full_layers", Array.Empty<int>()),
            PatchSize = Get<int>("patch_size", 0),
            TemporalPatchSize = Get("temporal_patch_size", 1),
            InChannels = Get("in_channels", 3),
            SpatialMergeSize = Get("spatial_merge_size", 1),
            PositionEmbeddingCount = Get("position_embedding_count", 0),
            PositionInterpolation = Get("position_embedding.interpolation", "bilinear"),
            PositionScaleOffset = Get("position_embedding.scale_offset", 0f),
            RopeBase = Get("rope.base", 0f),
            RopeLayout = Get("rope.layout", PairedRopeLayout),
            AxialPositionEmbedding = Get("position_embedding.axial", false),
            AttentionScale = Get("attention.scale", 0f),
            QkNorm = Get("attention.qk_norm", false),
            KvHeadCount = Get("head_count_kv", 0),
            ConvLayers = Get("conv_layers", Array.Empty<int>()),
            ConvKernelSize = Get("conv.kernel_size", 3),
            ValueNorm = Get("attention.v_norm", false),
            MergerPool = Get("merger.pool", false),
            Standardize = Get("standardize", false),
            NormalizeBfloat16 = Get("normalize.bfloat16", false),
            PoolScale = Get("merger.pool.scale", SqrtHiddenPoolScale),
            ResizeFilter = Enum.Parse<ImageResampleFilter>(Get("resize.filter", "bicubic"), ignoreCase: true),
            ResizePassOrder = Get("resize.pass_order", HorizontalResizePassOrder),
            ResizeArithmetic = Get("resize.arithmetic", PillowResizeArithmetic),
            VideoResizeArithmetic = Get("video.resize.arithmetic", TorchvisionResizeArithmetic),
            TileSize = Get("tile_size", 0),
            LongestEdge = Get("resize.longest_edge", 0),
            TileLayout = Get("tile.layout", ""),
            TileGlobalToken = Get("tile.global_token", ""),
            MinTiles = Get("tile.min_tiles", 2),
            MaxTiles = Get("tile.max_tiles", 10),
            MaxPixelsTolerance = Get("tile.max_pixels_tolerance", 2f),
            UseThumbnail = Get("tile.use_thumbnail", true),
            ResizeMode = Get("resize.mode", SmartResize),
            PadValue = Get("resize.pad_value", 0f),
            ResizeSideLimit = Get("resize.side_limit", 512),
            ImageBeginToken = Get("image_begin_token", ""),
            ImageEndToken = Get("image_end_token", ""),
            OutHiddenSize = Get<int>("out_hidden_size", 0),
            MergerActivation = Get("merger.activation", "gelu"),
            MergerDownActivation = Get("merger.down_activation", false),
            MergerNormEps = md.ContainsKey(prefix + "merger.norm_eps") ? Get("merger.norm_eps", 0f) : null,
            MergerNormType = md.ContainsKey(prefix + "merger.norm.type") ? Get("merger.norm.type", "layer") : null,
            RowSeparator = Get("merger.row_separator", false),
            RowSeparatorAfterLast = Get("merger.row_separator.last", true),
            ImageBoundary = Get("merger.boundary", false),
            ImagePositions = Get("image_positions", MropeImagePositions),
            MediaWeightRows = Get("media_weight_rows", AllMediaWeightRows),
            ImageAttention = Get("image_attention", CausalImageAttention),
            ImageToken = Get("image_token", DefaultImageToken),
            ImagePlaceholder = Get("image_placeholder", ""),
            ImagePrompt = Get("image_prompt", ""),
            VideoToken = Get("video.token", ""),
            VideoMinPixels = Get("video.min_pixels", DefaultVideoMinPixels),
            VideoMaxPixels = Get("video.max_pixels", DefaultVideoMaxPixels),
            VideoPositionsPerSecond = Get("video.positions_per_second", 0f),
            VideoAudioChunkSeconds = Get("video.audio.chunk_seconds", 0f),
            VideoAudioBeginToken = Get("video.audio.begin_token", ""),
            VideoAudioEndToken = Get("video.audio.end_token", ""),
            VideoAudioRowToken = Get("video.audio.row_token", ""),
            DeepstackLayers = Get("deepstack_layers", Array.Empty<int>()),
            VitMergerLayer = Get("vit_merger.layer", -1),
            ResamplerQueries = Get("resampler.queries", 0),
            ResamplerHeads = Get("resampler.head_count", 0),
            ImageId = Get("tile.image_id", true),
            SliceFrame = Get("tile.slice_frame", "slice"),
            TextScaled = Get("embeddings.text_scaled", false),
            ImageMean = Get("image_mean", new[] { 0.5f, 0.5f, 0.5f }),
            ImageStd = Get("image_std", new[] { 0.5f, 0.5f, 0.5f }),
            MinPixels = Get("min_pixels", 0L),
            MaxPixels = Get("max_pixels", 0L),
            Sam = SamParameters.FromMetadata(md, prefix),
        };
        p.Validate();
        return p;
    }

    /// <summary>Reads the tower of a built model (<c>vision.*</c> properties); null if the model has none.</summary>
    public static VisionParameters? FromProperties(IReadOnlyDictionary<string, object> props) => FromMetadata(props, PropertyPrefix);

    /// <summary>The tower of a built model, or null.</summary>
    /// <param name="model">The built model.</param>
    public static VisionParameters? Of(ModelDefinition model) => FromProperties(model.Properties);

    /// <summary>Adds the parameters as <c>vision.*</c> properties (what packages store).</summary>
    /// <param name="props">Receives the <c>vision.*</c> entries.</param>
    public void WriteProperties(IDictionary<string, object> props)
    {
        void Set(string k, object v) => props[PropertyPrefix + k] = v;
        Set("layer_count", LayerCount);
        Set("hidden_size", HiddenSize);
        Set("ffn_hidden_size", FfnHiddenSize);
        Set("head_count", HeadCount);
        if (HeadDimension > 0)
        {
            Set("head_dim", HeadDimension);
        }

        Set("norm_eps", NormEps);
        Set("activation", Activation);
        Set("norm.type", NormType);
        if (NormPlacement != "pre")
        {
            Set("norm.placement", NormPlacement);
        }

        if (ClassToken)
        {
            Set("class_token", true);
        }

        if (ImageSize > 0)
        {
            Set("image_size", ImageSize);
        }

        if (WindowSize > 0)
        {
            Set("attention.window", WindowSize);
            Set("attention.full_layers", FullAttentionLayers);
        }

        Set("patch_size", PatchSize);
        Set("temporal_patch_size", TemporalPatchSize);
        Set("in_channels", InChannels);
        Set("spatial_merge_size", SpatialMergeSize);
        Set("position_embedding_count", PositionEmbeddingCount);
        if (PositionInterpolation != "bilinear")
        {
            Set("position_embedding.interpolation", PositionInterpolation);
        }

        if (PositionScaleOffset != 0f)
        {
            Set("position_embedding.scale_offset", PositionScaleOffset);
        }
        Set("rope.base", RopeBase);
        if (RopeLayout != PairedRopeLayout)
        {
            Set("rope.layout", RopeLayout);
        }

        if (AxialPositionEmbedding)
        {
            Set("position_embedding.axial", true);
        }

        if (AttentionScale != 0f)
        {
            Set("attention.scale", AttentionScale);
        }

        if (QkNorm)
        {
            Set("attention.qk_norm", true);
        }

        if (ValueNorm)
        {
            Set("attention.v_norm", true);
        }

        if (KvHeadCount > 0)
        {
            Set("head_count_kv", KvHeadCount);
        }

        if (ConvLayers.Length > 0)
        {
            Set("conv_layers", ConvLayers);
            Set("conv.kernel_size", ConvKernelSize);
        }

        if (MergerPool)
        {
            Set("merger.pool", true);
        }

        if (Standardize)
        {
            Set("standardize", true);
        }

        if (NormalizeBfloat16)
        {
            Set("normalize.bfloat16", true);
        }

        if (ResizeMode != SmartResize)
        {
            Set("resize.mode", ResizeMode);
        }

        if (PadValue != 0f)
        {
            Set("resize.pad_value", PadValue);
        }

        if (ResizeSideLimit != 512)
        {
            Set("resize.side_limit", ResizeSideLimit);
        }

        if (PoolScale != SqrtHiddenPoolScale)
        {
            Set("merger.pool.scale", PoolScale);
        }

        if (ResizeFilter != ImageResampleFilter.Bicubic)
        {
            Set("resize.filter", ResizeFilter.ToString().ToLowerInvariant());
        }

        if (ResizePassOrder != HorizontalResizePassOrder)
        {
            Set("resize.pass_order", ResizePassOrder);
        }

        if (ResizeArithmetic != PillowResizeArithmetic)
        {
            Set("resize.arithmetic", ResizeArithmetic);
        }

        if (VideoResizeArithmetic != TorchvisionResizeArithmetic)
        {
            Set("video.resize.arithmetic", VideoResizeArithmetic);
        }

        if (TileSize <= 0 && ResizeMode == LongestEdgeResize)
        {
            Set("resize.longest_edge", LongestEdge);
        }

        if (TileSize > 0)
        {
            Set("tile_size", TileSize);
            Set("resize.longest_edge", LongestEdge);
            Set("tile.layout", TileLayout);
            Set("tile.global_token", TileGlobalToken);
            if (TileLayout is Lfm2TileLayout or InternVlTileLayout or MiniCpmVTileLayout or Llama4TileLayout)
            {
                Set("tile.min_tiles", MinTiles);
                Set("tile.max_tiles", MaxTiles);
            }

            if (TileLayout == MiniCpmVTileLayout)
            {
                Set("tile.image_id", ImageId);
                Set("tile.slice_frame", SliceFrame);
            }

            if (TileLayout == Lfm2TileLayout)
            {
                Set("tile.max_pixels_tolerance", MaxPixelsTolerance);
                Set("tile.use_thumbnail", UseThumbnail);
            }
        }

        if (ImageBeginToken.Length > 0)
        {
            Set("image_begin_token", ImageBeginToken);
        }

        if (ImageEndToken.Length > 0)
        {
            Set("image_end_token", ImageEndToken);
        }

        Set("out_hidden_size", OutHiddenSize);
        Set("merger.activation", MergerActivation);
        if (MergerDownActivation)
        {
            Set("merger.down_activation", true);
        }
        if (MergerNormEps is float mergerEps)
        {
            Set("merger.norm_eps", mergerEps);
        }

        if (MergerNormType is { } mergerNormType)
        {
            Set("merger.norm.type", mergerNormType);
        }

        if (RowSeparator)
        {
            Set("merger.row_separator", true);
            if (!RowSeparatorAfterLast)
            {
                Set("merger.row_separator.last", false);
            }
        }

        if (ImageBoundary)
        {
            Set("merger.boundary", true);
        }

        if (ImagePositions != MropeImagePositions)
        {
            Set("image_positions", ImagePositions);
        }

        if (MediaWeightRows != AllMediaWeightRows)
        {
            Set("media_weight_rows", MediaWeightRows);
        }

        if (ImageAttention != CausalImageAttention)
        {
            Set("image_attention", ImageAttention);
        }

        if (ImageToken != DefaultImageToken)
        {
            Set("image_token", ImageToken);
        }

        if (ImagePlaceholder.Length > 0)
        {
            Set("image_placeholder", ImagePlaceholder);
        }

        if (ImagePrompt.Length > 0)
        {
            Set("image_prompt", ImagePrompt);
        }

        if (TakesVideo)
        {
            Set("video.token", VideoToken);
            Set("video.min_pixels", VideoMinPixels);
            Set("video.max_pixels", VideoMaxPixels);
            Set("video.positions_per_second", VideoPositionsPerSecond);
        }

        if (VideoAudioChunkSeconds > 0)
        {
            Set("video.audio.chunk_seconds", VideoAudioChunkSeconds);
            Set("video.audio.begin_token", VideoAudioBeginToken);
            Set("video.audio.end_token", VideoAudioEndToken);
            Set("video.audio.row_token", VideoAudioRowToken);
        }

        if (DeepstackLayers.Length > 0)
        {
            Set("deepstack_layers", DeepstackLayers);
        }

        if (VitMergerLayer >= 0)
        {
            Set("vit_merger.layer", VitMergerLayer);
        }

        if (ResamplerQueries > 0)
        {
            Set("resampler.queries", ResamplerQueries);
            Set("resampler.head_count", ResamplerHeads);
        }

        if (TextScaled)
        {
            Set("embeddings.text_scaled", true);
        }

        Set("image_mean", ImageMean);
        Set("image_std", ImageStd);
        Set("min_pixels", MinPixels);
        Set("max_pixels", MaxPixels);
        Sam?.Write(Set);
    }

    private void Validate()
    {
        if (HiddenSize <= 0 || HeadCount <= 0 || HeadDimension < 0 || (HeadDimension == 0 && HiddenSize % HeadCount != 0))
        {
            throw new InvalidDataException($"vision: hidden_size {HiddenSize} must be a multiple of head_count {HeadCount} (or head_dim {HeadDimension} given).");
        }

        if (PatchSize <= 0 || SpatialMergeSize <= 0 || OutHiddenSize <= 0)
        {
            throw new InvalidDataException("vision: patch_size, spatial_merge_size and out_hidden_size must be positive.");
        }

        if (RopeBase > 0 && HeadDim % 4 != 0)
        {
            throw new InvalidDataException($"vision: 2-D rotary embedding needs head_dim % 4 == 0 (head_dim {HeadDim}).");
        }

        if (ImageMean.Length != InChannels || ImageStd.Length != InChannels)
        {
            throw new InvalidDataException("vision: image_mean/std must have in_channels entries.");
        }

        for (int i = 0; i < DeepstackLayers.Length; i++)
        {
            if (DeepstackLayers[i] < 0 || DeepstackLayers[i] >= LayerCount || (i > 0 && DeepstackLayers[i] <= DeepstackLayers[i - 1]))
            {
                throw new InvalidDataException("vision: deepstack_layers must be ascending tower layer indices.");
            }
        }

        if (KvHeadCount < 0 || (KvHeadCount > 0 && HeadCount % KvHeadCount != 0))
        {
            throw new InvalidDataException($"vision: head_count {HeadCount} must be a multiple of head_count_kv {KvHeadCount}.");
        }

        for (int i = 0; i < ConvLayers.Length; i++)
        {
            if (ConvLayers[i] < 0 || ConvLayers[i] >= LayerCount || (i > 0 && ConvLayers[i] <= ConvLayers[i - 1]))
            {
                throw new InvalidDataException("vision: conv_layers must be ascending tower layer indices.");
            }
        }

        if (ConvLayers.Length > 0 && (ConvKernelSize < 1 || ConvKernelSize % 2 == 0 || WindowSize > 0 || TileSize > 0 || ClassToken || VitMergerLayer >= 0 || Sam is not null))
        {
            throw new InvalidDataException(
                $"vision: convolution layers need an odd conv.kernel_size ({ConvKernelSize}) and a plain trunk (no windowed attention, tiles, class token, ViT merger or SAM stage).");
        }

        if (NormType is not ("layer" or "rms") || MergerNormType is not (null or "layer" or "rms"))
        {
            throw new InvalidDataException($"vision: norm.type '{NormType}' / merger.norm.type '{MergerNormType}' is not supported (layer, rms).");
        }

        if (ImagePositions is not (MropeImagePositions or SequentialImagePositions or GroupedImagePositions or CanvasImagePositions)
            || (ImagePositions == CanvasImagePositions && TileLayout != MiniCpmVTileLayout))
        {
            throw new InvalidDataException(
                $"vision: image_positions '{ImagePositions}' is not supported ({MropeImagePositions}, {SequentialImagePositions}, {GroupedImagePositions}, "
                + $"{CanvasImagePositions} with tile.layout '{MiniCpmVTileLayout}').");
        }

        if (MediaWeightRows is not (AllMediaWeightRows or AllButLastMediaWeightRows))
        {
            throw new InvalidDataException($"vision: media_weight_rows '{MediaWeightRows}' is not supported ({AllMediaWeightRows}, {AllButLastMediaWeightRows}).");
        }

        if (ImageAttention is not (CausalImageAttention or BidirectionalImageAttention or SlidingBidirectionalImageAttention or PrefixImageAttention))
        {
            throw new InvalidDataException(
                $"vision: image_attention '{ImageAttention}' is not supported ({CausalImageAttention}, {BidirectionalImageAttention}, {SlidingBidirectionalImageAttention}, {PrefixImageAttention}).");
        }

        if (NormPlacement is not ("pre" or "post" or "sandwich") || ImageSize < 0)
        {
            throw new InvalidDataException($"vision: norm.placement '{NormPlacement}' is not supported (pre, post, sandwich) or image_size {ImageSize} is negative.");
        }

        if (RopeLayout is not (PairedRopeLayout or SplitRopeLayout or InterleavedRopeLayout or PairwiseRopeLayout or AlternatingRopeLayout)
            || ResizeMode is not (SmartResize or FitBudgetResize or PadResize or NavitResize or LongestEdgeResize) || ResizeSideLimit <= 0
            || (ResizeMode == LongestEdgeResize && LongestEdge <= 0))
        {
            throw new InvalidDataException(
                $"vision: rope.layout '{RopeLayout}' (paired, split, interleaved, pairwise, alternating), resize.mode '{ResizeMode}' (smart, fit_budget, pad, navit, longest_edge with resize.longest_edge) or resize.side_limit {ResizeSideLimit} is not supported.");
        }

        if (ClassToken && (WindowSize > 0 || (RopeBase > 0 && (HasLayout || (TileSize > 0 && TileLayout != Llama4TileLayout)))))
        {
            throw new InvalidDataException(
                "vision: a class token needs no windowed attention, and with rotary embedding neither an output layout (boundary rows or row separators) nor tiles (except Llama 4's).");
        }

        if (HasLayout && DeepstackLayers.Length > 0)
        {
            throw new InvalidDataException("vision: row separators and boundary rows are not supported together with DeepStack layers.");
        }

        if (WindowSize < 0 || FullAttentionLayers.Any(l => l < 0 || l >= LayerCount))
        {
            throw new InvalidDataException("vision: attention.window must be >= 0 and attention.full_layers tower layer indices.");
        }

        if (PositionInterpolation is not ("bilinear" or "bilinear_half_pixel" or "bicubic" or AntialiasedBilinearInterpolation or BucketInterpolation or BucketRowInterpolation))
        {
            throw new InvalidDataException(
                $"vision: position_embedding.interpolation '{PositionInterpolation}' is not supported (bilinear, bilinear_half_pixel, bicubic, {AntialiasedBilinearInterpolation}, {BucketInterpolation}, {BucketRowInterpolation}).");
        }

        if (VitMergerLayer >= LayerCount || (VitMergerLayer >= 0 && (SpatialMergeSize % 2 != 0 || TileSize == 0 || ClassToken)))
        {
            throw new InvalidDataException(
                $"vision: vit_merger.layer {VitMergerLayer} must be a trunk layer of a tiled tower without class token whose spatial_merge_size ({SpatialMergeSize}) is even.");
        }

        int resamplerHeads = ResamplerHeads > 0 ? ResamplerHeads : OutHiddenSize / 128;
        if (ResamplerQueries < 0 || (ResamplerQueries > 0 && (SpatialMergeSize != 1 || VitMergerLayer >= 0 || ClassToken || HasLayout || DeepstackLayers.Length > 0
            || WindowSize > 0 || Sam is not null || resamplerHeads <= 0 || OutHiddenSize % resamplerHeads != 0 || OutHiddenSize % 4 != 0)))
        {
            throw new InvalidDataException(
                $"vision: resampler.queries {ResamplerQueries} needs spatial_merge_size 1, no ViT merger, class token, layout rows, DeepStack, windows or SAM stage, and an output width ({OutHiddenSize}) that is a multiple of 4 and of resampler.head_count.");
        }

        if (SliceFrame is not ("slice" or ImageSliceFrame))
        {
            throw new InvalidDataException($"vision: tile.slice_frame '{SliceFrame}' is not supported (slice, {ImageSliceFrame}).");
        }

        if (ResizePassOrder is not (HorizontalResizePassOrder or PillowResizePassOrder))
        {
            throw new InvalidDataException($"vision: resize.pass_order '{ResizePassOrder}' is not supported ({HorizontalResizePassOrder}, {PillowResizePassOrder}).");
        }

        foreach (var (key, arithmetic) in new[] { ("resize.arithmetic", ResizeArithmetic), ("video.resize.arithmetic", VideoResizeArithmetic) })
        {
            if (arithmetic is not (PillowResizeArithmetic or TorchvisionResizeArithmetic))
            {
                throw new InvalidDataException($"vision: {key} '{arithmetic}' is not supported ({PillowResizeArithmetic}, {TorchvisionResizeArithmetic}).");
            }
        }

        if (ResizeArithmetic == TorchvisionResizeArithmetic && ResizePassOrder != HorizontalResizePassOrder)
        {
            throw new InvalidDataException($"vision: resize.arithmetic {TorchvisionResizeArithmetic} takes the {HorizontalResizePassOrder} resize.pass_order (torchvision has no other).");
        }

        if (PoolScale is not (SqrtHiddenPoolScale or MeanPoolScale) || ResizeFilter is not (ImageResampleFilter.Bilinear or ImageResampleFilter.Bicubic or ImageResampleFilter.Lanczos))
        {
            throw new InvalidDataException($"vision: merger.pool.scale '{PoolScale}' ({SqrtHiddenPoolScale}, {MeanPoolScale}) or resize.filter {ResizeFilter} (bilinear, bicubic, lanczos) is not supported.");
        }

        if (TileSize < 0 || (TileSize > 0 && (TileLayout is not (Idefics3TileLayout or Lfm2TileLayout or InternVlTileLayout or MiniCpmVTileLayout or Llama4TileLayout)
            || TileSize % (PatchSize * SpatialMergeSize) != 0
            || (TileLayout == Idefics3TileLayout && LongestEdge < TileSize) || (TileLayout == Lfm2TileLayout && (MinTiles < 1 || MaxTiles < MinTiles || MaxPixels <= 0))
            || ((TileLayout is InternVlTileLayout or MiniCpmVTileLayout or Llama4TileLayout) && (MinTiles < 1 || MaxTiles < MinTiles))
            || WindowSize > 0 || HasLayout || DeepstackLayers.Length > 0 || Sam is not null || (RopeBase > 0 && TileLayout != Llama4TileLayout))))
        {
            throw new InvalidDataException(
                $"vision: tile_size {TileSize} needs tile.layout '{Idefics3TileLayout}' (with resize.longest_edge >= tile_size), '{Lfm2TileLayout}' (with 1 <= tile.min_tiles <= tile.max_tiles and max_pixels) or '{InternVlTileLayout}' / '{MiniCpmVTileLayout}' / '{Llama4TileLayout}' (with 1 <= tile.min_tiles <= tile.max_tiles), a multiple of patch_size·spatial_merge_size and a plain tower (no windows, layout rows, DeepStack, SAM stage or, except for '{Llama4TileLayout}', rotary embedding).");
        }

        if (PositionEmbeddingCount > 0 && !AxialPositionEmbedding && PositionGridSide * PositionGridSide != PositionEmbeddingCount)
        {
            throw new InvalidDataException("vision: position_embedding_count must be a square.");
        }
    }

    private ImageResizeReference Reference(string arithmetic) => arithmetic == TorchvisionResizeArithmetic ? ImageResizeReference.Torchvision
        : ResizePassOrder == PillowResizePassOrder ? ImageResizeReference.Pillow : ImageResizeReference.PillowHorizontalFirst;

    internal static T Convert<T>(object v)
    {
        if (v is T t)
        {
            return t;
        }

        if (typeof(T).IsArray && v is Array src)
        {
            var et = typeof(T).GetElementType()!;
            var dst = Array.CreateInstanceFromArrayType(typeof(T), src.Length);
            for (int i = 0; i < src.Length; i++)
            {
                dst.SetValue(System.Convert.ChangeType(src.GetValue(i), et, CultureInfo.InvariantCulture), i);
            }

            return (T)(object)dst;
        }
        return (T)System.Convert.ChangeType(v, typeof(T), CultureInfo.InvariantCulture);
    }
}
