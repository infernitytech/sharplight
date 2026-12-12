# Model feed

A model feed is "NuGet for models": preconverted, immutable `.slm` packages with signed manifests, listed in a static, paged and
signed JSON index. A feed is a folder: serve it from object storage, any HTTPS server, or a local or network folder (air-gapped
sites). Hosts (Studio, servers built on Sharplight) install from it without talking to the model hub, converting or needing any
importer. The framework library is `Sharplight.ModelFeed`; the builder is `tools/model-feed` (`feedtool`). The manifest of a
converted catalog variant (model description, license, verification, memory and kernel requirements) comes from `Sharplight.Hub`'s
`CatalogManifestFactory` / `CatalogPackageInspector` (#1787), which hosts that convert catalog variants themselves (Sharplight Server) use too.

## Relation to the verified catalog

`catalog/verified-models.json` (docs/verified-catalog.md) stays the source of truth for what was verified. The feed is its published,
installable form:

| Verified catalog (source) | Feed (product) |
|---|---|
| upstream files (GGUF, safetensors, ...) at a pinned commit | the converted `.slm`; hosts never convert |
| entry + variant + companions | one self-contained package per feed variant (`tools/model-feed/feed-models.json`, "Feed models" below); companions (projector, encoders, VAE, vocoder) merged into the `.slm` exactly as `ModelPuller.PullAsync(CatalogInstallPlan)` does, optionally re-quantized by Sharplight |
| `updated` date | a semantic version per package; published versions are immutable |
| no signatures | signed manifests and a signed index |

Only variants of entries with level `verified` or `partial` can be sources, and only what the feed definition lists is published.

## Feed models

`tools/model-feed/feed-models.json` (#1363) says what the official feed publishes. Ids are logical and never name the upstream file
format: a **model** (`gemma4-e4b`, `qwen3.8-27b`, `whisper-large-v3-turbo`) is the package group, a **variant** is the quantization
(`q4-k-m`, `q8-0`, `bf16`, `qat-q4-0`), and the package id is `<model>.<variant>` (`gemma4-e4b.q4-k-m`).

```jsonc
{
  "schemaVersion": 1,
  "models": [
    {
      "id": "gemma4-e4b",                  // [a-z0-9.-], no format name (gguf, safetensors, whispercpp, onnx, ... are rejected)
      "entry": "gemma-4-e4b-it",           // catalog entry: license, publisher, name, verification
      "source": "bf16-safetensors",        // catalog variant the variants are built from (the publisher's own checkpoint)
      "reference": "BF16",                 // optional: what quality tiers refer to (default: the entry's referencePrecision, else the source's)
      "variants": [
        { "id": "q4-k-m", "quantize": "Q4_K_M", "recommended": true },   // converted, then re-quantized by Sharplight
        { "id": "q8-0", "quantize": "Q8_0" },
        { "id": "bf16" },                                                // the source's own weights
        { "id": "qat-q4-0", "entry": "gemma-4-e4b-it-qat", "source": "q4-0-gguf", "label": "Q4_0 QAT" }   // another catalog source
      ]
    }
  ]
}
```

- Sources are the publishers' official checkpoints (google/, Qwen/, mistralai/, openai/; whisper.cpp's ggml conversions for
  Whisper), and the publisher's own quantizations where it ships them (Google's QAT Q4_0, Qwen's FP8, Mistral's GGUFs).
- `quantize` names a llama-quantize mix (`QuantizationMix`: `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, ...): after conversion the package is
  re-quantized with `PackageTools.Quantize` and the CPU requantizer (byte-identical to `llama-quantize` with the same rules,
  docs/model-format.md `quantize`), without an importance matrix unless the variant sets `calibrate`; mixes that need one (IQ1 / IQ2,
  `Q2_K_S`) are rejected without it. The manifest records the mix in `provenance.converter.options.quantize`; the variant's label and quantization are the mix name, its
  quality tier follows the mix (8 bit near-lossless, 5-6 bit high, 4 bit good, 3 bit reduced), its memory figures come from the
  package (the catalog's estimate is for the source), and its verification level is at most `partial`: the summary starts with
  "Quantized by Sharplight to ..." and says that the quantized weights were not compared with the reference, until the variant's
  `verified` note records a passed comparison ("Quality checks" below).
- `calibrate` (with `quantize` only, `true`; #1376): before quantizing, `feedtool build` computes an importance matrix on the converted
  source, llama-imatrix's statistics as `sharplight-convert quantize --calibrate` collects them, from the committed calibration text
  `tools/model-feed/calibration/wikitext-2-train-600k.txt` (wikitext-2 **train**, so the test text the quality check scores stays unseen;
  at most 128 chunks of 512 tokens, fewer when the tokenizer makes fewer), and quantizes with ggml's importance-weighted quantizers. #1368
  measured Qwen3-0.6B Q4_K_M with such a matrix: mean KL vs BF16 0.102 → 0.061, PPL 23.69 → 22.68 (BF16 21.63). The manifest records it in
  `provenance.converter.options` (`imatrix`: the text's file name, `imatrix.sha256`, `imatrix.chunks`: `128x512`, `imatrix.device`) and
  the verification summary says "Quantized by Sharplight to Q4_K_M (llama-quantize's rules, importance matrix from <text>, 128 x 512
  tokens)" instead of "no importance matrix". The pass runs where `feedtool build --calibration-device` says: `auto` (default: the first
  CUDA device when there is one, else the CPU), `cpu:0`, `cuda:0`, `vulkan:0`; `--calibration-text` and `--calibration-chunks` override
  the text and the chunk limit. It loads the whole source on that device: the pass of Qwen3-0.6B takes 163-228 s on the Apple M6's 12 CPU
  cores (~300-400 tokens/s) and 6.4 s on its GPU (`metal:0`), so a 27-31B dense model needs hours on a CPU and RAM for its whole BF16 source
  ([benchmarks/1378.md](benchmarks/1378.md)); time a large model on the feed runner before turning it on. The importance matrix, and
  so the package bytes, depend on the device's rounding: a CPU rebuild reproduces a CPU build, a `metal:0` build differs in bytes (same
  quality), which is why the manifest records `imatrix.device`. Turning `calibrate` on (or changing the text) changes the package bytes
  with the same pins, so the next build is a MINOR version; re-run the quality check (the llama.cpp side with `llama-imatrix` on the same
  text) before keeping or adding the `verified` note.
- `verified` (with `quantize` only): the note of a passed quality check of the quantized weights against their source, e.g.
  `"verified": "wikitext-2 test, 16 x 512 tokens: PPL 12.71 vs 12.52 (BF16), mean KL 0.031, top-1 92.4 %; llama.cpp b12774 Q4_K_M: PPL
  12.73, KL 0.032."`. The manifest then keeps the source's verification level (`verified` when the catalog source is verified, otherwise
  still `partial`) and its summary says "... compared with the source: <note>". Adding it changes only the manifest, so publishing it is a
  PATCH version that reuses the package file.
- Exactly one variant per model is `recommended`; `label`, `quality` and `qualityNote` override the derived values.
- `feedtool build --model <model>` builds every variant of a model, `<model>:<variant>` (or the package id) one. Variants of one source
  are built one after the other: the converted source stays in the store until the last of them (`--keep-source`, which the
  workflow passes when the next variant has the same source), and the unquantized variant, which takes the store's copy, comes last.
- The overlay (`feed-overlay.json`) is keyed by feed model and package ids.

The feed of 2026-12-04 (#1363) replaced every earlier package (catalog-entry ids such as `qwen3-0.6b.q8-0-gguf`, all unlisted in both
channels; installed copies keep working) with Gemma 4 E2B / E4B / 12B / 26B-A4B / 31B, Qwen3.8 27B, Qwen3.6 35B-A3B, Ministral 3
3B / 8B / 14B, Whisper tiny / base / small (and their English-only models), large-v3, large-v3-turbo, Distil-Whisper large-v3.5, and
Silero VAD (Whisper's dependency). Mistral Small 4, DeepSeek-V4.1-Flash and DeepSeek-V4.1 are not in it: their packages (240-510 GB)
exceed the feed runner's disk, and DeepSeek-V4.1 is not public on the Hub.
Qwen3 0.6B and 1.7B (Q8_0, Q4_K_M; #1459) were added afterwards as the feed's smallest chat models: with Ministral 3 3B Q4_K_M
(~4.3 GB with a 4,096-token context) the smallest, Studio's starter flow (3 GiB CPU cap) offered no chat model on machines without a
usable GPU. Their packages need 1.6-3.1 GB with one 4,096-token slot ([benchmarks/1459.md](benchmarks/1459.md)).

RAG models (#2041), for the model sets ("Model sets"): the embedding models BGE small en v1.5, multilingual E5 small, Granite Embedding
311M multilingual r2 and Qwen3 Embedding 4B, the rerankers MiniLM-L6 ms-marco, mmBERT multilingual reranker small, BGE reranker v2 M3
and Qwen3 Reranker 4B, and GLM-OCR as document parser, each one variant with the publisher's own weights.
The sparse embedding models (#2953) OpenSearch neural sparse multilingual v1 (F32) and IBM granite-embedding-30m-sparse (BF16) came
afterwards, also as the publishers' own weights.

## Quality checks

`tools/model-feed/quality/quality-check.py <model> --work <dir> --text wikitext2_test.txt [--llama <llama.cpp>] [--hf-python <python>]`
(#1368) checks the variants Sharplight quantizes for one feed model: it builds them with `feedtool build --keep-source` (or takes
packages from `--packages`, e.g. a `feedtool mirror`), uses the converted BF16 source as the reference and runs `bench/PplBench` on every
package: perplexity on `--sequences` contexts of `--seq` tokens of the text (default 16 x 512, the second half of each scored, BOS first
where the tokenizer adds one: llama-perplexity's scoring) and the KL divergence of the next-token distributions against the BF16 package
(`PplBench --compare --seq --score-from`: mean, median, 99 %, top-1 agreement). With `--llama` it makes the same mixes with llama.cpp from
the same checkpoint (`convert_hf_to_gguf.py --outtype bf16`, `llama-quantize`, `llama-perplexity --kl-divergence`; variants with `calibrate` with `llama-imatrix -f <calibration text> -c 512 --chunks 128` and
`llama-quantize --imatrix`, `--calibration-text` / `--calibration-chunks` change both sides, #1378) and also runs
llama.cpp's GGUFs through PplBench against the same BF16 dump (#1374; `--no-llama-in-sharplight` skips it); with `--hf-python`
it compares the BF16 package with transformers (`tools/model-feed/quality/hf_logits.py`: the token ids of the text and the logits of
the same rows). It prints a markdown table and writes `<work>/<model>.json`.

- **Chat-turn prefix** (`--prefix`, #1375): an instruction-tuned model can be far out of distribution on raw text, and then the check
  measures rounding noise, not the weights. Gemma 4 12B scores raw wikitext at PPL ~730 and 26B-A4B at ~35,000 (transformers float32
  agrees), where Q8_0 has KL 0.24-0.54, and transformers' own bfloat16 run differs from its float32 run by KL 0.14. With
  `--prefix "<|turn>user\nWrite a Wikipedia article.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"` (the template's generation
  prompt; special tokens parsed, after the BOS) every context starts with that turn, the text is the model's reply and the PPL is ~25.
  PplBench and `hf_logits.py` take the same `--prefix`; `llama-perplexity` cannot, so it is skipped and llama.cpp's files are judged in
  PplBench only (which decides anyway). Use it when the BF16 PPL on raw text is in the hundreds or more; say so in the note.
- **Large float32 references**: `--hf-device auto` loads transformers with accelerate's device map (GPU first, then up to 40 GB of RAM,
  then disk; `pip install accelerate`), so a 27-35B model's float32 reference (108-140 GB) runs on one 96 GB GPU. A bfloat16 reference
  adds its own rounding: Qwen3.8-27B's BF16 package is at KL 4.9e-4 / top-1 98.4 % from transformers in bfloat16 and 4.1e-6 / 99.98 %
  from transformers in float32 — compare in float32 where the criteria are tight.

A variant passes, and gets its `verified` note in `feed-models.json`, when

- its PPL and mean KL agree with llama.cpp's for the same mix on the same checkpoint (PPL within 1 %, mean KL within 10 % or 0.002):
  the requantizer is byte-identical to llama-quantize, so a larger gap is a conversion or quantization bug, not quantization noise.
  The comparison that decides is llama.cpp's file run by PplBench (same engine, same reference dump: only the weights differ).
  `llama-perplexity`'s own figures add its engine's error: a CPU build quantizes activations to Q8_K for the K-quant dot products, which
  for Gemma 4 E2B Q6_K gave KL 0.058 where the identical weights give 0.032 in Sharplight (#1374). Its KL mode can also misreport the
  base: "Mean PPL(base)" 195.1 where its own BF16 run gives 221.69 (Gemma 4 E2B, b12774). Report those figures, don't judge by them;
- the BF16 package agrees with transformers (identical token ids, top-1 agreement of at least 99 %, mean KL below 1e-3 against
  transformers in float32, or 5e-3 in bfloat16), which is also what moves a catalog `bf16-safetensors` variant from `partial` to
  `verified` (catalog `level`, then `tools/catalog/Sharplight.CatalogTool -- docs`).

The note gives the text, the numbers and the llama.cpp build; the results go to `docs/benchmarks/<issue>.md`. Sharplight's tied
embedding / output table is one table at the output head's type, where llama.cpp's converter writes a separate `output.weight` at
that type plus a `token_embd` at the mix's base type: llama.cpp's file of a tied model is larger (two tables), and Sharplight's
embedding lookup is a little closer to BF16 (Q6_K instead of Q4_K in Q4_K_M). The first check (Qwen3-0.6B, [benchmarks/1368.md](benchmarks/1368.md)) matched llama.cpp to the third digit.

## Package

A package version is three objects in `packages/<id>/<version>/`:

```
<id>.<version>.slm     the model (container v3)
manifest.json          metadata (below)
manifest.sig           detached signature over the exact bytes of manifest.json
```

- **Id**: lower case `[a-z0-9.-]`, `<catalog entry id>.<catalog variant id>` (`qwen3-0.6b.q8-0-gguf`). Ids are never reused.
- **Version**: SemVer 2. `MAJOR`: other weights or behaviour (new upstream revision); `MINOR`: same weights, rebuilt package (newer
  engine, graphs, added portable code, higher minimum engine); `PATCH`: manifest-only change (same `.slm`, new metadata such as kind, tasks, requirements, license or description; the new
  version's manifest names its own copy of the unchanged file, which the feed stores by copying the earlier object, nothing is rebuilt). Prerelease versions are only chosen when
  a host opts in or a range names one.
- The `.slm` is identified by its SHA-256; device-specific code is never part of a package (it is compiled on the host); portable code
  may be.

### manifest.json

```jsonc
{
  "schemaVersion": 1,
  "id": "qwen3-0.6b.q8-0-gguf",
  "version": "1.0.0",
  "display": { "name": "Qwen3 0.6B", "variant": "Q8_0 GGUF", "family": "Qwen3", "summary": "...", "tags": ["reasoning", "tools"] },
  "group": { "id": "qwen3-0.6b", "name": "Qwen3 0.6B", "variant": "q8-0-gguf", "label": "Q8_0 GGUF", "format": "gguf",
             "quantization": "Q8_0", "bitsPerWeight": 8.5, "recommended": true, "quality": "near-lossless",
             "qualityNote": "Practically identical to BF16.", "reference": "BF16", "size": 645685324, "sourceSize": 639446688 },
  "publisher": { "name": "...", "countryOfOrigin": "CN", "url": "..." },   // who made the model; ISO 3166-1 alpha-2
  "packager": { "name": "Sharplight", "feed": "https://.../models/v1" },     // who converted and signed it
  "license": { "spdx": "apache-2.0", "name": "Apache License 2.0", "url": "...", "commercialUse": true, "gated": false },
  "model": {
    "kind": "text-generation", "tasks": ["chat", "completion"], "capabilities": ["tools", "reasoning", "structured-output"],
    "architecture": "qwen3", "parameters": 596049920, "quantization": "Q8_0", "contextLength": 40960,
    "languages": ["en", "zh"], "modalities": { "input": ["text"], "output": ["text"] }, "defaults": { "chatTemplate": "embedded" }
    // text embedders: "embeddingDimensions": 384 — the length of the vectors the embedder returns (the width of the package's
    // `embed` graph output, a Matryoshka model's full width; CatalogPackageInspection.EmbeddingDimensions, #2971)
  },
  "ratings": { "quality": 20, "speed": 5, "note": "..." },   // informal hints, see "Ratings"
  "requirements": {
    "server": ">=1.0.0",          // minimum host version (version range); optional
    "engine": ">=0.1.0",          // minimum Sharplight engine version
    "packageFormat": 3,           // .slm container version
    "deviceFeatures": [],         // neutral engine feature names a device must have (hard requirement)
    "kernels": [ { "weightType": "q8_0", "bytes": 633233408, "nativeFeatures": ["matrix_f16"], "fallback": true },
                 { "weightType": "f32", "bytes": 262144, "nativeFeatures": [], "fallback": true } ],
    "memory": [ { "device": "gpu", "weights": 633495552, "overhead": 1959878656,
                  "perSlotContext": { "tokens": 4096, "bytes": 469762048 },
                  "perSlotContextMax": { "tokens": 40960, "bytes": 4697620480 },
                  "kvBytesPerToken": 114688, "stateBytesPerSlot": 0 },
                { "device": "cpu", ... } ],
    "disk": 640123456
  },
  "dependencies": [ { "id": "silero-vad-v5.onnx", "range": "[1.0.0,2.0.0)", "kind": "required", "role": "voice-activity" } ],
  "provenance": {
    "catalogEntry": "qwen3-0.6b", "catalogVariant": "q8-0-gguf",
    "sources": [ { "repository": "Qwen/Qwen3-0.6B-GGUF", "revision": "<commit>", "role": "primary",
                   "files": [ { "path": "Qwen3-0.6B-Q8_0.gguf", "size": 639446688, "sha256": "..." } ] } ],
    "converter": { "engine": "0.1.283-alpha", "tool": "feedtool 0.1.283-alpha", "options": { "optimize": "true" } },
    "built": "2026-11-17T10:00:00Z"
  },
  "verification": { "level": "verified", "reference": "llama.cpp", "summary": "...", "providers": ["CPU", "Vulkan"], "date": "2026-11-15",
                    "packageCheck": { "loaded": true } },
  "files": [ { "name": "qwen3-0.6b.q8-0-gguf.1.0.0.slm", "role": "package", "size": 640123456, "sha256": "...",
               "chunkSize": 67108864, "chunks": ["<sha256 of chunk 0>", "..."] } ],
  "state": { "listed": true },
  "notes": "..."
}
```

| Field | Rule |
|---|---|
| `requirements.server`, `.engine`, `.packageFormat` | checked before install and before load (`PackageCompatibility`); an incompatible package is listed but not installable, with the reason |
| `group` | the model this package is a variant of; see "Model groups and variants" |
| `ratings` | informal quality (open ended) and speed (1-5) hints for users; see "Ratings" |
| `requirements.memory` | first-pass placement filter; the engine's own estimate on the device decides (details below) |
| `requirements.kernels` | the package's weight types and the device features that accelerate them; see below |
| `dependencies` | NuGet-style ranges. `required`: installed together, a missing one fails the install. `optional`: offered. Roles are auxiliary roles (`draft`, `voice-activity`, `lora`, ...) or `pairing`. Companions merged into the `.slm` are not dependencies. |
| `license.gated` | the host asks for explicit acceptance of the terms before install |
| `files[].chunks` | SHA-256 per chunk: resumable, verified transfers from several sources (mirrors, peers) |
| `state` | the state at publication; the current state (deprecated, yanked, unlisted) is in the package index |

Readers ignore unknown fields; `schemaVersion` changes only for breaking changes.

## Feed layout

A feed has channels (the official one: `stable` and `unstable`). Package versions are stored once and shared by every channel; each
channel has its own signed listing:

```
keys/keyset.json, keys/keyset.sig                         feed keys, signed by a root key                        (shared)
packages/<id>/<version>/manifest.json, manifest.sig,
                        <id>.<version>.slm                the immutable package version                         (shared)
<channel>/index.json, <channel>/index.sig                 the channel's service index and its signature
<channel>/catalog/index.json                              list of pages
<channel>/catalog/page/<n>.json                           package summaries, 200 per page, ordered by id
<channel>/catalog/models.json                             the model groups with their variants (see "Model groups and variants")
<channel>/catalog/sets.json                               model sets: models that work together, per purpose and hardware (see "Model sets")
<channel>/packages/<id>/index.json                        the versions listed in this channel: manifest digest, size, publication
                                                          time, current state in this channel, requirements and dependencies
```

- New versions are published to `unstable`; **promotion** lists an already published version in `stable` as well, without copying
  or re-uploading anything. State (deprecated, yanked, unlisted) is per channel.
- The service index names its channel (`"channel": "stable"`) under the signature, so one channel's index cannot be served as
  another's. Sequence numbers and the rollback state of clients are per channel (the `IFeedStateStore` key is the location + `#channel`).
- A host configures the feed root URL plus a channel (default `stable`); switching the channel re-syncs.
- A feed without channels keeps the channel documents at the root (`index.json`, `catalog/`, `packages/<id>/index.json` beside the
  version folders); clients use it with no channel set.

`index.json`:

```jsonc
{
  "schemaVersion": 1,
  "name": "Sharplight verified models",
  "updated": "2026-11-17T10:05:00Z",
  "expires": "2026-12-17T10:05:00Z",     // freeze protection: an expired index is rejected (accepted with a warning when allowed offline)
  "sequence": 412,                        // strictly increasing per channel; lower than last seen is rejected (rollback protection)
  "channel": "stable",                    // the channel this index lists (absent for a feed without channels)
  "resources": { "catalog": "stable/catalog/index.json", "models": "stable/catalog/models.json", "sets": "stable/catalog/sets.json",
                 "packages": "stable/packages/{id}/index.json", "keys": "keys/keyset.json" },
  "catalog": { "pages": 3, "packages": 412, "digest": "sha256:...", "models": 97, "modelsDigest": "sha256:...", "sets": 5, "setsDigest": "sha256:..." }
}
```

Digests (`sha256:<hex>` over the exact bytes) chain index → catalog index → pages → package index → manifest → `.slm` (and its chunks),
so one signature check on the index authenticates every listing, and the manifest signature authenticates each package on its own:
mirrors and peers need no trust (the model listing and the set listing hang off the index the same way: `catalog.modelsDigest`, `catalog.setsDigest`). A page entry carries
what a listing needs without further requests: id, latest version, all versions, display, group, publisher and country of origin,
license, model (kind, tasks, capabilities, size data), ratings, requirements, verification (level, reference, summary, providers, date),
dependencies, size, state, manifest and package index digests.

Caching: the channel documents (`<channel>/**`) and the key set short-lived (`no-cache`, ETag); everything under
`packages/<id>/<version>/` immutable (`max-age=31536000, immutable`). Package files are read with range requests. Publication is
atomic from a reader's view: package objects first, package indexes and pages next, `index.json` and `index.sig` last.

## Model groups and variants

A model is usually published in several variants (quantizations): `qwen3.8-27b.q4-k-m`, `qwen3.8-27b.q8-0`, `qwen3.8-27b.fp8`, ... Each variant is its own package (own versions,
own `.slm`); the **model group** ties them together so a host lists the model once and compares its variants against its hardware.
The contract (additive to schema version 1; readers that do not know these fields ignore them):

**Identity.** The group id is the feed model id; the variant id is the feed variant id ("Feed models"); the package id is
`<group.id>.<group.variant>`. (Packages published before #1363 used the catalog entry and variant ids.) `feedtool publish` rejects a manifest whose `group` does not name its package id that way, an unknown
`quality` tier, or `bitsPerWeight` outside (0, 64]. A package without `group` (published before groups existed) is grouped by its
`provenance.catalogEntry` / `catalogVariant` when the package id is `<entry>.<variant>` (`PackageManifest.EffectiveGroup`); otherwise it
is a model of its own whose group id is the package id.

**`group`** (manifest, copied into each catalog-page summary):

| Field | Type | Meaning |
|---|---|---|
| `id` | string, required | model group id = feed model id (`[a-z0-9.-]`) |
| `name` | string | model name, the same for every variant |
| `variant` | string, required | variant id within the group = feed variant id |
| `label` | string | what a user picks (`UD-Q4_K_XL GGUF + mmproj`) |
| `format` | string | upstream format the package was converted from: `gguf`, `safetensors`, `onnx`, ... (the `.slm` itself is always the same format) |
| `quantization` | string | quantization name (`Q4_K_M`, `UD-IQ2_XXS`, `FP8`, `MXFP4`, `NVFP4`, `GPTQ-Int4`, `BF16`): the mix Sharplight applied, else the upstream one |
| `bitsPerWeight` | number | measured on the package: weight bytes x 8 / weight elements, 2 decimals (includes scales and the tensors kept in higher precision) |
| `recommended` | bool | the variant a host offers first; at most one per group in a channel (`feedtool verify` reports more) |
| `quality` | string | tier relative to `reference`, best first: `reference`, `near-lossless` (8-bit, FP8), `high` (5-6 bit), `good` (4 bit), `reduced` (3 bit), `low` (1-2 bit) |
| `qualityNote` | string | one sentence on the quality relative to `reference` |
| `reference` | string | the precision quality is measured against: `BF16`, or the release format (`MXFP4` for gpt-oss) |
| `size` | integer | bytes of the `.slm` (download and disk size) |
| `sourceSize` | integer | bytes of the upstream files the package was built from (with companions) |

The verification level is per variant: `verification.level` of the manifest (and of the summary) is `verified` when this variant's
own files were compared with the reference, `partial` when only the architecture or another variant of the model was (the catalog
variant's `level`; `verification.summary` then starts with what was and was not checked on this variant).

**Model listing** (`<channel>/catalog/models.json`, `FeedModelListing`): written by every publish, promote, state change and reindex
from the same summaries as the pages, chained into the signed index by `catalog.modelsDigest` (and `catalog.models` = number of
models); readers that fetch it check the digest (`FeedClient.GetModelListingAsync`). It lists the listed packages only (unlisted ones
are left out; yanked and deprecated ones stay, with their `state`).

```jsonc
{
  "schemaVersion": 1,
  "models": [                                   // ordered by id
    {
      "id": "qwen3.5-122b-a10b", "name": "Qwen3.5 122B-A10B", "family": "Qwen3.5", "kind": "text-generation",
      "architecture": "qwen3_5_moe", "parameters": 122000000000, "contextLength": 262144,
      "publisher": { ... }, "license": { ... }, "tags": ["moe", "vision", "reasoning", "tools"],
      "ratings": { "quality": 86, "speed": 2 },                 // the recommended variant's, see "Ratings"
      "recommended": "qwen3.5-122b-a10b.ud-q4-k-xl-gguf",       // package id, or absent
      "variants": [                                             // bitsPerWeight ascending, then size, then id
        { "package": "qwen3.5-122b-a10b.ud-iq2-xxs-gguf", "version": "1.0.0", "variant": "ud-iq2-xxs-gguf",
          "label": "UD-IQ2_XXS GGUF + mmproj", "format": "gguf", "quantization": "UD-IQ2_XXS", "bitsPerWeight": 2.4,
          "recommended": false, "quality": "low", "qualityNote": "...", "reference": "BF16", "ratings": { ... }, "size": 37600000000,
          "verification": "verified", "requirements": { ... the package's requirements ... }, "state": { "listed": true } }
      ]
    }
  ]
}
```

Model-level fields (name, family, kind, architecture, parameters, context, publisher, license, tags, ratings) come from the recommended
variant, else the first package by id. A feed published before model listings existed has no `resources.models`; then
`FeedSnapshot.Models` (also available on every snapshot) groups the verified page summaries the same way.

**Compatibility check per variant.** Everything a host needs is in `requirements` (pages and the model listing carry it; no manifest
fetch):

- `memory[]`, one entry per device kind (`gpu`: device-local memory of an accelerator; `cpu`: system memory). The two entries carry the
  same figures: the engine keeps one copy of the weights on the device that runs them, and splits layers between devices when one is
  too small (a split needs the sum, plus one overhead per device).
  - `weights`: weight bytes of the package (companions included).
  - `overhead`: activations and scratch of a single-sequence session for a 512-token prefill batch at the default context
    (`LlmModel.EstimateSessionFootprint`; one logits row) plus 384 MiB runtime (at least what the catalog's estimate leaves beyond weights
    and one default context); conservative. Multimodal chat models (#2758) add their media towers' workspace once: the vision encoder's
    activations at the engine's default image token budget (at most 1,024 tokens per image), the audio tower's and the multimodal decode
    graph's media rows of a prompt pass (`CatalogPackageInspector.MeasureMedia`, as `ChatEngineBuilder.MediaFootprint`); the towers' weights
    are in `weights`. A host that raises the image tokens (Sharplight Server nodes: 2,560) holds more: Gemma 4 E4B QAT +1.1 GiB at 2,560
    (`imageInput`, #2985).
    Manifests published before #2758 lack it (Gemma 4 E4B QAT, Ministral 3 3B resident 16.6 % / 15.2 % above them). Text embedders and rerankers (#2722): the activations of their packed graph (`embed` /
    `classify`) at the rows the engine compiles it for — the batch tokens (8,192), or the model's longest input when longer (#2707) —
    plus the runtime (`CatalogPackageInspector.MeasureEncoder`; Qwen3-Embedding-0.6B: 2.2 GB of activations at 32,768 rows).
  - `longestInput` (text embedders and rerankers whose longest input exceeds the batch tokens, optional): `tokens` (the longest input
    `overhead` counts, the model's maximum), `batchTokens` (the batch pass, which is always compiled) and `bytesPerToken` (activations per
    token between the two). A load with a shorter longest input (`TaskLoadOptions.MaxSequenceLength`, a server instance's chosen context)
    needs `overhead - bytesPerToken * (tokens - max(longest, batchTokens))` (`MemoryRequirement.OverheadFor(longest)`).
  - `imageInput` (multimodal chat models whose vision workspace grows with the image token budget, optional, #2985): `tokens` (the
    image token bound `overhead` counts: the engine's default, at most 1,024 or the model's own pixel budget — Gemma 4 E4B: 280),
    `minTokens` (the smallest bound the encoder compiles whatever the budget; fixed-size towers' image size) and `bytesPerToken` (vision
    activations per token of the budget, the secant between the default and 4,096 tokens, `CatalogPackageInspector.ImageTokensProbe`).
    A host loading with an image budget of `n` tokens (`LlmLoadOptions.ImageTokens` maximum; Sharplight Server `inference:hosting:imageTokens`,
    2,560) needs `overhead + bytesPerToken * (max(n, minTokens) - tokens)` (`MemoryRequirement.OverheadForImageTokens(n)`). Absent: towers
    of fixed views (SAM) and manifests built before #2985.
  - `kvBytesPerToken`: KV cache bytes per context token of one slot over every layer whose cache grows with the context, at a 16-bit
    cache (an 8-bit cache, `kv-type q8_0`, needs about 0.53x, `q4_0` 0.28x).
  - `stateBytesPerSlot`: bytes per slot that do not grow with the context: recurrent state (linear-attention / SSM layers of hybrid
    models such as Qwen3.5 and Qwen3-Next) and the sliding-window layers' caches, which the session keeps as rings of window + 512 rows
    (`kv-cache.md`; packages built before #30 measured the plain graph, a row per position in every cache, and overstate such models).
  - `expertWeights` / `expertBytesPerToken` (mixture-of-experts models only, optional): the bytes of `weights` that are routed
    experts (banks of which a token selects a few; shared experts and dense layers are not counted), and the bytes of the experts one
    token selects over all layers. A host that is too small for `weights` can still run the model with the experts left on disk
    (`TaskLoadOptions.Experts.OnDisk`) when `weights - expertWeights` plus the context fits; a decode step then reads up to
    `expertBytesPerToken` from disk (`ExpertStore.EstimateDecode` turns it into an expected speed). Absent: the share is unknown.
  - `perSlotContext` / `perSlotContextMax`: the exact state of a single-sequence session at the default context (4096 tokens, or the
    model's maximum when smaller) and at the model's maximum context.
  - Need for `s` slots of `c` tokens: `weights + overhead + s * (stateBytesPerSlot + kvBytesPerToken * c)`
    (`MemoryRequirement.TotalFor(slots, contextTokens)`); exact at long contexts, an upper bound at short ones (sliding windows).
    Manifests without `kvBytesPerToken` (built before these fields) scale `perSlotContext` linearly. The figures are a first-pass
    filter: the engine's own footprint estimate on the actual device decides at load time.
- `kernels[]`: the package's weight types (engine names: `q4_k`, `iq2_xxs`, `mxfp4`, `nvfp4`, `f8e4m3_b128`, `bf16`, ...), largest
  share first, with `bytes`, `nativeFeatures` (neutral device feature names, `Sharplight.Runtime.DeviceFeatures`, whose kernels
  accelerate the type; any one helps) and `fallback`. With `fallback: true` (every type the engine has today) every provider (CPU,
  Vulkan, CUDA, Metal) runs the type with its generic kernel when the device lacks the native features: same memory, slower. A host
  shows "native" when the device reports one of `nativeFeatures` for the largest types and "fallback" otherwise; a type with
  `fallback: false` would make a device without its features incompatible. Current mapping: FP8 (`f8e4m3*`, `f8e5m2`):
  `native_gemm_fp8`, `matrix_fp8`, `fp8`, `matrix_f16`; MXFP4: `native_gemm_moe`, `matrix_f16`; NVFP4 and the GPTQ / AWQ integer
  types (`q4z_*`, `q8z_*`): `int_dot`, `matrix_f16`; F16 / BF16: `native_gemm_f16`, `library_gemm`, `matrix_f16`, `matrix_bf16`; GGUF
  block types: `matrix_f16`.
- `deviceFeatures`: features a device must have to run the package at all (empty for every package today).
- `disk`: bytes of the `.slm` (the download is written to `<file>.part` and renamed, so the size is needed once).
- `engine`, `server`, `packageFormat`: versions, checked by `PackageCompatibility`.

## Model sets

A **model set** (#2041) is a recommended combination of feed models that work together for one purpose on a class of hardware, so a
host installs and configures all of them in one step. The first purpose is RAG: an embedding model, a reranker, a document parser (OCR
of scanned pages), a captioner (pictures and video frames), speech recognition (audio and the sound of videos) and optionally a chat
model that answers. Sets reference packages; they are not packages themselves and have no versions.

**Definition.** `tools/model-feed/feed-sets.json` (same shape as the published listing, only the definition fields):

```jsonc
{
  "schemaVersion": 1,
  "sets": [                                   // order = preference: the most capable first, CPU sets last
    {
      "id": "rag-gpu-medium",                 // [a-z0-9.-]
      "name": "RAG, medium (GPU, 12-16 GB)",
      "purpose": "rag",                       // FeedSetPurposes
      "device": "gpu",                        // gpu | cpu: whose memory figures are summed
      "languages": [],                        // ISO 639-1 when the set is for some languages only; empty = multilingual
      "summary": "...",
      "components": [
        { "role": "embedding", "model": "granite-embedding-311m-multilingual-r2" },          // no variant: the model's recommended one
        { "role": "captioner", "model": "ministral3-3b", "variant": "q4-k-m" },
        { "role": "generation", "model": "gemma4-e4b", "variant": "qat-q4-0", "optional": true, "note": "..." }
      ]
    }
  ]
}
```

Roles (`FeedSetRoles`, Sharplight Server's knowledge model roles plus a few for later): `embedding`, `reranker`, `sparse-embedding`,
`document-parser`, `captioner`, `speech-recognition`, `voice-activity`, `image-embedding`, `visual-document-embedding`, `generation`.
Readers ignore roles they don't know. One package may fill several roles (Ministral 3 3B as captioner and as the answering model); it is
downloaded and counted once. `optional` components are offered, not needed: a host installs them when the user or the hardware allows.
`feedtool sets` checks the file against `feed-models.json` (every component names a feed model and, if given, one of its variants)
and lists the components; `--sets` uses another file.

**Publication.** Every indexing of a channel (`publish`, `promote`, `reindex`, state changes) resolves the definitions against the
channel's listed packages (`FeedSetListing.Resolve`) into `<channel>/catalog/sets.json`: each component gets its package id, latest
version, display name, download size, memory on the set's device with one slot (`MemoryRequirement.TotalFor(1)`, the CPU figure when the
package has none for the device, the package size when it has no figure at all) and the package's version requirements (host, engine,
package format); each set gets `requiredDownload`, `requiredMemory`, `download`, `memory` (all components) and `largestComponentMemory`.
A set whose required component the channel does not list is left out of that channel; a missing optional component is dropped from its
set; feedtool prints both as warnings. So a channel only lists sets it can install completely, and a set appears once its packages are
promoted. Outside a repository (no `feed-sets.json`, no `--sets`) a channel keeps the sets of its previous listing, re-resolved against
the new packages (components left out then stay out; a component without variant keeps following the model's recommended variant). `feedtool verify` checks the listing's digest and count, and that every component names a listed package at its latest
version.

**Hosts.** `FeedClient.GetSetListingAsync(snapshot)` reads the listing, verified against the signed index (an empty listing for a feed
published without one). `FeedSetSelector.Choose(listing, FeedSetPurposes.Rag, hardware, environment)` takes the first set of the
purpose, in listing order, that fits: GPU sets need their required memory within all GPUs together (`SetHardware.GpuMemoryBytes`, a
machine or a cluster's nodes added up) and their largest component within the largest GPU; CPU sets within system memory; the download
(already `Installed` packages excluded) within `FreeDiskBytes`; every required package must pass `PackageCompatibility` against the
host. `Evaluate` returns the fit of every set with the reasons, and whether the optional components fit too (`OptionalFits`). A host
then installs the set's packages (`DependencyResolver` as for any package, so required dependencies such as Silero VAD come along) and
fills its settings per role: the one-click RAG setup of Sharplight Server.

The official sets (`feed-sets.json`, #2041), most capable first:

| Set | Device | Embedding | Reranker | Sparse | Document parser | Captioner | Speech | Answers (optional) |
|---|---|---|---|---|---|---|---|---|
| `rag-gpu-large` | GPU, 48 GB+ | Qwen3 Embedding 4B | Qwen3 Reranker 4B | OpenSearch sparse multilingual v1 | GLM-OCR | Gemma 4 E4B QAT Q4_0 | Whisper large-v3 turbo Q8_0 | Gemma 4 E4B (the captioner) |
| `rag-gpu-medium` | GPU, 12-16 GB | Granite Embedding 311M multilingual r2 | BGE reranker v2 M3 | OpenSearch sparse multilingual v1 (optional) | GLM-OCR | Ministral 3 3B | Whisper large-v3 turbo Q8_0 | Gemma 4 E4B |
| `rag-gpu-small` | GPU, 6-8 GB | Granite Embedding 311M multilingual r2 | mmBERT reranker small | OpenSearch sparse multilingual v1 (optional) | GLM-OCR | Ministral 3 3B (optional) | Whisper small Q5_1 | Ministral 3 3B |
| `rag-cpu` | CPU | multilingual E5 small | mmBERT reranker small | OpenSearch sparse multilingual v1 (optional) | GLM-OCR (optional) | Ministral 3 3B (optional) | Whisper base Q5_1 | Qwen3 1.7B |
| `rag-cpu-en` | CPU, English | BGE small en v1.5 | MiniLM-L6 ms-marco | granite-embedding-30m-sparse | GLM-OCR (optional) | - | Whisper base.en Q5_1 | Qwen3 1.7B |

The sparse embedding role (#2953, owner decision Q138 A) gives the space's knowledge the learned sparse search channel, which in Sharplight Server's
RAG evaluation is the useful keyword channel (#2020: alone it matches dense, and with it hybrid search gains nDCG@10 0.964 → 0.976; its docs/rag-evaluation.md). The multilingual sets
use OpenSearch neural sparse multilingual v1 (mBERT, 105,879 terms; documents through the model, queries from a static token-weight table without a
model pass; trained on 15 languages, German and other European languages not among them but covered by mBERT's vocabulary), `rag-cpu-en` IBM
granite-embedding-30m-sparse. Their packages need 1.59 GiB (0.67 GB weights + 1.04 GB for a pass) and 0.84 GiB. The model is required in `rag-gpu-large`
(about 45.4 GiB with it, still within a 48 GB GPU) and `rag-cpu-en` (small next to the CPU sets' memory), and optional in `rag-gpu-medium`,
`rag-gpu-small` and `rag-cpu`, whose memory classes have no room for it (on a CPU it also slows indexing): the one-click setup ticks it when the
optional models fit.

The memory class in a set's name is its published `requiredMemory`, the figure `FeedSetSelector` compares with the host. `rag-gpu-large`
needs 45.4 GiB (48,703,444,882 bytes; #2959, `stable` and `unstable/catalog/sets.json` of 2026-12-12; 43.8 GiB before the sparse model, #2745):
Qwen3 Embedding 4B 15.7 GiB and Qwen3 Reranker 4B 15.8 GiB (8.0 GB of weights each plus the activations of a pass of their longest input,
40,960 tokens, #2722), GLM-OCR 3.7 GiB, Gemma 4 E4B QAT 7.0 GiB, OpenSearch sparse multilingual v1 1.6 GiB (1,708,740,955 bytes; package
679,811,172) and Whisper large-v3 turbo 1.6 GiB. So it is still offered from one 48 GB GPU or 2 x 24 GB on (the largest model fits a 24 GB GPU), and a
32 GB GPU gets `rag-gpu-medium` (14.8 GiB required). Counting the two Qwen3 models at a batch pass (8,192 tokens, the least
`MemoryRequirement.OverheadFor` gives) would still need 32.1 GiB, more than a 32 GB GPU offers (#2747: a set for 24-32 GB GPUs). The other
published figures: `rag-gpu-medium` 14.8 GiB, `rag-gpu-small` 8.3 GiB, `rag-cpu` 3.4 GiB (each without its optional models), `rag-cpu-en`
3.4 GiB with granite-embedding-30m-sparse 0.84 GiB (904,619,913 bytes; package 67,241,572). Checked after the publish (#2959): the one-click
setup of `rag-cpu` with the sparse model ticked sets the space's sparse model, indexing writes `rag.sparse_embeddings_*` rows (105,879-term
sparsevec) and searches rank the right document first in the sparse channel; the published packages match the transformers reference
(`RetrievalReferenceTests.Splade`, queries through the static table: 7 terms). `rag-cpu` / `rag-cpu-en` need the vector length set by hand
until #2970 (the feed manifests carry no `embeddingDimensions`; Sharplight Server then reads the installed file's width). Since #2971 the
feed tool and host conversions write `model.embeddingDimensions` for every package with an `embed` graph (the
published multilingual-e5-small and granite-embedding-30m-sparse packages read 384; the sparse models' packages carry a dense `embed`
graph too), and the embedding entries were republished with it (manifest-only `PATCH` where the rebuilt
`.slm` is identical).

Captioners must be vision chat models whose package carries the vision tower (manifest capability `vision`, which Sharplight Server's
captioner check reads). The manifest takes `vision` from the catalog entry's tag only when the built package has the tower (a
`vision_encode` graph, `CatalogPackageInspection.HasVisionTower`, #2080), so a chat package built without one never claims it. Of the
Gemma 4 packages, the QAT Q4_0 ones carry the tower (Google's mmproj file, a catalog companion since #2080), and since #2136 those built from
safetensors do too (the tower at source precision, BF16, also in the Q4_K_M / Q6_K / Q8_0 mixes). `rag-gpu-large` captions with Gemma 4 E4B QAT,
which also answers (one package, downloaded once; a server registers one hosted model per package, so the two roles share one loaded copy).
`rag-gpu-medium` keeps Ministral 3 3B Q4_K_M as captioner (#2153, RTX 4090, the set's five required models loaded together with one slot,
4K context and the node's 2,560 image tokens; captions of 92 RAG evaluation images and video keyframes scored blind, 0-3):

| Captioner | Required memory (manifests) | Measured, all five loaded | Caption score | Made-up details | Quotes with an error |
|---|---|---|---|---|---|
| **Ministral 3 3B Q4_K_M** | 14.2 GB | 14.0 GiB | 2.29 | 21 of 92 | 17 |
| Gemma 4 E2B Q4_K_M | 14.0 GB | 14.4 GiB | 2.17 | 8 | 2 |
| Gemma 4 E4B QAT Q4_0 | 17.4 GB | 18.0 GiB | 2.37 | 5 | 28 |

Gemma 4 E2B fits the class but captions worse (screencasts 1.92 vs 2.38, scanned pages 2.53 vs 2.93; it invents less, mostly on the nature
clip); Gemma 4 E4B captions about as well and invents least (its errors are small misspellings in the many quotes it makes) but needs about 4 GB more than the class allows. Installing the optional answering
model changes the balance (Ministral + Gemma 4 E4B: two models, about 23 GiB; Gemma 4 E4B for both roles: 18.0 GiB), which a 24 GB GPU can choose by
hand. Details: Sharplight Server's docs/rag-evaluation.md, "Captioner of rag-gpu-medium".

The embedding, reranker and OCR models are published as the publishers' own weights (F32 / BF16, quality tier `reference`, the catalog's
verification), no re-quantization.

## Ratings

`ratings` (manifest, copied into each catalog-page summary, each model-listing variant and the model entry; `PackageRatings`) is a
purely informal hint for users browsing the feed: editorial guesses, not measurements. Hosts show them as hints and never gate,
sort out or refuse anything on them. Every field is optional (additive to schema version 1).

| Field | Type | Meaning |
|---|---|---|
| `quality` | number ≥ 0, open ended | how capable the model is, higher is better and there is no maximum: newer models simply score higher. Anchor: 100 (`PackageRatings.QualityAnchor`) ≈ the best open-weight models of their kind at the end of 2026, so a small 0.6B chat model sits around 20 and a model of 2028 may well rate 140. Compare scores within one model kind (text generation, speech recognition, embeddings, ...) only. Rates the model at its reference precision; what a quantized variant loses is `group.quality` |
| `speed` | integer 1-5, closed | how fast it feels on hardware the package fits comfortably (`PackageSpeedRatings`): 1 very slow (server-class hardware or patience), 2 slow (interactive on a high-end GPU only), 3 moderate (interactive on a mid-range GPU), 4 fast (quick on a mid-range GPU, usable on a CPU), 5 very fast (instant anywhere, CPUs included) |
| `note` | string | one sentence explaining the ratings |

Quality is open ended on purpose: a closed star scale would make today's 5-star model the ceiling. Speed is relative to the
hardware a user picks for the package, so a closed scale is enough. `feedtool publish` rejects a negative or non-finite quality and a
speed outside 1-5. In the official feed the values come from the overlay (`ratings` per model, overridable per package field by field).
Listings carry the **current** ratings: every feedtool command that writes a channel's listing (`publish`, `promote`, `reindex`, the
state commands; library: `FeedPublishOptions.Ratings`) puts the overlay's ratings over the manifest's, field by field, so rating a published
package or changing its ratings needs a re-sign only (a `publish-request.json` without entries, or the weekly run): no build, no new
version and no update offered to installed copies. A manifest keeps the ratings of its build; hosts prefer the listing's.

## Signing and keys

- ECDSA P-384 with SHA-384 (`ES384`), detached JWS compact signatures (`BASE64URL(header)..BASE64URL(signature)`, RFC 7515
  appendix F). The header names the key id (`sha256:` + 32 hex digits of the SHA-256 of the SubjectPublicKeyInfo).
- Keys (minimal TUF-style):

| Key | Lives | Signs |
|---|---|---|
| Root | offline (hardware token or offline machine) | `keys/keyset.json`: the feed keys with validity and revocations |
| Feed key | the publishing environment's secret store or KMS | `index.json` and every `manifest.json` |

  Hosts ship or configure the root public keys. A new feed key or a revocation is a new key set signed by a root; a manifest is
  checked against the feed keys valid at its publication time (revoked keys are never accepted).
- Key files are PEM (`PRIVATE KEY`, `EC PRIVATE KEY`, `PUBLIC KEY`) or JSON (`{ keyId, algorithm, publicKey, privateKey? }`, SPKI and
  PKCS#8 in base64). Private key files never belong in a
  repository; tests generate their own keys.
- Verification by a host: key set against a trusted root → index signature, expiry, sequence → catalog and page digests → package
  index digest → manifest digest and signature → `.slm` chunk hashes while downloading and the file's SHA-256 at the end (and again
  before the first load).

## Libraries: Sharplight.ModelFeed and Sharplight.ModelFeed.Publishing

`Sharplight.ModelFeed` is the client library applications reference (read, verify, resolve, download);
`Sharplight.ModelFeed.Publishing` holds what only feed operators and tools need (signing keys, publisher, mirror, verifier), so
applications don't carry it (#1095).

| Type | Purpose |
|---|---|
| `PackageManifest` and parts, `FeedServiceIndex`, `FeedCatalogPage`, `FeedPackageIndex`, `FeedJson` | documents (source-generated JSON; `FeedJson.Read<T>` / `Write<T>` for any feed document type) |
| `FeedClient` (transport from `FeedTransports.Create`: HTTP(S) URL or folder; or an own `IFeedTransport`) | `GetSnapshotAsync` (all checks above, records the sequence in an `IFeedStateStore`), `GetPackageIndexAsync`, `GetManifestAsync` → `VerifiedManifest` |
| `FeedClientOptions` | `Location` (for `AddModelFeedClient`), `Channel`, trusted roots (several for key rotation), `RequireSignature` (default on), `AllowExpiredIndex` (offline), document size limit |
| `FeedSetListing`, `FeedModelSet`, `FeedSetComponent`, `FeedSetSelector`, `SetHardware` (namespace `Sharplight.ModelFeed.Sets`) | model sets: `FeedClient.GetSetListingAsync`, resolution at publication, the set that fits a host ("Model sets") |
| `DependencyResolver`, `FeedCandidates`, `PackageCompatibility` | highest (or preferred, e.g. installed) version per id satisfying every range, host compatibility, not yanked; required and selected optional dependencies; conflicts reported, nothing partial |
| `SemanticVersion`, `VersionRange` | SemVer 2 precedence; ranges as NuGet intervals (`[1.0.0,2.0.0)`, `1.0.0` = at least) or comparator sets (`>=1.0.0 <2.0.0`) |
| `PackageDownloader` | download with resume (complete chunks of a `.part` file are re-checked and kept), chunk verification, fallback to the next source, final SHA-256 |
| `FeedPublisher`, `FeedVerifier`, `FeedMirror`, `PackageFileHasher`, `FeedSigningKey` (Sharplight.ModelFeed.Publishing) | write and sign a feed folder (`PublishAsync` into a channel, `PromoteAsync` between channels, `SetStateAsync`, `ReindexAsync`), check a channel, copy channels as an offline bundle; progress goes to an optional `ILogger` |

`services.AddModelFeed()` registers the stateless services (`DependencyResolver`, `PackageDownloader`, an in-memory `IFeedStateStore`).
An application that follows one feed registers its client with `services.AddModelFeedClient(o => { o.Location = ...; o.Channel = ...;
o.TrustedRoots = [...]; })` (it uses the registered `IFeedStateStore` and `TimeProvider`); hosts that follow several feeds create one
`FeedClient` per feed:

```csharp
var transport = FeedTransports.Create("https://download.sharplight.dev/models/", http);
var client = new FeedClient(transport,
    new FeedClientOptions { Channel = FeedChannels.Stable, TrustedRoots = [FeedPublicKey.Load("sharplight-feed.pub.pem")] },
    new FileFeedStateStore("feeds.json"));
var snapshot = await client.GetSnapshotAsync();
var plan = await resolver.ResolveAsync([new PackageRequest("whisper-tiny.q5-1-whispercpp")], FeedCandidates.From(client, snapshot),
    new ResolutionOptions { Environment = new CompatibilityEnvironment { EngineVersion = SemanticVersion.Parse("0.1.0") } });
foreach (var package in plan.Packages)
{
    var manifest = await client.GetManifestAsync(snapshot, package.Id, package.Version);
    await downloader.DownloadAsync(manifest.Manifest, [transport], Path.Combine(store, $"{package.Id}.{package.Version}.slm"));
}
```

## Building a feed: feedtool

```
feedtool keygen   --out keys/root                                     # root.key.json (offline) + root.pub.json
feedtool keygen   --out keys/feed
feedtool keyset   --feed out/ --root-key keys/root.key.json --feed-key keys/feed.pub.json [--revoke <kid>] [--version 2]
feedtool plan     [--feed out/]                                       # feed variants without a package for their pinned source revision
feedtool list     [--model <model>[:<variant>] ...]                   # package id, model:variant, source, source bytes (build order)
feedtool sets                                                         # checks feed-sets.json against feed-models.json; set, role, package, optional
feedtool build    --model gemma4-e4b[:q4-k-m] ... (--out staging/ | --work-dir work/) [--feed out/] [--store <model store>] [--keep-store] [--keep-source]
feedtool publish  staging/<id>-<version> ... --feed out/ --key keys/feed.key.json --channel unstable [--validity-days 30] [--move]
feedtool promote  <id>[@<version>] ... --feed out/ --key keys/feed.key.json [--to stable] [--from unstable]   # no file copies
feedtool yank|deprecate|unlist <id> <version> --feed out/ --key keys/feed.key.json --channel <channel> --reason ...
feedtool unlist-packages <id>[@<version>] ... --feed out/ --key keys/feed.key.json --channel <channel>   # every listed version of an id
feedtool reindex  --feed out/ --key keys/feed.key.json --channel <channel>   # new sequence and expiry, the overlay's current ratings
feedtool verify   --feed <url|folder> --channel stable [--root keys/root.pub.json] [--files]   # default root: the official key
feedtool mirror   --feed <url|folder> --channel stable [--root ...] --out bundle/ [--filter <id prefix>]   # once per channel
```

(`dotnet run --project tools/model-feed/Sharplight.FeedTool -- <command>`.)

All commands take `--catalog`, `--overlay`, `--models` (the feed definition) and `--sets` (the model set definitions) to use other files than the repository's.

- `build` downloads exactly the pinned files of the variant's catalog source and its companions (checksums verified), converts them with
  companions merged, re-quantizes when the variant names a mix, opens the result, hashes and chunks it and writes `manifest.json` from the catalog entry (license, publisher, verification,
  provenance) and the overlay `tools/model-feed/feed-overlay.json` (feed-only data: dependencies, summaries, languages, ratings, minimum host
  version, listing state; `models` holds defaults for every variant of a feed model, `packages` per-package entries that override
  them field by field).
- Versions are chosen by the tool against the stored versions of the feed (all channels): first build 1.0.0; another pinned revision `MAJOR`+1; the same pins rebuilt
  `MINOR`+1; the same package file with a different manifest (compared without version, file name, build time, converter and
  minimum engine, which a rebuild changes by itself) is a manifest-only `PATCH`+1 that reuses the file: the staging folder holds
  `manifest.json` and `reuse.json` (`{"version","file"}` of the earlier version), `publish` checks size and hashes against the earlier
  manifest and, on object storage, the workflow copies the earlier object server-side; an identical file with identical metadata is
  not built again. `promote <id>` then promotes the new latest version.
- `build --work-dir` keeps the store (`<work-dir>/store`) and the staging root (`<work-dir>/staging`) on one volume. Unless
  `--keep-store` is given (or the model was in the store before), the converted package is moved, not copied, into the staging folder
  and the model's store folder is removed after each entry, so a build needs disk for one entry's sources plus its package (plus the
  converted source while a quantized variant is written). `--keep-source` keeps a store copy the builder created (marked
  `.feedtool-owned`) for the next variant of the same source, also in a later process; the next build without it removes it. When the
  feed already stores the exact package, the staging folder holds only the stored manifest: publishing it lists the version in a
  channel that misses it (a run interrupted after the package objects were stored) and reports it unchanged otherwise.
- `publish` signs each manifest and the new index; published versions are immutable (publishing other content under an existing
  version fails). `--move` moves the package files into the feed folder instead of copying them. `keyset` needs the root key,
  nothing else does.
- The output folder is uploaded as is (package objects before `index.json`).

## Publishing the official feed

The official feed lives in the Cloudflare R2 bucket of the Studio downloads under `models/`: https://download.sharplight.dev/models/
(channels `stable/index.json` and `unstable/index.json` there; hosts default to stable). It is published by `.github/workflows/model-feed.yml` (a push to main that changes `tools/model-feed/publish-request.json`, manual dispatch, plus a weekly re-sign; environment `studio-release`, the
same R2 secrets as `studio.yml`):

**Publish requests.** The usual trigger is a commit to main that changes
`tools/model-feed/publish-request.json`:

```json
{
  "entries": ["gemma4-e4b", "whisper-tiny:f16"],
  "channel": "stable",
  "unlist": ["qwen3-0.6b.q8-0-gguf", "silero-vad-v5.onnx@1.0.0"],
  "promote": ["gemma4-e4b.q4-k-m@1.0.0", "whisper-tiny.f16"],
  "validityDays": 30,
  "reason": "why this publication"
}
```

`entries` are feed models of `tools/model-feed/feed-models.json`: `model` (every variant), `model:variant` or the package id; they are
built and published to `unstable`. `unlist` hides packages from both channels' listings (`id`: every listed version, `id@version`: one;
in the small pass, before promotions): the versions stay stored and installable by exact version, so installed copies keep working. `promote` lists package versions (`id@version`, or `id` for its latest version in unstable) to add to
`channel`, which is `stable` (promotions go from unstable to stable). With neither, the run only re-signs. Manual dispatch (inputs
`entries`, `promote`, `validity_days`) and the schedule work once the workflow is on the default branch. A run:

A run has three jobs, one publication at a time (concurrency group `model-feed`, never cancelled halfway):

1. **plan** (ubuntu-latest, no secrets): reads the request, and `tools/model-feed/split-request.py` splits the entries by the size of
   their source's pinned files in the catalog (variant plus companions; a model is expanded to its variants): above the repository variable `MODEL_FEED_LARGE_BYTES` (default
   10 GB: the hosted runner has about 14 GB free, about 40 GB after the pass's step "Free disk space on the hosted runner" removed the image's
   unused toolchains (Android SDK, Haskell, CodeQL, Swift, Boost, container images; #2738), and a build needs the sources plus the package, about
   twice the sources, three times for a quantized variant; the default was 6 GB before #2738, which sent Qwen3 Embedding / Reranker 4B,
   8.1 GB each, to the large pass) or listed in
   `MODEL_FEED_LARGE_ENTRIES` (entry, entry:variant or package ids), an entry is large. Promotions of packages that the large pass
   builds go with it.
2. **small** (ubuntu-latest) and then **large** (the self-hosted runner, see "Self-hosted feed runner"), both
   `.github/workflows/model-feed-publish.yml` in the `studio-release` environment (the only place the signing key and R2 secrets
   come from). Each pass:
   1. fetches the published listings (no package files), writes a key set if the bucket has none;
   2. per feed variant (in `feedtool list` order, keeping the converted source for the next variant of the same source): builds it (versions are chosen against the published feed, an identical package is not
      built again, a changed catalog kind, license or description republishes as the next patch version), publishes it into
      `unstable` in the local feed folder (the file is moved), uploads its objects to `models/packages/<id>/<version>/` (the package
      file first, then `manifest.json` and `manifest.sig`; `Cache-Control: public, max-age=31536000, immutable`;
      `tools/model-feed/upload-package.sh`) and deletes the local package file. An object that exists with the same content (package
      files carry their SHA-256 as object metadata `sha256`) is kept, so a rerun after an interruption resumes; one with other content
      fails the run (published objects are never replaced). A multipart upload becomes an object only when complete;
   3. unlists the `unlist` packages in both channels (small pass), promotes the listed versions into `stable`, re-signs both channels' indexes (so every run refreshes both expiries) and verifies
      both channels against the official public key;
   4. uploads per channel (`models/unstable/`, then `models/stable/`) the package indexes, catalog pages, `catalog/index.json`, `catalog/models.json`, `catalog/sets.json`,
      `index.json` and `index.sig` (`no-cache`). Nothing is ever deleted.

   The large pass runs only after the small one succeeded, for a push or a dispatch on main, when the repository variable
   `MODEL_FEED_SELF_HOSTED` is `true`; when the optional secret `MODEL_FEED_RUNNER_TOKEN` (a token that may list runners: fine-grained
   "Administration: read" on the repository, or "Self-hosted runners: read" on the organization for an organization runner) is set,
   the plan also checks that a runner labelled `sharplight-feed` is online. Otherwise the large entries (and their promotions) are
   skipped with a warning and the small ones publish as usual. Without the token, an enabled but offline runner leaves the large pass
   queued; the small pass is published before it either way. The job `large-watchdog` (ubuntu-latest, beside the large pass) cancels
   the run and fails with an error when no runner has picked the large job up within `MODEL_FEED_RUNNER_WAIT_MINUTES` (repository
   variable, default 30). Before it (#2334), the queued job held the `model-feed` concurrency group until GitHub cancelled it after
   24 hours, and GitHub keeps only one pending run per group, so every newer publish request in between was cancelled without
   running: from 2026-12-04 no runner was registered, and the #2080 / #2136 requests (the Gemma 4 rebuilds with their vision towers,
   all large entries) never ran. After such a failure, start the runner and publish again (dispatch with the large entries, or push
   the request again).

The first publication built five packages into unstable and promoted them. The request of #1363 builds the new feed (every model of
`feed-models.json`), unlists the 57 earlier packages in both channels and promotes the variants up to about 6 GB (Whisper, Silero VAD,
Ministral 3 3B, Gemma 4 E2B and E4B's 4-bit variants) to stable; the larger ones stay in unstable.

Without the secret `MODEL_FEED_SIGNING_KEY` (or with incomplete R2 secrets) the workflow builds nothing and says so in a warning.

An index expires after `validity_days` (default 30) and hosts reject an expired index (freeze protection). A **weekly scheduled run**
(Mondays 04:17 UTC) therefore only re-signs the index: no builds, a new sequence and a new expiry 30 days ahead. Any run without
entries does the same, and does nothing before the first publication.

Schedules and dispatches only run for workflows on the default branch (main), which is also the branch the `studio-release`
environment admits (with release/*). Re-signing by hand works the same way as a publication: commit to main a
`publish-request.json` with empty `entries` and `promote` lists (and a new `reason`, so the file changes).

### Publishing keys

The official feed uses a single-key setup: one ECDSA P-384 key signs the key set (as root) and the index and manifests (as the
only feed key). Its public key is committed as `tools/model-feed/keys/sharplight-feed.pub.pem`; hosts trust it by default and
`feedtool verify` / `mirror` use it when no `--root` is given.

Setting up a key (done once by the product owner; never by CI or an agent, and the private key is never committed):

1. Generate the key pair on a trusted machine:
   `openssl ecparam -name secp384r1 -genkey -noout | openssl pkcs8 -topk8 -nocrypt -out feed.key.pem` and
   `openssl pkey -in feed.key.pem -pubout -out feed.pub.pem` (or `feedtool keygen --out feed`, JSON key files).
2. Store the private key as the secret `MODEL_FEED_SIGNING_KEY` of the GitHub environment `studio-release` (the whole PEM text),
   then delete or lock away the local private key file.
3. Commit the public key as `tools/model-feed/keys/sharplight-feed.pub.pem` and add it to the hosts' trusted keys (for a server:
   the trusted root keys of its feed source configuration; Studio: its built-in feed trust).

Rotation without downtime:

1. Generate the new key pair; add the new public key to the hosts' trusted keys **beside** the old one (hosts accept a key set
   signed by any trusted root) and ship that configuration.
2. When the hosts have it, replace the secret with the new private key, delete `models/keys/keyset.json` and `keyset.sig` from the
   bucket (the next run writes a key set signed by the new key) and run the workflow with no entries: the index is re-signed. Old
   manifests stay valid as long as the key set lists their key: for a full re-sign of existing manifests, publish new versions.
3. Remove the old public key from the hosts' trusted keys in a later release.

A separate offline root (TUF-style) is supported by the format: write the key set with `feedtool keyset --root-key <offline root>
--feed-key <feed public key>` and upload it to `models/keys/`; the workflow then only signs with the feed key, and hosts trust the
root (set the repository variable `MODEL_FEED_ROOT_PUBLIC_KEY` to the root's public key PEM so the workflow verifies against it).

## Self-hosted feed runner

Packages with sources above about 10 GB (the large catalog variants are 18 to 111 GB) do not fit the disk of a GitHub-hosted runner, so the
workflow's large pass runs on a self-hosted runner with the labels `self-hosted` and `sharplight-feed` (registered with
`self-hosted, linux, x64, sharplight-feed`).

**What a build needs** (measured with `feedtool build --work-dir`, 2026-11-20; times include the Hub download on a fast link):

| Package | Sources | Package | Peak disk | Peak RAM (anonymous) | Time |
|---|---|---|---|---|---|
| Qwen3 0.6B Q8_0 GGUF | 0.64 GB | 0.65 GB | 0.6 GiB | 89 MiB | 8 s |
| Qwen3.5 9B Q4_K_M GGUF | 5.7 GB | 6.6 GB | 12.3 GiB | 91 MiB | 29 s |
| Qwen3.5 4B BF16 safetensors | 9.3 GB | 9.4 GB | 17.4 GiB | 159 MiB | 91 s |
| gpt-oss-20b MXFP4 GGUF | 12.1 GB | 12.1 GB | 22.6 GiB | 116 MiB | 57 s |
| gpt-oss-20b MXFP4 safetensors (repacked weights) | 13.8 GB | 13.8 GB | 25.0 GiB | 2.4 GiB | 119 s |

- Disk: the sources plus the package, about twice the package (the sources are deleted after conversion; the package is moved, not
  copied, into staging and into the feed folder, and deleted after its upload). The feed listings without package files are a few
  MB. Extrapolated: 18 GB → about 37 GB, 63 GB (gpt-oss-120b) → about 127 GB, 111 GB → about 225 GB. Give the work directory at least
  twice the largest package; about 250 GB of working space covers the current catalog.
- RAM: GGUF and plain safetensors are memory-mapped and streamed into the package (the file-backed resident memory is page cache, which
  the kernel reclaims). Weights the importer derives (repacked, dequantized or fused, e.g. MXFP4 safetensors) are produced one at a
  time and released after they are written, so the peak is the largest derived weight plus a little: 16 GB of RAM is enough.
- Time: the download (the Hub link), conversion at a few seconds per GB, two SHA-256 passes over the package (build and publish) and
  the upload to R2 (the uplink; multipart with 128 MB parts, 8 in parallel). A 111 GB package takes tens of minutes on a fast link and
  some hours on a slow uplink; the large pass has a 24-hour job timeout.
- Calibration (`"calibrate"`, #1376 / #1378): the importance-matrix pass runs the whole BF16 source on the CPU here (no GPU, below),
  so it needs memory for the whole source (resident or page cache, else every chunk re-reads it from disk; 62 GB for Gemma 4 31B, 54 GB for Qwen3.8 27B) and, extrapolated from Qwen3-0.6B's 163 s on 12 Apple
  M6 cores, hours per large dense model ([benchmarks/1378.md](benchmarks/1378.md)). No feed variant calibrates yet: #1470 times
  Gemma 4 31B / Qwen3.8 27B and decides.
- No GPU: the build converts and opens the package with the package reader only (no weights are loaded, `verification.packageCheck`
  is `{ "loaded": true }` from that check), and the job hides GPUs (`CUDA_VISIBLE_DEVICES` empty), so a GPU shared with other work is
  not touched. A load check on a device is not part of the feed build.

**Installing a runner** (once per machine, by the owner; `tools/model-feed/runner/setup-runner.sh` does all of it):

1. Get a registration token: the repository's (or, for an organization runner, the organization's) Settings → Actions → Runners →
   New self-hosted runner. It expires after an hour. Agents and CI never fetch or create tokens.
2. On the machine, as root: `RUNNER_URL=https://github.com/<organization or owner/repository> RUNNER_TOKEN=<token>
   tools/model-feed/runner/setup-runner.sh --user ghrunner --feed-work /home/ghrunner/feed-work`. It creates the non-root user (no
   sudo), installs jq, git, curl, python3, unzip and the AWS CLI v2, registers the runner with the labels above and installs it as a
   systemd service under that user. .NET is installed by `actions/setup-dotnet` in each job into the runner's tool cache (no root).
3. On GitHub: for an organization runner, allow this public repository in the runner group (Organization settings → Actions →
   Runner groups → the group → Repository access; public repositories must be allowed explicitly) and, where the plan offers it,
   restrict the group to the workflow `model-feed.yml` on `refs/heads/main`. Then set the repository variables
   `MODEL_FEED_SELF_HOSTED=true` and `MODEL_FEED_WORK_DIR=/home/ghrunner/feed-work` (default: next to the job's workspace), and
   optionally the secret `MODEL_FEED_RUNNER_TOKEN` for the online check.

**Security.** The repository is public: a self-hosted runner must only run trusted workflows of trusted branches, never code from pull
requests.

- `model-feed.yml` has no `pull_request` trigger; the large job runs only for `push` and `workflow_dispatch` on main, in the
  `studio-release` environment (which admits only main and release/*, and holds the signing key and R2 credentials).
- `setup-runner.sh` installs a job-started hook (`ACTIONS_RUNNER_HOOK_JOB_STARTED`) that fails every job on the machine whose event is
  not `push` or `workflow_dispatch`, whose ref is not `refs/heads/main`, or whose workflow is not `model-feed.yml` of the
  repository, so a workflow added in a fork's pull request cannot run there even if it names the labels. A runner registered by hand
  should get the same hook (copy `feed-job-guard.sh` and the `.env` line from the script).
- Keep "Require approval for all outside collaborators" for fork pull request workflows in the repository's Actions settings, and do
  not give the runner user sudo, cloud credentials or other secrets: the job receives its secrets from the environment only.
- The runner is not ephemeral: the work directory keeps the model store (so an interrupted download resumes) but nothing secret;
  the signing key is written to the job's temporary directory and removed at the end of every job.
