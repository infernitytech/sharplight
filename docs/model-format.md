# Model format v2: portable graphs with tiered, optional precompiled artifacts

Status: container v3 (v2 plus control-flow subgraphs and data-dependent symbols in the IR), artifact tiers, inspection API,
device profiles, the two-stage provider precompilation contract, `sharplight-convert` (convert, info, optimize, rebuild, quantize, profile, precompile --all-devices/--device/--profile, artifacts, prune, strip, compact), the graph
optimization phase (run by `convert` unless `--no-optimize`, re-runnable on existing packages with `optimize`) and the
package inspector in Sharplight Studio are implemented. Since 2026-11-15 a package can describe any model kind
(DESC: kind and components, ATCH: attachments), and precompilation covers every component graph.

## Goals

- One `.slm` file that runs anywhere: device-independent IR graphs and weights are the only required content.
- The stored graphs are already **optimized** (a device-independent optimization phase ran at conversion), so loading does not
  repeat that work.
- **Optional** precompiled artifacts, in any number and for any execution provider, in tiers of decreasing portability:
  - **Code** – intermediate device code that is independent of the driver: SPIR-V for Vulkan (later PTX for a CUDA provider,
    DXIL, Metal IR, ...). Keyed by a *device profile* (provider, code target, feature set, limits), not by a physical device.
  - **Binary** – driver-specific binaries: Vulkan pipeline binaries (VK_KHR_pipeline_binary) or the driver pipeline cache (later
    CUBIN/SASS, Metal binary archives, ...). Keyed by provider, device identity, driver version and kernel ABI.
  The tiers are the two stages of the providers' precompilation contract (see "Two-stage precompilation" below).
  A model can ship with no artifacts, with code for some profiles, and/or with binaries for some well-known device/driver pairs.
- Extensible: providers, tiers and artifact kinds are named by strings and described by key/value descriptors; a reader skips
  what it does not understand. Adding a provider needs no format change.
- Tooling: a converter CLI (`sharplight-convert`) and the package inspector in Sharplight Studio.

## Graph optimization phase (Sharplight.Core)

A pass pipeline over `ComputeGraph`, independent of devices:

- `IGraphPass` (`Name`, `Run(ComputeGraph) -> ComputeGraph`), `GraphOptimizer` runs an ordered list to a fixed point where a
  pass asks for it.
- Initial passes: dead-node elimination, common-subexpression elimination, IR constant folding (ops whose inputs are all
  `Constant`/weight-free constants, size-capped), reshape/permute chain simplification, identity removal.
- The definition records which pipeline version ran (`ModelDefinition.Properties["graph.optimized"] = "<pipeline id>"`). Loading a
  definition without it (or with an older id) optimizes once at load; a converted package stores the result and loading skips it.
- Importers keep their own source-level folding (e.g. ONNX `OnnxFold`), the IR phase catches what remains and what every importer
  shares.

Implemented in `Sharplight.Graph.Optimization` (pipeline id `sharplight-ir/8`, #1526, #1527, #1549, #1646, #1692, #1703, #1709): `GraphOptimizer.Default` runs `IdentityElimination`,
`ViewChainSimplification`, `ConstantFolding` (bit-exact with the CPU backend, results up to 256 KiB), `TransposeSinking` (permutations
moved past elementwise ops / last-axis normalizations until they cancel, merge or become a `BatchMatMul`'s `trans_a` / `trans_b`;
bit-exact), `BatchNormFolding` (per-channel `· s + t` after a `Conv` / `MatMul` folded into its weight and bias as lazily derived f32
weights; importers emit inference batch normalization that way instead of folding it themselves), the pattern fusions
`ScaleFolding` (also scales applied to Q / K before the product), `GeluFusion`, `LayerNormFusion` (also channels-first, a mean over a non-last axis, as `Permute → LayerNorm → Permute`), `ActivationFusion` (SiLU / Swish,
HardSwish, Mish), `RmsNormFusion`, `AttentionFusion` (also masked_fill masks, constant causal masks as `causal`, rank-3 products with
the mask added at rank 4) and `ProjectionMerge` (what exporters and traced modules write out
with elementary ops, for every importer and hand-built graph; results within f32 rounding of the decomposed form),
`QuantizedProducts` (static int8 QDQ products: `MatMul(Clip(Round(·)) · s, W)` with int8-valued f32 weight rows becomes a product of the
integer codes with a derived `q8_0` weight `<w>.q8` of unit block scales, times the f32 vector s · sₙ; #1692; patch convolutions,
strides = kernel and no padding, as the codes' patch rows times such a weight [O, C·kh·kw padded to 64], #1703; every other one-group
convolution as a `Conv` of the codes with the weight `<w>.int8codes` = codes · s · sₙ and the attribute `int8_codes`, which the CUDA
backend runs as an int8 implicit-GEMM convolution, #1709),
`CommonSubexpressionElimination` and `DeadNodeElimination`, also inside `If` branches. Values that are graph outputs, nodes that read
or write state, own data-dependent symbols or run subgraphs are never removed or merged; graph inputs are kept as they are.
`ProjectionMerge` and `BatchNormFolding` skip definitions with states (decoders); their derived weights (`a+b+c` merged views,
`w*s#hash` folded weights) are referenced by the graphs only, and a package stores them with the graphs.
Backend-specific fusions (elementwise chains, matmul epilogues, convolution layouts) stay in the backends' lowering.
`ModelLoader.Build` (and so every load) and `OnnxGraphAdapter.Build` call `GraphOptimizer.PrepareForLoad`; `AdapterOptions.OptimizeGraphs = false`
or `SHARPLIGHT_NO_GRAPH_OPT=1` skips the phase, `AdapterOptions.DisabledGraphPasses` (names in `GraphPasses`) single passes
(`GraphOptimizer.Without`; the recorded id then names them, so a later full load optimizes again). A converter calls `GraphOptimizer.Default.Optimize(definition)` and gets per-pass
node counts (`ModelOptimizationResult.Statistics`).

## Container (version 3)

Unchanged header and section table (v1 and v2 files stay readable; any write, including `PackageTools.AddArtifacts` and `Strip`, stores the
current version). All integers are little-endian:

- Header, 64 bytes at offset 0: magic `SHARPLM\0` (8 bytes), `u32` format version, `u32` header size (64), `u64` absolute offset of the
  section table, `u32` section count; the rest is zero.
- Section table (written last, after the sections; a crash-safe write appends a new table and then rewrites the header), one entry per
  section: `u32` kind, `u32` name length, `u64` absolute offset, `u64` length, then the UTF-8 name. Kinds a reader does not know are
  skipped. Bytes no section or table covers are padding or dead space (superseded sets, old tables) that `Compact` removes.

Tools that show the layout read these two structures themselves (Studio's Sections tab: `PackageLayout`; `sharplight-convert info`:
`SectionTable`); the engine's inspection API describes the model, not the file layout (#1131). Sections:

| kind | name | content |
|---|---|---|
| DEFN | `ir.2` (empty in v1/v2) | IR graphs, states, properties, metadata (optimized) |
| WIDX / WDAT | | weight index / weight bytes, 64 KiB aligned |
| ARTS (5) | artifact-set id | one artifact set (new in v2) |
| KSET (4) | v1 target | retired: a v1 kernel set; skipped like an unknown kind and dropped by the next rewrite |
| DESC (6) | `model.json` | the model description (kind and components) as UTF-8 JSON; optional, see below |
| ATCH (7) | attachment name | one attachment (tokenizer file, scheduler config, filter bank, voices, ...), 64 KiB aligned; optional |
| WLAY (8) | | weight layout facts kernels may rely on: `i32 count`, then per weight its name and `i32` scale row block (`WeightInfo.ScaleRowBlock`: rows of each matrix sharing every block scale, e.g. 128 for checkpoints with 128 x 128 FP8 scale blocks); optional, skipped by readers that predate it |
| WACT (9) | | activation schemes of quantized weights: `i32 count`, then per weight its name and `i32` scheme (`WeightInfo.Activations`: 1 weight-only, the products keep full-precision activations; 2 the format quantizes activations too), as the importer read them from the checkpoint's quantization config; weights without an entry are unspecified; optional, skipped by readers that predate it |
| WCBK (10) | | additive codebook forms (AQLM, `WeightInfo.Codebook`): `i32 count`, then per weight its name and the WIDX names of its codes, codebooks and scales. A weight that is decoded from this form (`CodebookWeight.ToDense`) has no WIDX entry and no bytes: type and shape follow from the three tensors, and the reader rebuilds the dense weight from them on demand. A weight that also has a WIDX entry keeps its stored bytes and gets the form; optional. Applied before WLAY / WACT, whose entries may name the rebuilt weights |
| BILD (11) | | the build record (`ModelBuildRecord`): what the graphs were built from and with, so a newer Sharplight can rebuild them from the stored weights (see "Rebuilding packages" below); optional, skipped by readers that predate it |

The DEFN section name selects its layout, so a file whose header `AddArtifacts` raised to version 3 keeps reading its older
definition correctly:

- **Layout 1** (empty name, written by v1 and v2): per graph the inputs, the node records (op, group, attributes, operand
  references, output names), outputs and runtime scalars.
- **Layout 2** (`ir.2`, written since v3) adds what runtime control flow and data-dependent shapes need. Each node record is
  followed by its **subgraph attributes** (`i32 n`, then n × (attribute name, nested graph record in the same layout)): the
  `then_branch` / `else_branch` of `If` and the `body` of `Loop` are complete graphs, rebuilt and type-checked like the top-level
  ones (their weights are package weights referenced by name, so `Save` also stores the weights only a subgraph reads). Each
  graph record ends with its **dynamic symbols** (`i32 n`, then n × (name, bound expression text)), declared under their exact
  names on load because node attributes (`count_symbol`, `output_symbols`) refer to them. Packages can therefore store models
  with runtime `If`, `Loop` and `Scan` and with data-dependent ops (`NonZero`, `NonMaxSuppression`, `Unique`, ...).

## Model description: kind and components (DESC, ATCH)

Every model kind lives in the same container: one DEFN section with all graphs of all components, one weight index and one
weight data section (every weight 64 KiB aligned and memory mapped in place, no per-load conversion), and optional artifact sets.
What the model *is* and how its graphs and weights divide into parts is the **model description** (`Sharplight.Models.ModelDescription`),
stored as JSON in a DESC section named `model.json`. Nothing in it is specific to a model kind: the kind and the component roles are
open strings, configuration is free JSON, and attachments are generic named byte ranges. It is written by
`System.Text.Json` with a source-generated context (camelCase names).

```json
{
  "schemaVersion": 1,
  "kind": "speech-recognition",
  "components": [
    { "role": "encoder", "graphs": ["encode"], "weightPrefixes": ["encoder."] },
    { "role": "decoder", "graphs": ["decode"], "weightPrefixes": ["decoder.", "token_embedding.", "output."],
      "symbolBounds": { "T": 448, "ctx": 448, "E": 1500, "R": 1 } },
    { "role": "tokenizer", "attachments": { "tokenizer": "tokenizer/tokenizer.json" } },
    { "role": "feature-extractor",
      "config": { "type": "log-mel", "sampleRate": 16000, "fftSize": 400, "hopLength": 160, "melBins": 80, "center": true,
                  "padMode": "reflect", "trailingPadding": 480000, "dropLastFrame": true, "logBase": "10", "logFloor": 1e-10,
                  "dynamicRange": 8, "logOffset": 4, "logScale": 0.25 },
      "attachments": { "mel-filters": "feature-extractor/mel-filters" } }
  ],
  "config": { "sampleRate": 16000 }
}
```

(Whisper as `EncoderDecoderAdapter` describes it, docs/model-support.md section 13. The tokenizer is the canonical `TokenizerData` JSON
attachment, which `TaskModel.CreateTokenizer(role)` prefers over metadata keys; a component's `T` and `ctx` bounds replace the load
options' batch and context sizes in `TaskModel.CompileComponent` and in precompilation.)

| field | meaning |
|---|---|
| `schemaVersion` | layout version (1). Additions keep the version and readers ignore fields they do not know; a reader rejects a newer version |
| `kind` | what the model does (`ModelKinds`: `text-generation`, `speech-recognition`, `speech-synthesis`, `image-generation`; open-ended, e.g. `depth-estimation`, `time-series`) |
| `components[].role` | the part (`ModelComponentRoles`: `encoder`, `decoder`, `tokenizer`, `feature-extractor`, `text-encoder`, `denoiser`, `vae`, `scheduler`, `vocoder`; open-ended, numbered variants such as `text-encoder-2`) |
| `components[].graphs` | names of the component's graphs in DEFN; empty for configuration-only components (tokenizer, scheduler) |
| `components[].weightPrefixes` | name prefixes of the weights the component owns (accounting, placement, inspection) |
| `components[].metadataPrefix` | prefix of the component's canonical metadata (e.g. a second tokenizer), or null for the model's unprefixed metadata |
| `components[].config` | component configuration as JSON values; the keys belong to the importer and the task implementation that use them |
| `components[].attachments` | local name → ATCH section name |
| `components[].symbolBounds` | default upper bounds of the component graphs' dynamic symbols (used by precompilation and `TaskModel.CompileComponent`; `T` and `ctx` set the row and context bounds) |
| `config` | model-level configuration |

An image generator, for example, is `kind: image-generation` with `text-encoder` (graph and tokenizer metadata), `denoiser`
(UNet/DiT graph), `vae` (`vae_decode`, `vae_encode` graphs) and a configuration-only `scheduler` component (`predictionType`,
`betaSchedule`, ... in `config`, or its original `scheduler_config.json` as an attachment).

**Attachments** (ATCH sections, `ModelDefinition.Attachments`) carry the files a component needs besides graphs and weights: tokenizer
files, scheduler configurations, mel filter banks, voice embeddings. Each is one section, named by its attachment name (e.g.
`tokenizer/vocab.json`), 64 KiB aligned and read from the mapping without copying (`TaskModel.ReadAttachment`). Importers hand attachments to the adapter through
`ModelSource.Attachments` (canonical names such as `feature-extractor/mel-filters`); the adapter places them in the definition and names
them in the description.

Backward compatibility: packages without a DESC section (every LLM package written before it existed, and packages written today for
models whose adapter sets no description) load unchanged and resolve to a text-generation model with one `decoder` component that
runs all graphs (`ModelDescription.Resolve`). The new sections do not change the container version: older readers skip section kinds
they do not know. `ModelPackage.Save` validates the description against the definition (unique roles, every named graph and
attachment exists); `Compact` keeps DESC and ATCH with the model part.

**Precompilation per component.** For a described model, `PackageTools.PrecompileAsync` (and `sharplight-convert precompile`) compiles the
graphs of every component, each with the given bounds plus the component's `symbolBounds`, into the same artifact sets. Code-tier
entries are content addressed (`kernel/<hash>`), so the kernels of all components coexist in one set per device profile and a load
finds them whichever component asks; `TaskModel.Compile` / `CompileComponent` consult and record into the package's sets through the
same `CompilationArtifacts` routing as `LlmModel` (a view of the `TaskModel`), and `TaskModel.Artifacts.Export()` returns what a load compiled.

**Inspection.** `PackageInfo.Attachments` lists the attachments, `DefinitionInfo.Description` gives the (resolved) description and
`DefinitionInfo.HasDescription` tells whether the package stores one. `sharplight-convert info` prints the kind and components; the
Studio package inspector shows them on the overview tab and lists DESC and ATCH in the section view.

## Paired models: packages beside a package

Some models speak through separate models that are loaded beside them on demand (`ModelImporterCatalog.FindPairedModels`, by role):
Qwen2.5-Omni's thinker through its talker (`speech-generator`) and token2wav (`speech-decoder`), MiniCPM-o's text model through its TTS
and token2wav. Each is a model of its own kind, so it is stored as a package of its own rather than as sections of the chat model's
package (#1503): `<folder>/<name>.<role>.slm` beside `<folder>/<name>.slm` (`ModelPackageImporter.PairedPackagePath`), e.g.
`omni.slm`, `omni.speech-generator.slm`, `omni.speech-decoder.slm`. The package importer pairs the packages of the known roles
(`speech-generator`, `speech-decoder`) that exist beside a package, so a converted speaking chat model keeps its voice wherever only
`.slm` is read (the C API). `PackageTools.Convert` writes them with `ConversionOptions.PairedModels` (off by default; callers that move
the destination afterwards must move the paired packages with it), `sharplight-convert convert` by default (`--no-paired`: the model
alone), and Hub pulls into the model store (`model.speech-generator.slm` / `model.speech-decoder.slm` beside `model.slm`, #1511). The paired packages take the destination's graph options, not its KV cache type and context length. A failed paired conversion
deletes the packages written by the call. Move, copy or delete the files together; a package named like another's paired package
(`x.speech-generator.slm`) is paired with `x.slm`.

## Rebuilding packages: build record (BILD)

A package stores the graphs an architecture adapter built, so a load needs no adapter. The same graphs then live as long as the file:
graph corrections of a newer Sharplight do not reach it, and options that are built into the graphs (the KV cache type, a context
length on the other side of a long-RoPE switch) cannot change at load. Since #654 a package can therefore be **rebuilt**: the
registered adapter runs again on the package's own weights and canonical metadata, so the original GGUF / Hugging Face files are
not needed for it.

**What a rebuild needs**, and where the package has it:

| input | stored in |
|---|---|
| canonical architecture id | DEFN (definition architecture) and BILD (per source) |
| hyper-parameters, tokenizer, chat template (canonical metadata) | DEFN source metadata (primary source); BILD for auxiliary sources (an `mmproj`, a drafter), whose metadata DEFN does not keep |
| canonical weights | WIDX / WDAT (in their stored, possibly re-quantized types); BILD maps each source's weight names to the definition's (a drafter's weights live under a prefix) and lists source weights the definition does not keep |
| attachments | ATCH, mapped per source in BILD |
| build options (KV cache type, context length, recurrent state type, convolution window type when it differs (#2415), auxiliary graphs, embedding pooling / normalization, adapter dimensions) | BILD |
| quantization | the stored weight types themselves (adapters accept any type); WLAY / WACT / WCBK facts travel with the weights |
| builder | BILD: engine version (informational) and **builder revision** (`ModelBuildRecord.CurrentBuilderRevision`) |

`ModelLoader.Build` records this (`ModelDefinition.BuildRecord`) for every definition an adapter or composite adapter builds;
`ModelPackage.Save` writes it as the BILD section (`BuildRecordCodec`, layout 1: engine version, revision, not-rebuildable reason,
options, then per source role, format, architecture, metadata unless it is the definition's own, weight / attachment name maps with
an empty target for unchanged names, missing weight names; layout 2, #2415, appends the convolution window type and is written only for
definitions whose windows differ from the recurrent state type, so every other package stays readable by older engines). A weight counts as the source's when the definition holds the same
`WeightInfo` object (adapters that derive a weight, e.g. a fused projection, store the derived one; its inputs are listed as missing,
and a rebuild that needs them fails cleanly). Definitions built from format-specific data that packages do not store (an ONNX
graph, `ModelSource.FormatData`) get a record with `NotRebuildableReason` instead of sources. Packages written before #654 have no
BILD section: they are rebuilt from their primary source alone (definition architecture, source metadata, weights under their
stored names, KV cache type taken from the stored caches), and the rebuild is refused when it lacks a stored graph (e.g. the
vision tower of a package converted with an `--mmproj`).

**When a rebuild happens** (`AdapterOptions.PackageGraphs`, also `ConversionOptions.PackageGraphs` for a package source of `convert`):

- `Auto` (default): the stored graphs, unless they cannot honour the load. An explicitly requested KV cache type
  (`LlmLoadOptions.KvCacheType`, which sets `AdapterOptions.RequireKvCacheType`) that would change a cache is rebuilt; f16, the
  default every front end sends, keeps a package's smaller caches (logged). A context on the other side of the graphs' long-RoPE
  switch (definition properties `graph.context_threshold` / `graph.long_context`, written by the decoder adapters for models with
  `rope.freq_factors_long`) is rebuilt too. When such a rebuild is impossible the load **fails** with the reason instead of ignoring
  the request. A package whose recorded builder revision is lower than the engine's is rebuilt when it can be, else loaded as stored
  (logged).
- `Stored`: never rebuild; requests the stored graphs cannot honour are logged.
- `Rebuild`: always rebuild with the recorded options (plus the requested overrides); fails when impossible.

Front ends (#688): CLI `--package-graphs auto|stored|rebuild` (serve: also the per-model key `package-graphs=`), hosting JSON
`packageGraphs` in `defaults` or per model (docs/hosting.md), Studio's load panel (advanced, *Package graphs*, shown for `.slm` files).

`ArchitectureCatalog.Rebuild(definition, options)` is the API underneath; the rebuilt definition owns the package's mapping, gets a
fresh record and goes through the graph optimization phase like any build. `sharplight-convert rebuild <slm> [-o dst.slm]
[--kv-type T] [--ctx N] [--no-optimize] [--drop-artifacts]` (`PackageTools.Rebuild`) writes the rebuilt graphs into a package; weights and
attachments are copied unchanged, artifact sets are kept by default (code entries are content addressed). `convert <slm> <dst.slm>
--kv-type T` does the same through `Auto`. `sharplight-convert info` prints the record ("Build: ...").

Raise `ModelBuildRecord.CurrentBuilderRevision` in a change whose graph correction must reach existing packages: from then on every
package with a record of a lower revision is rebuilt at load (cost: see "Rebuild cost" below).

## Compatibility promise

Two directions, for the container, the DEFN layouts, DESC and BILD:

**Older file, newer reader — always readable.** Every Sharplight reads the weights, graphs and metadata of every package an earlier Sharplight wrote: container versions
1-3 (`ModelPackage.Version` is the newest), DEFN layouts 1 and 2, DESC `schemaVersion` 1, packages with or without DESC, ATCH, WLAY,
WACT, WCBK or BILD. A newer IR keeps the meaning of every op and attribute an older writer used; when it changes how an op is
interpreted, the old meaning stays readable (a new op or attribute instead of a reinterpretation). The stored graphs are used as they
are unless the package is rebuilt (above), so an old package keeps its old graphs until it is rebuilt — with `Auto` that happens on
its own once the builder revision moved past the package's and the package has a record. Packages without a record (written before
#654) keep their graphs until rebuilt explicitly (`sharplight-convert rebuild`, `PackageGraphs.Rebuild`).

The exception is the version 1 kernel set (KSET, kind 4): it only held recompilable kernels and is not read any more. A package that
has one loads like a package without artifact sets (the section is skipped, kept until the next rewrite drops it); precompile again.

**Newer file, older reader — readable where only additions were made, refused otherwise.**

- Section kinds an older reader does not know are skipped (they are additions by definition: BILD, WLAY, WACT, ... were added this
  way); a package that needs such a section to load correctly does not get a new kind but a new container version.
- A newer container version (header `version` above the reader's `ModelPackage.Version`), DEFN layout (section name other than
  empty or `ir.2`), or DESC `schemaVersion` is **refused** with an error naming the version: those numbers are raised only for changes
  an older reader would misread, so refusing is the safe outcome. Additions within a version (new DESC fields, new BILD fields) keep
  the version, and readers ignore fields they do not know.
- An op or attribute name the older reader does not know fails the load with the name (the IR has no "ignore" semantics).
- A BILD layout the reader does not know is ignored: the package loads with its stored graphs, it only cannot be rebuilt by that
  reader.

In short: upgrading Sharplight never makes a package unreadable; downgrading works for packages that only use what the older version
knows, and fails loudly — never silently wrong — otherwise. Keep the source files only if you want to convert with options a package
does not record (another adapter dimension set, a different `--mmproj`); for graph corrections and KV / context changes the package is
enough.

## Artifact sets

An **artifact set** is: descriptor (string → string, at least `provider`, `tier`, `kind`), then entries (key → bytes). ARTS
layout: `i32 format (1)`, `i32 n` + n key/value strings (keys sorted), `i32 m` + m × (key, `i64` offset relative to the section,
`i64` length), entries 16-byte aligned. The section name is the set id `provider.tier.kind.<16 hex of SHA-256 over the sorted
pairs>`, so storing a set with an identical descriptor replaces the old one (`PackageTools.AddArtifacts`). `sharplight-convert precompile`
merges a code-tier set into the stored one with its descriptor instead (union of the entries, see "What to do with a stale package").
Descriptors written today:

```
provider=vulkan tier=code   kind=spirv          target=spirv_1_6 subgroup=32 shared=49152 features=bf16,fp16,... compiler=slang-2026.22.0+<build>
provider=vulkan tier=binary kind=pipeline-binary vendor=10de device=<pci device id> device_name=<name> cache=<pipelineCacheUUID> driver=<hex>
                abi=1.256 binary_key=<global VK_KHR_pipeline_binary key>
provider=vulkan tier=binary kind=pipeline-cache  vendor=10de device=<pci device id> device_name=<name> cache=<pipelineCacheUUID> driver=<hex> abi=1.256
```

(A future CUDA provider would write e.g. `provider=cuda tier=code kind=ptx sm=90`.) Well-known keys are in
`ArtifactDescriptorKeys`, tiers in `ArtifactTiers` (`code`, `binary`). Version 1 kernel sets (KSET, kind 4) are not read: they are skipped like an unknown
section kind (inspection lists them by the number `4`) and dropped from the section table by the next rewrite.

Matching: a device publishes its targets per tier (`IComputeDevice.ArtifactTargets`, a list of `ArtifactTarget`: descriptor,
significant `MatchKeys`, and `KeyPrefixes` that route cache keys to the tier). A stored set matches when provider, tier, kind and
every match key are equal. Vulkan: the code tier matches on `target` only (entries are content-addressed `kernel/<hash>` of
compiler version, source, entry point, target and macros, so a set for a broader or narrower profile is still safe to consult:
a hit is always correct, a miss compiles); the `pipeline-binary` set matches on `vendor`, `device` (model), `binary_key` (the
driver's global pipeline binary key) and `abi`, the `pipeline-cache` set on `vendor`, `device` and `cache` (pipelineCacheUUID), so
one set serves every card of that model on that driver build. A `pipeline-binary` set holds per kernel `vulkan/pipeline_binary/<kernel
hash>` (`PipelineBinaryCodec` format 2: the pipeline key, then per driver binary its key, size and SHA-256) and the binaries' data
once per set, content-addressed as `vulkan/pipeline_binary/data/<sha-256>` (a driver may return the same binary for every pipeline:
NVIDIA's 2 MiB dictionary, #1324; format 1 entries with inline data are no longer read). NVIDIA's proprietary driver stores a
`pipeline-cache` set instead (its binaries only load where the capturing process's shader disk cache is, docs/load-times.md).
Matching is not trust: each kernel binary entry carries SHA-256 checksums and the pipeline key it was captured under, which the device compares with the key of its own create info before the
driver sees the bytes; a pipeline cache blob's header must name the device and driver build. Anything that does not fit is ignored
(`VulkanDevice.RejectedDeviceCode`) and the kernel is compiled from the portable code. Unknown providers, tiers and kinds are
skipped. The CPU device declares no targets and gets no cache.

Loading (`CompilationArtifacts`, used by `LlmModel`, `TaskModel` (and its text embedder and reranker), and by ONNX hosts such as
`sharplight-onnxrun` that compile a package's graph with `CompileOptions.CacheFor = new CompilationArtifacts(source.Artifacts).For`;
the load options' `Artifacts` lets several loads share one recording): per device one cache that routes each key to the tier claiming it (the Vulkan
code tier claims `kernel/`, the binary tiers `vulkan/pipeline_binary/` and `vulkan/pipeline_cache`), consults all matching stored
sets of that tier newest first, and records the portable code compilation used for `CompilationArtifacts.Export`. Each kernel uses the best
stage stored for the device automatically: its binary when one matches (no driver compilation), else its portable code (no Slang
compilation; the driver compiles), else it is compiled from source. Device code is not recorded while loading; produce it with
`CompilationArtifacts.CompileDeviceCodeAsync(providers)` (the device stage of each device's provider, as `sharplight --save` does).
What a provider's portable stage adds beyond the kernels compilation records (Metal: metallibs) comes from
`CompilationArtifacts.CompletePortableCodeAsync(providers)` (`IExecutionProvider.CompletePortableCodeAsync`, default: nothing), which
`sharplight --save` calls before the device stage (#670).

Appending artifact sets (`PackageTools.AddArtifacts`) never rewrites weights; superseded sets become dead space, and
`PackageTools.Compact` / `sharplight-convert compact` rewrites the file without it (the model part is copied byte for byte so
weight offsets stay; live artifact sections are packed after it). `PackageTools.Strip(path, provider?, tier?, progress?, ct)` removes sets by
provider/tier by rewriting only the table.

### Extending the format: one framework for every provider

The container knows no provider. Vulkan, Metal, CUDA (and any future provider) store their code through the same artifact sets and
differ only in what they declare; nothing in `Sharplight.Package` or `CompilationArtifacts` names a provider, and no provider
assembly reads or writes package sections itself (they only implement `IExecutionProvider`'s stages and `IComputeDevice.ArtifactTargets`):

| | Vulkan | Metal | CUDA |
|---|---|---|---|
| code tier (kind, matched on) | `spirv`, `target` | `msl` (+ `metallib/<hash>` entries), `target` | `ptx`, `target` |
| binary tiers (kind) | `pipeline-binary` / `pipeline-cache` | `binary-archive` | `cubin` (driver JIT), `cubin-arch` (offline, `IOfflineDeviceCodeCompiler`) |
| entry keys claimed (`ArtifactTarget.KeyPrefixes`) | `kernel/`, `vulkan/pipeline_binary/`, `vulkan/pipeline_cache` | `kernel/`, `metallib/`, `metal/binary_archive` | `kernel/`, `cubin/`, `cubin-arch/` |

A new provider needs no format change: it declares its targets (descriptor, significant match keys, key prefixes), returns
`PortableCodeSet` / `DeviceCodeSet` from its stages, and validates its own entries before use (a hit is never trusted on the
descriptor alone). A new kind of content that is not device code (beyond artifacts) is a new section kind, which older readers skip.

**A package is readable without any provider.** Opening, inspecting (`ModelPackage`), loading on another device, converting,
appending, stripping and compacting never need the provider a set is for, so a package with only Metal sets loads on a Linux CPU
host, and a package with sets for a provider this version has never heard of loads everywhere (`ProviderIndependenceTests`, whose
test project references no GPU provider):

- Sets of providers, tiers or kinds no open device declares are kept in the file and offered to no device.
- A set this version cannot decode (an ARTS format above 1, a damaged directory) is skipped, not fatal: loads ignore it,
  `PackageInfo.UnreadableArtifactSets` lists it with the reason (`sharplight-convert info` prints it), `Compact` and `AddArtifacts`
  keep its bytes, `Strip` / `RemoveArtifactSets` select it by the provider, tier and kind its id (`provider.tier.kind.hash`) names,
  and `ReadArtifactSets` (convert, rebuild, quantize, optimize) leaves it behind.
- Section kinds a reader does not know are skipped and kept by every edit (see "Compatibility promise").

## Device profiles (offline precompilation)

Lowering depends only on `LoweringOptions` (target, subgroup size, shared memory, features, submission budget, compile options).
`DeviceProfile` (Sharplight.Core, JSON through a source-generated `JsonSerializerContext`) captures what code generation needs,
provider-neutrally: `provider`, `codeTarget` (`spirv_1_6`), `subgroupSize`, `maxSharedMemory`, `features` (provider-neutral
`DeviceFeatures` names: the device's *enabled* features, i.e. detected minus device-level disables), `submissionBudgetMs`, plus
`kind` (it shapes graphs: e.g. no device sampling head on a CPU-class device such as llvmpipe), `totalMemory` (placement; 0 =
unknown, an offline device then assumes 1 TiB), display `name`/`vendor` and informational `properties` (vendor/device ids,
coopmat shapes, ...; never used for compilation).

- Export: `IComputeDevice.CreateProfile()` (null for providers that cannot compile offline); `sharplight-convert profile --device
  vulkan:0 [-o file] [--disable-features ...]`.
- Portable stage without the device: `IExecutionProvider.CompilePortableAsync` with the profile (see below; `ExecutionProviderCatalog.TryFindForProfile`
  finds the provider without probing drivers). Vulkan runs the workload on its internal `VulkanProfileDevice`, which shares
  `SpirvCodeGenerator` with the live `VulkanDevice` (the one place that turns subgroup size, shared memory, enabled features and budget
  into `LoweringOptions`, lowers, and builds the code-tier `ArtifactTarget`), so the descriptor and every `kernel/<hash>` key are
  identical to a live device of that profile. It lowers, waits for Slang and returns segments that cannot run; no VkInstance,
  VkDevice, memory or pipelines. `DeviceOptions.DisabledFeatures` and `DeviceOptions.SubmissionBudget` apply as on a live device.
- `sharplight-convert precompile <slm> --profile <file|name>` stores the code tier for the profile, and the binary tier where the
  provider compiles device code without the device (`IOfflineDeviceCodeCompiler`: CUDA's per-architecture cubins, `kind=cubin-arch`,
  [cuda.md](cuda.md#two-stage-precompilation)); for other providers the binaries need the driver (`precompile --device`).
- Well-known profiles ship embedded in `sharplight-convert` (`profile --list`, `profile --show <name>`), each exported with
  `profile --device` from a real device on the development machine: `rtx-pro-6000-blackwell` (NVIDIA RTX PRO 6000 Blackwell Max-Q,
  driver 610.57.04), `nvidia-no-matrix` (the same export with `--disable-features matrix_f16,matrix_bf16,matrix_int8,matrix_workgroup,bf16`,
  memory left unknown: portable kernels for NVIDIA GPUs with subgroup 32 and 48 KiB shared memory), `radv-raphael` (AMD Raphael
  iGPU, RADV Mesa 26.1.6, subgroup 64) and `llvmpipe` (Mesa 26.1.6 / LLVM 22, subgroup 8). Their kernels were verified to load on
  the respective live device with zero Slang compilations.

**Known device models (no export needed).** Where code generation follows from a device's published specification, a provider
builds the profile of a model that is not present: `IKnownDeviceCatalog` (Sharplight.Core; `KnownDevices`, `CreateKnownProfile(id,
KnownDeviceOptions)`), reached provider-neutrally through `ExecutionProviderCatalog.KnownDevices()` / `TryCreateKnownProfile(provider,
id, options, out profile)`. `KnownDeviceOptions` describes the target machine: `Driver` (provider notation; null = the oldest supported),
`OptionalFeatures` (features that need an optional component there, listed per model in `KnownDevice.OptionalFeatures`) and
`DisabledFeatures`. The CUDA provider implements it for the NVIDIA models of `CudaKnownGpus` (Turing to Blackwell: name as
`cuDeviceGetName` reports it, compute capability, SM count, memory): the profile comes from the same code as a live device's
(`CudaDeviceProperties.FromKnown` → `ToDeviceInfo` → `CudaCodeGenerator.CreateProfile`), so its PTX is what a live device of that model
and driver asks for (see [cuda.md](cuda.md#two-stage-precompilation)). Vulkan does not: its code depends on what the installed driver
reports (subgroup sizes, cooperative-matrix shapes), so its profiles are exported from real devices. The Metal provider implements it
for the Apple-silicon GPU families (#252, `MetalKnownFamilies`: `apple7` = M1 .. `apple10` = M5 / M6; `Driver` = the target's macOS
version, default 13.0): Metal code generation depends only on SIMD width 32, 32 KB of threadgroup memory and the feature set, which
are the same on every family, so one `metal:apple7` set serves every Apple-silicon Mac (see [macos.md](macos.md#precompiled-kernels-648)).
In `sharplight-convert`: `profile --list` lists the known models, `profile --known cuda:rtx-4090 [--driver 13.2] [--optional-features
library_gemm]` prints one, and `precompile --profile cuda:rtx-4090` (or `metal:apple7`) compiles for one with the default target machine.

Because the code tier matches on `target` only and entries are content addressed, a package may carry code for several profiles;
a device uses whichever entries its own lowering asks for (e.g. `nvidia-no-matrix` code serves the RTX PRO 6000 when it runs with
`--disable-features matrix_f16,matrix_bf16,matrix_int8,matrix_workgroup,bf16`).

## Two-stage precompilation

Every execution provider implements the same contract on `IExecutionProvider` (Sharplight.Core, no provider names):

| Member | Vulkan | CPU | Metal |
|---|---|---|---|
| `PortableCodeFormat` | `spirv_1_6` | null | `metal` (MSL, plus a metallib per kernel where the Metal toolchain is installed) |
| `CompilePortableAsync(PortableCompilationRequest)` → `PortableCodeSet` (code tier) | SPIR-V for the request's `DeviceProfile`, by running its `CompilationWorkload` on a compile-only device; no driver | empty | MSL for the profile on any OS (`kernel/<hash>`); on a Mac with the Metal toolchain also each kernel's metallib (`metallib/<hash>`), from which loads create the library without compiling MSL (docs/macos.md, #648) |
| `CompletePortableCodeAsync(device, portable, stored)` → `PortableCodeSet` (a load's recording completed like the portable stage) | unchanged (default) | unchanged (default) | adds the metallibs (stored ones, else built with the Metal toolchain) |
| `CompileDeviceSpecificAsync(device, portable)` → `DeviceCodeSet` (binary tier) | pipeline binaries per kernel (VK_KHR_pipeline_binary) when `kernel_binaries` is enabled, else one dedicated pipeline cache | empty | an `MTLBinaryArchive` with a pipeline per kernel (libraries and pipelines compiled in parallel first), keyed by GPU architecture, OS version + build and kernel ABI |

The code sets are opaque keyed entries plus a descriptor (`CodeSet.ToArtifactSet()` stores them as ARTS sections), so the package
format does not change for a new provider; it only declares its `ArtifactTargets` (a code target matched on its portable format
and a binary target matched on device identity, driver and ABI) and maps entries to keys. `kernel_binaries` is a provider-neutral,
disableable `DeviceFeatures` name (detected per device, `DeviceOptions.DisabledFeatures` / `SHARPLIGHT_DISABLE_FEATURES`); without
it, or when the driver cannot capture binaries, the Vulkan device stage falls back to the pipeline cache blob. Neither changes the
generated code, so it is not part of profiles or code descriptors.

`PackageTools.PrecompileAsync(path, targets, options, progress, ct)` drives the
stages for a package: per device it opens the device, takes its profile (`IComputeDevice.CreateProfile`), runs the portable stage
(once per distinct profile: identical GPUs share it) and the device stage (once per device identity and driver), and finally
appends every new set in one crash-safe write (as `PackageTools.AddArtifacts`: sections and table are flushed before the header
switches to the new table; an exception truncates the file back to its original length). It returns a `PackagePrecompileResult`
(per device: portable and device code summaries with sizes and sharing; skipped providers and devices with the reason; stored and
unchanged sets). A device or profile whose compilation failed (driver or compiler error), a single device included, is a `SkippedProvider` with
`Failed` (`result.Skipped.Where(s => s.Failed)`, progress stage `Failed`), not a quiet skip, and `sharplight-convert precompile` exits with code 2 when anything failed (#652). The compilation
workload (`ModelCompilation`) compiles the graphs the way the loaders do (see `precompile` below), creating their sessions and
decoders on compile-only devices: segments that cannot run report `ICompiledSegment.CanExecute` false, and
`CompiledModel.SetInput` skips them, so the clients' construction-time inputs (the fixed block tables of window-sized session caches,
Gemma 3 / 4) need no special case, while running such a model still fails.

## The per-user artifact store

The artifact sets of a package also have a second location: the per-user `ArtifactStore` (Sharplight.Core). It sits in
`artifacts` in the cache folder of the storage location (`StorageLayout.ArtifactsDirectory`, see [storage.md](storage.md)): that is
`~/.cache/sharplight/artifacts` in system mode on Linux, and `data/cache/artifacts` next to a portable package. A set there
is the same set a package holds: the same descriptor, id (`ArtifactDescriptor.Id`), keys, tier and matching. Each set gets its own
directory named by its id, with the descriptor in `descriptor.json` and one file per entry. An entry file holds the key, the data
and a SHA-256 of the data. Entry files are not ARTS sections, because each one has to be replaced atomically on its own.
Precedence when a device compiles a kernel:

1. matching sets stored with the model (the package's `code` and `binary` tiers),
2. the store: the code-tier set of the device's exact descriptor; device code (`pipeline-binary` and `pipeline-cache` sets of the
   device model and driver) is read by the device itself,
3. compilation; the new portable code is recorded for the model (`TaskModel.Artifacts`) and written to the store, and the driver
   pipeline cache is saved to the store's `pipeline-cache` set in the background (`PipelineCacheSaver`): at once after the first
   compile that created pipelines, then at least 10 s apart, and when the device is disposed; only when the blob grew, and not any
   more in a process whose blob passed the 256 MB cap. Not on MoltenVK, which neither loads nor stores
   the blob: loading one compiles every kernel in it (#581, docs/macos.md).

The package stays the primary location. It is only written when a host precompiles, converts or saves on purpose, and device code
from the store is never exported into a package. The store helps everything a package cannot: GGUF, Hugging Face and ONNX models
loaded from their own files, graphs built in code (tests), and kernel development, where content-addressed keys mean only changed
kernels compile again. A descriptor that does not hash to its directory name, or does not parse, makes its set invisible. An
entry that fails its checksum or names another key is a miss and is deleted. Device code must still pass the same per-entry
validation as device code from a package. A driver update gives new descriptors, so stale device code is never consulted and is
eventually evicted. All writes go to a temporary file that atomically replaces the target, so several processes can share the
store. It is size capped at 2 GiB over all sets: past the cap the least recently used entries are deleted, and descriptors are
kept. The store is the storage layout's (`StorageLayout`, or `DeviceOptions.Storage`); the process override
`SHARPLIGHT_COMPILATION_CACHE=<dir>` moves it and `=off` turns it off. `DeviceOptions.KernelCacheDirectory` picks the
directory per device, and `DeviceOptions.UseCompilationCache = false` turns the store off for a device (`sharplight-convert precompile` and
`PackageTools.PrecompileAsync` compile into a fresh temporary store unless `--use-kernel-cache` / `PrecompileOptions.UseUserKernelCache`
says otherwise; either way the stored sets hold exactly the model's kernels).

## Stale artifacts: compatibility query, load statistics, prune

Artifact sets age: a driver update, a new macOS build, a Sharplight version with another kernel ABI or kernel compiler gives devices
new descriptors (see "Matching" above). A load then skips the old sets silently and compiles; what it compiles goes to the
artifact store, never into the package, so the old sets stay in the file as dead weight. Three public, provider-neutral parts make
that visible and fixable (Sharplight.Core; providers only declare their `ArtifactTargets` and fill counters):

**Which stored sets match this device, and what a load would compile.** `ArtifactCompatibility.Check(device, modelSets)` (descriptors,
e.g. `PackageInfo.ArtifactSets[i].Descriptor`, or a `ModelSource.Artifacts`; null for a GGUF / Hugging Face / ONNX model) and
`ModelPackage.CheckArtifacts(path, device)` compare descriptors only (no entry is read, nothing is compiled) and return an
`ArtifactCompatibilityReport`:

- `Sets`: per set (`ArtifactSetCompatibility`: `Source` model or store, `Id` = section name, descriptor, compared `Target`) a status
  and the differing keys (`ArtifactKeyMismatch`: key, stored value, device value, `Reason`):
  - `Usable`: the device consults the set (model sets: `ArtifactTarget.Matches`, plus the compiler for targets that record one;
    store sets: the device's exact descriptor, the only one it reads from the store).
  - `Stale`: same provider, kind, GPU and code target, but every difference is a *version*: `Driver` (driver build, Vulkan
    pipelineCacheUUID / pipeline binary key; on Metal the OS version and build), `KernelAbi`, or `Compiler` (code-tier entry keys include
    the compiler version, so nothing would hit). The device never takes anything from such a set.
  - `OtherDevice`: another GPU (`Gpu`: vendor / device model or Metal GPU architecture), code target (`CodeTarget`: target, and for
    store sets subgroup / shared memory / features) or provider: possibly right for another machine, never stale.
  - `NotApplicable`: a tier or kind the device does not use (Vulkan kernel binaries on a device using the pipeline cache).
- `Targets` (`ArtifactTargetOutlook` per device target): the usable model sets and whether the store holds the exact set, i.e.
  where its entries come from; `CompilesKernels` (no stored portable code: the kernel compiler runs) and `CompilesDeviceCode` (no
  stored device code of any binary tier: the driver compiles from portable code). Stored sets cover the kernels they were built for
  (context length, batch, slots); a kernel they lack is compiled at load whatever the status.

**What a load did.** `LlmModel.LoadStatistics` / `TaskModel.LoadStatistics` (`ModelLoadStatistics`, a snapshot that later compilations
of the model add to): `StageTimes` per `LoadStage` (wall time with unfinished work in that stage; stages overlap), per device
(`DeviceLoadStatistics`) a `DeviceCodeStatistics` — `Kernels`, `KernelsFromCache` (portable code from the model's sets, the store or
the process), `KernelsCompiled`, `Pipelines` (CUDA: kernel modules), `PipelinesFromDeviceCode` (Vulkan kernel binaries, CUDA cubins,
Metal binary archive), `PipelinesCompiled`, `RejectedDeviceCode` (present but refused: damaged, other driver / OS build / ABI; Metal also
counts refused metallibs), `PipelineTime` (summed over threads) — and `ModelArtifactEntries` (entries taken from the model's own sets).
`IComputeDevice.CodeStatistics` is the same counter set per device since it was opened (default all zero: CPU, remote). The model counts
what its devices' counters did while its segments compiled, so a concurrent load on the same device can add to it. This replaces
reading the `[load]` lines of `SHARPLIGHT_LOAD_TIMING=1`, which stay as a diagnostic.
Hosting reports it per loaded model in the status (`HostedModelStatus.LoadStatistics`, `LoadedModel.LoadStatistics`; in
`HostStatus.ToJson()` and `GET /admin/status`), the C API through `sharplight_model_get_load_statistics` (docs/c-api.md), and Studio's
package inspector checks a package's sets on the local devices and prunes stale ones (docs/studio.md, *Artifacts*; #686).

**What to do with a stale package.** Loading never rewrites a package (the package stays read-only at load, see "The per-user
artifact store"). The owner refreshes it explicitly:

1. `sharplight-convert precompile x.slm --device <provider:index>` (or `--all-devices` / `--profile`) appends sets for the current
   driver, OS and Sharplight (crash-safe append; identical descriptors replace their old section). A produced set counts as
   "Already stored" only when the stored set with its descriptor holds every entry with the same bytes, so a single-blob device set
   (Metal's binary archive, Vulkan's pipeline cache) built with other options, graphs or kernels replaces the old one (#736). A code-tier
   set keeps the stored entries it lacks (its entries are content addressed, #857): precompiling again with other `--ctx` / `--slots` /
   `--batch` adds the kernels those sizes need, so one package serves several load sizes without a kernel compiler. The merged set is
   written as a new section (the old one becomes dead space until `compact`);
2. `sharplight-convert prune x.slm [--device ...] [--dry-run] [--compact]` removes the sets that are `Stale` on at least one device
   checked and `Usable` on none (`ArtifactCompatibility.StaleModelSets` + `PackageTools.RemoveArtifactSets`, which rewrites only the
   section table); sets for GPUs or providers that were not checked are never removed;
3. `--compact` (or `compact`) gives the bytes back.

`sharplight-convert artifacts <model> [--device ...] [--no-store]` prints the report for a package, or for any other model file the
artifact store's sets of the device's provider. The store needs no pruning: a new driver gives new descriptors, and old sets age out
through its size cap (least recently used first).

**Compatibility statement.** Artifacts are optional caches, never required for correctness: a package whose sets are all stale or
foreign loads and runs exactly like one without sets, only slower to load. Device code is never trusted on descriptor match alone
(per-entry checksums and keys, pipeline cache headers), so a mislabeled set is rejected, counted in `RejectedDeviceCode`, and compiled
around. A Sharplight version that changes how kernels receive their arguments raises the provider's kernel ABI, which makes older
device code `Stale`; a new kernel compiler makes older portable code `Stale` (its keys no longer occur). Readers skip providers, tiers
and kinds they do not know, so packages with sets for newer providers stay loadable by older versions.

## Public inspection API (Sharplight.Package)

`ModelPackage.Inspect(path)` → `PackageInfo` (a snapshot; the file is closed again; no weight or artifact entry bytes are read):
`Version`, `FileSize`, `ReclaimableBytes` (what `Compact` would remove), `Weights` (`PackageWeightInfo`: name, type, shape, bytes),
`Attachments` (`PackageAttachmentInfo`: name, size), `CodebookWeights`
(`PackageCodebookWeightInfo`: dense weights stored only as a codebook form), `ParameterCount` (those weights count with their dense shape), `ArtifactSets` (`ArtifactSetInfo`: id, descriptor,
provider/tier/kind, entry count, total bytes, `ArtifactEntryInfo` key + size), and `Definition` (`DefinitionInfo`,
decoded on first access: architecture, name, states, raw properties and metadata with `DefinitionInfo.FormatValue` for display,
`GraphInfo` per graph with node count, op histogram, inputs/outputs as `GraphValueInfo` (type, shape, role), weight and state
counts, a lazily built node table of `NodeInfo` (id, op, group, attributes, inputs, outputs), and the lazily built textual IR
`GraphInfo.Ir`: one `IrLine` per line of `ComputeGraph.Dump` (depth, kind, text, scope, node id, defined and used value ids;
control-flow subgraphs get their own scope)). Used by `sharplight-convert info` and the Studio package inspector.

`NodeInfo.InputValues` (`NodeInputInfo`: value id, kind, name, type, shape, producing node id or -1) gives the dataflow edges of a
graph. File offsets (sections, the section table, weights, attachments, artifact sets and entries) are not part of the API (#1131): a
viewer that shows the whole file reads the header and section table described under "Container" above.

## Tools

- `sharplight-convert` (samples/Sharplight.Convert):
  - `convert <src> <dst.slm> [--no-optimize] [--kv-type] [--ctx] [--mmproj] [--shape NAME=DIMS] [--drop-artifacts]`: GGUF,
    Hugging Face directory, ONNX or `.slm` source. Graphs are optimized by `GraphOptimizer` while building (see above). Artifact sets of an `.slm` source are copied (`ModelPackage.ReadArtifactSets`) unless `--drop-artifacts`.
  - `info <slm> [--weights] [--entries] [--nodes <graph>]`.
  - `profile --device <provider:index> [-o file] [--disable-features]`, `profile --known <provider:model> [--driver] [--optional-features]
    [--disable-features]`, `profile --list` (shipped profiles and known models), `profile --show <name>`.
  - `precompile <slm> (--all-devices | --device <provider:index> | --profile <file|name|provider:model>) [--tier code|binary|all] [--disable-features] [--ctx]
    [--batch] [--slots] [--kv-tokens] [--bound SYMBOL=VALUE] [--use-kernel-cache]`: graphs are compiled the way their loaders
    compile them, into one shared recording: `LlmModel` (decode, decode_multimodal, vision_encode, and the serving batch decoder
    for `--slots` sequences, default 4 like `sharplight serve`; `--slots 1` skips it), the text embedder (embed) and reranker
    (classify) with their default batch limits; the graphs of every component of a described model with the component's bounds; other graphs (ONNX) as a `CompiledModel` with the CPU as fallback and the given
    bounds (the ONNX batch symbol defaults to 1). Not compiled: `decode_embeddings` (no loader compiles it; multimodal prompts use
    `decode_multimodal`) and the speculative-decoding variant of the batch decoder (its logits-row bound depends on the
    speculator). By default into a fresh temporary artifact store instead of the per-user one. `--all-devices` precompiles for every device of every available
    provider (as Sharplight Studio does; the tool registers Metal, Vulkan, CUDA and the CPU). Sets the package already holds completely are not stored again.
  - `strip <slm> [--provider] [--tier] [--compact]`, `compact <slm>`.
  - `rebuild <slm> [-o dst.slm] [--kv-type T] [--ctx N] [--no-optimize] [--drop-artifacts]` (`PackageTools.Rebuild` in Sharplight.Core):
    rebuilds the stored graphs with this Sharplight's adapters from the package's weights and metadata (see "Rebuilding packages"),
    in place or into a new package.
  - `artifacts <model> [--device <provider:index>] [--no-store]`, `prune <slm> [--device <provider:index>] [--dry-run] [--compact]`: see
    "Stale artifacts" above (default: every device of every available provider).
  - `optimize <slm> [-o dst.slm] [--force] [--drop-artifacts] [--passes]` (`PackageTools.Optimize` in Sharplight.Core): runs the
    graph optimization phase over the stored definition of an existing package — for packages converted by an older pipeline or
    with `--no-optimize` — and rewrites it, in place (the input is replaced only after the new package was written completely) or
    into a new package. Weights, description, attachments and artifact sets are carried over (code entries are content addressed
    and stay valid; `--drop-artifacts` drops the sets); a package already carrying the current pipeline id is left unchanged
    unless `--force`. A rewrite also reclaims dead space, like `compact`.
  - `quantize <slm> --type <type|mix> [-o dst.slm] [--mix] [--imatrix file] [--output-tensor-type T] [--token-embedding-type T]
    [--tensor-type REGEX=TYPE]... [--keep REGEX]... [--no-embeddings] [--allow-upcast] [--source-arch NAME] [--keep-artifacts] [--dry-run] [--list]`
    (`PackageTools.Quantize` in Sharplight.Core, rows converted by the CPU provider's `CpuWeightRequantizer`, #44 / #245): re-quantizes a
    package's weights without the original source. Only weights that every graph reads as the weight operand of `MatMul` /
    `MatMulId` or as a `Gather` table change type (those ops take any format); norms, biases, convolution kernels, MoE routers
    (`*.router.weight`, as llama.cpp's `ffn_gate_inp`) and weights no graph reads keep theirs. Each converted weight is decoded to
    f32 and encoded with ggml's quantizers row by row while the package is written (WDAT stays 64 KiB aligned): f32, f16, bf16, q8_0,
    q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, q3_k, q2_k, iq4_nl, iq4_xs, iq3_s, iq3_xxs, iq2_s, iq2_xs, iq2_xxs, iq1_m, iq1_s, plus
    f8e4m3_b32 (iq2_xxs / iq2_xs / iq1_s only with importance data, #308). A plain type gives every converted weight
    that type (byte-identical to `llama-quantize --pure`); a llama.cpp mix name (`Q4_K_M`, `Q5_K_M`, `Q3_K_M`, `Q4_K_S`, `Q2_K`,
    `IQ4_XS`, `IQ3_M`, `IQ2_M`, `IQ1_S`, ... — `QuantizationMix`; `--mix` with a type that is also a file type, e.g. `-t q6_k --mix`) applies
    `llama_tensor_get_type`'s rules on the canonical names (`QuantizationMixRules`: output head / tied table at q6_k, `attention.v`
    and `mlp.down` raised in llama.cpp's layers, 8-expert and 70B rules (80 layers with grouped key/value heads), the IQ1 / IQ2 / IQ3
    branches, the per-architecture rules of GLM-5-Next (q_a / q_b / NextN eh_proj at q8_0), Raon-1 mini (MLA latents kept at Q6_K /
    Q8_0, floors after the chain) and Muse Spark (latent / gate weights at q8_0), #320). With any target, `--pure` included, the weights
    llama.cpp's `tensor_allows_quantization` excludes keep their type (`QuantizationExclusions`: position / token-type tables, Gemma 3n
    altup / laurel, RWKV time-mix, T5 relative bias, MiniMax / Qwen3.5 indexer projections, and per architecture the hyper-connection,
    indexer, small delta-attention and MLA latent weights of GLM-5-Next, Raon-1 mini, Kimi K3.1, ...). The architecture comes from the
    `general.source_architecture` metadata (the GGUF `general.architecture` or Hugging Face `model_type`, stored at import since #320;
    `--source-arch` names it for older packages). Plans are compared with `llama-quantize --dry-run` by
    `tools/parity/quantize_plan_compare.py`. NextN blocks (`mtp.layers.N`) count as llama.cpp's last layers `blk.<trunk + N>` in the
    layer rules and the `attention.v` / `ffn_down` ranks, and in the layer count (`n_layer_all`, #339). As llama.cpp's `tensor_requires_imatrix`,
    a weight converted to iq1 / iq2 / iq3_xxs (or q2_k in `Q2_K_S`), other than the embedding table and the output head, needs an
    importance-matrix entry (a dry run only lists them). `--imatrix` reads `llama-imatrix` output (GGUF or legacy `.dat`, `ImportanceMatrixFile` in Import.Gguf; llama.cpp
    names are renamed to canonical ones) and encodes with ggml's importance-weighted quantizers (`quantize_q4_K(…, quant_weights)`,
    per expert for stacked experts); weights without an entry use the reference quantizers. K-quant
    targets fall back to q5_0 / q5_1 / q8_0 / q4_0 (the iq formats to iq4_nl) for rows that are not multiples of 256, as llama.cpp does, and f32 weights whose rows fit no block of the target nor of its
    fallback become f16 (llama.cpp's "must use F16 due to unusual shape", e.g. tiny GLM-5-Next's 48-column `q_up` at q8_0; bf16
    weights keep bf16 there, where llama.cpp writes f16, and `--tensor-type` targets keep the source, #340); weights already stored with
    as few bits per element as the target are kept unless `--allow-upcast`. The stored graphs are rebuilt against the new weight
    types (and type-checked); WLAY / WACT facts of converted weights (scale row block, activation scheme) are reset, since they
    described the old format. Artifact sets are dropped by default: the re-typed graphs need other kernels (code entries are
    keyed by content, so old entries would only be dead weight) — precompile the result.
- Device code stored by `precompile` and by `sharplight --save` holds only the model's pipelines: the device stage creates the
  pipelines of exactly the portable set's kernels, as kernel binaries or into a fresh driver cache, independent of the per-user
  artifact store.
- The package inspector in Sharplight Studio (*Library* › *Inspect*, or *Open .slm file…*; see [studio.md](studio.md)):
  overview (model, file, source, tokenizer, chat template, states), graphs (a pan/zoom dataflow drawing, the IR view in the
  `--dump-graph` format and a node table, all linked; node attributes, inputs with producers, consumers), weights
  (sortable/filterable, totals per type), artifact sets with the profile they were built for and their entries, metadata, and
  the raw section layout including unknown kinds. It reads no weight or entry data.

## Measured load times

Offline code tier (2026-11-13): `precompile --profile rtx.json` (the profile exported from the local RTX PRO 6000) with the
Vulkan loader pointed at a nonexistent ICD (`VK_ICD_FILENAMES=/nonexistent.json`): 133 kernels (decode, 4-slot batch decoder,
embed, classify) in 4.6 s, 4.0 MiB. Loading on the real GPU, cold (fresh `XDG_DATA_HOME`, `__GL_SHADER_DISK_CACHE=0`,
`SHARPLIGHT_LOAD_TIMING=1`): `slang Compiled = 0, DiskHits = 0` for the 107 decode kernels, `Compiled 'decode'` 708-748 ms and
1.2-1.3 s wall, versus 107 Slang compilations, 2.9-3.0 s and 3.5-3.6 s wall without artifacts. With `nvidia-no-matrix` code only:
`--disable-features matrix_f16,matrix_bf16,matrix_int8,matrix_workgroup,bf16` loads its 100 kernels with 0 compilations; without
the disables 48 of 107 kernels are compiled (the matrix-unit ones). ONNX convnext-tiny (`sharplight-onnxrun --provider vulkan`,
cold): `.onnx` 5.6 s compile / 6.2 s wall, precompiled `.slm` (code + binary) 135-194 ms compile / 0.5-0.7 s wall, 115 of 115
kernels from the package.

Qwen3-0.6B Q8_0, RTX PRO 6000 (shared GPU, noisy), `sharplight <model> -p hi -n 1`, cold = empty kernel cache (fresh
`XDG_DATA_HOME`) and NVIDIA shader disk cache off (`__GL_SHADER_DISK_CACHE=0`), 3 runs each; "compile" is `Compiled 'decode'`.

| Variant | Package size | Cold wall (s) | Cold compile (ms) |
|---|---:|---:|---:|
| GGUF | 0.63 GB | 4.8-6.1 | 3900-4900 |
| `.slm`, no artifacts | 615.8 MiB | 6.0-8.5 | 4900-6800 |
| `.slm` + code tier (107 SPIR-V kernels, 3.0 MiB) | 618.8 MiB | 2.8-3.6 | 1400-2200 |
| `.slm` + binary tier (pipeline cache, 3.7 MiB) | 619.5 MiB | 3.8-6.6 | 3000-5200 |
| `.slm` + both | 622.5 MiB | 1.34-1.38 | 390-420 |

Warm (user kernel cache and driver cache populated): GGUF 1.1-1.7 s (compile 560-1000 ms), `.slm` without artifacts 1.1-1.3 s,
`.slm` with both tiers 0.87-1.02 s (compile 260-320 ms).

Known CUDA profiles without the GPU (#249, 2026-11-30): SmolLM2-135M Q8_0 converted with `convert`, then
`CUDA_VISIBLE_DEVICES= sharplight-convert precompile smol.slm --profile cuda:rtx-pro-4500-blackwell --slots 1` (no device
visible): 166 Slang compilations, 167 PTX entries (10.5 MiB) plus 167 `cubin-arch` sm_120 cubins (9.0 MiB) in 161 s (32 s with
`--tier code` on a less loaded host). Loaded on a live RTX PRO 4500 Blackwell (shared host, noisy) with
`SHARPLIGHT_LOAD_TIMING=1 sharplight smol.slm --provider cuda -p hi -n 1` and a fresh `SHARPLIGHT_COMPILATION_CACHE=$(mktemp -d)`:

| Variant | Package size | Wall (s) | Compiled 'decode' (ms) | Slang / NVRTC compilations |
|---|---:|---:|---:|---|
| `.slm`, no artifacts | 148.5 MiB | 19.7 | 18500-51000 | 114 / 115 |
| `.slm` + code tier (PTX) | 159.0 MiB | 2.0-2.2 | 980-1110 | 0 / 0 (115 linked by the driver) |
| `.slm` + both (PTX + cubin-arch) | 168.1 MiB | 2.0 | 900-2400 | 0 / 0 (0 linked) |

`KnownGpuProfileTests` (incl. the GPU-gated `KnownProfileOfTheLiveGpuEqualsItsExportedProfile` and
`PtxForTheKnownProfileServesTheLiveDevice`) pass on that GPU, and `profile --device cuda:0` reports the table's name and SM count.

The same for `cuda:rtx-4090` (#453, 2026-11-30): `precompile --profile cuda:rtx-4090 --slots 1` without a visible device made 168
Slang compilations, 172 PTX entries (13.7 MiB) plus 172 `cubin-arch` sm_89 cubins (7.0 MiB) in 63 s (28 s with `--tier code`;
empty compilation cache, Ryzen 9 7950X with other load). The profile was built for the default driver 13.0 and loaded on a live
RTX 4090 with driver API 13.3, with a fresh `SHARPLIGHT_COMPILATION_CACHE` and a fresh `CUDA_CACHE_PATH`, 3 runs each:

| Variant | Package size | Wall (s) | Compiled 'decode' (ms) | Slang / NVRTC compilations |
|---|---:|---:|---:|---|
| `.slm`, no artifacts | 148.5 MiB | 16.7-17.1 | 15320-15710 | 116 / 120 |
| `.slm` + code tier (PTX) | 162.2 MiB | 2.8-3.2 | 1600-1730 | 0 / 0 (120 linked by the driver) |
| `.slm` + both (PTX + cubin-arch) | 169.2 MiB | 2.0 | 750-910 | 0 / 0 (0 linked) |

All 17 `KnownGpuProfileTests` cases pass there without a skip, and `profile --device cuda:0` reports the table's name and 128 SMs.
