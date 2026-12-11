# Verified-model catalog

`catalog/verified-models.json` lists the models that were checked from download to execution, each pinned to the exact Hub revision and
files that were verified, so they can be installed knowing that they work. It is the single source of truth for:

- Sharplight Studio's Discover page ("Verified" mode): per task, the models with their variants (quantizations), sizes, licenses, the
  verification summary and a one-click install that also installs the companions (text encoders, VAEs, vocoders, vision projectors).
- The model tables of [compatible-models.md](compatible-models.md), which are generated from it.

Searching the Hub finds many models that do not work (unsupported architectures, broken conversions, missing tokenizers); the catalog
only holds what passed a comparison with a reference implementation (or is marked partial).

## File format

JSON, schema version 1. The JSON schema is `catalog/verified-models.schema.json` (generated from the types in
`src/Sharplight.Hub/Catalog`, used by editors for completion); `CatalogValidator` checks everything else (see "Rules").

```jsonc
{
  "$schema": "./verified-models.schema.json",
  "schemaVersion": 1,
  "updated": "2026-11-16",            // a newer copy replaces an older one in Studio
  "docSections": [ ... ],             // the generated tables of compatible-models.md (columns per section)
  "entries": [
    {
      "id": "flux.1-schnell",         // unique; lower case, digits, '.' and '-'
      "name": "FLUX.1-schnell",
      "kind": "image-generation",     // Sharplight.Models.ModelKinds, "embeddings" or "reranker" (CatalogValidator.Kinds)
      "family": "FLUX.1",
      "architecture": "flux",
      "level": "verified",            // verified | partial | loads | verified-tiny (only verified and partial are installable)
      "license": "apache-2.0",        // from the model card of the variant's repository
      "gated": true,                  // a repository needs its terms accepted and a token
      "publisher": { "name": "Black Forest Labs", "countryOfOrigin": "DE", "url": "https://bfl.ai" },
                                      // who made the model (not who repackaged it); ISO 3166-1 alpha-2; used by the model feed
      "tags": ["vision", "moe", "tools", "reasoning", "reranker"],
      "variants": [
        {
          "id": "q8-0-gguf", "label": "Q8_0 GGUF", "format": "gguf", "quantization": "Q8_0", "recommended": true,
          "repository": "city96/FLUX.1-schnell-gguf",
          "revision": "<40-hex commit>",              // the commit the files were verified at
          "include": ["flux1-schnell-Q8_0.gguf"],    // how the files were chosen (or "tag": "Q8_0" for the selector)
          "primary": "flux1-schnell-Q8_0.gguf",      // what the converter opens ("" = the repository root folder)
          "files": [{ "path": "...", "size": 12693000000, "sha256": "<LFS oid>" }],   // or "gitOid" for files in git
          // optional: files published as byte ranges of one file, joined after the download (see "Split files")
          // "join": [{ "into": "evo2_40b.pt", "parts": ["evo2_40b.pt.part0", "evo2_40b.pt.part1"] }],
          // "requires": ["join"],                   // host features installing it needs (see "Host features"); required with a join
          "memoryBytes": 21000000000,                // rough device memory incl. companions (fit estimate only)
          "companions": ["clip-l", "t5xxl", "vae"],
          "quality": "near-lossless",                // optional: tier relative to referencePrecision (see "Variant ladders")
          "qualityNote": "Practically identical to BF16.",
          "level": "partial",                        // optional: lower than the entry's level for this variant only
          "verification": "Not compared with the reference on this file; ..."   // required with a partial level on a verified entry
        }
      ],
      "companions": [
        { "id": "t5xxl", "role": "text-encoder-2", "label": "T5-XXL encoder (Q8_0)", "repository": "city96/t5-v1_1-xxl-encoder-gguf",
          "revision": "...", "include": ["t5-v1_1-xxl-encoder-Q8_0.gguf"], "primary": "...", "files": [ ... ] }
        // "intoVariantFolder": true puts a companion's files into the variant's folder instead of passing them in the role,
        // "besideVariantFolder": true into a sibling folder named like the companion's repository (GLiNER's backbone tokenizer)
      ],
      "referencePrecision": "BF16",   // optional: what the variants' quality is relative to (BF16, or the release format: MXFP4)
      "verification": { "reference": "diffusers", "summary": "...", "providers": ["CPU", "Vulkan"], "date": "2026-11-15", "tests": [] },
      "notes": "...",
      "licenseNotice": "...",         // optional: what the user must know about a non-permissive licence (see below)
      "doc": [{ "section": "4", "cells": { "repositories": "..." } }]   // rows in compatible-models.md; cells override derived text
    }
  ]
}
```

### Licence notices

`licenseNotice` is an optional one-to-two-sentence note (at most 600 characters) on the licence: non-commercial use, a custom agreement, a
revenue or user limit, use restrictions, gated terms. `notes` stays for technical limitations and is never shown as a licence notice.
Every entry whose `license` is recorded and not a known permissive id (`apache-2.0`, `mit`, `bsd-*`, `cc-by-4.0`, `cdla-permissive-2.0`...,
see `CatalogLicenses`) must have one; `validate` reports the others. Read the model's licence on its Hub page when you write it. Studio
shows the notice once per model (a dismissible callout remembered in the settings, on the page of the model's kind and in Chat) and on the
Discover page of the entry; for a non-permissive licence without a notice (a catalog from another source) it shows a generic line.
Readers that do not know the field ignore it (the schema does not forbid extra members), so the schema version stays 1.

Formats: `gguf`, `safetensors`, `pytorch` (`.bin` / `.pth`), `diffusers`, `single-file`, `whisper-cpp`, `onnx`, `slm`. Companion roles
are the auxiliary roles of `Sharplight.Vision.AuxiliaryRoles` (`mmproj`, `vocoder`, `text-encoder`, `text-encoder-2`, `text-encoder-3`,
`vae`, `transformer-2`, `image-encoder`, `draft`, `lora`, `tiny-vae`, `controlnet`): at install time each companion is passed to the converter in that role, so the
installed package is complete and the Image, Video and Speak pages load it without picking companion files by hand. A companion with
`"intoVariantFolder": true` is instead downloaded into the variant's own folder and not passed in a role: for official releases whose
files are split over repositories while the importer expects them in one folder (SeedVR2 7B: the DiT and VAE of `SeedVR2-7B` with the
text embeddings `pos_emb.pt` / `neg_emb.pt` of `SeedVR2-3B`). Its `role` still names what the files are; hosts that do not know the
field pass them in that role.

The catalog-only role `tokenizer` (#1907, `CatalogCompanion.TokenizerRole`) is for tokenizer files a checkpoint ships without: LeRobot
pi0 policies load PaliGemma's tokenizer from `google/paligemma-3b-pt-224` at run time, so their entries take `tokenizer.json`,
`tokenizer_config.json` and `special_tokens_map.json` of that repository as a companion. It is no auxiliary source, so the companion must
be `intoVariantFolder` (or `besideVariantFolder`), and its variants list `"requires": ["tokenizer"]` (hosts before #1907 reject the role).

The catalog-only role `files` (#1930, `CatalogCompanion.FilesRole`) is for any other files the importer reads from the variant's folder
that a checkpoint's repository does not hold: MiniVLA's VQ runs decode their action codes with openvla-mini's VQ-VAE, published apart from
the runs in `Stanford-ILIAD/pretrain_vq`, so `minivla-vq-libero90` takes `pretrain_vq+mx-libero_90+…/config.json` and
`…/checkpoints/model.pt` of that repository as a second companion. Its files keep their repository-relative paths, so with
`intoVariantFolder` they land in `<run>/pretrain_vq+…/`, where `PrismaticVlaHfMapping` looks. Like `tokenizer` it is no auxiliary source
(the companion needs `intoVariantFolder` or `besideVariantFolder`), and its variants list `"requires": ["files"]` (hosts before #1930 reject
the role). Use it only for files no auxiliary role describes.

### Split files

Some releases publish one large file as consecutive byte ranges (arcinstitute/evo2_40b: `evo2_40b.pt.part0` + `.part1`, 41 GB each).
A variant or companion lists the parts as ordinary files (downloaded and checked against their sizes and checksums) plus a `join` item
per file (`into` + `parts` in byte order, #1891). After the downloads the installer (`ModelPuller`, `PlannedJoin`) appends the later
parts to the first, renames it to `into` and deletes the parts, so the converter sees the original file and the extra disk is the later
parts' size (counted in the free-space check). An interrupted join resumes: a first part with appended bytes is cut back to its own size,
and a finished `into` means the parts are not downloaded again. The memory estimate counts the parts by the joined file's name. The
variant lists `"requires": ["join"]` (also when only a companion joins), so hosts without the join never offer it (next section).

### Host features

A variant's `requires` (#1902) names catalog features a host must implement to install it (`CatalogHostFeatures`: `join`, `tokenizer` (#1907), `files` (#1930),
`spoken-language-identification` (#2882)).
A model kind new to the engine is such a feature too (#2882, `CatalogHostFeatures.KindFeatures`): hosts on an older engine (a Sharplight Server
whose engine package pin predates the kind, an older Studio) have no converter for it and would fail the install after the download, so the kind
gets a feature named like it, `UsedBy` detects it from the entry's `kind` and every variant of such an entry lists it
(`voxlingua107-ecapa`: `"requires": ["spoken-language-identification"]`, #2872). Adding a kind the engine could not convert before: add it to `KindFeatures`.
Hosts that know `requires` but not one of its features keep the variant listed and refuse to install it: Studio shows it as *Needs a
newer version of Studio* (an entry whose variants all need one carries an *Update Studio* badge), `ModelPuller` throws, and
`CatalogInstallPlan.MissingFeatures` names the features. Unknown feature names are therefore not a validation error — a catalog naming a
future feature still validates on today's hosts. Likewise a companion role this host does not know is no validation error when every
variant using the companion requires a feature this host lacks (#1907): a new role ships with a new feature name, and hosts that know
`requires` list those variants as needing a newer version instead of rejecting the catalog. Adding a field that changes what an install does means: implement it, add its name to
`CatalogHostFeatures`, let `CatalogHostFeatures.UsedBy` detect it (the validator then demands it in `requires`), and list it in the
catalog's variants. Bumping `schemaVersion` is not an option: hosts reject a whole catalog of a newer version.

Hosts older than #1902 ignore `requires` (and reject a catalog that fails their validator, e.g. one with an unused companion), so they
get their own copy: CI publishes the catalog as `catalog/v2/verified-models.json`, which Studio reads since #1902, and the output of
the tool's `legacy` command (`VerifiedCatalog.ForLegacyHosts`: without the variants that require any feature, and without companions only
those used) at the old address `catalog/verified-models.json`. An entry left without variants is documented-only there, so older hosts
do not list it. Studio builds between #1891 and #1902 (unstable channel, 2026-12-06) embed evo2-40b without `requires` and still list it.

Entries without variants are documented only (rows of compatible-models.md for models whose exact files are not known, families, tiny
checkpoints); Studio lists the installable ones (`verified` or `partial` with at least one variant; partial entries carry a badge and
their limitation).

### Variant ladders

An entry may offer several variants of the same model, from small low-bit files to the reference precision; the model feed publishes
each as its own package in one model group (docs/model-feed.md "Model groups and variants"). Per variant:

- `quality`: `reference`, `near-lossless` (8-bit, FP8), `high` (5-6 bit), `good` (4 bit), `reduced` (3 bit) or `low` (1-2 bit), relative
  to the entry's `referencePrecision`; `qualityNote` says it in one sentence.
- `level` / `verification`: the entry's `level` and `verification` describe what was compared with the reference. A variant whose own
  files were not compared (only the architecture or another variant of the model was) is marked `"level": "partial"` with a
  `verification` note saying what was and was not checked; it stays installable, Studio and the feed show it as partial. A variant
  level is never above the entry's.
- Only formats the engine imports (docs/model-support.md "Weight formats") are offered; `recommended` marks the variant offered first
  (one per entry), normally the 4-bit one when it is verified.

### Revisions

`revision` is the commit the verification ran on. For most entries it comes from the download metadata of the files that were tested
(`.cache/huggingface/download/*.metadata`, which records the commit and the LFS oid of every downloaded file); entries verified before
that record existed were pinned to the repository's `main` at the time the catalog was created (2026-11-16), one or two days after
their verification. Installs always download exactly the pinned commit, so a later change of the repository never changes what
Studio installs; updating a pin (`resolve --update`) needs a new verification.

### Install check

Installing goes through `ModelPuller.PullAsync(CatalogInstallPlan)` (Sharplight.Hub): exactly the pinned files of the variant and its companions are
downloaded (checked against the catalog's sizes and sha256), then converted to one `.slm` package with each companion in its role and
opened once before the model is registered (manifest field `catalog` = `entry/variant`). On 2026-11-17 the companion wiring was checked this
way with the real converter on the verified files: FLUX.1-schnell Q8_0 (CLIP-L, T5 Q8_0, VAE), Chroma1-HD (FLUX T5 and VAE), SD3.5 Medium
Q8_0 (CLIP-L, CLIP-G, T5, VAE from the pipeline), Z-Image-Turbo Q8_0 and Qwen-Image Q4_K_M (pipeline text encoder and VAE), Orpheus
(SNAC), OuteTTS (WavTokenizer) and F5-TTS (Vocos), plus Kokoro, whisper.cpp, Silero VAD and a GGUF without companions; on 2026-11-17 also
FLUX.2 Klein 4B Q8_0 and Qwen-Image 2.1 / 2.1 Turbo Q8_0 (pipeline text encoder and VAE), Wan 2.2 TI2V 5B Q8_0 and HunyuanVideo Q4_K_M (the
pipeline folder without its transformer weights, one download in the text-encoder and VAE roles). Every one built a complete package.
On 2026-11-26 the feed builder (`feedtool build`, the same download and conversion) built `sd-1.5-controlnet-canny` (the SD 1.5 folder
with the ControlNet in the `controlnet` role) and `stable-diffusion-1.5` / `fp16-diffusers-taesd` (TAESD in the `tiny-vae` role) from the Hub
into complete packages. The Wan 2.2 A14B and Wan 2.1 I2V / FLF2V installs use the same folder subset (Wan 2.1's) and the roles of their verification tests; their
conversion was not run through the installer (the Wan 2.1 umT5 files were not available locally). `RealCatalogInstallTests` installs whisper-tiny from the committed catalog against the real Hub
(`SHARPLIGHT_HUB_NETWORK_TESTS=1`).

### Rules (CatalogValidator, run by the tests)

- schema version 1, `updated` and verification dates are `yyyy-MM-dd`;
- entry ids unique and well formed, kinds known, at most one recommended variant, doc rows name a defined section;
- installable entries have a verification summary, providers and date;
- every variant and companion has a repository id, a 40-hex lower-case revision, a non-empty file list (unique relative paths, sizes,
  a sha256 or git oid each) and a primary path that is a listed file or a directory of one;
- formats and roles known, companion ids unique, every companion used by a variant and every variant's companions defined; a companion
  that goes into the variant's folder has no file of the same path as the variant's;
  a companion beside the variant's folder (`besideVariantFolder`: a sibling folder named like the companion's repository, for importers that
  look for a companion there, GLiNER's backbone tokenizer) is not also `intoVariantFolder` and its folder name differs from the variant's;
- a `join` has a valid `into` path that is not a listed file, at least two parts that are listed files, each part in one join only;
  the primary path may be a join's `into` but not one of its parts; a variant whose file set or companions join lists `join` in
  `requires`; `requires` is omitted or a list of distinct, non-empty names (unknown names are allowed);
- a variant `level` is verified or partial and not above the entry's; a partial variant of a verified entry has a `verification` note;
  `quality` is a known tier.
- (catalog tool `validate` only) `updated` is not older than the latest verification date: set it to the day of every change, since
  hosts replace their copy only with a catalog of a later (or the same) date. Entries verified on 2026-11-24 went into the catalog of
  2026-11-20 without a new date, and Studio builds of 2026-11-20 to 2026-11-23 kept their embedded copy without them.

## Tool

`tools/catalog/Sharplight.CatalogTool` (C#, references Sharplight.Hub):

```sh
dotnet run --project tools/catalog/Sharplight.CatalogTool -- validate        # consistency, no network
dotnet run --project tools/catalog/Sharplight.CatalogTool -- resolve         # new entries: commits, files, sizes, sha256, license, memory
dotnet run --project tools/catalog/Sharplight.CatalogTool -- resolve --refresh [--entry ID]   # again at the pinned commits
dotnet run --project tools/catalog/Sharplight.CatalogTool -- resolve --update [--entry ID]    # re-pin to main (verify first!)
dotnet run --project tools/catalog/Sharplight.CatalogTool -- docs [--check]  # regenerate the tables of docs/compatible-models.md
dotnet run --project tools/catalog/Sharplight.CatalogTool -- legacy --output FILE   # the copy for hosts older than #1902 (CI publishes it)
dotnet run --project tools/catalog/Sharplight.CatalogTool -- schema [--check]
dotnet run --project tools/catalog/Sharplight.CatalogTool -- check           # network: every pinned file still exists, same size and checksum
```

`resolve` reads `HF_TOKEN` for gated repositories and uses the Hub API only (metadata, no downloads except safetensors indexes).
Anonymous tree listings of a gated repository mask the LFS checksums (`****`), so without a token of an account that accepted the
terms such a set is reported, not pinned (#1907). `resolve` records `"gated": true` on each gated variant or companion (and on the
entry): an install without a token names exactly the repositories whose terms the user has to accept — for an open model with a gated
companion (pi0 with PaliGemma's tokenizer) that is the companion's, not the model's. Files are
chosen by the set's `include` patterns (`*` within a path segment, `**` across segments, `?`) or, without patterns, by
`ModelFileSelector` with the set's `tag` (the selection `sharplight pull` and Studio's Hub search make).

### Adding a verified model

1. Verify it (docs/bringup-brief.md) and note the repository, the exact files and the commit (the download metadata has it).
2. Add an entry with `kind`, `variants` (`repository`, `revision` if known, `include` or `tag`, `label`, `format`, `quantization`),
   `companions` if it needs them, `verification` and a `doc` row for the right section of compatible-models.md.
3. `resolve`, then `docs`, and run the catalog tests (`sl-test Sharplight.Hub.Tests -class "*VerifiedCatalogTests"`).

## Distribution

The catalog is also the source of the model feed (docs/model-feed.md): `tools/model-feed` builds one signed, preconverted package per
installable variant at its pinned revision, with license, publisher and verification taken from the entry.

Studio embeds the catalog at build time and, when online, fetches `https://download.sharplight.dev/catalog/v2/verified-models.json`
(builds before #1902: `catalog/verified-models.json`, the legacy copy of "Host features")
(at most once a day), uses it when its schema version is supported, it validates and its `updated` date is not older than the
embedded copy's (on the same date the published copy wins), and caches it in Studio's data directory; offline, or when the download is not valid, the cached or embedded copy is used.
The `catalog` job of `.github/workflows/studio.yml` validates the catalog (and that compatible-models.md matches it) on every run and,
on pushes to main, uploads it to R2 as `catalog/v2/verified-models.json` and the legacy copy as `catalog/verified-models.json` (bucket
and credentials of the `studio-release` environment, the same as the Studio packages; `STUDIO_CATALOG_KEY` / `STUDIO_LEGACY_CATALOG_KEY`
override the keys), so Studio installs pick up newly verified models without a
release. CI (`ci.yml`, step "Verified catalog") runs `validate`, `docs --check` and `schema --check`, so the catalog and the document
cannot drift apart.
