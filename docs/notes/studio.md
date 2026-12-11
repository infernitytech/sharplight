# Studio notes

Agent notes moved from CLAUDE.md (#1065). Sharplight.Studio and its tests. User-facing docs: docs/studio.md, docs/studio-published-test.md.
Issue numbers (#N) refer to the mgent board, "benchmarks §N" / "benchmarks #N" (sections keyed by issue, #1356) to docs/benchmarks.md.

- Sharplight.Studio.Tests (#762): Avalonia's headless session runs one UI action at a time, so the window tests of all collections queue on one thread:
  a full run is ~5.5 min on the Mac mini with minutes of near-0 % CPU and no output (not a hang; `-longRunning 60` shows what is running).
  `HeadlessApp.RunAsync` fails an action after 180 s of its own run time (`SHARPLIGHT_STUDIO_UI_TIMEOUT_S`) and every later UI test at once.
  `HeadlessApp.WaitForAsync` gives up quietly after 40 render passes (4-20 s): assert the condition afterwards, a wait that never comes true wastes them.

- Studio *Settings > Coding tools* (#1003, `Services/CodingTools`, docs/studio.md): edits the real `~/.claude/settings.json`, `~/.codex/config.toml`,
  `~/.config/opencode/opencode.json` key by key (Codex with `wire_api = "responses"`, served by `/v1/responses`, #1007) and resets them from `coding-tools.json` (at exit / next start). Tests must build `CodingToolsService`
  on a temporary home (`TestServices.CodingTools` does); never `ForCurrentUser` in a test. Its model dropdown (#1066) lists `ILoadedModel`s with `ModelCapabilities.Tools` and
  `ContextLength >= CodingTool.MinimumContextLength` (32,768); tests add such models with `CodingToolsTests.CodingModel`.

- Third-party credits (#1243, `Models/ThirdPartyCredits.cs`, *Settings > Data and about*): a new NuGet package Studio ships (directly or through an engine
  project) needs an entry with its package id, or `StudioCreditsTests.EveryPackageStudioShips_IsCredited` fails; native libraries (third_party/, FFmpeg,
  Slang, NVIDIA redistributables) are listed by hand, keep them in step with the THIRD-PARTY-NOTICES.md files.

- Protein / DNA page (#1827, `ViewModels/Bio`): `BioPageTests` / `BioPageViewTests` run over `Fakes/FakeBioSequenceModel` (ESM-2 vocabulary, checkable
  outputs); `BioPageRealTests` loads `~/models/hf/esm2_t6_8M_UR50D` (facebook/esm2_t6_8M_UR50D, 30 MB: config.json, model.safetensors, vocab.txt,
  tokenizer / special-token maps) on the CPU in about a second, skipped without it. The kind tests use `audio` (the generic Hub audio task) as the
  example of a kind Studio cannot run (it was `bio`, then `robotics` before their pages).
  Structure mode (#1871): `Fakes/FakeProteinStructurePredictor` (a real `ProteinStructure` over an α-helix, pLDDT cycling through the four bands,
  PAE |i − j|); the view's geometry is `Controls/StructureProjection` (pure, `StructureProjectionTests`). `BioPageRealTests.Esmfold_*` loads
  `~/models/hf/esmfold_v1` (facebook/esmfold_v1, 8.4 GB `pytorch_model.bin`; ~14 s on the CPU with one pass of 20 residues), skipped without its weights.

- Robotics page (#1806, `ViewModels/Robotics`): `RoboticsPageTests` / `RoboticsPageViewTests` run over `Fakes/FakeRobotActionPredictor` (OpenVLA-shaped:
  7-dimensional actions, OpenVLA dataset names, checkable cells); `RoboticsPageRealTests` loads `~/models/vla/tiny-openvla` (artifact
  `models/tiny-openvla-issue-29.tar.gz`, extract into `~/models/vla`) on the CPU and compares tokens and actions with its `sharplight-reference/bridge_orig.json`;
  skipped without it. `RoboticsPageViewTests` with `SHARPLIGHT_STUDIO_SCREENSHOTS` writes `studio-robotics-action.png`, the source of
  docs/images/studio/studio-robotics.png.

- Control image encoding (#1901, `ViewModels/Image/ControlEncodingDefaults.cs`, `ControlEncodingTests`): the SD3.5 Large canny default is
  recognised by name in Studio (ControlNet path, or the model's / ControlNet's library manifest: `Repository` or a `SourceFiles` path), never
  in the engine — its diffusers config equals the depth / blur ones. The parameter `controlEncoding` is reset to the default whenever the
  model + ControlNet pair changes, so a persisted or earlier choice does not leak onto another ControlNet.
- Chat document attachments (#2342, `Services/Documents`): one `IDocumentFormat` per format (extensions for the picker, `Matches(path)`,
  `Read(path)` → `ExtractedDocument`), ordered in `DocumentFormats` (first match reads; `SupportedExtensions` is the union) and registered
  by `AddStudioDocuments()` — a format registered before it wins over the built-ins. Add a format as a new provider, never a case in
  `DocumentExtractor`. The Search page's `StructuredDocumentParser` (Services/Search) is separate.
- Search page images of documents (#2171): `OfficePageConverter` (LibreOffice → PDF, cached in `studio/pages` under `StorageLayout.CacheDirectory`,
  with the per-process LibreOffice profile `libreoffice-profile-<pid>` beside the PDFs, #2343) + `DocumentPages` (render a PDF or converted document's page). `SearchRetrievalModelTests` case `...ThroughLibreOffice` skips without
  PDFium or `soffice`; it uses `Fixtures/slides.pptx` (python-pptx), because LibreOffice cannot convert `DocumentFixtures.Pptx` (no slide master
  or layouts) — such a file falls back to its text passages.

- Video page modes (#2340, `ViewModels/Video`): the page reads only `IVideoGenerator.Capabilities` / `Defaults`, never a model name — a new
  control a model lacks gets a capability in the engine (`UsesGuidance`, `FixedSampler`). `VideoPageModesTests` runs over
  `FakeVideoGenerator.FirstLastFrame()` / `References()` (the two MiniMax H3 checkpoints) and `FakeVideoDecoder` (any `.mp4` path, optional
  sound track); its view test saves `studio-video-references.png` / `studio-video-keyframes.png` with `SHARPLIGHT_STUDIO_SCREENSHOTS`.
  The MP4-with-sound assertions need the bundled FFmpeg (skipped where it is not installed). `FakeRuntime.CompanionFiles` gives
  the load panel's companion list (`DescribeCompanions`).

- Spoken-language identification (#2880): `LanguageIdentificationPageTests` run over `Fakes/FakeLanguageIdentifier` (scripted ranking, restricted to
  the request's candidates); `FakeRecognizer` puts a request's language on its segments. The Transcribe page's *Automatic* (`AutomaticLanguage`, value
  `auto`, mapped to no language in the options) exists only for `RequiresLanguage` models while `LanguageIdentifiers` (a picker of the kind) has models.
  `StudioVisionAudioRealTests.LanguageIdentification_*` loads `~/models/audio-models/lang-id-voxlingua107-ecapa` (artifact
  `models/lang-id-voxlingua107-ecapa.tar.gz`). Bind nothing to `ChoiceParameterViewModel.Value` without a null check on `Selected`: the ComboBox's
  two-way binding sets it to null while the choices are replaced.

## Experimental WebGPU provider (#2185)

*Settings > Engine > Experimental: WebGPU provider* (`AppSettings.WebGpuProvider`, read at start: `AddStudioProviders(webGpu)` in
StudioHost and SmokeCommand) registers WebGPU after Vulkan / CUDA in packages built with `StudioWebGpu` (linux-x64, linux-arm64, win-x64,
osx-arm64; the card is hidden elsewhere). WebGPU adapters have no UUID; `DeviceCatalog.PairWebGpuAdapters` pairs them with the Vulkan
(Metal) device of the same name and position. Tests: `WebGpuProviderSettingTests`. Details: docs/notes/webgpu.md "Packaging and Studio".
