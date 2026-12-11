# Sharplight Studio

`apps/Sharplight.Studio` is a desktop app (Avalonia 12) for finding, downloading, running, chatting with and serving local models.
It embeds the engine and the same hosting layer as `sharplight serve`, so everything the app loads is also reachable over the
OpenAI- and Anthropic-compatible API.

```sh
dotnet run -c Release --project apps/Sharplight.Studio
dotnet run -c Release --project apps/Sharplight.Studio -- --models-dir /data/models
```

![Chat](images/studio/studio-chat.png)

## Window

On Linux, Studio draws its own title bar in the app's colors (light and dark): the app icon, the title, and minimize, maximize and
close buttons. Dragging the title bar moves the window, double-clicking it maximizes, the edges and corners resize, and dragging to
a screen edge snaps as usual. All of this is asked of the window manager (`_NET_WM_MOVERESIZE`), so Studio uses its own title bar
only when the window manager announces that request (KWin, Mutter and most others, on X11 and for XWayland windows); otherwise the
system frames the window. *Use the system title bar* in the settings, or `SHARPLIGHT_STUDIO_TITLE_BAR=system` (or `custom`),
overrides the choice. Other platforms use the system title bar.

The icon is embedded in the app (window and taskbar icon, sidebar logo, and the Windows executable icon). The sizes in
`apps/Sharplight.Studio/Assets/Icons` are rendered from `packaging/linux/sharplight-studio.svg` by `packaging/make-studio-icons.py`.
The X11 window class is `sharplight-studio`, the `StartupWMClass` of the desktop file, so the taskbar groups the window under its
launcher.

## Navigation

The sidebar groups the pages by the modality of what they produce, each group a collapsible header (icon and label) over its
entries; where a page is ambiguous it goes with its output:

| Group | Entries (page) | Model kinds that open there |
|---|---|---|
| **Text** | Chat; Search; Classify | text generation (also vision-language chat with images); embeddings, SPLADE (sparse) and ColBERT (multi-vector) models, rerankers; text, zero-shot and token classification |
| **Images** | Generate (Image: generation and editing); Vision | image generation; classification, image embedding, detection, segmentation, depth, OCR, upscaling |
| **Video** | Generate (Video); Enhance | video generation; video enhancement (SeedVR2, also enlarges images) |
| **Audio** | Transcribe; Speak; Converse; Music & tools (Audio) | speech recognition; speech synthesis; speech to speech (Moshi); music and audio generation, source separation, audio tagging, codecs, voice activity, spoken-language identification |
| **Data** | Time series; Protein / DNA (Bio) | time series forecasting (Chronos, Chronos-Bolt, TimesFM, Moirai); protein / DNA sequence models (ESM-2); protein structure (ESMFold) |
| **Models** | Library, Discover, Downloads, Loaded, Storage (the tabs of the Models page); Tasks | |

Server, Statistics and Settings are pinned to the bottom, below the running downloads. OCR stays with Vision: the Vision page reads
an image and draws what it found on it (boxes, masks, depth, the recognized lines), so its results are pictures with annotations.

The entry of the visible page (and Models tab) is highlighted and its group's icon carries the accent; showing a page, also from
the library (*Open* on a model), a Tasks card or a link, expands its group. Which page a model opens on comes from the model's kind
alone (`NavigationViewModel.ForKind`: the kinds each page runs, from the page itself). Collapsed groups are remembered in the
settings (`CollapsedNavigationGroups`). Below 1100 pixels of window width, or when folded with the button next to the logo
(`CompactNavigation`), the sidebar is a rail of group icons: each opens a flyout with the group's entries, the app-level entries
are icons with tooltips, and a dot marks a group with a badge. The arrow keys move between headers and entries (Home and End to
the ends), Left collapses a group or moves from an entry to its header, Right expands, Enter and Space open; every header and entry
has an accessible name, and the entries their description as help text and tooltip.

## Menus (macOS)

The application name is *Sharplight Studio* everywhere macOS shows it: `Application.Name`, and `CFBundleName` and
`CFBundleDisplayName` of `packaging/macos/Info.plist`. The application menu has *About Sharplight Studio* (an About dialog with the
version, license and links), *Settings…* (Cmd+,), *Check for Updates…* (opens Settings and checks now) and the standard Services,
Hide, Hide Others, Show All and *Quit Sharplight Studio* items (never Avalonia's default *About Avalonia*: `App` registers the
application menu in `Initialize`, before Avalonia exports it, and fills it once the view model exists, #623); the menu bar has *File* (model library, Hugging Face search, downloads), *View* (every
page in the order of the navigation, Cmd+1 to Cmd+9) and *Help* (documentation, report an issue). They are built by `Platform/AppMenu` as Avalonia `NativeMenu`s.
Windows and Linux draw no native menu: the same pages and the Settings page are reached through the navigation as before, and the
About dialog through the same command.

*Settings > Data and about* credits the third-party software Studio ships or is built on (#1243): a *Third-party software* card with
each component's use, license and website, and a link to the repository's notices (versions, license texts, the FFmpeg source offer);
the About dialog's *Credits* button opens it. The list is `Models/ThirdPartyCredits.cs`; `StudioCreditsTests` fails when a NuGet
package in `sharplight-studio.deps.json` is not credited there, so a new package reference needs an entry.

## Pages

**Chat.** Conversations are stored, one per entry in the list. Answers stream as Markdown (code blocks have a copy button, tables,
lists) and reasoning is collapsible. You can regenerate an answer, edit a question (both create versions you can page through),
stop a generation, and set the system prompt, sampling, presets and thinking per conversation. Every conversation keeps its own
model. Switching it mid-conversation applies to the next answer. Conversations keep generating in the background, so two chats on
different models run at the same time. Images, recordings and documents can be attached by drag and drop, paste or the file picker:
- Images need a model with the **Vision** badge; the others refuse them with an explanation. Image conversations run on the model's
  engine like text ones: they share it with every other request of the model (chat and API), their images are encoded once
  and reused by content, and the vision
  encoder is loaded with the model and counted in its memory.
- Recordings (WAV files, or the composer's *Record* button, which records the microphone into an attachment) need a model with
  the **Audio** badge: a chat model whose audio tower the engine runs (MiniCPM-o 4.5 with openbmb's audio GGUF, model-support
  section 7 "MiniCPM-o audio chat"). The file picker offers WAV files and *Record* appears only for such a model; with any other
  model a WAV file is refused with an explanation. A recording shows as a chip with its name and length, is sent to the model as an
  audio part (`ChatPart.FromAudio`, after the message text as in MiniCPM-o's `chat`) and is stored with the conversation. The library finds the audio tower
  beside a GGUF language model the way the engine's GGUF importer does (an `audio/` folder or a `*audio*.gguf` file, the `audio`
  companion), shows the **Audio** badge before the model is loaded, lists the tower in the load panel and loads it as the model's
  `audio` auxiliary file; Discover marks variants that download one, and a standalone audio tower GGUF is judged a projector,
  not a model.
- Videos (MP4, WebM, MOV, Matroska, AVI; #1067) need a model with the **Video** badge: a video-capable vision chat model (Qwen) and a video decoder (the
  bundled FFmpeg). The file picker offers video files only for such a model; with any other model a video is refused with an explanation. A video shows as a
  chip with its name and size, is stored with the conversation and sent as a video part (`ChatPart.FromVideo`, before the message text); the engine samples it
  at 2 frames per second (`ChatVideoDecoder`) and, for models that hear audio in video, passes its audio track.
- Documents (PDF, DOCX, HTML, text and code) are extracted to text and trimmed to the context window.

*Voice and pictures.* Resident models of other kinds extend the chat; the *Voice and pictures* card of the chat settings picks which
one is used for each purpose (the choices are remembered in the settings, `Voice`, and a remembered model that is not resident yet
is chosen when it loads).
- **Dictation.** With a speech-to-text model resident, a microphone button appears in the composer. The first click records the
  microphone, the second stops, transcribes the recording with the chosen model (off the UI thread, through the model's task
  client) and appends the text to the message; you read it and send it yourself. Without a microphone the notice says why.
  Shortcut (#2579, the same as in the server's web chat): **Ctrl+Shift+Space** (⌘+Shift+Space too) anywhere in the window while the
  chat page is shown. Held (400 ms or more) it is push-to-talk: the press records, the release transcribes. A shorter tap starts a
  hands-free dictation that the next press finishes; **Escape** stops the recording without transcribing it. `ChatPage` listens on
  the window (tunnelling `KeyDown` / `KeyUp`; the release of a modifier ends the press too, and a release lost to another window
  leaves the dictation running) and `DictationShortcut` decides what a press and a release do: a held key counts once, and a
  release while the microphone still opens finishes once it is open.
- **Read aloud.** With a text-to-speech model resident, every answer has a speaker button, and *Read answers aloud* reads each
  answer by itself while it is generated: the streamed text is cut into sentences (`SpeakableSentences`, never inside a code block) and
  each one is synthesized and queued to one playback as soon as it is complete, so speech starts after the first sentence (a failed
  answer stops it). A chat model that speaks in its own voice (`ModelCapabilities.SpeechOutput`: its `ModelService.Options.SpeechOutput`,
  MiniCPM-o with the `tts/` and `token2wav-gguf/` companions beside its GGUF, #1058) speaks its answers itself, even without a text-to-speech
  model (*Read answers aloud* is then enabled too). Such a voice speaks only the answer it generates, from the answer's hidden states and with its
  own spoken prompt, so it can't read finished text sentence by sentence. Read-aloud therefore sends a `ChatVoice` with the chat request
  (`ChatInput.Voice` → `ChatRequest.Speech`, #1180) and plays the model's audio, which arrives after the text. The voice holds the model's
  lease until the audio has played or was stopped. Its voice is picked under *Chat model's own voice* (#1205): *List the voices* lists the model's
  built-in voices and the saved voices of its family (`ILoadedModel.GetOwnVoicesAsync` → `IChatSpeechOutput.GetVoicesAsync`; on request only, since it
  loads the speech models), the choice is remembered (`Voice.ChatModelVoice`) and sent as `ChatVoice.Name`; a voice the model lacks (deleted, another
  model's) speaks in its default voice. *Create voice* takes a voice from a recording (an audio file or *Record*; the speaker alone, at most 30 s;
  `ILoadedModel.CreateOwnVoiceAsync` → `IChatSpeechOutput.CreateVoiceAsync`), which the model saves to Studio's voice library (Studio loads chat
  models with `ChatModelOptions.VoiceLibrary` = the storage layout's library); a chosen saved voice can be deleted.
  When the model declines (no companions, or its speech models fail to start), the chosen text-to-speech model reads the sentences. The speaker
  button on an older answer always uses the text-to-speech model. Markdown is not spoken (code blocks, link addresses, table and list markup are dropped). The audio is
  played while it is generated (the streaming synthesis call, so the first words start before the whole answer is synthesized);
  clicking the button again, or turning the setting off, stops it. A new answer replaces one still being read. When the model
  offers voices (Kokoro voices, the Qwen3-TTS speakers), the *Voice* choice below the model picker selects one (remembered in the
  settings, `Voice.SynthesisVoice`; a model that lacks the remembered voice reads with its default one without forgetting the choice).
- **Pictures.** With an image-generation model resident, `/image a lighthouse at dusk` (or the picture button next to the
  microphone, which uses the whole message) generates one image with the model's own defaults and shows it inline as the answer,
  with model, size, seed and time under it. The PNG is stored in the conversation (as a generated-image attachment), regenerating
  the answer makes a new version with another seed, and editing the request generates again. The request and the picture are not
  sent to the language model in later turns. The Image page stays the place for sizes, steps, samplers, image-to-image and LoRAs.

**Search.** Embeddings over a local folder of documents (see *Inference pages* below): choose a folder, *Index* it once with a
resident text embedding model (the index is stored and updated incrementally), then search by meaning, keywords or both, and *Ask* a
chat model to answer from the passages with citations. Reads PDF, Word, PowerPoint, Excel, Markdown, HTML, text and source files.

**Tasks.** One card per model kind (text generation, speech to text, text to speech, speech to speech, image generation, video generation, image
classification, object detection, segmentation, depth estimation, OCR, upscaling, audio, embeddings, time series, 3D, protein / DNA,
robotics) with the number of library and resident models of that kind. The engine runs text generation (the chat page), speech to
text (Transcribe), text to speech (Speak), speech to speech (Converse), image generation (Image), the image models (classification, embedding, object detection,
depth estimation, segmentation, OCR, upscaling: Vision), time series forecasting (Time series), protein / DNA sequence models (ESM-2: *Data* → *Protein / DNA*), robot action policies (OpenVLA: *Images* → *Robotics*), 3D (image to mesh with TripoSR or Hunyuan3D, multi-view reconstruction with VGGT; *Images* →
*3D*) and embeddings today. The cards of the runnable kinds open their page; the other kinds say
*Not yet supported* and their buttons lead to the library filtered to that kind and to Discover filtered to that model type. When
the engine gains a kind, its card opens a page of its own, built from the shared pieces described under *Inference pages* below.

![Tasks](images/studio/studio-tasks-runnable.png)

**Models.**

- **Verified models.** Discover opens on the verified-model catalog ([verified-catalog.md](verified-catalog.md)) whenever it has models
  of the selected model type; the *Verified models* / *Hub search* buttons above it switch modes (the choice then sticks for the session).
  Every model in it was run from download to output and compared with a reference implementation, and installs use exactly the files and
  commit that were verified, so they are sure to download and run. The list is grouped by task (with counts) and filtered by text and
  *Fits this machine*; each model shows its verification (result, reference, date, providers), license, gated and partial badges and
  notes, and its variants (quantization and format) with the download size, the files and repository, an estimated fit on this
  machine's GPU and system memory and an *Installed* badge. The recommended variant is preselected unless it does not fit, then the first
  that fits. *Download and install* queues the variant in *Downloads* with its companions (text encoders, VAE, vocoder, vision projector,
  listed under *Installed together with*): they are downloaded in the same install and built into the same package, so the Image, Video and
  Speak pages load the model without choosing companion files. The catalog is built into Studio and replaced by a newer published copy
  (`https://download.sharplight.dev/catalog/v2/verified-models.json`, checked once a day, kept as `verified-models-v2.json` next to
  `studio.db`) when that is valid; offline the built-in or kept copy is used. `SHARPLIGHT_STUDIO_CATALOG_URL` changes the address (empty
  turns the download off). A variant that requires a catalog feature this Studio lacks (docs/verified-catalog.md "Host features") is listed with
  *Needs a newer version of Studio* and cannot be installed.

  ![Verified models](images/studio/studio-discover-verified.png)
  ![Verified image model with companions](images/studio/studio-discover-verified-companions.png)

- **Off for now (#2603).** The model feed is not offered: Discover has no *Sharplight feed* source, Settings shows no feed channel /
  address or model update check, the welcome flow (which installs feed packages) is skipped (a first start and the chat's *Get a model*
  open Discover), and nothing is read from the feed. `SHARPLIGHT_STUDIO_FEED=1` turns all of it back on (`IFeedService.Enabled`,
  `FeedOptions.EnabledByEnvironment`); the rest of this section describes the feed when it is on.
- **Sharplight feed.** The third Discover source, next to *Verified models* and *Hub search*, lists the packages of Sharplight's model
  feed ([model-feed.md](model-feed.md)): preconverted `.slm` files with signed manifests that install without conversion. Each row shows
  the name and variant, the task, the version, the size, a *Verified* badge (the package is listed in the signed index; the install
  verifies it again), a fit badge for this machine and *Installed* / *Update available*. The fit badge plans the package with the
  default load settings and one slot from the feed's memory figures (weights, KV bytes per token scaled to the default KV cache type and
  the default context, overhead) like the load panel: on the default device with the resident models and the reserve counted, or split
  over the GPUs, else with CPU offload (*Fits*, *Fits after unloading*, *CPU offload ~40 %*, *Too large*; its tooltip has the figures). The
  details of a package that is one variant of a model (the feed's model groups, built from the verified catalog's variant ladders) list
  *Variants of this model*, smallest first, with size, quality tier, *Recommended*, ratings and each variant's fit; a click shows that variant. The list is filtered by text, task and *Fits this machine*.
  The feed's informal ratings (docs/model-feed.md "Ratings"; #495) show where set, as hints only: a list badge *Quality 87.5 Speed ●●●○○* and a *Ratings (informal)* section in
  the details (quality as a plain number, no stars since the scale is open ended; speed as a 1-5 meter with its label; the note, also as tooltip with what the numbers mean).
  Nothing is shown for unrated packages, and nothing is filtered or gated on them; the optional *Sort by quality* lists the highest scores first (unrated last, feed order otherwise). The same badge is on the cards of installed feed packages in the *Library* (the ratings of the feed listing,
  which is read when the Models page opens) and the scores are on the recommended models of the welcome page (#502). A package whose requirements
  this Studio or engine does not meet, or that the publisher withdrew, is listed but cannot be installed and says why; a deprecated one
  carries the publisher's note.
  - *Download and install* resolves the package and its required dependencies (semantic versions, e.g. a voice-activity model), reads
    their manifests, verifies every signature and digest, downloads the package files with resume (the partial file is kept when you cancel
    or the connection drops; installing again continues after the chunks that verified) and checks every chunk and the whole file against
    the manifest's SHA-256. Only then is the package moved into the model store of the current storage mode (`<store>/sharplight/<id>/default`,
    next to a `manifest.json` that records the package, version and channel) and listed in the library as a ready-to-load `.slm`, with a
    *Feed x.y.z* badge. Progress, cancel and retry are shown above the list.
  - A failed signature, expired or older index, digest or hash is shown as an error and nothing is installed or listed from that feed:
    *The feed failed verification and was not used*, or *Not installed: verification failed* for a manifest or file.
  - **Updates.** After the listing is read (when the Models page opens), the library marks stored feed packages for which the channel lists
    a newer version (*Update 1.1.0*); the button downloads and verifies the new version next to the old one and replaces the package file in
    one step only when that succeeded, so a failed or cancelled update leaves the installed version untouched. A model that is resident
    keeps running its old copy until it is unloaded.
  - **Offline.** Every verified document of the last successful listing is kept (`feed-cache` next to `studio.db`, per feed and channel). When
    the feed cannot be reached the list is built from it, through the same signature and digest checks, and the page says so (an index that
    expired meanwhile is accepted only in this case); without an earlier visit the page says that nothing is cached. Installing needs
    the network. The accepted index sequence of every feed is kept in `feed-state.json`, so an older index is refused (rollback).
  - **Settings > Models > Sharplight model feed** has the channel (*Stable*, or *Unstable* for packages before they are promoted; changing it reloads the
    list) and the feed address (default `https://download.sharplight.dev/models`; another feed or a local folder works, but its signatures are
    always checked against the Sharplight root key embedded in Studio, `tools/model-feed/keys/sharplight-feed.pub.pem`).
  - All network and file work (listing, hashing, downloading, moving) runs off the UI thread; the services are `IFeedService` (`FeedService` over
    `Sharplight.ModelFeed`, registered with `AddStudioFeed()`) and the view models `FeedCatalogViewModel` and `FeedInstallViewModel`.

- **Managing many models.** The Library and the *Storage* tab keep a large collection under control. All file work (measuring, deleting, copying,
  exporting, importing) runs off the UI thread with a progress bar and a Cancel button, never follows links, stays inside the storage
  location in effect (portable, system or custom), and leaves no half-written file when cancelled. The service is `IModelMaintenance`
  (`ModelMaintenanceService`); the view models are `StorageViewModel` and the partial files of `LibraryViewModel`.
  - **Disk usage.** *Storage* shows one card per location (model store, Studio data, caches, logs) with what Studio uses there and,
    on the first card of each disk, the disk's free and total space with its fill bar (a warning below 10 % free; later cards on that disk
    say *On the same disk as …*). Studio's use covers models, precompiled artifacts stored in packages, downloads in progress, the kernel
    cache (compiled kernels, CUDA PTX and cubin, SPIR-V device stages), shader sources, media and other caches, logs, outputs and run histories.
    It also lists the biggest models. Each library card has *Size details*: weights, attachments, the precompiled artifacts per provider and
    device, unused space and the definition. The library sorts by name, size, last used, or not used for longest.
  - **Cleanup.** Delete a model, remove only its precompiled artifacts (the package is compacted, the model stays and rebuilds them when
    precompiled), clear the kernel, shader or media cache, and remove failed or partial downloads. *Select models* in the library ticks models for bulk
    delete or bulk artifact removal; its *Delete n · size* button counts only the ticked models that can be deleted now and adds *· n in use*
    for the ones that will be skipped. Every action first asks with a message that states the space it frees ("Delete 3 models? This frees
    12.4 GB."). A resident model is never deleted or rewritten (the service checks the runtime, not only the card, and a model being precompiled counts
    the same); in a bulk action such models are skipped and named. Where resident models are in the way, the question offers *Unload …*,
    which unloads them and asks again with them included. A file added from outside the
    store is only removed from the list. Partial downloads are not removed while a download or feed install is running.
  - **Updates.** *Update all (n · size)* updates every feed package that has a newer version, one after the other, with an overall progress bar
    weighted by download size and Cancel; each update is the same verified atomic swap as a single update, a failed one leaves that model as it was
    and the others continue. *Settings > Models* has an optional daily check of the feed (`CheckModelUpdates`, every
    `ModelUpdateIntervalHours`, last check `LastModelUpdateCheck`); the number of models with a newer version is a badge on the Library entry of the
    navigation (added to the running downloads) and on the Library tab.
  - **Last used.** Every load is recorded in `model-usage.json` next to `studio.db` (by model path, also loads by API clients); the card shows
    *Used 3 days ago* or *Never loaded*. Models not loaded for 90 days (counted from the day they were added when never loaded) are suggested in the
    library and on *Storage*; *Review* ticks them.
  - **Export and import.** *Export .slm* (context menu of a card) copies the package to a standalone file, with or without its precompiled
    artifacts (the lean file is stripped and compacted). *Add model ▾* → *Import .slm package…* / *Import folder…* and dropping files or folders on the library read each
    package with the package reader first (a folder is searched two levels deep); valid ones are listed with their size and, after confirming,
    copied into the model store (`imported/<name>`) and registered, broken or non-package files are reported with the reason and never added.
  - **Fragmented files (#946, macOS and Linux).** A model file written while its disk was nearly full can lie in hundreds of thousands of
    small pieces and then loads several times slower than the disk allows (docs/macos.md "Cold loads of large packages"). After every listing
    the library counts the pieces of each model's large files in the background (`IModelMaintenance.FindFragmentedAsync` over
    `ModelFileFragmentation`, ≤ 250 ms per file, cached per path while length and write time stay the same) and gives fragmented models a
    *Fragmented: loads slowly* badge and a notice with **Defragment (copy)…** (also in the card's context menu). Loading such a model shows a
    banner on every page (*Show in library* / *Dismiss*), and the package inspector shows the notice with the same action. Defragment asks
    first, then copies each fragmented file to `<file>.defrag-tmp` beside it with plain stream reads and writes into a file preallocated at
    full length (never `File.Copy`: on APFS .NET's `File.Copy` clones, and the clone keeps every piece), flushes it to the disk and renames it
    over the original (atomic; permissions kept). It needs the file's size free on the volume, refuses a resident model (its file is mapped;
    the question offers *Unload*) or one being precompiled, and leaves the original untouched when cancelled or failing. The status line says
    what changed, e.g. the #932 Llama-3.1-8B Q4_K_M file on the Mac mini: 581,235 pieces of 8 KiB → 19 pieces in 10 s (`File.Copy`: 0 ms,
    still 581,235). Files count as fragmented below 128 KiB per piece on average (#1053; see docs/macos.md for the measurements). When the
    volume is nearly full (`FileFragmentation.IsVolumeNearlyFull`), the notice says to free disk space before *Defragment (copy)*, since a copy
    made then ends up in small pieces again. Tests: `FragmentationTests` (fake measurement through `IFragmentationProbe`).

![Discover](images/studio/studio-discover.png)

- **Filters.** The filter bar above the results picks the model type, format, quantization, size, license, gating and sort order.
  Every choice is saved in the settings (`Discover` in the settings file) and *Reset filters* clears them.
  - *Model type* maps the Hub's pipeline tags and library names to the groups below. A group with several tags is searched once
    per tag and the answers are merged, so a type is never half of its tags.
  - *Format*: GGUF, safetensors, Diffusers, ONNX, whisper.cpp (`ggml-*.bin`), `.slm` (the Hub's `gguf`, `safetensors`,
    `diffusers`, `onnx`, `ggml` and `slm` tags) or PyTorch checkpoints (`.pth`, `.pt`, `.ckpt`, `pytorch_model*.bin`; the Hub has no
    tag for them, so the results are filtered by their files). A repository whose weights are only in a format Sharplight does not
    read says which (*NeMo archives (.nemo): not supported*, CTranslate2, Core ML, OpenVINO, TensorFlow / Keras, TFLite, Flax,
    PaddlePaddle, pickled `.pkl`) instead of *No model files*; one that is in the verified catalog points to its one-click install.
  - *Quantization* (`Q2` to `Q8`, `IQ`, `F16`, `BF16`, `FP8`, `MXFP4`, `NVFP4`) matches the start of a name segment of the
    repository's quantization labels (`Q4` matches `Q4_K_M` and `q4f16`, not `IQ4_XS`) or a checkpoint's quantization method.
  - *Size* (under 1B, 1B to 4B, 4B to 14B, 14B to 40B, over 40B parameters) and *Fits this machine* use the parameter count the
    Hub reports. *Fits* compares the smallest likely download (about 0.55 bytes per parameter for GGUF and ONNX, 2 for a bf16
    checkpoint, 1 for FP8) with the larger of all GPUs together and the system memory. It is approximate, and repositories
    without a parameter count always pass.
  - *License* (the Hub's license tag), *Access* (gated and open / open only / gated only) and *Sort* (most downloaded, trending, most
    liked, recently updated, newest).
  - The Hub applies model type, format, license and sort; the others filter the results locally, so changing them does not ask the
    Hub again and the page says how many models the filters hide. With no search text and a filter set, or another sort order chosen,
    the Hub's listing in that order is shown.

  | Model type | Hub pipeline tags | Library names |
  |---|---|---|
  | Text generation | `text-generation`, `text2text-generation`, `fill-mask`, `summarization`, `translation`, `conversational` | |
  | Vision-language | `image-text-to-text`, `visual-question-answering`, `video-text-to-text`, `any-to-any` | |
  | Speech to text | `automatic-speech-recognition` | `whisper.cpp`, `faster-whisper` |
  | Text to speech | `text-to-speech`, `text-to-audio` | |
  | Image generation | `text-to-image`, `image-to-image`, `unconditional-image-generation` | `diffusers` |
  | Video generation | `text-to-video`, `image-to-video`, `video-to-video` | |
  | Image classification | `image-classification`, `video-classification`, `zero-shot-image-classification` | |
  | Object detection | `object-detection`, `zero-shot-object-detection` | |
  | Segmentation | `image-segmentation`, `mask-generation`, `keypoint-detection` | |
  | Depth estimation | `depth-estimation` | |
  | OCR | `image-to-text`, `document-question-answering`, `visual-document-retrieval`; vision-language models named like OCR models | |
  | Upscaling | `image-to-image` repositories named like upscalers (`upscale`, `esrgan`, `super-resolution`, `swinir`, `supir`) | |
  | Audio | `audio-classification`, `audio-to-audio`, `voice-activity-detection`, `zero-shot-audio-classification` | |
  | Embeddings and retrieval | `feature-extraction`, `sentence-similarity`, `text-ranking`, `image-feature-extraction` | `sentence-transformers` |
  | Time series | `time-series-forecasting` | `timesfm`, `chronos` |
  | 3D | `text-to-3d`, `image-to-3d` | |
  | Protein / DNA (`bio-sequence`) | embedding repositories named like protein, molecule and genomics models | `biopython` |
  | Robotics | `robotics` | `lerobot` |
  | Other | every other tag (tabular, reinforcement learning, classic NLP) and repositories without a tag | |

  The mapping is `ModelTasks` in `Sharplight.Hub`; the Studio side (`ModelKindCatalog`) maps a task to the kind of a model
  description and says whether the engine runs it.

  ![Discover filters, multi-component repository](images/studio/studio-discover-multi-component.png)

- **Per-type highlights.** Choosing a model type shows that type's *Trending*, *New* and *Most downloaded* models (every format, one
  listing per section, cached for six hours per type in `discover-highlights-<type>.json`). The default highlights (no type chosen)
  stay the supported language models. A type's highlights include models Sharplight cannot run, marked *Not yet supported: &lt;kind&gt;*;
  *Supported only* hides them and the page then says why it is empty.

  ![Speech models](images/studio/studio-discover-task-highlights.png)

- **Multi-component repositories** are one model and download as one. A Diffusers repository (`model_index.json` and one folder per
  component: `unet`, `transformer`, `vae`, `text_encoder`, ...; Stable Diffusion 1.x / 2.x / XL, FLUX.1, Wan 2.1 T2V and Wan 2.2 TI2V)
  shows its components with their weight sizes. The download plans the file set: `model_index.json`, every used component's
  configuration, tokenizer and scheduler files and one weight variant per component (safetensors only; the `.bin`, `.ckpt`, ONNX
  and Flax copies, EMA duplicates, the safety checker's weights and folders `model_index.json` does not list are left out). When the
  repository has half-precision files the details offer *fp16* (the default, the smaller) and *full* precision with their planned
  download sizes. The files go through the normal resumable download into one model folder and are converted to one `.slm`
  package of the model's task kind (image or video generation), which the Image and Video pages load. A whisper.cpp repository lists
  its `ggml-*.bin` files by quantization and downloads the one you pick (default a small quantized base model); `.slm`
  repositories list their packages. Pipelines the engine cannot load (the importer judges them from `model_index.json`'s
  pipeline class and components, e.g. Stable Diffusion 3, image-conditioned Wan, repositories with only `.bin` weights) say why in
  the details and offer no download; the language-model fit estimate does not apply to them.
- **Gated repositories.** A gated result carries a *Gated* badge and its details say what to do: accept the terms on Hugging Face
  and add an access token in the settings (or that the token is used). The token (the *Hugging Face token* setting, else
  `HF_TOKEN`) is optional and is sent to huggingface.co only, never to the hosts a download is redirected to. Studio has no
  operating-system keyring abstraction yet, so the setting is kept in the settings file as plain text; the settings page says so.
- Before anything is searched, *Discover* shows highlighted models in three sections: *Trending*, *New* (created in the last few
  months) and *Most downloaded*. They come from the Hub's listings (trending, likes and downloads, GGUF and safetensors,
  text-generation and image-text-to-text) and keep only repositories whose badge is *Supported*. The answer is kept for six hours in
  `discover-highlights.json` next to `studio.db`, so opening Discover again or restarting does not ask the Hub again, and an older answer
  is shown while the Hub cannot be reached.

  ![Discover highlights](images/studio/studio-discover-highlights.png)
  ![Discover highlights, light theme](images/studio/studio-discover-highlights-light.png)

- *Supported only* hides repositories and quantizations whose compatibility badge is not *Supported*, and says how many it hid.
  The choice is kept in the settings.

  ![Supported only](images/studio/studio-discover-supported-only.png)
  ![Supported only, light theme](images/studio/studio-discover-supported-only-light.png)

- *Discover* searches Hugging Face (format filter, gated models hidden on request) and lists a repository's quantizations with
  their sizes. Each quantization gets an approximate fit badge for this machine (*Fits*, *Fits on 2 GPUs*, *Fits after unloading*,
  *CPU offload ~40 %*, *Too large*), and the selected one's verdict is explained above the download button (it never blocks the
  download). The estimate takes the download size as weights and sizes the KV cache for the default load settings from the
  model's dimensions: the start of a GGUF file (a range request) or the checkpoint's `config.json`. Without them it assumes a
  generous share of the weights.
  A GGUF variant whose header and tensor table (of every shard) were fetched, i.e. the recommended one and any variant selected
  afterwards, is then sized by the engine itself from those bytes (`IModelRuntime.EstimateHeaderFootprintAsync`: `GgufImporter.OpenHeader`
  + `TaskModel.Load` / `LlmModel`, off the UI thread, ~0.2 s and ~50 MB for Gemma 4 12B, one at a time), exactly as the downloaded file would be (#666);
  its badge is then not marked approximate and a vision projector counts as weights by its file size. Other variants, and models the
  engine cannot size from the header, keep the estimate above.
- Discover also says whether a model is likely to import and run, from the same metadata reads (nothing extra is downloaded). The
  verdicts are *Supported*, *Partially supported*, *Unsupported architecture &lt;name&gt;*, *Unsupported weight format &lt;type&gt;*,
  *Projector* (an mmproj file, loaded with its language model), *Checked at import* (ONNX) and *Unknown* (the metadata could not be
  read). Each search result gets a badge from what the Hub's search reports (the GGUF architecture, or a checkpoint's `model_type`
  and quantization method), and results that are likely not to import are listed after the others. Each quantization gets a badge
  too, with the reason in its tooltip, and the selected one's verdict is in the box above the download button. Downloading always
  stays possible.

  ![Discover with an unsupported architecture](images/studio/studio-discover-unsupported.png)

  The checks come from the importers, not from lists in Studio (`ModelImporterCatalog.Inspect`, #1089):
  - GGUF: `general.architecture` against the registered mappings (the GGUF importer's `Inspect`). Partial support is what a mapping declares (none
    does at the moment). When the recommended quantization is opened, or another one is selected, its whole tensor table is read too (of every shard of a split GGUF): a prefix of up to
    64 MiB per file, fetched in steps. Every ggml type id must be known and have CPU kernels
    (the CPU provider's `IExecutionProvider.SupportsWeightType`). Every provider falls back to the CPU, so a type without CPU kernels, such as `Q8_K`,
    cannot load. The header then goes through the importer's own mapping steps: the mapping's feature and
    hyper-parameter checks (`IGgufArchitectureMapping.Validate`, which the importer runs too) and the canonical name of every tensor.
    A tensor the mapping does not know gives *Unsupported variant of &lt;architecture&gt;*. When part of a tensor table lies beyond
    what was read, the verdict is *Unknown*, never *Supported*.
  - Hugging Face checkpoints: the `model_type` against the mappings (the Hugging Face importer's `Inspect`), and the quantization in `config.json` (and
    ModelOpt's `hf_quant_config.json`). FP8 (block scales, compressed-tensors with 8-bit float weights, ModelOpt FP8) and MXFP4 for
    gpt-oss are read. GPTQ, AWQ, bitsandbytes, MLX, integer or 4-bit compressed-tensors, ModelOpt NVFP4 and similar packed formats
    are not, and the importer now rejects them with that reason. A method that is not known gives *Unknown*.
  - ONNX: the opset imports (domain and version) are read by skipping the graph by its length (`OnnxOpsetScanner`), usually in one
    or two range requests. Operators are checked when the model is imported.
- *Library* lists the model store (resolved like the command-line tools: `--models-dir`, `SHARPLIGHT_MODELS`, the setting,
  then the `models` folder of the storage location) and any added `.gguf`, `.slm` or `.onnx` files, for every kind of model in one list.
  Every entry carries a kind badge (an icon and the kind's name). The kind is the one the `.slm` model description names (a package
  without a description is a text-generation model; an embedding package is shown as *Embeddings*). Files that have no description
  are guessed from the file (GGUF files and checkpoint folders are language models, except GGUF files of the `whisper` architecture
  and whisper.cpp ggml files, whatever their extension, which recognize speech, and the image models listed under *Image*) and the
  badge's tooltip says so; a download
  that is not converted yet shows the kind inferred from the Hub's pipeline tag. The kind filter above the list (shown once the
  library holds more than one kind) lists the kinds present with their counts. A kind the engine cannot run yet is badged *Not yet
  supported* and its *Load* button is disabled. Loading, unloading and residency are the same mechanism for every kind.
  *Precompile* (per `.slm` model, also in the context menu) compiles the model for every execution provider and device available
  on this machine through the providers' two-stage contract (portable code such as SPIR-V, then the driver's device code; identical
  GPUs on the same driver share one set; the CPU has nothing to precompile and says so) with the default load settings, and writes
  the result into the package in place (crash-safe append; a failure or cancellation leaves the file unchanged). It is disabled,
  with the reason in its tooltip, while the model is resident (the package is in use), and a model being precompiled cannot be
  loaded meanwhile (also not on demand by API clients). The card shows progress per provider and device (kernel counts for the
  portable stage) and then a summary with sizes, sharing and skipped providers; the entry's size and *Precompiled* badge, and an
  open inspector of the package, are read again afterwards; *Show artifacts* on the result opens the inspector's *Artifacts* tab.
  *Precompile for other devices…* (context menu) opens a side panel for GPUs that are not in this machine (#251): known device
  models the providers can describe (the CUDA models of `CudaKnownGpus`, e.g. `cuda:rtx-4090`, and the Apple GPU families of the
  Metal provider, e.g. `metal:apple7`, #252, and the Android GPU classes of the Vulkan provider, e.g. `vulkan:android-mali`, #710: phones
  have no kernel compiler, so a package used there by the Vulkan provider must hold these kernels, docs/android.md "Vulkan kernels on the
  device", #798) with the target machine's driver
  version (empty = the oldest the provider supports) and its optional components (cuBLASLt, which puts `library_gemm` into the
  profiles of the models that can have it), and device profile JSON files exported on other machines (`sharplight-convert profile`;
  Vulkan GPUs need one, their code depends on the driver; files no provider of this Studio compiles for are refused when added).
  Optionally the devices of this machine are compiled in the same run. For the absent devices the portable stage runs
  (`PackageTools.PrecompileAsync` with `PrecompileTarget.Profile` targets), for CUDA also the per-architecture cubins (`cubin-arch`, #250); their
  rows on the card are named `<device> (not present)` and, for the other providers, say that the device code needs the device, and the stored sets show in the inspector's *Artifacts* tab with what they were built
  for (code target, subgroup size, shared memory, features). *Load* opens the load options:

  - device;
  - context length;
  - concurrent requests (sessions);
  - prompt batch;
  - KV cache type: *Auto (model's default)* (default since #1056; the engine gets no type, so checkpoints that declare an FP8 KV cache build
    `f8e4m3_b32` and others f16, docs/kv-cache.md 2.4), F16, Q8_0, FP8, Q4_0 or F32. Estimates and fit suggestions size Auto with the
    type the model gets (`IModelRuntime.ResolveKvCacheTypeAsync`; download badges with f16), and the loaded model's line shows the type it built;
  - CPU offload, *Split experts from their layers* (`TaskLoadOptions.Experts.SplitFromLayers`), and with *Read experts from disk* the
    expert reads in flight (0 = automatic), the layers read ahead (0-2), the *Expert reader*, the *Expert cache policy* and the system
    memory kept free beside the cache (0 = 4 GiB) (`TaskLoadOptions.Experts.*`, #497, #1081);
  - **Matrix precision**: *Strict* (default), *Fast* (TF32-class), *Full* or *Reduced* (plain f16 products; the former *Reduced precision*
    switch, #1081) (`TaskLoadOptions.MatrixPrecision`; the
    `SHARPLIGHT_MATRIX_PRECISION` toggle still overrides it);
  - **Package graphs** (only for `.slm` packages, #688): *Automatic* (default), *Stored* or *Rebuild*
    (`TaskLoadOptions.Adapter.PackageGraphs`, docs/model-format.md "Rebuilding packages"); other files send the default.
  - **Audio features** (only for speech recognition models, #819): *Automatic* (default; the GPU on CUDA devices, the CPU elsewhere),
    *CPU* or *Model's device* (`TaskLoadOptions.AudioFeatureExtraction`); other kinds send the default.
  - **Warm up at load** (only for speech recognition models): on by default; compiles the recognizer and runs a second of silence through it
    while loading, so the first transcription is as fast as later ones (`TaskLoadOptions.WarmUp`); other kinds send the default.
  - **Own voice** (only for language models, #1187): on by default; a model whose own speech models lie beside it (MiniCPM-o 4.5's
    `tts/` and `token2wav-gguf/`) speaks its answers with them, loaded on the first spoken answer and counted in its memory
    (`ChatModelOptions.OwnVoice`); off leaves them unloaded.
  - **Image tokens** and **Default image tokens** (language models that take images, #2383): the compiled per-image token bound
    (`LlmLoadOptions.ImageTokens`; 0 = the model's own pixel budget, at most 1,024) and the budget of chat images whose detail is auto
    (`ModelServiceOptions.DefaultImageTokens`; 0 = the compiled bound); `detail: low` keeps its own 256.
  - **Longest input (tokens)** (only for text embedders and rerankers, #2723): the most tokens one input may have, special tokens included
    (`TaskLoadOptions.MaxSequenceLength`, #2707; 0 = the model's own maximum, e.g. 32,768 for Qwen3-Embedding). It may exceed the batch
    tokens: the packed graph is then compiled for that many rows (Qwen3-Embedding-0.6B: ~2.2 GB of activations at 32,768 rows vs ~0.8 GB
    at 8,192), so a lower value saves memory; longer inputs are truncated (by default). Other kinds send the default.

  Below the options, a memory estimate follows every change: the engine's footprint (weights, KV cache, activations) computed
  from the model's graph for these settings (`LlmModel.EstimateFootprint`, as the load sizes itself: with one slot the single-sequence
  session with its window-sized caches, with the chosen KV cache type), against each device's free and total memory and the residency
  reserve. The heading says whether the model *Fits on the GPU* (or *in system memory*, *on 2 GPUs*), fits after unloading other models
  (naming them, and whether they unload by themselves), *Fits with CPU offload* (with the share that would run on the CPU, against
  system memory; *Needs CPU offload* while offload is off), or *Does not fit*. For a mixture-of-experts model whose offload moves only
  routed experts (what goes to the CPU is no more than the experts' weights, which the engine offloads first) it says *CPU expert
  offload*: attention and the shared layers stay on the GPU. With *Read experts from disk* on (offered as a suggestion for a mixture-of-experts model that fits
  neither GPU nor system memory), a model whose offloaded part is larger than system memory is *Runs with experts from disk (slow)*: the
  panel says how many GB of experts stay on disk and gives a rough decode speed, the drive's read speed (3 GB/s assumed, the engine
  measures it only once loaded) over the bytes a token reads from disk (experts per token / experts of the part on disk, every read a
  cache miss, so a lower bound). The longest context *with CPU offload* is sized without experts on disk.

  Under *Context and KV cache* the panel shows how far the load could go, each row applied with a click: the longest context that fits on
  the device (*Up to 131,072 tokens on &lt;GPU&gt;*), the longest that fits with CPU offload when that is longer, and, when the model fits,
  what the other KV cache type changes (*Q8_0 KV cache · needs about 19.4 GB (1.7 GB less)*; the row is left out for models whose cache
  rows stay F16). When the configured context is already the longest, a line says so (*32,768 tokens is the longest context that fits on
  the GPU.*, or *The model's full context fits*). The contexts tried are the powers of two from 2,048 up to the context the model was
  trained for (128K when unknown) plus the configured one; a binary search needs a few estimates of the already-read model. Suggestions
  when it does not fit (turning on offload, smaller KV cache, one slot, splitting over all GPUs, a smaller quantization in the library)
  apply with a click. With several GPUs the device list also offers *All GPUs (split)*, which splits the layers in proportion to their
  free memory.

  Models load with one parallel slot by default (a single session; raise *Concurrent requests* for concurrent API clients, each with its
  own cache). Example, Gemma 4 31B Q4_K_M with one slot: weights and state 20.7 GiB at 32K and 28.2 GiB at 128K (23.0 GiB
  with a q8_0 cache); the estimate adds the session's activation bound for the 512-row prompt batch, which counts one logits row (a session
  reads only a pass's last row) — 1.1 GiB, where the bound with 512 logits rows of the 262K vocabulary was 3.1 GiB — so the panel shows
  21.8 GiB at 32K and 29.3 GiB at 128K (24.1 GiB with q8_0): on a 32 GB card 128K fits with either cache type, tightly with f16.
  Measured on CUDA (RTX PRO 4500, #187, `SizingRealModelTests` with `SHARPLIGHT_STUDIO_GPU_SIZING=1 SHARPLIGHT_TEST_PROVIDER=cuda`): the
  loaded model holds 21.0 / 28.5 / 23.3 GiB, below the estimate by 0.8 GiB each; the device's used memory (CUDA context included) is
  21.9 / 29.4 / 24.2 GiB. On Vulkan (RTX PRO 6000, #441, `SHARPLIGHT_STUDIO_GPU_SIZING=1 SHARPLIGHT_TEST_PROVIDER=vulkan`, with
  `SHARPLIGHT_VK_DEVICES` naming the discrete GPU when an integrated one is listed first): 21.1 / 28.6 / 23.3 GiB, 0.7 GiB below the
  estimate each; the process's device heap usage (`VK_EXT_memory_budget`) is 21.5 / 29.0 / 23.8 GiB, and nvidia-smi counts
  21.8 / 29.3 / 24.1 GiB for the process (driver context included; 0.01 and 0.06 GiB above the estimate at 128K f16 and q8_0). (The earlier 23.8 / 31.6 / 26.2 GiB were estimated with the 512-row bound.)

  **Memory figures.** Every fit estimate (load panel, Discover's verified list, Hub search and feed) reads the devices' live figures
  through one shared watch (`DeviceMemoryWatch`): free memory with other applications' use taken off, the memory Studio could hold once
  its own models are unloaded, system memory within the container's cgroup limit, unified memory of integrated GPUs, as the providers
  report them. The figures are read again when the load panel or Discover opens, after models load or unload (at most once a second), and
  every 5 seconds while one of them is visible; a change of more than 64 MiB re-plans the open panel and re-rates the Discover badges.

  ![Load options with the memory estimate](images/studio/studio-load-fit-offload.png)

  Loading shows its stages (reading, building graphs, placement, kernel compilation with cached counts, weight upload) and can be
  cancelled. *Convert…* turns a GGUF, safetensors checkpoint or ONNX model into a `.slm` package.

  When a download's conversion or a load fails because of the model, the error starts with the reason: *Unsupported architecture
  &lt;name&gt;* or *Unsupported weight format &lt;type&gt;*. The reason comes from the importer's error
  (`UnsupportedArchitectureException`, `UnsupportedWeightFormatException`). Otherwise Studio reads the file itself: a GGUF header and
  tensor table, a checkpoint's `config.json`, or a package's stored weight types.

  *Inspect* (on a `.slm` card or in its context menu) opens the **package inspector**. *Inspect package…* in the library toolbar opens a package from
  anywhere without adding it. The toolbar's *Add model ▾* menu holds the ways to add one: *Add model file…* (listed where it is),
  *Import .slm package…* / *Import folder…* (copied into the store) and *Convert a model…*. The inspector reads only the section table, the definition and the weight and artifact indexes, never weight data,
  so a 30 GB package opens in a fraction of a second. It shows everything in the file:
  - *Overview*: the model (architecture, parameters, graphs, nodes, context length), the package file (format version, sizes by
    section kind, reclaimable bytes), the source and conversion (repository, variant, revision, source format and files), the
    tokenizer (model, vocabulary, merges, special tokens), the chat template and the states.
  - *Graphs*: one tab per graph with its inputs, outputs and op histogram, and three views of it. The **graph** view is a layered
    dataflow drawing that pans, zooms and finds nodes, colored by op category; selecting a node shows its attributes, its inputs
    (type, shape, producer or weight), its outputs and its consumers. The **IR** view is the `--dump-graph` text with search,
    go-to-producer and consumers. The **nodes** view is a filterable table (`op:` filters by op). All three share the selection.
  - *Weights*: name, type, shape, bits per element and size, sortable and filterable, with totals per type.
  - *Artifacts*: the precompilation stages per provider (portable code per device profile, device code per device and driver),
    and every precompiled set with what it was built for (code target, features, limits, device name and identity, driver, kernel
    ABI), its entries (key, content hash, size) and where its section sits in the file. *Check on this machine* (#686) opens each
    device of this machine that keeps precompiled code (the GPU providers) for a moment and compares the stored sets with it
    (`ArtifactCompatibility.Check`, nothing compiled): per device how many sets it uses and whether a load would compile kernels or
    device code (each target's outlook in the row's tooltip), per set *Used by …*, *Stale on …* (a warning badge; the selected set
    lists every device with the differing descriptor keys: driver or OS build, kernel ABI, compiler) or *Not used on this machine*.
    *Prune N stale sets* removes the sets that are stale on a checked device and used by none (`ArtifactCompatibility.StaleModelSets`
    + `ModelPackage.RemoveArtifactSets`; sets for other GPUs are kept) and, with *Compact afterwards* (on by default), rewrites the
    file without them; it is refused while the model is resident or being precompiled. The inspector then reads the package again
    and checks it once more. Precompile again to replace what was pruned.
  - *Metadata*: the definition's properties and metadata, filterable, with the full value of the selected entry.
  - *Sections*: the whole file in offset order (header, every section, the section table and unused gaps). Sections of a kind
    this version does not know are listed raw with their size and offset; the other sections still open. Studio reads the header and
    section table itself (`Services/Inspection/PackageLayout.cs`, format in docs/model-format.md); the engine's `PackageInfo` has no
    file offsets (#1131).

  Lists and the graph drawing are virtualized, so a graph with 100,000 nodes stays responsive.

  ![Package inspector](images/studio/studio-inspector.png)
- *Resident* shows the loaded models: state (loading / ready / busy / sleeping / failed), device, memory, last use, and load progress.
  It also shows memory per device against its budget. *Unload* drains running requests for a few seconds and then frees the model.

  ![Resident models](images/studio/studio-resident.png)
- *Downloads* run in parallel and show bytes, speed, ETA, the current file and overall progress. Conversion and kernel
  precompilation follow as separate stages. Downloads can be paused, resumed and cancelled. The queue is saved, so after a
  restart interrupted downloads resume where they stopped and paused ones stay paused. The sidebar shows running downloads on
  every page.

**Server.** Starts the embedded API on the chosen host and port, with an optional API key, CORS origins and the OpenAI and
Anthropic endpoints switched on or off separately.
- Requests route by their `model` field to any resident model, and `/v1/models` lists them. Loads and unloads apply at once,
  without a restart. Every resident kind that the engine's serving layer has an endpoint for is reachable, not only chat:

  | Model kind | Endpoint |
  |---|---|
  | Text generation | `/v1/chat/completions`, `/v1/responses`, `/v1/completions` (OpenAI), `/v1/messages`, `/v1/messages/count_tokens` (Anthropic) |
  | Speech to text | `POST /v1/audio/transcriptions`, `POST /v1/audio/translations` (multipart WAV upload, `json`, `text`, `srt`, `vtt` or `verbose_json`; `stream=true` for events); live over a WebSocket: `GET /v1/audio/transcriptions` and OpenAI's Realtime transcription `GET /v1/realtime?intent=transcription&model=<name>` (docs/api-overview.md) |
  | Text to speech | `POST /v1/audio/speech` (`{"model", "input", "voice", "speed", "instructions", "response_format"}`; `instructions` describes the voice or the style for models that take one (VoxCPM2, OmniVoice, CosyVoice 3); `wav`, or `pcm` streamed while it is generated) |
  | Speech to speech | `/v1/audio/conversation` (Moshi: `POST` a WAV, the reply as JSON with text, words and base64 WAV or as `wav`; `GET` with a WebSocket for a live conversation, see docs/api-overview.md) |
  | Image generation | `POST /v1/images/generations` (`prompt`, `n`, `size`, `steps`, `guidance_scale`, `seed`, `sampler`; base64 PNG) |
  | Embeddings | `POST /v1/embeddings` |
  | Reranking | `POST /v1/rerank` (also `/v2/rerank`, `/rerank`) for a reranking model on the host; Studio cannot load one yet |

  The *Endpoints* list names, under every endpoint, the served models that answer on it (and a note when none is resident), and
  every model in *Served models* shows its own endpoints; the other kinds (vision, video, audio) are marked as not served over HTTP.
  A model of another kind than the endpoint's is refused with its name, an unknown or switched-off one is a 404.
- Turning a model off hides it from the API immediately.
- Requests that send no sampling fields (Claude Code, Codex CLI, OpenCode) get the model's recommended sampling (`generation_config.json`,
  GGUF `general.sampling.*`), else llama.cpp's defaults (temperature 0.8, top-k 40, top-p 0.95, min-p 0.05), never the whole
  vocabulary (#1407, docs/hosting.md "Sampling of requests that give none"). The chat page's own sampling settings do not apply to the API.
- With *Load library models on demand*, a request for a library model that is not resident loads it first. Idle models are
  unloaded after the configured time, and the least recently used one is evicted when memory runs out (pinned models excepted).
- The page shows a ready-to-paste `curl` request and a log of the requests.

![Server](images/studio/studio-server.png)

**Statistics.** Every chat and API request is recorded per model in a local SQLite database:
- tokens;
- prefill and decode speed;
- time to first token (median and p95);
- speculative-decoding acceptance (recorded for Sharplight Server engines; the open engine never speculates).

The dashboard filters by time range and model and charts the speeds, latency and token volumes. It also has a per-model table
and the recent requests. A live strip shows decode throughput, CPU, engine activity and device memory.

![Statistics](images/studio/studio-stats.png)

**Settings.** The page is split into tabs, the last one used is remembered, and *Check for Updates…* and the "Storage settings"
button open *Updates* and *Storage*:
*General* (appearance, audio devices, new-chat defaults), *Storage*, *Models* (model store, Hugging Face token, download and
compilation-cache options), *Engine* (load defaults, residency, device features), *Coding tools*, *Updates* and *Data and about*.
- Theme (dark, light, system) and accent palette.
- Storage: where Studio and the engine keep everything they write (settings, history and outputs, models, compiled kernels,
  caches, logs). **Portable** (a `data` folder next to the AppImage, the install folder or the app bundle), **System folders**
  (XDG folders on Linux, AppData on Windows, `~/Library` on macOS) or a **Custom folder** picked with a folder dialog. The card shows
  the location in use and why (with a notice when a portable or custom folder could not be used), and the folder of every kind of
  file now and with the selected location (read-only). To change it, choose *Move*, *Copy* or *Start fresh*, optionally *Keep the
  models where they are*, then *Change location*. The files are copied and verified with progress and can be cancelled; the new
  location is recorded and used after *Restart now*, and moved originals are deleted at that start. `SHARPLIGHT_HOME` locks the
  location. See [storage.md](storage.md).
- Model store: **with the other data** (the `models` folder of the storage location, the default), the **system folder**
  (`~/.local/share/sharplight/models` on Linux, shared with the command-line tools of the user), or a **custom folder** picked with
  a folder dialog. The page shows the store in use and why (for example "Default: portable storage"), and *Open folder* opens
  it. `--models-dir` and `SHARPLIGHT_MODELS` take precedence.
- Hugging Face token (falls back to `HF_TOKEN`).
- Precompile after download (for every GPU and execution provider on this machine, as the library's *Precompile* does), and
  whether to keep the source files.
- Compilation cache: keep compiled kernels and the driver pipeline cache in the artifact store of the storage location, so models that are not
  precompiled (GGUF, Hugging Face, ONNX) load fast from the second time on. It holds the same artifact sets as a precompiled `.slm`
  and is consulted after the package's own sets. On by default; off reads and writes no store files. See
  [model-format.md](model-format.md#the-per-user-artifact-store).
- Load defaults.
- Residency:
  - memory kept free per device (*Automatic*, the default: each device's own reserve, 512 MiB on unified-memory Macs, else 1 GiB; #1334);
  - maximum resident models;
  - idle unload time;
  - pinning of manual loads;
  - on-demand loading.
- New-chat defaults.
- *Use the system title bar* (see [Window](#window)).
- **Compute devices** (on a machine with a GPU): one row per physical GPU with its memory and a provider picker (*Automatic*, *Vulkan* or *CUDA*;
  enabled on an NVIDIA GPU that Vulkan and CUDA both drive). The closed picker also names the provider in use where it differs from the
  choice: "Automatic (Vulkan)", "CUDA (not available, using Vulkan)" (#731). See [CUDA and the provider per GPU](#cuda-and-the-provider-per-gpu).
- The engine's device features, each of which can be switched off to fall back to a portable path.
- **Experimental: WebGPU provider** (#2185; packages for linux-x64, linux-arm64, win-x64 and osx-arm64, which carry wgpu-native, ~7-10 MB):
  registers the WebGPU provider after Vulkan and CUDA (`WebGpuProvider` in the settings file, off by default; from the next start). Each GPU
  then gets a *WebGPU* entry beside its Vulkan one (marked "(WebGPU)" in the device lists) and *WebGPU* in its provider picker; *Automatic*
  stays on Vulkan. WebGPU runs the same kernels at roughly half of Vulkan's speed (docs/benchmarks/2132.md) and is meant for testing.
- **CPU threads**: threads of the engine's CPU kernels (`CpuThreads` in the settings file, `DeviceOptions.Threads` of the CPU device; 0 = one
  per logical processor), applied when the CPU device opens, so from the next start.
- **Engine toggles (advanced)**: name / value rows of engine feature toggles (`FeatureToggles` in the settings file; the `SHARPLIGHT_*` switches,
  prefix optional), set when Studio starts, before any device opens; they win over environment variables. An entry that is not a valid name is
  not saved, or logged and skipped at startup.
- **Default precision**: the matrix precision new loads start from (*Strict* default; *Reduced* opts in to faster f16 kernel paths where
  the default keeps near-f32 accuracy, outputs may differ slightly). Settings files with the old `AllowReducedPrecision` are read as
  *Reduced* (#1081).

- **Coding tools** (#1003): points command-line coding agents at a model in Studio, for first steps with local models without
  editing their settings by hand. Pick the model from the dropdown (#1066): it offers only resident (loaded or
  sleeping) text generation models whose chat template renders tools and that are loaded with a context of at least
  32,768 tokens (`CodingTool.MinimumContextLength`; Claude Code's prompt alone is about 20,000 tokens). A note under it names the
  loaded models it leaves out and why (no tool calls, context too short: reload with a longer context); a saved model that is not
  resident is kept but not connected. Then *Use Studio* on a tool; the server is started when it is stopped. Connecting
  again (*Update*) applies a changed model, address or key. Start a new session of the tool afterwards.

  | Tool | File edited | What is set |
  |---|---|---|
  | Claude Code | `~/.claude/settings.json` (`$CLAUDE_CONFIG_DIR`) | `env`: `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` (the server's key, or a placeholder), `ANTHROPIC_MODEL` and the opus / sonnet / haiku / small-fast / subagent model variables, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (the model's context) and `CLAUDE_CODE_MAX_OUTPUT_TOKENS`; an `ANTHROPIC_API_KEY` there is removed while connected |
  | Codex CLI | `~/.codex/config.toml` (`$CODEX_HOME`) | `model`, `model_provider = "sharplight-studio"`, `model_context_window` (the model's context) and `[model_providers.sharplight-studio]` (`base_url` …`/v1`, `wire_api = "responses"` (the Responses API, `/v1/responses`), an `Authorization` header when the server has a key) |
  | OpenCode | `~/.config/opencode/opencode.json` (`$XDG_CONFIG_HOME`) | `model = "sharplight-studio/<id>"` and `provider.sharplight-studio` (`@ai-sdk/openai-compatible`, the model with `limit.context` / `limit.output`) |

  The tools assume a cloud model's window for a model they do not know (Claude Code: 1M tokens) and would never compact before the
  server's limit, so they are told the context the model is loaded with, and an output budget of an eighth of it (4,096 to 32,000 tokens;
  their default of 32,000 would fill a 32k context). Verified end to end (#1006, Claude Code 2.1, Codex CLI 0.174, OpenCode 1.19, Qwen3-4B
  on Metal): tool calls round-trip over streaming `/v1/messages` (Claude Code's `anthropic-beta` headers and `?beta=true` are ignored),
  `/v1/responses` (Codex) and `/v1/chat/completions` (OpenCode).

  Only those keys are touched; everything else in the files stays (TOML is edited line by line; JSON files with comments are refused).
  The values found before the first connection are recorded in `coding-tools.json` in Studio's data folder before a file is changed, and
  a copy of each file as it was is kept in `coding-tools/` beside it. *Reset* (per tool) and *Reset all now* put the original values back,
  except keys someone changed since (those stay), and delete a file Studio created when nothing else was added to it. With *Reset the
  tools' settings when Studio closes* (on by default) that happens when Studio quits, and at the next start when it did not quit normally.
  Environment variables set in the shell (e.g. `ANTHROPIC_API_KEY`) still apply. Coding agents send long prompts (Claude Code's is about
  20,000 tokens with its tools): load the model with a context of 32k tokens or more and prefer a model trained for tool calls.

![Settings: Engine tab](images/studio/studio-settings.png)

The header's *Reset defaults* button shares the right edge of the cards below it (and the left edge of the title with the cards), also
in a narrow window:

![Settings: Updates tab with the channel selector](images/studio/studio-settings-updates.png)
![Settings: narrow window](images/studio/studio-settings-narrow.png)

## First start

A new user is chatting within a minute without knowing anything about Hugging Face. On the first start (no model resident, an empty library
and `FirstRunDone` not yet set in the settings) Studio opens the **welcome flow** instead of the Models page. The same flow is behind **Get a
model** on the chat page, which offers it whenever no model is loaded (a banner and the empty conversation); it is a page of its own, not
listed in the navigation.

1. *Your machine.* The GPU (name and memory of the largest one; without a GPU the page says models run on the CPU), the system memory and the
   free disk space where models are stored (the model store of the current storage mode).
2. *Recommended for you.* One to three packages from the Sharplight feed (stable channel, see *Sharplight feed* above) that fit: a **chat model**
   sized to the GPU (or to the CPU without one), then optionally **speech to text** (ticked) and a **text embedding model** (not ticked). Each shows
   its description, where it runs and the memory it needs, the download size (the package and its required dependencies, such as the voice
   detector of a speech model) and an estimated download time at an assumed connection speed. The total follows the ticks.
3. **Get started** installs the ticked packages one after the other through the feed installer (signatures and SHA-256 verified, resumable), with one
   progress bar for the downloads and the load, loads the chat model on the best GPU with one slot, marks the flow done and opens a **new chat** with the
   model selected and an example question in the message box (not sent). A failed or interrupted install shows the reason and the button reads
   *Try again* (it resumes). **Skip, browse models myself** leads to Discover and the flow is not offered again on start.

*Offline.* The recommendation is made from the last verified listing (the feed cache) and says so; installing then needs the network and fails
with a clear message and *Try again*. Without a saved listing the page explains that the feed could not be reached and offers *Try again* and *Skip*.
*No GPU.* The chat model must fit within a CPU budget (40 % of system memory, at most 3 GiB by default), so a small model is chosen and a note says
answers are slower. When no chat model fits the memory or the disk, the page says which.

**The recommendation service.** `StarterRecommender` (`Services/FirstRun`) is pure: a listing, a `MachineProfile` (from the engine's devices by
`MachineProfiler`) and the preferences give the same answer. Both are thin adapters over the public `Sharplight.Hosting.Recommendation` API
(`MachineProfile.Describe`, `ModelRecommender`; docs/hosting.md "Recommending a model for a machine", #662): feed packages become `ModelCandidate`s,
the chat role is the primary role, and Studio words the messages. It names no model id. A package qualifies for a role by the feed's metadata (`model.kind`,
`model.tasks`, not yanked or deprecated, requirements met by this Studio and engine, required dependencies listed), must fit the memory budget (the
feed's memory figure for one slot, else the file size; GPU memory times `gpuMemoryFraction`, or the CPU budget, whichever is larger), the free disk
(minus a reserve) and the role's download limit. Candidates are ordered by the rank of the first `prefer` fragment found in the package's family, name,
architecture or id, then by memory (largest first), so the best-ranked family wins and is as large as the machine allows.

The ranking and limits are the JSON resource `Assets/starter-models.json` (the roles with their kind, task, `prefer` fragments, preselection and
download limit, the assumed download speed, the memory fractions, the CPU cap, the disk reserve and the example prompts). A file `starter-models.json`
in the settings folder replaces it (an unreadable or role-less file is ignored); comments are allowed.

## Inference pages

Every model kind gets a page built from the same blocks, so they look and behave alike: the **frame** (`InferenceFrame`) has the
model picker on top, the page's own workspace in the middle, the run queue below it and a side panel with three tabs:
*Parameters*, *History* and *Outputs*. A page is a view model derived from `InferencePageViewModel` (the chat is the one page that
predates the frame and keeps its conversation list; it uses the same `ModelPickerViewModel` and residency). The blocks live in
`ViewModels/Inference` and `Views/Inference`:

| Block | What it does |
|---|---|
| Model picker (`ModelPickerViewModel`) | The resident models of the page's kind; follows loads and unloads and keeps the choice while the model stays resident. No model: a hint with *Library* and *Find a model*. |
| Load from library (`LibraryLoaderViewModel`, #1364) | Beside the picker: the library models of the page's kinds that are not resident, most recently used first. *Load* loads the chosen one with the default load settings (*Settings > Engine*, the request the library's load panel builds with its choices untouched) and chooses it in the picker; progress, status and *Cancel* (or a failure and *Dismiss*) show on a second line below the drop-down (#1370), so a narrow header clips nothing. *Options…* opens the library's load panel for the model, as does *Load* for a model the defaults cannot load (a speech synthesizer that needs its vocoder, an image model file without its companions). While no model of the kind is loaded, the empty picker gives way to it; it wraps below the picker in a narrow window. The chat page has it too. |
| Parameter panel (`ParameterPanelViewModel<TOptions>`) | One control per field of the task's options type (choice, slider, switch, text), `Options` maps the values to the type (for example `SpeechRecognitionOptions`), and a page can hide parameters the chosen model does not use. Presets: built-in ones ship with the page, *Save* stores the values under a name; presets and the values of the last run are JSON (`presets.json` in the page's directory) and come back when the page opens. |
| Run queue (`RunQueueViewModel`) | Runs one after the other per model (a second run on the same model waits, runs on different models overlap), with progress, status and a cancel button for queued and running runs. Finished runs stay listed until cleared. The *Runs* header folds the list (it scrolls beyond 150 px); it folds once by itself when the window is shorter than 760 px, so it does not cover the result (#715). |
| History (`RunHistoryViewModel`) | Every completed or failed run of the page (up to 200), newest first, kept in `history.json`; *Show again* restores the result and the parameters, delete asks twice. Cancelled runs are not kept. |
| Outputs gallery (`OutputGalleryViewModel`) | The completed runs with their files (`outputs/<run>/`), metadata chips (language, audio length, speed, voice), and *Open*, *Export* (a save dialog) and *Delete* for every item. |
| Export (`Exporter`) | The save dialog and the write, shared by the page's own export buttons and the gallery. |

Pages keep their data under the data directory of the app (`pages/<page>/`, see *Where things are kept*). Loading a speech model
goes through the load panel of the library, like any other model: the runtime registers it on the same `ModelHost` as the chat
models (kind `Task`), so it counts against the memory budget, is evicted and unloaded when idle like the others, reloads on demand
and shows in the *Resident* list, whose button opens the page of the model's kind. A page asks the model for its task client
(`ILoadedModel.AcquireClientAsync<TClient>`), which holds a lease while the run lasts.

**Transcribe** (speech to text, `ISpeechRecognizer`). The input is an audio file (WAV, FLAC, MP3, Ogg Vorbis or Ogg Opus; choose, or drop it on the page) or a recording from
the microphone. A file that cannot be decoded is refused with a note. The options are the language (or detection), transcribe or translate to English, timestamps (segments
or none), beam size, conditioning on the previous text and an initial prompt; presets *Fast*, *Accurate* and *Long recording*. The
segments appear with their times while the model decodes (the streaming call reports progress by the end of the last segment), and
the transcript can be copied or exported as `.txt`, `.srt` or `.vtt`. Every run keeps `transcript.txt`, `.srt`, `.vtt` and
`transcript.json` in its outputs. Whisper (Hugging Face, whisper.cpp `.bin`, the transcribe.cpp `whisper-*.gguf` files of the
handy-computer repositories, whisper.cpp files published as `.gguf`, `.slm`) and Distil-Whisper models work. Candle's whisper GGUF
files (Hugging Face tensor names with the tokenizer in a separate file) are refused on load with a message that says to use the
whisper.cpp or transcribe.cpp files of the same model.

*Live* mode (#960; the *File* / *Live* switch on the input card) transcribes the microphone while it runs, through
`ISpeechRecognizer.TranscribeLiveAsync` (model-support section 13 "Live transcription"): *Start listening* opens a capture stream at the model's
rate (`IAudioRecorder.StartStream`, as on Converse), the confirmed text (final updates) grows in the result card with the unconfirmed tail
(the latest partial update) greyed after it, and the status line shows the audio heard and the latency of the last update (audio received
when it was made less the end of its text). *Stop* ends the input: the recognizer confirms the rest, and the run is kept like a file run
(segments = the final updates, `.txt` / `.srt` / `.vtt` / `transcript.json`, average and worst latency in the summary). Natively streaming
models (Kyutai STT) step their frames; every other recognizer (Whisper, Parakeet, ...) re-decodes the unconfirmed audio once per
*Live update interval* (parameter, 1 s by default) and confirms what two passes agree on.

*Automatic* language (#2880). A model that cannot detect the language itself (`ISpeechRecognizer.RequiresLanguage`: Canary, Nemotron, Cohere
Transcribe) lists only its languages, one preselected. While a spoken-language identifier (kind `spoken-language-identification`, catalog entry
`voxlingua107-ecapa`, SpeechBrain's ECAPA VoxLingua107; load it like any task model) is resident, the list starts with *Automatic* (the default
then), and a *Language identified by* list under the input picks the identifier when several are loaded. A run with *Automatic* attaches the
identifier to the recognizer (`recognizer.WithLanguageIdentifier(identifier)`): a file is identified from its first 30 s among the recognizer's
languages, a live transcription holds its audio back until about 1 s of speech arrived (`LiveTranscriptionOptions.LanguageIdentificationWindow`),
identifies it and transcribes the whole stream in that language. The result's language badge and summary say e.g. `de (identified)`
(`transcript.json`: `Language`, `LanguageIdentified`). Translating, or a named language, runs the recognizer without the identifier.

![Transcribe](images/studio/studio-transcribe.png)

**Speak** (text to speech, `ISpeechSynthesizer`). Type the text, optionally choose a voice (the choice appears when the model offers
voices), the speed and the sampling (temperature, top-k, top-p, repetition penalty, seed; presets *Natural*, *Deterministic* and
*Expressive*). The result plays in the app, can be saved as WAV or opened in the system's audio program, and is kept as
`speech.wav`. *Play while generating* uses the streaming call and plays each segment as it arrives (the segments are decoded one by
one, so the sound differs slightly from a whole-text pass). OuteTTS is a language model plus the WavTokenizer decoder: when you load
an OuteTTS GGUF, the load panel asks for the vocoder file (a `.slm` package made with the vocoder needs none).

What the page offers follows what the chosen model's client says it can do (`SpeechModelTraits`: its canonical architecture and the
`SupportedLanguages` it lists):

- *VibeVoice-1.5B* and *Sesame CSM-1B* speak a script of lines `Speaker N: ...`. An *Add a turn* button writes the next label; every speaker of the
  script gets a row in the *Speakers* card with a voice choice: the model's own voice, one of its built-in voices (CSM: 0 and 1), a saved voice, or
  (VibeVoice) a *Reference recording* (a WAV file and, optionally, its words), from which the voice is made for the run. VibeVoice speaks the whole
  script in one request with `SpeechSynthesisOptions.SpeakerVoices` (one `SpeechVoice` per speaker); CSM has no script input, so the page speaks the turns one after the other
  (the speaker's built-in voice, a 0.3 s pause between turns). The single *Voice* choice is hidden for these models.
- *Diffusion steps* and *Guidance* appear for models with a diffusion head (VibeVoice; defaults 10 and 1.3) and go to `DiffusionSteps` and `GuidanceScale`.
- *Kyutai TTS* (#1069) shows *Guidance* without diffusion steps (default 2, 1 turns it off). A model distilled for a few guidance values limits the slider to
  them (`ISpeechSynthesizer.GuidanceScales`; tts-1.6b-en_fr: 1 to 4 in steps of 0.5); tts-0.75b-en-public's real guidance takes any value (1 to 5 in steps of 0.1).
  tts-0.75b-en-public has no built-in voices: its voice is the *Reference recording* (a WAV file, or *Record a reference*; it continues up to 20 s of it) or a
  saved voice made from it (*Save voice from the reference*). The saved voices listed are those of the cloner the model offers (`GetService(typeof(IVoiceCloner))`),
  so tts-1.6b-en_fr, whose voice encoder is not released, lists none and speaks with its built-in voices.
- *OmniVoice* shows a *Language* picker with its 600+ languages (`ISpeechSynthesizer.SupportedLanguages`) and a *Voice design* box (for example
  "female, young adult, british accent", sent as `Instructions`; a reference recording or a saved voice replaces it). Its licence notice is
  shown above the page (see *Licence notices*).
- *Dia* is written as a dialogue with the tags `[S1]` and `[S2]` at the start of each turn and non-verbal sounds in parentheses (`(laughs)`); the hint under the text box says so
  (`SpeechModelTraits.SpeakerTags`). It has no separate voice per speaker: one *Reference recording* with its words (written with the same tags) gives the voices of both speakers.

![Speak](images/studio/studio-speak.png)

**Converse** (speech to speech, `ISpeechConversation`, #871). A spoken conversation with a full-duplex model (Kyutai's Moshi, `kyutai/moshiko-pytorch-bf16`; Discover
lists such repositories under *Speech to speech*: the `moshi` library without a pipeline tag, `ModelTask.SpeechToSpeech`). Two modes:

- *Live*: *Start talking* opens the microphone at the model's rate (`IAudioRecorder.StartStream` → `IAudioStream`, the input device of the settings) and streams
  it into `RespondStreamingAsync`; the model's audio plays as it arrives (one output stream, `IAudioPlayer.PlayStreamAsync`) and its words appear as a running
  transcript. *Stop talking* ends the input; the model then listens to *Listen after* seconds of silence for its reply, and the run ends. Use headphones:
  the model otherwise hears itself.
- *Recording*: choose, drop or record a clip; *Respond* sends it to `RespondAsync` and shows the whole reply.

The reply plays in the page's player, saves as WAV (*Save as WAV*) and its text with the time of every piece (*Save text*); a run keeps `reply.wav`,
`transcript.txt` and the user's audio `input.wav` in the outputs. Parameters: the model's own sampling (Moshi: audio temperature 0.8 / top-k 250, text 0.7 / 25)
or audio / text temperature and top-k of your own (top-p 1), a seed (repeatable replies to a clip), *Listen after* and *Frames per update* (`ChunkFrames`,
80 ms each: fewer means less delay before you hear the reply and more decoder runs; presets *Balanced* 4, *Low latency* 1, *Less overhead* 10).

The page says when the device cannot keep up: live, an update that arrives more than one update's audio plus 1 s after the end of the audio it holds
(`ConversePageViewModel.IsBehind`) shows a warning with the worst lag; a clip whose reply took longer to compute than it lasts does too (its run lists
`behind`). Moshi needs about 17 GB of GPU memory (bf16) and runs ~24 ms per 80 ms frame on an RTX PRO 4500 (CUDA); on the CPU it is far from real time.

Chat models that hear recordings and speak in their own voice (Qwen2.5-Omni with its talker; `ModelCapabilities.SpeechConversation`, known once the model
is loaded) are listed too (#1193). Their conversation is turn-based (`ChatSpeechConversation`): live, the model answers after *Stop talking* (the status
says it is answering), the lag is measured from the reply's first audio (the wait for the answer is the run's `answer after`, not lag), and a clip's
reply is kept without the clip's leading silence. A *Voice* picker lists the model's voices (Chelsie, Ethan; *Model's default* first, listed once the
model is loaded), and *Listen after* / *Frames per update* are hidden.

**Transcribe and speakers.** A model that tells speakers apart (VibeVoice-ASR) returns segments with `TranscriptionSegment.Speaker`. The page then
shows a coloured speaker badge on every segment (one colour per speaker, in the order they first speak), a line "2 speakers: Speaker 0, Speaker 1"
under the transcript, and the exports carry the speakers: `.txt` has one line per turn (consecutive segments of the same speaker joined) that starts with
"Speaker 1: ", `.srt` prefixes each cue with the label, `.vtt` uses voice spans (`<v Speaker 1>text`). A bare number becomes "Speaker N"; other labels are
shown as they are. `transcript.json` of a run stores the speaker, so *Show again* restores them. Models without speakers export as before.

**Audio** (`audio-codec`, `voice-activity`, `audio-embedding`, `music-generation`, `audio-generation`, `audio-separation`). The mode follows the kind of the
chosen model. In the music mode, a diffusion model (ACE-Step 1.5 turbo, kind `audio-generation`, `IAudioGenerator`) shows a *Lyrics* box (section tags
such as `[verse]` and `[chorus]`; empty is an instrumental) next to the prompt, and the parameters *Duration* (limited by the model's `MaxDuration`),
*Seed*, *Steps* and *Shift* (0 uses the model's own values: 8 steps for turbo), and *Lyrics language*. *Guidance* is shown only for models that are not
distilled (an id with `turbo` hides it), and the token-sampling controls (*Greedy*, *Temperature*, *Top-k*) belong to MusicGen only and are hidden. The
lyrics are kept in the run's history. MusicGen melody models (an id with `melody`, #862) show the audio input in the music mode too: a chosen file is the
reference melody the music follows (`MusicGenerationRequest.Melody`, when the generator's `Capabilities.SupportsMelody`); without one they generate from the prompt alone. In the tagging mode (`audio-embedding`, CLAP) *Long audio* sets what happens to a recording longer than
the model's 10-s clip (`AudioClassificationOptions.LongAudio`): *First clip*, *Average clips* (every clip tagged, embeddings averaged) or *Fusion* (the
whole recording in one pass through the feature fusion of models such as laion/clap-htsat-fused; others take the first clip). Once the model is
resident the default follows it: *Fusion* when its encoder takes several mel views (component config `views` > 1), else *First clip*; a choice the
user made stays (#957). The library recognizes the ACE-Step checkpoint folder, which has no `config.json` of its own: a folder with an
`acestep-v15-*` transformer folder (with its `config.json`), a `vae` folder and a `Qwen3-Embedding*` text-encoder folder is an audio-generation model
(`ModelInspector.IsAceStepFolder`); a `config.json` with `model_type` `vibevoice` is speech synthesis, or speech recognition when its architecture names
ASR, and `csm`, `omnivoice` and `dia` (also the original Dia checkpoint's `config.json`, which has no `model_type` but a `data` section with the delay pattern) are speech synthesis.
A codec that decodes in voices (`IVoicedAudioCodec` from `GetService`: MiniCPM-o 4.5's token2wav, #1205) gets a *Voice* choice: its built-in voices
(*Default* first) and the saved voices of its family (`VoiceArchitecture`); the round trip decodes in the chosen one (`IVoicedAudioCodec.DecodeAsync(codes,
voice)`). When it also clones (`IVoiceCloner`), *Create voice* takes a voice from the input recording and saves it in the voice library; a chosen saved
voice can be deleted. Saved voices join the decoder with `IVoicedAudioCodec.AddVoice(library, name)`, which streams token2wav's estimator cache from the
library's file; Studio never `VoiceLibrary.Load`s them (~33 MB per second of recording). The Speak page lists no saved voices until its model is resident
and offers only that model's family, so token2wav voices never reach it.

In the *Identify language* mode (kind `spoken-language-identification`, `ISpokenLanguageIdentifier`, #2880) the page lists the five most probable
languages of the recording (its first 30 s) with their probabilities as bars, e.g. *English (en) 97.1 %*; the run keeps them in `languages.txt`.

**Licence notices.** A verified-catalog entry whose licence is `other` or a non-commercial one (`cc-by-nc-*`, `*-non-commercial-*`: OmniVoice, XTTS,
Depth Anything 3 large, FLUX dev) shows its notes prominently: in Discover's *Verified* detail as a warning callout "Read the licence before you use this
model", on every inference page while that model is chosen (found through the model's catalog key or repository, `LicenseNotices.ForModelAsync`), and
in the library's status line when it loads. An entry with such a licence and no notes shows a general line.

**Accepting licence terms before a download.** Every download path asks first when the model's licence is restrictive: the verified catalog (Discover
*Verified*, from the entry's `licenseNotice` or a licence that is not permissive), Hub downloads (a non-permissive Hub licence tag, or a gated repository),
model-feed installs (a licence that is not permissive, a gated or non-commercial one), and with them the first-run starter models and *Update all* (they
install through the feed). The one list of permissive licences is `CatalogLicenses.IsPermissive` (Apache-2.0, MIT, ISC, Unlicense, CC0, CC-BY-4.0, CC-BY-SA-4.0,
CDLA-Permissive-2.0, BSL-1.0, Zlib and every `bsd-*`); a model with no recorded licence is not asked about. The dialog (`LicenseDialogViewModel`, in the
main window) shows the model, the licence name, the notice text, *Read the full licence* (the licence link of the feed package, else the model's Hub page)
and *Accept* / *Cancel*; Cancel downloads nothing (a feed install is shown as cancelled and *Retry* asks again). `ILicenseGate` queues the requests and
shows one at a time, and the acceptance is stored per model in the settings (`AcceptedLicenses`: key, licence, a fingerprint of the licence and notice,
date; keys are the catalog entry id, `feed:<package>` or `hub:<repository>`), so it is asked once; a changed licence or notice asks again. A model whose
terms were accepted does not show the dismissible notice after the download (`LicenseNotices.IsHandled`).

**Image** (image generation, `IImageGenerator`). Type a prompt and optionally a negative prompt; the parameters are the size, steps,
guidance, sampler (`Samplers`: Euler, Euler Karras, Euler ancestral, DDIM, PNDM, DPM++ 2M, DPM++ 2M Karras), the seed (empty is random,
a number repeats the picture), the number of images (the seeds follow each other) and *Live preview*; presets *Fast* and *Quality*.
The size list follows the chosen model (#2302): *Model default* shows the model's own size, and only sizes that are multiples of the
model's `ImageGenerationCapabilities.SizeMultiple` are offered (a chosen size the next model refuses falls back to its default).
The streaming call reports every denoising step to the run queue and, every few steps, a low-resolution preview that the page shows
while the picture takes shape. An *Input image* (choose or drop) makes the run image to image, with a *Strength* slider that appears
with it; adding a *Mask* (bright areas are regenerated, the rest is kept) makes it inpainting, which the engine supports. The
results are PNG files that carry the prompt and parameters as text chunks (`parameters` in the style of other generators, plus
`Prompt`, `Negative prompt`, `Seed`, `Steps`, `Guidance`, `Sampler`, `Size`, `Model`), kept in the outputs gallery with thumbnails
next to `parameters.json`. *Save PNG*, *Use as input*, *Reuse seed* and *Reuse prompt* act on the shown image; the gallery's *Reuse
parameters* (every page has it) sets the parameters, the prompt and the result of a past run, with the seed that run actually used.
Stable Diffusion 1.x, 2.x and XL work (diffusers folders, single-file `.safetensors` / `.ckpt`, stable-diffusion.cpp GGUF, including
the SDXL and SDXL-Turbo GGUF files of the Hub), and FLUX.1-schnell / -dev (diffusers folders, original single files, city96 /
stable-diffusion.cpp GGUF). A FLUX file that holds only the transformer (the usual GGUF downloads) needs its text encoders and VAE:
the load panel shows *Text encoder (CLIP-L)*, *Text encoder 2 (T5-XXL)* and *VAE* fields, filled with the files found beside it or
in the sibling `clip` / `text_encoders` / `vae` folders (recognized by their tensors), and passes them as auxiliary files; a `.slm`
converted from it holds them. When a distilled model is chosen (SDXL-Turbo, SDXL-Lightning, FLUX.1-schnell: default guidance of 1 or
less; FLUX.1-dev: guidance embedded instead of classifier-free), the page sets steps and guidance to the model's defaults
(SDXL-Turbo and FLUX.1-schnell: 4 steps without guidance; FLUX.1-dev: 28 steps, guidance 3.5) and says so; choosing a regular model
afterwards restores 20 steps and guidance 7.5. SD3 and the other diffusion transformers are listed as image models, and loading one
says "Not supported yet: Stable Diffusion 3 (diffusion transformer)". A file that holds only the UNet, or an SDXL UNet
without its second text encoder, fails on load naming what is missing; a `.slm` converted from an SDXL GGUF by an earlier version
(without the second encoder) fails on load asking to import the original file again.

![Image](images/studio/studio-image.png)

*ControlNet* (#722). SD 1.x / 2.x / XL, SD3 and FLUX.1 models take a ControlNet, which steers the picture by a control image (an edge map,
depth map, pose skeleton, ... as the ControlNet was trained on). The library recognizes ControlNets as add-ons (kind `controlnet`, not
runnable on their own, like LoRAs): diffusers `ControlNetModel` / `FluxControlNetModel` folders (`config.json` naming a ControlNet class),
`.safetensors` files by their tensor names (diffusers `controlnet_cond_embedding.*` + `controlnet_mid_block.*`, the original
`control_model.input_hint_block.*`, FLUX `controlnet_x_embedder.weight` + `controlnet_blocks.0.weight`) and `.pth` release files by name
(`control_*.pth`). The load panel of an image model has a *ControlNet* picker under its LoRAs (the library's ControlNets, a file or a
folder); the choice is loaded as the `controlnet` auxiliary source (`ControlNetRoles`). On the Image page the *ControlNet* expander
shows the model's ControlNet and lets you choose another one or none; *Apply* reloads the model with it (together with edited LoRAs:
`ApplyAddOnsCommand`). When the loaded model has one (`ImageGenerationCapabilities.SupportsControl`), a *Control image* input appears below the
prompt, and with an image chosen the parameter panel shows *Control scale* (`ControlCondition.Scale`, 1 = as trained), *Control start* and
*Control end* (`ControlCondition.Start` / `End`, fractions of the steps; start must come before end). Without a control image the
ControlNet is not run. *Canny edges* replaces the control image with its edge map (`CannyEdges`: OpenCV's `cv2.Canny(rgb, 100, 200)`
as the Canny ControlNets' annotator calls it, bit for bit; `tests/Sharplight.Studio.Tests/Fixtures/make_canny_reference.py`), so a photo
can steer a Canny ControlNet without an external tool. The result summary and the run record name the ControlNet, its scale and range.
A steered image's gallery sidecar records the ControlNet (`GalleryEntry.ControlNet` / `ControlNetName`) and a copy of the control image
(`<id>.control.png` next to the PNG, `ControlImage` / `ControlImageName`; #787), and its PNG `parameters` text carries an A1111-style unit
(`ControlNet 0: "Model: canny, Weight: 0.7, Guidance Start: 0, Guidance End: 0.5"`). *Reuse settings* chooses that ControlNet again
(*Apply* reloads when the model has another one) and puts the stored control image back; a missing ControlNet or control image is named
in the notice, and an image made without a control image clears it.
An inpainting ControlNet (`ImageGenerationCapabilities.SupportsInpaintingControl`: SD3's alimama-creative/SD3-Controlnet-Inpainting; #986) takes
no control image: the page hides that input, says so in a caption and changes the *Mask* hint; choosing an *Input image* and a *Mask*
runs the ControlNet on them (the run starts from noise, so *Strength* is hidden, and *Control scale* / *start* / *end* show). Its
gallery sidecar records the ControlNet without a control image, and *Reuse settings* clears the control image without a notice.
A ControlNet on VAE latents (SD3 / SD3.5 and FLUX.1 latent ControlNets, not inpainting ones:
`ImageGenerationCapabilities.SupportsControlImageEncoding`; #1901) adds *Control encoding* (`ControlCondition.Encoding`) with a control image:
*Signed* (2x − 1, what diffusers' pipelines feed the VAE) or *Half byte range* (x · 255 · 0.5 + 0.5, what
stabilityai/stable-diffusion-3.5-large-controlnet-canny was trained with; docs/model-support/1744.md). The page picks *Half byte range* when
the ControlNet's file or folder name (also a Hugging Face cache folder or Stability AI's `sd3.5_large_controlnet_canny` file name) or the
catalog install's manifest (the verified `sd3.5-large-controlnet-canny` entry) names that ControlNet, otherwise *Signed*; switching the model
or ControlNet resets the choice to the new default. The engine can't tell, since the canny, depth and blur ControlNets have the same config.
A *Half byte range* run says so in the result summary.

*Viewer.* The result is shown in a zoom and pan viewer (`ImageViewer`, shared control `ZoomPanView`): the mouse wheel and a pinch
zoom around the pointer, dragging pans, a double click toggles fit and 100 %, the buttons give zoom out, zoom in, Fit and 100 %,
and with the viewer focused `+`, `-`, `0` (fit), `1` (100 %) and the arrow keys work. The bitmap is decoded on a worker thread
beforehand, so drawing is one transformed blit; far zoom shows single pixels.

*Gallery.* Every generated image is kept: the PNG (with the prompt and parameters as text metadata) and a JSON sidecar (prompt,
negative prompt, model, seed, steps, guidance, size, sampler, LoRAs, ControlNet and control image, seconds, the parameter panel's values) go to
`<data folder>/generations/images/yyyy-MM-dd/<id>.png` and `<id>.json`, in the data folder of the storage mode in use
(portable, system or custom; see Settings). The sidecars are the index, so files copied in or removed by hand are picked up at the
next start. Below the result a strip shows all images, newest first (virtualized, thumbnails decoded lazily on worker threads, two
at a time, the latest 400 kept), with a filter by prompt text and by model. Clicking one shows it large; *Reuse settings* fills the
prompts, seed, size, steps, guidance and the other parameters (and chooses the model when it is loaded), *Copy prompt*, *Open
folder* (the file manager), *Save as…* and *Delete* (asks to click again) act on the selected image. The history and outputs tabs
of the side panel keep working as before (the last 200 runs).

![Image gallery](images/studio/studio-image-gallery.png)

**Search** (text embeddings: kinds `embeddings`, `sparse-embedding` and `multi-vector-embedding`). The input is a folder; *Index* reads
every supported document in it (up to 5,000; `.git`, `.hg`, `.svn` and `node_modules` folders are skipped), cuts the text into
overlapping passages (*Passage length* and *Overlap* in characters, cut at paragraph, sentence or word ends where possible, and **never
across a structural boundary**), encodes them in batches with the chosen model and stores the result. What a passage keeps follows the
model's kind:

- *Dense* (text embedding models, `ITextEmbedder`): one normalized embedding, searched by cosine similarity.
- *Sparse* (SPLADE, `ISparseEmbedder`, e.g. naver/splade-cocondenser-ensembledistil, prithivida/Splade_PP_en_v1): the passage's
  vocabulary weights (expansion terms included), searched through an inverted index by dot product; passages that share no term with
  the question are not listed. A passage longer than the model's input (512 tokens) is encoded in pieces whose weights are merged by
  maximum, as the model pools its own tokens. The index summary says *(sparse)*.
- *Late interaction* (ColBERT, `IMultiVectorEmbedder`, e.g. colbert-ir/colbertv2.0, answerdotai/answerai-colbert-small-v1,
  lightonai/GTE-ModernColBERT-v1): the passage's token vectors as 16-bit floats (2 bytes per dimension and token: a 1,000-character
  passage at 128 dimensions is about 60 KB), scored against the question's vectors by MaxSim over every passage (brute force, in parallel;
  fine for a local folder). The score shown is MaxSim divided by the number of query vectors (the mean best cosine). A passage longer
  than the model's document length (180 tokens for colbertv2.0, 300 for answerai / GTE-ModernColBERT) is encoded in pieces whose vectors
  are joined, at most 1,024 vectors per passage, so the whole passage is searchable. The index summary says *(token vectors)*.
- *Page images* (ColPali, ColQwen2, ColModernVBERT: `IVisualDocumentEmbedder`, e.g. vidore/colqwen2-v1.0-hf). Such a model also indexes the folder's image
  files (PNG, JPEG, WebP, BMP, GIF up to 64 MB: scans, screenshots, exported slides), one entry per file with all its vectors (about 1,000
  of 128 dimensions, 260 KB per page), and PDFs by their rendered pages (#534): one entry per page (the first 500 pages), rendered on
  white at 150 dpi (longest side at most 2,000 pixels), with the page's extracted text as its passage (the file name for scans without
  text). Other text documents are indexed as above. Results show a thumbnail (a PDF page is rendered again for it, as *page N*); *Keyword* search matches the file
  name or the page's text, *Rerank results* orders the text passages and leaves page images in their places, and *Ask* attaches
  the best page images (at most 8, each when its tokens fit the context) to the question when the chat model reads images, numbered like
  the passages so answers cite them. A text-only chat model, and pages that do not fit, get only the page's name.
  PDF pages are rendered with PDFium (BSD-3-Clause / Apache-2.0; the binaries of the bblanchon.PDFium packages, Apache-2.0, about 8 MB, only the
  target OS's package: `StudioPdfium` in the project, `-p:StudioPdfium=none` leaves it out). Where it cannot be loaded, PDFs are indexed by their
  text; an index that holds a PDF as text renders it on the next *Index* once PDFium is there. Text-only models always index PDFs by their text.
  Word-processing documents and presentations (DOCX, PPTX, ODT, ODP, DOC, PPT, RTF) are indexed by their laid-out pages the same way where
  LibreOffice is installed (#2171): slide composition, tables, charts and columns carry meaning the extracted text loses. Studio runs
  `soffice --headless --convert-to pdf` on a copy of the file (one conversion at a time, a profile of its own with macros off, killed after 3
  minutes; hidden slides are kept, so slide *n* is page *n*, shown as *slide N*) and renders the PDF's pages; the passage text is the PDF's text
  of the page. The PDFs are kept in `studio/pages` in the cache folder of the storage layout ([storage.md](storage.md); keyed by path, size
  and modification time, the least recently used deleted beyond 2 GB; *Settings > Storage* counts and clears them with the other caches), so thumbnails and *Ask* render pages again without a new conversion. ODT, ODP, DOC, PPT and RTF (up to 256 MB) are
  only indexed this way, since the text parser does not read them; a DOCX or PPTX that LibreOffice cannot convert keeps its text passages
  (the failure is remembered for that version of the file, so it is not converted again on every *Index*).
  Spreadsheets stay text (their pages are cut by the print layout). LibreOffice (MPL) is not shipped with Studio: it is found on the `PATH` and
  in its usual install folders, `SHARPLIGHT_STUDIO_LIBREOFFICE` (environment or Studio's feature toggles) names the `soffice` program, `none`
  turns conversion off. Without it these files are indexed by their text, and an index that holds them as text renders them on the next
  *Index* once LibreOffice is there.

- *Formats.* Markdown (sections under `#` headings; fenced code is never a heading), HTML (text only: scripts, styles, comments and tags
  are dropped; sections under `<h1>`..`<h6>`), PDF (one section per page), DOCX (sections under Title and Heading paragraphs, tables as
  `| cell | cell |` rows), PPTX (one section per slide, with the speaker notes), XLSX (one section per sheet, one line per row) and plain
  text and source code (`.cs`, `.py`, `.js`, `.rs`, `.go`, `.sql`, ... and files such as `Dockerfile`). A passage keeps its page, slide or
  sheet number, its line in the file (Markdown, text and source) and the heading it stands under, and the heading is embedded with the
  passage. Libraries, all permissive: PdfPig 0.1.16 (Apache-2.0) for PDF, DocumentFormat.OpenXml 3.5.1 (MIT) for DOCX, PPTX and XLSX;
  Markdown, HTML, text and source use no library; PDF pages for visual models are rendered by PDFium (see *Page images*). There is no
  copyleft code in the path (no GPL or AGPL, no MuPDF or similar); LibreOffice, which converts documents for visual models, is an optional
  separate program the user installs.
- *Limits.* A file above its limit is skipped and listed as unreadable with the reason (it is tried again when it changes): 16 MB for
  text, Markdown, HTML and source, 128 MB for PDF and Office files, 3,000 PDF pages, slides or sheets per file, 20 million characters,
  500,000 cells per sheet and at most 4,000 passages per file. Office files are zip packages: before a part is read the package is
  refused when it has more than 10,000 parts, unpacks to more than 512 MB in total, or has a part above 8 MB compressed more than
  200 to 1 (zip bombs); a damaged file is reported, not fatal.
- *Stored index.* Each folder's index is one compact binary file, `indexes/<hash of the folder>.slsx`, in the Search page's folder of
  the storage mode's data folder (`pages/search`; see *Storage modes*): the model's id, the passage settings, every file's
  fingerprint (relative path, size, modification time, SHA-256), and every passage with its position and text and its encoding in
  16-bit floats: the embedding (about 2 bytes per dimension), the (vocabulary id, weight) pairs of a sparse model or the token vectors
  of a ColBERT model, and whether the passage is a rendered PDF page (file version 3; version 2 files, without that flag, and version 1 files,
  dense only, still load). It is written to a temporary file and moved into place, so an interrupted write never
  damages the last index; a damaged or unknown file is ignored and the folder is indexed again. Choosing the folder (or restoring a
  search from the history) loads its index in the background; a search then needs no indexing, also after a restart.
- *Incremental updates.* *Index* on an indexed folder only works on what changed: a file whose size and modification time match is
  kept; one with another time is hashed and re-embedded only when its content changed (a touched file keeps its passages); new files are
  embedded; files that are gone are dropped. The run's history entry lists how many were added, changed and removed. The index belongs to
  one embedding model and one passage setting: choosing another model (the hint says to index again) or changing *Passage length* or
  *Overlap* embeds everything again.
- *Progress, cancel and resume.* Indexing is a run of the queue (never on the UI thread): progress per document, *Cancel*, and
  history. The index is stored every 25 files (less often when writing it takes long) and when a run is cancelled, so the next *Index* resumes after the files already done
  (they are unchanged).
- *Watch.* With *Keep the index up to date while this page is open* on, the folder is watched; two seconds after the last change an
  incremental update runs (when nothing else is running and an index of the chosen model exists; else it waits for the queue to be
  idle). Leaving the page stops the watcher; coming back checks the folder once.
- *Search modes.* *Semantic* ranks by the model: cosine similarity of the embeddings (the question is embedded with the model's `query`
  prompt when it has one), the sparse dot product or MaxSim. *Keyword* ranks by BM25 (k1 1.2, b 0.75, lower-cased letter and digit words) and does not use the model. *Hybrid* takes
  the top 50 of each ranking and combines them by reciprocal rank fusion (`sum 1 / (60 + rank)`), which finds paraphrases and exact
  names, numbers and error codes together (with a sparse or ColBERT index as with a dense one). The score shown is the cosine similarity,
  dot product or mean MaxSim (semantic), the share of the best BM25 score
  (keyword) or of the best possible fused score (hybrid); the reranker's own score when reranked.
- *Results.* Each result shows its rank (`[1]`), score, file (relative to the folder), its place (`page 3`, `slide 2 · Results`,
  `line 41 · Install`, `sheet 1 · Prices`) and the passage with the words of the question highlighted. *Open* opens the document in
  the system's default program; where a program that takes a position is installed it opens at the place: VS Code (`code --goto
  file:line`) for text, Markdown and source lines, Okular or Evince for PDF pages. Other viewers (and Word, PowerPoint, Excel) open at the
  start. *Copy* puts the passage on the clipboard.
- *Ask.* With a chat model resident (the *Chat model* picker appears), *Ask* runs the search as above, then the chat model answers from
  the top *Results* passages: they are numbered `[1]`, `[2]`, ... in the prompt with their file and place, as many as fit the model's
  context, and the model is told to use only them and to cite them. The answer streams into the *Answer* card (a run of the queue like
  any other, so the page stays responsive and *Cancel* stops it); the `[n]` it cites become buttons under the answer that mark the
  passage in the list. The answer and its mode are kept with the run, so the history shows it again.
  Reasoning is off for the answer; the sampling is fixed (temperature 0.2, at most 700 tokens).

Indexing and searching are runs of the queue (progress per document, cancel, history), the history restores a past search with its
parameters, and every search keeps `results.json` in the outputs. Presets *Precise*, *Balanced* and *Context*.
With a reranking model resident (kind *Reranker*, e.g. ms-marco-MiniLM-L6-v2, bge-reranker or Qwen3-Reranker, or a ColBERT model, whose
client is also an `ITextReranker`), the *Rerank results* switch appears and the *Rerank* picker lists them: a search then takes the
nearest 4x *Results* passages (at least 20) from the index (from the chosen mode), scores each against the question with the reranker
(a cross-encoder reads both together; ColBERT scores by MaxSim, truncating each passage to its document length) and lists the best of
them by the reranker's score; the run records the reranker in its metadata. The same model answers `/v1/rerank` (also `/v2/rerank`, `/rerank`) of the embedded server.

**Classify** (kinds `text-classification`, `zero-shot-classification`, `token-classification` and `entity-extraction`; `ITextClassifier`, `IZeroShotTextClassifier`,
`ITokenClassifier`, `IEntityExtractor`; *Text* → *Classify*). One page, the mode follows the loaded model's kind. The input is a text box. *Text classification*
(sentiment, topic, emotion models) lists the labels of the model's head, best first, as score bars (*Labels shown* and *Scoring*: Auto, Softmax,
Sigmoid or None). An NLI model (*zero-shot*; a label starting with "entail") shows a box for candidate labels (comma or line separated) and the
*Hypothesis template* (`{}` stands for the label) and *Multi-label* parameters; without candidates it classifies with the labels of its own head.
*Token classification* (NER, part-of-speech) shows the text with its entities highlighted in the color of their label, a list of them (label,
text, confidence, character range) and an *Aggregation* choice (None, Simple, First, Average, Max). *Entity extraction* (GLiNER, #833: the library
recognizes a `gliner_config.json` folder or a package with the `extract_entities` graph; the verified catalog has gliner small / medium / large / multi v2.1)
shows an *Entity types* box (any words, comma or line separated; "person, organization, location, date" at first) and the *Threshold*, *Nested entities*
and *Several types per span* parameters, and highlights the entities like token classification (a nested entity inside another one is listed, not
highlighted). A GLiNER bi-encoder (`IEntityExtractor.PrecomputesEntityTypes`, #1169) gets the hint "Bi-encoder: the entity types are encoded
once ..." under the input: its client keeps the types' embeddings, so further runs with the same types only read the text. The page learns it from a
lease of the loaded model (a sleeping model is not loaded for it; its first run tells). Results are kept in the run history (with the entity types), copy to the clipboard and export as JSON.

**Time series** (forecasting, `time-series`, `ITimeSeriesForecaster`; Chronos, Chronos-Bolt, TimesFM and Moirai). The input is a CSV, TSV or semicolon-separated file (choose, or drop it on the page). Its numeric
columns are the series (empty or non-numeric cells are missing values); a leading column of dates is the time axis. *Column* picks the series to forecast (the first numeric column
at first). The options are the *Horizon* (1 to 1024 steps; the model's prediction length when the model is chosen, longer horizons are predicted step by step with a quality
loss), the *Interval* (50, 80 or 90 %: the shaded band is bounded by the quantile levels (1 - p) / 2 and (1 + p) / 2, so 80 % is 0.1 and 0.9) and, for sampling models (Chronos, Moirai 1.x),
the number of *Samples* and a *Seed*; presets *Narrow interval*, *Default* and *Wide interval*. The chart shows the last four horizons of the history, the point forecast as a dashed line
after it and the interval as a band; below it a table lists the first 200 steps with the interval's bounds and the mean. The page shows the model's context and prediction length.
*Export CSV* writes the forecast: `step` (1-based), or the time column's header with the timestamps continued when the column holds dates a constant step apart (a fixed time span,
or a fixed number of months on the same day), then `mean` and one column per quantile level (`q0.1`, `q0.5`, `q0.9`). Every run keeps `forecast.csv` and `forecast.json` in its outputs;
the history restores the forecast and the parameters. A file that cannot be read or has no numeric column is refused with a notice.
Models with covariate support (Chronos-2) list the other numeric columns as *Covariates*: each ticked column is a related series the model draws on, and the forecast is still of the chosen
column. A covariate marked *Known in future* takes its values in the rows after the target's last observed value (leave those target cells empty) as its future; the horizon is then that
number of rows unless set, a longer horizon pads the future with unknown values and a shorter one truncates it. Other covariates are past-only. The run records the covariates in its metadata.

**Protein / DNA** (`bio-sequence`, `Sharplight.Bio.IBioSequenceModel`; ESM-2 `facebook/esm2_t6_8M_UR50D` ... `esm2_t33_650M_UR50D`, #28; and
`protein-structure`, `Sharplight.Bio.IProteinStructurePredictor`; ESMFold `facebook/esmfold_v1`, #1871; under *Data*).
The library recognizes an ESM-2 folder by its `config.json` (`model_type` `esm`; not fine-tuned classifiers), an ESMFold folder by
`is_folding_model` / `EsmForProteinFolding`. The input is a sequence:
residue letters or FASTA, typed, pasted, chosen (*Choose file*) or dropped on the input card — the first FASTA record is taken (its header is the
name), whitespace and a trailing `*` are dropped and letters upper-cased. Five modes (the first four for ESM-2, *Structure* for ESMFold):
*Embed* shows the embedding length and the first values of the mean over the residues; *Copy vector* puts the mean on the clipboard, *Export
vector* saves it as CSV (`e0,e1,...`), *Residues CSV* / *Residues .npy* save the per-residue matrix (CSV `position,residue,e0,...`, or a NumPy
float32 matrix residues × dimensions). *Predict masked*: *Insert mask* writes the model's mask token (`<mask>`) at the cursor; the result is the
most likely residue at every position (masked ones filled in), the top three candidates of every masked position and a positions × 20 amino acids
probability heat map (outlined: the input residue); *Export CSV* writes `position,input,most_likely,p_A,...`. *Variant scan* scores a list of
variants (`K2R`, `A4G:Y5F`; separated by spaces, commas or lines) or, with *Every single substitution*, the whole deep mutational scan as a
positions × 20 heat map (red: the model prefers the wild type, blue: the mutant; outlined: the wild type, scored 0). A score is
log p(mutant) − log p(wild type) summed over the substitutions; the *Scoring* parameter picks masked marginals (one masked copy of the sequence per
scored position, the most accurate) or wild-type marginals (one pass). A masked-marginal scan of every substitution sends its positions in groups of
about 8,192 tokens per call (`BioPageViewModel.ScanTokensPerCall`) and the run's progress counts the positions. *Export CSV* writes `variant,score`, or
for a full scan `variant,position,wild_type,mutant,score`. *Contacts* (#1847; models with a contact head, `PredictsContacts`: ESM-2, ESM-1b — the
hint says so for others) draws the residue × residue contact probabilities as a square heat map (cells shrink to fit ~560 px, down to one pixel per
residue; drawn as one bitmap; the tool tip names the pair) and lists the ten most likely pairs at least 6 residues apart; *Export CSV* writes
`i,residue_i,j,residue_j,probability` for every pair i < j, *Contacts .npy* the float32 L × L matrix. The first run compiles the contact graph and a
long sequence takes seconds on the CPU; the engine call cannot be interrupted once it runs, so *Cancel* returns at once and the late map is disposed.
*Structure* (#1871) is the only mode of a protein structure model (the other tabs are disabled; with an ESM-2 model the mode shows a hint that it needs
ESMFold). *Recycles* (0-12, the model's default, 3 for ESMFold) sets the trunk passes after the first; the status shows "Folding N residues (R
recycles)…" with the elapsed time (the engine reports no progress; time grows with the cube of the length), and *Cancel* returns at once (a structure
that still arrives is disposed). The result is a turnable Cα trace (drag to turn, wheel to zoom, double-click to reset; the tool tip names the
residue and its pLDDT) coloured by per-residue pLDDT in AlphaFold's scheme (> 90 very high #0053D6, 70-90 confident #65CBF3, 50-70 low #FFDB13,
< 50 very low #FF7D45; legend under the view), the predicted aligned error as a square heat map (dark: 0 Å, pale: 30 Å or more) and the
mean pLDDT, pTM and recycles in the summary. *Export PDB* saves `{name}.pdb` (every heavy atom, pLDDT as B-factor), *PAE .npy* the float32 L × L
matrix in Å, *pLDDT CSV* `position,residue,plddt`. Every run keeps `bio.json` and its CSV (embeddings also `residues.npy`, contacts `contacts.npy`,
structures `structure.pdb` and `pae.npy`, the Cα trace is read back from the PDB) in its outputs;
the history restores the result, the sequence and the mode. The page shows the model's alphabet, embedding size and longest sequence, and refuses a
longer one before the run. DNA / RNA models (none verified yet) get the columns A C G T / A C G U.
Causal DNA models (#1865; Evo 1 / StripedHyena: the library calls a `stripedhyena` folder with Evo's `ByteTokenizer`, or a text-generation `.slm`
with a decode graph and `bio.alphabet`, a `bio-sequence` model, so it loads as a task model and runs here rather than in the chat) have no mask
token or contact head: *Predict masked*, *Contacts* and *Insert mask* are hidden (a page in one of those modes moves to *Likelihood*) and the
*Likelihood* mode appears — the sequence's log-likelihood (Σ log p(base | the bases before it) over every base but the first, natural log), its
mean per base and the bases scored; *Export CSV* writes `name,tokens,scored_tokens,log_likelihood,mean_log_likelihood` (`likelihood.csv`).
Their variant scans always use log-likelihood ratios (the mutant sequence's log-likelihood minus the wild type's; the *Scoring* parameter is
hidden), one whole sequence per substitution, and their length limit counts no special tokens.

**Robotics** (`robot-action`, `Sharplight.Robotics.IRobotActionPredictor`; OpenVLA `openvla/openvla-7b`, #29; under *Images*, #1806). Vision-language-action
policies: the page predicts what the robot should do next. The input is the model's camera image(s) (one input block per name in `Cameras`, choose or drop a file;
OpenVLA takes one third-person view of the workspace; with two or more cameras each block is numbered and named, e.g. OpenVLA-OFT / LIBERO's
*third-person* and *wrist*, pi0 its config's camera features), an instruction (*pick up the red block*), for policies that take it (pi0,
OpenVLA-OFT: `StateDimension` > 0) the *Robot state* (#1913: comma-separated numbers, prefilled with `StateDimension` zeros and validated against that
width — LIBERO's 8 values are the end-effector position, its axis-angle rotation and the two gripper joints) and the *Dataset* whose action statistics turn the
prediction into that robot's units (the model's `Datasets`, e.g. OpenVLA's `bridge_orig` for BridgeData V2 on a WidowX arm or `fractal20220817_data` for
Google's robot; `bridge_orig` is chosen when the model has it, else the first). *Predict action* shows a table with one column per action dimension
(7-dimensional actions are labelled x, y, z, roll, pitch, yaw, gripper — the end-effector deltas and the gripper; other sizes a1, a2, ...) and per step
three rows: the action in the robot's units, the normalized values in [-1, 1] and the raw action tokens. *Export CSV* writes one row per step
(`step`, the values, `<label>_norm`, `<label>_token`), *Export JSON* the whole result with instruction, state, dataset and labels. Every run keeps `action.json`,
`action.csv` and the camera image(s) (`camera.png`, or `camera-1.png` ...) in its outputs; the history restores the instruction, state, dataset, image(s) and
table. The library recognizes OpenVLA folders (`model_type` `openvla`) and Prismatic VLA training runs such as MiniVLA (a `vla` object in `config.json`, #1911).

![Robotics](images/studio/studio-robotics.png)

**3D** (`3d-generation`, `IMeshGenerator`; under *Images*). The page for image-to-3D and reconstruction models. The engine runs TripoSR
(`stabilityai/TripoSR`: add the downloaded folder, or its `model.ckpt`, to the library; the library recognizes it by its checkpoint, it has no
`config.json`) and VGGT (`facebook/VGGT-1B`: the downloaded folder with `config.json` and `model.safetensors`) and Hunyuan3D 2.0 / 2mini / 2mv / 2.1
(`tencent/Hunyuan3D-2`, `-2mini`, `-2mv`, `-2.1`: add a downloaded `hunyuan3d-dit-*` folder with its `config.yaml` and checkpoint; uncoloured meshes; its license does not
cover the EU, the UK and South Korea, so it is not in the catalog); TRELLIS is planned. The page runs any model whose task client is an `IMeshGenerator`. The input is an image (choose, or drop it on the page), and for models that take one (`MeshGenerationCapabilities.AcceptsPrompt`)
a prompt; a text-only model hides the image. The options are *Detail* (the marching-cubes grid: 128, 256, 384 or 512 cells per side), *Remove background* (see below),
*Object size* (the share of the image the object fills after cropping) and, for models that denoise (`SupportsDenoising`: Hunyuan3D, TRELLIS), *Steps*, *Guidance*
and *Seed*; presets *Draft*, *Default* and *Fine*. *Steps*, *Guidance* and *Detail* default to the model's own (`MeshGenerationDefaults.Steps` /
`GuidanceScale` / `Resolution`, e.g. 5 steps for a distilled turbo model; else 30, 5 and 256), a grid that is not one of the four is offered as
*Model (n)*, and the presets sit around them (half / 5/3 of the steps, the next coarser / finer grid). A value the user changed stays when another model is
probed; values still at the old default follow (#458). The result is shown in an orbit viewer (`Controls/MeshViewer`, drawn by the software rasterizer
`MeshRasterizer`: depth buffer, smooth two-sided shading of the vertex colours, points as small squares, so it needs no GPU and renders the same in the
headless tests): drag to turn, the wheel or + / - to zoom, the arrow keys to turn in steps, a double click, Home or *Reset view* for the three-quarter view.
A large mesh renders at half resolution while it is dragged. Below the viewer: vertices, triangles (or points), the size along each axis and whether there are
vertex colours. *Export GLB*, *Export OBJ* and *Export PLY* write the object (`Sharplight.ThreeD.MeshFiles`). Every run keeps `preview.png` (the gallery
thumbnail), `mesh.glb` and `mesh.ply`; the history restores the object from `mesh.ply` with the parameters.
*Remove background* cuts the object out before the model sees it. When a matting model is loaded (BiRefNet or RMBG-2.0, kind `image-segmentation-semantic`),
the page shows *Remove the background with* and a picker of the resident segmentation models: the chosen one runs on the image first and its matte goes to the
3D model as the object's alpha (`MeshGenerationView.ForegroundAlpha`), which works for photos. The run then also keeps the cut-out as `cutout.png` (RGBA) and
records the background model in its metadata. Without a matting model, with the box unticked, or when the chosen model gives no matte (SegFormer returns labels
only; the page says so) or fails, the 3D model removes the background itself, which only handles a plain background around the object.
An input file that is already cut out — an RGBA PNG or a WebP with alpha whose transparency is not all-opaque (the input block then says *with
transparency*) — is its own matte, as in TripoSR's `run.py`, which skips rembg for such files: with *Remove background* on, the file's alpha goes to the
3D model as `ForegroundAlpha` and no background model runs (the picker hides; the file's alpha wins over a resident matting model because the
user cut the object out on purpose). The run keeps `cutout.png` and records `background: file alpha`. With *Remove background* off the alpha is
dropped, as `run.py --no-remove-bg` converts to RGB. Turn *Remove background* off for an image that is already cut out on gray.
Multi-view reconstruction models (VGGT; `MeshGenerationCapabilities.MaxImages` > 1, the model line says *1 to 32 views to point cloud*) take further views
of the same scene: under the image, *Add views…* picks several files at once (each further view is an input block of its own: drop a file on it, choose
another, or *Remove* it to drop it from the list), *Remove views* clears them, and the line beside them counts the views against the model's limit (the
hint under *Generate* says when there are too many). The first image is the first view and sets the world frame. For these models the mesh settings
(*Detail*, *Remove background*, *Object size*) and the background model hide; instead *Drop least confident* (the share of the least confident pixels left
out of the point cloud, default 50 %), *Points from* (*Depth + cameras*, VGGT's more accurate branch, or the *Point map*) and *Fit views* (*Crop* to the
model's width, or *Pad* to a square with white) apply. The run sends `MeshGenerationRequest.Views`, records `views` and every file name as its input,
and shows and keeps the coloured point cloud like a mesh (`mesh.ply` / `mesh.glb`).
Point tracks (#810): models with a tracking head (VGGT, `MeshGenerationCapabilities.MaxTrackQueries` > 0; VGGT-1B tracks up to 4096 points, packages
imported before #448 have no `track_head.*` weights and say 0) show *Track points* under the views: the first view at a larger size, where a click adds a
point to follow and a right-click (or Ctrl+click) removes the nearest one; *Place grid* replaces them by an even 3 × 3 to 16 × 16 grid, *Clear points*
removes them, and a new first image drops them. With points and at least one further view, *Generate* runs `ISceneReconstructor.ReconstructAsync`
with `MeshGenerationRequest.TrackQueries` (pixels of the first image) and the result card gains *Tracks*: every view with each point drawn where the model
followed it (`TrackedPoints.ImagePositions`), one colour per point in all views, faded where its visibility is below 0.5 (hidden or out of frame there)
and as a dashed ring where its confidence is below 0.3 (the tracker is chaotic there, docs/model-support.md section 42 "Tracking"); the caption counts
the visible and unsure points per view. The viewer marks the points in the scene: their first-view position unprojected with that view's depth and camera
(or read from its point map with *Points from: Point map*). The run records `track points` (input) and `tracked` (per-view counts); the tracks are not
kept in the history, a restored run shows the point cloud alone.
Multi-view shape models (Hunyuan3D-2mv, #457; the model line says *1 to 4 views of an object to mesh*) take the same *Add views…* blocks, but as the object's
other sides: the main image is the front and the further views are labelled *Left*, *Back*, *Right* in that order (the object turned a quarter further each
time; the request's `MeshGenerationView.Side`). They keep the mesh and diffusion settings; with *Remove background* on, each view file's own transparency
is its cut-out (`MeshGenerationView.ForegroundAlpha`), else the generator's heuristic applies (the background model is for single-image runs).

![3D](images/studio/studio-3d.png)

**Vision** (one page for `image-classification`, `image-embedding`, `object-detection`, `depth-estimation`, `image-segmentation`, `ocr` and `image-upscaling`; the mode follows the
kind of the chosen model, and the parameters that do not apply are hidden). Choose or drop an image (PNG through the engine's codec,
JPEG, WebP, BMP and GIF through the platform's decoders).

- *Classification* lists the top-k classes with score bars.
- *Embedding* models with a text tower (CLIP, SigLIP) score *candidate labels* zero-shot (comma or line separated, put into a
  *label template* such as `a photo of {}`); without labels, or for a model without a text tower, the page shows the image's vector
  (length and first values, normalized or not).
- *Detection* draws the boxes with labels and scores (instance segmentation models: each object's mask tinted under its box). The model is asked with a score floor of 0.05, so the *Score threshold* slider
  shows more or fewer objects afterwards without a new run; *Export PNG* and *Export JSON* follow the threshold.
- *Depth* shows the depth map beside the image, in grayscale or with the turbo, viridis or inferno color map (changed without a new
  run, optionally inverted).

- *Segmentation* (SAM 2) starts from the middle of the image. Click the image to add a point (left button or plain click keeps the
  object, right button or Ctrl-click excludes a region), or choose the *Box* tool and drag a box; every prompt re-runs only the cheap
  mask stage on the already encoded image. The best mask is overlaid in color and every candidate mask is listed with its score; the
  *Mask* option shows another candidate instead. *Clear prompt* starts over.
- *Semantic segmentation* colors every pixel by class with a legend (background-removal models cut the subject out). For Mask2Former and OneFormer models the
  *Output* option also offers *Instances* (objects with their masks and boxes, shown like a detection with the *Score threshold* slider) and
  *Panoptic* (every object and region its own segment, colored per segment with dark borders; the legend lists the segments by image share and score).
  Other models give classes only (a notice says so).
- *OCR* (TrOCR, text recognition of a line of text) shows the recognized text, which can be selected and copied. Decoder-only OCR models
  (GLM-OCR, GOT-OCR 2.0) are chat models that also read text (`recognition.tasks` in their metadata, `ModelCapabilities.TextRecognition`): once loaded
  they appear in the Vision picker as well as in Chat, and the *Task* option lists their tasks (GLM-OCR: text / formula / table, GOT-OCR: text / format;
  a sleeping model's list fills on its first run). A recognition is a greedy chat request (the image, then the task's prompt) on the model's
  engine (`EngineLoadedModel.AcquireClientAsync<ITextRecognizer>` → `EngineChatTextRecognizer`), so it needs no second session or vision encoder
  and runs beside chats; raise *Most tokens* (up to 8192) for whole pages (#803).
- *Upscaling* (Real-ESRGAN) shows the original and the enlarged image with a comparison slider (original left of the divider,
  upscaled right of it). Large images are cut into overlapping tiles that are blended; the *Tile size* and *Tile padding* options
  trade memory against seams, and the run reports the progress per tile. *Export PNG* writes the upscaled image.

Every run keeps `result.json` (plus `annotated.png`, `depth.png`, `overlay.png` or `upscaled.png`) in the outputs; the history restores the result and the
parameters, also when the original image is gone (the stored PNGs are shown then). Annotated images are drawn by Studio itself
with a small built-in font (upper-case letters, digits and basic punctuation).

![Vision detection](images/studio/studio-vision-detection.png) ![Vision depth](images/studio/studio-vision-depth.png)
![Vision zero-shot](images/studio/studio-vision-zero-shot.png)
![Vision segmentation](images/studio/studio-vision-segmentation.png) ![Vision OCR](images/studio/studio-vision-ocr.png)
![Vision upscaling](images/studio/studio-vision-upscale.png)

*Embedding and reranking models* are recognized without a package: a Hugging Face folder by its `config.json` (an encoder `...Model`
architecture of a BERT-like type, a sentence-transformers `modules.json` or "embed" in the name: embeddings; an encoder
`...ForSequenceClassification` with one label, or "rerank" in the name: reranker; a Qwen3-TTS configuration: text to speech) and a
GGUF file by its architecture (`bert`, `nomic-bert`, `jina-bert-*`; a ranking `pooling_type` or "rerank" in the name: reranker). An encoder `...ForSequenceClassification` with several labels
is a *Text classification* model (*Zero-shot classification* when `id2label` has a label starting with "entail"), a `...ForTokenClassification`
a *Token classification* model (bert, roberta, xlm-roberta, deberta-v2, modernbert; a single label or "rerank" in the name stays a reranker). A
package whose graphs include `classify` is a reranker unless its classifier labels (the `classifier.labels` metadata, else the `classifier_labels`
property) number more than one; a package with the `classify_tokens` graph is a token classifier. These kinds load like the embedding kinds, with
the embedding load defaults, and open the Classify page. ColBERT folders (`architectures` `HF_ColBERT`, or a PyLate
`config_sentence_transformers.json` with `similarity_fn_name` `MaxSim`) are *Multi-vector embedding* models and SPLADE folders (a
`modules.json` with `SpladePooling`) *Sparse embedding* models; their packages are told apart by the `late_interaction.query_marker`
metadata and the `sparse_embed` graph (they import as encoder text-generation models). They load through the load panel without context
and cache settings, with the embedding load defaults, and open the Search page.

The library recognizes the image models without a package: a diffusers folder (`model_index.json`), a single-file checkpoint (its
safetensors header or GGUF tensor table names the UNet, or a GGUF names a diffusion transformer such as FLUX; a `.ckpt` only by its
name), and Hugging Face vision checkpoints by the
architecture of their `config.json` (`...ForImageClassification`, `...ForObjectDetection`, `...ForDepthEstimation`, CLIP, SigLIP and
DINOv2 as embedding models, SAM 2 as segmentation, a TrOCR vision-encoder-decoder as OCR) and Real-ESRGAN / SwinIR upscalers
(`.pth` files and folders by name, safetensors by their tensor names). These kinds load through the same load panel, simplified to the device (no context, batching or KV
cache), and the *Tasks* cards and the library's *Load* open the right page.

**Video player.** The Video page plays a clip in `VideoView`, an ordinary Avalonia control (an `ImageViewer`: fit, zoom, pan), not a
native media window, so it clips and scrolls with the page and stays below dialogs and flyouts (a native child window would always draw
above the UI). Frames are held in memory (the generated frames, or a stored video decoded with the bundled FFmpeg on a worker thread
when its gallery entry is opened) and converted to bitmaps on the thread pool into two alternating `WriteableBitmap`s; the UI thread only
swaps the source, and a frame that arrives while another converts replaces it, so a slow machine drops frames instead of stalling.
Pacing follows a wall clock, not the tick count: late frames are skipped and the video never slows down. Controls: play and pause, a
seek slider, previous and next frame, loop and the time. A clip with an audio track plays it through the audio output of the Settings
(restarted at the new position after a seek; the picture and the sound start from the same clock).

**Video models with two modes: MiniMax H3 (#2340).** The Video page shows what the loaded model takes
(`IVideoGenerator.Capabilities`), so MiniMax H3's two transformer checkpoints give two pages:

- *First / last frame* (`minimax_h3_fl2va_*`): the prompt, a **Start image** and a **Last image**, each optional (a last image alone
  works).
- *Reference* (`minimax_h3_ref2va_*`): the prompt and a **References** list of up to 9 pictures, 3 videos and 3 audio clips, 12 in
  total. *Add pictures… / videos… / audio…* or drop files on the list; every reference shows a thumbnail (the picture, the video's
  first frame, the sound's waveform) and the tag the prompt names it by — `<Picture 1>`, `<Video 1>`, `<Audio 1>`, numbered per
  kind in list order; a video with a sound track has an `<Audio n>` too. `‹` / `›` reorder (the tags follow), *Remove* and *Remove
  all* delete. A file over a limit is not added and the notice says which limit; audio alone cannot be sent (the model needs a
  picture or a video beside it). Pictures and sounds are decoded when they are added (of a sound the first 30 s); a video is read
  when the run starts, only as much of it as the generated clip is long.

Both are guidance-distilled and generate sound, so the page hides the negative prompt, *Guidance*, *Sampler*, *Frames* and *Frames
per second* (`Capabilities.UsesGuidance`, `FixedSampler`, `GeneratesAudio`) and offers **Duration (seconds)** instead: the hint under
the slider names the clip it gives (the model takes 17n + 5 frames at 24 fps — 5 s is 124 frames = 5.2 s). The result plays with its
stereo track (volume beside the player controls), the gallery's file and an MP4 / WebM / MOV / MKV export carry it, GIF and APNG are
silent. Switching to another video model empties the reference list and brings the other controls back.

Loading: the library lists a MiniMax H3 transformer file (ComfyUI's safetensors, the unsloth GGUF conversions) as a video model. It
holds only the transformer, so the load panel shows the companion picker of the transformer-only image models with three files: the
text encoder (Qwen3-VL-32B cut to 50 layers), the video VAE and the audio VAE. Files found next to the transformer or in ComfyUI's
sibling folders (`text_encoders/`, `vae/`) are filled in, and the files a model was last loaded with are remembered per model file
(`ModelCompanions` in the settings; also for the FLUX / SD3 / Qwen-Image transformers) while they exist. Not restored from the
history or the gallery: the reference media of a run (their file names are in the run's record).

Not supported yet: video models (the cards say so), a painting tool for masks (a mask is a file),
and diffusers pipelines with a transformer instead of a UNet (Flux, SD3: the loader reports it).

The side panel's *History* and *Outputs* tabs:

![Transcribe history](images/studio/studio-transcribe-history.png) ![Transcribe outputs](images/studio/studio-transcribe-outputs.png)

**Microphone and playback.** Studio plays and records through `Sharplight.Audio`, Sharplight's own native audio library
(miniaudio device I/O: WASAPI, Core Audio, PulseAudio/PipeWire, ALSA, JACK; decoding of WAV, FLAC, MP3, Ogg Vorbis and Ogg Opus), which
ships with the app for all five platforms; no program of the system is needed. The Settings page has an *Audio* card with the playback
device and the microphone (default: the system's); a device that is gone falls back to the default. Recordings are mono 16 kHz WAV files.
Without an audio backend or device (servers, containers) recording is disabled (audio files still work) and the speech result is saved
and opened with the system player instead of played in the app. Playback and recording are tested through fakes and, on Linux, with the
library's null backend; the real backends were not exercised on this machine (it has no audio device).

**Audio player.** Every place that plays a clip shows the same player (`AudioPlayerView` over `AudioPlayerViewModel`, #506): the Speak
result, the Transcribe input, the Music & tools input, result and each separated stem. It has play / pause, stop, 10-second skips, a
waveform timeline (`WaveformTimeline`: click or drag to seek; with focus, Left / Right step 5 s, Home / End jump), elapsed and total time,
repeat and the volume. The volume and mute switch are shared by all of Studio (`AudioPlaybackHub`, saved as `PlaybackVolume` /
`PlaybackMuted` in the settings; the slider maps to a cubic gain): they also apply to *Play while generating*, answers read aloud in the
chat (volume in the chat's voice options) and the sound track of the Video pages (volume next to the video controls). Starting one player
pauses the one that played before (`AudioPlaybackHub.Claim`); streamed speech and the video stop or pause the same way.
`EngineAudioPlayer` writes about 120 ms ahead of the device and applies the gain as it writes, so pause, seek and volume changes are
heard within that lead; pause stops the device stream with its queued sound kept.

## Installing and updating

Studio is published for Windows x64 and ARM64, Linux x64 and ARM64, and macOS ARM64 (Apple Silicon), self-contained (no .NET
needed), as [Velopack](https://velopack.io) packages:

| Platform | Install with | Also |
|---|---|---|
| Windows | `SharplightStudio-<rid>-<channel>-Setup.exe` | portable zip |
| Linux | `SharplightStudio-<rid>-<channel>.AppImage` (updates itself in place) | `sharplight-studio-<version>-<rid>.tar.gz` |
| macOS | `.pkg` installer (the `.app` bundle) | zip |

The macOS and Windows packages are not signed with a publisher certificate yet (Windows SmartScreen and macOS Gatekeeper warn on first start; the
macOS `.app` carries an ad-hoc seal, so Gatekeeper offers *Open Anyway* instead of calling it damaged, #838); signing hooks are in
`packaging/pack-studio.sh` and `.github/workflows/studio.yml`. On macOS the app runs the Metal and CPU providers; MoltenVK
(which the Vulkan provider needs there) is not part of the package (#661, docs/macos.md).

**CUDA.** The Linux packages (x64 and ARM64) and the Windows x64 packages include the CUDA execution provider (`Sharplight.Cuda`) and NVIDIA's runtime
compiler (NVRTC, redistributed under the CUDA Toolkit EULA, `Sharplight.Cuda.Runtime`) with the floating-point headers it compiles against, NVIDIA's
`LICENSE-NVIDIA-CUDA.txt` and `THIRD-PARTY-NOTICES-Cuda.md`; the NVIDIA driver supplies the rest. macOS and Windows on ARM have no NVIDIA driver and
get none of it. `packaging/pack-studio.sh` publishes with the runtime identifier (`StudioCuda` in the project file decides, `-p:StudioCuda=false` leaves it
out), copies the license and the notice and runs `packaging/check-cuda.sh`, which fails when a CUDA runtime lacks a file or another runtime carries one.

Measured on a linux-x64 publish of this branch (the publish without the native audio and FFmpeg libraries, so the absolute sizes are lower than a release's;
the difference is what CUDA adds), packed with vpk 1.2.161:

| | without CUDA | with CUDA | CUDA adds |
|---|---:|---:|---:|
| AppImage | 118.9 MB | 164.5 MB | 45.6 MB |
| Velopack full package (`.nupkg`, also the Windows Setup.exe's payload) | 117.6 MB | 162.9 MB | 45.3 MB |
| `tar.gz` | 115.9 MB | 161.1 MB | 45.2 MB |
| installed folder (MiB) | 267 | 376 | 109 |

The package cost is accepted (owner decision of 2026-11-19). The Windows x64 files are about 96 MB installed (NVRTC 91 MB); the ARM64 Linux ones about 105 MB
([cuda.md](cuda.md#package-sizes)).

**Channels.** Every build belongs to one of ten update channels, `<rid>-stable` (built from `release/*` branches) and `<rid>-unstable`
(built from `main`), for `win-x64`, `win-arm64`, `linux-x64`, `linux-arm64` and `osx-arm64`, for example `win-x64-stable` or
`osx-arm64-unstable`. An installed app checks the channel it was installed from until you pick another one: *Settings > Updates > Update
channel* switches between **Stable** and **Preview (unstable)**, is saved in the settings (`UpdateChannel`) and re-checks the
chosen feed at once. The page shows the installed channel and the selected one. A channel that has no release yet shows "No stable
release yet" instead of an error. When the chosen channel is behind the running version (preview to stable), Studio asks first:
*Downgrade* downloads the older release like an update, *Stay on the current version* keeps the running one until the channel
catches up. Portable and other builds that cannot update disable the selector.

**Updates.** Studio checks for a new version at startup and every six hours (*Settings > Updates > Check for updates automatically*).
When one is found, a dialog shows the version and its release notes (Markdown), then *Download and install* (with progress; Velopack
downloads a delta package when it can) and *Restart to update*, or *Later*. *Check now* opens the same dialog, and while an
update is offered a button in Settings reopens it (*Download and install…*, *Show download…*, *Restart to update…*). The Settings section shows the current version with its installed channel,
the selected channel, the automatic check switch and the time of the last check with a *Check now* button. Builds that were not installed with
Velopack (`dotnet run`, a plain build) show "updates unavailable for this build" and never check.

**Update feed.** The packages are served from a public URL (Cloudflare R2 on a custom domain, see `docs/releasing.md`). The URL is
taken from, in this order:

1. the environment variable `SHARPLIGHT_STUDIO_UPDATE_URL`;
2. the `UpdateUrl` entry of the settings file;
3. the URL baked into the build: MSBuild property `StudioUpdateUrl` (assembly metadata `StudioUpdateUrl`). CI sets it from the
   repository variable `STUDIO_UPDATE_URL` (official builds: `https://download.sharplight.dev/studio`). A local build has none.

Without a URL the update checks are disabled, and the Settings section says so. All channels share that one folder; each has its
own `releases.<channel>.json` feed.

## Smoke mode

`sharplight-studio --smoke [--smoke-report FILE]` starts the real services without a window (settings, storage, the log file, the update
and feed services, the engine with every provider and format), then runs `Services/Smoke/SmokeRunner`:

1. lists the devices (a CPU device must exist; with `--smoke-provider`, also a device of that provider);
2. lists the Sharplight model feed (verified, not from the cache) and finds `whisper-tiny`;
3. installs it with its Silero VAD companion into the model store of the storage in effect;
4. writes a short synthetic WAV and decodes it with the native audio library;
5. loads the package on the CPU, or on a device of the provider `--smoke-provider <name>` names (`cuda`, `vulkan`; the report's `Provider`);
6. transcribes the WAV once (the text is not checked, the whole path must run), then unloads.

The first failing step ends the run. The JSON report (`Version`, `Os`, `Storage`, `Devices`, `Package`, `Steps`, `Passed`, `Error`)
goes to the file, to standard output and, by default, to `smoke-report.json` in the log folder; the steps are in `studio.log`. Exit code 0
means passed, 1 failed; a run is limited to ten minutes. CI runs it against the published packages of every OS
([releasing.md](releasing.md#published-build-smoke-test)); `SmokeRunnerTests` runs the runner over fakes. The published-build smoke script repeats the run with
`--smoke-provider cuda` where `nvidia-smi` finds a GPU (the Linux x64 and Windows x64 builds); the GitHub-hosted runners have none, so the step prints a
notice and is skipped there (`SMOKE_CUDA=1` makes a missing GPU a failure, `0` skips the step).

`sharplight-studio --pdf-check` (#720, `Services/Documents/PdfCheckCommand`) checks PDFium without services or storage: the library
(`pdfium.dll` / `libpdfium.so` / `libpdfium.dylib`) must sit next to the executable (a system copy does not count) and render page 1 of a generated
200 × 100 point PDF with a black rectangle at the expected size and pixels. It prints one line (`pdfium: ok, …` or `pdfium: FAILED, …`) and
exits 0 or 1. The `Studio` workflow runs it on every runtime's publish output and packages (`packaging/smoke/studio-pdfium-check.sh`, see
[releasing.md](releasing.md#studio-update-channels-and-cloudflare-r2)), the published-build smoke on the downloaded builds.
Both report each `--pdf-check` line as a notice (titles `PDFium (<rid>)` / `Studio smoke (<rid>)`), and a command that ends the check script
early as an error with its line: `bench/arm64/read_ci_results.py --workflow studio.yml --studio` reads them without a token.
First main runs (#782, 46817805908 and 46820699211): win-x64, win-arm64 and osx-arm64 passed (the Windows GUI-subsystem exe's exit code
is what bash sees); linux-x64 / linux-arm64 failed with exit 127 because the script ran the AppImage by its checkout-relative path from a
scratch directory (fixed: the script makes its paths absolute). The vpk-packed osx-arm64 `.app` fails `codesign --verify --deep --strict`
("code has no resources but signature indicates they must be present": no bundle seal without a signing identity), yet `libpdfium.dylib`
loads and renders from inside it.

Since #838 `pack-studio.sh` seals the `.app` ad hoc when `MACOS_SIGN_APP_IDENTITY` is unset (`vpk pack --signAppIdentity -`: vpk's own
`codesign --force --deep --options runtime` with its default .NET entitlements: allow-jit, allow-unsigned-executable-memory,
allow-dyld-environment-variables, disable-library-validation, apple-events; `MACOS_SIGN_APP_IDENTITY=none` restores the unsealed bundle). vpk signs
before it builds the zip, the `.nupkg` and the `.pkg`, so no hook of our own is needed. Checked on the Mac mini (vpk 1.2.161, macOS 27): the portable
zip's `.app` and the `.pkg`'s payload pass `codesign --verify --deep --strict` (`Signature=adhoc`, 455 sealed files), `--pdf-check` renders from
inside the bundle under the hardened runtime, `spctl -a -vv` says `rejected` (expected without a Developer ID), and `syspolicy_check distribution`
lists only "Adhoc Signed App" / "Notary Ticket Missing", where the unsealed bundle had the fatal "Codesign Error" behind the "damaged" dialog. The
PDFium check now fails when either bundle does not verify.

The `.nupkg` (#844): codesign keeps the signature of every non-Mach-O file in `Contents/MacOS` (the managed `.dll`s, `.json`, assets, notices)
in extended attributes (`com.apple.cs.*`), and vpk writes the `.nupkg` with System.IO.Compression, which keeps none. Velopack's macOS updater
(`UpdateMac`: extract to a temp folder, chmod 755, atomic swap of the `.app`) neither re-signs nor verifies, so before #844 a bundle installed
or updated from the package failed `codesign --verify --deep --strict` ("code object is not signed at all ... Contents/MacOS/<x>.dll"); it still
ran. Velopack has the same problem with its own `sq.version` and keeps that file in `Contents/Resources` behind a symlink, since symlinks are sealed as
symlinks and travel in the `.nupkg` as `<name>.__symlink` entries that the updater turns back into links. `pack-studio.sh` now does that for the whole
app: `vpk bundle` builds the `.app`, `packaging/macos/relocate-bundle-data.sh` moves every non-Mach-O file of `Contents/MacOS` to
`Contents/Resources/app` (same relative path) behind a relative symlink and links every Mach-O file back from there, and `vpk pack --packDir <the .app>`
signs and packs it. Both folders thus show the complete app: the .NET host resolves the symlinked `sharplight-studio.dll` / `runtimeconfig.json` to
`Contents/Resources/app` and loads `libhostpolicy` / `libcoreclr` and every other native library from there (a one-way layout, without the links back,
fails with "libhostpolicy.dylib ... not found"). So `AppContext.BaseDirectory` is `Contents/Resources/app/` in the packaged app, while
`Environment.ProcessPath` stays `Contents/MacOS/sharplight-studio`; Velopack's locator (by the process path), `PackageLocation` (walks up to the `.app`)
and the libraries found next to the assemblies (PDFium, FFmpeg, audio, Slang) all work through the links. The Mach-O files stay in `Contents/MacOS`, where
`codesign --deep` signs each in place (what notarization will want). Checked on the Mac mini (vpk 1.2.161): a test app installed from the portable zip
and updated through `UpdateManager` + `UpdateMac` from a local feed verifies after the update (the old layout fails as above); a full Studio pack
passes the PDFium check, whose osx part now also extracts the `.nupkg`'s `lib/app` the way the updater does (no xattrs, `.__symlink` entries to
links), verifies it and runs `--pdf-check` from it, and fails when a bundle's `Contents/MacOS` holds a file that is neither Mach-O nor a symlink; the
published-build smoke (`--smoke`) passes from the relocated bundle.

## CUDA and the provider per GPU

An NVIDIA GPU is listed twice, once by the Vulkan provider and once by the CUDA provider (where the package has it and the driver is usable). The two
entries share one identity (the device UUID: Vulkan writes it as hex, CUDA as a dashed GUID, both are compared without dashes and case), so Studio treats
them as one physical GPU with two providers:

- The device lists (load options, Settings > Engine > Load defaults) show both, told apart by the provider: *NVIDIA RTX ... (Vulkan)* and
  *NVIDIA RTX ... (CUDA)*. A GPU with a single provider is listed as before.
- **Vulkan is the default.** Providers register in the order Vulkan, CPU, CUDA, and the device list puts the entry of the chosen provider first, so the first
  entry, the default device and every load that names no provider run on Vulkan. Discrete GPUs come before integrated ones, so an integrated GPU
  that the Vulkan loader lists first is not the default device (it can still be picked).
- **Settings > Engine > Compute devices** has a picker per GPU: *Automatic* (Vulkan until per-device data says CUDA is faster: `IProviderPerformanceHints`
  is the hook, `NoProviderHints` the current implementation), *Vulkan* or *CUDA*. The choice is saved by GPU identity (`DeviceProviders` in the settings), moves
  the default device to that GPU's entry of the chosen provider, and applies at once to loads that do not pick a device entry themselves. The load options
  of a model can still pick either entry. A model split over all GPUs uses one entry per GPU, all of the first GPU's provider.
- **Fallback.** CUDA is skipped, and Vulkan used, with a note on the GPU's row (and a warning line in `studio.log`), when: the NVIDIA driver supports an
  older CUDA than 13.0 (the PTX of the shipped NVRTC needs driver R580 or newer: "update the NVIDIA driver"); the CUDA provider is unavailable on this
  machine (no `libcuda.so.1` / `nvcuda.dll`, a failed `cuInit`, no GPU of compute capability 7.5 or later), noted on NVIDIA GPUs only; opening the CUDA
  device fails; or a load on CUDA fails (kernel compilation or loading: the model is loaded again on Vulkan and the load panel says so). A failed CUDA is
  not tried again for that GPU until Studio restarts.
- **Memory.** The fit estimates and the device memory list ask the provider in use; the entry of the other provider shows the same memory and opens no
  second context.
- **Precompile.** The library's *Precompile* (and the option after a download) runs the providers' two-stage contract for the CUDA devices as for the
  others: PTX for the GPU's compute capability (needs NVRTC, no GPU), then a cubin from the driver's JIT for the device. The package inspector's
  *Artifacts* tab lists the stages as `provider=cuda`: `kind=ptx` (code tier, target `ptx_<compute capability>`) and `kind=cubin` (binary tier, matched on GPU
  name and CUDA driver version). A package precompiled for CUDA loads on a machine without NVRTC.

## Where things are kept

Everything follows the storage location chosen in *Settings > Storage* (portable, system or custom; the full table per mode and
platform is in [storage.md](storage.md)). `<config>`, `<data>` and `<cache>` are the folders of that location: for example
`~/.config/sharplight`, `~/.local/share/sharplight` and `~/.cache/sharplight` on Linux in system mode, or `data/config`, `data` and
`data/cache` next to the AppImage in portable mode.

| What | Where |
|---|---|
| Settings (`settings.json`), including the download queue, and the optional `starter-models.json` | `<config>/studio` |
| Conversations and statistics (`studio.db`), last-used times of models (`model-usage.json`), Discover's highlights (`discover-highlights.json`) and verified catalog (`verified-models-v2.json`) | `<data>/studio` |
| Inference pages: parameter presets, run history and output files (`pages/<page>/`) | `<data>/studio/pages` |
| Models | The model store: `<data>/models` by default, else the folder chosen on the *Models* card; converted local models go to `converted/` in it by default |
| Compiled kernels, extracted shader sources | `<cache>/artifacts`, `<cache>/shaders`, shared by every tool |
| Logs | `<logs>` (`<data>/logs` in portable and custom mode) |

The mode is known before the settings load. A `sharplight.portable` file next to the package selects portable mode. A pointer file
in the system configuration folder selects a custom folder. `SHARPLIGHT_HOME` overrides both. `SHARPLIGHT_STUDIO_HOME` moves only
Studio's own settings and data into one directory (tests, side-by-side profiles). `SHARPLIGHT_MODELS` and `--models-dir` move only
the models, and `SHARPLIGHT_COMPILATION_CACHE` only the compiled kernels.

"Next to the package" means the file or folder the user sees, never the place the app runs from: for the AppImage the folder of the
`.AppImage` file (`$APPIMAGE`; the read-only image mounted at `$APPDIR` is never used), for the macOS app the folder that contains the
`.app` bundle (not `Contents/MacOS`), for a Velopack install (Windows, portable zip) the install root next to `Update.exe` (not its
`current` folder, which every update replaces), else the folder of the executable (tar.gz). The choice is recorded by the
`sharplight.portable` file in that folder, written when the change is applied, so the next start finds it before reading anything
else. Until Studio restarts, the settings are already saved to the new location (never again to the old one); everything else moves
at the restart. A portable folder that cannot be written (read-only or system-wide installation, a folder that is not writable) is
refused with the reason when it is chosen; if it becomes unwritable later, Studio falls back to the system folders and the Storage
card says so.

When the model store in effect is empty while another store has models, Studio offers once to keep using that store or to move or
copy the models into the new one. The other store can be the system store or the portable store.

## Architecture

- **MVVM.** The app uses CommunityToolkit.Mvvm with compiled bindings. View models only talk to the services in
  `Services/` through interfaces:
  - `IModelRuntime`
  - `IHubService`
  - `IModelLibrary`
  - `IConversationStore`
  - `IStatsStore`
  - `IApiServer`
  - `IDocumentExtractor`
  - `ISystemMonitor`
  - `IPlatformServices`
  - `IPageStorage` (per-page presets, history and output files), `IAudioPlayer` and `IAudioRecorder` (the system's audio programs)
  - `IUpdateService` (the Velopack wrapper, registered through `Microsoft.Extensions.DependencyInjection`)

  Tests run every view model against fakes of these services.
- **Runtime.** `EngineModelRuntime` owns a `ModelHost` (from `Sharplight.Llm.Serving.Hosting`, the same registry the server uses)
  and loads models through the registered providers and importers. Load progress comes from the engine's structured
  `LoadProgress` reports (`LlmLoadOptions.Progress`). Each request holds a lease on its model, so unloading and eviction wait
  for running requests.
- **Server.** `KestrelApiServer` maps the endpoints of `Sharplight.AspNetCore` over that host with `ServeHostModels` on: the audio,
  speech, image and retrieval endpoints look the model up in the host per request (task models are `HostedModelKind.TaskModel` instances
  holding their clients, text embedders `HostedModelKind.Embedding`) and lease it for the request, so loads, unloads, idle unloading and
  the served switch apply without remapping. Chat and API requests to the same model share one engine (a sequential one: one request at a time per session, the rest queue in order).
  Stopping the server leaves the models loaded. Text embedding models are loaded by the runtime with `TaskModelLoader` (kind `text-embedding`)
  (`Sharplight.Hosting`), the same loaders `sharplight serve` uses.

## Tests

`tests/Sharplight.Studio.Tests` covers:
- the pure helpers;
- the SQLite stores and settings;
- the downloads queue (pause, resume, cancel, restore after restart);
- sizing (`SizingTests`, mocked device figures): the candidate contexts and the binary search, a sliding-window model on a 32 GB card
  (32K, the longest context on the GPU and with offload, the Q8_0 saving), CPU expert offload against layer offload, sizing on the CPU,
  the memory watch (a read on open, periodic reads while watched, only changes beyond 64 MiB reported, a read after a load) and the
  panel re-planning when the figures move; the feed's variant ladder with per-variant fits that follow the memory (`FeedCatalogTests`);
  `SizingRealModelTests` sizes Gemma 4 31B Q4_K_M and OLMoE from the files (no device), and with `SHARPLIGHT_STUDIO_GPU_SIZING=1`
  loads Gemma on the first GPU (`SHARPLIGHT_TEST_PROVIDER=cuda`: on CUDA) at 32K f16, 128K f16 and 128K q8_0 and checks that the load holds no more than the estimate;
- fit estimates: the planner (unloading, offload, system memory, split GPUs), the load panel's estimate and suggestions, and the
  download badges;
- the title bar choice (own or system), and Discover's highlights (sections, filtering, the cache and its lifetime) and the
  *Supported only* filter;
- the header-only import check on the header of a Gemma 4 mixture-of-experts GGUF (every tensor of the table, compared with the
  importer on the same header);
- compatibility checks before downloading, on the tiny GGUFs and Hugging Face configs under `~/models` when present (an unmapped
  architecture, an mmproj projector, real quantized tensor tables read from a prefix, synthetic `Q8_K` and
  unknown type ids, quantized checkpoints, ONNX opsets read behind the graph), the result order, the per-quantization badges and the
  library's import errors;
- the `--smoke` runner over a fake feed and runtime (steps, the first failing step, no CPU device, the JSON report);
- update checks and the update dialog: auto and manual checks, up-to-date and failure messages, *Later*, download progress and
  restart (against a fake update service), the feed URL precedence, and a headless render of the dialog;
- conversations: streaming, versions, branches, stop, model switching and concurrent chats;
- the server page, including which models are listed under which endpoint, and a real embedded server over a model host with
  speech, image and embedding models (every endpoint, models loaded after the start, the served switch, a model of another kind);
- chat with voice and pictures over fake task clients (dictation into the prompt, read aloud with streaming playback and without
  markup, the `/image` command stored with the conversation and kept from the language model, regeneration, remembered model
  choices) and the Search page (indexing, ranking, restoring a past search, a model switch, a failing embedder, the chunker, the stored
  index and its incremental updates, BM25 and rank fusion, hybrid mode, highlighting and places, Ask with citations, watching), the
  document parsers (one test per format over generated fixtures, size limits and zip bombs) and, over the real all-MiniLM-L6-v2, a
  generated corpus in seven formats;
- the shared inference blocks (presets saved as JSON and restored, the run queue's one-run-per-model order and cancellation, history and
  gallery persistence with open, export and delete) and the Transcribe and Speak pages over fake task clients (streamed segments, `.txt` /
  `.srt` / `.vtt` export, cancel and failure, microphone, voices, streaming playback, no-player fallback); the Converse page (`ConversePageTests`, over
  `Fakes/FakeSpeechConversation` and the fake microphone stream `Fakes/FakeAudioStream`: live streaming and playback, stop talking, the kept files,
  the lag warning of a slow device, a clip with own sampling restored from the history, failures and a missing microphone);
- a headless render of every page that fails on binding errors;
- `NavigationTests`: every runnable kind opens its page under the expected group and expands it, every page is listed once, the Models tabs
  follow the tab strip, collapsed groups and the folded rail are remembered, and the headless window shows the groups (wide) or the rail
  (narrow) in both themes, with the arrow keys, a collapsed group and a rail flyout (`studio-nav-*.png`);
- `PageScreenshotTests`: one screenshot test per page (and the Search page after a hybrid Ask, with highlighted passages and cited answer), per Models tab and Discover source (Verified, Sharplight feed, Hub search) and per
  Settings tab, in the light and the dark theme at 1440 and 900 px wide, over demo data and a local test feed. Each fails on binding
  errors and on controls that are clipped or painted over their neighbours (`LayoutChecker`) and saves
  `studio-page-<page>-<theme>-<width>.png` to `SHARPLIGHT_STUDIO_SCREENSHOTS` (default `page-screenshots` next to the test binaries).
  There are no golden images; the PNGs are for a human to look at. The `screenshots` job of `studio.yml` runs this class on every push and
  pull request and uploads the PNGs as the artifact `studio-page-screenshots`. Run it locally with
  `dotnet run --project tests/Sharplight.Studio.Tests -c Release -- -class "Sharplight.Studio.Tests.PageScreenshotTests"`;
  `docs/studio-published-test.md` records the round that drove the published AppImage by hand;
- the Sharplight feed over a local test feed (listing, install with dependencies, resume of a partial download, update that keeps the old version
  until the new one verified, a tampered index, manifest and package file, an untrusted root, offline use of the cached listing including an expired
  index, channel switching) and its views (headless render, layout checks at three window sizes, binding errors), plus one test against the live feed that
  installs the whisper-tiny and silero-vad packages, checks the library entry and loads whisper-tiny through the engine (skipped without network);
- the first-run flow: the recommendation (8, 24 and 32 GB of VRAM, a small GPU, CPU only with little and with more memory, offline, disk limits, withdrawn
  and deprecated packages, a missing dependency, the preferences file and its fallback), the welcome view model over a local test feed (detection,
  install of chat and speech with the voice detector, load, new chat with the example, skip, offline with and without a saved listing, a failed install
  that resumes, no GPU, the start page choice, the chat page's *Get a model*), and one test against the live feed that runs the flow with Qwen3-0.6B
  (skipped without network). The welcome page and the chat page without a model are in `PageScreenshotTests` too;
- model management (`ModelMaintenanceTests`, `ModelUsageTests`, `LibraryCleanupViewModelTests`, `StorageViewModelTests`, `ModelUpdateTests`): on real files in temporary
  stores, the usage overview and size breakdown, deletion safety (resident and precompiling models refused, files outside the store kept, nothing outside the
  store removed), partial-download cleanup, cache clearing, artifact removal, the `.slm` export (with and without artifacts) and import round trip, import
  validation of broken files and folders, cancellation without leftovers, last-used tracking, the confirmations and their freed-space text, bulk actions,
  the unused-model suggestion, update all with a failing package, and the periodic check with its badge; `PageScreenshotTests` renders the Storage tab and
  the library with selection, size details and a confirmation;
- the package inspector: every tab of a small package, a view for every section kind the format defines, unknown sections
  listed raw, the linked graph, IR and node selection, the graph layout, and a 100,000-node graph that stays virtualized.

`GgufRealModelTests` takes the GGUF and whisper.cpp files people download (transcribe.cpp whisper GGUF, a whisper.cpp file named
`.gguf`, large-v3-turbo, the SDXL-Turbo GGUF) through library recognition, the runtime and the Transcribe / Image pages, and checks that
FLUX GGUF files are listed as image models and named as not supported yet. `SpeechRealModelTests` loads `ggml-tiny.en.bin` (transcribes `jfk.wav` on the Transcribe page) and OuteTTS with its WavTokenizer
vocoder (speaks on the Speak page) through the real runtime, when the files are on disk. `StudioEndToEndRealTests` drives the chat, Search and server features on real models headlessly (skipped when a model is missing): voice chat
(the microphone path with a fake device delivering `jfk.wav`, whisper-tiny dictation, a Qwen3-0.6B answer, Kokoro reading it aloud), the
voice choice of Qwen3-TTS CustomVoice, `/image` with tiny-random-SD (PNG stored, kept out of the next turn), Search over text files with
all-MiniLM-L6-v2 and reranking with ms-marco-MiniLM-L6-v2, and the embedded server answering transcriptions, speech, image generations,
embeddings and rerank over HTTP. `StudioSpeechPagesRealTests`, `StudioVisionAudioRealTests`, `StudioImageVideoPagesRealTests` and `StudioModelsPageRealTests` do the same for the other inference pages
(all skipped when a model is missing, driven through the view models on the real runtime and the fake audio device, with `jfk.wav` and the COCO picture of two cats and
two remote controls as inputs):
- Audio models of 2026-11-19 (`AudioModelsPageTests`, over fakes: ACE-Step, VibeVoice, CSM, OmniVoice and VibeVoice-ASR are too big for the suite): the diffusion music mode
  and its visible parameters, the ACE-Step / VibeVoice / CSM / OmniVoice folder kinds on small fixture folders, the script speakers and per-speaker voices,
  the CSM turn-by-turn path, the OmniVoice language and design controls, speakers in the Transcribe view and exports, and the licence notices.
  `PageScreenshotTests.AudioModelPage_*` renders these states in both themes and at two sizes.
- Transcribe: whisper-tiny.en, Qwen3-ASR-0.6B and Parakeet; segment timestamps are ordered and inside the recording, and the saved `.srt` / `.vtt` files and the
  gallery copy carry the same cues as the page.
- Speak: Kokoro and Qwen3-TTS CustomVoice; the voice list, playing while generating through the fake speaker, and the WAV export.
- Vision: ViT ranks cat labels first; DETR and RT-DETR find both cats (one left, one right) and a remote, the overlay differs from the input and a higher threshold
  hides objects without a new run; Depth Anything V2 gives a colored map with a real range; SAM2 gives masks of object size; TrOCR reads the printed line.
- Audio: EnCodec and Mimi round trip `jfk.wav` (more codebooks reconstruct better), Silero VAD finds the speech, MusicGen-small makes a short clip.
- Image: seed reuse reproduces a picture, the gallery outlives the page, an input picture makes image to image and a mask makes inpainting. Video: tiny Wan and
  tiny LTX give frames; the MP4 export is checked when the native video layer is installed (skipped otherwise).
- Models: installs the five feed packages (chat, embedding, reranker, speech, voice activity) from the live feed, checks the library kind of each (a chat
  package is never a reranker; a cross-encoder declared `embeddings` by an older package is refined to a reranker because it has a classify graph and no decode
  graph), the kind filter, load and unload through the load panel, and the residency list; a theory checks the inspector's kind for 20 real model folders.
The CUDA provider in Studio: `ProviderSelectionTests` (the selector and the Engine settings view model over fake Vulkan / CUDA / CPU providers: one physical GPU
from two UUID spellings, Automatic is Vulkan, the performance-hint hook, an explicit choice beating it, a driver older than CUDA 13, an unavailable CUDA on NVIDIA and
on other vendors, failover and "not tried again", the picker saving by GPU and the default device following), `CudaRealModelTests` (Qwen3-0.6B loaded and chatting
on the CUDA device of a headless runtime, Vulkan first in the list; and a fake CUDA provider whose device fails to open, which hands the load to the provider behind
it, notes it and is not tried again; skipped without the model or a CUDA device), `PackagingTests` (the project references the CUDA provider for linux-x64,
linux-arm64 and win-x64 only, `StudioCuda` evaluates to true / false for the five runtimes, `packaging/check-cuda.sh` accepts the right file set for the three runtimes,
names each missing file and rejects any CUDA file for osx-arm64 and win-arm64; `SHARPLIGHT_STUDIO_PUBLISH` and `SHARPLIGHT_STUDIO_PUBLISH_RID` point it at a real publish
directory), `PageScreenshotTests.EngineSettings_WithCudaDevices_*` (the Compute devices card with CUDA chosen, with a driver too old, and with CUDA unavailable, both
themes, two sizes).
`RealModelTests` loads two small GGUF models (Qwen3-0.6B, SmolLM2-360M) when they are on disk. It chats with both at once and
calls the embedded server. Set `SHARPLIGHT_STUDIO_SCREENSHOTS` to a directory to save the page screenshots used here. With
`SHARPLIGHT_INSPECTOR_PACKAGES` (a list of `.slm` paths, separated like `PATH`), the inspector renders every tab of those
packages in both themes.

## Limitations

- **Conversion progress.** Conversion during a download reports its log, not a percentage. Precompilation reports kernel counts
  per graph.
- **Fit estimates.** The load panel's estimate is the engine's own, but free memory can change before the load (other
  applications; the figures are read again every 5 seconds while the panel is open). Its activation figure is the engine's upper bound
  for the prompt batch (one logits row for a single-sequence session, 1.1 GiB for Gemma 4 31B at 512 rows, of which a load holds 0.3 GiB on CUDA (#187) and 0.4 GiB on Vulkan (#441); a row per slot and draft
  token with several slots). Download badges are approximate (the file sizes and, where readable, the attention dimensions, not
  the exact graph), except for GGUF variants sized from their fetched header (#666), which get the engine's figures. The feed's memory figures are the single-sequence session's (window rings for sliding-window layers) in packages built
  after #30; older packages carry the plain graph's (a row per position in every cache), which overstates sliding-window models (Gemma 4,
  gpt-oss). With several slots the window layers share a pool sized per slot like the session's rings, so the per-slot figure is close but not exact.
- **KV cache types.** Auto, F16, Q8_0, FP8, Q4_0 and F32 are offered on every device (saved explicit choices stay; settings files without one are Auto); quantized caches have kernels on the CPU, Vulkan and CUDA
  (docs/kv-cache.md), and a cache whose rows are not whole 32-value blocks stays F16 (the panel then shows no saving).
- **Compatibility checks.** They are likely verdicts, not guarantees: a GGUF header that maps can still fail on something only its
  tensor data shows. Quantizations other than the recommended one share the architecture's verdict until they are selected and
  their tensor tables are read. A tensor table beyond 64 MiB from the start of a file is not read (the verdict is *Unknown*). ONNX
  operators are not checked before import.
- **Audio formats and devices.** Microphone and playback depend on a sound server or driver being present
  (see *Microphone and playback*); the real device backends were only tested through the null backend. Speech runs are not counted in the statistics page.
- **Voice, pictures and search.** Dictation transcribes after the recording stops (it does not stream while you speak), the voice
  of read-aloud is the model's default (no voice choice in the chat), pictures in the chat use the model's default size and steps,
  and Search has no OCR (a scanned PDF without a text layer has no passages), reads no legacy formats (`.doc`, `.ppt`, `.xls`, `.odt`)
  and opens a document at its page or line only through VS Code, Okular or Evince. Studio loads text embedding models but not reranking models yet, so `/v1/rerank` is
  mapped but answers only for a reranker on a host that has one. `/v1/audio/speech` answers `wav` and `pcm`, not `mp3`.
- **Title bar.** Studio's own title bar is used on Linux only, where the window manager moves and resizes windows on request.
- **GPU utilisation.** The "Engine busy" chart is the share of time the engines spend stepping, not GPU utilisation read from the
  driver.
