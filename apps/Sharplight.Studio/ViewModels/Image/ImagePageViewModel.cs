using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Studio.Converters;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Gallery;
using Sharplight.Studio.ViewModels.Gallery;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Pages;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;
using Sharplight.Studio.ViewModels.Inference.Parameters;
using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.Image;

/// <summary>
/// The Image page (kind <c>image-generation</c>): a prompt (and negative prompt) goes to the chosen model's
/// <see cref="IImageGenerator"/>; the streaming call reports every denoising step and a live preview. An input image makes the run
/// image to image (with a strength), an input image and a mask make it inpainting. The results are PNG files carrying the prompt and
/// parameters as text metadata; the seed can be reused. Built from the shared inference blocks.
/// </summary>
internal sealed partial class ImagePageViewModel : InferencePageViewModel
{
    private const string ParametersName = "parameters.json";
    private const int PromptTitleLength = 70;

    /// <summary>The decode width of the result thumbnails (ImagePage.axaml).</summary>
    private const int ThumbnailWidth = 144;

    private static readonly ParameterChoice[] s_sizes =
    [
        new("native", "Model default"), new("128x128", "128 × 128"), new("256x256", "256 × 256"), new("384x384", "384 × 384"), new("512x512", "512 × 512"),
        new("512x768", "512 × 768 (portrait)"), new("768x512", "768 × 512 (landscape)"), new("768x768", "768 × 768"), new("1024x1024", "1024 × 1024"),
    ];

    private static readonly ParameterChoice[] s_samplers =
    [
        new("", "Model default"), new(Samplers.Euler, "Euler"), new(Samplers.EulerKarras, "Euler (Karras)"), new(Samplers.EulerAncestral, "Euler ancestral"),
        new(Samplers.Ddim, "DDIM"), new(Samplers.Pndm, "PNDM"), new(Samplers.DpmPlusPlus2M, "DPM++ 2M"), new(Samplers.DpmPlusPlus2MKarras, "DPM++ 2M (Karras)"),
    ];

    private static readonly ParameterChoice[] s_controlEncodings =
    [
        new(ControlEncodingDefaults.ValueOf(ControlImageEncoding.Signed), "Signed (2x − 1, most ControlNets)"),
        new(ControlEncodingDefaults.ValueOf(ControlImageEncoding.HalfByteRange), "Half byte range (SD3.5 Large Canny)"),
    ];

    private const int GenericSteps = 20;
    private const double GenericGuidance = 7.5;

    private ImageParametersFile? _last;

    /// <summary>The model whose distilled defaults (few steps, no guidance) the panel was set to, or null.</summary>
    private string? _distilledDefaultsOf;

    /// <summary>The chosen model whose defaults were read, or null.</summary>
    private ILoadedModel? _defaultsReadFrom;

    /// <summary>The model and ControlNet whose control encoding default the panel was set to (<see cref="UpdateControlEncodingDefault"/>), or null.</summary>
    private string? _controlEncodingDefaultFor;

    private const string MaskHint = "Optional: with an input image, bright areas are regenerated, the rest stays (inpainting).";

    private const string InpaintingControlNetMaskHint =
        "The inpainting ControlNet's mask: bright areas are regenerated from the input image's surroundings, the rest stays. Needed with the input image.";

    /// <param name="services">The services.</param>
    /// <param name="navigator">Moves to the library and Discover.</param>
    public ImagePageViewModel(StudioServices services, INavigator navigator)
        : base(services, navigator, ModelKinds.ImageGeneration, "image", CreateParameters(services))
    {
        Source = new ImageInputViewModel(services.Platform, text => Notice = text, "Input image", "Optional: start from an image (image to image). Drop a file here or choose one.", OnSourceChanged);
        Mask = new ImageInputViewModel(services.Platform, text => Notice = text, "Mask", MaskHint, OnSourceChanged);
        EditImage = new ImageInputViewModel(services.Platform, text => Notice = text, "Image to edit",
            "Edit mode: the prompt is the instruction (for example: make the sky stormy, keep everything else). Drop a picture here or choose one.", OnSourceChanged);
        EditImage2 = new ImageInputViewModel(services.Platform, text => Notice = text, "Second image",
            "Optional: a second picture the instruction can refer to (Picture 2).", OnSourceChanged);
        EditImage3 = new ImageInputViewModel(services.Platform, text => Notice = text, "Third image",
            "Optional: a third picture the instruction can refer to (Picture 3).", OnSourceChanged);
        ControlImage = new ImageInputViewModel(services.Platform, text => Notice = text, "Control image",
            "The ControlNet's guide: an edge map, depth map or pose skeleton, as the ControlNet was trained on (or a photo, then Canny edges). Drop a file here or choose one.",
            OnSourceChanged);
        OnSourceChanged();
        _store = new ImageGalleryStore(services.Pages.GenerationsDirectory("images"));
        Generations = new ImageGalleryViewModel(_store, services.Platform, services.Dispatcher, OpenStored, ReuseStored);
        Loras = new LoraListViewModel(services.Platform, () => _library);
        Loras.Changed += (_, _) => OnAddOnsEdited();
        ControlNet = new ControlNetPickerViewModel(services.Platform, () => _library);
        ControlNet.Changed += (_, _) => OnAddOnsEdited();
        Picker.Models.CollectionChanged += (_, _) => RefreshRefiners();
        RefreshRefiners();
    }

    /// <summary>
    /// The refiners on offer: none, and every other resident image-generation model (the SDXL refiner for the SDXL base: it finishes the
    /// denoising from <c>refinerStart</c> of the schedule on the base's latents).
    /// </summary>
    public ObservableCollection<RefinerChoice> Refiners { get; } = [RefinerChoice.None];

    /// <summary>The chosen refiner (<see cref="RefinerChoice.None"/> for none).</summary>
    [ObservableProperty]
    public partial RefinerChoice SelectedRefiner { get; set; } = RefinerChoice.None;

    /// <summary>Another image-generation model is resident, so a refiner can be chosen.</summary>
    public bool HasRefiners => Refiners.Count > 1;

    partial void OnSelectedRefinerChanged(RefinerChoice value) => Panel.SetVisible("refinerStart", value.Model is not null);

    /// <summary>Lists the resident image-generation models other than the chosen one as refiners, keeping the choice while it is offered.</summary>
    private void RefreshRefiners()
    {
        var chosen = SelectedRefiner.Model;
        var others = Picker.Models.Select(option => option.Model).Where(model => !ReferenceEquals(model, SelectedModel)).ToList();
        Refiners.Clear();
        Refiners.Add(RefinerChoice.None);
        foreach (var model in others)
        {
            Refiners.Add(new RefinerChoice(model.Id, model));
        }

        SelectedRefiner = Refiners.FirstOrDefault(choice => choice.Model is not null && ReferenceEquals(choice.Model, chosen)) ?? RefinerChoice.None;
        Panel.SetVisible("refinerStart", SelectedRefiner.Model is not null);
        OnPropertyChanged(nameof(HasRefiners));
    }

    private IReadOnlyList<LibraryEntry> _library = [];
    private bool _settingLoras;

    /// <summary>The LoRAs of the chosen model: edit them, then apply (the model reloads, the engine merges LoRAs at load).</summary>
    public LoraListViewModel Loras { get; }

    /// <summary>The slots differ from the LoRAs the chosen model is loaded with.</summary>
    public bool LorasPending => SelectedModel is { } model && Loras.Differs(LoraRoles.Adapters(model.Auxiliary));

    /// <summary>The ControlNet of the chosen model: choose another (or none), then apply (the model reloads with it).</summary>
    public ControlNetPickerViewModel ControlNet { get; }

    /// <summary>The chosen ControlNet differs from the one the chosen model is loaded with.</summary>
    public bool ControlNetPending => SelectedModel is { } model && ControlNet.Differs(ControlNetRoles.Of(model.Auxiliary));

    /// <summary>The LoRAs or the ControlNet differ from what the chosen model is loaded with (<see cref="ApplyAddOnsCommand"/> reloads it).</summary>
    public bool AddOnsPending => LorasPending || ControlNetPending;

    /// <summary>The model is being reloaded with other LoRAs or another ControlNet.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(ApplyAddOnsCommand))]
    public partial bool IsReloading { get; set; }

    private void OnAddOnsEdited()
    {
        if (_settingLoras)
        {
            return;
        }

        NotifyAddOnsPending();
    }

    private void NotifyAddOnsPending()
    {
        OnPropertyChanged(nameof(LorasPending));
        OnPropertyChanged(nameof(ControlNetPending));
        OnPropertyChanged(nameof(AddOnsPending));
        ApplyAddOnsCommand.NotifyCanExecuteChanged();
    }

    private bool CanApplyAddOns() => AddOnsPending && !IsReloading && !Queue.IsBusy;

    /// <summary>Reloads the chosen model with the LoRAs of the slots and the chosen ControlNet (the engine merges and attaches them at load).</summary>
    [RelayCommand(CanExecute = nameof(CanApplyAddOns))]
    private async Task ApplyAddOnsAsync()
    {
        if (SelectedModel is not { } model)
        {
            return;
        }

        var kept = ControlNetRoles.Without(LoraRoles.WithoutAdapters(model.Auxiliary));
        var request = new ModelLoadRequest(model.Id, model.Path, model.Settings, Services.Settings.Current.DisabledFeatures,
            Capabilities: model.Capabilities, Kind: model.Kind, RecognitionTasks: model.RecognitionTasks,
            Auxiliary: [.. kept, .. LoraRoles.ToAuxiliary(Loras.Adapters), .. ControlNetRoles.ToAuxiliary(ControlNet.Path)]);
        IsReloading = true;
        Notice = LorasPending && ControlNetPending ? "Reloading the model with the LoRAs and the ControlNet"
            : ControlNetPending ? "Reloading the model with the ControlNet" : "Reloading the model with the LoRAs";
        try
        {
            await Services.Runtime.UnloadAsync(model.Id).ConfigureAwait(false);
            await Services.Runtime.LoadAsync(request, null, CancellationToken.None).ConfigureAwait(false);
            Services.Dispatcher.Post(() => Notice = "");
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            string message = error.GetBaseException().Message;
            Services.Dispatcher.Post(() => Notice = "The model could not be loaded with these add-ons: " + message);
        }
        finally
        {
            Services.Dispatcher.Post(() =>
            {
                IsReloading = false;
                NotifyAddOnsPending();
            });
        }
    }

    private readonly ImageGalleryStore _store;
    private bool _galleryLoaded;

    /// <summary>Every image ever generated (in the data folder of the storage mode), to browse, reuse and delete.</summary>
    public ImageGalleryViewModel Generations { get; }

    /// <summary>The gallery strip below the result is shown.</summary>
    [ObservableProperty]
    public partial bool ShowGallery { get; set; } = true;

    /// <inheritdoc/>
    public override Task ActivateAsync()
    {
        if (!_galleryLoaded)
        {
            _galleryLoaded = true;
            _ = Generations.LoadAsync();
        }

        _ = LoadLibraryAsync();
        return base.ActivateAsync();
    }

    /// <summary>Reads the library on a worker thread for the LoRA files it offers.</summary>
    private async Task LoadLibraryAsync()
    {
        try
        {
            var entries = await Services.Library.ListAsync(CancellationToken.None).ConfigureAwait(false);
            Services.Dispatcher.Post(() =>
            {
                _library = entries;
                Loras.RefreshAvailable();
                ControlNet.RefreshAvailable();
                UpdateControlEncodingDefault();
            });
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // The library cannot be read: LoRA files are added by file instead.
        }
    }

    /// <summary>Shows a stored image large; the file is read and decoded on a worker thread.</summary>
    private void OpenStored(GalleryItemViewModel item)
    {
        var entry = item.Entry;
        _ = Task.Run(() =>
        {
            byte[] png;
            RgbImage image;
            try
            {
                png = _store.ReadPng(entry);
                image = ImageFiles.Decode(png);
                DecodedBitmaps.Prepare(png);
            }
            catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException or NotSupportedException)
            {
                Services.Dispatcher.Post(() => Notice = "The image file could not be read: " + error.Message);
                return;
            }

            Services.Dispatcher.Post(() =>
            {
                if (!ReferenceEquals(Generations.SelectedItem, item))
                {
                    return;
                }

                Notice = "";
                _last = ToParameters(entry);
                Show([new GeneratedImageViewModel(1, png, image, entry.Seed)],
                    $"{entry.Model} · size: {entry.Width} × {entry.Height} · steps: {entry.Steps} · seed: {entry.Seed} · {entry.Created.LocalDateTime:g}");
            });
        });
    }

    private static ImageParametersFile ToParameters(GalleryEntry entry) => new()
    {
        Model = entry.Model,
        Prompt = entry.Prompt,
        NegativePrompt = entry.NegativePrompt,
        Seed = entry.Seed,
        Steps = entry.Steps,
        Guidance = entry.Guidance,
        Sampler = entry.Sampler,
        Width = entry.Width,
        Height = entry.Height,
        Count = 1,
        Options = entry.Options,
    };

    /// <summary>Fills the prompt boxes, the seed and the parameter panel with a stored image's settings, and chooses its model when it is loaded.</summary>
    private void ReuseStored(GalleryEntry entry)
    {
        var values = new Dictionary<string, string>(entry.Options) { ["seed"] = entry.Seed.ToString(CultureInfo.InvariantCulture) };
        Panel.Apply(values);
        Prompt = entry.Prompt;
        NegativePrompt = entry.NegativePrompt;
        if (Services.Runtime.LoadedModels.FirstOrDefault(model => model.Id == entry.Model && model.Kind == ModelKinds.ImageGeneration) is { } model)
        {
            SelectModel(model);
        }

        var notices = new List<string>();
        ReuseLoras(entry, notices);
        ReuseControlNet(entry, notices);
        if (notices.Count == 0 && AddOnsPending && (entry.Loras.Count > 0 || entry.ControlNet.Length > 0))
        {
            notices.Add(LorasPending && ControlNetPending ? "This image used other LoRAs and another ControlNet: press Apply to reload the model with them."
                : ControlNetPending ? "This image used another ControlNet: press Apply to reload the model with it."
                : "This image used other LoRAs: press Apply to reload the model with them.");
        }

        Notice = string.Join(" ", notices);
    }

    /// <summary>Shows a stored image's LoRAs in the slots; when the chosen model has other ones, they apply after the reload (<see cref="ApplyAddOnsCommand"/>).</summary>
    private void ReuseLoras(GalleryEntry entry, List<string> notices)
    {
        var wanted = new List<ModelLora>();
        var missing = new List<string>();
        foreach (var lora in entry.Loras)
        {
            if (lora.Path.Length > 0 && File.Exists(lora.Path))
            {
                wanted.Add(new ModelLora(lora.Path, lora.Scale));
            }
            else
            {
                missing.Add(lora.Name);
            }
        }

        if (entry.Loras.Count == 0 && Loras.Slots.Count == 0)
        {
            return;
        }

        Loras.Set(wanted);
        if (missing.Count > 0)
        {
            notices.Add("LoRA file not found: " + string.Join(", ", missing) + ".");
        }
    }

    /// <summary>
    /// Chooses a stored image's ControlNet (applied after the reload, <see cref="ApplyAddOnsCommand"/>) and puts its stored control image back;
    /// an image made without one clears the control image, so the run is not steered.
    /// </summary>
    private void ReuseControlNet(GalleryEntry entry, List<string> notices)
    {
        if (entry.ControlNet.Length == 0)
        {
            ControlImage.Clear();
            return;
        }

        if (File.Exists(entry.ControlNet) || Directory.Exists(entry.ControlNet))
        {
            ControlNet.Path = entry.ControlNet;
        }
        else
        {
            notices.Add($"ControlNet not found: {(entry.ControlNetName.Length > 0 ? entry.ControlNetName : entry.ControlNet)}.");
        }

        if (entry.ControlImage.Length == 0 && entry.ControlImageName.Length == 0)
        {
            // Made with an inpainting ControlNet: its condition was the input image and mask, there is no control image.
            ControlImage.Clear();
            return;
        }

        string control = entry.ControlImage.Length > 0 ? _store.PathOfControlImage(entry) : "";
        try
        {
            if (control.Length == 0 || !File.Exists(control))
            {
                ControlImage.Clear();
                notices.Add("The control image of this image is no longer in the gallery folder.");
                return;
            }

            var image = ImageFiles.Decode(File.ReadAllBytes(control));
            ControlImage.Set(image, entry.ControlImageName.Length > 0 ? entry.ControlImageName : Path.GetFileName(control));
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidDataException or NotSupportedException)
        {
            ControlImage.Clear();
            notices.Add("The control image could not be read: " + error.Message);
        }
    }

    /// <inheritdoc/>
    public override string Title => "Image";

    /// <inheritdoc/>
    public override string Icon => "IconImage";

    /// <inheritdoc/>
    public override string KindNoun => "image generation";

    /// <summary>The typed parameter panel (maps to <see cref="ImageGenerationOptions"/>).</summary>
    public ParameterPanelViewModel<ImageGenerationOptions> Panel => (ParameterPanelViewModel<ImageGenerationOptions>)Parameters;

    /// <summary>The input image of an image-to-image run.</summary>
    public ImageInputViewModel Source { get; }

    /// <summary>The mask of an inpainting run (used with <see cref="Source"/>).</summary>
    public ImageInputViewModel Mask { get; }

    /// <summary>The picture an editing model changes as the prompt instructs (FLUX.1 Kontext, FLUX.2: a reference image).</summary>
    public ImageInputViewModel EditImage { get; }

    /// <summary>A second reference image of an editing model that takes several (Qwen-Image-Edit-2509 / -2511, FLUX.2).</summary>
    public ImageInputViewModel EditImage2 { get; }

    /// <summary>A third reference image of an editing model that takes several.</summary>
    public ImageInputViewModel EditImage3 { get; }

    /// <summary>The control image of a model loaded with a ControlNet (<see cref="ImageGenerationRequest.Controls"/>).</summary>
    public ImageInputViewModel ControlImage { get; }

    /// <summary>The chosen model has a ControlNet (<see cref="ImageGenerationCapabilities.SupportsControl"/>): the control image and its parameters are shown.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ShowControlImage))]
    public partial bool SupportsControlNet { get; set; }

    /// <summary>
    /// The chosen model's ControlNet is an inpainting ControlNet (<see cref="ImageGenerationCapabilities.SupportsInpaintingControl"/>): it takes the
    /// input image and the mask as its condition, so the control image is hidden and the image-to-image inputs steer it.
    /// </summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ShowControlImage))]
    public partial bool InpaintingControlNet { get; set; }

    /// <summary>The control image input is shown (the model has a ControlNet that takes one, not an inpainting ControlNet).</summary>
    public bool ShowControlImage => SupportsControlNet && !InpaintingControlNet;

    /// <summary>
    /// The chosen model's ControlNet takes VAE latents of the control image and is no inpainting ControlNet
    /// (<see cref="ImageGenerationCapabilities.SupportsControlImageEncoding"/>), so the <c>controlEncoding</c> choice
    /// (<see cref="ControlCondition.Encoding"/>) is offered with a control image.
    /// </summary>
    [ObservableProperty]
    public partial bool SupportsControlEncoding { get; set; }

    /// <summary>The Canny edge map of the control image is being computed.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(CannyCommand))]
    public partial bool IsDetectingEdges { get; set; }

    partial void OnSupportsControlNetChanged(bool value) => OnSourceChanged();

    partial void OnSupportsControlEncodingChanged(bool value) => OnSourceChanged();

    /// <summary>
    /// Sets the <c>controlEncoding</c> default to what the chosen model's ControlNet was trained with (<see cref="ControlEncodingDefaults"/>: by
    /// the ControlNet's name or the catalog install's manifest) and resets the choice to it when the model or ControlNet changed, so a choice
    /// made for one ControlNet does not carry over to another.
    /// </summary>
    private void UpdateControlEncodingDefault()
    {
        if (SelectedModel is not { } model || !SupportsControlEncoding)
        {
            return;
        }

        string? controlNet = ControlNetRoles.Of(model.Auxiliary);
        var modelEntry = _library.FirstOrDefault(entry => string.Equals(entry.Path, model.Path, StringComparison.Ordinal));
        var controlNetEntry = controlNet is null ? null : _library.FirstOrDefault(entry => string.Equals(entry.Path, controlNet, StringComparison.Ordinal));
        var encoding = ControlEncodingDefaults.For(controlNet, modelEntry?.Manifest, controlNetEntry?.Manifest);
        var parameter = Panel.Parameters.OfType<ChoiceParameterViewModel>().Single(candidate => candidate.Key == "controlEncoding");
        string value = ControlEncodingDefaults.ValueOf(encoding);
        string key = $"{model.Id}\n{controlNet}";
        if (key != _controlEncodingDefaultFor)
        {
            _controlEncodingDefaultFor = key;
            parameter.SetDefault(value);
            parameter.Reset();
        }
        else if (parameter.DefaultValue != value)
        {
            // The library was read after the defaults: a catalog install's manifest names the ControlNet.
            parameter.SetDefault(value);
        }
    }

    partial void OnInpaintingControlNetChanged(bool value)
    {
        Mask.Hint = value ? InpaintingControlNetMaskHint : MaskHint;
        OnSourceChanged();
    }

    private bool CanCanny() => ControlImage.HasImage && !IsDetectingEdges;

    /// <summary>
    /// Replaces the control image with its Canny edge map (OpenCV's <c>Canny(image, 100, 200)</c>, as the Canny ControlNets were trained on), so
    /// a photo can steer a Canny ControlNet without an external tool.
    /// </summary>
    [RelayCommand(CanExecute = nameof(CanCanny))]
    private async Task CannyAsync()
    {
        if (ControlImage.Image is not { } image)
        {
            return;
        }

        string name = Path.GetFileNameWithoutExtension(ControlImage.Name);
        IsDetectingEdges = true;
        try
        {
            var edges = await Task.Run(() => CannyEdges.Detect(image)).ConfigureAwait(true);
            ControlImage.Set(edges, $"canny-{(name.Length > 0 ? name : "image")}.png");
        }
        finally
        {
            IsDetectingEdges = false;
        }
    }

    /// <summary>The chosen model takes several reference images: the further edit inputs are shown.</summary>
    [ObservableProperty]
    public partial bool SupportsSeveralEditImages { get; set; }

    /// <summary>
    /// The chosen model is an InstructPix2Pix-style editor (<see cref="ImageGenerationCapabilities.SupportsImageGuidance"/>): the picture goes in as
    /// the request's image (not as a reference image) and the image guidance parameter is shown.
    /// </summary>
    [ObservableProperty]
    public partial bool SupportsImageGuidance { get; set; }

    /// <summary>The chosen model edits images (it takes reference images): the edit input is shown.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsEditing), nameof(ShowImageToImage), nameof(ComparePng))]
    public partial bool SupportsEditing { get; set; }

    /// <summary>The run edits <see cref="EditImage"/> (edit mode): image to image and inpainting do not apply.</summary>
    public bool IsEditing => SupportsEditing && EditImage.HasImage;

    /// <summary>The image-to-image and inpainting inputs are shown (not in edit mode).</summary>
    public bool ShowImageToImage => !IsEditing;

    /// <summary>What the image should show.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(RunCommand))]
    [NotifyPropertyChangedFor(nameof(RunHint))]
    public partial string Prompt { get; set; } = "";

    /// <summary>What the image should not show.</summary>
    [ObservableProperty]
    public partial string NegativePrompt { get; set; } = "";

    /// <summary>Shows the input image beside the result with a divider (image to image and inpainting).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ComparePng))]
    public partial bool CompareWithInput { get; set; }

    /// <summary>The picture the result is compared with, or null.</summary>
    public byte[]? ComparePng => !CompareWithInput ? null : IsEditing ? EditImage.Preview : Source.HasImage ? Source.Preview : null;

    /// <summary>The page is generating (a run is queued or running).</summary>
    public bool IsGenerating => Queue.IsBusy;

    /// <summary>The images of the last result.</summary>
    public ObservableCollection<GeneratedImageViewModel> Images { get; } = [];

    /// <summary>The image shown large.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasResult), nameof(ShowPreview), nameof(ShowPlaceholder), nameof(CanReuseSeed), nameof(SelectedPng))]
    public partial GeneratedImageViewModel? SelectedImage { get; set; }

    /// <summary>The shown image's PNG, or null.</summary>
    public byte[]? SelectedPng => SelectedImage?.Png;

    /// <summary>The live preview of the image being generated (at latent resolution), as PNG, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ShowPreview), nameof(ShowPlaceholder))]
    public partial byte[]? PreviewPng { get; set; }

    /// <summary>The step the run is at, or empty.</summary>
    [ObservableProperty]
    public partial string StepText { get; set; } = "";

    /// <summary>The settings and the time of the last result.</summary>
    [ObservableProperty]
    public partial string ResultSummary { get; set; } = "";

    /// <summary>There is a result to show.</summary>
    public bool HasResult => SelectedImage is not null;

    /// <summary>The preview of a running generation is shown.</summary>
    public bool ShowPreview => PreviewPng is not null && IsGenerating;

    /// <summary>Nothing is shown yet.</summary>
    public bool ShowPlaceholder => !HasResult && !ShowPreview;

    /// <summary>The result has several images, so the thumbnails are listed.</summary>
    public bool HasSeveral => Images.Count > 1;

    /// <summary>The selected image's seed can be taken over.</summary>
    public bool CanReuseSeed => SelectedImage is not null;

    /// <summary>The run is steered by the ControlNet through a control image (the model has one that takes it and a control image is chosen).</summary>
    public bool UsesControlImage => ShowControlImage && ControlImage.HasImage;

    /// <summary>
    /// The run inpaints with the model's inpainting ControlNet (<see cref="InpaintingControlNet"/>): an input image and a mask are chosen, they
    /// are the ControlNet's condition and the run starts from noise.
    /// </summary>
    public bool UsesInpaintingControlNet => SupportsControlNet && InpaintingControlNet && !IsEditing && Source.HasImage && Mask.HasImage;

    /// <summary>The ControlNet steers the run (a control image, or the image and mask of an inpainting ControlNet).</summary>
    public bool UsesControlNet => UsesControlImage || UsesInpaintingControlNet;

    /// <summary>The run is image to image or inpainting (an input image is chosen).</summary>
    public bool UsesInputImage => Source.HasImage;

    /// <summary>Why <see cref="RunCommand"/> cannot run, for the hint under the button; empty when it can.</summary>
    public string RunHint => !HasModel ? "Load an image generation model first." : Prompt.Trim().Length == 0 ? "Type a prompt first." : "";

    /// <inheritdoc/>
    protected override void OnModelChanged(ILoadedModel? model)
    {
        if (!ReferenceEquals(model, _defaultsReadFrom))
        {
            // Known once the model's defaults are read (it is resident).
            SupportsEditing = false;
            SupportsSeveralEditImages = false;
            SupportsImageGuidance = false;
            SupportsControlNet = false;
            InpaintingControlNet = false;
            SupportsControlEncoding = false;
        }

        OnPropertyChanged(nameof(RunHint));
        RunCommand.NotifyCanExecuteChanged();
        RefreshRefiners();
        if (model is not null)
        {
            _settingLoras = true;
            try
            {
                Loras.Set(LoraRoles.Adapters(model.Auxiliary));
                ControlNet.Path = ControlNetRoles.Of(model.Auxiliary) ?? "";
            }
            finally
            {
                _settingLoras = false;
            }

            NotifyAddOnsPending();
        }

        _defaultsReadFrom = null;
        ReadModelDefaults(model);
    }

    /// <inheritdoc/>
    protected override void OnModelStateChanged(ILoadedModel model) => ReadModelDefaults(model);

    /// <summary>Reads the defaults of a chosen model once it is resident, once per choice (reading leases the model).</summary>
    private void ReadModelDefaults(ILoadedModel? model)
    {
        if (model is { Kind: ModelKinds.ImageGeneration, State: ResidentState.Ready or ResidentState.Busy } && !ReferenceEquals(_defaultsReadFrom, model))
        {
            _defaultsReadFrom = model;
            ModelDefaults = ApplyModelDefaultsAsync(model);
        }
    }

    /// <summary>The latest reading of a model's defaults (for tests).</summary>
    internal Task ModelDefaults { get; private set; } = Task.CompletedTask;

    /// <summary>
    /// Sets steps, guidance and sampler to a distilled model's defaults (SDXL-Turbo, FLUX.1-schnell: 4 steps without guidance; FLUX.1-dev:
    /// 28 steps with its embedded guidance 3.5), since the usual 20 steps
    /// with guidance 7.5 spoil its pictures; switching back to a regular model restores the usual values. Regular models keep what the
    /// user chose.
    /// </summary>
    private async Task ApplyModelDefaultsAsync(ILoadedModel model)
    {
        ImageGenerationDefaults defaults;
        ImageGenerationCapabilities capabilities;
        try
        {
            using var lease = await model.AcquireClientAsync<IImageGenerator>(CancellationToken.None).ConfigureAwait(false);
            defaults = lease.Client.Defaults;
            capabilities = lease.Client.Capabilities;
        }
        catch (Exception error) when (error is InvalidOperationException or NotSupportedException or ObjectDisposedException)
        {
            return;
        }

        bool distilled = defaults.GuidanceScale <= 1f || !capabilities.SupportsClassifierFreeGuidance;
        Services.Dispatcher.Post(() =>
        {
            if (SelectedModel?.Id != model.Id)
            {
                return;
            }

            SupportsEditing = capabilities.MaxReferenceImages > 0 || capabilities.SupportsImageGuidance;
            SupportsSeveralEditImages = capabilities.MaxReferenceImages > 1;
            SupportsImageGuidance = capabilities.SupportsImageGuidance;
            SupportsControlNet = capabilities.SupportsControl;
            InpaintingControlNet = capabilities.SupportsControl && capabilities.SupportsInpaintingControl;
            SupportsControlEncoding = capabilities.SupportsControlImageEncoding;
            Panel.Parameters.OfType<ChoiceParameterViewModel>().Single(parameter => parameter.Key == "size")
                .SetChoices(SizeChoices(capabilities.SizeMultiple, defaults.Width, defaults.Height));
            UpdateControlEncodingDefault();
            Panel.SetVisible("imageGuidance", SupportsImageGuidance);
            if (SupportsImageGuidance)
            {
                Panel.Apply(new Dictionary<string, string> { ["imageGuidance"] = defaults.ImageGuidanceScale.ToString(CultureInfo.InvariantCulture) });
            }

            OnSourceChanged();

            if (distilled)
            {
                Panel.Apply(new Dictionary<string, string>
                {
                    ["steps"] = defaults.Steps.ToString(CultureInfo.InvariantCulture),
                    ["guidance"] = defaults.GuidanceScale.ToString(CultureInfo.InvariantCulture),
                    ["sampler"] = "",
                });
                _distilledDefaultsOf = model.Id;
                Notice = defaults.GuidanceScale <= 1f
                    ? $"{model.Id} is a distilled model: set to its defaults, {defaults.Steps} steps without guidance."
                    : $"{model.Id} is a guidance-distilled model: set to its defaults, {defaults.Steps} steps, guidance {defaults.GuidanceScale.ToString(CultureInfo.InvariantCulture)}.";
            }
            else if (_distilledDefaultsOf is not null)
            {
                Panel.Apply(new Dictionary<string, string>
                {
                    ["steps"] = GenericSteps.ToString(CultureInfo.InvariantCulture),
                    ["guidance"] = GenericGuidance.ToString(CultureInfo.InvariantCulture),
                });
                _distilledDefaultsOf = null;
                Notice = "";
            }
        });
    }

    /// <summary>
    /// The size choices for a model (#2302): the model's default, labelled with its size, and the fixed sizes that are multiples of the model's
    /// <see cref="ImageGenerationCapabilities.SizeMultiple"/> (every one when it is 0, i.e. not known), so a size the model refuses with an
    /// <see cref="ArgumentException"/> is never offered. A chosen size the model does not take falls back to the model's default.
    /// </summary>
    /// <param name="multiple">What the model's width and height must be a multiple of; 0 = not known.</param>
    /// <param name="width">The model's default width; 0 = not known.</param>
    /// <param name="height">The model's default height; 0 = not known.</param>
    internal static IReadOnlyList<ParameterChoice> SizeChoices(int multiple, int width, int height)
    {
        var choices = new List<ParameterChoice>(s_sizes.Length)
        {
            width > 0 && height > 0 ? new("native", $"Model default ({width} × {height})") : s_sizes[0],
        };
        foreach (var choice in s_sizes.Skip(1))
        {
            if (multiple <= 0 || (choice.Value.Split('x') is [var w, var h] && int.Parse(w, CultureInfo.InvariantCulture) % multiple == 0
                && int.Parse(h, CultureInfo.InvariantCulture) % multiple == 0))
            {
                choices.Add(choice);
            }
        }

        return choices;
    }

    /// <inheritdoc/>
    protected override void OnBusyChanged()
    {
        OnPropertyChanged(nameof(IsGenerating));
        OnPropertyChanged(nameof(ShowPreview));
        OnPropertyChanged(nameof(ShowPlaceholder));
        RunCommand.NotifyCanExecuteChanged();
        ApplyAddOnsCommand.NotifyCanExecuteChanged();
    }

    /// <inheritdoc/>
    protected override void Restore(RunRecord record)
    {
        string parametersPath = Archive.PathOf(record, ParametersName);
        if (!File.Exists(parametersPath))
        {
            Notice = "The stored images are gone.";
            return;
        }

        var file = PageJson.Read(parametersPath, StudioJsonContext.Default.ImageParametersFile);
        var shown = new List<GeneratedImageViewModel>();
        foreach (string name in record.Files.Where(name => name.StartsWith("image-", StringComparison.Ordinal) && name.EndsWith(".png", StringComparison.Ordinal)))
        {
            string path = Archive.PathOf(record, name);
            if (File.Exists(path))
            {
                byte[] png = File.ReadAllBytes(path);
                shown.Add(new GeneratedImageViewModel(shown.Count + 1, png, ImageFiles.Decode(png), file.Seed + shown.Count));
            }
        }

        if (shown.Count == 0)
        {
            Notice = "The stored images are gone.";
            return;
        }

        Notice = "";
        Panel.Apply(file.Options.Count > 0 ? file.Options : record.Options);
        Prompt = file.Prompt;
        NegativePrompt = file.NegativePrompt;
        _last = file;
        Show(shown, string.Join(" · ", record.Metadata.Select(pair => $"{pair.Key}: {pair.Value}")));
    }

    private void OnSourceChanged()
    {
        // An inpainting ControlNet's run starts from noise: the strength does not apply.
        Panel.SetVisible("strength", Source.HasImage && !IsEditing && !UsesInpaintingControlNet);
        Panel.SetVisible("imageGuidance", SupportsImageGuidance);
        bool controlled = UsesControlNet;
        Panel.SetVisible("controlScale", controlled);
        Panel.SetVisible("controlStart", controlled);
        Panel.SetVisible("controlEnd", controlled);
        Panel.SetVisible("controlEncoding", UsesControlImage && SupportsControlEncoding);
        CannyCommand.NotifyCanExecuteChanged();
        OnPropertyChanged(nameof(UsesControlImage));
        OnPropertyChanged(nameof(UsesInpaintingControlNet));
        OnPropertyChanged(nameof(UsesControlNet));
        OnPropertyChanged(nameof(UsesInputImage));
        OnPropertyChanged(nameof(IsEditing));
        OnPropertyChanged(nameof(ShowImageToImage));
        OnPropertyChanged(nameof(ComparePng));
    }

    private bool CanRun() => HasModel && Prompt.Trim().Length > 0;

    /// <summary>Generates the images with the chosen model and the current parameters.</summary>
    [RelayCommand(CanExecute = nameof(CanRun))]
    private void Run()
    {
        if (!SeedParser.TryRead(Panel.GetText("seed"), out long? seed))
        {
            Notice = "The seed must be a whole number (leave it empty for a random one).";
            return;
        }

        var model = SelectedModel!;
        var options = Panel.Options;
        var values = Panel.Snapshot();
        bool editing = IsEditing;
        // A control image is the condition of a regular ControlNet; an inpainting ControlNet takes the input image and mask, and one condition
        // repeating that same image instance carries its scale and step range.
        bool inpaintingControl = !UsesControlImage && UsesInpaintingControlNet;
        var controlSource = UsesControlImage ? ControlImage.Image : inpaintingControl ? Source.Image : null;
        var control = controlSource is not null
            ? new ControlCondition(controlSource)
            {
                Scale = (float)Panel.GetNumber("controlScale"),
                Start = (float)Panel.GetNumber("controlStart"),
                End = (float)Panel.GetNumber("controlEnd"),
                Encoding = UsesControlImage && SupportsControlEncoding ? ControlEncodingDefaults.Parse(Panel.GetChoice("controlEncoding")) : null,
            }
            : null;
        if (control?.Encoding is null)
        {
            values.Remove("controlEncoding");
        }

        if (control is null)
        {
            values.Remove("controlScale");
            values.Remove("controlStart");
            values.Remove("controlEnd");
        }
        else if (control.Start >= control.End)
        {
            Notice = "The ControlNet's start must come before its end.";
            return;
        }

        if (editing)
        {
            // An edit keeps the picture's size (rounded to what the model takes).
            options = options with { Width = null, Height = null };
        }

        var plan = new GenerationPlan(Prompt.Trim(), NegativePrompt.Trim(), options, seed, editing ? null : Source.Image,
            !editing && Source.Image is not null ? Mask.Image : null, (float)Panel.GetNumber("strength"), values, Panel.GetBool("preview"),
            editing ? EditImage.Image : null, editing && SupportsSeveralEditImages ? [EditImage2.Image, EditImage3.Image] : [], SupportsImageGuidance,
            editing ? null : SelectedRefiner.Model, control, control is not null ? ControlNetRoles.Of(model.Auxiliary) ?? ControlNet.Path : null,
            inpaintingControl || control is null ? "" : ControlImage.Name, inpaintingControl);
        if (plan.Refiner is { } refiner)
        {
            values["refiner"] = refiner.Id;
        }

        string title = plan.Prompt.Length > PromptTitleLength ? plan.Prompt[..PromptTitleLength] + "…" : plan.Prompt;
        Panel.Persist();
        Notice = "";
        StepText = "";
        PreviewPng = null;
        Queue.Enqueue(title, model.Id, context => GenerateAsync(model, plan, title, context));
        OnPropertyChanged(nameof(IsGenerating));
        RunCommand.NotifyCanExecuteChanged();
    }

    private async Task GenerateAsync(ILoadedModel model, GenerationPlan plan, string title, RunContext context)
    {
        var watch = Stopwatch.StartNew();
        ImageGenerationResult? result = null;
        RunOutcome outcome = RunOutcome.Completed;
        string? error = null;
        var display = new StepDisplay(Services.Dispatcher, ShowStep);
        try
        {
            context.Report(null, "Loading the model");
            using var lease = await model.AcquireClientAsync<IImageGenerator>(context.CancellationToken).ConfigureAwait(false);
            // The refiner finishes the denoising on the chosen model's latents (the SDXL refiner after the SDXL base).
            using var refinerLease = plan.Refiner is null ? null : await plan.Refiner.AcquireClientAsync<IImageGenerator>(context.CancellationToken).ConfigureAwait(false);
            var generator = refinerLease is null ? lease.Client : lease.Client.WithRefiner(refinerLease.Client);
            var request = new ImageGenerationRequest
            {
                Prompt = plan.Prompt,
                NegativePrompt = plan.NegativePrompt.Length > 0 ? plan.NegativePrompt : null,
                // InstructPix2Pix-style models take the picture as the request's image, reference-image editors as reference images.
                Image = plan.InstructEdit && plan.Edit is not null ? plan.Edit : plan.Image,
                Strength = plan.Strength,
                Mask = plan.Mask,
                ReferenceImages = plan.Edit is null || plan.InstructEdit ? null : [plan.Edit, .. plan.MoreEdits?.OfType<RgbImage>() ?? []],
                Controls = plan.Control is null ? null : [plan.Control],
            };
            var options = plan.Options with
            {
                Seed = plan.Seed,
                PreviewInterval = plan.Preview ? Math.Max(1, (plan.Options.Steps ?? 20) / 10) : 0,
                RefinerStart = refinerLease is null ? null : plan.Options.RefinerStart,
            };
            context.Report(0, "Starting");
            await foreach (var update in generator.GenerateStreamingAsync(request, options, context.CancellationToken).ConfigureAwait(false))
            {
                string step = $"Step {update.Step} of {update.TotalSteps}";
                context.Report(update.TotalSteps > 0 ? (double)update.Step / update.TotalSteps : null, step);
                display.Report(step, update.Preview);
                result = update.Result ?? result;
            }

            display.Flush();
        }
        catch (OperationCanceledException)
        {
            outcome = RunOutcome.Cancelled;
        }
        catch (Exception failure) when (failure is not OutOfMemoryException)
        {
            outcome = RunOutcome.Failed;
            error = failure.GetBaseException().Message;
        }
        finally
        {
            display.Dispose();
        }

        double seconds = watch.Elapsed.TotalSeconds;
        if (outcome == RunOutcome.Completed && result is null)
        {
            outcome = RunOutcome.Failed;
            error = "The model returned no image.";
        }

        if (outcome != RunOutcome.Completed)
        {
            Services.Dispatcher.Post(() =>
            {
                PreviewPng = null;
                StepText = "";
            });
            if (outcome == RunOutcome.Failed)
            {
                Services.Dispatcher.Post(() => Notice = error!);
                Archived(NewRecord(title, model, plan, outcome, seconds, error, null, [], []));
                throw new InvalidOperationException(error);
            }

            throw new OperationCanceledException(context.CancellationToken);
        }

        var finished = result!;
        var first = finished.Images[0];
        var file = new ImageParametersFile
        {
            Model = model.Id,
            Prompt = plan.Prompt,
            NegativePrompt = plan.NegativePrompt,
            Seed = finished.Seed,
            Steps = plan.Options.Steps ?? 0,
            Guidance = plan.Options.GuidanceScale ?? 0,
            Sampler = plan.Options.Sampler ?? "",
            Width = first.Width,
            Height = first.Height,
            Strength = plan.Image is null ? null : plan.Strength,
            Inpainting = plan.Image is not null && plan.Mask is not null,
            Count = finished.Images.Count,
            Options = new Dictionary<string, string>(plan.Values) { ["seed"] = finished.Seed.ToString(CultureInfo.InvariantCulture) },
        };
        var shown = new List<GeneratedImageViewModel>();
        var files = new Dictionary<string, byte[]>();
        var stored = new List<GalleryEntry>();
        var loras = LoraRoles.Adapters(model.Auxiliary);
        byte[]? controlPng = plan.ControlImage is null ? null : ImageFiles.ToPng(plan.ControlImage);
        for (int i = 0; i < finished.Images.Count; i++)
        {
            var image = finished.Images[i];
            byte[] png = PngMetadata.Embed(ImageFiles.ToPng(image), Metadata(file, finished.Seed + i, plan));
            DecodedBitmaps.Prepare(png);
            DecodedBitmaps.Prepare(png, ThumbnailWidth);
            var item = new GeneratedImageViewModel(i + 1, png, image, finished.Seed + i);
            shown.Add(item);
            files[item.FileName] = png;
            stored.Add(StoreInGallery(file, image, png, finished.Seed + i, seconds, loras, plan, controlPng));
        }

        files[ParametersName] = JsonSerializer.SerializeToUtf8Bytes(file, StudioJsonContext.Default.ImageParametersFile);
        var metadata = new Dictionary<string, string>
        {
            ["size"] = $"{first.Width} × {first.Height}",
            ["steps"] = file.Steps.ToString(CultureInfo.InvariantCulture),
            ["seed"] = file.Seed.ToString(CultureInfo.InvariantCulture),
            ["time"] = $"{seconds:0.0} s",
        };
        if (file.Sampler.Length > 0)
        {
            metadata["sampler"] = file.Sampler;
        }

        if (loras.Count > 0)
        {
            metadata["loras"] = string.Join(", ", loras.Select(lora => $"{lora.Name} @ {lora.Scale.ToString("0.##", CultureInfo.InvariantCulture)}"));
        }

        if (plan.Control is { } usedControl)
        {
            string scale = (usedControl.Scale ?? 1f).ToString("0.##", CultureInfo.InvariantCulture);
            string range = (usedControl.Start ?? 0f) > 0f || (usedControl.End ?? 1f) < 1f
                ? $" from {(usedControl.Start ?? 0f).ToString("0.##", CultureInfo.InvariantCulture)} to {(usedControl.End ?? 1f).ToString("0.##", CultureInfo.InvariantCulture)}"
                : "";
            string encoding = usedControl.Encoding is ControlImageEncoding.HalfByteRange ? " (half byte range)" : "";
            metadata["controlnet"] = $"{plan.ControlNetName} @ {scale}{range}{encoding}";
        }

        if (plan.Refiner is { } usedRefiner)
        {
            metadata["refiner"] = $"{usedRefiner.Id} from {(plan.Options.RefinerStart ?? ImageGenerationOptions.DefaultRefinerStart).ToString("0.##", CultureInfo.InvariantCulture)}";
        }

        if (file.Inpainting)
        {
            metadata["mode"] = "inpainting";
        }
        else if (plan.Image is not null)
        {
            metadata["mode"] = "image to image";
        }

        if (shown.Count > 1)
        {
            metadata["images"] = shown.Count.ToString(CultureInfo.InvariantCulture);
        }

        string summary = string.Join(" · ", metadata.Select(pair => $"{pair.Key}: {pair.Value}"));
        Services.Dispatcher.Post(() =>
        {
            _last = file;
            Show(shown, summary);
            foreach (var entry in stored.Where(entry => entry.File.Length > 0))
            {
                Generations.Add(entry);
            }
        });
        Archived(NewRecord(title, model, plan, outcome, seconds, null, file, [.. shown.Select(item => item.FileName), ParametersName], metadata), files);
    }

    /// <summary>Writes one image and its sidecar into the gallery folder (on the worker thread); a full disk must not lose the result.</summary>
    private GalleryEntry StoreInGallery(ImageParametersFile file, RgbImage image, byte[] png, long seed, double seconds,
        IReadOnlyList<ModelLora> loras, GenerationPlan plan, byte[]? controlPng)
    {
        var entry = new GalleryEntry
        {
            Id = ImageGalleryStore.NewId(),
            Model = file.Model,
            Prompt = file.Prompt,
            NegativePrompt = file.NegativePrompt,
            Seed = seed,
            Steps = file.Steps,
            Guidance = file.Guidance,
            Width = image.Width,
            Height = image.Height,
            Sampler = file.Sampler,
            Loras = [.. loras.Select(lora => new GalleryLora { Name = lora.Name, Scale = lora.Scale, Path = lora.Path })],
            ControlNet = plan.ControlNetPath ?? "",
            ControlNetName = plan.ControlNetName,
            ControlImageName = plan.ControlImage is null ? "" : plan.ControlImageName,
            Seconds = Math.Round(seconds, 2),
            Options = new Dictionary<string, string>(file.Options) { ["seed"] = seed.ToString(CultureInfo.InvariantCulture) },
        };
        try
        {
            return _store.Add(entry, png, controlImage: controlPng);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Services.Dispatcher.Post(() => Notice = "The image could not be added to the gallery: " + error.Message);
            return entry with { File = "" };
        }
    }

    private RunRecord NewRecord(string title, ILoadedModel model, GenerationPlan plan, RunOutcome outcome, double seconds, string? error, ImageParametersFile? file,
        List<string> fileNames, Dictionary<string, string> metadata)
    {
        var input = new Dictionary<string, string> { ["prompt"] = plan.Prompt };
        if (plan.NegativePrompt.Length > 0)
        {
            input["negative prompt"] = plan.NegativePrompt;
        }

        if (plan.Image is not null)
        {
            input["input image"] = $"{plan.Image.Width} × {plan.Image.Height}";
        }

        if (plan.ControlImage is { } controlImage)
        {
            input["control image"] = $"{controlImage.Width} × {controlImage.Height}";
        }

        return new RunRecord
        {
            Id = PageArchive.NewId(),
            Title = title,
            Model = model.Id,
            Outcome = outcome,
            Seconds = seconds,
            Error = error,
            Input = input,
            Options = file?.Options ?? plan.Values,
            Metadata = metadata,
            Preview = plan.NegativePrompt.Length > 0 ? $"Without: {plan.NegativePrompt}" : null,
            Files = fileNames,
        };
    }

    private static IEnumerable<KeyValuePair<string, string>> Metadata(ImageParametersFile file, long seed, GenerationPlan? plan = null)
    {
        var text = new StringBuilder(file.Prompt);
        if (file.NegativePrompt.Length > 0)
        {
            text.Append("\nNegative prompt: ").Append(file.NegativePrompt);
        }

        text.Append("\nSteps: ").Append(file.Steps.ToString(CultureInfo.InvariantCulture))
            .Append(", Sampler: ").Append(file.Sampler.Length > 0 ? file.Sampler : "default")
            .Append(", CFG scale: ").Append(file.Guidance.ToString("0.0#", CultureInfo.InvariantCulture))
            .Append(", Seed: ").Append(seed.ToString(CultureInfo.InvariantCulture))
            .Append(", Size: ").Append(file.Width.ToString(CultureInfo.InvariantCulture)).Append('x').Append(file.Height.ToString(CultureInfo.InvariantCulture))
            .Append(", Model: ").Append(file.Model);
        if (file.Strength is { } strength)
        {
            text.Append(", Denoising strength: ").Append(strength.ToString("0.0#", CultureInfo.InvariantCulture));
        }

        if (plan?.Control is { } unit)
        {
            // As A1111's ControlNet extension writes its units (only the fields Sharplight has).
            text.Append(", ControlNet 0: \"Model: ").Append(plan.ControlNetName)
                .Append(", Weight: ").Append((unit.Scale ?? 1f).ToString("0.##", CultureInfo.InvariantCulture))
                .Append(", Guidance Start: ").Append((unit.Start ?? 0f).ToString("0.##", CultureInfo.InvariantCulture))
                .Append(", Guidance End: ").Append((unit.End ?? 1f).ToString("0.##", CultureInfo.InvariantCulture))
                .Append('"');
        }

        yield return new("parameters", text.ToString());
        yield return new("Prompt", file.Prompt);
        if (file.NegativePrompt.Length > 0)
        {
            yield return new("Negative prompt", file.NegativePrompt);
        }

        yield return new("Seed", seed.ToString(CultureInfo.InvariantCulture));
        yield return new("Steps", file.Steps.ToString(CultureInfo.InvariantCulture));
        yield return new("Guidance", file.Guidance.ToString("0.0#", CultureInfo.InvariantCulture));
        yield return new("Sampler", file.Sampler);
        yield return new("Size", $"{file.Width}x{file.Height}");
        yield return new("Model", file.Model);
        yield return new("Software", "Sharplight Studio");
    }

    private void ShowStep(string step, byte[]? previewPng)
    {
        StepText = step;
        if (previewPng is not null)
        {
            PreviewPng = previewPng;
        }
    }

    private void Show(List<GeneratedImageViewModel> images, string summary)
    {
        Images.Clear();
        foreach (var image in images)
        {
            Images.Add(image);
        }

        PreviewPng = null;
        StepText = "";
        ResultSummary = summary;
        SelectedImage = images.Count > 0 ? images[0] : null;
        OnPropertyChanged(nameof(HasSeveral));
    }

    /// <summary>Saves the shown image (with its metadata) where the user chooses.</summary>
    [RelayCommand]
    private async Task SaveImageAsync()
    {
        if (SelectedImage is { } image)
        {
            await Exporter.SaveAsync(Services.Platform, "Save image", $"sharplight-{image.Seed}.png", image.Png);
        }
    }

    /// <summary>Puts the shown image's seed into the parameters, so the next run starts from the same noise.</summary>
    [RelayCommand]
    private void ReuseSeed()
    {
        if (SelectedImage is { } image)
        {
            Panel.Parameters.OfType<TextParameterViewModel>().First(parameter => parameter.Key == "seed").Value = image.Seed.ToString(CultureInfo.InvariantCulture);
        }
    }

    /// <summary>Takes the shown image as the input image of the next run.</summary>
    [RelayCommand]
    private void UseAsInput()
    {
        if (SelectedImage is { } image)
        {
            Source.Set(image.Image, $"image-{image.Seed}.png");
        }
    }

    /// <summary>Takes the prompt and negative prompt of the shown result back into the boxes.</summary>
    [RelayCommand]
    private void ReusePrompt()
    {
        if (_last is { } file)
        {
            Prompt = file.Prompt;
            NegativePrompt = file.NegativePrompt;
        }
    }

    /// <summary>Cancels the queued and running generations.</summary>
    [RelayCommand]
    private void Cancel() => Queue.CancelAll();

    private static ParameterPanelViewModel<ImageGenerationOptions> CreateParameters(StudioServices services)
    {
        ParameterViewModel[] parameters =
        [
            new ChoiceParameterViewModel("size", "Size", "Pixels per side; the model's own size gives the best pictures, other sizes rebuild the model once.", s_sizes),
            new NumberParameterViewModel("steps", "Steps", "Denoising steps: more are slower and finer.", 1, 100, 1, GenericSteps),
            new NumberParameterViewModel("guidance", "Guidance", "How closely the picture follows the prompt (classifier-free guidance); distilled models ignore it.", 0, 20, 0.5, GenericGuidance),
            new ChoiceParameterViewModel("sampler", "Sampler", "The scheduler that steps the noise away.", s_samplers),
            new NumberParameterViewModel("imageGuidance", "Image guidance", "Instruction editing: how closely the result follows the picture (1: not at all, higher: closer).", 1, 3, 0.1, 1.5),
            new NumberParameterViewModel("strength", "Strength", "Image to image: how much of the input image is replaced (1 ignores it).", 0.05, 1, 0.05, 0.75),
            new NumberParameterViewModel("refinerStart", "Refiner switch", "With a refiner: the share of the noise schedule the model runs before the refiner takes over (0.8: the last fifth is refined).",
                0.5, 0.95, 0.05, ImageGenerationOptions.DefaultRefinerStart),
            new NumberParameterViewModel("controlScale", "Control scale", "With a ControlNet: how strongly the control image steers the picture (1 as trained, 0 not at all).", 0, 2, 0.05, 1),
            new NumberParameterViewModel("controlStart", "Control start", "With a ControlNet: the share of the steps after which the control image starts to apply (0: from the first step).", 0, 0.95, 0.05, 0),
            new NumberParameterViewModel("controlEnd", "Control end", "With a ControlNet: the share of the steps after which the control image stops applying (1: to the last step; lower values leave the details free).", 0.05, 1, 0.05, 1),
            new ChoiceParameterViewModel("controlEncoding", "Control encoding",
                "With a ControlNet on VAE latents (SD3.5, FLUX.1): how the control image goes into the VAE, as the ControlNet was trained. SD3.5 Large Canny needs half byte range, the rest signed.",
                s_controlEncodings),
            new TextParameterViewModel("seed", "Seed", "Empty picks a random seed; a number repeats the picture.", "Random"),
            new NumberParameterViewModel("count", "Images", "How many pictures to make (seeds follow each other).", 1, 8, 1, 1),
            new BoolParameterViewModel("preview", "Live preview", "Show the picture taking shape while it is generated.", defaultValue: true),
        ];
        ParameterPreset[] presets =
        [
            new("Fast", new() { ["steps"] = "12", ["guidance"] = "6", ["sampler"] = Samplers.DpmPlusPlus2MKarras }, BuiltIn: true),
            new("Quality", new() { ["steps"] = "35", ["guidance"] = "7.5", ["sampler"] = Samplers.DpmPlusPlus2MKarras }, BuiltIn: true),
        ];
        return new ParameterPanelViewModel<ImageGenerationOptions>(services.Pages, "image", parameters, panel =>
        {
            string size = panel.GetChoice("size");
            int? width = null;
            int? height = null;
            if (size != "native" && size.Split('x') is [var w, var h] && int.TryParse(w, out int parsedWidth) && int.TryParse(h, out int parsedHeight))
            {
                width = parsedWidth;
                height = parsedHeight;
            }

            return new ImageGenerationOptions
            {
                Width = width,
                Height = height,
                Steps = panel.GetInt("steps"),
                GuidanceScale = (float)panel.GetNumber("guidance"),
                ImageGuidanceScale = (float)panel.GetNumber("imageGuidance"),
                Sampler = panel.GetChoice("sampler") is { Length: > 0 } sampler ? sampler : null,
                Count = panel.GetInt("count"),
                RefinerStart = (float)panel.GetNumber("refinerStart"),
            };
        }, presets);
    }

    /// <summary>Everything one run needs, read from the page when it starts.</summary>
    private sealed record GenerationPlan(string Prompt, string NegativePrompt, ImageGenerationOptions Options, long? Seed, RgbImage? Image, RgbImage? Mask, float Strength,
        Dictionary<string, string> Values, bool Preview, RgbImage? Edit = null, IReadOnlyList<RgbImage?>? MoreEdits = null, bool InstructEdit = false,
        ILoadedModel? Refiner = null, ControlCondition? Control = null, string? ControlNetPath = null, string ControlImageName = "",
        bool InpaintingControl = false)
    {
        /// <summary>
        /// The ControlNet's name as shown, or empty when no ControlNet steers the run. <see cref="Control"/> and <see cref="ControlNetPath"/> are
        /// set for a control image and for an inpainting ControlNet (<see cref="InpaintingControl"/>: the condition repeats the input image).
        /// </summary>
        public string ControlNetName => ControlNetPath is null ? "" : ControlNetPickerViewModel.NameOf(ControlNetPath);

        /// <summary>The control image of the run, or null without one (an inpainting ControlNet's condition is the input image).</summary>
        public RgbImage? ControlImage => InpaintingControl ? null : Control?.Image;
    }
}
