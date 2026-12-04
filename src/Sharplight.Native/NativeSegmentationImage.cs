using Sharplight.Vision;

namespace Sharplight.Native;

/// <summary>
/// What a <c>sharplight_segmentation_image</c> handle stands for (#1499): an image encoded once by a promptable segmentation model
/// (<see cref="IPromptableSegmenter.EncodeImageAsync"/>), segmented by any number of prompts afterwards. It holds no lease on the model, so it
/// never holds an unload up: <see cref="NativeEngine.Release"/> invalidates every image of the model (<see cref="NativeModel.SegmentationImages"/>),
/// which drops the encoding (and with it the unloaded segmenter it references), and later calls report <see cref="NativeStatus.InvalidState"/>.
/// </summary>
internal sealed class NativeSegmentationImage
{
    private readonly Lock _gate = new();
    private IPromptableSegmenter? _segmenter;
    private SegmentationImage? _image;
    private bool _invalid;

    /// <summary>Creates the image of <paramref name="model"/>, still without its encoding (<see cref="Attach"/>).</summary>
    public NativeSegmentationImage(NativeModel model)
    {
        Model = model;
    }

    /// <summary>The model that encoded it.</summary>
    public NativeModel Model { get; }

    /// <summary>The engine's handle.</summary>
    public nint Engine => Model.Engine;

    /// <summary>Sets the encoding once the model has made it; refused when the model was unloaded meanwhile.</summary>
    public void Attach(IPromptableSegmenter segmenter, SegmentationImage image)
    {
        lock (_gate)
        {
            if (_invalid)
            {
                throw new NativeApiException(NativeStatus.InvalidState, "The model was unloaded during the encoding.");
            }

            _segmenter = segmenter;
            _image = image;
        }
    }

    /// <summary>The segmenter that encoded it and the encoding; an error once the model was unloaded.</summary>
    public (IPromptableSegmenter Segmenter, SegmentationImage Image) Get()
    {
        lock (_gate)
        {
            if (_invalid || _segmenter is null || _image is null)
            {
                throw new NativeApiException(NativeStatus.InvalidState,
                    "The model was unloaded after the image was encoded; load it and encode the image again (sharplight_model_encode_image).");
            }

            return (_segmenter, _image);
        }
    }

    /// <summary>Drops the encoding for good (the model's unload).</summary>
    public void Invalidate()
    {
        lock (_gate)
        {
            _invalid = true;
            _segmenter = null;
            _image = null;
        }
    }
}
