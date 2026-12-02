namespace Sharplight.Vision;

/// <summary>
/// Mask-classification segmentation (Mask2Former): one model gives per-pixel classes (<see cref="ISemanticSegmenter.SegmentAsync"/>), object instances with masks
/// (<see cref="SegmentInstancesAsync"/>, also served as <see cref="IObjectDetector.DetectAsync"/>) and panoptic segments (<see cref="SegmentPanopticAsync"/>), each
/// post-processed like transformers' <c>post_process_semantic_segmentation</c> / <c>post_process_instance_segmentation</c> / <c>post_process_panoptic_segmentation</c>.
/// Such models have the kind <see cref="Models.ModelKinds.SemanticSegmentation"/>: ask the task client provider for this interface, <see cref="ISemanticSegmenter"/> or
/// <see cref="IObjectDetector"/>. Which of the three a checkpoint was trained for (ADE20K semantic, COCO instance, COCO panoptic) is not recorded in it; every
/// output works with every checkpoint, the matching one gives the best results. Not thread-safe: run one request at a time.
/// </summary>
public interface IUniversalSegmenter : ISemanticSegmenter, IObjectDetector
{
    /// <summary>
    /// Finds the object instances of an image: the query / class pairs with the best class probabilities (as many as the model has queries) scored by class
    /// probability times the mean mask probability inside the mask, those at or above <see cref="ObjectDetectionOptions.ScoreThreshold"/> (default 0.5) best first,
    /// each with its mask at the image size (<see cref="DetectedObject.Mask"/>) and the box around the mask. Instances may overlap.
    /// </summary>
    /// <param name="image">The image, any size.</param>
    /// <param name="options">Request settings (suppression settings are ignored), or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    public Task<ObjectDetection> SegmentInstancesAsync(ImageInput image, ObjectDetectionOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>Splits an image into non-overlapping segments, each a "thing" instance or a "stuff" region, with a segment id per pixel (0 = no segment).</summary>
    /// <param name="image">The image, any size.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    public Task<PanopticSegmentation> SegmentPanopticAsync(ImageInput image, PanopticSegmentationOptions? options = null, CancellationToken cancellationToken = default);
}
