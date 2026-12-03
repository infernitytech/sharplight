using Sharplight.Models;

namespace Sharplight.Hub;

/// <summary>Maps <see cref="ModelFormat"/> onto the format ids of <see cref="ModelFormats"/>.</summary>
public static class ModelFormatExtensions
{
    extension(ModelFormat format)
    {
        /// <summary>The format id (<see cref="ModelFormats"/>).</summary>
        public string Id => format switch
        {
            ModelFormat.Gguf => ModelFormats.Gguf,
            ModelFormat.Safetensors => ModelFormats.Safetensors,
            ModelFormat.Onnx => ModelFormats.Onnx,
            ModelFormat.Diffusers => ModelFormats.Diffusers,
            ModelFormat.WhisperCpp => ModelFormats.WhisperCpp,
            ModelFormat.Slm => ModelFormats.Slm,
            ModelFormat.PyTorch => ModelFormats.PyTorch,
            _ => throw new ArgumentOutOfRangeException(nameof(format), format, null),
        };
    }

    extension(ModelFormat)
    {
        /// <summary>
        /// The store format of a format id (what <see cref="ModelManifest.Format"/> records): single-file diffusion checkpoints are stored as
        /// <see cref="ModelFormat.Diffusers"/>, ids that name no container format (an importer's own id) as <see cref="ModelFormat.Safetensors"/>.
        /// Ids of versions before 0.6 are accepted (<see cref="ModelFormats.Normalize"/>).
        /// </summary>
        /// <param name="id">A format id, e.g. a verified catalog variant's <see cref="Catalog.CatalogVariant.Format"/>.</param>
        public static ModelFormat FromId(string id) => ModelFormats.Normalize(id) switch
        {
            ModelFormats.Gguf => ModelFormat.Gguf,
            ModelFormats.Diffusers or ModelFormats.SingleFile => ModelFormat.Diffusers,
            ModelFormats.WhisperCpp => ModelFormat.WhisperCpp,
            ModelFormats.Onnx => ModelFormat.Onnx,
            ModelFormats.Slm => ModelFormat.Slm,
            ModelFormats.PyTorch => ModelFormat.PyTorch,
            _ => ModelFormat.Safetensors,
        };
    }
}
