using Sharplight.Import.PyTorch;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the PyTorch checkpoint importers (super-resolution <c>.pth</c> files, TripoSR, Evo 2, ESM3 and SpeechBrain's language identifiers).</summary>
public static class PyTorchServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the super-resolution importer (<see cref="SuperResolutionImporter"/>: RRDBNet <c>.pth</c> files). Idempotent. The pickle
        /// limits are the <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options; configure them with
        /// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSuperResolutionImporter() => services.AddTorchModelImporter(torch => new SuperResolutionImporter(torch));

        /// <summary>
        /// Adds the TripoSR importer (<see cref="TripoSrImporter"/>). Idempotent. The pickle limits are the
        /// <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options; configure them with
        /// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddTripoSrImporter() => services.AddTorchModelImporter(torch => new TripoSrImporter(torch));

        /// <summary>
        /// Adds the Evo 2 importer (<see cref="Evo2Importer"/>: StripedHyena 2 DNA models, <c>evo2_*.pt</c>). Idempotent. The pickle limits are the
        /// <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options; configure them with
        /// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddEvo2Importer() => services.AddTorchModelImporter(torch => new Evo2Importer(torch));

        /// <summary>
        /// Adds the ESM3 importer (<see cref="Esm3Importer"/>: ESM3-open protein models from the esm package, <c>esm3_*.pth</c>; the sequence track). Idempotent.
        /// The pickle limits are the <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options; configure them with
        /// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddEsm3Importer() => services.AddTorchModelImporter(torch => new Esm3Importer(torch));

        /// <summary>
        /// Adds the SpeechBrain language-identifier importer (<see cref="SpeechBrainLanguageIdImporter"/>: ECAPA-TDNN VoxLingua107 folders with
        /// <c>hyperparams.yaml</c>, <c>embedding_model.ckpt</c>, <c>classifier.ckpt</c> and <c>label_encoder.txt</c>). Idempotent. The pickle limits are the
        /// <see cref="TorchCheckpointOptions"/> from Microsoft.Extensions.Options; configure them with
        /// <c>services.Configure&lt;TorchCheckpointOptions&gt;(o =&gt; ...)</c>.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSpeechBrainLanguageIdImporter() => services.AddTorchModelImporter(torch => new SpeechBrainLanguageIdImporter(torch));
    }
}
