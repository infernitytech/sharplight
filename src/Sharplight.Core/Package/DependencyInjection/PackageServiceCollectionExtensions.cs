using Sharplight.Package;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>Registers the <c>.slm</c> package format.</summary>
public static class PackageServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the <c>.slm</c> package importer (<see cref="ModelPackageImporter"/>), so the model loader opens saved packages (their
        /// prebuilt definitions need no architecture adapter). Writing packages needs no registration of its own: the
        /// <see cref="ModelConverter"/> comes with the model loader that every importer and architecture registration adds. Idempotent.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddPackageImporter() => services.AddModelImporter<ModelPackageImporter>();
    }
}
