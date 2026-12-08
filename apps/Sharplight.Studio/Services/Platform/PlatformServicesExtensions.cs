namespace Sharplight.Studio.Services.Platform;

/// <summary>Shorthands over <see cref="IPlatformServices"/>.</summary>
internal static class PlatformServicesExtensions
{
    extension(IPlatformServices platform)
    {
        /// <summary>Lets the user pick one file; null when cancelled.</summary>
        /// <param name="title">The picker's title.</param>
        /// <param name="filters">The file types offered.</param>
        public async Task<string?> PickFileAsync(string title, params IReadOnlyList<FileFilter> filters)
        {
            var files = await platform.PickFilesAsync(title, filters, allowMultiple: false);
            return files.Count > 0 ? files[0] : null;
        }

        /// <summary>Opens a link in the browser; nothing when it is empty.</summary>
        /// <param name="url">The link.</param>
        public void OpenLink(string? url)
        {
            if (!string.IsNullOrEmpty(url))
            {
                platform.Open(url);
            }
        }
    }
}
