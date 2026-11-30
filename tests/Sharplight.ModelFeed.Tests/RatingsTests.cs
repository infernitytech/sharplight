using System.Text;
using Sharplight.ModelFeed.Publishing;

namespace Sharplight.ModelFeed.Tests;

public sealed class RatingsTests
{
    private static Func<PackageManifest, PackageManifest> Rated(string group, string variant, PackageRatings? ratings, bool recommended = false) =>
        manifest => manifest with
        {
            Group = new PackageGroup { Id = group, Variant = variant, Recommended = recommended, Size = manifest.PrimaryFile!.Size },
            Ratings = ratings,
        };

    [Fact]
    public async Task Ratings_ReachPagesAndTheModelListing()
    {
        using var feed = new TestFeed();
        await feed.PublishAsync(
            await feed.StageAsync("big.q8", "1.0.0", customize: Rated("big", "q8", new PackageRatings { Quality = 140.5, Speed = 2, Note = "Strong." })),
            await feed.StageAsync("big.q4", "1.0.0", customize: Rated("big", "q4", new PackageRatings { Quality = 140.5, Speed = 3 }, recommended: true)),
            await feed.StageAsync("plain", "1.0.0"));

        var client = feed.Client();
        var snapshot = await client.GetSnapshotAsync(TestContext.Current.CancellationToken);
        Assert.Equal("Strong.", snapshot.Find("big.q8")!.Ratings!.Note);
        Assert.Null(snapshot.Find("plain")!.Ratings);

        var listing = await client.GetModelListingAsync(snapshot, TestContext.Current.CancellationToken);
        var big = listing.Models.Single(model => model.Id == "big");
        Assert.Equal(new PackageRatings { Quality = 140.5, Speed = 3 }, big.Ratings);
        Assert.Equal([3, 2], big.Variants.OrderBy(variant => variant.Package, StringComparer.Ordinal).Select(variant => variant.Ratings!.Speed));
        Assert.Null(listing.Models.Single(model => model.Id == "plain").Ratings);
        Assert.Equal(snapshot.Models, listing, ListingComparer.Instance);

        var manifest = await client.GetManifestAsync(snapshot, "big.q8", "1.0.0", TestContext.Current.CancellationToken);
        Assert.Equal(2, manifest.Manifest.Ratings!.Speed);
    }

    [Fact]
    public async Task Reindex_ListsTheCurrentRatings_WithoutNewVersions()
    {
        using var feed = new TestFeed();
        await feed.PublishAsync(
            await feed.StageAsync("m.q4", "1.0.0", customize: Rated("m", "q4", null, recommended: true)),
            await feed.StageAsync("m.q8", "1.0.0", customize: Rated("m", "q8", new PackageRatings { Quality = 50, Speed = 2, Note = "Own." })),
            await feed.StageAsync("plain", "1.0.0"));
        var manifestPath = feed.PathOf(FeedLayout.Manifest("m.q8", "1.0.0"));
        var before = await File.ReadAllBytesAsync(manifestPath, TestContext.Current.CancellationToken);

        var options = new FeedPublishOptions { Ratings = manifest => manifest.EffectiveGroup?.Id == "m" ? new PackageRatings { Quality = 80 } : null };
        await feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, options, TestContext.Current.CancellationToken);

        var client = feed.Client();
        var snapshot = await client.GetSnapshotAsync(TestContext.Current.CancellationToken);
        Assert.Equal(new PackageRatings { Quality = 80 }, snapshot.Find("m.q4")!.Ratings);
        Assert.Equal(new PackageRatings { Quality = 80, Speed = 2, Note = "Own." }, snapshot.Find("m.q8")!.Ratings);
        Assert.Null(snapshot.Find("plain")!.Ratings);
        Assert.Equal("1.0.0", snapshot.Find("m.q4")!.LatestVersion);
        var listing = await client.GetModelListingAsync(snapshot, TestContext.Current.CancellationToken);
        Assert.Equal(80, listing.Models.Single(model => model.Id == "m").Ratings!.Quality);
        Assert.Equal(before, await File.ReadAllBytesAsync(manifestPath, TestContext.Current.CancellationToken));
        Assert.Empty(await FeedVerifier.VerifyAsync(client, packageFiles: true, cancellationToken: TestContext.Current.CancellationToken));

        var invalid = options with { Ratings = _ => new PackageRatings { Speed = 9 } };
        await Assert.ThrowsAsync<FeedFormatException>(() => feed.Publisher.ReindexAsync(feed.Folder, feed.FeedKey, invalid, TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData(-1.0, null)]
    [InlineData(null, 0)]
    [InlineData(null, 6)]
    public async Task Publish_RejectsInvalidRatings(double? quality, int? speed)
    {
        using var feed = new TestFeed();
        var staged = await feed.StageAsync("m.q4", "1.0.0", customize: Rated("m", "q4", new PackageRatings { Quality = quality, Speed = speed }));
        await Assert.ThrowsAsync<FeedFormatException>(() => feed.PublishAsync(staged));
    }

    [Fact]
    public void Ratings_JsonIsCompactAndUnknownFieldsAreIgnored()
    {
        var manifest = FeedJson.ReadManifest("""
            { "schemaVersion": 1, "id": "m.q4", "version": "1.0.0", "ratings": { "quality": 250, "speed": 1, "stars": 3 } }
            """u8);
        Assert.Equal(new PackageRatings { Quality = 250, Speed = 1 }, manifest.Ratings);
        var text = Encoding.UTF8.GetString(FeedJson.Write(manifest, FeedJsonContext.Default.PackageManifest));
        Assert.Contains("\"ratings\": {", text, StringComparison.Ordinal);
        Assert.DoesNotContain("note", text, StringComparison.Ordinal);
        Assert.DoesNotContain("isEmpty", text, StringComparison.Ordinal);
    }

    [Fact]
    public void Over_TakesUnsetFieldsFromTheFallback()
    {
        var model = new PackageRatings { Quality = 80, Speed = 2, Note = "Model." };
        Assert.Equal(new PackageRatings { Quality = 80, Speed = 4, Note = "Model." }, new PackageRatings { Speed = 4 }.Over(model));
        Assert.Equal(model, model.Over(null));
        Assert.True(new PackageRatings().IsEmpty);
        Assert.Equal("very fast", PackageSpeedRatings.Label(PackageSpeedRatings.Max));
        Assert.Null(PackageSpeedRatings.Label(0));
    }
}
