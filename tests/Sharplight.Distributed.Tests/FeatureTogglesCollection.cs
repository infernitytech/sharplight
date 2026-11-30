namespace Sharplight.Distributed.Tests;

/// <summary>Tests that set process-wide feature toggles: nothing else runs meanwhile.</summary>
[CollectionDefinition("FeatureToggles", DisableParallelization = true)]
public class FeatureTogglesCollection;
