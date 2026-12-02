namespace Sharplight.ImageGeneration;

/// <summary>A control condition of a run: its image (null for an idle ControlNet of a set), residual scale and control mode (0 for single-mode ControlNets).</summary>
internal sealed record ResolvedControl(Sharplight.Vision.ImageInput? Image, float Scale, int Mode);
