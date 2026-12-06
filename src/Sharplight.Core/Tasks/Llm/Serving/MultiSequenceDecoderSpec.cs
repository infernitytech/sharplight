using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving;

/// <summary>
/// What a multi-sequence decoder of a model is compiled from: the single-sequence graph, the slots and context, the rows per step and
/// placement fitted to the devices, and the paged KV layout (<see cref="PagedKvLayout"/>). <see cref="LlmModel.PlanBatchDecoder"/> plans it,
/// <see cref="MultiSequenceCompilation.Compile"/> compiles it, and a decoder that runs the compiled graph's steps (Sharplight Server's
/// multi-sequence decoder) is built over the result.
/// </summary>
public sealed record MultiSequenceDecoderSpec
{
    /// <summary>The single-sequence decoder graph.</summary>
    public required ComputeGraph Graph { get; init; }

    /// <summary>The name of <see cref="Graph"/> in the model (for logs and load progress).</summary>
    public required string GraphName { get; init; }

    /// <summary>Sequences per step.</summary>
    public required int Slots { get; init; }

    /// <summary>Context of each sequence.</summary>
    public required int ContextLength { get; init; }

    /// <summary>Rows per step.</summary>
    public required int StepRows { get; init; }

    /// <summary>Devices and compile options.</summary>
    public required PlacementOptions Placement { get; init; }

    /// <summary>Append a device sampling head when the graph allows one.</summary>
    public bool DeviceSampling { get; init; }

    /// <summary>
    /// Paged KV cache of this many tokens shared by all slots (rounded up to whole blocks of <see cref="PagedKvLayout.DefaultBlockSize"/>), or 0
    /// for a cache of <see cref="Slots"/> · <see cref="ContextLength"/> rows in fixed per-slot ranges.
    /// </summary>
    public long KvCacheTokens { get; init; }

    /// <summary>
    /// Most rows of one speculative input whose recurrent state can be rolled back (pending token plus drafts); 0 for none. Only used by models
    /// with recurrent state (attention-only models roll back any number of rows).
    /// </summary>
    public int RollbackRows { get; init; }

    /// <summary>The graph output a draft head reads as hidden states (null: <see cref="WellKnown.HiddenOutput"/>).</summary>
    public string? HiddenOutput { get; init; }

    /// <summary>Leading position axes that carry a text row's position (<see cref="WellKnown.TextPositionAxes"/>).</summary>
    public int TextPositionAxes { get; init; } = WellKnown.DefaultTextPositionAxes;

    /// <summary>
    /// Steps of up to this many rows compute every row bit-identically to a single-row step (<see cref="CompileOptions.RowInvariantRows"/>):
    /// speculative verification rows then reproduce the logits of plain decoding.
    /// </summary>
    public int InvariantRows { get; init; }

    /// <summary>
    /// Paged cache of a model with recurrent state: snapshots of that state kept for prefix caching (each the size of one slot's recurrent
    /// state); 0 for none. Ignored for attention-only models and contiguous caches.
    /// </summary>
    public int StateSnapshots { get; init; }

    /// <summary>
    /// Paged only: caches that only sliding-window attention reads keep just the blocks a slot's window reaches, in a pool of their own
    /// (<see cref="PagedKvLayout.WindowCacheRows"/>; <see cref="DeviceFeatures.WindowKv"/>).
    /// </summary>
    public bool WindowKv { get; init; } = true;

    /// <summary>The model's reasoning efforts, used when the graph takes <see cref="InputRole.SteeringScale"/>.</summary>
    public ReasoningEffortSteering? Efforts { get; init; }

    /// <summary>Positions the window-sized caches keep before a slot's window (<see cref="PagedKvLayout.WindowMarginFor"/>); also sizes their pool.</summary>
    public int WindowMargin { get; init; } = PagedKvLayout.WindowMargin;

    /// <summary>Slots the window pool is sized for (<see cref="PagedKvLayout.WindowPoolSlots"/>; null: all).</summary>
    public int? WindowSlots { get; init; }

    /// <summary>
    /// A draft head's context pass (<see cref="WellKnown.DraftContextGraph"/>) over the states of <see cref="Graph"/>, compiled alongside it where
    /// the two models' states land on one device; null for none.
    /// </summary>
    public ComputeGraph? ContextGraph { get; init; }
}
