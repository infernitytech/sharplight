namespace Sharplight.Import.PyTorch;

/// <summary>The only callables a checkpoint pickle may name. Each is implemented by the unpickler itself; none is looked up by reflection.</summary>
internal enum PickleGlobal
{
    /// <summary><c>torch._utils._rebuild_tensor_v2</c> (and the older <c>_rebuild_tensor</c>).</summary>
    RebuildTensor,

    /// <summary><c>torch._utils._rebuild_parameter</c>: returns its first argument.</summary>
    RebuildParameter,

    /// <summary>
    /// <c>torch._tensor._rebuild_from_type_v2(func, new_type, args, state)</c>, accepted only as the plain-tensor form FSDP state dicts are pickled in
    /// (#1911): <c>func</c> one of the rebuild functions above, <c>new_type</c> <see cref="TensorType"/>, <c>state</c> plain attributes at most (FSDP's
    /// <c>{'_has_been_cloned': True}</c>); the result is <c>func(*args)</c>.
    /// </summary>
    RebuildFromType,

    /// <summary><c>torch.Tensor</c>, only as the <c>new_type</c> of <see cref="RebuildFromType"/>.</summary>
    TensorType,

    /// <summary><c>collections.OrderedDict</c>.</summary>
    OrderedDict,

    /// <summary><c>torch.Size</c>: a tuple of ints.</summary>
    TorchSize,

    /// <summary><c>_codecs.encode</c> restricted to latin1 (how protocol 2 spells bytes).</summary>
    CodecsEncode,
}
