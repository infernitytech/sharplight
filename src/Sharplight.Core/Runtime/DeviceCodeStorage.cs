namespace Sharplight.Runtime;

/// <summary>What <see cref="IExecutionProvider.StoreDeviceCodeAsync"/> did.</summary>
/// <param name="Kernels">Kernels with device code; 0 when the provider or device has no device stage.</param>
/// <param name="Reused">How many of them were stored already; null when the driver keeps its own cache and does not tell.</param>
/// <param name="Bytes">Bytes of the device code, 0 when the driver's cache holds it.</param>
public readonly record struct DeviceCodeStorage(int Kernels, int? Reused, long Bytes);
