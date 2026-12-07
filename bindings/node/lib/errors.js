/**
 * A failed call of the C API. `status` is the C API's status name: "invalid_argument", "abi_mismatch", "invalid_state", "file",
 * "model_unsupported", "out_of_memory", "device_lost", "cancelled" or "internal"; `message` the library's message.
 */
export class SharplightError extends Error {
  /**
   * @param {string} status the status name
   * @param {string} message what went wrong
   * @param {ErrorOptions} [options] the cause
   */
  constructor(status, message, options = undefined) {
    super(message, options);
    this.name = status === 'cancelled' ? 'AbortError' : 'SharplightError';
    this.status = status;
  }
}
