// AbortSignal → sharplight_cancellation for one call.
import { callSync } from './native.js';
import { SharplightError } from './errors.js';

/**
 * Runs `run(cancellation)` with a native cancellation that `signal` cancels (none without a signal and without `always`). `always`
 * also creates one without a signal and hands its `cancel` to `onCancel` (streams cancel themselves when dropped).
 */
export async function withCancellation(signal, run, { always = false, onCancel = undefined } = {}) {
  if (signal?.aborted) {
    throw aborted(signal);
  }
  if (!signal && !always) {
    return run(null);
  }
  const [cancellation] = callSync('sharplight_cancellation_create', [], 1);
  let live = true;
  // Synchronous: the C API allows it from any thread and it returns at once, and an asynchronous call could wait behind the very
  // requests it cancels when every worker thread is busy.
  const cancel = () => {
    if (live) {
      try {
        callSync('sharplight_cancellation_cancel', [cancellation]);
      } catch {
        // Nothing to report: the call it cancels reports.
      }
    }
  };
  signal?.addEventListener('abort', cancel, { once: true });
  onCancel?.(cancel);
  try {
    return await run(cancellation);
  } catch (error) {
    if (error instanceof SharplightError && error.status === 'cancelled' && signal?.aborted) {
      error.cause ??= signal.reason;
    }
    throw error;
  } finally {
    signal?.removeEventListener('abort', cancel);
    live = false;
    onCancel?.(null);
    callSync('sharplight_cancellation_destroy', [cancellation]);
  }
}

function aborted(signal) {
  return new SharplightError('cancelled', 'the operation was aborted', { cause: signal.reason });
}
