using Sharplight.Runtime;

namespace Sharplight.Shaders.Lowering;

/// <summary>The compile-time bounds of a <see cref="KernelProgram"/>'s symbols, as the GPU segments apply them to a run.</summary>
internal static class KernelProgramBounds
{
    extension(KernelProgram program)
    {
        /// <summary>
        /// The caller's symbol bindings, plus the data-dependent symbols the segment computes at their compile-time bounds: only the
        /// producing launch's own output depends on them, so recording them at the bound keeps one recording for every count.
        /// </summary>
        /// <param name="parameters">The caller's run parameters.</param>
        /// <param name="options">The options the segment was compiled with.</param>
        public IReadOnlyDictionary<string, long> RecordingSymbols(RunParameters parameters, CompileOptions options)
        {
            if (program.ProducedSymbols.Count == 0)
            {
                return parameters.Symbols;
            }

            var symbols = new Dictionary<string, long>(parameters.Symbols);
            foreach (var symbol in program.ProducedSymbols.Keys)
            {
                symbols[symbol] = options.Bound(symbol);
            }

            return symbols;
        }

        /// <summary>Throws when a bound symbol exceeds the bound the program was compiled for.</summary>
        /// <param name="bindings">The symbol values of the run.</param>
        /// <param name="options">The options the segment was compiled with.</param>
        public void CheckWithinCompiledBounds(Bindings bindings, CompileOptions options)
        {
            foreach (var symbol in program.Symbols)
            {
                if (bindings[symbol] > options.Bound(symbol))
                {
                    throw new ArgumentException($"Symbol {symbol}={bindings[symbol]} exceeds the compiled bound.");
                }
            }
        }
    }
}
