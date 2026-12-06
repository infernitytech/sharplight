# Writes gemm_fp8_abl.cu: gemm_fp8_tma.cu with ablation switches (energy split by ablation, as #1340's abl/):
#  ABL_PLAIN  the plain E4M3 MMA instead of the block-scaled one (scales ignored: wrong results, same operands)
#  ABL_NOMMA  no MMAs (copies, fragment and scale loads stay; an XOR per MMA keeps the fragments live)
#  ABL_NOCOPY no copies and no waits for them (MMAs on stale stages)
#  ABL_NOSTORE no output stores
import re, sys
s = open(sys.argv[1]).read()
def sub(old, new, count=1):
    global s
    assert s.count(old) >= count, old
    s = s.replace(old, new)
for m in ["ABL_PLAIN", "ABL_NOMMA", "ABL_NOCOPY", "ABL_NOSTORE"]:
    s = f"#ifndef {m}\n#define {m} 0\n#endif\n" + s
sub('''static __device__ __forceinline__ void f8n_mma(float* c, const f8n_u32* a, f8n_u32 b0, f8n_u32 b1, f8n_u32 sa, f8n_u32 sb)
{
''', '''static __device__ __forceinline__ void f8n_mma(float* c, const f8n_u32* a, f8n_u32 b0, f8n_u32 b1, f8n_u32 sa, f8n_u32 sb)
{
#if ABL_NOMMA
    // Keeps the fragments live (ptxas drops loads whose results are dead): one integer XOR chain instead of the MMA.
    c[0] = __int_as_float(__float_as_int(c[0]) ^ a[0] ^ a[1] ^ a[2] ^ a[3] ^ b0 ^ b1 ^ sa ^ sb);
    return;
#endif
#if ABL_PLAIN
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    return;
#endif
''')
# producer: no copies (exits at once); consumers: no waits for the full barriers or the scale slots
sub('''        // Producer: the codes of iteration m''', '''        if (ABL_NOCOPY)
        {
            return;
        }

        // Producer: the codes of iteration m''')
sub('''                f8n_mbar_wait(scaleBars + (it & 1) * 8, (it >> 1) & 1);''', '''                if (!ABL_NOCOPY)
                {
                    f8n_mbar_wait(scaleBars + (it & 1) * 8, (it >> 1) & 1);
                }''')
sub('''                f8n_mbar_wait(bars + s * 8, (it / F8N_STAGES) & 1);''', '''                if (!ABL_NOCOPY)
                {
                    f8n_mbar_wait(bars + s * 8, (it / F8N_STAGES) & 1);
                }''')
# a store condition the compiler cannot fold (p.T is never 0x7fffffff), so the results stay live (#1636's predicated stores: `live`)
sub("const bool live = t < p.T;", "const bool live = t < p.T && (!ABL_NOSTORE || p.T == 0x7fffffffu);", 3)
open(sys.argv[2], "w").write(s)
