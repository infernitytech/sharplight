#define main main_inner
#include "hprep.cu"
#undef main
int main(int argc, char** argv) { int r = main_inner(argc, argv); unsigned long long t[64]; cudaMemcpyFromSymbol(t, dcp_times, sizeof(t)); for (int i = 1; i < 20; i++) if (t[i]) printf("ts %d: +%llu ns  %llu cyc\n", i, t[i] - t[0], t[32+i] - t[32]); return r; }
