// §175 (#306): does a software-prefetched / loaded buffer stay in the L3 until another core of the CCD reads it?
// gcc -O2 -pthread l3_retention.c -o l3 && DELAY=<spin iterations> taskset -c <one CCD> ./l3 <threads> <mode>
// mode 0 none, 1 prefetcht1, 2 prefetcht2, 3 loads, 4 prefetchnta; OWN=1 reads the own share instead of the neighbour's.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <xmmintrin.h>
#include <pthread.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec/1e3;}
#define W (9437184L)
char *w, *junk; long JUNK=256L<<20; int nth; int mode;
volatile double sink;
typedef struct {int id; double t;} arg_t;
pthread_barrier_t bar;
void* worker(void*p){arg_t*a=p; long per=(W/nth)&~63L; char*b=w+a->id*per;
  pthread_barrier_wait(&bar); // after flush
  if(mode==1) for(long o=0;o<per;o+=64) _mm_prefetch(b+o,_MM_HINT_T1);
  if(mode==2) for(long o=0;o<per;o+=64) _mm_prefetch(b+o,_MM_HINT_T2);
  if(mode==3) { volatile char s=0; for(long o=0;o<per;o+=64) s+=b[o]; }
  if(mode==4) for(long o=0;o<per;o+=64) _mm_prefetch(b+o,_MM_HINT_NTA);
  pthread_barrier_wait(&bar); // prefetch issued
  // a delay doing compute only
  double x=1; for(long i=0;i<(getenv("DELAY")?atol(getenv("DELAY")):20000000);i++) x=x*1.0000001+1e-9; sink=x;
  pthread_barrier_wait(&bar);
  // read the OTHER thread's share (consumer on another core)
  char*c=w+((a->id+(getenv("OWN")?0:1))%nth)*per; double t0=now(); __m128 acc=_mm_setzero_ps();
  for(long o=0;o<per;o+=64) acc=_mm_add_ps(acc,_mm_load_ps((float*)(c+o)));
  a->t=now()-t0; float f[4]; _mm_storeu_ps(f,acc); sink+=f[0]; return 0;}
int main(int argc,char**argv){nth=atoi(argv[1]); mode=atoi(argv[2]);
  w=aligned_alloc(64,W); memset(w,1,W); junk=aligned_alloc(64,JUNK); memset(junk,2,JUNK);
  for(int rep=0;rep<5;rep++){
  for(long o=0;o<JUNK;o+=64) junk[o]++; // flush
  pthread_t th[64]; arg_t a[64]; pthread_barrier_init(&bar,0,nth);
  for(int i=0;i<nth;i++){a[i].id=i;pthread_create(&th[i],0,worker,&a[i]);}
  double mx=0; for(int i=0;i<nth;i++){pthread_join(th[i],0); if(a[i].t>mx)mx=a[i].t;}
  printf("mode %d rep %d read %.1f us (%.1f GB/s)\n",mode,rep,mx,W/mx/1e3);}
}
