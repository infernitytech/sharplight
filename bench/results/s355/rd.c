#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
int main(int c, char** v){
  if(c<3){fprintf(stderr,"rd evict|res file\n");return 2;}
  int fd=open(v[2],O_RDONLY); struct stat st; fstat(fd,&st);
  void* p=mmap(0,st.st_size,PROT_READ,MAP_SHARED,fd,0);
  if(p==MAP_FAILED){perror("mmap");return 1;}
  if(!strcmp(v[1],"evict")){ if(msync(p,st.st_size,MS_INVALIDATE)) perror("msync"); }
  long pg=getpagesize(); size_t n=(st.st_size+pg-1)/pg; char* vec=malloc(n); mincore(p,st.st_size,vec);
  size_t r=0; for(size_t i=0;i<n;i++) r+=vec[i]&1; printf("%s resident %.1f%%\n",v[2],100.0*r/n);
  return 0;}
