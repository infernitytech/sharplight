import ctypes,time,sys
n=ctypes.CDLL("libnvidia-ml.so.1"); n.nvmlInit_v2()
d=ctypes.c_void_p(); n.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(d))
u=ctypes.c_uint(); end=time.time()+float(sys.argv[1]); last=None
while time.time()<end:
    r=[]
    for c in(1,2): n.nvmlDeviceGetClockInfo(d,c,ctypes.byref(u)); r.append(u.value)
    n.nvmlDeviceGetPerformanceState(d,ctypes.byref(u)); r.append(u.value)
    if r!=last: print("%.3f SM %d MEM %d P%d"%(time.time(),*r),flush=True); last=r
    time.sleep(0.002)
