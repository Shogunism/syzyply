import ctypes, ctypes.wintypes as w, time
from common import *
from syzyply.rawio import load_crop
from v4_metrics import score
t=time.time(); c=load_crop(ROOT/"data/raw/DSC04040.ARW"); a=time.time(); g=green_linear(c.cfa,c.black); score(g,c.center); b=time.time()
class P(ctypes.Structure): _fields_=[("cb",w.DWORD),("pf",w.DWORD)]+[(n,ctypes.c_size_t) for n in "peak ws a b c d e f".split()]
p=P(); p.cb=ctypes.sizeof(p); k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=w.HANDLE
ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(k.GetCurrentProcess()),ctypes.byref(p),p.cb)
print(f"load {a-t:.2f}s score(9) {b-a:.2f}s peak {p.peak/1e6:.0f} MB")
