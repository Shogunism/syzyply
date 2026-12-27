from common import *
from syzyply.align import warp
from syzyply.metrics import limb_width
al=np.load(ROOT/"cache/align_affine.npz"); e=al["resid"]
print("per-frame residual affine/local g1", [(n[-4:],round(a[0],2),round(a[1],2)) for n,a in zip(NAMES[:23],e[:23])])
o=np.argsort(e[23:,0])+23
pick=[NAMES.index("DSC03971"),NAMES.index("DSC03980"),NAMES.index("DSC03990"),o[0],o[len(o)//2],o[-1]]
t=[]
for i in pick:
    g,c=load_green(NAMES[i]); w=warp(g,al["M"][i]); r=limb_width(g,c.center,c.radius)
    print(NAMES[i],"resid",np.round(e[i],2),"limb",np.round(np.nanmedian(r),2),np.round(r[::2],1))
    p=np.hstack([w[330:650,700:1020],w[850:1170,500:820]]); p=np.clip((p-300)/900*255,0,255).astype(np.uint8)[:, ::-1][::-1]
    p=cv2.resize(p,None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC); cv2.putText(p,NAMES[i],(8,24),0,.7,255,2); t.append(p)
cv2.imwrite(str(ROOT/"cache/look.png"),np.vstack([np.hstack(t[i:i+2]) for i in (0,2,4)]))
