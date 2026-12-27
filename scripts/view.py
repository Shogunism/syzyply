import sys, cv2, numpy as np
rd = lambda p: (cv2.imdecode(np.fromfile(p, np.uint8), -1) >> 8).astype(np.uint8)
a = rd(sys.argv[1] + "/final.png"); cv2.imwrite("cache/v_full.png", a)
c = [a[y:y+200, x:x+260] for y, x in ((130, 920), (1040, 280), (420, 230), (400, 740), (860, 640), (560, 80))]
c = [cv2.resize(z, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC) for z in c]; cv2.imwrite("cache/v_crop.png", np.vstack([np.hstack(c[:3]), np.hstack(c[3:])]))
