from focus_check import *
from syzyply.rawio import load_crop, read_exif
P = sorted((ROOT / "data/set2").glob("*.ARW"))
def job(p):
    e = read_exif(p)
    try: c = load_crop(p)
    except Exception as x: return p.stem, e, repr(x)
    a = c.cfa.astype(np.float32) - c.black
    return p.stem, e, c.radius, c.origin, float(a[G].max()), float(np.median(a[G & (a > 100)])), width(a, c.center, c.radius).round(2).tolist()
if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(job, P): print(r[0], *[r[1][k] for k in ("DateTimeOriginal", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength")], *r[2:])
    for f in (5.6, 6.3, 8, 11, 14): print("ideal F", f, ideal(f).round(2))
