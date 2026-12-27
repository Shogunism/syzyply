"""V0: 原本を読み取り専用で開いてコピーし、SHA-256 を照合する。"""
import hashlib, json, os, shutil, stat, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path("G:/DCIM/110ND810")
ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "data/set3"; DST.mkdir(exist_ok=True)
NUMS = [*range(3919, 3971), *range(4098, 4102)]


def verify(name, digest):
    return hashlib.sha256((DST / name).read_bytes()).hexdigest() == digest


t = time.time()
manifest, checks = {}, []
with ThreadPoolExecutor(2) as ex:  # コピー先(SSD)の照合だけ並行。カードの読み取りは直列
    for n in NUMS:
        name = f"DSC{n:05d}.ARW"
        s, d = SRC / name, DST / name
        before = s.stat()
        data = s.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if not d.exists():
            tmp = d.with_suffix(".part")
            tmp.write_bytes(data)
            shutil.copystat(s, tmp)
            tmp.rename(d)
            os.chmod(d, stat.S_IREAD)
        after = s.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        manifest[name] = {"sha256": digest, "bytes": len(data)}
        checks.append((name, ex.submit(verify, name, digest)))
bad = [n for n, f in checks if not f.result()]
(ROOT / "reports/set3_manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"files={len(manifest)} mismatch={bad} GB={sum(m['bytes'] for m in manifest.values())/1e9:.2f} sec={time.time()-t:.0f}")
sys.exit(bool(bad))
