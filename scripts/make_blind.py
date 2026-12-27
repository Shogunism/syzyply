"""V4 目視比較ページ。指標もファイル名も伏せ、正解キーは別ファイルに置く。"""
import base64
from common import *
z = np.load(ROOT / "cache/stacks.npz"); comp = z["comp"]; a = np.memmap(ROOT / "cache/aligned.f32", np.float32, "r", shape=(len(NAMES), 1344, 1344))
rng = np.random.default_rng(7); o = 23 + np.argsort(comp[23:]); pairs = []
for gap in (90, 60, 35):                       # スコア順位差が大・中・小の 12 組ずつ
    for i in rng.choice(107 - gap, 12, replace=False): pairs.append((int(o[i]), int(o[i + gap]), gap))
rng.shuffle(pairs); key, body = [], []
def png(i, y, x):
    c = np.clip((np.array(a[i])[::-1, ::-1][y:y + 260, x:x + 260] - 300) / 900 * 255, 0, 255).astype(np.uint8)
    return base64.b64encode(cv2.imencode(".png", cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))[1]).decode()
for k, (lo, hi, gap) in enumerate(pairs):
    y, x = [(500, 640), (300, 420), (780, 560), (560, 300)][k % 4]; flip = bool(rng.integers(2)); L, Rr = (hi, lo) if flip else (lo, hi)
    key.append(dict(pair=k, left=NAMES[L], right=NAMES[Rr], higher="L" if flip else "R", gap=int(gap))); body.append([png(L, y, x), png(Rr, y, x)])
(ROOT / "reports/blind_key.json").write_text(json.dumps(key, indent=1))
(ROOT / "reports/blind_test.html").write_text("""<!doctype html><html lang=ja><meta charset=utf-8><title>目視比較</title><style>body{background:#111;color:#ddd;font:16px sans-serif;text-align:center}img{width:min(46vw,720px);cursor:pointer;margin:6px;border:2px solid #333}textarea{width:80%;height:6em}</style>
<h2>細部がはっきり見える方をクリックしてください <span id=n></span></h2><p>← / → キーでも選べます。違いが分からなければ ↓ キー。</p><div id=v><img id=l alt=左><img id=r alt=右></div><div id=e hidden><p>終了です。この文字列をチャットに貼ってください。</p><textarea id=t readonly></textarea></div>
<script>const P=""" + json.dumps(body) + """;let i=0,a='';const $=x=>document.getElementById(x);function s(){if(i>=P.length){$('v').hidden=true;$('e').hidden=false;$('t').value=a;return}$('n').textContent=(i+1)+' / '+P.length;$('l').src='data:image/png;base64,'+P[i][0];$('r').src='data:image/png;base64,'+P[i][1]}function c(x){if(i<P.length){a+=x;i++;s()}}$('l').onclick=()=>c('L');$('r').onclick=()=>c('R');onkeydown=e=>{const m={ArrowLeft:'L',ArrowRight:'R',ArrowDown:'='}[e.key];if(m)c(m)};s()</script>""", encoding="utf8")
print(len(pairs), "pairs", [p[2] for p in pairs][:6])
