"""Run: python server.py. Local-only browser application."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64, io, json, pathlib, webbrowser, threading
from urllib.parse import urlsplit
import numpy as np
from PIL import Image, ImageDraw, ImageOps
try:
    from .math_engine import analyze, transform, compress
except ImportError:
    from math_engine import analyze, transform, compress

ROOT=pathlib.Path(__file__).resolve().parent.parent / "frontend"
MAX_BYTES=12*1024*1024

def sample():
    w,h=256,192
    y,x=np.indices((h,w))
    # Subtle dark-to-slate radial vignette background
    dx=(x-w/2)/(w/2); dy=(y-h/2)/(h/2)
    canvas=np.clip(38-14*(dx*dx+dy*dy),18,46).astype(np.uint8)
    im=Image.fromarray(canvas); d=ImageDraw.Draw(im)

    # Calibration grid (minor every 16px, major every 32px)
    for gx in range(0,w,16):
        d.line((gx,0,gx,h),fill=70 if gx%32==0 else 48,width=1)
    for gy in range(0,h,16):
        d.line((0,gy,w,gy),fill=70 if gy%32==0 else 48,width=1)

    # Outer crisp border frame (makes edge cropping obvious)
    d.rectangle((2,2,w-3,h-3),outline=150,width=2)

    # Centered coordinate axes with small tick marks and origin ring
    cx,cy=w//2,h//2
    d.line((cx,6,cx,h-7),fill=125,width=1)
    d.line((6,cy,w-7,cy),fill=125,width=1)

    # Top-left: crisp 6x4 checkerboard (highlights high-frequency SVD detail)
    bx,by,cell=22,18,12
    for r in range(4):
        for c in range(6):
            shade=236 if (r+c)%2==0 else 64
            d.rectangle((bx+c*cell,by+r*cell,bx+(c+1)*cell-1,by+(r+1)*cell-1),fill=shade)
    d.rectangle((bx-1,by-1,bx+6*cell,by+4*cell),outline=250,width=1)

    # Top-right: shaded sphere (smooth gradient -> ellipse under transforms)
    sx,sy,sr=190,48,30
    arr=np.array(im,dtype=float)
    mask=(x-sx)**2+(y-sy)**2<=sr**2
    lx=(x-sx+0.35*sr)/sr; ly=(y-sy+0.35*sr)/sr
    r2=((x-sx)/sr)**2+((y-sy)/sr)**2
    lz=np.sqrt(np.clip(1-r2,0,1))
    shade=np.clip(75+180*(np.clip(0.55*lz-0.38*lx-0.38*ly,0,1)**0.8),0,255)
    arr[mask]=shade[mask]
    im=Image.fromarray(arr.astype(np.uint8)); d=ImageDraw.Draw(im)
    d.ellipse((sx-sr,sy-sr,sx+sr,sy+sr),outline=220,width=1)

    # Bottom-left: bright asymmetric arrow/triangle pointing up-right (clear orientation)
    d.polygon([(26,162),(66,118),(96,158)],fill=198,outline=245)
    d.polygon([(46,162),(66,136),(80,158)],fill=58)
    d.polygon([(78,116),(104,112),(96,138)],fill=242)

    # Bottom-right: concentric calibration rings + resolution bars
    tx,ty=188,142
    for rad,col in [(32,230),(24,52),(16,205),(8,72)]:
        d.ellipse((tx-rad,ty-rad,tx+rad,ty+rad),fill=col,outline=245 if col>120 else 140)
    d.ellipse((tx-3,ty-3,tx+3,ty+3),fill=250)

    # Origin marker on top of axes
    d.ellipse((cx-4,cy-4,cx+4,cy+4),fill=250,outline=25)
    return np.array(im)

def image_from_data(url):
    if not url: return sample(), None
    raw=base64.b64decode(url.split(',',1)[1],validate=True)
    if len(raw)>MAX_BYTES: raise ValueError("Image exceeds 12 MB.")
    with Image.open(io.BytesIO(raw)) as im:
        if im.width*im.height>25_000_000: raise ValueError("Image is too large; use a smaller file.")
        im=ImageOps.exif_transpose(im).convert("L")
        im.thumbnail((256,256))
        return np.array(im), len(raw)

ORIGINAL_JPEG_QUALITY = 92
DEFAULT_JPEG_QUALITY = 65

def encode_jpeg(p, quality=DEFAULT_JPEG_QUALITY):
    if p is None: return None, 0
    q = max(10, min(95, int(quality)))
    f = io.BytesIO()
    Image.fromarray(p).save(f, format="JPEG", quality=q, optimize=True)
    raw = f.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode(), len(raw)

def fit_target_size(p, k_max, target_bytes, decomposition):
    """Find highest JPEG quality (and rank k if needed) whose encoded size fits <= target_bytes."""
    def try_encode(k, q):
        comp, metrics = compress(p, k, decomposition)
        img, sz = encode_jpeg(comp, q)
        return comp, metrics, img, sz

    def best_quality_for_k(k):
        lo, hi = 10, 95
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            res = try_encode(k, mid)
            if res[3] <= target_bytes:
                best = (mid, res)
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    k_max = max(1, min(int(k_max), len(decomposition[1])))

    # Try keeping the requested SVD rank k first by tuning JPEG quality.
    found = best_quality_for_k(k_max)
    if found is not None:
        return k_max, found[0], found[1], True

    # If q=10 at requested k is still too large, binary-search lower k at q=10.
    lo_k, hi_k = 1, k_max
    best_k = None
    while lo_k <= hi_k:
        mid_k = (lo_k + hi_k) // 2
        res = try_encode(mid_k, 10)
        if res[3] <= target_bytes:
            best_k = mid_k
            lo_k = mid_k + 1
        else:
            hi_k = mid_k - 1

    if best_k is not None:
        found = best_quality_for_k(best_k)
        if found is not None:
            return best_k, found[0], found[1], True
        return best_k, 10, try_encode(best_k, 10), True

    # Even (k=1, q=10) exceeds target; return smallest achievable result honestly.
    return 1, 10, try_encode(1, 10), False

def calculate(req):
    p,uploaded_bytes=image_from_data(req.get("image"))
    A=np.asarray(req.get("matrix",[[2,1],[1,1]]),float)
    if A.shape!=(2,2) or not np.all(np.isfinite(A)) or np.max(abs(A))>20:
        raise ValueError("Enter a 2 by 2 matrix with finite values between -20 and 20.")
    quality = DEFAULT_JPEG_QUALITY
    k = int(req.get("k", 12))
    raw_target = req.get("target_kb")
    target_bytes = None
    if raw_target not in (None, ""):
        target_kb = float(raw_target)
        if not np.isfinite(target_kb) or target_kb <= 0:
            raise ValueError("Target size must be a positive number in KB.")
        target_bytes = max(1, int(round(target_kb * 1024)))

    stats=analyze(A); trans=transform(p,A) if stats["inverse"] is not None else None
    orig_img,orig_bytes=encode_jpeg(p, ORIGINAL_JPEG_QUALITY)
    trans_img,trans_bytes=encode_jpeg(trans, ORIGINAL_JPEG_QUALITY)

    target_met = None
    target_note = None
    if target_bytes is not None:
        decomp = np.linalg.svd(p.astype(float), full_matrices=False)
        k_used, q_used, (comp, metrics, comp_img, comp_bytes), target_met = fit_target_size(
            p, k, target_bytes, decomp
        )
        quality = q_used
        target_note = (
            f"Fitted ≤ {target_bytes/1024:.2f} KB using k={k_used}, q={q_used}"
            if target_met
            else f"Smallest achievable is {comp_bytes/1024:.2f} KB (above {target_bytes/1024:.2f} KB target)"
        )
    else:
        comp,metrics=compress(p,k)
        comp_img,comp_bytes=encode_jpeg(comp, quality)

    metrics.update({
        "output_quality": quality,
        "original_jpeg_bytes": orig_bytes,
        "compressed_bytes": comp_bytes,
        "transformed_jpeg_bytes": trans_bytes,
        "original_raw_bytes": int(p.nbytes),
        "uploaded_bytes": uploaded_bytes,
        "file_reduction": 100.0*(1.0-comp_bytes/orig_bytes) if orig_bytes>0 else 0.0,
        "target_bytes": target_bytes,
        "target_met": target_met,
        "target_note": target_note,
    })
    return {"original_image":orig_img,"transformed_image":trans_img,"compressed_image":comp_img,
            "math":stats,"compression":metrics,"shape":list(p.shape),"pixel_sample":p[:5,:5].tolist()}

class Handler(BaseHTTPRequestHandler):
    def reply(self,status,body,content_type):
        self.send_response(status); self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path in ("/","/index.html"):
            self.reply(200,(ROOT/"index.html").read_bytes(),"text/html; charset=utf-8")
        elif path=="/favicon.ico":
            self.send_response(204); self.end_headers()
        else:self.reply(404,b"Not found","text/plain")
    def do_POST(self):
        try:
            path=urlsplit(self.path).path
            if path not in ("/analyze","/analyze/","/api/analyze"):return self.reply(404,b"Not found","text/plain")
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<17*1024*1024: raise ValueError("Invalid request size")
            req=json.loads(self.rfile.read(n))
            self.reply(200,json.dumps(calculate(req),allow_nan=False).encode(),"application/json")
        except Exception as e:
            self.reply(400,json.dumps({"error":str(e)}).encode(),"application/json")

if __name__=="__main__":
    import argparse, os, socket
    parser=argparse.ArgumentParser()
    parser.add_argument("--host",default=os.environ.get("HOST","127.0.0.1"))
    parser.add_argument("--port",type=int,default=int(os.environ.get("PORT","8765")))
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    local_url=f"http://127.0.0.1:{args.port}"
    print("Smart Image Lab running at",local_url,flush=True)
    if args.host=="0.0.0.0":
        try:
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8",80)); lan_ip=s.getsockname()[0]
        except Exception:
            lan_ip=socket.gethostbyname(socket.gethostname())
        print(f"Network (LAN) URL: http://{lan_ip}:{args.port}",flush=True)
    if not args.no_browser and not os.environ.get("PORT"):
        threading.Timer(.5,lambda:webbrowser.open(local_url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
