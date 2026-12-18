"""FieldEye demo: soil / crop / weed segmentation with the hybrid CNN-Transformer.

    CKPT=outputs/hybrid_best.pt python app.py        then open http://127.0.0.1:7860

The page at / is the FieldEye interface (ui/index.html). The plain Gradio interface is kept at /gradio.
Environment variables: CKPT (checkpoint path, default outputs/hybrid_best.pt), PORT (default 7860),
SHARE=1 (serve only the plain Gradio interface with a temporary public link, useful from Colab).
"""
import base64, hashlib, io, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from model import HybridSeg, PALETTE, MEAN, STD

ROOT = Path(__file__).parent
CKPT = os.environ.get("CKPT", "outputs/hybrid_best.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TILE, STRIDE, DIV = 1024, 768, 16   # model validated on 1024x1024; 4 stride-2 stages -> sides must be multiples of 16
ALPHA = 0.45
EXAMPLES_DIR = ROOT / "examples"
MAX_SIDE = 4096                     # larger uploads are downscaled before inference

_model = None
def get_model():
    global _model
    if _model is None:
        if not os.path.exists(CKPT):
            raise FileNotFoundError(f"Checkpoint not found: {CKPT}. Put hybrid_best.pt in outputs/ or set the CKPT environment variable.")
        m = HybridSeg(use_transformer=True)
        m.load_state_dict(torch.load(CKPT, map_location=DEVICE))
        _model = m.to(DEVICE).eval()
    return _model

def _run(model, x):
    """x: 1x3xHxW with H, W multiples of 16 -> softmax probabilities 1x3xHxW."""
    with torch.no_grad(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        return model(x).float().softmax(1)

def _positions(n):
    if n <= TILE: return [0]
    pos = list(range(0, n - TILE + 1, STRIDE))
    if pos[-1] != n - TILE: pos.append(n - TILE)
    return pos

def predict_mask(img: np.ndarray) -> np.ndarray:
    """img: HxWx3 uint8 -> HxW uint8 class map (0 soil, 1 crop, 2 weed), any size."""
    model = get_model()
    h, w = img.shape[:2]
    x = (img.astype(np.float32) / 255.0 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    x = torch.from_numpy(x).permute(2, 0, 1)[None].to(DEVICE)
    # reflect-pad to a multiple of 16 (and to at least 16 so tiny images work)
    ph, pw = (-h) % DIV, (-w) % DIV
    mode = "reflect" if h > 1 and w > 1 and ph < h and pw < w else "replicate"
    x = F.pad(x, (0, pw, 0, ph), mode=mode)
    H, W = x.shape[-2:]
    if H <= TILE and W <= TILE:
        probs = _run(model, x)
    else:  # tile with overlap, average probabilities
        probs = torch.zeros(1, 3, H, W, device=DEVICE); cnt = torch.zeros(1, 1, H, W, device=DEVICE)
        for y0 in _positions(H):
            for x0 in _positions(W):
                th, tw = min(TILE, H - y0), min(TILE, W - x0)
                probs[..., y0:y0 + th, x0:x0 + tw] += _run(model, x[..., y0:y0 + th, x0:x0 + tw])
                cnt[..., y0:y0 + th, x0:x0 + tw] += 1
        probs /= cnt
    return probs.argmax(1)[0, :h, :w].cpu().numpy().astype(np.uint8)

def coverage(pred: np.ndarray) -> dict:
    """Share of each class in percent, pixel counts, and the weed share of the vegetation."""
    px = [int((pred == c).sum()) for c in range(3)]
    share = [100.0 * p / pred.size for p in px]
    plants = px[1] + px[2]
    return {"soil": share[0], "crop": share[1], "weed": share[2], "soil_px": px[0], "crop_px": px[1], "weed_px": px[2],
            "weed_of_vegetation": 100.0 * px[2] / plants if plants else None}

# ----------------------------------------------------------------------------------------------
# FieldEye interface (ui/index.html) and its small JSON API
# ----------------------------------------------------------------------------------------------
def _edge(m: np.ndarray) -> np.ndarray:
    """Boundary pixels of a boolean mask (4-neighbourhood)."""
    inner = m.copy()
    inner[1:, :] &= m[:-1, :]; inner[:-1, :] &= m[1:, :]; inner[:, 1:] &= m[:, :-1]; inner[:, :-1] &= m[:, 1:]
    return m & ~inner

def overlay_png(pred: np.ndarray) -> str:
    """Transparent PNG (data URL) with crop in green and weed in red, to lay over the photo in the browser."""
    crop, weed = pred == 1, pred == 2
    rgba = np.zeros((*pred.shape, 4), np.uint8)
    rgba[crop] = (86, 200, 74, 150); rgba[_edge(crop)] = (38, 104, 36, 235)
    rgba[weed] = (214, 52, 30, 215); rgba[_edge(weed)] = (255, 240, 232, 255)
    buf = io.BytesIO(); Image.fromarray(rgba).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

api = FastAPI(title="FieldEye")

@api.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "ui" / "index.html").read_text(encoding="utf-8")

@api.get("/api/info")
def info():
    names = sorted(p.name for p in EXAMPLES_DIR.glob("*.png")) if EXAMPLES_DIR.exists() else []
    return {"checkpoint": CKPT, "checkpoint_found": os.path.exists(CKPT), "device": DEVICE, "examples": names}

_cache = {}                         # results by image content, so a photo analysed once comes back at once

@api.post("/api/segment")
async def segment_api(file: UploadFile = File(...)):
    data = await file.read()
    key = hashlib.sha1(data).hexdigest() + CKPT
    if key in _cache:
        return {**_cache[key], "cached": True}
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        return JSONResponse({"error": "This file could not be read as an image. Use a PNG or JPG photo."}, status_code=400)
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    t0 = time.time()
    try:
        pred = predict_mask(np.array(im))
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    result = {**coverage(pred), "width": im.width, "height": im.height, "seconds": round(time.time() - t0, 2),
              "device": DEVICE, "overlay": overlay_png(pred)}
    if len(_cache) >= 12: _cache.pop(next(iter(_cache)))
    _cache[key] = result
    return {**result, "cached": False}

if EXAMPLES_DIR.exists():
    api.mount("/examples", StaticFiles(directory=str(EXAMPLES_DIR)), name="examples")

# ----------------------------------------------------------------------------------------------
# Plain Gradio interface (served at /gradio, and alone when SHARE=1). The FieldEye page does not
# depend on it: if Gradio is missing or fails to load, the page at / still works.
# ----------------------------------------------------------------------------------------------
app, demo = api, None
try:
    import gradio as gr

    def segment(image):
        if image is None: raise gr.Error("Upload a field image.")
        img = np.array(Image.fromarray(image).convert("RGB"))
        try:
            pred = predict_mask(img)
        except FileNotFoundError as e:
            raise gr.Error(str(e))
        mask = PALETTE[pred]
        overlay = ((1 - ALPHA) * img + ALPHA * mask).astype(np.uint8)
        c = coverage(pred)
        summary = (f"Weed coverage: {c['weed']:.2f} % of the image\n"
                   f"Crop coverage: {c['crop']:.2f} %   |   Soil: {c['soil']:.2f} %\n"
                   + (f"Weeds are {c['weed_of_vegetation']:.1f} % of the vegetation" if c["weed_of_vegetation"] is not None else "No vegetation detected"))
        return mask, overlay, summary

    examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.png")) if EXAMPLES_DIR.exists() else None
    kwargs = dict(
        fn=segment,
        inputs=gr.Image(type="numpy", label="Field image"),
        outputs=[gr.Image(label="Segmentation mask (soil = brown, crop = green, weed = red)"),
                 gr.Image(label="Overlay"),
                 gr.Textbox(label="Coverage (share of pixels per class)", lines=3)],
        title="FieldEye: weed segmentation",
        description="Hybrid CNN-Transformer trained from scratch on PhenoBench. Upload a top-down field image or click an example. "
                    "Any image size is accepted (padded to a multiple of 16; larger than 1024 px is tiled).",
        examples=examples or None,
        cache_examples=False,
    )
    try:
        demo = gr.Interface(flagging_mode="never", **kwargs)       # Gradio 5 and later
    except TypeError:
        demo = gr.Interface(allow_flagging="never", **kwargs)      # Gradio 4
    app = gr.mount_gradio_app(api, demo, path="/gradio")
except Exception as e:                                             # keep the FieldEye page alive without Gradio
    print("Plain Gradio view not available:", repr(e))

if __name__ == "__main__":
    if os.environ.get("SHARE", "0") == "1" and demo is not None:
        demo.launch(share=True)
    else:
        import uvicorn
        port = int(os.environ.get("PORT", 7860))
        print(f"FieldEye is running: open http://127.0.0.1:{port} in your browser. Press Ctrl+C to stop.")
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
