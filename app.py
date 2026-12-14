import asyncio
import builtins
import glob
import hashlib
import io
import json
import os
import time
import platform
import random
import shlex
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import clip
import numpy as np
import pillow_heif
import rawpy
import requests
import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from PIL import Image

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

default_folder_name = Path("default_folder_name.txt").read_text().strip()
LAST_FOLDER_FILE = Path(__file__).parent / "last_folder.txt"
# 選んだ写真の置き場。写真の投稿の流れ（D:\\photo\\投稿\\ の 1_アユム候補 → 2_選んだ → 3_投稿済み / 4_見送り）の2段目
# 前はこのフォルダの中の good だった（2026-12-14 に移した）
GOOD_FOLDER = r"D:\photo\投稿\2_選んだ"


def get_last_folder() -> str:
    try:
        folder = LAST_FOLDER_FILE.read_text(encoding="utf-8").strip()
        if folder and os.path.isdir(folder):
            return folder
    except OSError:
        pass
    return default_folder_name


def remember_folder(folder: str):
    try:
        LAST_FOLDER_FILE.write_text(folder, encoding="utf-8")
    except OSError:
        pass


class AestheticPredictor(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.layers = nn.Sequential(
            nn.Linear(self.input_size, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.layers(x)


state_name = "sac+logos+ava1-l14-linearMSE.pth"
if not Path(state_name).exists():
    url = f"https://github.com/christophschuhmann/improved-aesthetic-predictor/blob/main/{state_name}?raw=true"
    r = requests.get(url)
    with open(state_name, "wb") as f:
        f.write(r.content)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

# モデル（CLIP ViT-L/14・LAION の頭・朋義さんの補正）は、使うときだけ GPU に載せる。
# 前は起動した時点で読み込み、画面を開いていなくても RAM 3GB と GPU を抱えたままだった（2026-11-07）。
# 画面を開いたら裏で読み込み始め（数秒〜十数秒）、IDLE 秒使われなければ手放す
IDLE = 15 * 60
PERSONAL_FILE = Path(__file__).parent / "personal_model.pt"
_m = {}
_m_lock = threading.Lock()
_m_last = [0.0]


def _models():
    """(clip_model, clip_preprocess, predictor, personal_head) を返す。まだ読んでいなければ読む"""
    _m_last[0] = time.time()
    with _m_lock:
        if not _m:
            t0 = time.time()
            pr = AestheticPredictor(768)
            pr.load_state_dict(torch.load(state_name, map_location=device))
            pr.to(device).eval()
            cm, cp = clip.load("ViT-L/14", device=device)
            # 朋義さんのモデル: 朋義さんが写真サイトとインスタに出した写真（同じ日の出さなかった写真との比較）と、
            # 「点数の高い写真」ページの ○✕ から学んだ補正 f。点数は LAION + f(x)。
            # 学習は アユムのリポジトリ ayumu-lab/research/biteki-model/train_ratings.py（model.pt をここに写したもの）
            ph = None
            if PERSONAL_FILE.exists():
                _pd = torch.load(PERSONAL_FILE, map_location=device)
                ph = nn.Sequential(nn.Dropout(0.2), nn.Linear(768, _pd["hidden"]), nn.GELU(),
                                   nn.Dropout(0.2), nn.Linear(_pd["hidden"], 1))
                ph.load_state_dict({k[2:]: v for k, v in _pd["state"].items()})   # 学習側は f.1 / f.4 の名前
                ph.to(device).eval()
            _m.update(clip=cm, prep=cp, pred=pr, personal=ph)
            print(f"models: loaded {time.time() - t0:.1f}s", flush=True)
        return _m["clip"], _m["prep"], _m["pred"], _m["personal"]


def _unload_when_idle():
    while True:
        time.sleep(60)
        if _m and time.time() - _m_last[0] > IDLE and not ml_lock.locked():
            with _m_lock:
                _m.clear()
            import gc
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            print("models: released", flush=True)


def _warm():
    threading.Thread(target=_models, daemon=True).start()


threading.Thread(target=_unload_when_idle, daemon=True).start()

MODELS = ["laion"] + (["personal"] if PERSONAL_FILE.exists() else [])
current_model = "laion"   # 評価に使っているモデル（画面で選ぶ）

# Serialize all ML inference through a single lock to avoid CUDA contention
ml_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

is_running = False
# path -> {"laion": 点数, "personal": 点数}（片方だけのこともある）
scores_cache: dict[str, dict] = {}
all_processed_images: list[tuple[str, float]] = []
history_index = -1
images_in_folder: list[str] = []
images_in_folder_index: dict[str, int] = {}
current_showing_index = -1
last_processed_folder = ""

eval_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval")

# Each entry is the list of files created by one save action (single or bulk)
save_log: list[list[str]] = []

CACHE_DIR = Path(__file__).parent / "score_cache"

# ---------------------------------------------------------------------------
# Persistent score cache (per folder, keyed by path + mtime + size)
# ---------------------------------------------------------------------------


def _cache_file(folder_path: str) -> Path:
    key = hashlib.md5(os.path.normcase(os.path.abspath(folder_path)).encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"{key}.json"


def _file_sig(path: str) -> Optional[list]:
    try:
        st = os.stat(path)
        return [st.st_mtime, st.st_size]
    except OSError:
        return None


def load_score_cache(folder_path: str, files: list[str]) -> dict[str, float]:
    cf = _cache_file(folder_path)
    if not cf.exists():
        return {}
    try:
        data = json.loads(cf.read_text(encoding="utf-8"))
    except Exception:
        return {}
    saved = data.get("scores", {})
    loaded = {}
    if data.get("model") == state_name:   # 前の形: [LAION の点数, mtime, size]
        for p in files:
            entry = saved.get(p)
            if entry and _file_sig(p) == entry[1:]:
                loaded[p] = {"laion": entry[0]}
    elif data.get("version") == 2:        # 今の形: [{"laion":..,"personal":..}, mtime, size]
        for p in files:
            entry = saved.get(p)
            if entry and _file_sig(p) == entry[1:]:
                loaded[p] = dict(entry[0])
    return loaded


def save_score_cache(folder_path: str):
    scores = {}
    for p, s in list(scores_cache.items()):
        sig = _file_sig(p)
        if sig:
            scores[p] = [s, *sig]
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        _cache_file(folder_path).write_text(
            json.dumps({"version": 2, "scores": scores}, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as e:
        print(f"Cache save failed: {e}")

# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def get_image_features(image):
    clip_model, clip_preprocess, _, _ = _models()
    img_t = clip_preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = clip_model.encode_image(img_t)
        feats /= feats.norm(dim=-1, keepdim=True)
    return feats.cpu().detach().numpy()


def rotate_by_exif(image):
    if not hasattr(image, "_getexif"):
        return image
    try:
        exif = image._getexif()
        if exif:
            orientation = exif.get(0x0112)
            if orientation == 3:
                image = image.rotate(180)
            elif orientation == 6:
                image = image.rotate(270, expand=True)
            elif orientation == 8:
                image = image.rotate(90, expand=True)
    except Exception:
        pass
    return image


def process_raw_image(image_path):
    with rawpy.imread(image_path) as raw:
        rgb = raw.postprocess(use_camera_wb=True, half_size=True, no_auto_bright=True, output_bps=8)
    return Image.fromarray(rgb)


def get_image(image_path: str) -> Image.Image:
    if image_path.lower().endswith(".heic"):
        heif_file = pillow_heif.read_heif(image_path)
        image = Image.frombytes(
            heif_file.mode, heif_file.size, heif_file.data, "raw", heif_file.mode, heif_file.stride
        )
    elif image_path.lower().endswith((".arw", ".nef")):
        jpg_path = os.path.splitext(image_path)[0] + ".JPG"
        if os.path.exists(jpg_path):
            image = Image.open(jpg_path)
        else:
            image = process_raw_image(image_path)
    else:
        image = Image.open(image_path)
    image = rotate_by_exif(image)
    image.thumbnail((1920, 1920), Image.LANCZOS)
    return image


def get_scores(image: Image.Image) -> dict:
    """CLIP の特徴を1回だけ作って、両方のモデルの点数を出す"""
    with ml_lock:
        x = torch.from_numpy(get_image_features(image)).to(device).float()
        _, _, predictor, personal_head = _models()
        with torch.no_grad():
            laion = predictor(x).item()
            out = {"laion": laion}
            if personal_head is not None:
                out["personal"] = laion + personal_head(x).item()
    return out


def score_of(path: str, model: str = None) -> float:
    """そのモデルの点数。記録に無ければ画像を読んで計算し、記録に足す"""
    model = model or current_model
    entry = scores_cache.get(path)
    if entry is None or model not in entry:
        entry = {**(entry or {}), **get_scores(get_image(path))}
        scores_cache[path] = entry
    return entry[model]


def image_to_jpeg_bytes(image: Image.Image, max_side: int = 1920, quality: int = 90) -> bytes:
    """表示用に JPEG にする。スマホからは max_side と quality を下げて頼まれる（採点は元の画像で行う）"""
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------


def find_files_in_folder(folder_path: str) -> list[str]:
    extensions = (".jpg", ".jpeg", ".arw", ".nef", ".heic")
    pattern = os.path.join(folder_path, "**", "*.*")
    return [f for f in glob.glob(pattern, recursive=True) if f.lower().endswith(extensions)]


def update_stack(folder_path: str) -> list[str]:
    global scores_cache, all_processed_images, history_index
    global images_in_folder, images_in_folder_index, last_processed_folder

    if folder_path != last_processed_folder or not images_in_folder:
        files = find_files_in_folder(folder_path)
        files.sort()
        images_in_folder[:] = files
        images_in_folder_index.clear()
        images_in_folder_index.update({p: i for i, p in enumerate(files)})
        scores_cache.clear()
        scores_cache.update(load_score_cache(folder_path, files))
        all_processed_images.clear()
        history_index = -1
        last_processed_folder = folder_path
        print(f"{len(images_in_folder)} images in {folder_path} ({len(scores_cache)} cached scores)")

    sample = list(images_in_folder)
    random.shuffle(sample)
    return sample[:100]


# ---------------------------------------------------------------------------
# Evaluation generator
# ---------------------------------------------------------------------------


def process_images(folder_path: str, threshold: float, min_show: float = None):
    current_images = update_stack(folder_path)
    try:
        yield from _process_loop(current_images, threshold, folder_path, MIN_SHOW if min_show is None else min_show)
    finally:
        save_score_cache(folder_path)


MIN_SHOW = 0.35   # 低い点数の写真を見せる最短の秒数（2026-11-07 朋義さん「もう少し時間かけて」）


def _process_loop(current_images, threshold, folder_path, min_show=MIN_SHOW):
    global is_running, current_showing_index, history_index
    total = len(current_images)
    new_count = 0
    last_shown = 0.0

    for i, image_path in enumerate(current_images):
        if not is_running:
            break
        try:
            known = image_path in scores_cache and current_model in scores_cache[image_path]
            score = score_of(image_path)
            if not known:
                new_count += 1
                if new_count % 20 == 0:
                    save_score_cache(folder_path)
            all_processed_images.append((image_path, score))
            history_index = len(all_processed_images) - 1
            current_showing_index = images_in_folder_index.get(image_path, -1)
            print(f"[{i + 1}/{total}] {os.path.basename(image_path)}: {score:.2f}")

            # 点数を計算済みの写真は一瞬で流れて見えないので、閾値に届かない写真も最低 MIN_SHOW 秒は見せる
            wait = min_show - (time.monotonic() - last_shown)
            if wait > 0 and score < threshold:
                time.sleep(wait)
            last_shown = time.monotonic()
            yield {"type": "update", "path": image_path, "score": score, "index": i + 1, "total": total}

            if score >= threshold:
                is_running = False
                break
        except Exception as e:
            print(f"Error {image_path}: {e}")

    yield {"type": "done"}


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------


def _cached_score(path: str) -> float:
    return score_of(path)


def nav_prev_folder():
    global current_showing_index, is_running
    is_running = False
    if not images_in_folder:
        return {"error": "画像が読み込まれていません"}
    if current_showing_index > 0:
        current_showing_index -= 1
        path = images_in_folder[current_showing_index]
        score = _cached_score(path)
        return {"path": path, "score": score, "status": f"前の写真 ({current_showing_index + 1}/{len(images_in_folder)})"}
    return {"error": "これ以上前の画像はありません"}


def nav_next_folder():
    global current_showing_index, is_running
    is_running = False
    if not images_in_folder:
        return {"error": "画像が読み込まれていません"}
    if current_showing_index < len(images_in_folder) - 1:
        current_showing_index += 1
        path = images_in_folder[current_showing_index]
        score = _cached_score(path)
        return {"path": path, "score": score, "status": f"次の写真 ({current_showing_index + 1}/{len(images_in_folder)})"}
    return {"error": "これ以上次の画像はありません"}


def nav_prev_history():
    global history_index, current_showing_index, is_running
    is_running = False
    if not all_processed_images:
        return {"error": "評価済み画像がありません"}
    if history_index > 0:
        history_index -= 1
        path, score = all_processed_images[history_index]
        current_showing_index = images_in_folder_index.get(path, current_showing_index)
        return {"path": path, "score": score, "status": f"履歴 ({history_index + 1}/{len(all_processed_images)})"}
    return {"error": "履歴の先頭です"}


def nav_next_history():
    global history_index, current_showing_index, is_running
    is_running = False
    if not all_processed_images:
        return {"error": "評価済み画像がありません"}
    if history_index < len(all_processed_images) - 1:
        history_index += 1
        path, score = all_processed_images[history_index]
        current_showing_index = images_in_folder_index.get(path, current_showing_index)
        return {"path": path, "score": score, "status": f"履歴 ({history_index + 1}/{len(all_processed_images)})"}
    return {"error": "履歴の末尾です"}


NAV_FUNCS = {
    "prev_folder": nav_prev_folder,
    "next_folder": nav_next_folder,
    "prev_history": nav_prev_history,
    "next_history": nav_next_history,
}

# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------


RAW_EXTS = (".nef", ".arw")
JPG_EXTS = (".jpg", ".jpeg", ".heic")


def companion_files(image_path: str) -> list[str]:
    """選んだ写真と、同じ名前の RAW / JPG をまとめて返す（拡張子の大文字小文字は問わない）。
    JPG を選んでも RAW を選んでも、両方そろって保存されるようにする。"""
    folder = os.path.dirname(image_path) or "."
    stem = os.path.splitext(os.path.basename(image_path))[0].lower()
    found = [image_path]
    try:
        names = os.listdir(folder)
    except OSError:
        return found
    for name in sorted(names):
        base, ext = os.path.splitext(name)
        p = os.path.join(folder, name)
        if base.lower() == stem and ext.lower() in RAW_EXTS + JPG_EXTS and os.path.normcase(p) != os.path.normcase(image_path):
            found.append(p)
    return found


def _file_hash(fp):
    h = hashlib.md5()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_one(src: str, good_folder: str, created: Optional[list]) -> bool:
    """1ファイルを good に写す。同じ中身が既にあれば写さず False"""
    dest_path = os.path.join(good_folder, os.path.basename(src))
    if os.path.exists(dest_path):
        if _file_hash(src) == _file_hash(dest_path):
            return False
        base, ext = os.path.splitext(dest_path)
        i = 2
        while os.path.exists(f"{base}-{i}{ext}"):
            i += 1
        dest_path = f"{base}-{i}{ext}"
    shutil.copy(src, dest_path)
    if created is not None:
        created.append(dest_path)
    return True


def copy_image(image_path: str, created: Optional[list] = None) -> str:
    """選んだ写真を good に保存する。同じ名前の RAW と JPG は両方とも保存する"""
    if not image_path:
        return "画像がありません"
    good_folder = GOOD_FOLDER
    os.makedirs(good_folder, exist_ok=True)
    files = companion_files(image_path)
    copied = [os.path.basename(f) for f in files if _copy_one(f, good_folder, created)]
    if not copied:
        return f"既に保存済み: {', '.join(os.path.basename(f) for f in files)}"
    return f"保存しました: {', '.join(copied)}"


def save_images(paths: list[str]) -> str:
    if not paths:
        return "画像がありません"
    created: list[str] = []
    messages = [copy_image(p, created) for p in paths]
    if created:
        save_log.append(created)
    if len(paths) == 1:
        return messages[0]
    done = sum(1 for m in messages if m.startswith("保存しました"))
    skipped = len(paths) - done
    return f"{done} 枚を保存しました（RAWとJPGの両方）" + (f"（{skipped} 枚は保存済み/失敗）" if skipped else "")


def undo_last_save() -> str:
    if not save_log:
        return "取り消せる保存がありません"
    created = save_log.pop()
    removed = 0
    for dest in created:
        try:
            os.remove(dest)
            removed += 1
        except OSError:
            pass
    return f"保存を取り消しました（{removed} 枚削除）"


LIGHTROOM_CANDIDATES = [
    r"C:\Program Files\Adobe\Adobe Lightroom Classic\Lightroom.exe",
    r"C:\Program Files\Adobe\Adobe Lightroom CC\lightroom.exe",
]


def find_original(image_path: str) -> str:
    for suffix in (".NEF", ".ARW"):
        raw_path = os.path.splitext(image_path)[0] + suffix
        if os.path.exists(raw_path):
            return raw_path
    return image_path


def open_in_lightroom(path: str) -> str:
    if not path or not os.path.exists(path):
        return "ファイルが見つかりません"
    exe = next((c for c in LIGHTROOM_CANDIDATES if os.path.exists(c)), None)
    if not exe:
        return "Lightroom が見つかりません"
    target = find_original(path)
    subprocess.Popen([exe, os.path.normpath(target)])
    return f"Lightroom で開きます: {os.path.basename(target)}"


def reveal_in_explorer(path: str) -> str:
    if not path or not os.path.exists(path):
        return "ファイルが見つかりません"
    if platform.system() == "Windows":
        subprocess.Popen(["explorer", f"/select,{os.path.normpath(path)}"])
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", "-R", path])
    else:
        subprocess.Popen(["xdg-open", os.path.dirname(path)])
    return "フォルダを開きました"


def open_saved_folder() -> str:
    folder = GOOD_FOLDER
    os.makedirs(folder, exist_ok=True)
    if platform.system() == "Windows":
        subprocess.Popen(["explorer", os.path.normpath(folder)])
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", folder])
    else:
        subprocess.Popen(["xdg-open", folder])
    return "保存先のフォルダを開きました"


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

app = FastAPI()

_static_dir = Path(__file__).parent / "static"


@app.get("/", response_class=HTMLResponse)
async def index():
    _warm()   # 画面を開いたら、フォルダを選んでいるあいだにモデルを読み始める
    return (_static_dir / "index.html").read_text(encoding="utf-8")


@app.get("/api/models")
async def models():
    return {"models": MODELS, "current": current_model}


@app.get("/api/default-folder")
async def get_default_folder():
    return {"folder": get_last_folder()}


IMAGE_EXTS = (".jpg", ".jpeg", ".arw", ".nef", ".heic")


def list_dirs(path: str) -> dict:
    """スマホのフォルダ選び用: path の下のフォルダと、直下の写真の枚数。path が空ならドライブの一覧"""
    if not path:
        drives = [f"{c}:\\" for c in "CDEFGH" if os.path.isdir(f"{c}:\\")]
        return {"path": "", "parent": None, "dirs": drives, "images": 0}
    path = os.path.normpath(path)
    if not os.path.isdir(path):
        return {"error": "フォルダが見つかりません"}
    dirs, images = [], 0
    try:
        with os.scandir(path) as it:
            for e in it:
                if e.name.startswith((".", "$")):
                    continue
                if e.is_dir(follow_symlinks=False):
                    dirs.append(e.name)
                elif e.name.lower().endswith(IMAGE_EXTS):
                    images += 1
    except OSError as e:
        return {"error": f"開けません: {e}"}
    parent = os.path.dirname(path)
    return {"path": path, "parent": "" if parent == path else parent,
            "dirs": sorted(dirs, key=str.lower), "images": images}


@app.get("/api/dirs")
async def dirs(path: str = ""):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, list_dirs, path)


@app.get("/api/browse")
async def browse():
    script = (
        "Add-Type -AssemblyName System.Windows.Forms;"
        "$d = New-Object System.Windows.Forms.FolderBrowserDialog;"
        "$d.Description = 'フォルダを選択';"
        "if ($d.ShowDialog() -eq 'OK') { Write-Output $d.SelectedPath }"
    )
    result = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True)
    folder = result.stdout.strip()
    if folder:
        remember_folder(folder)
    return {"folder": folder if folder else None}


@app.get("/api/image")
async def serve_image(path: str, max: int = 1920, q: int = 90):
    try:
        loop = asyncio.get_running_loop()
        img = await loop.run_in_executor(None, get_image, path)
        side = min(1920, builtins.max(400, max))
        quality = min(95, builtins.max(50, q))
        data = await loop.run_in_executor(None, image_to_jpeg_bytes, img, side, quality)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/evaluate")
async def evaluate(request: Request, folder: str = "", threshold: float = 5.0, show: float = None, model: str = "laion"):
    global current_model
    if model in MODELS:
        current_model = model
    # show: 閾値に届かない写真を見せる最短の秒数。スマホは画像が届くまでに時間がかかるので長めに頼む
    min_show = None if show is None else min(3.0, builtins.max(0.0, show))
    global is_running

    if folder and os.path.isdir(folder):
        remember_folder(folder)

    async def event_gen():
        global is_running
        is_running = True
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def worker():
            try:
                for result in process_images(folder, threshold, min_show):
                    asyncio.run_coroutine_threadsafe(q.put(result), loop)
            except Exception as e:
                asyncio.run_coroutine_threadsafe(q.put({"type": "error", "message": str(e)}), loop)
            finally:
                asyncio.run_coroutine_threadsafe(q.put(None), loop)

        fut = loop.run_in_executor(eval_executor, worker)

        try:
            while True:
                if await request.is_disconnected():
                    is_running = False
                    break
                try:
                    item = await asyncio.wait_for(q.get(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            is_running = False
            await fut

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/stop")
async def stop_eval():
    global is_running
    is_running = False
    return {"message": "停止しました"}


@app.get("/api/navigate")
async def navigate(direction: str):
    global is_running
    is_running = False  # stop any running evaluation first
    func = NAV_FUNCS.get(direction)
    if not func:
        return JSONResponse({"error": "Invalid direction"}, status_code=400)
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, func)
    return result


@app.post("/api/save")
async def save(request: Request):
    data = await request.json()
    path = data.get("path", "")
    loop = asyncio.get_running_loop()
    message = await loop.run_in_executor(None, save_images, [path] if path else [])
    return {"message": message}


@app.post("/api/undo-save")
async def undo_save():
    loop = asyncio.get_running_loop()
    return {"message": await loop.run_in_executor(None, undo_last_save)}


@app.post("/api/lightroom")
async def lightroom(request: Request):
    data = await request.json()
    return {"message": open_in_lightroom(data.get("path", ""))}


@app.post("/api/reveal")
async def reveal(request: Request):
    data = await request.json()
    return {"message": reveal_in_explorer(data.get("path", ""))}


@app.post("/api/open-saved")
async def open_saved():
    return {"message": open_saved_folder()}


# ── ローカルツール（WSL の serve.py、8888 番）への中継 ──
# 写真の台帳・似た写真・「いまいち」の記録はローカルツールにあるので、評価中の写真のパスを渡して使う。
# 画面からローカルツールを直接呼ぶと別のポート（別のオリジン）になるので、このサーバーが中継する。
LOCAL_TOOLS = os.environ.get("LOCAL_TOOLS_URL", "http://127.0.0.1:8888")   # localhost だと IPv6 を先に試して1回21秒待たされた


def _lt(method: str, path: str, **kw):
    try:
        r = requests.request(method, LOCAL_TOOLS + path, timeout=kw.pop("timeout", 30), **kw)
    except requests.RequestException as e:
        return None, f"ローカルツール（{LOCAL_TOOLS}）に届きませんでした: {type(e).__name__}"
    if r.headers.get("content-type", "").startswith("application/json"):
        d = r.json()
        return (d, None) if r.ok else (None, d.get("error") or f"ローカルツールが {r.status_code} を返しました")
    return (r, None) if r.ok else (None, f"ローカルツールが {r.status_code} を返しました")


def _photo_id(path: str):
    d, err = _lt("GET", "/api/photos/by-path", params={"path": path})
    return (d["id"], None) if d else (None, err)


@app.get("/api/lt/photo")
async def lt_photo(path: str):
    """評価中の写真の写真 ID（投稿ページ・似た写真・いまいちに使う）"""
    pid, err = await asyncio.get_running_loop().run_in_executor(None, _photo_id, path)
    return {"id": pid} if pid else JSONResponse({"error": err}, status_code=404)


@app.post("/api/lt/similar")
async def lt_similar(request: Request):
    data = await request.json()
    def work():
        pid = data.get("id")
        if not pid:
            pid, err = _photo_id(data.get("path", ""))
            if not pid:
                return None, err
        return _lt("POST", "/api/photos/similar", json={"id": pid, "k": int(data.get("k", 12))}, timeout=60)
    d, err = await asyncio.get_running_loop().run_in_executor(None, work)
    return d if d else JSONResponse({"error": err}, status_code=502)


@app.get("/api/lt/thumb")
async def lt_thumb(id: str, s: int = 360):
    r, err = await asyncio.get_running_loop().run_in_executor(None, lambda: _lt("GET", "/api/photos/thumb", params={"id": id, "s": s}))
    if err:
        return JSONResponse({"error": err}, status_code=502)
    return Response(content=r.content, media_type=r.headers.get("content-type", "image/jpeg"), headers={"Cache-Control": "max-age=3600"})


@app.post("/api/lt/rate")
async def lt_rate(request: Request):
    """いまいち（rating -1）。ローカルツールの評価の記録（次の好みのモデル作りに使う）に入る"""
    data = await request.json()
    def work():
        pid = data.get("id")
        if not pid:
            pid, err = _photo_id(data.get("path", ""))
            if not pid:
                return None, err
        return _lt("POST", "/api/photos/rate", json={"id": pid, "rating": data.get("rating", -1), "model": "biteki"})
    d, err = await asyncio.get_running_loop().run_in_executor(None, work)
    return d if d else JSONResponse({"error": err}, status_code=502)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="info")
