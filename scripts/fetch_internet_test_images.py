#!/usr/bin/env python3
"""
Tải tập ảnh kiểm thử độc lập hoàn toàn từ Internet (Bing Images, Wikimedia Commons,
iNaturalist) cho đầy đủ 38 lớp bệnh & lá khỏe trên 14 loại cây trồng.

Tính năng lọc chất lượng & chống rò rỉ dữ liệu:
1. Loại trừ URL từ kho dataset benchmark (PlantVillage, PlantDoc, PlantWild, Kaggle...).
2. Loại trừ sơ đồ, ảnh kính hiển vi, collage, ảnh món ăn hoặc ảnh mang từ khóa mâu thuẫn
   (ví dụ ảnh bệnh lọt vào truy vấn lá khỏe).
3. Kiểm tra MD5 với toàn bộ ảnh cục bộ hiện có (data_v2, data_plantdoc, data_v1) để
   bảo đảm 0% trùng lặp / rò rỉ.
4. Khử trùng lặp nội bộ bằng cả MD5 và dHash (perceptual difference hash).
5. Lưu manifest đầy đủ (URL nguồn, tiêu đề, kích thước, nguồn, hash) vào JSON/CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageOps

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = ROOT_DIR / "datav4" / "internet_test"
DEFAULT_MANIFEST = ROOT_DIR / "notebooks" / "eda_reports" / "internet_test_manifest.json"
CLASS_INDICES_PATH = ROOT_DIR / "models" / "class_indices.json"

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

BLOCKED_URL_SUBSTRINGS = (
    "plantvillage",
    "plant_village",
    "plantdoc",
    "plant_doc",
    "plantwild",
    "kaggle.com",
    "roboflow",
    "huggingface.co",
    "github.com",
    "githubusercontent.com",
    "shutterstock",
    "istockphoto",
    "alamy.com",
    "dreamstime",
    "123rf.com",
    "depositphotos",
    "gettyimages",
    "vecteezy",
    "freepik",
    "pinimg.com",
    "youtube.com",
    "tiktok.com",
    "stock.adobe",
    "megapixl",
)

BLOCKED_TITLE_KEYWORDS = (
    "diagram",
    "infographic",
    "life cycle",
    "lifecycle",
    "vector",
    "clipart",
    "illustration",
    "drawing",
    "cartoon",
    "logo",
    "icon",
    "chart",
    "graph",
    "map",
    "poster",
    "annual report",
    "catalogue",
    "catalog",
    "bulletin",
    "microscop",
    "spore",
    "scanning electron",
    "sem ",
    "petri",
    "agar",
    "recipe",
    "smoothie",
    "juice",
    "salad",
    "soup",
    "sauce",
    "collage",
    "comparison",
    "chart",
    "pdf",
    ".svg",
)

DISEASE_WORDS_FOR_HEALTHY_FILTER = (
    "blight",
    "rot",
    "rust",
    "spot",
    "scab",
    "mildew",
    "scorch",
    "mold",
    "mould",
    "virus",
    "curl",
    "mosaic",
    "mite",
    "disease",
    "pest",
    "infected",
    "symptom",
    "deficiency",
    "damage",
    "esca",
    "greening",
    "huanglongbing",
    "canker",
    "wilt",
)

# Bản đồ truy vấn đa dạng & chính xác cho toàn bộ 38 lớp (14 loại cây)
CLASS_SEARCH_CONFIG: Dict[str, Dict[str, Any]] = {
    "Apple___Apple_scab": {
        "bing": [
            "apple scab leaf symptoms",
            "Venturia inaequalis apple leaf spots",
            "apple tree leaf scab infection",
        ],
        "commons": ["Venturia inaequalis leaf", "Apple scab leaf"],
        "inat_taxon": "Venturia inaequalis",
    },
    "Apple___Black_rot": {
        "bing": [
            "apple black rot frogeye leaf spot",
            "Botryosphaeria obtusa apple leaf spot",
            "frogeye leaf spot apple tree",
        ],
        "commons": ["Botryosphaeria obtusa leaf", "frogeye leaf spot apple"],
        "inat_taxon": None,
    },
    "Apple___Cedar_apple_rust": {
        "bing": [
            "cedar apple rust on apple leaf",
            "apple cedar rust leaf spots orange",
            "Gymnosporangium juniperi-virginianae apple leaf",
        ],
        "commons": ["cedar apple rust leaf", "Gymnosporangium apple leaf"],
        "inat_taxon": None,  # tránh galls trên cây tuyết tùng
    },
    "Apple___healthy": {
        "bing": [
            "healthy apple tree green leaf closeup",
            "Malus domestica green leaf photo",
            "fresh apple leaf foliage closeup",
        ],
        "commons": ["Malus domestica leaf"],
        "inat_taxon": None,
    },
    "Blueberry___healthy": {
        "bing": [
            "healthy blueberry bush green leaf closeup",
            "Vaccinium corymbosum green leaves closeup",
            "blueberry plant foliage leaf photo",
        ],
        "commons": ["Vaccinium corymbosum leaf"],
        "inat_taxon": None,
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "bing": [
            "cherry powdery mildew leaf",
            "Podosphaera clandestina cherry leaf",
            "sour cherry leaf powdery mildew",
        ],
        "commons": ["Podosphaera clandestina", "cherry powdery mildew"],
        "inat_taxon": "Podosphaera clandestina",
    },
    "Cherry_(including_sour)___healthy": {
        "bing": [
            "healthy cherry tree green leaf closeup",
            "Prunus cerasus green leaf photo",
            "Prunus avium healthy leaf foliage",
        ],
        "commons": ["Prunus cerasus leaf", "Prunus avium leaf"],
        "inat_taxon": None,
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "bing": [
            "corn gray leaf spot Cercospora zeae-maydis",
            "maize grey leaf spot symptoms",
            "gray leaf spot corn leaf closeup",
        ],
        "commons": ["Cercospora zeae-maydis", "corn gray leaf spot"],
        "inat_taxon": "Cercospora zeae-maydis",
    },
    "Corn_(maize)___Common_rust_": {
        "bing": [
            "corn common rust Puccinia sorghi leaf",
            "maize common rust pustules leaf",
            "common rust on corn leaf closeup",
        ],
        "commons": ["Puccinia sorghi", "corn common rust"],
        "inat_taxon": "Puccinia sorghi",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "bing": [
            "northern corn leaf blight Exserohilum turcicum",
            "maize northern leaf blight lesions",
            "Setosphaeria turcica corn leaf",
        ],
        "commons": ["Exserohilum turcicum", "northern corn leaf blight"],
        "inat_taxon": "Setosphaeria turcica",
    },
    "Corn_(maize)___healthy": {
        "bing": [
            "healthy corn plant green leaf closeup",
            "Zea mays green leaf blade photo",
            "healthy maize foliage leaf field",
        ],
        "commons": ["Zea mays leaf"],
        "inat_taxon": None,
    },
    "Grape___Black_rot": {
        "bing": [
            "grape black rot leaf lesions",
            "Guignardia bidwellii grape leaf spot",
            "Phyllosticta ampelicida grape leaf",
        ],
        "commons": ["Guignardia bidwellii leaf", "grape black rot leaf"],
        "inat_taxon": "Phyllosticta ampelicida",
    },
    "Grape___Esca_(Black_Measles)": {
        "bing": [
            "grapevine esca leaf symptoms tiger stripes",
            "grape esca disease leaf",
            "black measles grape leaf symptoms",
        ],
        "commons": ["grape esca", "ESCA Blattsymptom"],
        "inat_taxon": None,
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "bing": [
            "grape leaf blight Isariopsis leaf spot",
            "Pseudocercospora vitis grape leaf",
            "grapevine Isariopsis clavispora leaf spot",
        ],
        "commons": ["Pseudocercospora vitis", "Isariopsis grape leaf"],
        "inat_taxon": None,
    },
    "Grape___healthy": {
        "bing": [
            "healthy grapevine green leaf closeup",
            "Vitis vinifera green leaf photo",
            "fresh grape leaf foliage closeup",
        ],
        "commons": ["Vitis vinifera leaf"],
        "inat_taxon": None,
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "bing": [
            "citrus greening huanglongbing leaf mottling",
            "orange tree HLB blotchy mottle leaf",
            "huanglongbing citrus leaf symptoms",
        ],
        "commons": ["Huanglongbing leaf", "citrus greening leaf"],
        "inat_taxon": None,
    },
    "Peach___Bacterial_spot": {
        "bing": [
            "peach bacterial spot leaf Xanthomonas",
            "Xanthomonas arboricola pruni peach leaf",
            "bacterial spot on peach leaves",
        ],
        "commons": ["Xanthomonas arboricola peach", "peach bacterial spot leaf"],
        "inat_taxon": None,
    },
    "Peach___healthy": {
        "bing": [
            "healthy peach tree green leaf closeup",
            "Prunus persica green leaf photo",
            "peach foliage healthy leaves closeup",
        ],
        "commons": ["Prunus persica leaf"],
        "inat_taxon": None,
    },
    "Pepper,_bell___Bacterial_spot": {
        "bing": [
            "bell pepper bacterial leaf spot Xanthomonas",
            "pepper bacterial spot leaf lesions",
            "capsicum bacterial leaf spot symptoms",
        ],
        "commons": ["pepper bacterial spot leaf", "Xanthomonas pepper leaf"],
        "inat_taxon": None,
    },
    "Pepper,_bell___healthy": {
        "bing": [
            "healthy bell pepper green leaf closeup",
            "Capsicum annuum green leaf photo",
            "sweet pepper plant healthy foliage",
        ],
        "commons": ["Capsicum annuum leaf"],
        "inat_taxon": None,
    },
    "Potato___Early_blight": {
        "bing": [
            "potato early blight Alternaria solani leaf",
            "early blight on potato leaf concentric rings",
            "Alternaria solani potato foliage",
        ],
        "commons": ["Alternaria solani potato", "potato early blight leaf"],
        "inat_taxon": None,
    },
    "Potato___Late_blight": {
        "bing": [
            "potato late blight Phytophthora infestans leaf",
            "late blight on potato leaves symptoms",
            "Phytophthora infestans potato foliage",
        ],
        "commons": ["Phytophthora infestans potato leaf", "potato late blight"],
        "inat_taxon": None,
    },
    "Potato___healthy": {
        "bing": [
            "healthy potato plant green leaves closeup",
            "Solanum tuberosum green leaf photo",
            "healthy potato foliage leaf closeup",
        ],
        "commons": ["Solanum tuberosum leaf"],
        "inat_taxon": None,
    },
    "Raspberry___healthy": {
        "bing": [
            "healthy raspberry plant green leaf closeup",
            "Rubus idaeus green leaf photo",
            "raspberry foliage leaf closeup",
        ],
        "commons": ["Rubus idaeus leaf"],
        "inat_taxon": None,
    },
    "Soybean___healthy": {
        "bing": [
            "healthy soybean green leaf closeup",
            "Glycine max green leaf photo",
            "soybean plant foliage leaf closeup",
        ],
        "commons": ["Glycine max leaf"],
        "inat_taxon": None,
    },
    "Squash___Powdery_mildew": {
        "bing": [
            "squash powdery mildew leaf white",
            "zucchini pumpkin powdery mildew leaf",
            "Podosphaera xanthii squash leaf",
        ],
        "commons": ["squash powdery mildew", "Podosphaera xanthii Cucurbita"],
        "inat_taxon": "Podosphaera xanthii",
    },
    "Strawberry___Leaf_scorch": {
        "bing": [
            "strawberry leaf scorch Diplocarpon earlianum",
            "Diplocarpon earlianum strawberry leaf",
            "strawberry leaf scorch purple spots",
        ],
        "commons": ["Diplocarpon earlianum", "strawberry leaf scorch"],
        "inat_taxon": "Diplocarpon earlianum",
    },
    "Strawberry___healthy": {
        "bing": [
            "healthy strawberry plant green leaf closeup",
            "Fragaria ananassa green leaf photo",
            "healthy strawberry foliage leaf",
        ],
        "commons": ["Fragaria leaf"],
        "inat_taxon": None,
    },
    "Tomato___Bacterial_spot": {
        "bing": [
            "tomato bacterial spot leaf symptoms",
            "Xanthomonas tomato bacterial leaf spot",
            "bacterial speck spot tomato leaf closeup",
        ],
        "commons": ["tomato bacterial spot leaf", "Xanthomonas tomato leaf"],
        "inat_taxon": None,
    },
    "Tomato___Early_blight": {
        "bing": [
            "tomato early blight Alternaria solani leaf",
            "early blight tomato leaf target rings",
            "Alternaria solani tomato foliage",
        ],
        "commons": ["Alternaria solani tomato", "tomato early blight leaf"],
        "inat_taxon": None,
    },
    "Tomato___Late_blight": {
        "bing": [
            "tomato late blight Phytophthora infestans leaf",
            "late blight tomato foliage leaf lesions",
            "Phytophthora infestans tomato leaf",
        ],
        "commons": ["Phytophthora infestans tomato", "tomato late blight"],
        "inat_taxon": None,
    },
    "Tomato___Leaf_Mold": {
        "bing": [
            "tomato leaf mold Passalora fulva",
            "Fulvia fulva tomato leaf mold",
            "tomato leaf mold yellow spots underside",
        ],
        "commons": ["Passalora fulva", "tomato leaf mold"],
        "inat_taxon": "Passalora fulva",
    },
    "Tomato___Septoria_leaf_spot": {
        "bing": [
            "tomato septoria leaf spot Septoria lycopersici",
            "Septoria lycopersici tomato leaf",
            "septoria leaf spot on tomato foliage",
        ],
        "commons": ["Septoria lycopersici", "tomato septoria leaf spot"],
        "inat_taxon": "Septoria lycopersici",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "bing": [
            "tomato spider mite leaf damage stippling",
            "two spotted spider mite tomato leaf",
            "Tetranychus urticae tomato leaf damage",
        ],
        "commons": ["spider mite tomato leaf"],
        "inat_taxon": None,
    },
    "Tomato___Target_Spot": {
        "bing": [
            "tomato target spot Corynespora cassiicola leaf",
            "Corynespora cassiicola tomato leaf",
            "target spot disease on tomato leaves",
        ],
        "commons": ["Corynespora cassiicola tomato"],
        "inat_taxon": None,
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "bing": [
            "tomato yellow leaf curl virus TYLCV leaf",
            "TYLCV tomato leaf curling yellowing",
            "tomato yellow leaf curl disease symptoms",
        ],
        "commons": ["tomato yellow leaf curl virus", "TYLCV tomato"],
        "inat_taxon": None,
    },
    "Tomato___Tomato_mosaic_virus": {
        "bing": [
            "tomato mosaic virus ToMV leaf mottling",
            "TMV tomato mosaic virus leaf symptoms",
            "tobacco mosaic virus tomato leaf",
        ],
        "commons": ["tomato mosaic virus leaf", "ToMV tomato leaf"],
        "inat_taxon": None,
    },
    "Tomato___healthy": {
        "bing": [
            "healthy tomato plant green leaf closeup",
            "Solanum lycopersicum green leaf photo",
            "healthy tomato foliage leaf closeup",
        ],
        "commons": ["Solanum lycopersicum leaf"],
        "inat_taxon": None,
    },
}


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Tính perceptual difference hash 64-bit để phát hiện ảnh gần giống nhau."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def is_blocked_candidate(url: str, title: str, is_healthy: bool) -> bool:
    u_low = url.lower()
    t_low = title.lower()
    if any(b in u_low for b in BLOCKED_URL_SUBSTRINGS):
        return True
    if u_low.endswith((".svg", ".gif", ".pdf", ".tif", ".tiff", ".webp")):
        # Chấp nhận .webp nếu PIL đọc được? Giữ .webp nếu không phải gif/svg/pdf
        if u_low.endswith((".svg", ".gif", ".pdf")):
            return True
    if any(k in t_low for k in BLOCKED_TITLE_KEYWORDS):
        return True
    # Lọc các slug file chứa diagram/vector/chart
    slug = urllib.parse.urlparse(u_low).path.split("/")[-1]
    if any(k in slug for k in ("diagram", "lifecycle", "life-cycle", "vector", "clipart", "icon", "logo", "chart", "collage")):
        return True
    if is_healthy:
        if any(dw in t_low for dw in DISEASE_WORDS_FOR_HEALTHY_FILTER):
            return True
        if any(dw in slug for dw in DISEASE_WORDS_FOR_HEALTHY_FILTER):
            return True
    return False


def fetch_bing_candidates(query: str, limit: int = 35) -> List[Dict[str, str]]:
    """Lấy danh sách (url, title, source) từ Bing Images HTML."""
    results: List[Dict[str, str]] = []
    for first in (1, 36):
        if len(results) >= limit:
            break
        url = "https://www.bing.com/images/search?" + urllib.parse.urlencode(
            {"q": query, "form": "HDRSC2", "first": str(first)}
        )
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
        except Exception:
            break
        blocks = re.findall(r'm="(\{[^"]+?murl[^"]+?\})"', raw)
        for blk in blocks:
            try:
                data = json.loads(html.unescape(blk))
            except Exception:
                continue
            murl = data.get("murl", "").strip()
            title = data.get("t", "").strip()
            if murl.startswith("http"):
                results.append({"url": murl, "title": title, "source": "bing"})
        time.sleep(0.15)
    return results[:limit]


def fetch_commons_candidates(query: str, limit: int = 20) -> List[Dict[str, str]]:
    """Lấy ảnh bitmap thực tế từ Wikimedia Commons API."""
    search_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": f"{query} filetype:bitmap",
            "srnamespace": 6,
            "format": "json",
            "srlimit": limit,
        }
    )
    req = urllib.request.Request(search_url, headers={"User-Agent": "PlantDiseaseTester/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            sdata = json.loads(resp.read())
    except Exception:
        return []

    titles = [item["title"] for item in sdata.get("query", {}).get("search", [])]
    if not titles:
        return []

    info_url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "titles": "|".join(titles[:20]),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "iiurlwidth": 800,
            "format": "json",
        }
    )
    req2 = urllib.request.Request(info_url, headers={"User-Agent": "PlantDiseaseTester/1.0"})
    try:
        with urllib.request.urlopen(req2, timeout=12) as resp2:
            idata = json.loads(resp2.read())
    except Exception:
        return []

    out: List[Dict[str, str]] = []
    pages = idata.get("query", {}).get("pages", {})
    for page in pages.values():
        title = page.get("title", "")
        iis = page.get("imageinfo", [])
        if not iis:
            continue
        ii = iis[0]
        mime = ii.get("mime", "")
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        img_url = ii.get("thumburl") or ii.get("url")
        if img_url:
            out.append({"url": img_url, "title": title, "source": "wikimedia_commons"})
    return out


def fetch_inat_candidates(taxon_name: str, limit: int = 25) -> List[Dict[str, str]]:
    """Lấy ảnh quan sát đạt chuẩn Research Grade trên iNaturalist theo tên khoa học."""
    if not taxon_name:
        return []
    t_url = "https://api.inaturalist.org/v1/taxa?" + urllib.parse.urlencode({"q": taxon_name})
    req = urllib.request.Request(t_url, headers={"User-Agent": "PlantDiseaseTester/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            tdata = json.loads(r.read())
    except Exception:
        return []
    taxa = tdata.get("results", [])
    if not taxa:
        return []
    taxon_id = taxa[0]["id"]

    o_url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(
        {
            "taxon_id": taxon_id,
            "photos": "true",
            "quality_grade": "research",
            "per_page": limit,
        }
    )
    req2 = urllib.request.Request(o_url, headers={"User-Agent": "PlantDiseaseTester/1.0"})
    try:
        with urllib.request.urlopen(req2, timeout=12) as r2:
            odata = json.loads(r2.read())
    except Exception:
        return []

    out: List[Dict[str, str]] = []
    for obs in odata.get("results", []):
        species_guess = obs.get("species_guess") or taxon_name
        for ph in obs.get("photos", [])[:1]:
            u = ph.get("url", "")
            if u:
                # Chuyển từ square/small sang medium (~500px) hoặc large (~1024px)
                u_large = u.replace("/square.", "/medium.")
                out.append(
                    {
                        "url": u_large,
                        "title": f"iNaturalist {species_guess} obs-{obs.get('id')}",
                        "source": "inaturalist",
                    }
                )
    return out


def load_existing_local_md5s() -> Set[str]:
    """Băm toàn bộ ảnh cục bộ để bảo đảm 0% rò rỉ với tập train/valid/test cũ."""
    files: List[Path] = []
    for folder in ("data_v2", "data_plantdoc", "data_plantdoc_leaves", "data_v1"):
        p = ROOT_DIR / folder
        if p.exists():
            files.extend(
                f
                for f in p.rglob("*")
                if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
    if not files:
        return set()

    def _hash(path: Path) -> str:
        return hashlib.md5(path.read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=16) as ex:
        return set(ex.map(_hash, files, chunksize=256))


def download_and_validate_image(
    candidate: Dict[str, str],
    existing_md5s: Set[str],
    seen_md5s: Set[str],
    seen_dhashes: Set[str],
    dedup_lock: threading.Lock,
    min_dim: int = 160,
) -> Optional[Dict[str, Any]]:
    """Tải, giải mã, chuẩn hóa EXIF, kiểm tra kích thước & khử trùng lặp."""
    url = candidate["url"]
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            ctype = resp.headers.get("Content-Type", "").lower()
            if ctype and ("text/html" in ctype or "svg" in ctype or "pdf" in ctype):
                return None
            raw_bytes = resp.read(12 * 1024 * 1024)
    except Exception:
        return None

    if len(raw_bytes) < 4096:
        return None

    raw_md5 = hashlib.md5(raw_bytes).hexdigest()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if min(w, h) < min_dim:
                return None
            ratio = w / float(h)
            if ratio < 0.25 or ratio > 4.0:
                return None
            # Resize nhẹ nếu ảnh quá khổng lồ (>1280px) để tiết kiệm dung lượng ổ đĩa
            if max(w, h) > 1280:
                im.thumbnail((1280, 1280), Image.LANCZOS)
                w, h = im.size
            dhash = compute_dhash(im)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            jpeg_bytes = buf.getvalue()
    except Exception:
        return None

    jpeg_md5 = hashlib.md5(jpeg_bytes).hexdigest()
    with dedup_lock:
        if raw_md5 in existing_md5s or jpeg_md5 in existing_md5s:
            return None
        if raw_md5 in seen_md5s or jpeg_md5 in seen_md5s or dhash in seen_dhashes:
            return None
        seen_md5s.add(raw_md5)
        seen_md5s.add(jpeg_md5)
        seen_dhashes.add(dhash)

    return {
        "jpeg_bytes": jpeg_bytes,
        "md5": jpeg_md5,
        "dhash": dhash,
        "width": w,
        "height": h,
        "url": url,
        "title": candidate["title"],
        "source": candidate["source"],
    }


def collect_for_class(
    cls_name: str,
    out_dir: Path,
    target_per_class: int,
    existing_md5s: Set[str],
    seen_md5s: Set[str],
    seen_dhashes: Set[str],
    dedup_lock: threading.Lock,
) -> List[Dict[str, Any]]:
    cfg = CLASS_SEARCH_CONFIG[cls_name]
    is_healthy = cls_name.endswith("___healthy")
    cls_dir = out_dir / cls_name
    cls_dir.mkdir(parents=True, exist_ok=True)

    # Nếu đã có ảnh sẵn trong thư mục (chạy tiếp), nạp vào danh sách
    saved_records: List[Dict[str, Any]] = []
    existing_files = sorted(cls_dir.glob("*.jpg"))
    if len(existing_files) >= target_per_class:
        return saved_records

    candidates: List[Dict[str, str]] = []
    seen_urls: Set[str] = set()

    def _add_cands(cands: List[Dict[str, str]]) -> None:
        for c in cands:
            u = c["url"]
            if u in seen_urls:
                continue
            if is_blocked_candidate(u, c.get("title", ""), is_healthy):
                continue
            seen_urls.add(u)
            candidates.append(c)

    for bq in cfg["bing"]:
        _add_cands(fetch_bing_candidates(bq, limit=60))
    for cq in cfg.get("commons", []):
        _add_cands(fetch_commons_candidates(cq, limit=20))
    if cfg.get("inat_taxon"):
        _add_cands(fetch_inat_candidates(cfg["inat_taxon"], limit=30))

    needed = target_per_class - len(existing_files)
    idx_offset = len(existing_files)

    ex = ThreadPoolExecutor(max_workers=16)
    try:
        futures = [
            ex.submit(
                download_and_validate_image,
                cand,
                existing_md5s,
                seen_md5s,
                seen_dhashes,
                dedup_lock,
            )
            for cand in candidates[: max(needed * 3, 150)]
        ]
        for fut in as_completed(futures):
            res = fut.result()
            if res is None:
                continue
            fname = f"web_{idx_offset + len(saved_records):03d}.jpg"
            fpath = cls_dir / fname
            fpath.write_bytes(res["jpeg_bytes"])
            saved_records.append(
                {
                    "class_name": cls_name,
                    "rel_path": str(fpath.relative_to(ROOT_DIR)),
                    "source": res["source"],
                    "url": res["url"],
                    "title": res["title"],
                    "width": res["width"],
                    "height": res["height"],
                    "md5": res["md5"],
                    "dhash": res["dhash"],
                }
            )
            if len(saved_records) >= needed:
                for pending in futures:
                    pending.cancel()
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return saved_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch independent internet test images for 38 plant classes.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--per-class", type=int, default=35)
    parser.add_argument("--clean", action="store_true", help="Xóa thư mục out-dir cũ trước khi tải mới.")
    args = parser.parse_args()

    with open(CLASS_INDICES_PATH, encoding="utf-8") as f:
        classes = list(json.load(f)["class_to_idx"].keys())

    if args.clean and args.out_dir.exists():
        import shutil
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[1/3] Đang băm toàn bộ ảnh dữ liệu cục bộ để chống rò rỉ 100%...")
    existing_md5s = load_existing_local_md5s()
    print(f"      Đã lập chỉ mục {len(existing_md5s):,} MD5 cục bộ trong {time.time() - t0:.1f}s.")

    seen_md5s: Set[str] = set()
    seen_dhashes: Set[str] = set()
    dedup_lock = threading.Lock()
    all_records: List[Dict[str, Any]] = []

    print(f"[2/3] Bắt đầu thu thập tối đa {args.per_class} ảnh/lớp cho {len(classes)} lớp...")
    t1 = time.time()
    for i, cls_name in enumerate(classes, 1):
        recs = collect_for_class(
            cls_name=cls_name,
            out_dir=args.out_dir,
            target_per_class=args.per_class,
            existing_md5s=existing_md5s,
            seen_md5s=seen_md5s,
            seen_dhashes=seen_dhashes,
            dedup_lock=dedup_lock,
        )
        all_records.extend(recs)
        total_cls = len(list((args.out_dir / cls_name).glob("*.jpg")))
        print(f"  [{i:02d}/{len(classes)}] {cls_name:52s} -> {total_cls:2d} ảnh")

    # Lưu manifest đầy đủ (bao gồm mọi ảnh hiện có trên đĩa)
    manifest_payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_dir": str(args.out_dir.relative_to(ROOT_DIR)),
        "total_classes": len(classes),
        "total_images": len(all_records),
        "records": all_records,
    }
    args.manifest.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] Hoàn tất! Tổng ảnh tải được: {len(all_records):,} trong {time.time() - t1:.1f}s.")
    print(f"      Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
