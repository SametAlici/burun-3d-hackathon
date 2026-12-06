"""Yollar ve ayarlar. Tüm ayarlar ortam değişkeniyle değiştirilebilir (NOSE_<AD>).

Not: geliştirme sunucusu (uvicorn --reload-dir nose3d) yalnız bu klasörü izler; app.py değişince burada bir
değişiklik yapılmadıkça yeniden yüklenmez.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = BACKEND_DIR.parent

FLAME_DIR = Path(os.environ.get("NOSE_FLAME_DIR", BACKEND_DIR / "assets" / "flame"))
WEIGHTS_DIR = Path(os.environ.get("NOSE_WEIGHTS_DIR", BACKEND_DIR / "assets" / "weights"))
JOBS_DIR = Path(os.environ.get("NOSE_JOBS_DIR", REPO_DIR / "jobs"))
OUT_DIR = Path(os.environ.get("NOSE_OUT_DIR", REPO_DIR / "out"))
REGIONS_FILE = REPO_DIR / "assets" / "regions" / "regions.json"

MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def _int(name: str, default: int) -> int:
    return int(os.environ.get(f"NOSE_{name}", default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(f"NOSE_{name}", default))


# Görüntüler bu uzun kenara küçültülür (landmark ve fitting için)
IMAGE_LONG_SIDE = _int("IMAGE_LONG_SIDE", 1024)
# Doku örneklemesi için kullanılan en yüksek çözünürlük (telefon fotoğrafları bu boyuta indirilir)
TEX_IMAGE_LONG_SIDE = _int("TEX_IMAGE_LONG_SIDE", 2048)

# Dışa aktarmada Loop alt bölümleme seviyesi (0 = kapalı, 1 = ~20k nokta)
SUBDIV = _int("SUBDIV", 1)
# Saç hacmi (tam modda): 1 = açık
HAIR = _int("HAIR", 1)

# Hızlı mod fitting ayarları
FAST_POSE_ITERS = _int("FAST_POSE_ITERS", 150)
FAST_FULL_ITERS = _int("FAST_FULL_ITERS", 250)
FAST_N_SHAPE = _int("FAST_N_SHAPE", 100)
FAST_N_EXPR = _int("FAST_N_EXPR", 30)
W_SHAPE = _float("W_SHAPE", 0.05)
W_EXPR = _float("W_EXPR", 0.2)
W_JAW = _float("W_JAW", 20.0)
W_NOSE = _float("W_NOSE", 3.0)
W_EYE = _float("W_EYE", 4.0)
# Alttan fotoğrafta burun noktalarına ek ağırlık (deneme ayarı, varsayılan KAPALI = 1.0). 2.0 denendi (Ali, 2 çekim):
# alt görünüm hatası düzelmedi (7,04→7,10 px), ön/45° görünümler 0,1–0,4 px kötüleşti — alttan çekimde MediaPipe burun
# noktaları zaten güvenilmez. Açmak için NOSE_W_NOSE_BOTTOM=2.
W_NOSE_BOTTOM = _float("W_NOSE_BOTTOM", 1.0)
# Burun silueti (45° fotoğraflar): burun ofseti adımında burnun 45°'deki dış hattı fotoğraftaki kişi sınırına çekilir.
# Ölçüm (Ali): 45°'de burun ucu/altı gerçek siluetin 1,5–3,2 mm gerisindeydi; profil (90°) 0,5–0,7 mm.
# Ali (6 foto) ölçümü, burun dış hattı ort. sapma: kapalı 1,43 mm → açık (W=1) 0,84 mm; profil 0,56/0,70 → 0,25/0,42 mm.
NOSE_SIL = _int("NOSE_SIL", 1)
W_NOSE_SIL = _float("W_NOSE_SIL", 1.0)
NOSE_SIL_TOP_MM = _float("NOSE_SIL_TOP_MM", 12.0)   # yalnız uçtan bu kadar yukarısına kadar (kök/üst sırt hariç)
NOSE_SIL_BASE_FRAC = _float("NOSE_SIL_BASE_FRAC", 0.45)   # subnasale→uç yüksekliğinin alt bu kadarı (orta hat) hariç
# Ek fotoğraf / video karesi bu hatadan (px) kötü oturduysa göz bölgesi dokusuna katılmaz (çift kaş / gri göz hayaleti)
TEX_EYE_MAX_ERR_PX = _float("TEX_EYE_MAX_ERR_PX", 5.0)
# Deneme (varsayılan KAPALI): göz bölgesi kuralı (yalnız dik bakan görünüm) maske sınırında birden değil ~3 halkada
# kademeli uygulanır. Sınırda ön/45° fotoğraf arasında ani geçiş, kapak kıvrımı farklı yerde duran iki fotoğraftan
# üst kapağın dış kısmında kısa "çift kapak çizgisi" bırakıyordu (Ali, sağ göz). 90° profili çıkarmak işe yaramadı.
TEX_EYE_SOFT = _int("TEX_EYE_SOFT", 0)
# 1 = UV hizalaması göz kapaklarına da uygulanır (eski davranış). 0 (varsayılan) = kapak bölgesi (göz küresi merkezinin en fazla
# ~10 mm üstüne kadar; kaşlar hariç) hizalamasız fotoğraf rengini kullanır: kapak kıvrımında optik akış yırtılıp
# keskin "çift kapak çizgisi" bırakıyordu (Ali, sağ göz; UV_ALIGN:0 ile kayboldu).
UV_ALIGN_EYE = _int("UV_ALIGN_EYE", 0)   # 3 kişide (Ali, Kişi 1, Kişi 2) sınandı: Ali düzeldi, kaş/kapak bozulmadı

# Süre bütçesi (sn): tam mod bu süreye sığmazsa hızlı moda DÜŞMEZ; isteğe bağlı ince ayarlar kısaltılır/atlanır,
# doku ve dışa aktarma her zaman yapılır. Normal iş ~40–60 sn; test şartı 10 dk.
TIME_BUDGET_S = _float("TIME_BUDGET_S", 420.0)

PHOTOMETRIC = _int("PHOTOMETRIC", 1)    # fotometrik ince ayar (3 kişide ölçüldü: foto uyumu %8–16, landmark −0,4–0,5 px)
PHOTOMETRIC_ITERS = _int("PHOTOMETRIC_ITERS", 200)
EAR_FIT = _int("EAR_FIT", 1)
PROFILE_MAX_ERR_PX = _float("PROFILE_MAX_ERR_PX", 5.5)   # bundan kötü oturan profil atılır
NECK_TAPER = _int("NECK_TAPER", 1)
NOSTRIL_FROM_BOTTOM = _int("NOSTRIL_FROM_BOTTOM", 0)   # alttan fotoğraf varsa delik ağzı gerçek koyu delik alanından
NOSTRIL_DEEPEN = _int("NOSTRIL_DEEPEN", 1)   # burun deliği tabanını içeri it (alttan oval açıklık)     # alt boyun omuz genişlemesini daralt (gıdı görüntüsü)        # kulak hizalama (tam mod)
UV_ALIGN = _int("UV_ALIGN", 1)      # dokuda görünüm hizalama (çift kaş/kirpik)

# Tüm yüz siluet iyileştirmesi (tam modda): 1 = açık
FACE_SIL = _int("FACE_SIL", 1)
W_FACE_SIL = _float("W_FACE_SIL", 1.0)
W_FACE_LAP = _float("W_FACE_LAP", 5e5)
W_FACE_OFF = _float("W_FACE_OFF", 4e3)
FACE_MAX_OFFSET_MM = _float("FACE_MAX_OFFSET_MM", 6.0)
FACE_SIL_TRUNC_PX = _float("FACE_SIL_TRUNC_PX", 20.0)


def device() -> torch.device:
    forced = os.environ.get("NOSE_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
