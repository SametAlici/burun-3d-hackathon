# İş 3 — FLAME dosyalarını doğrula, şablon GLB

- Tarih: 2026-12-05 17:03
- Durum: **TAMAM**

## Çıktılar

### `ls -la assets/flame/`
```text
total 1338944
-rw-r--r-- 1 yaren yaren     215062 Dec  5 16:10 FLAME_masks.pkl
-rw-r--r-- 1 yaren yaren 1264785156 Dec  5 16:46 FLAME_texture.npz
-rw-r--r-- 1 yaren yaren   53023668 Dec  5 16:10 flame2023_Open.pkl
-rw-r--r-- 1 yaren yaren   53023716 Dec  5 16:10 generic_model.pkl
-rw-r--r-- 1 yaren yaren       4518 Dec  5 16:10 mediapipe_landmark_embedding.npz
```

### `python -m nose3d.flame`
```text
{'v_template': (5023, 3), 'shapedirs': (5023, 3, 400), 'posedirs': (5023, 3, 36), 'J_regressor': (5, 5023), 'kintree_table': (2, 5), 'weights': (5023, 5), 'f': (9976, 3)}
verts torch.Size([1, 5023, 3]) n_shape 300 n_expr 100
masks: ['eye_region', 'neck', 'left_eyeball', 'right_eyeball', 'right_ear', 'right_eye_region', 'forehead', 'lips', 'nose', 'scalp', 'boundary', 'face', 'left_ear', 'left_eye_region']
mediapipe embedding: 105 nokta
uv: ((5118, 2), (9976, 3))
```

### `python scripts/export_template.py`
```text
FLAME modeli: /home/yaren/nose/backend/assets/flame/flame2023_Open.pkl
vertex=5023 üçgen=9976 n_shape=300 n_expr=100
boyut (m): genişlik=0.218 yükseklik=0.319 derinlik=0.228
en önde nokta (burun ucu olmalı): [ 0.0006 -0.0102  0.0751]
maskeler: {'eye_region': 751, 'neck': 253, 'left_eyeball': 546, 'right_eyeball': 546, 'right_ear': 588, 'right_eye_region': 287, 'forehead': 133, 'lips': 254, 'nose': 379, 'scalp': 489, 'boundary': 114, 'face': 1787, 'left_ear': 588, 'left_eye_region': 287}
MediaPipe gömmesi: 105 nokta; ilk 10 MediaPipe indeksi: [276, 282, 283, 285, 293, 295, 296, 300, 334, 336]
UV: vt=(5118, 2) ft=(9976, 3)
yazıldı: /home/yaren/nose/out/template.glb (0.22 MB, GLB vertex=5118)
burun maskesi: 379 vertex, burun ucu maskede mi: True
```

## Not
`out/template.glb` üretildi (`0.22 MB`, commit edilmedi). Kullanıcının https://gltf-viewer.donmccurdy.com/ ile açıp kafanın düzgün ve burnun önde olduğunu doğrulaması önerilir.
