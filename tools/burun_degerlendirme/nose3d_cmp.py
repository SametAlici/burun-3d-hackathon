"""Aynı topolojili iki modelin burnunu 3B karşılaştır (referansa göre): yüz çevresine katı hizalama, burun nokta farkı mm.
python nose3d_cmp.py <api> <ref_job> <job1> [job2 ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nose_eval import fetch  # noqa: E402
from render_cmp import load_glb  # noqa: E402

api, ref, *jobs = sys.argv[1:]


def get(j):
    P = np.concatenate([p["P"] for p in load_glb(fetch(f"{api}/files/{j}/head.glb"))]).astype(np.float64)
    vm = np.asarray(json.loads(fetch(f"{api}/files/{j}/vmap.json")))[: len(P)]
    nm = np.asarray(json.loads(fetch(f"{api}/files/{j}/regions.json"))["nose_mask"])
    s = np.zeros(vm.max() + 1, bool)
    s[nm] = True
    return P, s[vm]


def kabsch(A, B):
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return R, cb - ca @ R.T


Pr, nr = get(ref)
tip = np.argmax(np.where(nr, Pr[:, 2], -9))
# hizalama bölgesi: uçtan 25–70 mm içindeki, burun dışı, öne bakan yüz noktaları (alın, yanak, üst dudak, çene)
dist = np.linalg.norm(Pr - Pr[tip], axis=1)
ring = (~nr) & (dist > 0.025) & (dist < 0.07) & (Pr[:, 2] > Pr[tip, 2] - 0.06)
for j in jobs:
    P, n = get(j)
    if len(P) != len(Pr):
        print(j, "farklı topoloji")
        continue
    R, t = kabsch(P[ring], Pr[ring])
    Q = P @ R.T + t
    d = (Q - Pr) * 1000
    dn = np.linalg.norm(d[nr], axis=1)
    sub = nr & (Pr[:, 1] < Pr[tip, 1] - 0.004)
    up = nr & (Pr[:, 1] > Pr[tip, 1] + 0.012)
    print(f"{j}: burun ort fark {dn.mean():.2f} mm (medyan {np.median(dn):.2f}, %95 {np.percentile(dn, 95):.2f}); "
          f"uç Δz {d[tip, 2]:+.2f} Δy {d[tip, 1]:+.2f} mm; sırt/kök ort {np.linalg.norm(d[up], axis=1).mean():.2f}; "
          f"alt burun ort {np.linalg.norm(d[sub], axis=1).mean():.2f}; hizalama artığı "
          f"{np.linalg.norm(d[ring], axis=1).mean():.2f} mm")
