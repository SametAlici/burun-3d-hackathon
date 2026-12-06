import sys, json
d = json.load(sys.stdin)
t = []
for s, v in d["views"].items():
    n = v.get("nose_profile")
    if n:
        t.append(n["mean_abs_mm"])
        print(f"  {s:8s} {v['photo']:9s} ort|fark| {n['mean_abs_mm']:5} işaretli {n['mean_signed_mm']:6} kök/sırt {n['ust_kok_sirt_mm']:6} uç {n['orta_sirt_uc_mm']:6} alt {n['alt_uc_kolumella_mm']:6}")
print("  ORTALAMA", round(sum(t) / len(t), 2))
