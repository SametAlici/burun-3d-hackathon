# Burun değerlendirme araçları (Mac, CPU)

Sunucudaki işleri (GLB + meta.json kameraları) gerçek fotoğraflarla karşılaştırır. Yüz fotoğrafları repoya girmez:
fotoğrafları `samples/<kişi>/` altına koyun (git'e girmez), çıktılar `out/` altına yazılır (git'e girmez).

```bash
python3 -m venv .venv && .venv/bin/pip install numpy pillow scipy
API=http://192.168.137.1:8080
# Burun hattı (mm) + bindirme sayfası; slot=dosya (45/90 için iki aday 'a.jpg|b.jpg' verilebilir)
.venv/bin/python -I nose_eval.py $API <job> samples/ali out/burun front=z5.jpeg right45=z1.jpeg left45=z4.jpeg right90=z3.jpeg left90=z6.jpeg | python3 fmt.py
# Gerçek | eski | yeni burun sayfası
.venv/bin/python -I cmp_nose.py $API <eski_job> <yeni_job> samples/ali out/burun/sayfa.jpg right45=z1.jpeg left45=z4.jpeg
# Aynı topolojili modellerin burnu 3B (referansa göre, mm)
.venv/bin/python -I nose3d_cmp.py $API <referans_job> <job1> <job2>
# Alttan bakış burun deliği örtüşmesi (IoU)
.venv/bin/python -I nostril_eval.py $API samples/ali/tek.jpeg out/burun/delik.jpg <job1> <job2>
# 9 açıdan önce/sonra + fark haritası
.venv/bin/python -I render_cmp.py $API out/karsilastirma Etiket <önce_job> <sonra_job>
```
Sonuçlar ve yöntem: `docs/BURUN_DOGRULAMA.md`.
