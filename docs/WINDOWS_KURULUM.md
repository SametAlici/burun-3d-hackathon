# Windows Laptop — Sıfırdan Kurulum Talimatı (Windows'taki ajana verilir)

Aşağıdaki metin, WSL henüz kurulu değilken Windows'ta çalışan Claude ajanına olduğu gibi verilir.
Yeniden başlatmadan sonra aynı metin tekrar verilir; ajan kaldığı yerden devam eder.

---

Bu Windows laptopta bir hackathon projesi için GPU geliştirme ortamını sıfırdan kuracaksın.
Donanım: Ryzen 9, 32 GB RAM, RTX 5060 Laptop GPU (8 GB, Blackwell / sm_120).
Hedef: WSL2 içinde Ubuntu 22.04; CUDA 12.8 + PyTorch cu128 + nvdiffrast çalışıyor; proje reposu Ubuntu'da `~/nose` klasöründe;
Claude Code Ubuntu içine kurulu. Repo (private): https://github.com/SametAlici/burun-3d-hackathon

Kurallar:
- Her adımdan önce durumu kontrol et; zaten yapılmışsa atla. Bu talimat yeniden başlatmadan sonra tekrar verilebilir: kaldığın yerden devam et.
- Yönetici izni, yeniden başlatma, şifre belirleme/girme, GitHub veya FLAME girişi gereken adımları kendin yapmaya çalışma.
  Bana tam olarak hangi komutu nereye (yönetici PowerShell / Ubuntu penceresi / tarayıcı) yazacağımı söyle ve "bitti" dememi bekle.
- Ubuntu içindeki komutları `wsl -d Ubuntu-22.04 -- bash -lc "..."` ile, root gerektirenleri
  `wsl -d Ubuntu-22.04 -u root -- bash -lc "..."` ile çalıştır (böylece sudo şifresi gerekmez).
- Uzun süren komutları (kurulum, indirme, derleme) arka planda çalıştır ve çıktısını takip et.
- WSL içine Linux NVIDIA sürücüsü KURMA; sürücü yalnızca Windows'ta olur.

Adım 1 — Windows kontrolleri:
Windows build numarası (22621 veya üstü = Windows 11 22H2+ olmalı; değilse bana söyle), `nvidia-smi` (sürücü 570 veya üstü olmalı;
değilse NVIDIA App ile güncellememi söyle), `wsl --status` ve `wsl -l -v`.

Adım 2 — WSL / Ubuntu yoksa:
Bana yönetici PowerShell'de `wsl --install -d Ubuntu-22.04` çalıştırmamı, ardından bilgisayarı yeniden başlatmamı ve açılan
Ubuntu penceresinde kullanıcı adı ile şifre belirlememi söyle. Sonra bu talimatı sana tekrar vereceğim.

Adım 3 — WSL ayarları:
`%UserProfile%\.wslconfig` dosyasını şu içerikle yaz (varsa üzerine yazmadan önce bana göster):
```
[wsl2]
memory=24GB
processors=12
swap=8GB
networkingMode=mirrored
```
Sonra `wsl --update` ve `wsl --shutdown`. Ubuntu içinde `nvidia-smi` çalışıp RTX 5060'ı göstermeli.

Adım 4 — Temel paketler (root): `apt-get update && apt-get install -y git gh`.

Adım 5 — GitHub: Bana bir Ubuntu penceresi açıp `gh auth login` yapmamı söyle (GitHub.com → HTTPS → Git için kimlik doğrulama: Evet →
tarayıcı ile giriş). Giriş yaptığım hesabın repoya erişimi olmalı. "Bitti" deyince:
`gh repo clone SametAlici/burun-3d-hackathon ~/nose`.

Adım 6 — Kurulum betikleri:
Önce root olarak `bash /home/<ubuntu kullanıcı adı>/nose/setup/wsl_system.sh` (sistem paketleri + CUDA 12.8).
Sonra normal kullanıcı olarak `cd ~/nose && bash setup/wsl_setup.sh` (conda, PyTorch cu128, nvdiffrast, kütüphaneler, chumpy yaması, GPU testi).
Hata olursa nedenini bul ve düzelt; betiklerde değişiklik yaparsan ne değiştirdiğini not et.

Adım 7 — Doğrulama: `conda activate nose && python setup/check_gpu.py` sonunda "Her şey hazır" demeli.
Compute capability 12.0 ve nvdiffrast ms/kare değerini not et.

Adım 8 — FLAME dosyaları:
Bana https://flame.is.tue.mpg.de/ adresine kayıt olup Windows'taki İndirilenler klasörüne şunları indirmemi söyle:
FLAME 2023 Open, FLAME Vertex Masks, Mediapipe Landmark Embedding, FLAME texture (UV şablonu), FLAME 2020.
"Bitti" deyince zip'leri `/mnt/c/Users/<windows kullanıcı>/Downloads` üzerinden açıp gerekli dosyaları
`~/nose/backend/assets/flame/` içine kopyala ve gelen dosyaları listele.

Adım 9 — Ekip fotoğrafları (varsa): Windows'ta `C:\nose_foto\kisi1\`, `kisi2\`… klasörlerindeki fotoğrafları
`~/nose/samples/kisi1/`… içine kopyala; dosya adları `front.jpg`, `right45.jpg`, `left45.jpg` (varsa `right90.jpg`, `left90.jpg`, `video.mp4`).
Bu klasör git'e girmez.

Adım 10 — Claude Code'u Ubuntu içine kur: `curl -fsSL https://claude.ai/install.sh | bash`.

Adım 11 — Kayıt: `~/nose/docs/LAPTOP_DURUM.md` dosyasındaki "Bağlantı bilgisi" kısmına GPU, sürücü, PyTorch, CUDA sürümlerini ve
nvdiffrast ölçümünü yaz; tabloya "Kurulum tamam" satırı ekle. Git kimliği tanımlı değilse `git config user.name` ve `user.email`
için bana sor. Sonra commit ve push et.

Son: Bana kısa bir özet ver: neler kuruldu, eksik kalan ne var. En sonda şunu söyle: "Bir Ubuntu penceresinde
`cd ~/nose && claude` çalıştırıp oradaki ajana görev talimatını ver."
