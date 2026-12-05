# İş 6 — API sunucusu (Mac arayüzü buna bağlanacak)

- Tarih: 2026-12-05 17:06
- Durum: **TAMAM** *(sunucu systemd `nose-api.service` olarak açık bırakıldı; gerçek fotoğraflı `/reconstruct` testi `samples/` klasörü henüz boş olduğu için beklemede)*

## `/health` Yanıtı
```json
{"ok":true,"device":"cuda","gpu":"NVIDIA GeForce RTX 5060 Laptop GPU","uv":true,"masks":["boundary","eye_region","face","forehead","left_ear","left_eye_region","left_eyeball","lips","neck","nose","right_ear","right_eye_region","right_eyeball","scalp"],"landmarks":105}
```

## `/reconstruct?mode=fast` Durumu
`~/nose/samples/` klasörü henüz boş olduğu için gerçek kişi fotoğrafıyla çağrı yapılamadı. Boş test görüntüsüyle endpoint doğrulaması yapıldı:
```text
{"error":"Ön fotoğraf: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin.","warnings":["Ön fotoğraf: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin.","Sağ çapraz: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin.","Sol çapraz: Yüz bulunamadı. Yüzün net göründüğü, iyi ışıklı bir fotoğraf yükleyin."]} [HTTP 422]
```

## Ağ / IP Bilgileri
- WSL `hostname -I`: `10.7.216.117`
- Windows Wi-Fi IPv4: `10.7.216.117`
- Windows `http://127.0.0.1:8000/health`: **200 OK** (yerel arayüz `http://127.0.0.1:8000` açık)
- Windows `http://10.7.216.117:8000/health`: **Timeout** (Mac erişimi için Windows Yönetici PowerShell'de güvenlik duvarı kuralları gerekiyor)

## `out/server.log` (son 30 satır)
```text
INFO:     Started server process [11456]
INFO:     Waiting for application startup.
WARNING: Logging before InitGoogle() is written to STDERR
E0000 00:00:1796479537.099243   11456 engine_factory.h:258] Failed to register engine: ALREADY_EXISTS: Engine type already exists: 3
=== Source Location Trace: === 
third_party/odml/litert_lm/runtime/engine/engine_factory.h:170
INFO: [environment.cc:36] Creating LiteRT environment with options
INFO: [accelerator_registry.cc:54] RegisterAccelerator: ptr=0x7ceff8005040, name=CpuAccelerator
INFO: [cpu_registry.cc:75] XNNPACK CPU accelerator registered.
INFO: [compiled_model.cc:1277] Flatbuffer model initialized directly from incoming litert model.
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
INFO: [environment.cc:36] Creating LiteRT environment with options
INFO: [accelerator_registry.cc:54] RegisterAccelerator: ptr=0x7ceff8056e80, name=CpuAccelerator
INFO: [cpu_registry.cc:75] XNNPACK CPU accelerator registered.
INFO: [compiled_model.cc:1277] Flatbuffer model initialized directly from incoming litert model.
INFO: [environment.cc:36] Creating LiteRT environment with options
INFO: [accelerator_registry.cc:54] RegisterAccelerator: ptr=0x7ceff00035b0, name=CpuAccelerator
INFO: [cpu_registry.cc:75] XNNPACK CPU accelerator registered.
INFO: [compiled_model.cc:1277] Flatbuffer model initialized directly from incoming litert model.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
Engine hazır (0.3 sn): {'device': 'cuda', 'gpu': 'NVIDIA GeForce RTX 5060 Laptop GPU', 'uv': True, 'masks': ['boundary', 'eye_region', 'face', 'forehead', 'left_ear', 'left_eye_region', 'left_eyeball', 'lips', 'neck', 'nose', 'right_ear', 'right_eye_region', 'right_eyeball', 'scalp'], 'landmarks': 105}
INFO:     127.0.0.1:48374 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:48388 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:48392 - "HEAD / HTTP/1.1" 200 OK
INFO:     127.0.0.1:64437 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:46914 - "POST /reconstruct?mode=fast HTTP/1.1" 422 Unprocessable Entity
INFO:     127.0.0.1:46930 - "GET /health HTTP/1.1" 200 OK
```
