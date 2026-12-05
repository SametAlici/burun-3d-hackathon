# İş 7 — Sunucuyu yeni kodla yeniden başlat (doku + yeni arayüz)

- Tarih: 2026-12-05 17:13
- Durum: **TAMAM** (commit `002f044` ile `nose-api.service` yeniden başlatıldı)

## `curl -s localhost:8000/health`
```json
{"ok":true,"device":"cuda","gpu":"NVIDIA GeForce RTX 5060 Laptop GPU","uv":true,"masks":["boundary","eye_region","face","forehead","left_ear","left_eye_region","left_eyeball","lips","neck","nose","right_ear","right_eye_region","right_eyeball","scalp"],"landmarks":105}
```

## `curl -s localhost:8000/ | head -c 300`
```html
<!doctype html>
<html lang="tr">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Burun 3D Simülasyonu</title>
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link href="https://fonts.googleapis.com/
```

## Ek doğrulama (`pytest -q tests`)
```text
.......                                                                  [100%]
=============================== warnings summary ===============================
tests/test_synthetic.py::test_api_rejects_faceless_images
  /home/yaren/miniforge3/envs/nose/lib/python3.10/site-packages/fastapi/telemetry/_api.py:10: DeprecationWarning: The opentelemetry._logs module is deprecated since version 1.46.0 and will be removed in a future release. Use opentelemetry.logs instead.
    from opentelemetry._logs import Logger, LoggerProvider, SeverityNumber

tests/test_synthetic.py::test_api_rejects_faceless_images
  /home/yaren/nose/backend/app.py:29: DeprecationWarning: 
          on_event is deprecated, use lifespan event handlers instead.
  
          Read more about it in the
          [FastAPI docs for Lifespan Events](https://fastapi.tiangolo.com/advanced/events/).
          
    @app.on_event("startup")

tests/test_synthetic.py::test_api_rejects_faceless_images
  /home/yaren/miniforge3/envs/nose/lib/python3.10/site-packages/fastapi/applications.py:4723: DeprecationWarning: 
          on_event is deprecated, use lifespan event handlers instead.
  
          Read more about it in the
          [FastAPI docs for Lifespan Events](https://fastapi.tiangolo.com/advanced/events/).
          
    return self.router.on_event(event_type)  # ty: ignore[deprecated]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
7 passed, 3 warnings in 4.94s
```

## Not
- `C:\nose_foto` / `~/nose/samples/` henüz boş olduğu için İş 4 ve İş 5 `BEKLIYOR` durumunda kaldı; fotoğraflar eklenince hemen çalıştırılacak.
- Laptop tarayıcısından `http://127.0.0.1:8000` (veya `http://localhost:8000`) açılarak "Demo kafayla dene", "Ölçüm çizgileri" ve "Pafta PNG" denenebilir.
- Mac'ten `http://10.7.216.117:8000/health` erişimi için Windows Yönetici PowerShell firewall kuralları henüz uygulanmamış görünüyor (`10.7.216.117:8000` zaman aşımı).
