# İş 2 — Backend testleri (GPU'da)

- Tarih: 2026-12-05 17:03
- Durum: **TAMAM**

## Not
İlk çalıştırmada `test_api_rejects_faceless_images`, eksik sistem kütüphanesi (`libGLESv2.so.2`) nedeniyle atlandı (`5 passed, 1 skipped`). Root olarak `apt-get install -y libgles2` kurulduktan sonra tüm testler geçti (`6 passed`).

## `python -m pytest -q tests` Çıktısı
```text
......                                                                   [100%]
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
6 passed, 3 warnings in 3.78s
```
