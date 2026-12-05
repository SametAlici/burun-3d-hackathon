"""GPU ortam kontrolu: PyTorch CUDA, kart mimarisi, nvdiffrast render ve kaba hiz testi.

Calistirma:  python setup/check_gpu.py
"""
import sys
import time


def fail(msg: str) -> None:
    print(f"HATA: {msg}")
    sys.exit(1)


def main() -> None:
    import torch

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        fail("torch.cuda.is_available() False. NVIDIA surucusu / WSL kurulumunu kontrol edin.")

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {name}  compute capability {cap[0]}.{cap[1]}  VRAM {vram:.1f} GB")

    arch = f"sm_{cap[0]}{cap[1]}"
    if arch not in torch.cuda.get_arch_list():
        fail(f"Bu PyTorch derlemesi {arch} desteklemiyor ({torch.cuda.get_arch_list()}). "
             "cu128 surumunu kurun: pip install torch --index-url https://download.pytorch.org/whl/cu128")

    # Basit matmul: kernel'ler calisiyor mu?
    a = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        a = a @ a
        a = a / a.norm()
    torch.cuda.synchronize()
    print(f"matmul testi OK ({(time.time() - t) * 1000:.0f} ms)")

    # nvdiffrast: ilk calistirmada CUDA eklentisini derler (1-3 dk surebilir)
    try:
        import nvdiffrast.torch as dr
    except Exception as e:  # noqa: BLE001
        fail(f"nvdiffrast import edilemedi: {e}")

    print("nvdiffrast derleniyor / yukleniyor...")
    glctx = dr.RasterizeCudaContext()
    pos = torch.tensor([[[-0.8, -0.8, 0.0, 1.0], [0.8, -0.8, 0.0, 1.0], [0.0, 0.8, 0.0, 1.0]]],
                       dtype=torch.float32, device="cuda")
    tri = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    col = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], device="cuda")

    res = 1024
    torch.cuda.synchronize()
    t = time.time()
    n = 100
    for _ in range(n):
        rast, _ = dr.rasterize(glctx, pos, tri, resolution=[res, res])
        img, _ = dr.interpolate(col, rast, tri)
        img = dr.antialias(img, rast, pos, tri)
    torch.cuda.synchronize()
    ms = (time.time() - t) * 1000 / n
    covered = (rast[..., 3] > 0).float().mean().item()
    if covered < 0.1:
        fail("nvdiffrast render bos goruntu uretti.")
    print(f"nvdiffrast OK: {res}x{res} render {ms:.2f} ms/kare, kaplama %{covered * 100:.0f}")

    print("\nHer sey hazir.")


if __name__ == "__main__":
    main()
