"""Entrenamiento reproducible de la rama espacial de Cordillera v3."""
import os
import warnings
from time import perf_counter

import numpy as np
import torch
from torch import nn

from app.modelo import ENTRADAS
from train.entrenar import SEMILLA

ANCHURA = 48
EPOCA_FINAL = 42
_MPS_AVISO_DETERMINISMO = False
_DISPOSITIVOS_REPORTADOS = set()


class RedEspacial(nn.Module):
    def __init__(self, grilla):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(12, ANCHURA, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ANCHURA, ANCHURA, 3, dilation=2, padding=2), nn.ReLU(),
            nn.Conv2d(ANCHURA, ANCHURA, 3, padding=1), nn.ReLU(),
        )
        self.estatica = nn.Embedding(grilla.dem.size, 12)
        nn.init.normal_(self.estatica.weight, std=0.1)
        self.decoder = nn.Sequential(
            nn.Linear(ENTRADAS + 2 * ANCHURA + 12, 96), nn.ReLU(),
            nn.Linear(96, 96), nn.ReLU(),
            nn.Linear(96, 4),
        )
        self.register_buffer("vecinos", torch.from_numpy(grilla.vecinos), persistent=False)
        self.register_buffer("coeficientes", torch.from_numpy(grilla.coeficientes), persistent=False)

    def forward(self, temporal, locales, pixeles):
        b, _, filas, columnas, _ = temporal.shape
        entrada = temporal.permute(0, 2, 3, 1, 4).reshape(b, filas, columnas, 12)
        codigo = self.encoder(entrada.permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
        regional = codigo.mean(1, keepdim=True).expand(-1, locales.shape[1], -1)
        interpolado = (codigo[:, self.vecinos[:, pixeles]] *
                       self.coeficientes[:, pixeles, None]).sum(1)
        estacion = self.estatica(torch.as_tensor(pixeles)).expand(b, -1, -1)
        return self.decoder(torch.cat((locales, interpolado, regional, estacion), dim=-1))


def exportar(red):
    exportado = {"celdas": red.estatica.weight.detach().cpu().numpy().copy()}
    for i, capa in enumerate(red.encoder[::2]):
        exportado[f"enc{i}"] = capa.weight.detach().cpu().numpy().transpose(0, 2, 3, 1).copy()
        exportado[f"bias{i}"] = capa.bias.detach().cpu().numpy().copy()
    for i, capa in enumerate(red.decoder[::2]):
        exportado[f"w{i}"] = capa.weight.detach().cpu().numpy().T.copy()
        exportado[f"b{i}"] = capa.bias.detach().cpu().numpy().copy()
    return exportado


def dispositivo_entrenamiento():
    nombre = os.environ.get("CORDILLERA_TORCH_DEVICE", "auto").lower()
    if nombre == "auto":
        if torch.cuda.is_available():
            nombre = "cuda"
        elif torch.backends.mps.is_available():
            nombre = "mps"
        else:
            nombre = "cpu"

    if nombre in ("cuda", "rocm"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"{nombre.upper()} no está disponible para PyTorch.")
        if nombre == "rocm" and torch.version.hip is None:
            raise RuntimeError("ROCm no está disponible en esta compilación de PyTorch.")
        if torch.version.hip is None:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        dispositivo = torch.device("cuda")
    elif nombre == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS no está disponible para PyTorch.")
        dispositivo = torch.device("mps")
    elif nombre == "cpu":
        dispositivo = torch.device("cpu")
    else:
        raise ValueError("CORDILLERA_TORCH_DEVICE debe ser auto, cpu, cuda, rocm o mps.")

    if str(dispositivo) not in _DISPOSITIVOS_REPORTADOS:
        print(f"PyTorch: {descripcion_dispositivo(dispositivo)}", flush=True)
        _DISPOSITIVOS_REPORTADOS.add(str(dispositivo))
    return dispositivo


def descripcion_dispositivo(dispositivo):
    dispositivo = torch.device(dispositivo)
    if dispositivo.type == "cuda":
        backend = "ROCm" if torch.version.hip is not None else "CUDA"
        libre, total = torch.cuda.mem_get_info(dispositivo)
        nombre = torch.cuda.get_device_name(dispositivo)
        return f"{backend} · {nombre} · VRAM libre {libre / 2**30:.1f}/{total / 2**30:.1f} GiB"
    if dispositivo.type == "mps":
        asignada = torch.mps.current_allocated_memory()
        presupuesto = torch.mps.recommended_max_memory()
        return (
            f"Apple MPS · memoria unificada asignada {asignada / 2**30:.1f} GiB · "
            f"presupuesto recomendado {presupuesto / 2**30:.1f} GiB"
        )
    try:
        pagina = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * pagina
        libre = os.sysconf("SC_AVPHYS_PAGES") * pagina if "SC_AVPHYS_PAGES" in os.sysconf_names else None
    except (AttributeError, OSError, ValueError):
        return "CPU · memoria RAM gestionada por el sistema"
    if libre is None:
        return f"CPU · RAM total {total / 2**30:.1f} GiB"
    return f"CPU · RAM disponible {libre / 2**30:.1f}/{total / 2**30:.1f} GiB"


def preparar_entrenamiento(dispositivo, semilla):
    global _MPS_AVISO_DETERMINISMO
    dispositivo = torch.device(dispositivo)
    torch.manual_seed(semilla)
    if dispositivo.type == "cuda":
        torch.cuda.manual_seed_all(semilla)
    if dispositivo.type == "mps":
        torch.use_deterministic_algorithms(True, warn_only=True)
        if not _MPS_AVISO_DETERMINISMO:
            warnings.warn(
                "MPS usa operaciones sin implementación determinista; se permiten con advertencia. "
                "Compara métricas y repeticiones antes de promover pesos.",
                RuntimeWarning,
                stacklevel=2,
            )
            _MPS_AVISO_DETERMINISMO = True
    else:
        torch.use_deterministic_algorithms(True)


def sincronizar_dispositivo(dispositivo):
    dispositivo = torch.device(dispositivo)
    if dispositivo.type == "cuda":
        torch.cuda.synchronize(dispositivo)
    elif dispositivo.type == "mps":
        torch.mps.synchronize()


def ajustar_cnn(g, x, gfs, h, y, train, dias, clima_base):
    dispositivo = dispositivo_entrenamiento()
    semilla = SEMILLA + 48
    torch.set_num_threads(4)
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)
    recientes = dias >= -46
    foco = train[recientes]
    clima = np.stack([y[foco[h[foco] == k]].mean(0) for k in range(24)])
    error = y[foco] - clima[h[foco]]
    estado = {
        "clima": clima, "centro": clima.mean((0, 1)), "esc_clima": clima.std((0, 1)),
        "media": gfs[foco].mean((0, 1, 2)), "desv": gfs[foco].std((0, 1, 2)),
        "esc_error": np.sqrt(np.mean(error ** 2, axis=(0, 1))),
    }
    referencia = np.sqrt(np.mean((y[train] - clima_base[h[train]]) ** 2, axis=(0, 1)))
    peso_error = torch.from_numpy((estado["esc_error"] / referencia) ** 2).to(dispositivo)
    red = RedEspacial(g).to(device=dispositivo, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(red.parameters(), lr=0.0015, weight_decay=0.01)
    pasos = (len(train) + 31) // 32
    ciclo = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.0015, epochs=75, steps_per_epoch=pasos)
    prioridad = np.where(recientes, 4., 1.)
    prioridad /= prioridad.sum()
    normalizado = torch.from_numpy((x - estado["media"]) / estado["desv"]).to(dispositivo)
    for epoca in range(1, EPOCA_FINAL + 1):
        inicio = perf_counter()
        muestra = rng.choice(train, size=len(train), replace=True, p=prioridad)
        for lote in np.array_split(muestra, pasos):
            pixeles = rng.choice(g.dem.size, size=640, replace=False)
            horas = h[lote]
            locales = g.entradas(x[lote], horas, estado, pixeles)
            objetivo = (y[lote[:, None], pixeles] - clima[horas[:, None], pixeles]) / estado["esc_error"]
            opt.zero_grad(set_to_none=True)
            indices = torch.as_tensor(lote, device=dispositivo)
            celdas = torch.as_tensor(pixeles, device=dispositivo)
            pred = red(normalizado[indices], torch.from_numpy(locales).to(dispositivo), celdas)
            ((pred - torch.from_numpy(objetivo).to(dispositivo)).square() * peso_error).mean().backward()
            opt.step()
            ciclo.step()
        if epoca % 6 == 0:
            print(f"CNN época {epoca:02d} | {perf_counter() - inicio:.1f} s", flush=True)
    return estado | exportar(red)
