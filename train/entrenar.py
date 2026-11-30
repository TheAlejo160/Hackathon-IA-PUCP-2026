import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from app.modelo import ENTRADAS, Grilla, PESOS, ROOT, horas_utc, pasar_red, predecir_lote, ventanas

CORTE = "2024061600"
EPOCAS = 90
SEMILLA = 61
VARIABLES = ["RH", "T", "U", "V"]


def exportar(red):
    estado = {}
    for i, capa in enumerate(red[::2]):
        estado[f"w{i}"] = capa.weight.detach().numpy().T.copy()
        estado[f"b{i}"] = capa.bias.detach().numpy().copy()
    return estado


def predecir(grilla, estado, x, horas):
    salidas = []
    for i in range(0, len(x), 32):
        tramo = slice(i, i + 32)
        salidas.append(predecir_lote(grilla, estado, x[tramo], horas[tramo],
                                     lambda entrada: pasar_red(entrada, estado)))
    return np.concatenate(salidas)


def exportar_csv(datos, salida, pred, tiempos, forma):
    ids = pd.read_csv(datos / "sample_submission.csv", usecols=["id"])
    partes = ids["id"].str.split("_", expand=True)
    indices = partes[0].map({t: i for i, t in enumerate(tiempos)}).to_numpy()
    pixeles = partes[1].astype(int) * forma[1] + partes[2].astype(int)
    resultado = pred[indices, pixeles]
    assert np.isfinite(resultado).all() and ids["id"].is_unique and len(ids) == 646800
    ids[VARIABLES] = resultado.round(3)
    salida.parent.mkdir(parents=True, exist_ok=True)
    ids.to_csv(salida, index=False)


def entrenar(datos=ROOT / "data", pesos=PESOS, salida=ROOT / "train" / "submission.csv",
             epocas=EPOCAS):
    torch.set_num_threads(4)
    torch.manual_seed(SEMILLA)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(SEMILLA)
    with np.load(datos / "static.npz", allow_pickle=False) as f:
        grilla = Grilla(f)
    with np.load(datos / "train.npz", allow_pickle=False) as f:
        gfs, t, y = f["X"], f["times"], f["Y"].reshape(-1, grilla.dem.size, 4)
    x, h = ventanas(gfs, t), horas_utc(t)
    train = np.flatnonzero(t < CORTE)
    val = t >= CORTE
    clima = np.stack([y[train[h[train] == k]].mean(0) for k in range(24)])
    error_train = y[train] - clima[h[train]]
    estado = {
        "clima": clima,
        "centro": clima.mean((0, 1)),
        "esc_clima": clima.std((0, 1)),
        "media": gfs[train].mean((0, 1, 2)),
        "desv": gfs[train].std((0, 1, 2)),
        "esc_error": np.sqrt(np.mean(error_train ** 2, axis=(0, 1))),
    }
    assert all(np.all(estado[k] > 0) for k in ("esc_clima", "desv", "esc_error"))
    referencia = np.sqrt(np.mean((y[val] - clima[h[val]]) ** 2, axis=(0, 1)))
    red = nn.Sequential(nn.Linear(ENTRADAS, 96), nn.ReLU(), nn.Linear(96, 96),
                        nn.ReLU(), nn.Linear(96, 4))
    opt = torch.optim.AdamW(red.parameters(), lr=0.002)
    pasos = (len(train) + 47) // 48
    ciclo = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.002, epochs=epocas,
                                               steps_per_epoch=pasos)
    mejor = -np.inf
    for epoca in range(1, epocas + 1):
        inicio = perf_counter()
        for lote in np.array_split(rng.permutation(train), pasos):
            puntos = rng.choice(grilla.dem.size, 512, replace=False)
            horas = h[lote]
            entrada = grilla.entradas(x[lote], horas, estado, puntos)
            objetivo = (y[lote[:, None], puntos] - clima[horas[:, None], puntos]) / estado["esc_error"]
            opt.zero_grad()
            nn.functional.mse_loss(red(torch.from_numpy(entrada)), torch.from_numpy(objetivo)).backward()
            opt.step()
            ciclo.step()
        candidato = estado | exportar(red)
        pred = predecir(grilla, candidato, x[val], h[val])
        rmse = np.sqrt(np.mean((pred - y[val]) ** 2, axis=(0, 1)))
        score = float(1 - np.mean(rmse / referencia))
        if score > mejor:
            mejor, mejor_estado, mejor_rmse, mejor_epoca = score, candidato, rmse, epoca
        print(f"Época {epoca:02d} | skill {score:.4f} | {perf_counter() - inicio:.1f} s", flush=True)

    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos = f["times"]
        pred = predecir(grilla, mejor_estado, ventanas(f["X"], tiempos), horas_utc(tiempos))
    exportar_csv(datos, salida, pred, tiempos, grilla.forma)
    pesos.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pesos, **mejor_estado)
    print(f"Mejor época {mejor_epoca} | skill local {mejor:.4f}")
    print("RMSE:", dict(zip(VARIABLES, [round(float(v), 4) for v in mejor_rmse])))
    print(f"646800 predicciones | {pesos.stat().st_size:,} bytes de pesos")
    return mejor


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena y exporta el modelo de Cordillera")
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--epocas", type=int, default=EPOCAS)
    args = parser.parse_args()
    if args.epocas < 1:
        parser.error("--epocas debe ser mayor que cero")
    entrenar(datos=args.datos, epocas=args.epocas)
