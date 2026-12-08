"""Entrena y exporta Cordillera v12 (v11 + U3_unet24_anclado) en salidas/candidato_v12/.

Conserva intactos v11 y todos los archivos en models/. Usa exclusivamente los
cuatro archivos oficiales en data/ y entrena con el backend PyTorch disponible.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from app.calibracion import describir_relieve
from app.modelo import ROOT, horas_utc, ventanas
from app.modelo_hibrido import ModeloHibrido
from train.calibrar_residuos import cargar, fecha
from train.cnn_regional import dispositivo_entrenamiento, preparar_entrenamiento, sincronizar_dispositivo
from train.entrenar import VARIABLES, exportar_csv
from train.experimento_v12 import (
    UNetSinoptico,
    construir_entradas_downscaler,
    interpolar_paso,
)
from train.sectorizar import FIN_OFICIAL

BASE_CH = 24
PESO_U3 = np.float32(0.20)
PESO_EXTREMOS = 0.25
PESO_BCE = 0.05
EPOCAS = 32
LR = 1.5e-3
WD = 2.5e-2
LOTE = 32
SEMILLA_FINAL = 1601


# --- Inferencia pura en NumPy (sin dependencia de PyTorch al cargar cordillera_v12.npz) ---

def _conv2d_np(x, w, b, padding=0, dilation=1):
    bsz, c_in, h, w_sp = x.shape
    c_out, _, kh, kw = w.shape
    if kh == 1 and kw == 1 and padding == 0:
        x_flat = x.transpose(1, 0, 2, 3).reshape(c_in, -1)
        out = (w[:, :, 0, 0] @ x_flat).reshape(c_out, bsz, h, w_sp).transpose(1, 0, 2, 3)
        return out + b[None, :, None, None]
    xp = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding))) if padding else x
    acc = np.zeros((c_out, bsz * h * w_sp), dtype=np.float32)
    for ky in range(kh):
        ys = slice(ky * dilation, ky * dilation + h)
        for kx in range(kw):
            xs = slice(kx * dilation, kx * dilation + w_sp)
            patch = xp[:, :, ys, xs].transpose(1, 0, 2, 3).reshape(c_in, -1)
            acc += w[:, :, ky, kx] @ patch
    out = acc.reshape(c_out, bsz, h, w_sp).transpose(1, 0, 2, 3)
    return out + b[None, :, None, None]


def _group_norm_np(x, weight, bias, num_groups, eps=1e-5):
    bsz, ch, h, w_sp = x.shape
    xg = x.reshape(bsz, num_groups, ch // num_groups, h, w_sp)
    media = xg.mean(axis=(2, 3, 4), keepdims=True)
    var = ((xg - media) ** 2).mean(axis=(2, 3, 4), keepdims=True)
    norm = ((xg - media) / np.sqrt(var + np.float32(eps))).reshape(bsz, ch, h, w_sp)
    return norm * weight[None, :, None, None] + bias[None, :, None, None]


def _silu_np(x):
    return x / (np.float32(1.0) + np.exp(-x, dtype=np.float32))


def _avg_pool2d_np(x):
    bsz, ch, h, w_sp = x.shape
    h2, w2 = h // 2, w_sp // 2
    return x[:, :, :h2 * 2, :w2 * 2].reshape(bsz, ch, h2, 2, w2, 2).mean(axis=(3, 5))


def _bilinear_np(x, out_h, out_w):
    _, _, in_h, in_w = x.shape
    sy = np.clip((np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / out_h) - 0.5, 0.0, in_h - 1.0)
    sx = np.clip((np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / out_w) - 0.5, 0.0, in_w - 1.0)
    y0 = np.floor(sy).astype(int)
    x0 = np.floor(sx).astype(int)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (sy - y0)[None, None, :, None].astype(np.float32)
    wx = (sx - x0)[None, None, None, :].astype(np.float32)
    top = x[:, :, y0, :][:, :, :, x0] * (1.0 - wx) + x[:, :, y0, :][:, :, :, x1] * wx
    bot = x[:, :, y1, :][:, :, :, x0] * (1.0 - wx) + x[:, :, y1, :][:, :, :, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _bloque_np(x, p, prefijo, c_out):
    g = 6 if c_out % 6 == 0 else 8
    h = _conv2d_np(x, p[f"{prefijo}_0_weight"], p[f"{prefijo}_0_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_1_weight"], p[f"{prefijo}_1_bias"], g))
    h = _conv2d_np(h, p[f"{prefijo}_4_weight"], p[f"{prefijo}_4_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_5_weight"], p[f"{prefijo}_5_bias"], g))
    return h


def predecir_u3_numpy(grilla, estado, x, horas, lote=24):
    """Ejecuta la rama U3_unet24_anclado en NumPy puro desde las claves v12_u3_* del .npz."""
    p = {k[7:]: v for k, v in estado.items() if k.startswith("v12_u3_")}
    base_ch = int(p["base_ch"])
    g_base = 6 if base_ch % 6 == 0 else 8
    terreno = describir_relieve(grilla)
    alto, ancho = grilla.forma

    salidas = []
    for inicio in range(0, len(horas), lote):
        xb_raw = x[inicio:inicio + lote]
        hb = horas[inicio:inicio + lote]
        gfs_t = interpolar_paso(grilla, xb_raw[:, 2])
        anom_gfs = gfs_t - p["clima_gfs"][hb]
        base_anclada = p["clima_des"][hb] + anom_gfs

        xf = construir_entradas_downscaler(grilla, terreno, xb_raw, hb, base_anclada)
        xf_n = np.clip((xf - p["media"]) / p["desv"], -6.0, 6.0).astype(np.float32)

        xg = xb_raw.transpose(0, 1, 4, 2, 3).reshape(len(hb), 12, 17, 13)
        xg_n = np.clip((xg - p["gm"]) / p["gs"], -6.0, 6.0).astype(np.float32)

        # Codificador sinóptico 17x13
        s = _silu_np(_group_norm_np(_conv2d_np(xg_n, p["sinoptico_0_weight"], p["sinoptico_0_bias"], padding=1),
                                    p["sinoptico_1_weight"], p["sinoptico_1_bias"], g_base))
        s = _silu_np(_group_norm_np(_conv2d_np(s, p["sinoptico_3_weight"], p["sinoptico_3_bias"], padding=2, dilation=2),
                                    p["sinoptico_4_weight"], p["sinoptico_4_bias"], g_base))
        s = _silu_np(_group_norm_np(_conv2d_np(s, p["sinoptico_6_weight"], p["sinoptico_6_bias"], padding=1),
                                    p["sinoptico_7_weight"], p["sinoptico_7_bias"], g_base))

        f1 = _bloque_np(xf_n, p, "e1", base_ch) + _conv2d_np(xf_n, p["s1_weight"], p["s1_bias"])
        p1 = _avg_pool2d_np(f1)
        f2 = _bloque_np(p1, p, "e2", base_ch * 2) + _conv2d_np(p1, p["s2_weight"], p["s2_bias"])
        p2 = _avg_pool2d_np(f2)
        s_b = _bilinear_np(s, p2.shape[2], p2.shape[3])
        c_in = np.concatenate((p2, s_b), axis=1)
        b = _bloque_np(c_in, p, "cuello", base_ch * 3) + _conv2d_np(c_in, p["sc_weight"], p["sc_bias"])

        u2 = _bilinear_np(b, f2.shape[2], f2.shape[3])
        u2_in = np.concatenate((u2, f2), axis=1)
        u2 = _bloque_np(u2_in, p, "d2", base_ch * 2) + _conv2d_np(u2_in, p["sd2_weight"], p["sd2_bias"])

        u1 = _bilinear_np(u2, f1.shape[2], f1.shape[3])
        u1_in = np.concatenate((u1, f1), axis=1)
        u1 = _bloque_np(u1_in, p, "d1", base_ch) + _conv2d_np(u1_in, p["sd1_weight"], p["sd1_bias"])

        anom = _conv2d_np(u1, p["salida_weight"], p["salida_bias"])
        anom = anom.transpose(0, 2, 3, 1).reshape(len(hb), alto * ancho, 4)
        pred = base_anclada + anom * p["esc_error"]
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        salidas.append(pred.astype(np.float32))
    return np.concatenate(salidas, axis=0)


def exportar_pesos_u3(modelo, meta):
    estado = {f"v12_u3_{k}": np.asarray(v, dtype=np.float32) if not isinstance(v, (int, np.integer))
              else np.int32(v) for k, v in meta.items()}
    for nombre, tensor in modelo.state_dict().items():
        if nombre.startswith("regimen."):
            continue
        clave = "v12_u3_" + nombre.replace(".", "_")
        estado[clave] = tensor.detach().cpu().numpy().astype(np.float32).copy()
    return estado


def entrenar_u3_oficial(grilla, terreno, x_all, h_all, y_all, t_all, dispositivo):
    """Entrena U3_unet24_anclado sobre las 2 935 horas oficiales de train.npz."""
    preparar_entrenamiento(dispositivo, SEMILLA_FINAL)
    rng = np.random.default_rng(SEMILLA_FINAL)

    ent = np.flatnonzero(t_all < FIN_OFICIAL)
    if len(ent) != len(t_all) or max(t_all) >= FIN_OFICIAL:
        raise ValueError("El entrenamiento oficial rebasa el límite esperado.")
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(FIN_OFICIAL)) / np.timedelta64(24, "h")).astype(np.float32)

    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)]).astype(np.float32)
    anom_gfs_ent = gfs_ent - clima_gfs[h_all[ent]]
    desajuste_ent = y_all[ent] - anom_gfs_ent

    rec = dias >= -42.0
    foco = np.flatnonzero(rec)
    clima_des = np.stack([
        desajuste_ent[foco[h_all[ent][foco] == k]].mean(0) if (h_all[ent][foco] == k).any()
        else desajuste_ent[h_all[ent] == k].mean(0) for k in range(24)
    ]).astype(np.float32)
    clima_base = np.stack([y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])

    residuo_foco = desajuste_ent[foco] - clima_des[h_all[ent][foco]]
    esc_error = np.sqrt(np.mean(residuo_foco ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    ref_clima = np.sqrt(np.mean((y_all[ent] - clima_base[h_all[ent]]) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    peso_ch = ((esc_error / ref_clima) ** 2).astype(np.float32)
    peso_ch /= peso_ch.mean()

    base_anclada_ent = clima_des[h_all[ent]] + anom_gfs_ent
    x_tr = construir_entradas_downscaler(grilla, terreno, x_all[ent], h_all[ent], base_anclada_ent)
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)

    g_tr_raw = x_all[ent].transpose(0, 1, 4, 2, 3).reshape(len(ent), 12, 17, 13)
    gm = g_tr_raw.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    gs = g_tr_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    g_tr_n = np.clip((g_tr_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

    alto, ancho = grilla.forma
    obj_tr = ((desajuste_ent - clima_des[h_all[ent]]) / esc_error).reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    y_map = y_all[ent].reshape(len(ent), alto, ancho, 4)
    reg_tr = np.stack((
        (y_map[..., 0] < 30.0).astype(np.float32),
        (y_map[..., 0] >= 90.0).astype(np.float32),
        (np.hypot(y_map[..., 2], y_map[..., 3]) >= 8.0).astype(np.float32),
    ), axis=1)

    w_tiempo = np.exp(dias / 38.0).clip(0.20, 1.0).astype(np.float32)
    w_tiempo /= w_tiempo.mean()

    modelo = UNetSinoptico(x_tr.shape[1], base=BASE_CH, dropout=0.08).to(dispositivo)
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=WD)
    pasos = max(1, (len(x_tr_n) + LOTE - 1) // LOTE)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, epochs=EPOCAS, steps_per_epoch=pasos)

    w_ch_t = torch.from_numpy(peso_ch).view(1, 4, 1, 1).to(dispositivo)
    t_x = torch.from_numpy(x_tr_n).to(dispositivo)
    t_g = torch.from_numpy(g_tr_n).to(dispositivo)
    t_obj = torch.from_numpy(obj_tr).to(dispositivo)
    t_reg = torch.from_numpy(reg_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    print(f"Entrenando U3_unet24_anclado sobre {len(ent)} horas oficiales en {dispositivo} ({n_params:,} params)...", flush=True)
    t0 = perf_counter()
    modelo.train()
    for epoca in range(1, EPOCAS + 1):
        orden = rng.permutation(len(x_tr_n))
        perdida_ep = 0.0
        n_lotes = 0
        for inicio in range(0, len(orden), LOTE):
            idx = torch.as_tensor(orden[inicio:inicio + LOTE], device=dispositivo)
            xb, gb, yb, rb, wb = t_x[idx], t_g[idx], t_obj[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            pred, logits = modelo(xb, gb)
            err2 = (pred - yb).square() * w_ch_t
            ext_rh = 1.0 + PESO_EXTREMOS * torch.clamp(rb[:, 0:1] + rb[:, 1:2], 0.0, 1.0)
            ext_uv = 1.0 + PESO_EXTREMOS * rb[:, 2:3]
            ext_t = torch.ones_like(ext_rh)
            w_ext = torch.cat((ext_rh, ext_t, ext_uv, ext_uv), dim=1)
            loss_reg = (err2 * w_ext * wb).mean()
            loss_bce = F.binary_cross_entropy_with_logits(logits, rb, reduction="none")
            loss = loss_reg + PESO_BCE * (loss_bce * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
            perdida_ep += float(loss.detach())
            n_lotes += 1
        if epoca % 8 == 0 or epoca == EPOCAS:
            print(f"  Época {epoca:02d}/{EPOCAS} | pérdida {perdida_ep / n_lotes:.5f} | {perf_counter() - t0:.1f}s", flush=True)

    sincronizar_dispositivo(dispositivo)
    tiempo_ent = perf_counter() - t0
    meta = dict(
        base_ch=BASE_CH,
        peso=PESO_U3,
        clima_gfs=clima_gfs,
        clima_des=clima_des,
        esc_error=esc_error,
        media=media,
        desv=desv,
        gm=gm,
        gs=gs,
    )
    return modelo.eval(), exportar_pesos_u3(modelo, meta), round(tiempo_ent, 2)


def predecir_u3_torch(grilla, terreno, modelo, estado_u3, x_test, h_test, dispositivo):
    alto, ancho = grilla.forma
    gfs_val = interpolar_paso(grilla, x_test[:, 2])
    base_anclada = estado_u3["v12_u3_clima_des"][h_test] + (gfs_val - estado_u3["v12_u3_clima_gfs"][h_test])
    xv = construir_entradas_downscaler(grilla, terreno, x_test, h_test, base_anclada)
    xv_n = np.clip((xv - estado_u3["v12_u3_media"]) / estado_u3["v12_u3_desv"], -6.0, 6.0).astype(np.float32)
    gv = x_test.transpose(0, 1, 4, 2, 3).reshape(len(h_test), 12, 17, 13)
    gv_n = np.clip((gv - estado_u3["v12_u3_gm"]) / estado_u3["v12_u3_gs"], -6.0, 6.0).astype(np.float32)

    preds = []
    with torch.no_grad():
        for inicio in range(0, len(h_test), 48):
            xb = torch.from_numpy(xv_n[inicio:inicio + 48]).to(dispositivo)
            gb = torch.from_numpy(gv_n[inicio:inicio + 48]).to(dispositivo)
            p, _ = modelo(xb, gb)
            preds.append(p.cpu().numpy())
    anom = np.concatenate(preds, axis=0).transpose(0, 2, 3, 1).reshape(len(h_test), alto * ancho, 4)
    pred = base_anclada + anom * estado_u3["v12_u3_esc_error"]
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred.astype(np.float32)


def verificar_csv(datos, ruta_csv):
    sample = pd.read_csv(datos / "sample_submission.csv")
    sub = pd.read_csv(ruta_csv)
    assert list(sub.columns) == ["id", "RH", "T", "U", "V"], f"Columnas inválidas: {list(sub.columns)}"
    assert len(sub) == 646800, f"Filas inesperadas: {len(sub)}"
    assert sub["id"].is_unique, "IDs duplicados en el CSV"
    assert (sub["id"].to_numpy() == sample["id"].to_numpy()).all(), "Orden de IDs no coincide con sample_submission.csv"
    valores = sub[VARIABLES].to_numpy(dtype=np.float64)
    assert not np.isnan(valores).any(), "Se encontraron NaNs en el CSV"
    assert np.isfinite(valores).all(), "Se encontraron valores no finitos en el CSV"
    assert (sub["RH"] >= 0.0).all() and (sub["RH"] <= 100.0).all(), "RH fuera de [0, 100]"
    resumen = {
        "filas": int(len(sub)),
        "columnas": list(sub.columns),
        "nans": int(np.isnan(valores).sum()),
        "infinitos": int((~np.isfinite(valores)).sum()),
        "ids_exactos": True,
        "estadisticas": {
            col: {
                "min": round(float(sub[col].min()), 3),
                "max": round(float(sub[col].max()), 3),
                "media": round(float(sub[col].mean()), 3),
                "desv": round(float(sub[col].std()), 3),
            }
            for col in VARIABLES
        },
    }
    return resumen


def ejecutar(datos, base_v11, destino):
    if destino.resolve() == (ROOT / "models").resolve():
        raise ValueError("No se permite escribir en models/.")
    dispositivo = dispositivo_entrenamiento()
    print(f"Dispositivo PyTorch activo: {dispositivo}", flush=True)

    g, _, _, t, _, x, h, y = cargar(datos)
    terreno = describir_relieve(g)

    sha_v11 = hashlib.sha256(base_v11.read_bytes()).hexdigest()
    with np.load(base_v11, allow_pickle=False) as f:
        estado_v11 = dict(f)
    if len(estado_v11["reg_referencias"]) != len(t) or "v11_regla_v" not in estado_v11 or "v11_sesgo_t" not in estado_v11:
        raise ValueError("La base debe ser models/cordillera_v11.npz entrenada con las 2 935 horas oficiales.")
    print(f"Base leída (solo lectura): {base_v11.name} | SHA-256 {sha_v11}", flush=True)

    modelo_u3, estado_u3, tiempo_ent = entrenar_u3_oficial(g, terreno, x, h, y, t, dispositivo)
    estado_v12 = estado_v11 | estado_u3

    destino.mkdir(parents=True, exist_ok=True)
    ruta_pesos = destino / "cordillera_v12.npz"
    np.savez_compressed(ruta_pesos, **estado_v12)
    print(f"Checkpoint guardado en {ruta_pesos} ({ruta_pesos.stat().st_size:,} bytes)", flush=True)

    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos_test = f["times"]
        if min(tiempos_test) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        x_test = ventanas(f["X"], tiempos_test)
    h_test = horas_utc(tiempos_test)

    # Inferencia base v11 y rama U3 desde el checkpoint recién guardado (NumPy puro)
    print(f"Infiriendo {len(tiempos_test)} mapas oficiales de test.npz...", flush=True)
    t_inf0 = perf_counter()
    pred_v11 = ModeloHibrido(g, estado_v11, "numpy").predecir(x_test, tiempos_test)
    with np.load(ruta_pesos, allow_pickle=False) as f_v12:
        estado_cargado = dict(f_v12)
    pred_u3_np = predecir_u3_numpy(g, estado_cargado, x_test, h_test)
    tiempo_inf_np = perf_counter() - t_inf0

    pred_u3_th = predecir_u3_torch(g, terreno, modelo_u3, estado_u3, x_test, h_test, dispositivo)
    max_diff_np_torch = float(np.max(np.abs(pred_u3_np - pred_u3_th)))
    print(f"Paridad NumPy vs PyTorch {dispositivo} (792 mapas U3): max_abs_diff = {max_diff_np_torch:.7f}", flush=True)
    assert max_diff_np_torch < 1e-3, f"Diferencia excesiva NumPy vs PyTorch: {max_diff_np_torch}"

    peso = estado_cargado["v12_u3_peso"]
    pred_v12 = pred_v11 + peso * (pred_u3_np - pred_v11)
    pred_v12[..., 0] = np.clip(pred_v12[..., 0], 0.0, 100.0)

    ruta_csv = destino / "submission_v12.csv"
    exportar_csv(datos, ruta_csv, pred_v12, tiempos_test, g.forma)
    chequeo_csv = verificar_csv(datos, ruta_csv)

    # Diagnóstico de cambio frente a v11 en test.npz (sin etiquetas)
    diff = np.abs(pred_v12 - pred_v11)
    rap_v11 = np.hypot(pred_v11[..., 2], pred_v11[..., 3])
    rap_v12 = np.hypot(pred_v12[..., 2], pred_v12[..., 3])
    cambios = {
        "mae_vs_v11": {v: round(float(diff[..., i].mean()), 5) for i, v in enumerate(VARIABLES)},
        "max_diff_vs_v11": {v: round(float(diff[..., i].max()), 5) for i, v in enumerate(VARIABLES)},
        "celdas_RH_menor_30": {"v11": int((pred_v11[..., 0] < 30).sum()), "v12": int((pred_v12[..., 0] < 30).sum())},
        "celdas_RH_mayor_igual_90": {"v11": int((pred_v11[..., 0] >= 90).sum()), "v12": int((pred_v12[..., 0] >= 90).sum())},
        "celdas_viento_mayor_igual_8": {"v11": int((rap_v11 >= 8).sum()), "v12": int((rap_v12 >= 8).sum())},
    }

    sha_pesos = hashlib.sha256(ruta_pesos.read_bytes()).hexdigest()
    sha_csv = hashlib.sha256(ruta_csv.read_bytes()).hexdigest()
    sha_v11_post = hashlib.sha256(base_v11.read_bytes()).hexdigest()
    assert sha_v11 == sha_v11_post, "La base v11 cambió inesperadamente."

    verificacion = {
        "dispositivo_entrenamiento": str(dispositivo),
        "horas_entrenamiento": int(len(t)),
        "horas_test": int(len(tiempos_test)),
        "peso_u3": float(peso),
        "semilla": SEMILLA_FINAL,
        "tiempo_entrenamiento_s": tiempo_ent,
        "tiempo_inferencia_792_mapas_numpy_s": round(tiempo_inf_np, 2),
        "paridad_numpy_vs_torch_max_diff": round(max_diff_np_torch, 7),
        "base_v11_sha256": sha_v11,
        "cordillera_v12_npz": {"bytes": int(ruta_pesos.stat().st_size), "sha256": sha_pesos},
        "submission_v12_csv": {"bytes": int(ruta_csv.stat().st_size), "sha256": sha_csv},
        "verificacion_csv": chequeo_csv,
        "comparacion_test_vs_v11": cambios,
    }
    ruta_meta = destino / "verificacion_v12.json"
    ruta_meta.write_text(json.dumps(verificacion, indent=2), encoding="utf-8")

    print("\n=== Artefactos verificados de Cordillera v12 ===", flush=True)
    print(f"  {ruta_pesos.name} | {ruta_pesos.stat().st_size:,} bytes | SHA-256 {sha_pesos}", flush=True)
    print(f"  {ruta_csv.name}   | {ruta_csv.stat().st_size:,} bytes | SHA-256 {sha_csv}", flush=True)
    print(f"  CSV OK: {chequeo_csv['filas']} filas, {chequeo_csv['nans']} NaNs, {chequeo_csv['infinitos']} infinitos, IDs exactos={chequeo_csv['ids_exactos']}", flush=True)
    print(f"  Verificación completa guardada en {ruta_meta}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--base", type=Path, default=ROOT / "models" / "cordillera_v11.npz")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v12")
    args = parser.parse_args()
    ejecutar(args.datos, args.base, args.destino)
