"""Entrena y exporta Cordillera v14 (U2 + U3 + U4 + U5 + M1_ch) en salidas/candidato_v14/.

Reutiliza en modo solo lectura las ramas v11 + U2 + U3 + U4 ya entrenadas sobre las
2 935 horas oficiales en salidas/candidato_v13/cordillera_v13.npz, entrena M1_analog_neural
y U5_geo_multiescala + EMA con el backend PyTorch disponible, exporta el checkpoint
en float16 compacto e infiere test.npz en NumPy puro verificando paridad y CSV.

Conserva intactos v11, v12, v13 y models/.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from app.calibracion import describir_relieve
from app.modelo import ROOT, horas_utc, ventanas
from app.modelo_hibrido import ModeloHibrido
from train.aprender_afinidad import base_espacial
from train.calibrar_residuos import cargar, fecha
from train.cnn_regional import dispositivo_entrenamiento, preparar_entrenamiento, sincronizar_dispositivo
from train.entrenar import VARIABLES, exportar_csv
from train.entrenar_v13 import (
    _avg_pool2d_np,
    _bilinear_np,
    _bloque_se_np,
    _cargar_rama_f32,
    _conv2d_np,
    _group_norm_np,
    _silu_np,
    predecir_u2_numpy,
    predecir_u3_numpy,
    predecir_u4_numpy,
    verificar_csv,
)
from train.experimento_v13 import interpolar_paso
from train.experimento_v14 import (
    RecuperadorAnalogosNeural,
    UNetGeoMultiescala,
    construir_entradas_u5,
    rasgos_sinopticos_26,
    reconstruir_fisico_u5,
)
from train.sectorizar import FIN_OFICIAL

PESO_V14_U2 = np.array([0.03, 0.06, 0.06, 0.06], dtype=np.float32)
PESO_V14_U3 = np.array([0.06, 0.08, 0.08, 0.08], dtype=np.float32)
PESO_V14_U4 = np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float32)
PESO_V14_U5 = np.array([0.16, 0.18, 0.18, 0.18], dtype=np.float32)
PESO_V14_M1 = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)

SEMILLA_M1 = 1801
SEMILLA_U5 = 1901


def _ciclo_mat(hv):
    ang = hv.astype(np.float32) * np.float32(np.pi / 12.0)
    return np.stack((np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)), axis=-1)


def _softplus_np(x, beta=1.5):
    bx = (np.float32(beta) * x).astype(np.float32)
    return (np.logaddexp(np.float32(0.0), bx) / np.float32(beta)).astype(np.float32)


def _layer_norm_np(x, weight, bias, eps=1e-5):
    media = x.mean(axis=-1, keepdims=True)
    var = ((x - media) ** 2).mean(axis=-1, keepdims=True)
    return (x - media) / np.sqrt(var + np.float32(eps)) * weight + bias


def _bloque_se_film_np(x, cond, p, prefijo, c_out):
    h = _bloque_se_np(x, p, f"{prefijo}_base", c_out)
    gb = cond @ p[f"{prefijo}_film_weight"].T + p[f"{prefijo}_film_bias"]
    gamma, beta = np.split(gb, 2, axis=1)
    gamma = gamma[:, :, None, None]
    beta = beta[:, :, None, None]
    return h * (np.float32(1.0) + np.float32(0.5) * np.tanh(gamma)) + np.float32(0.5) * beta


def _proyectar_geo_np(grilla, sin_map):
    bsz, ch, _, _ = sin_map.shape
    plano = sin_map.reshape(bsz, ch, -1)
    interp = sum(
        plano[:, :, idx] * coef[None, None, :]
        for idx, coef in zip(grilla.vecinos, grilla.coeficientes)
    )
    return interp.reshape(bsz, ch, grilla.forma[0], grilla.forma[1])


def _reconstruir_fisico_u5_np(raw6, base_anclada, esc_error):
    esc = esc_error.reshape(1, 4, 1, 1)
    pred_cruda = base_anclada + raw6[:, :4] * esc
    rh_cruda = pred_cruda[:, 0:1]
    rh_dir = _softplus_np(np.float32(100.0) - _softplus_np(np.float32(100.0) - rh_cruda, 1.5), 1.5)
    t_pred = pred_cruda[:, 1:2]

    t_c = np.clip(t_pred - np.float32(273.15), -35.0, 45.0)
    rh_b = np.clip(base_anclada[:, 0:1], 2.0, 100.0)
    gamma_b = np.log(rh_b / np.float32(100.0)) + np.float32(17.67) * t_c / (t_c + np.float32(243.5))
    td_b = np.float32(243.5) * gamma_b / np.maximum(np.float32(17.67) - gamma_b, np.float32(1.0))
    dd_base = np.clip(t_c - td_b, 0.0, 35.0)

    dd = np.clip(_softplus_np(dd_base + raw6[:, 4:5] * np.float32(4.0), 1.5), 0.0, 45.0)
    denom = np.maximum((t_c + np.float32(243.5)) * (t_c - dd + np.float32(243.5)), np.float32(100.0))
    rh_magnus = np.float32(100.0) * np.exp(np.clip(np.float32(-17.67 * 243.5) * dd / denom, -10.0, 0.0))

    gate = np.float32(1.0) / (np.float32(1.0) + np.exp(-raw6[:, 5:6], dtype=np.float32))
    rh_final = (np.float32(1.0) - gate) * rh_dir + gate * rh_magnus
    return np.concatenate((rh_final, t_pred, pred_cruda[:, 2:4]), axis=1)


def predecir_u5_numpy(grilla, estado, x, horas, lote=24):
    """Ejecuta U5_geo_multiescala en NumPy puro desde las claves v14_u5_* del .npz."""
    p = _cargar_rama_f32(estado, "v14_u5_")
    clima_gfs = estado["ancla_clima_gfs"]
    clima_des = (estado["ancla_clima"] + estado["v13_clima_des_delta"].astype(np.float32)
                 if "v13_clima_des_delta" in estado else p["clima_des"])
    base_ch = int(p["base_ch"])
    terreno = describir_relieve(grilla)
    alto, ancho = grilla.forma
    micro_base = p["microclima"]

    salidas = []
    for inicio in range(0, len(horas), lote):
        xb = x[inicio:inicio + lote]
        hb = horas[inicio:inicio + lote]
        gfs_t = interpolar_paso(grilla, xb[:, 2])
        anom_gfs = (gfs_t - clima_gfs[hb]).astype(np.float32)
        base_a = (clima_des[hb] + anom_gfs).astype(np.float32)

        xf = construir_entradas_u5(grilla, terreno, xb, hb, base_a, anom_gfs)
        xf_n = np.clip((xf - p["media"]) / p["desv"], -6.0, 6.0).astype(np.float32)
        xg = rasgos_sinopticos_26(xb)
        xg_n = np.clip((xg - p["gm"]) / p["gs"], -6.0, 6.0).astype(np.float32)
        cb = _ciclo_mat(hb)

        # Codificador sinóptico 17x13 (base_sin = 48)
        s = _silu_np(_group_norm_np(_conv2d_np(xg_n, p["sin_in_0_weight"], p["sin_in_0_bias"], padding=1),
                                    p["sin_in_1_weight"], p["sin_in_1_bias"], 8))
        s = _bloque_se_np(s, p, "sin_b1", 48)
        sd = _silu_np(_group_norm_np(_conv2d_np(s, p["sin_dil_0_weight"], p["sin_dil_0_bias"], padding=2, dilation=2),
                                     p["sin_dil_1_weight"], p["sin_dil_1_bias"], 8))
        sd = _silu_np(_group_norm_np(_conv2d_np(sd, p["sin_dil_3_weight"], p["sin_dil_3_bias"], padding=1),
                                     p["sin_dil_4_weight"], p["sin_dil_4_bias"], 8))
        s = s + sd

        # Contexto sinóptico global FiLM
        s_mean = s.mean(axis=(2, 3))
        s_std = s.std(axis=(2, 3))
        s_max = s.max(axis=(2, 3))
        cond = np.concatenate((s_mean, s_std, s_max, cb), axis=1)
        cond = _silu_np(cond @ p["cond_mlp_0_weight"].T + p["cond_mlp_0_bias"])
        cond = _silu_np(cond @ p["cond_mlp_2_weight"].T + p["cond_mlp_2_bias"])

        # Proyección geográfica exacta 17x13 -> 70x35 (y escalas 35x17 y 17x8)
        s_geo = _proyectar_geo_np(grilla, s)
        g_70 = _silu_np(_group_norm_np(_conv2d_np(s_geo, p["sin_proj_0_weight"], p["sin_proj_0_bias"]),
                                       p["sin_proj_1_weight"], p["sin_proj_1_bias"], 6))
        g_35 = _avg_pool2d_np(g_70)
        g_17 = _avg_pool2d_np(g_35)

        micro = np.broadcast_to(micro_base, (len(hb), micro_base.shape[1], alto, ancho))
        f1 = _bloque_se_film_np(np.concatenate((xf_n, micro, g_70), axis=1), cond, p, "e1", base_ch)
        f2 = _bloque_se_film_np(np.concatenate((_avg_pool2d_np(f1), g_35), axis=1), cond, p, "e2", base_ch * 2)
        b = _bloque_se_film_np(np.concatenate((_avg_pool2d_np(f2), g_17), axis=1), cond, p, "cuello", base_ch * 3)

        u2 = _bloque_se_film_np(np.concatenate((_bilinear_np(b, f2.shape[2], f2.shape[3]), f2), axis=1), cond, p, "d2", base_ch * 2)
        u1 = _bloque_se_film_np(np.concatenate((_bilinear_np(u2, f1.shape[2], f1.shape[3]), f1), axis=1), cond, p, "d1", base_ch)
        raw6 = _conv2d_np(u1, p["salida_weight"], p["salida_bias"])

        base_2d = base_a.reshape(len(hb), alto, ancho, 4).transpose(0, 3, 1, 2)
        pred_2d = _reconstruir_fisico_u5_np(raw6, base_2d, p["esc_error"])
        pred = pred_2d.transpose(0, 2, 3, 1).reshape(len(hb), alto * ancho, 4)
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        salidas.append(pred.astype(np.float32))
    return np.concatenate(salidas, axis=0)


def predecir_m1_numpy(grilla, estado, x, horas, lote=48):
    """Ejecuta M1_analog_neural en NumPy puro desde las claves v14_m1_* del .npz."""
    p = _cargar_rama_f32(estado, "v14_m1_")
    clima_gfs = estado["ancla_clima_gfs"]
    clima_des = (estado["ancla_clima"] + estado["v13_clima_des_delta"].astype(np.float32)
                 if "v13_clima_des_delta" in estado else p["clima_des"])

    emb_k = p["emb_k"]        # (4, M, 64)
    h_k = p["h_k"]            # (M,)
    dias_k = p["dias_k"]      # (M,)
    mem_coef = p["mem_coef"]  # (4, M, R)
    bases = p["bases"]        # (4, R, 2450)
    esc = p["esc_error"]      # (4,)

    temp = np.clip(np.exp(p["log_temp"]), 1.0, 40.0).reshape(4, 1, 1)
    ag_h = np.clip(np.exp(p["log_hora"]), 0.1, 15.0).reshape(4, 1, 1)
    rec_c = np.clip(np.exp(p["log_rec"]), 1e-4, 0.10).reshape(4, 1, 1)

    salidas = []
    for inicio in range(0, len(horas), lote):
        xb = x[inicio:inicio + lote]
        hb = horas[inicio:inicio + lote]
        xg = rasgos_sinopticos_26(xb)
        xg_n = np.clip((xg - p["gm"]) / p["gs"], -6.0, 6.0).astype(np.float32)
        cb = _ciclo_mat(hb)

        h = _silu_np(_group_norm_np(_conv2d_np(xg_n, p["enc_0_weight"], p["enc_0_bias"], padding=1),
                                    p["enc_1_weight"], p["enc_1_bias"], 8))
        h = _silu_np(_group_norm_np(_conv2d_np(h, p["enc_3_weight"], p["enc_3_bias"], padding=2, dilation=2),
                                    p["enc_4_weight"], p["enc_4_bias"], 8))
        h = _silu_np(_group_norm_np(_conv2d_np(h, p["enc_7_weight"], p["enc_7_bias"], padding=1),
                                    p["enc_8_weight"], p["enc_8_bias"], 8))
        feat = np.concatenate((
            h.mean(axis=(2, 3)),
            h[:, :, :8, :6].mean(axis=(2, 3)),
            h[:, :, :8, 6:].mean(axis=(2, 3)),
            h[:, :, 8:, :6].mean(axis=(2, 3)),
            h[:, :, 8:, 6:].mean(axis=(2, 3)),
            cb,
        ), axis=1)

        embs = []
        for c in range(4):
            z = feat @ p[f"proy_{c}_0_weight"].T + p[f"proy_{c}_0_bias"]
            z = _silu_np(_layer_norm_np(z, p[f"proy_{c}_1_weight"], p[f"proy_{c}_1_bias"]))
            z = z @ p[f"proy_{c}_4_weight"].T + p[f"proy_{c}_4_bias"]
            z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), np.float32(1e-12))
            embs.append(z)
        emb_q = np.stack(embs, axis=0)  # (4, B, 64)

        sim = np.matmul(emb_q, np.swapaxes(emb_k, 1, 2))  # (4, B, M)
        fase = (np.cos((hb.astype(np.float32)[:, None] - h_k[None, :]) * np.float32(np.pi / 12.0)) - np.float32(1.0))[None]
        logits = temp * sim + ag_h * fase + rec_c * dias_k[None, None, :]
        logits -= logits.max(axis=-1, keepdims=True)
        w = np.exp(logits, dtype=np.float32)
        w /= w.sum(axis=-1, keepdims=True)
        pred_c = np.matmul(w, mem_coef)  # (4, B, R)

        res = np.stack([(pred_c[c] @ bases[c]) * esc[c] for c in range(4)], axis=-1)
        gfs_t = interpolar_paso(grilla, xb[:, 2])
        pred = clima_des[hb] + (gfs_t - clima_gfs[hb]) + res
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        salidas.append(pred.astype(np.float32))
    return np.concatenate(salidas, axis=0)


def _exportar_compacto(prefijo, modelo, meta, *, excluir_regimen=True):
    estado = {}
    for k, v in meta.items():
        if isinstance(v, (int, np.integer)):
            estado[f"{prefijo}_{k}"] = np.int32(v)
        else:
            arr = np.asarray(v, dtype=np.float32)
            estado[f"{prefijo}_{k}"] = arr.astype(np.float16) if (arr.ndim >= 2 and k not in ("media", "desv", "gm", "gs")) else arr
    for nombre, tensor in modelo.state_dict().items():
        if excluir_regimen and nombre.startswith("regimen."):
            continue
        arr = tensor.detach().cpu().numpy().astype(np.float32).copy()
        estado[f"{prefijo}_{nombre.replace('.', '_')}"] = arr.astype(np.float16) if arr.ndim >= 2 else arr
    return estado


# --- Entrenamientos oficiales sobre las 2 935 horas ---

def entrenar_m1_oficial(grilla, x_all, h_all, y_all, t_all, dispositivo):
    preparar_entrenamiento(dispositivo, SEMILLA_M1)
    rng = np.random.default_rng(SEMILLA_M1)

    ent = np.flatnonzero(t_all < FIN_OFICIAL)
    fechas_ent = np.array([fecha(s) for s in t_all[ent]])
    dias = ((fechas_ent - fecha(FIN_OFICIAL)) / np.timedelta64(24, "h")).astype(np.float32)
    horas_abs = ((fechas_ent - fechas_ent[0]) / np.timedelta64(1, "h")).astype(np.float32)

    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)]).astype(np.float32)
    anom_gfs = gfs_ent - clima_gfs[h_all[ent]]
    desajuste = y_all[ent] - anom_gfs
    foco = np.flatnonzero(dias >= -42.0)
    clima_des = np.stack([desajuste[foco[h_all[ent][foco] == k]].mean(0) if (h_all[ent][foco] == k).any()
                          else desajuste[h_all[ent] == k].mean(0) for k in range(24)]).astype(np.float32)
    clima_base = np.stack([y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])

    residuo = (desajuste - clima_des[h_all[ent]]).astype(np.float32)
    esc_error = np.sqrt(np.mean(residuo[foco] ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    ref_clima = np.sqrt(np.mean((y_all[ent] - clima_base[h_all[ent]]) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    peso_ch = ((esc_error / ref_clima) ** 2).astype(np.float32)
    peso_ch /= peso_ch.mean()

    rango = 144
    bases, coefs = [], []
    for c in range(4):
        campo = (residuo[..., c] / esc_error[c]).astype(np.float32)
        b = base_espacial(campo, rango=rango).astype(np.float32)
        bases.append(b)
        coefs.append((campo @ b.T).astype(np.float32))
    bases_np = np.stack(bases, axis=0)
    coefs_np = np.stack(coefs, axis=0)

    g_raw = rasgos_sinopticos_26(x_all[ent])
    gm = g_raw.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    gs = g_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    g_n = np.clip((g_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

    t_g = torch.from_numpy(g_n).to(dispositivo)
    t_c = torch.from_numpy(_ciclo_mat(h_all[ent])).to(dispositivo)
    t_h = torch.from_numpy(h_all[ent].astype(np.float32)).to(dispositivo)
    t_dias = torch.from_numpy(dias).to(dispositivo)
    t_mem = torch.from_numpy(coefs_np).to(dispositivo)
    t_w_ch = torch.from_numpy(peso_ch).view(4, 1, 1).to(dispositivo)
    t_wt = torch.from_numpy((np.exp(dias / 38.0).clip(0.20, 1.0)).astype(np.float32)).to(dispositivo)
    t_wt = t_wt / t_wt.mean()
    excl = torch.from_numpy(np.abs(horas_abs[:, None] - horas_abs[None, :]) < 48.0).to(dispositivo)

    epocas, lote, lr, wd = 45, 64, 1.2e-3, 3e-2
    modelo = RecuperadorAnalogosNeural(in_ch=g_n.shape[1], emb_dim=64, dropout=0.15).to(dispositivo)
    modelo_ema = copy.deepcopy(modelo).eval()
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = max(1, (len(ent) + lote - 1) // lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epocas, steps_per_epoch=pasos)

    print(f"[1/2] Entrenando M1_analog_neural + EMA ({len(ent)} h, {n_params:,} params)...", flush=True)
    t0 = perf_counter()
    paso_g = 0
    for ep in range(1, epocas + 1):
        modelo.train()
        orden = rng.permutation(len(ent))
        acc, nl = 0.0, 0
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            k_idx = torch.as_tensor(rng.choice(len(ent), size=min(1024, len(ent)), replace=False), device=dispositivo)
            opt.zero_grad(set_to_none=True)
            eq = modelo.codificar(t_g[idx], t_c[idx])
            ek = modelo.codificar(t_g[k_idx], t_c[k_idx])
            pc = modelo(eq, t_h[idx], ek, t_h[k_idx], t_dias[k_idx], t_mem[:, k_idx], excl[idx][:, k_idx])
            loss = (((pc - t_mem[:, idx]).square() * t_w_ch).mean(dim=-1) * t_wt[idx][None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
            paso_g += 1
            d_ema = min(0.99, (1.0 + paso_g) / (10.0 + paso_g))
            with torch.no_grad():
                for pe, p_cur in zip(modelo_ema.parameters(), modelo.parameters()):
                    pe.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)
            acc += float(loss.detach())
            nl += 1
        if ep % 15 == 0 or ep == epocas:
            print(f"  M1 época {ep:02d}/{epocas} | pérdida {acc / nl:.5f} | {perf_counter() - t0:.1f}s", flush=True)

    modelo_ema.eval()
    with torch.no_grad():
        emb_k_all = torch.cat([modelo_ema.codificar(t_g[i:i + 128], t_c[i:i + 128])
                               for i in range(0, len(ent), 128)], dim=1).cpu().numpy().astype(np.float32)

    meta = dict(
        peso=PESO_V14_M1, gm=gm, gs=gs, esc_error=esc_error,
        emb_k=emb_k_all, h_k=h_all[ent].astype(np.float32), dias_k=dias,
        mem_coef=coefs_np, bases=bases_np,
    )
    est = _exportar_compacto("v14_m1", modelo_ema, meta, excluir_regimen=False)
    aux = dict(clima_gfs=clima_gfs, clima_des=clima_des, emb_k=emb_k_all, h_k=h_all[ent].astype(np.float32),
               dias_k=dias, mem_coef=coefs_np, bases=bases_np, esc_error=esc_error, gm=gm, gs=gs)
    sincronizar_dispositivo(dispositivo)
    return modelo_ema, est, aux, round(perf_counter() - t0, 2)


def entrenar_u5_oficial(grilla, terreno, x_all, h_all, y_all, t_all, dispositivo, *, semilla=SEMILLA_U5):
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < FIN_OFICIAL)
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(FIN_OFICIAL)) / np.timedelta64(24, "h")).astype(np.float32)
    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)]).astype(np.float32)
    anom_gfs = (gfs_ent - clima_gfs[h_all[ent]]).astype(np.float32)
    desajuste = y_all[ent] - anom_gfs
    foco = np.flatnonzero(dias >= -42.0)
    clima_des = np.stack([desajuste[foco[h_all[ent][foco] == k]].mean(0) if (h_all[ent][foco] == k).any()
                          else desajuste[h_all[ent] == k].mean(0) for k in range(24)]).astype(np.float32)
    clima_base = np.stack([y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])

    residuo_foco = desajuste[foco] - clima_des[h_all[ent][foco]]
    esc_error = np.sqrt(np.mean(residuo_foco ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    ref_clima = np.sqrt(np.mean((y_all[ent] - clima_base[h_all[ent]]) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    peso_ch = ((esc_error / ref_clima) ** 2).astype(np.float32)
    peso_ch /= peso_ch.mean()

    base_a = (clima_des[h_all[ent]] + anom_gfs).astype(np.float32)
    x_tr = construir_entradas_u5(grilla, terreno, x_all[ent], h_all[ent], base_a, anom_gfs)
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)

    g_raw = rasgos_sinopticos_26(x_all[ent])
    gm = g_raw.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    gs = g_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    g_tr_n = np.clip((g_raw - gm) / gs, -6.0, 6.0).astype(np.float32)
    c_tr = _ciclo_mat(h_all[ent])

    alto, ancho = grilla.forma
    y_2d = y_all[ent].reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    base_2d = base_a.reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    reg_tr = np.stack((
        (y_2d[:, 0] < 30.0).astype(np.float32),
        (y_2d[:, 0] >= 90.0).astype(np.float32),
        (np.hypot(y_2d[:, 2], y_2d[:, 3]) >= 8.0).astype(np.float32),
    ), axis=1)
    w_tiempo = np.exp(dias / 38.0).clip(0.20, 1.0).astype(np.float32)
    w_tiempo /= w_tiempo.mean()

    epocas, lote, lr, wd, ema_decay = 40, 32, 1.3e-3, 2.5e-2, 0.992
    modelo = UNetGeoMultiescala(grilla, x_tr.shape[1], base=32, base_sin=48, dim_micro=8, dropout=0.08).to(dispositivo)
    modelo_ema = copy.deepcopy(modelo).eval()
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = max(1, (len(x_tr_n) + lote - 1) // lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epocas, steps_per_epoch=pasos)

    esc_t = torch.from_numpy(esc_error).view(1, 4, 1, 1).to(dispositivo)
    w_ch_t = torch.from_numpy(peso_ch).view(1, 4, 1, 1).to(dispositivo)
    esc_rap = float(np.sqrt(0.5 * (esc_error[2] ** 2 + esc_error[3] ** 2)))
    w_rap_norm = float(0.5 * (peso_ch[2] + peso_ch[3]))

    t_x = torch.from_numpy(x_tr_n).to(dispositivo)
    t_g = torch.from_numpy(g_tr_n).to(dispositivo)
    t_c = torch.from_numpy(c_tr).to(dispositivo)
    t_y = torch.from_numpy(y_2d).to(dispositivo)
    t_base = torch.from_numpy(base_2d).to(dispositivo)
    t_reg = torch.from_numpy(reg_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    print(f"[2/2] Entrenando U5_geo_multiescala + EMA ({len(ent)} h, {n_params:,} params)...", flush=True)
    t0 = perf_counter()
    paso_g = 0
    modelo.train()
    for ep in range(1, epocas + 1):
        orden = rng.permutation(len(x_tr_n))
        acc, nl = 0.0, 0
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, gb, cb, yb, bb, rb, wb = t_x[idx], t_g[idx], t_c[idx], t_y[idx], t_base[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            raw6, logits = modelo(xb, gb, cb)
            pf = reconstruir_fisico_u5(raw6, bb, esc_t)
            err2 = ((pf - yb) / esc_t).square() * w_ch_t
            ext_rh = 1.0 + 0.35 * rb[:, 0:1] + 0.55 * rb[:, 1:2]
            ext_uv = 1.0 + 0.45 * rb[:, 2:3]
            w_ext = torch.cat((ext_rh, torch.ones_like(ext_rh), ext_uv, ext_uv), dim=1)
            loss_reg = (err2 * w_ext * wb).mean()
            rap_p = torch.sqrt(pf[:, 2:3].square() + pf[:, 3:4].square() + 1e-4)
            rap_y = torch.sqrt(yb[:, 2:3].square() + yb[:, 3:4].square() + 1e-4)
            loss_rap = (((rap_p - rap_y) / esc_rap).square() * ext_uv * wb).mean() * w_rap_norm
            loss_bce = (F.binary_cross_entropy_with_logits(logits, rb, reduction="none") * wb).mean()
            loss = loss_reg + 0.15 * loss_rap + 0.05 * loss_bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
            paso_g += 1
            d_ema = min(ema_decay, (1.0 + paso_g) / (10.0 + paso_g))
            with torch.no_grad():
                for pe, p_cur in zip(modelo_ema.parameters(), modelo.parameters()):
                    pe.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)
            acc += float(loss.detach())
            nl += 1
        if ep % 10 == 0 or ep == epocas:
            print(f"  U5 época {ep:02d}/{epocas} | pérdida {acc / nl:.5f} | {perf_counter() - t0:.1f}s", flush=True)

    meta = dict(base_ch=32, peso=PESO_V14_U5, esc_error=esc_error, media=media, desv=desv, gm=gm, gs=gs)
    est = _exportar_compacto("v14_u5", modelo_ema.eval(), meta, excluir_regimen=True)
    aux = dict(clima_gfs=clima_gfs, clima_des=clima_des, esc_error=esc_error, media=media, desv=desv, gm=gm, gs=gs)
    sincronizar_dispositivo(dispositivo)
    return modelo_ema.eval(), est, aux, round(perf_counter() - t0, 2)


def predecir_torch_paridad_v14(grilla, terreno, m_m1, aux_m1, m_u5, aux_u5, x_test, h_test, dispositivo):
    alto, ancho = grilla.forma
    gfs_t = interpolar_paso(grilla, x_test[:, 2])

    # M1 PyTorch float32
    gm, gs = aux_m1["gm"], aux_m1["gs"]
    xg_n = np.clip((rasgos_sinopticos_26(x_test) - gm) / gs, -6.0, 6.0).astype(np.float32)
    t_ek = torch.from_numpy(aux_m1["emb_k"]).to(dispositivo)
    t_hk = torch.from_numpy(aux_m1["h_k"]).to(dispositivo)
    t_dk = torch.from_numpy(aux_m1["dias_k"]).to(dispositivo)
    t_mc = torch.from_numpy(aux_m1["mem_coef"]).to(dispositivo)
    c_test = _ciclo_mat(h_test)
    pcs = []
    with torch.no_grad():
        for i in range(0, len(h_test), 64):
            eq = m_m1.codificar(torch.from_numpy(xg_n[i:i + 64]).to(dispositivo),
                                torch.from_numpy(c_test[i:i + 64]).to(dispositivo))
            pc = m_m1(eq, torch.from_numpy(h_test[i:i + 64].astype(np.float32)).to(dispositivo),
                      t_ek, t_hk, t_dk, t_mc, None)
            pcs.append(pc.cpu().numpy())
    pc_np = np.concatenate(pcs, axis=1)
    res_m1 = np.stack([(pc_np[c] @ aux_m1["bases"][c]) * aux_m1["esc_error"][c] for c in range(4)], axis=-1)
    p_m1 = aux_m1["clima_des"][h_test] + (gfs_t - aux_m1["clima_gfs"][h_test]) + res_m1
    p_m1[..., 0] = np.clip(p_m1[..., 0], 0.0, 100.0)

    # U5 PyTorch float32
    anom_gfs = (gfs_t - aux_u5["clima_gfs"][h_test]).astype(np.float32)
    base_a = (aux_u5["clima_des"][h_test] + anom_gfs).astype(np.float32)
    xv = construir_entradas_u5(grilla, terreno, x_test, h_test, base_a, anom_gfs)
    xv_n = np.clip((xv - aux_u5["media"]) / aux_u5["desv"], -6.0, 6.0).astype(np.float32)
    gv_n = np.clip((rasgos_sinopticos_26(x_test) - aux_u5["gm"]) / aux_u5["gs"], -6.0, 6.0).astype(np.float32)
    base_2d = base_a.reshape(len(h_test), alto, ancho, 4).transpose(0, 3, 1, 2)
    esc_t = torch.from_numpy(aux_u5["esc_error"]).view(1, 4, 1, 1).to(dispositivo)
    ps5 = []
    with torch.no_grad():
        for i in range(0, len(h_test), 48):
            raw6, _ = m_u5(
                torch.from_numpy(xv_n[i:i + 48]).to(dispositivo),
                torch.from_numpy(gv_n[i:i + 48]).to(dispositivo),
                torch.from_numpy(c_test[i:i + 48]).to(dispositivo),
            )
            pf = reconstruir_fisico_u5(raw6, torch.from_numpy(base_2d[i:i + 48]).to(dispositivo), esc_t)
            ps5.append(pf.cpu().numpy())
    p_u5 = np.concatenate(ps5, axis=0).transpose(0, 2, 3, 1).reshape(len(h_test), alto * ancho, 4)
    p_u5[..., 0] = np.clip(p_u5[..., 0], 0.0, 100.0)
    return p_m1.astype(np.float32), p_u5.astype(np.float32)


def ejecutar(datos, base_v11, base_v13, destino):
    if destino.resolve() == (ROOT / "models").resolve():
        raise ValueError("No se permite escribir en models/.")
    dispositivo = dispositivo_entrenamiento()
    print(f"Dispositivo PyTorch activo: {dispositivo}", flush=True)

    g, _, _, t, _, x, h, y = cargar(datos)
    terreno = describir_relieve(g)
    if max(t) >= FIN_OFICIAL:
        raise ValueError("El entrenamiento oficial rebasa FIN_OFICIAL.")

    sha_v11 = hashlib.sha256(base_v11.read_bytes()).hexdigest()
    sha_v13 = hashlib.sha256(base_v13.read_bytes()).hexdigest()
    with np.load(base_v13, allow_pickle=False) as f:
        estado_v13 = dict(f)
    if len(estado_v13["reg_referencias"]) != len(t) or "v13_u4_salida_weight" not in estado_v13:
        raise ValueError("base_v13 debe ser salidas/candidato_v13/cordillera_v13.npz entrenado con 2 935 h.")
    print(f"Bases leídas (solo lectura): v11={sha_v11[:16]}... | v13={sha_v13[:16]}...", flush=True)

    m_m1, est_m1, aux_m1, t_m1 = entrenar_m1_oficial(g, x, h, y, t, dispositivo)
    m_u5, est_u5, aux_u5, t_u5 = entrenar_u5_oficial(g, terreno, x, h, y, t, dispositivo)

    # Verifica que las climatologías compartidas coinciden exactamente con v11/v13
    assert np.allclose(aux_u5["clima_gfs"], estado_v13["ancla_clima_gfs"], atol=1e-4)
    clima_des_v13 = estado_v13["ancla_clima"] + estado_v13["v13_clima_des_delta"].astype(np.float32)
    assert np.allclose(aux_u5["clima_des"], clima_des_v13, atol=2e-2)
    assert np.allclose(aux_m1["clima_des"], aux_u5["clima_des"], atol=1e-5)

    estado_v14 = (
        estado_v13
        | est_m1
        | est_u5
        | {
            "v14_peso_u2": PESO_V14_U2,
            "v14_peso_u3": PESO_V14_U3,
            "v14_peso_u4": PESO_V14_U4,
            "v14_peso_u5": PESO_V14_U5,
            "v14_peso_m1": PESO_V14_M1,
        }
    )
    destino.mkdir(parents=True, exist_ok=True)
    ruta_pesos = destino / "cordillera_v14.npz"
    np.savez_compressed(ruta_pesos, **estado_v14)
    tam = ruta_pesos.stat().st_size
    print(f"Checkpoint guardado en {ruta_pesos} ({tam:,} bytes / {tam / (1024 * 1024):.2f} MiB)", flush=True)

    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos_test = f["times"]
        if min(tiempos_test) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        x_test = ventanas(f["X"], tiempos_test)
    h_test = horas_utc(tiempos_test)

    print(f"Infiriendo {len(tiempos_test)} mapas oficiales de test.npz en NumPy puro...", flush=True)
    t_inf0 = perf_counter()
    with np.load(base_v11, allow_pickle=False) as f11:
        estado_v11 = dict(f11)
    pred_v11 = ModeloHibrido(g, estado_v11, "numpy").predecir(x_test, tiempos_test)
    with np.load(ruta_pesos, allow_pickle=False) as f14:
        cargado = dict(f14)
    p2_np = predecir_u2_numpy(g, cargado, x_test, h_test)
    p3_np = predecir_u3_numpy(g, cargado, x_test, h_test)
    p4_np = predecir_u4_numpy(g, cargado, x_test, h_test)
    p5_np = predecir_u5_numpy(g, cargado, x_test, h_test)
    pm1_np = predecir_m1_numpy(g, cargado, x_test, h_test)
    tiempo_inf_np = perf_counter() - t_inf0

    pm1_th, p5_th = predecir_torch_paridad_v14(g, terreno, m_m1, aux_m1, m_u5, aux_u5, x_test, h_test, dispositivo)
    paridad = {
        "m1_mae": {v: round(float(np.mean(np.abs(pm1_np[..., i] - pm1_th[..., i]))), 6) for i, v in enumerate(VARIABLES)},
        "m1_max": {v: round(float(np.max(np.abs(pm1_np[..., i] - pm1_th[..., i]))), 6) for i, v in enumerate(VARIABLES)},
        "u5_mae": {v: round(float(np.mean(np.abs(p5_np[..., i] - p5_th[..., i]))), 6) for i, v in enumerate(VARIABLES)},
        "u5_max": {v: round(float(np.max(np.abs(p5_np[..., i] - p5_th[..., i]))), 6) for i, v in enumerate(VARIABLES)},
    }
    print(f"Paridad NumPy (float16) vs PyTorch {dispositivo} (float32) en 792 mapas: {paridad}", flush=True)
    assert paridad["m1_mae"]["RH"] < 0.05 and paridad["u5_mae"]["RH"] < 0.05, f"Paridad RH fuera de rango: {paridad}"

    pred_v13 = (
        pred_v11
        + cargado["v13_u2_peso"] * (p2_np - pred_v11)
        + cargado["v13_u3_peso"] * (p3_np - pred_v11)
        + cargado["v13_u4_peso"] * (p4_np - pred_v11)
    )
    pred_v13[..., 0] = np.clip(pred_v13[..., 0], 0.0, 100.0)

    pred_v14 = (
        pred_v11
        + cargado["v14_peso_u2"] * (p2_np - pred_v11)
        + cargado["v14_peso_u3"] * (p3_np - pred_v11)
        + cargado["v14_peso_u4"] * (p4_np - pred_v11)
        + cargado["v14_peso_u5"] * (p5_np - pred_v11)
        + cargado["v14_peso_m1"] * (pm1_np - pred_v11)
    )
    pred_v14[..., 0] = np.clip(pred_v14[..., 0], 0.0, 100.0)

    ruta_csv = destino / "submission_v14.csv"
    exportar_csv(datos, ruta_csv, pred_v14, tiempos_test, g.forma)
    chequeo_csv = verificar_csv(datos, ruta_csv)

    diff11 = np.abs(pred_v14 - pred_v11)
    diff13 = np.abs(pred_v14 - pred_v13)
    rap11 = np.hypot(pred_v11[..., 2], pred_v11[..., 3])
    rap13 = np.hypot(pred_v13[..., 2], pred_v13[..., 3])
    rap14 = np.hypot(pred_v14[..., 2], pred_v14[..., 3])
    cambios = {
        "mae_vs_v11": {v: round(float(diff11[..., i].mean()), 5) for i, v in enumerate(VARIABLES)},
        "mae_vs_v13": {v: round(float(diff13[..., i].mean()), 5) for i, v in enumerate(VARIABLES)},
        "celdas_RH_menor_30": {
            "v11": int((pred_v11[..., 0] < 30).sum()),
            "v13": int((pred_v13[..., 0] < 30).sum()),
            "v14": int((pred_v14[..., 0] < 30).sum()),
        },
        "celdas_RH_mayor_igual_90": {
            "v11": int((pred_v11[..., 0] >= 90).sum()),
            "v13": int((pred_v13[..., 0] >= 90).sum()),
            "v14": int((pred_v14[..., 0] >= 90).sum()),
        },
        "celdas_viento_mayor_igual_8": {
            "v11": int((rap11 >= 8).sum()),
            "v13": int((rap13 >= 8).sum()),
            "v14": int((rap14 >= 8).sum()),
        },
    }

    sha_pesos = hashlib.sha256(ruta_pesos.read_bytes()).hexdigest()
    sha_csv = hashlib.sha256(ruta_csv.read_bytes()).hexdigest()
    assert sha_v11 == hashlib.sha256(base_v11.read_bytes()).hexdigest(), "base v11 alterada"
    assert sha_v13 == hashlib.sha256(base_v13.read_bytes()).hexdigest(), "base v13 alterada"

    verificacion = {
        "dispositivo_entrenamiento": str(dispositivo),
        "horas_entrenamiento": int(len(t)),
        "horas_test": int(len(tiempos_test)),
        "pesos_ensamble": {
            "u2": PESO_V14_U2.tolist(), "u3": PESO_V14_U3.tolist(),
            "u4": PESO_V14_U4.tolist(), "u5": PESO_V14_U5.tolist(), "m1": PESO_V14_M1.tolist(),
        },
        "semillas": {"m1": SEMILLA_M1, "u5": SEMILLA_U5},
        "tiempos_entrenamiento_s": {"m1": t_m1, "u5": t_u5, "total": round(t_m1 + t_u5, 2)},
        "tiempo_inferencia_792_mapas_numpy_s": round(tiempo_inf_np, 2),
        "paridad_numpy_f16_vs_torch_f32": paridad,
        "base_v11_sha256": sha_v11,
        "base_v13_sha256": sha_v13,
        "cordillera_v14_npz": {"bytes": int(tam), "mib": round(tam / (1024 * 1024), 2), "sha256": sha_pesos},
        "submission_v14_csv": {"bytes": int(ruta_csv.stat().st_size), "sha256": sha_csv},
        "verificacion_csv": chequeo_csv,
        "comparacion_test": cambios,
    }
    ruta_meta = destino / "verificacion_v14.json"
    ruta_meta.write_text(json.dumps(verificacion, indent=2), encoding="utf-8")

    print("\n=== Artefactos verificados de Cordillera v14 ===", flush=True)
    print(f"  {ruta_pesos.name} | {tam:,} bytes ({tam / (1024 * 1024):.2f} MiB) | SHA-256 {sha_pesos}", flush=True)
    print(f"  {ruta_csv.name}   | {ruta_csv.stat().st_size:,} bytes | SHA-256 {sha_csv}", flush=True)
    print(f"  CSV OK: {chequeo_csv['filas']} filas, {chequeo_csv['nans']} NaNs, {chequeo_csv['infinitos']} infinitos, IDs exactos={chequeo_csv['ids_exactos']}", flush=True)
    print(f"  Verificación completa guardada en {ruta_meta}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datos", type=Path, default=ROOT / "data")
    p.add_argument("--base-v11", type=Path, default=ROOT / "models" / "cordillera_v11.npz")
    p.add_argument("--base-v13", type=Path, default=ROOT / "salidas" / "candidato_v13" / "cordillera_v13.npz")
    p.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v14")
    args = p.parse_args()
    ejecutar(args.datos, args.base_v11, args.base_v13, args.destino)
