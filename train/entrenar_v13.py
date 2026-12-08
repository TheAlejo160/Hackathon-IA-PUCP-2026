"""Entrena y exporta Cordillera v13 (v11 + U2 + U3 + U4_ch_extremos) en salidas/candidato_v13/.

Conserva intactos v11, v12 y todos los archivos en models/. Usa exclusivamente
los cuatro archivos oficiales en data/ y entrena con el backend PyTorch disponible.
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
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from app.calibracion import describir_relieve
from app.modelo import ROOT, horas_utc, ventanas
from app.modelo_hibrido import ModeloHibrido
from train.calibrar_residuos import cargar, fecha
from train.cnn_regional import dispositivo_entrenamiento, preparar_entrenamiento, sincronizar_dispositivo
from train.entrenar import VARIABLES, exportar_csv
from train.experimento_v13 import (
    UNetCordillera,
    UNetV13SatViento,
    construir_entradas_downscaler,
    interpolar_paso,
    rasgos_sinopticos_18,
    soft_clamp_rh,
)
from train.sectorizar import FIN_OFICIAL

PESO_U2 = np.array([0.04, 0.08, 0.08, 0.08], dtype=np.float32)
PESO_U3 = np.array([0.08, 0.12, 0.12, 0.12], dtype=np.float32)
PESO_U4 = np.array([0.14, 0.14, 0.14, 0.14], dtype=np.float32)

SEMILLA_U2 = 1501
SEMILLA_U3 = 1601
SEMILLA_U4 = 1701


class UNetSinoptico(nn.Module):
    """U3: UNet 70x35 con codificador sinóptico 17x13 (12 canales GFS)."""
    def __init__(self, canales_finos, base=24, dropout=0.08):
        super().__init__()
        g_b = 6 if base % 6 == 0 else 8
        self.sinoptico = nn.Sequential(
            nn.Conv2d(12, base, 3, padding=1), nn.GroupNorm(g_b, base), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=2, dilation=2), nn.GroupNorm(g_b, base), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=1), nn.GroupNorm(g_b, base), nn.SiLU(),
        )

        def bloque(c_in, c_out, drop):
            g_out = 6 if c_out % 6 == 0 else 8
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(g_out, c_out), nn.SiLU(),
                nn.Dropout(drop),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(g_out, c_out), nn.SiLU(),
            )

        self.e1 = bloque(canales_finos, base, dropout * 0.5)
        self.s1 = nn.Conv2d(canales_finos, base, 1)
        self.e2 = bloque(base, base * 2, dropout)
        self.s2 = nn.Conv2d(base, base * 2, 1)
        self.cuello = bloque(base * 2 + base, base * 3, dropout)
        self.sc = nn.Conv2d(base * 2 + base, base * 3, 1)
        self.d2 = bloque(base * 3 + base * 2, base * 2, dropout)
        self.sd2 = nn.Conv2d(base * 3 + base * 2, base * 2, 1)
        self.d1 = bloque(base * 2 + base, base, dropout * 0.5)
        self.sd1 = nn.Conv2d(base * 2 + base, base, 1)
        self.salida = nn.Conv2d(base, 4, 1)
        self.regimen = nn.Conv2d(base, 3, 1)

    def forward(self, x_fino, x_gfs):
        f1 = self.e1(x_fino) + self.s1(x_fino)
        p1 = F.avg_pool2d(f1, 2)
        f2 = self.e2(p1) + self.s2(p1)
        p2 = F.avg_pool2d(f2, 2)
        sin = self.sinoptico(x_gfs)
        sin_b = F.interpolate(sin, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        c_in = torch.cat((p2, sin_b), dim=1)
        b = self.cuello(c_in) + self.sc(c_in)
        u2 = F.interpolate(b, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        u2_in = torch.cat((u2, f2), dim=1)
        u2 = self.d2(u2_in) + self.sd2(u2_in)
        u1 = F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        u1_in = torch.cat((u1, f1), dim=1)
        u1 = self.d1(u1_in) + self.sd1(u1_in)
        return self.salida(u1), self.regimen(u1)


# --- Primitivas de inferencia pura en NumPy ---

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


def _sigmoid_np(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x, dtype=np.float32))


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


def _bloque_u2_np(x, p, prefijo):
    h = _conv2d_np(x, p[f"{prefijo}_net_0_weight"], p[f"{prefijo}_net_0_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_net_1_weight"], p[f"{prefijo}_net_1_bias"], 8))
    h = _conv2d_np(h, p[f"{prefijo}_net_4_weight"], p[f"{prefijo}_net_4_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_net_5_weight"], p[f"{prefijo}_net_5_bias"], 8))
    skip_w = p.get(f"{prefijo}_skip_weight")
    skip = _conv2d_np(x, skip_w, p[f"{prefijo}_skip_bias"]) if skip_w is not None else x
    return h + skip


def _bloque_u3_np(x, p, prefijo, c_out):
    g = 6 if c_out % 6 == 0 else 8
    h = _conv2d_np(x, p[f"{prefijo}_0_weight"], p[f"{prefijo}_0_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_1_weight"], p[f"{prefijo}_1_bias"], g))
    h = _conv2d_np(h, p[f"{prefijo}_4_weight"], p[f"{prefijo}_4_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_5_weight"], p[f"{prefijo}_5_bias"], g))
    return h


def _bloque_se_np(x, p, prefijo, c_out):
    g = 8 if c_out % 8 == 0 else (6 if c_out % 6 == 0 else 4)
    h = _conv2d_np(x, p[f"{prefijo}_conv1_weight"], p[f"{prefijo}_conv1_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_gn1_weight"], p[f"{prefijo}_gn1_bias"], g))
    h = _conv2d_np(h, p[f"{prefijo}_conv2_weight"], p[f"{prefijo}_conv2_bias"], padding=1)
    h = _silu_np(_group_norm_np(h, p[f"{prefijo}_gn2_weight"], p[f"{prefijo}_gn2_bias"], g))
    pool = h.mean(axis=(2, 3), keepdims=True)
    se = _silu_np(_conv2d_np(pool, p[f"{prefijo}_se_1_weight"], p[f"{prefijo}_se_1_bias"]))
    se = _sigmoid_np(_conv2d_np(se, p[f"{prefijo}_se_3_weight"], p[f"{prefijo}_se_3_bias"]))
    h = h * se
    skip_w = p.get(f"{prefijo}_skip_weight")
    skip = _conv2d_np(x, skip_w, p[f"{prefijo}_skip_bias"]) if skip_w is not None else x
    return h + skip


def _cargar_rama_f32(estado, prefijo):
    return {
        k[len(prefijo):]: (v.astype(np.float32) if v.dtype == np.float16 else v)
        for k, v in estado.items()
        if k.startswith(prefijo)
    }


def predecir_u2_numpy(grilla, estado, x, horas, lote=24):
    p = _cargar_rama_f32(estado, "v13_u2_")
    clima_u2 = (estado["reg_clima"] + p["clima_delta"]) if "clima_delta" in p else p["clima"]
    terreno = describir_relieve(grilla)
    alto, ancho = grilla.forma
    salidas = []
    for inicio in range(0, len(horas), lote):
        xb = x[inicio:inicio + lote]
        hb = horas[inicio:inicio + lote]
        clima_h = clima_u2[hb]
        xf = construir_entradas_downscaler(grilla, terreno, xb, hb, clima_h)
        xf_n = np.clip((xf - p["media"]) / p["desv"], -6.0, 6.0).astype(np.float32)

        s1 = _bloque_u2_np(xf_n, p, "e1")
        s2 = _bloque_u2_np(_avg_pool2d_np(s1), p, "e2")
        b = _bloque_u2_np(_avg_pool2d_np(s2), p, "cuello")
        u2 = _bloque_u2_np(np.concatenate((_bilinear_np(b, s2.shape[2], s2.shape[3]), s2), axis=1), p, "d2")
        u1 = _bloque_u2_np(np.concatenate((_bilinear_np(u2, s1.shape[2], s1.shape[3]), s1), axis=1), p, "d1")
        anom = _conv2d_np(u1, p["salida_weight"], p["salida_bias"])
        anom = anom.transpose(0, 2, 3, 1).reshape(len(hb), alto * ancho, 4)
        pred = clima_h + anom * p["esc_error"]
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        salidas.append(pred.astype(np.float32))
    return np.concatenate(salidas, axis=0)


def predecir_u3_numpy(grilla, estado, x, horas, lote=24):
    p = _cargar_rama_f32(estado, "v13_u3_")
    clima_gfs = p["clima_gfs"] if "clima_gfs" in p else estado["ancla_clima_gfs"]
    clima_des = (estado["ancla_clima"] + estado["v13_clima_des_delta"].astype(np.float32)
                 if "v13_clima_des_delta" in estado else p["clima_des"])
    base_ch = int(p["base_ch"])
    g_b = 6 if base_ch % 6 == 0 else 8
    terreno = describir_relieve(grilla)
    alto, ancho = grilla.forma
    salidas = []
    for inicio in range(0, len(horas), lote):
        xb = x[inicio:inicio + lote]
        hb = horas[inicio:inicio + lote]
        gfs_t = interpolar_paso(grilla, xb[:, 2])
        base_anclada = clima_des[hb] + (gfs_t - clima_gfs[hb])
        xf = construir_entradas_downscaler(grilla, terreno, xb, hb, base_anclada)
        xf_n = np.clip((xf - p["media"]) / p["desv"], -6.0, 6.0).astype(np.float32)
        xg = xb.transpose(0, 1, 4, 2, 3).reshape(len(hb), 12, 17, 13)
        xg_n = np.clip((xg - p["gm"]) / p["gs"], -6.0, 6.0).astype(np.float32)

        s = _silu_np(_group_norm_np(_conv2d_np(xg_n, p["sinoptico_0_weight"], p["sinoptico_0_bias"], padding=1),
                                    p["sinoptico_1_weight"], p["sinoptico_1_bias"], g_b))
        s = _silu_np(_group_norm_np(_conv2d_np(s, p["sinoptico_3_weight"], p["sinoptico_3_bias"], padding=2, dilation=2),
                                    p["sinoptico_4_weight"], p["sinoptico_4_bias"], g_b))
        s = _silu_np(_group_norm_np(_conv2d_np(s, p["sinoptico_6_weight"], p["sinoptico_6_bias"], padding=1),
                                    p["sinoptico_7_weight"], p["sinoptico_7_bias"], g_b))

        f1 = _bloque_u3_np(xf_n, p, "e1", base_ch) + _conv2d_np(xf_n, p["s1_weight"], p["s1_bias"])
        p1 = _avg_pool2d_np(f1)
        f2 = _bloque_u3_np(p1, p, "e2", base_ch * 2) + _conv2d_np(p1, p["s2_weight"], p["s2_bias"])
        p2 = _avg_pool2d_np(f2)
        c_in = np.concatenate((p2, _bilinear_np(s, p2.shape[2], p2.shape[3])), axis=1)
        b = _bloque_u3_np(c_in, p, "cuello", base_ch * 3) + _conv2d_np(c_in, p["sc_weight"], p["sc_bias"])
        u2_in = np.concatenate((_bilinear_np(b, f2.shape[2], f2.shape[3]), f2), axis=1)
        u2 = _bloque_u3_np(u2_in, p, "d2", base_ch * 2) + _conv2d_np(u2_in, p["sd2_weight"], p["sd2_bias"])
        u1_in = np.concatenate((_bilinear_np(u2, f1.shape[2], f1.shape[3]), f1), axis=1)
        u1 = _bloque_u3_np(u1_in, p, "d1", base_ch) + _conv2d_np(u1_in, p["sd1_weight"], p["sd1_bias"])
        anom = _conv2d_np(u1, p["salida_weight"], p["salida_bias"])
        anom = anom.transpose(0, 2, 3, 1).reshape(len(hb), alto * ancho, 4)
        pred = base_anclada + anom * p["esc_error"]
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        salidas.append(pred.astype(np.float32))
    return np.concatenate(salidas, axis=0)


def predecir_u4_numpy(grilla, estado, x, horas, lote=24):
    p = _cargar_rama_f32(estado, "v13_u4_")
    clima_gfs = p["clima_gfs"] if "clima_gfs" in p else estado["ancla_clima_gfs"]
    clima_des = (estado["ancla_clima"] + estado["v13_clima_des_delta"].astype(np.float32)
                 if "v13_clima_des_delta" in estado else p["clima_des"])
    base_ch = int(p["base_ch"])
    g_b = 8 if base_ch % 8 == 0 else 6
    terreno = describir_relieve(grilla)
    alto, ancho = grilla.forma
    micro_base = p["microclima"]
    salidas = []
    for inicio in range(0, len(horas), lote):
        xb = x[inicio:inicio + lote]
        hb = horas[inicio:inicio + lote]
        gfs_t = interpolar_paso(grilla, xb[:, 2])
        base_anclada = clima_des[hb] + (gfs_t - clima_gfs[hb])
        xf = construir_entradas_downscaler(grilla, terreno, xb, hb, base_anclada)
        xf_n = np.clip((xf - p["media"]) / p["desv"], -6.0, 6.0).astype(np.float32)
        xg = rasgos_sinopticos_18(xb)
        xg_n = np.clip((xg - p["gm"]) / p["gs"], -6.0, 6.0).astype(np.float32)

        micro = np.broadcast_to(micro_base, (len(hb), micro_base.shape[1], alto, ancho))
        f1 = _bloque_se_np(np.concatenate((xf_n, micro), axis=1), p, "e1", base_ch)
        p1 = _avg_pool2d_np(f1)
        f2 = _bloque_se_np(p1, p, "e2", base_ch * 2)
        p2 = _avg_pool2d_np(f2)

        s = _silu_np(_group_norm_np(_conv2d_np(xg_n, p["sinoptico_0_weight"], p["sinoptico_0_bias"], padding=1),
                                    p["sinoptico_1_weight"], p["sinoptico_1_bias"], g_b))
        s = _silu_np(_group_norm_np(_conv2d_np(s, p["sinoptico_3_weight"], p["sinoptico_3_bias"], padding=2, dilation=2),
                                    p["sinoptico_4_weight"], p["sinoptico_4_bias"], g_b))
        s = _silu_np(_group_norm_np(_conv2d_np(s, p["sinoptico_6_weight"], p["sinoptico_6_bias"], padding=1),
                                    p["sinoptico_7_weight"], p["sinoptico_7_bias"], g_b))

        b = _bloque_se_np(np.concatenate((p2, _bilinear_np(s, p2.shape[2], p2.shape[3])), axis=1), p, "cuello", base_ch * 3)
        u2 = _bloque_se_np(np.concatenate((_bilinear_np(b, f2.shape[2], f2.shape[3]), f2), axis=1), p, "d2", base_ch * 2)
        u1 = _bloque_se_np(np.concatenate((_bilinear_np(u2, f1.shape[2], f1.shape[3]), f1), axis=1), p, "d1", base_ch)
        anom = _conv2d_np(u1, p["salida_weight"], p["salida_bias"])
        anom = anom.transpose(0, 2, 3, 1).reshape(len(hb), alto * ancho, 4)
        pred = base_anclada + anom * p["esc_error"]
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        salidas.append(pred.astype(np.float32))
    return np.concatenate(salidas, axis=0)


def compactar_v13_float16(estado_v13):
    """Convierte tensores 2D+ y deltas de climatología v13_* a float16 (mantiene v11 intacto)."""
    compacto = {}
    for k, v in estado_v13.items():
        if not k.startswith("v13_"):
            compacto[k] = v
            continue
        if k in ("v13_u3_clima_gfs", "v13_u4_clima_gfs", "v13_u4_clima_des"):
            continue
        if k == "v13_u2_clima":
            compacto["v13_u2_clima_delta"] = (v - estado_v13["reg_clima"]).astype(np.float16)
        elif k == "v13_u3_clima_des":
            compacto["v13_clima_des_delta"] = (v - estado_v13["ancla_clima"]).astype(np.float16)
        elif v.dtype == np.float32 and v.ndim >= 2:
            compacto[k] = v.astype(np.float16)
        else:
            compacto[k] = v
    return compacto


def exportar_estado_modelo(prefijo, modelo, meta):
    estado = {f"{prefijo}_{k}": (np.int32(v) if isinstance(v, (int, np.integer)) else np.asarray(v, dtype=np.float32))
              for k, v in meta.items()}
    for nombre, tensor in modelo.state_dict().items():
        if nombre.startswith("regimen."):
            continue
        estado[f"{prefijo}_{nombre.replace('.', '_')}"] = tensor.detach().cpu().numpy().astype(np.float32).copy()
    return estado


# --- Entrenamientos oficiales sobre las 2 935 horas de train.npz ---

def entrenar_u2_oficial(grilla, terreno, x_all, h_all, y_all, t_all, dispositivo, *, semilla=SEMILLA_U2):
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < FIN_OFICIAL)
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(FIN_OFICIAL)) / np.timedelta64(24, "h")).astype(np.float32)
    foco = ent[dias >= -46.0]
    clima = np.stack([y_all[foco[h_all[foco] == k]].mean(0) if (h_all[foco] == k).any()
                      else y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)]).astype(np.float32)
    clima_base = np.stack([y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])

    err_foco = y_all[foco] - clima[h_all[foco]]
    esc_error = np.sqrt(np.mean(err_foco ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    ref_clima = np.sqrt(np.mean((y_all[ent] - clima_base[h_all[ent]]) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    peso_ch = ((esc_error / ref_clima) ** 2).astype(np.float32)
    peso_ch /= peso_ch.mean()

    x_tr = construir_entradas_downscaler(grilla, terreno, x_all[ent], h_all[ent], clima[h_all[ent]])
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)

    alto, ancho = grilla.forma
    obj_tr = ((y_all[ent] - clima[h_all[ent]]) / esc_error).reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    y_map = y_all[ent].reshape(len(ent), alto, ancho, 4)
    reg_tr = np.stack((
        (y_map[..., 0] < 30.0).astype(np.float32),
        (y_map[..., 0] >= 90.0).astype(np.float32),
        (np.hypot(y_map[..., 2], y_map[..., 3]) >= 8.0).astype(np.float32),
    ), axis=1)
    w_tiempo = np.exp(dias / 38.0).clip(0.20, 1.0).astype(np.float32)
    w_tiempo /= w_tiempo.mean()

    epocas, lote, lr, wd = 36, 24, 1.5e-3, 2e-2
    modelo = UNetCordillera(x_tr.shape[1], base=32, dropout=0.08).to(dispositivo)
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = max(1, (len(x_tr_n) + lote - 1) // lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epocas, steps_per_epoch=pasos)

    w_ch_t = torch.from_numpy(peso_ch).view(1, 4, 1, 1).to(dispositivo)
    t_x = torch.from_numpy(x_tr_n).to(dispositivo)
    t_obj = torch.from_numpy(obj_tr).to(dispositivo)
    t_reg = torch.from_numpy(reg_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    print(f"[1/3] Entrenando U2_unet32_extremos ({len(ent)} h, {n_params:,} params)...", flush=True)
    t0 = perf_counter()
    modelo.train()
    for ep in range(1, epocas + 1):
        orden = rng.permutation(len(x_tr_n))
        acc, nl = 0.0, 0
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, yb, rb, wb = t_x[idx], t_obj[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            pred, logits = modelo(xb)
            err2 = (pred - yb).square() * w_ch_t
            ext_rh = 1.0 + 0.25 * torch.clamp(rb[:, 0:1] + rb[:, 1:2], 0.0, 1.0)
            ext_uv = 1.0 + 0.25 * rb[:, 2:3]
            w_ext = torch.cat((ext_rh, torch.ones_like(ext_rh), ext_uv, ext_uv), dim=1)
            loss = (err2 * w_ext * wb).mean() + 0.05 * (F.binary_cross_entropy_with_logits(logits, rb, reduction="none") * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
            acc += float(loss.detach())
            nl += 1
        if ep % 12 == 0 or ep == epocas:
            print(f"  U2 época {ep:02d}/{epocas} | pérdida {acc / nl:.5f} | {perf_counter() - t0:.1f}s", flush=True)
    meta = dict(peso=PESO_U2, clima=clima, esc_error=esc_error, media=media, desv=desv)
    sincronizar_dispositivo(dispositivo)
    return modelo.eval(), exportar_estado_modelo("v13_u2", modelo, meta), round(perf_counter() - t0, 2)


def entrenar_u3_oficial(grilla, terreno, x_all, h_all, y_all, t_all, dispositivo, *, semilla=SEMILLA_U3):
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < FIN_OFICIAL)
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(FIN_OFICIAL)) / np.timedelta64(24, "h")).astype(np.float32)
    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)]).astype(np.float32)
    anom_gfs = gfs_ent - clima_gfs[h_all[ent]]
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

    base_anclada = (clima_des[h_all[ent]] + anom_gfs).astype(np.float32)
    x_tr = construir_entradas_downscaler(grilla, terreno, x_all[ent], h_all[ent], base_anclada)
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)

    g_raw = x_all[ent].transpose(0, 1, 4, 2, 3).reshape(len(ent), 12, 17, 13)
    gm = g_raw.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    gs = g_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    g_tr_n = np.clip((g_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

    alto, ancho = grilla.forma
    obj_tr = ((desajuste - clima_des[h_all[ent]]) / esc_error).reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    y_map = y_all[ent].reshape(len(ent), alto, ancho, 4)
    reg_tr = np.stack((
        (y_map[..., 0] < 30.0).astype(np.float32),
        (y_map[..., 0] >= 90.0).astype(np.float32),
        (np.hypot(y_map[..., 2], y_map[..., 3]) >= 8.0).astype(np.float32),
    ), axis=1)
    w_tiempo = np.exp(dias / 38.0).clip(0.20, 1.0).astype(np.float32)
    w_tiempo /= w_tiempo.mean()

    epocas, lote, lr, wd = 32, 32, 1.5e-3, 2.5e-2
    modelo = UNetSinoptico(x_tr.shape[1], base=24, dropout=0.08).to(dispositivo)
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = max(1, (len(x_tr_n) + lote - 1) // lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epocas, steps_per_epoch=pasos)

    w_ch_t = torch.from_numpy(peso_ch).view(1, 4, 1, 1).to(dispositivo)
    t_x = torch.from_numpy(x_tr_n).to(dispositivo)
    t_g = torch.from_numpy(g_tr_n).to(dispositivo)
    t_obj = torch.from_numpy(obj_tr).to(dispositivo)
    t_reg = torch.from_numpy(reg_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    print(f"[2/3] Entrenando U3_unet24_anclado ({len(ent)} h, {n_params:,} params)...", flush=True)
    t0 = perf_counter()
    modelo.train()
    for ep in range(1, epocas + 1):
        orden = rng.permutation(len(x_tr_n))
        acc, nl = 0.0, 0
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, gb, yb, rb, wb = t_x[idx], t_g[idx], t_obj[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            pred, logits = modelo(xb, gb)
            err2 = (pred - yb).square() * w_ch_t
            ext_rh = 1.0 + 0.25 * torch.clamp(rb[:, 0:1] + rb[:, 1:2], 0.0, 1.0)
            ext_uv = 1.0 + 0.25 * rb[:, 2:3]
            w_ext = torch.cat((ext_rh, torch.ones_like(ext_rh), ext_uv, ext_uv), dim=1)
            loss = (err2 * w_ext * wb).mean() + 0.05 * (F.binary_cross_entropy_with_logits(logits, rb, reduction="none") * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
            acc += float(loss.detach())
            nl += 1
        if ep % 8 == 0 or ep == epocas:
            print(f"  U3 época {ep:02d}/{epocas} | pérdida {acc / nl:.5f} | {perf_counter() - t0:.1f}s", flush=True)
    meta = dict(base_ch=24, peso=PESO_U3, clima_gfs=clima_gfs, clima_des=clima_des,
                esc_error=esc_error, media=media, desv=desv, gm=gm, gs=gs)
    sincronizar_dispositivo(dispositivo)
    return modelo.eval(), exportar_estado_modelo("v13_u3", modelo, meta), round(perf_counter() - t0, 2)


def entrenar_u4_oficial(grilla, terreno, x_all, h_all, y_all, t_all, dispositivo, *, semilla=SEMILLA_U4):
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < FIN_OFICIAL)
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(FIN_OFICIAL)) / np.timedelta64(24, "h")).astype(np.float32)
    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)]).astype(np.float32)
    anom_gfs = gfs_ent - clima_gfs[h_all[ent]]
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

    base_anclada = (clima_des[h_all[ent]] + anom_gfs).astype(np.float32)
    x_tr = construir_entradas_downscaler(grilla, terreno, x_all[ent], h_all[ent], base_anclada)
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)

    g_raw = rasgos_sinopticos_18(x_all[ent])
    gm = g_raw.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    gs = g_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4).astype(np.float32)
    g_tr_n = np.clip((g_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

    alto, ancho = grilla.forma
    y_tr_2d = y_all[ent].reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    base_tr_2d = base_anclada.reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    reg_tr = np.stack((
        (y_tr_2d[:, 0] < 30.0).astype(np.float32),
        (y_tr_2d[:, 0] >= 90.0).astype(np.float32),
        (np.hypot(y_tr_2d[:, 2], y_tr_2d[:, 3]) >= 8.0).astype(np.float32),
    ), axis=1)
    w_tiempo = np.exp(dias / 38.0).clip(0.20, 1.0).astype(np.float32)
    w_tiempo /= w_tiempo.mean()

    epocas, lote, lr, wd, ema_decay = 36, 32, 1.4e-3, 2.5e-2, 0.992
    modelo = UNetV13SatViento(x_tr.shape[1], forma=grilla.forma, base=32, dim_micro=8, dropout=0.08).to(dispositivo)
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
    t_y = torch.from_numpy(y_tr_2d).to(dispositivo)
    t_base = torch.from_numpy(base_tr_2d).to(dispositivo)
    t_reg = torch.from_numpy(reg_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    print(f"[3/3] Entrenando U4_sat_viento + EMA ({len(ent)} h, {n_params:,} params)...", flush=True)
    t0 = perf_counter()
    modelo.train()
    paso_global = 0
    for ep in range(1, epocas + 1):
        orden = rng.permutation(len(x_tr_n))
        acc, nl = 0.0, 0
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, gb, yb, bb, rb, wb = t_x[idx], t_g[idx], t_y[idx], t_base[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            anom, logits = modelo(xb, gb)
            pred_cruda = bb + anom * esc_t
            pred_fis = torch.cat((soft_clamp_rh(pred_cruda[:, 0:1]), pred_cruda[:, 1:]), dim=1)

            err2 = ((pred_fis - yb) / esc_t).square() * w_ch_t
            ext_rh = 1.0 + 0.35 * rb[:, 0:1] + 0.60 * rb[:, 1:2]
            ext_uv = 1.0 + 0.50 * rb[:, 2:3]
            w_ext = torch.cat((ext_rh, torch.ones_like(ext_rh), ext_uv, ext_uv), dim=1)
            loss_reg = (err2 * w_ext * wb).mean()

            rap_p = torch.sqrt(pred_fis[:, 2:3].square() + pred_fis[:, 3:4].square() + 1e-4)
            rap_y = torch.sqrt(yb[:, 2:3].square() + yb[:, 3:4].square() + 1e-4)
            loss_rap = (((rap_p - rap_y) / esc_rap).square() * ext_uv * wb).mean() * w_rap_norm
            loss_bce = (F.binary_cross_entropy_with_logits(logits, rb, reduction="none") * wb).mean()
            loss = loss_reg + 0.15 * loss_rap + 0.05 * loss_bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()

            paso_global += 1
            d_ema = min(ema_decay, (1.0 + paso_global) / (10.0 + paso_global))
            with torch.no_grad():
                for p_ema, p_cur in zip(modelo_ema.parameters(), modelo.parameters()):
                    p_ema.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)
            acc += float(loss.detach())
            nl += 1
        if ep % 12 == 0 or ep == epocas:
            print(f"  U4 época {ep:02d}/{epocas} | pérdida {acc / nl:.5f} | {perf_counter() - t0:.1f}s", flush=True)
    meta = dict(base_ch=32, peso=PESO_U4, clima_gfs=clima_gfs, clima_des=clima_des,
                esc_error=esc_error, media=media, desv=desv, gm=gm, gs=gs)
    sincronizar_dispositivo(dispositivo)
    return modelo_ema.eval(), exportar_estado_modelo("v13_u4", modelo_ema, meta), round(perf_counter() - t0, 2)


def predecir_torch_paridad(grilla, terreno, modelos, estado_v13, x_test, h_test, dispositivo):
    alto, ancho = grilla.forma
    out = {}
    # U2
    clima_h = estado_v13["v13_u2_clima"][h_test]
    xv = construir_entradas_downscaler(grilla, terreno, x_test, h_test, clima_h)
    xv_n = np.clip((xv - estado_v13["v13_u2_media"]) / estado_v13["v13_u2_desv"], -6.0, 6.0).astype(np.float32)
    ps = []
    with torch.no_grad():
        for i in range(0, len(h_test), 48):
            p, _ = modelos["u2"](torch.from_numpy(xv_n[i:i + 48]).to(dispositivo))
            ps.append(p.cpu().numpy())
    p2 = clima_h + np.concatenate(ps, 0).transpose(0, 2, 3, 1).reshape(len(h_test), alto * ancho, 4) * estado_v13["v13_u2_esc_error"]
    p2[..., 0] = np.clip(p2[..., 0], 0.0, 100.0)
    out["u2"] = p2.astype(np.float32)

    # U3 y U4
    gfs_t = interpolar_paso(grilla, x_test[:, 2])
    for nombre, sin_fn in (
        ("u3", lambda a: a.transpose(0, 1, 4, 2, 3).reshape(len(a), 12, 17, 13)),
        ("u4", rasgos_sinopticos_18),
    ):
        pref = f"v13_{nombre}_"
        base_a = estado_v13[pref + "clima_des"][h_test] + (gfs_t - estado_v13[pref + "clima_gfs"][h_test])
        xv = construir_entradas_downscaler(grilla, terreno, x_test, h_test, base_a)
        xv_n = np.clip((xv - estado_v13[pref + "media"]) / estado_v13[pref + "desv"], -6.0, 6.0).astype(np.float32)
        gv = sin_fn(x_test)
        gv_n = np.clip((gv - estado_v13[pref + "gm"]) / estado_v13[pref + "gs"], -6.0, 6.0).astype(np.float32)
        ps = []
        with torch.no_grad():
            for i in range(0, len(h_test), 48):
                p, _ = modelos[nombre](
                    torch.from_numpy(xv_n[i:i + 48]).to(dispositivo),
                    torch.from_numpy(gv_n[i:i + 48]).to(dispositivo),
                )
                ps.append(p.cpu().numpy())
        pk = base_a + np.concatenate(ps, 0).transpose(0, 2, 3, 1).reshape(len(h_test), alto * ancho, 4) * estado_v13[pref + "esc_error"]
        pk[..., 0] = np.clip(pk[..., 0], 0.0, 100.0)
        out[nombre] = pk.astype(np.float32)
    return out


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
    return {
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


def ejecutar(datos, base_v11, destino):
    if destino.resolve() == (ROOT / "models").resolve():
        raise ValueError("No se permite escribir en models/.")
    dispositivo = dispositivo_entrenamiento()
    print(f"Dispositivo PyTorch activo: {dispositivo}", flush=True)

    g, _, _, t, _, x, h, y = cargar(datos)
    terreno = describir_relieve(g)
    if max(t) >= FIN_OFICIAL:
        raise ValueError("El entrenamiento oficial rebasa FIN_OFICIAL.")

    sha_v11 = hashlib.sha256(base_v11.read_bytes()).hexdigest()
    with np.load(base_v11, allow_pickle=False) as f:
        estado_v11 = dict(f)
    if len(estado_v11["reg_referencias"]) != len(t) or "v11_regla_v" not in estado_v11 or "v11_sesgo_t" not in estado_v11:
        raise ValueError("La base debe ser models/cordillera_v11.npz entrenada con las 2 935 horas oficiales.")
    print(f"Base leída (solo lectura): {base_v11.name} | SHA-256 {sha_v11}", flush=True)

    m_u2, est_u2, t_u2 = entrenar_u2_oficial(g, terreno, x, h, y, t, dispositivo)
    m_u3, est_u3, t_u3 = entrenar_u3_oficial(g, terreno, x, h, y, t, dispositivo)
    m_u4, est_u4, t_u4 = entrenar_u4_oficial(g, terreno, x, h, y, t, dispositivo)

    estado_v13 = estado_v11 | est_u2 | est_u3 | est_u4
    estado_v13_compacto = compactar_v13_float16(estado_v13)
    destino.mkdir(parents=True, exist_ok=True)
    ruta_pesos = destino / "cordillera_v13.npz"
    np.savez_compressed(ruta_pesos, **estado_v13_compacto)
    print(f"Checkpoint float16 guardado en {ruta_pesos} ({ruta_pesos.stat().st_size:,} bytes)", flush=True)

    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos_test = f["times"]
        if min(tiempos_test) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        x_test = ventanas(f["X"], tiempos_test)
    h_test = horas_utc(tiempos_test)

    print(f"Infiriendo {len(tiempos_test)} mapas oficiales de test.npz en NumPy puro...", flush=True)
    t_inf0 = perf_counter()
    pred_v11 = ModeloHibrido(g, estado_v11, "numpy").predecir(x_test, tiempos_test)
    with np.load(ruta_pesos, allow_pickle=False) as f_v13:
        cargado = dict(f_v13)
    p2_np = predecir_u2_numpy(g, cargado, x_test, h_test)
    p3_np = predecir_u3_numpy(g, cargado, x_test, h_test)
    p4_np = predecir_u4_numpy(g, cargado, x_test, h_test)
    tiempo_inf_np = perf_counter() - t_inf0

    th = predecir_torch_paridad(g, terreno, {"u2": m_u2, "u3": m_u3, "u4": m_u4}, estado_v13, x_test, h_test, dispositivo)
    paridad = {
        "u2": round(float(np.max(np.abs(p2_np - th["u2"]))), 7),
        "u3": round(float(np.max(np.abs(p3_np - th["u3"]))), 7),
        "u4": round(float(np.max(np.abs(p4_np - th["u4"]))), 7),
    }
    print(f"Paridad NumPy vs PyTorch {dispositivo} (792 mapas): {paridad}", flush=True)
    for k, d_max in paridad.items():
        assert d_max < 0.6, f"Diferencia excesiva en {k}: {d_max}"

    pred_v13 = (
        pred_v11
        + cargado["v13_u2_peso"] * (p2_np - pred_v11)
        + cargado["v13_u3_peso"] * (p3_np - pred_v11)
        + cargado["v13_u4_peso"] * (p4_np - pred_v11)
    )
    pred_v13[..., 0] = np.clip(pred_v13[..., 0], 0.0, 100.0)

    ruta_csv = destino / "submission_v13.csv"
    exportar_csv(datos, ruta_csv, pred_v13, tiempos_test, g.forma)
    chequeo_csv = verificar_csv(datos, ruta_csv)

    diff = np.abs(pred_v13 - pred_v11)
    rap_v11 = np.hypot(pred_v11[..., 2], pred_v11[..., 3])
    rap_v13 = np.hypot(pred_v13[..., 2], pred_v13[..., 3])
    cambios = {
        "mae_vs_v11": {v: round(float(diff[..., i].mean()), 5) for i, v in enumerate(VARIABLES)},
        "max_diff_vs_v11": {v: round(float(diff[..., i].max()), 5) for i, v in enumerate(VARIABLES)},
        "celdas_RH_menor_30": {"v11": int((pred_v11[..., 0] < 30).sum()), "v13": int((pred_v13[..., 0] < 30).sum())},
        "celdas_RH_mayor_igual_90": {"v11": int((pred_v11[..., 0] >= 90).sum()), "v13": int((pred_v13[..., 0] >= 90).sum())},
        "celdas_viento_mayor_igual_8": {"v11": int((rap_v11 >= 8).sum()), "v13": int((rap_v13 >= 8).sum())},
    }

    sha_pesos = hashlib.sha256(ruta_pesos.read_bytes()).hexdigest()
    sha_csv = hashlib.sha256(ruta_csv.read_bytes()).hexdigest()
    sha_v11_post = hashlib.sha256(base_v11.read_bytes()).hexdigest()
    assert sha_v11 == sha_v11_post, "La base v11 cambió inesperadamente."

    verificacion = {
        "dispositivo_entrenamiento": str(dispositivo),
        "horas_entrenamiento": int(len(t)),
        "horas_test": int(len(tiempos_test)),
        "pesos_ensamble": {"u2": PESO_U2.tolist(), "u3": PESO_U3.tolist(), "u4": PESO_U4.tolist()},
        "semillas": {"u2": SEMILLA_U2, "u3": SEMILLA_U3, "u4": SEMILLA_U4},
        "tiempos_entrenamiento_s": {"u2": t_u2, "u3": t_u3, "u4": t_u4, "total": round(t_u2 + t_u3 + t_u4, 2)},
        "tiempo_inferencia_792_mapas_numpy_s": round(tiempo_inf_np, 2),
        "paridad_numpy_vs_torch_max_diff": paridad,
        "base_v11_sha256": sha_v11,
        "cordillera_v13_npz": {"bytes": int(ruta_pesos.stat().st_size), "sha256": sha_pesos},
        "submission_v13_csv": {"bytes": int(ruta_csv.stat().st_size), "sha256": sha_csv},
        "verificacion_csv": chequeo_csv,
        "comparacion_test_vs_v11": cambios,
    }
    ruta_meta = destino / "verificacion_v13.json"
    ruta_meta.write_text(json.dumps(verificacion, indent=2), encoding="utf-8")

    print("\n=== Artefactos verificados de Cordillera v13 ===", flush=True)
    print(f"  {ruta_pesos.name} | {ruta_pesos.stat().st_size:,} bytes | SHA-256 {sha_pesos}", flush=True)
    print(f"  {ruta_csv.name}   | {ruta_csv.stat().st_size:,} bytes | SHA-256 {sha_csv}", flush=True)
    print(f"  CSV OK: {chequeo_csv['filas']} filas, {chequeo_csv['nans']} NaNs, {chequeo_csv['infinitos']} infinitos, IDs exactos={chequeo_csv['ids_exactos']}", flush=True)
    print(f"  Verificación completa guardada en {ruta_meta}", flush=True)


def reempaquetar_float16(datos, base_v11, destino):
    """Convierte un cordillera_v13.npz ya entrenado a float16 compacto y verifica paridad y CSV."""
    if destino.resolve() == (ROOT / "models").resolve():
        raise ValueError("No se permite escribir en models/.")
    ruta_pesos = destino / "cordillera_v13.npz"
    if not ruta_pesos.exists():
        raise FileNotFoundError(f"No existe {ruta_pesos}")

    g, _, _, t, _, _, _, _ = cargar(datos)
    sha_v11 = hashlib.sha256(base_v11.read_bytes()).hexdigest()
    with np.load(ruta_pesos, allow_pickle=False) as f:
        estado_f32 = dict(f)
    estado_f16 = compactar_v13_float16(estado_f32)
    np.savez_compressed(ruta_pesos, **estado_f16)
    tam = ruta_pesos.stat().st_size
    print(f"Checkpoint float16 reempaquetado: {tam:,} bytes ({tam / (1024 * 1024):.2f} MiB)", flush=True)
    assert tam < 100 * 1024 * 1024, f"El checkpoint excede 100 MiB: {tam}"

    with np.load(datos / "test.npz", allow_pickle=False) as f:
        tiempos_test = f["times"]
        if min(tiempos_test) <= max(t):
            raise ValueError("Se solapan entrenamiento y prueba.")
        x_test = ventanas(f["X"], tiempos_test)
    h_test = horas_utc(tiempos_test)

    with np.load(base_v11, allow_pickle=False) as f:
        estado_v11 = dict(f)
    with np.load(ruta_pesos, allow_pickle=False) as f:
        cargado = dict(f)

    t0 = perf_counter()
    pred_v11 = ModeloHibrido(g, estado_v11, "numpy").predecir(x_test, tiempos_test)
    p2_f16 = predecir_u2_numpy(g, cargado, x_test, h_test)
    p3_f16 = predecir_u3_numpy(g, cargado, x_test, h_test)
    p4_f16 = predecir_u4_numpy(g, cargado, x_test, h_test)
    tiempo_inf = perf_counter() - t0

    p2_f32 = predecir_u2_numpy(g, estado_f32, x_test, h_test)
    p3_f32 = predecir_u3_numpy(g, estado_f32, x_test, h_test)
    p4_f32 = predecir_u4_numpy(g, estado_f32, x_test, h_test)

    pred_f16 = (
        pred_v11
        + cargado["v13_u2_peso"] * (p2_f16 - pred_v11)
        + cargado["v13_u3_peso"] * (p3_f16 - pred_v11)
        + cargado["v13_u4_peso"] * (p4_f16 - pred_v11)
    )
    pred_f16[..., 0] = np.clip(pred_f16[..., 0], 0.0, 100.0)

    pred_f32 = (
        pred_v11
        + estado_f32["v13_u2_peso"] * (p2_f32 - pred_v11)
        + estado_f32["v13_u3_peso"] * (p3_f32 - pred_v11)
        + estado_f32["v13_u4_peso"] * (p4_f32 - pred_v11)
    )
    pred_f32[..., 0] = np.clip(pred_f32[..., 0], 0.0, 100.0)

    paridad_f16 = {
        "u2_max": round(float(np.max(np.abs(p2_f16 - p2_f32))), 6),
        "u3_max": round(float(np.max(np.abs(p3_f16 - p3_f32))), 6),
        "u4_max": round(float(np.max(np.abs(p4_f16 - p4_f32))), 6),
        "v13_max_por_canal": {v: round(float(np.max(np.abs(pred_f16[..., i] - pred_f32[..., i]))), 6) for i, v in enumerate(VARIABLES)},
        "v13_mae_por_canal": {v: round(float(np.mean(np.abs(pred_f16[..., i] - pred_f32[..., i]))), 7) for i, v in enumerate(VARIABLES)},
    }
    print(f"Paridad float16 vs float32 (792 mapas): {paridad_f16}", flush=True)

    ruta_csv = destino / "submission_v13.csv"
    exportar_csv(datos, ruta_csv, pred_f16, tiempos_test, g.forma)
    chequeo_csv = verificar_csv(datos, ruta_csv)

    sha_pesos = hashlib.sha256(ruta_pesos.read_bytes()).hexdigest()
    sha_csv = hashlib.sha256(ruta_csv.read_bytes()).hexdigest()
    assert sha_v11 == hashlib.sha256(base_v11.read_bytes()).hexdigest()

    ruta_meta = destino / "verificacion_v13.json"
    meta = json.loads(ruta_meta.read_text(encoding="utf-8")) if ruta_meta.exists() else {}
    meta.update({
        "formato_v13": "float16_pesos_y_deltas_clima",
        "tiempo_inferencia_792_mapas_numpy_s": round(tiempo_inf, 2),
        "paridad_float16_vs_float32": paridad_f16,
        "cordillera_v13_npz": {"bytes": int(tam), "mib": round(tam / (1024 * 1024), 2), "sha256": sha_pesos},
        "submission_v13_csv": {"bytes": int(ruta_csv.stat().st_size), "sha256": sha_csv},
        "verificacion_csv": chequeo_csv,
    })
    ruta_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  {ruta_pesos.name} | {tam:,} bytes ({tam / (1024 * 1024):.2f} MiB) | SHA-256 {sha_pesos}", flush=True)
    print(f"  {ruta_csv.name}   | {ruta_csv.stat().st_size:,} bytes | SHA-256 {sha_csv}", flush=True)
    print(f"  CSV OK: {chequeo_csv['filas']} filas, {chequeo_csv['nans']} NaNs, {chequeo_csv['infinitos']} infinitos", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datos", type=Path, default=ROOT / "data")
    p.add_argument("--base", type=Path, default=ROOT / "models" / "cordillera_v11.npz")
    p.add_argument("--destino", type=Path, default=ROOT / "salidas" / "candidato_v13")
    p.add_argument("--reempaquetar-float16", action="store_true",
                   help="convierte un cordillera_v13.npz existente a float16 compacto y verifica paridad y CSV")
    args = p.parse_args()
    if args.reempaquetar_float16:
        reempaquetar_float16(args.datos, args.base, args.destino)
    else:
        ejecutar(args.datos, args.base, args.destino)
