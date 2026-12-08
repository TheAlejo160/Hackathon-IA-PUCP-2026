"""Experimento causal hacia Cordillera v13 enfocado en RH >= 90 %, RH < 30 % y vientos >= 8 m/s.

Compara cada variante frente a v11 y frente a v12 (v11 + 0.20 * (U3 - v11)) en los
10 tramos de desarrollo y en el corte adicional del 23 de junio (12 tramos).
Reutiliza en solo lectura el caché CUDA de v12 y guarda los artefactos nuevos en
salidas/experimentos_v13_cuda/ sin modificar v11, v12 ni models/.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from app.calibracion import describir_relieve
from app.modelo import ROOT
from app.modelo_hibrido import atributos_expertos, corregir_viento_v
from train.afinar_viento import CORTE_ADICIONAL, calibrar as calibrar_v11, resumir as resumir_v11
from train.calibrar_residuos import CORTES, cargar, fecha
from train.cnn_regional import dispositivo_entrenamiento, preparar_entrenamiento
from train.estructuras_aprendizaje import HistorialEnlazado
from train.mejorar import metricas
from train.probar_moe import VENTANAS, obtener_mapas
from train.sectorizar import FIN_OFICIAL

PESO_V12 = np.float32(0.20)


def interpolar_paso(grilla, x_paso):
    plano = x_paso.reshape(len(x_paso), -1, 4)
    return sum(plano[:, idx] * peso[:, None] for idx, peso in zip(grilla.vecinos, grilla.coeficientes))


def diagnosticar_extremos(pred, wrf):
    """Mide RMSE y sesgo firmado en RH < 30 %, RH >= 90 % y viento WRF >= 8 m/s."""
    rap_wrf = np.hypot(wrf[..., 2], wrf[..., 3])
    rap_pred = np.hypot(pred[..., 2], pred[..., 3])
    viento = rap_wrf >= 8.0
    grupos = (
        ("RH_seca", pred[..., 0] - wrf[..., 0], wrf[..., 0] < 30.0),
        ("RH_saturada", pred[..., 0] - wrf[..., 0], wrf[..., 0] >= 90.0),
        ("U_viento_intenso", pred[..., 2] - wrf[..., 2], viento),
        ("V_viento_intenso", pred[..., 3] - wrf[..., 3], viento),
        ("rapidez_viento_intenso", rap_pred - rap_wrf, viento),
    )
    salida = {}
    for nombre, err, mask in grupos:
        muestra = err[mask]
        if muestra.size:
            salida[nombre] = {
                "n": int(muestra.size),
                "sesgo": round(float(muestra.mean(dtype=np.float64)), 5),
                "rmse": round(float(np.sqrt(np.mean(muestra.astype(np.float64) ** 2))), 5),
            }
    return salida


def construir_entradas_downscaler(grilla, terreno, x, h, clima_hora):
    """Construye tensor 2D (N, C, 70, 35) directo desde GFS t-2,t-1,t + relieve + base."""
    n = len(h)
    alto, ancho = grilla.forma

    g0 = interpolar_paso(grilla, x[:, 0])
    g1 = interpolar_paso(grilla, x[:, 1])
    g2 = interpolar_paso(grilla, x[:, 2])

    centro = np.array([65.0, 280.0, 0.0, 0.0], dtype=np.float32)
    escala = np.array([25.0, 8.0, 4.0, 4.0], dtype=np.float32)
    g2_n = (g2 - centro) / escala
    d1 = (g2 - g1) / np.array([10.0, 3.0, 2.0, 2.0], dtype=np.float32)
    d2 = (g2 - g0) / np.array([15.0, 4.0, 3.0, 3.0], dtype=np.float32)
    cl_n = (clima_hora - centro) / escala
    dif_cl = (g2 - clima_hora) / escala

    g2_2d = g2.reshape(n, alto, ancho, 4)
    gy, gx = np.gradient(g2_2d, axis=(1, 2))
    grad_g = np.concatenate((gy, gx), axis=-1).reshape(n, -1, 8) / np.array(
        [4.0, 0.8, 1.0, 1.0, 4.0, 0.8, 1.0, 1.0], dtype=np.float32
    )

    tg_c = g2[..., 1] - np.float32(273.15)
    vapor_g = np.log(np.clip(g2[..., 0], 2.0, 100.0) / 100.0) + 17.67 * tg_c / (tg_c + 243.5)
    deficit_g = (1.0 - np.clip(g2[..., 0], 0.0, 100.0) / 100.0) * np.exp(np.clip(0.07 * tg_c, -4.0, 4.0))
    rap_g = np.hypot(g2[..., 2], g2[..., 3]) / 5.0
    dz_dy = terreno[None, :, 1]
    dz_dx = terreno[None, :, 2]
    ladera_g = (g2[..., 2] * dz_dx + g2[..., 3] * dz_dy) / 5.0
    trans_g = (-g2[..., 2] * dz_dy + g2[..., 3] * dz_dx) / 5.0
    fisica = np.stack((vapor_g / 3.0, deficit_g, rap_g, ladera_g, trans_g), axis=-1)

    g_raw = x[:, 2].reshape(n, -1, 4)
    ctx_m = (g_raw.mean(1) - centro) / escala
    ctx_s = g_raw.std(1) / escala
    ctx = np.broadcast_to(np.concatenate((ctx_m, ctx_s), axis=-1)[:, None, :], (n, alto * ancho, 8))

    ang = h.astype(np.float32) * np.float32(np.pi / 12.0)
    ciclo = np.stack((np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)), axis=-1)
    ciclo = np.broadcast_to(ciclo[:, None, :], (n, alto * ancho, 4))
    rel = np.broadcast_to(terreno[None, :, :], (n, alto * ancho, terreno.shape[1]))

    completo = np.concatenate((g2_n, d1, d2, cl_n, dif_cl, grad_g, fisica, ctx, ciclo, rel), axis=-1).astype(np.float32)
    return completo.reshape(n, alto, ancho, -1).transpose(0, 3, 1, 2).copy()


class BloqueUNet(nn.Module):
    def __init__(self, c_in, c_out, dropout=0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.SiLU(),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class UNetCordillera(nn.Module):
    def __init__(self, canales_entrada, base=32, dropout=0.08):
        super().__init__()
        self.e1 = BloqueUNet(canales_entrada, base, dropout=dropout * 0.5)
        self.e2 = BloqueUNet(base, base * 2, dropout=dropout)
        self.cuello = BloqueUNet(base * 2, base * 3, dropout=dropout)
        self.d2 = BloqueUNet(base * 3 + base * 2, base * 2, dropout=dropout)
        self.d1 = BloqueUNet(base * 2 + base, base, dropout=dropout * 0.5)
        self.salida = nn.Conv2d(base, 4, 1)
        self.regimen = nn.Conv2d(base, 3, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        b = self.cuello(F.avg_pool2d(s2, 2))
        u2 = F.interpolate(b, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat((u2, s2), dim=1))
        u1 = F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.d1(torch.cat((u1, s1), dim=1))
        return self.salida(u1), self.regimen(u1)


def entrenar_unet_completo(grilla, terreno, x_all, h_all, y_all, t_all, corte, idx_val,
                           *, base_ch=32, peso_extremos=0.25, peso_bce=0.05,
                           epocas=36, lr=1.5e-3, wd=2e-2, lote=24, semilla=1234, dispositivo=None):
    """Entrena U2 (UNet 70x35 sin anclaje GFS) estrictamente sobre t < corte."""
    if dispositivo is None:
        dispositivo = dispositivo_entrenamiento()
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < corte)
    assert max(t_all[ent]) < min(t_all[idx_val]), f"Fuga temporal en U2 para {corte}"
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(corte)) / np.timedelta64(24, "h")).astype(np.float32)

    rec = dias >= -46.0
    foco = ent[rec] if rec.sum() >= 240 else ent
    clima = np.stack([y_all[foco[h_all[foco] == k]].mean(0) if (h_all[foco] == k).any()
                      else y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])
    clima_base = np.stack([y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])

    err_foco = y_all[foco] - clima[h_all[foco]]
    esc_error = np.sqrt(np.mean(err_foco ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    ref_clima = np.sqrt(np.mean((y_all[ent] - clima_base[h_all[ent]]) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    peso_ch = ((esc_error / ref_clima) ** 2).astype(np.float32)
    peso_ch /= peso_ch.mean()

    x_tr = construir_entradas_downscaler(grilla, terreno, x_all[ent], h_all[ent], clima[h_all[ent]])
    x_va = construir_entradas_downscaler(grilla, terreno, x_all[idx_val], h_all[idx_val], clima[h_all[idx_val]])
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)
    x_va_n = np.clip((x_va - media) / desv, -6.0, 6.0).astype(np.float32)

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

    modelo = UNetCordillera(x_tr.shape[1], base=base_ch, dropout=0.08).to(dispositivo)
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = max(1, (len(x_tr_n) + lote - 1) // lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epocas, steps_per_epoch=pasos)

    w_ch_t = torch.from_numpy(peso_ch).view(1, 4, 1, 1).to(dispositivo)
    t_x = torch.from_numpy(x_tr_n).to(dispositivo)
    t_obj = torch.from_numpy(obj_tr).to(dispositivo)
    t_reg = torch.from_numpy(reg_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    t0 = perf_counter()
    modelo.train()
    for _ in range(epocas):
        orden = rng.permutation(len(x_tr_n))
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, yb, rb, wb = t_x[idx], t_obj[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            pred, logits = modelo(xb)
            err2 = (pred - yb).square() * w_ch_t
            ext_rh = 1.0 + peso_extremos * torch.clamp(rb[:, 0:1] + rb[:, 1:2], 0.0, 1.0)
            ext_uv = 1.0 + peso_extremos * rb[:, 2:3]
            w_ext = torch.cat((ext_rh, torch.ones_like(ext_rh), ext_uv, ext_uv), dim=1)
            loss_reg = (err2 * w_ext * wb).mean()
            loss_bce = F.binary_cross_entropy_with_logits(logits, rb, reduction="none")
            loss = loss_reg + peso_bce * (loss_bce * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
    tiempo_ent = perf_counter() - t0

    modelo.eval()
    preds = []
    with torch.no_grad():
        for inicio in range(0, len(x_va_n), 48):
            xb = torch.from_numpy(x_va_n[inicio:inicio + 48]).to(dispositivo)
            p, _ = modelo(xb)
            preds.append(p.cpu().numpy())
    anom_va = np.concatenate(preds, axis=0).transpose(0, 2, 3, 1).reshape(len(x_va_n), alto * ancho, 4)
    pred_va = clima[h_all[idx_val]] + anom_va * esc_error
    pred_va[..., 0] = np.clip(pred_va[..., 0], 0.0, 100.0)
    return pred_va.astype(np.float32), dict(params=n_params, tiempo_ent_s=round(tiempo_ent, 2), n_ent=len(ent))


def rasgos_sinopticos_18(x):
    """Construye entrada sinóptica (N, 18, 17, 13): 3 pasos x [RH, T, U, V, vapor, rapidez]."""
    t_c = x[..., 1] - np.float32(273.15)
    vapor = np.log(np.clip(x[..., 0], 2.0, 100.0) / 100.0) + 17.67 * t_c / (t_c + 243.5)
    rap = np.hypot(x[..., 2], x[..., 3])
    ext = np.concatenate((x, vapor[..., None], rap[..., None]), axis=-1)  # (N, 3, 17, 13, 6)
    return ext.transpose(0, 1, 4, 2, 3).reshape(len(x), 18, 17, 13).astype(np.float32)


class BloqueSE(nn.Module):
    """Bloque residual 2D con atención de canal ligera (Squeeze-and-Excitation)."""
    def __init__(self, c_in, c_out, dropout=0.06):
        super().__init__()
        g = 8 if c_out % 8 == 0 else (6 if c_out % 6 == 0 else 4)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.gn1 = nn.GroupNorm(g, c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.gn2 = nn.GroupNorm(g, c_out)
        mid = max(8, c_out // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_out, mid, 1),
            nn.SiLU(),
            nn.Conv2d(mid, c_out, 1),
            nn.Sigmoid(),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = F.silu(self.gn2(self.conv2(h)))
        h = h * self.se(h)
        return h + self.skip(x)


class UNetV13SatViento(nn.Module):
    """U4: UNet sinóptica anclada a GFS con mapa microclimático 70x35 y atención SE."""
    def __init__(self, canales_finos, forma=(70, 35), base=32, dim_micro=8, dropout=0.08):
        super().__init__()
        self.microclima = nn.Parameter(torch.zeros(1, dim_micro, forma[0], forma[1]))
        nn.init.normal_(self.microclima, std=0.05)

        g_b = 8 if base % 8 == 0 else 6
        self.sinoptico = nn.Sequential(
            nn.Conv2d(18, base, 3, padding=1), nn.GroupNorm(g_b, base), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=2, dilation=2), nn.GroupNorm(g_b, base), nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=1), nn.GroupNorm(g_b, base), nn.SiLU(),
        )

        self.e1 = BloqueSE(canales_finos + dim_micro, base, dropout=dropout * 0.5)
        self.e2 = BloqueSE(base, base * 2, dropout=dropout)
        self.cuello = BloqueSE(base * 2 + base, base * 3, dropout=dropout)
        self.d2 = BloqueSE(base * 3 + base * 2, base * 2, dropout=dropout)
        self.d1 = BloqueSE(base * 2 + base, base, dropout=dropout * 0.5)
        self.salida = nn.Conv2d(base, 4, 1)
        self.regimen = nn.Conv2d(base, 3, 1)

    def forward(self, x_fino, x_gfs):
        micro = self.microclima.expand(x_fino.shape[0], -1, -1, -1)
        f1 = self.e1(torch.cat((x_fino, micro), dim=1))
        p1 = F.avg_pool2d(f1, 2)
        f2 = self.e2(p1)
        p2 = F.avg_pool2d(f2, 2)

        sin = self.sinoptico(x_gfs)
        sin_b = F.interpolate(sin, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        b = self.cuello(torch.cat((p2, sin_b), dim=1))

        u2 = F.interpolate(b, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat((u2, f2), dim=1))
        u1 = F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.d1(torch.cat((u1, f1), dim=1))
        return self.salida(u1), self.regimen(u1)


def soft_clamp_rh(rh_cruda):
    """Techo y piso suaves diferenciables en [0, 100] para entrenar RH cerca de saturación."""
    # Mantiene identidad en el rango interior y satura suavemente hacia 0 y 100
    superior = 100.0 - F.softplus(100.0 - rh_cruda, beta=1.5)
    return F.softplus(superior, beta=1.5)


def entrenar_u4_sat_viento(grilla, terreno, x_all, h_all, y_all, t_all, corte, idx_val,
                           *, base_ch=32, peso_sat=0.60, peso_seco=0.35, peso_viento=0.50,
                           peso_rapidez=0.15, peso_bce=0.05, ema_decay=0.992,
                           epocas=36, lr=1.4e-3, wd=2.5e-2, lote=32, semilla=1701, dispositivo=None):
    """Entrena U4 (anclada a GFS + techo suave RH + rapidez viento + microclima + EMA)."""
    if dispositivo is None:
        dispositivo = dispositivo_entrenamiento()
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < corte)
    assert max(t_all[ent]) < min(t_all[idx_val]), f"Fuga temporal en U4 para {corte}"
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(corte)) / np.timedelta64(24, "h")).astype(np.float32)

    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    gfs_val = interpolar_paso(grilla, x_all[idx_val, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)])
    anom_gfs_ent = gfs_ent - clima_gfs[h_all[ent]]
    anom_gfs_val = gfs_val - clima_gfs[h_all[idx_val]]

    desajuste_ent = y_all[ent] - anom_gfs_ent
    rec = dias >= -42.0
    foco = np.flatnonzero(rec) if rec.sum() >= 240 else np.arange(len(ent))
    clima_des = np.stack([
        desajuste_ent[foco[h_all[ent][foco] == k]].mean(0) if (h_all[ent][foco] == k).any()
        else desajuste_ent[h_all[ent] == k].mean(0) for k in range(24)
    ])
    clima_base = np.stack([y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])

    residuo_foco = desajuste_ent[foco] - clima_des[h_all[ent][foco]]
    esc_error = np.sqrt(np.mean(residuo_foco ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    ref_clima = np.sqrt(np.mean((y_all[ent] - clima_base[h_all[ent]]) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    peso_ch = ((esc_error / ref_clima) ** 2).astype(np.float32)
    peso_ch /= peso_ch.mean()

    base_anclada_ent = (clima_des[h_all[ent]] + anom_gfs_ent).astype(np.float32)
    base_anclada_val = (clima_des[h_all[idx_val]] + anom_gfs_val).astype(np.float32)

    x_tr = construir_entradas_downscaler(grilla, terreno, x_all[ent], h_all[ent], base_anclada_ent)
    x_va = construir_entradas_downscaler(grilla, terreno, x_all[idx_val], h_all[idx_val], base_anclada_val)
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)
    x_va_n = np.clip((x_va - media) / desv, -6.0, 6.0).astype(np.float32)

    g_tr_raw = rasgos_sinopticos_18(x_all[ent])
    g_va_raw = rasgos_sinopticos_18(x_all[idx_val])
    gm = g_tr_raw.mean(axis=(0, 2, 3), keepdims=True)
    gs = g_tr_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    g_tr_n = np.clip((g_tr_raw - gm) / gs, -6.0, 6.0).astype(np.float32)
    g_va_n = np.clip((g_va_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

    alto, ancho = grilla.forma
    y_tr_2d = y_all[ent].reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    base_tr_2d = base_anclada_ent.reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)

    reg_tr = np.stack((
        (y_tr_2d[:, 0] < 30.0).astype(np.float32),
        (y_tr_2d[:, 0] >= 90.0).astype(np.float32),
        (np.hypot(y_tr_2d[:, 2], y_tr_2d[:, 3]) >= 8.0).astype(np.float32),
    ), axis=1)

    w_tiempo = np.exp(dias / 38.0).clip(0.20, 1.0).astype(np.float32)
    w_tiempo /= w_tiempo.mean()

    modelo = UNetV13SatViento(x_tr.shape[1], forma=grilla.forma, base=base_ch, dim_micro=8, dropout=0.08).to(dispositivo)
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

    t0 = perf_counter()
    modelo.train()
    paso_global = 0
    for _ in range(epocas):
        orden = rng.permutation(len(x_tr_n))
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, gb, yb, bb, rb, wb = t_x[idx], t_g[idx], t_y[idx], t_base[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            anom, logits = modelo(xb, gb)
            pred_cruda = bb + anom * esc_t
            rh_suave = soft_clamp_rh(pred_cruda[:, 0:1])
            pred_fis = torch.cat((rh_suave, pred_cruda[:, 1:]), dim=1)

            err_norm = (pred_fis - yb) / esc_t
            err2 = err_norm.square() * w_ch_t

            ext_rh = 1.0 + peso_seco * rb[:, 0:1] + peso_sat * rb[:, 1:2]
            ext_uv = 1.0 + peso_viento * rb[:, 2:3]
            ext_t = torch.ones_like(ext_rh)
            w_ext = torch.cat((ext_rh, ext_t, ext_uv, ext_uv), dim=1)
            loss_reg = (err2 * w_ext * wb).mean()

            # Pérdida auxiliar de magnitud de viento para evitar subestimación en ráfagas >= 8 m/s
            rap_pred = torch.sqrt(pred_fis[:, 2:3].square() + pred_fis[:, 3:4].square() + 1e-4)
            rap_true = torch.sqrt(yb[:, 2:3].square() + yb[:, 3:4].square() + 1e-4)
            loss_rap = (((rap_pred - rap_true) / esc_rap).square() * ext_uv * wb).mean() * w_rap_norm

            loss_bce = F.binary_cross_entropy_with_logits(logits, rb, reduction="none")
            loss = loss_reg + peso_rapidez * loss_rap + peso_bce * (loss_bce * wb).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()

            paso_global += 1
            d_ema = min(ema_decay, (1.0 + paso_global) / (10.0 + paso_global))
            with torch.no_grad():
                for p_ema, p_cur in zip(modelo_ema.parameters(), modelo.parameters()):
                    p_ema.mul_(d_ema).add_(p_cur, alpha=1.0 - d_ema)

    tiempo_ent = perf_counter() - t0

    modelo_ema.eval()
    preds = []
    with torch.no_grad():
        for inicio in range(0, len(x_va_n), 48):
            xb = torch.from_numpy(x_va_n[inicio:inicio + 48]).to(dispositivo)
            gb = torch.from_numpy(g_va_n[inicio:inicio + 48]).to(dispositivo)
            anom, _ = modelo_ema(xb, gb)
            preds.append(anom.cpu().numpy())
    anom_va = np.concatenate(preds, axis=0).transpose(0, 2, 3, 1).reshape(len(x_va_n), alto * ancho, 4)
    pred_va = base_anclada_val + anom_va * esc_error
    pred_va[..., 0] = np.clip(pred_va[..., 0], 0.0, 100.0)

    modelo_cpu = modelo_ema.to("cpu").eval()
    m_x = torch.from_numpy(x_va_n[:min(24, len(x_va_n))])
    m_g = torch.from_numpy(g_va_n[:min(24, len(g_va_n))])
    with torch.no_grad():
        _ = modelo_cpu(m_x, m_g)
        t_inf = perf_counter()
        for _ in range(5):
            _ = modelo_cpu(m_x, m_g)
        ms_24_cpu = (perf_counter() - t_inf) * 1000.0 / 5.0

    return pred_va.astype(np.float32), dict(
        params=n_params, tiempo_ent_s=round(tiempo_ent, 2), ms_24_cpu=round(ms_24_cpu, 2), n_ent=len(ent)
    )


def cargar_bloques_v11_y_v12(datos, cache_v12, incluir_adicional):
    """Carga (solo lectura) v10/expertos y U3 desde el caché v12 y reconstruye v11 y v12."""
    g, _, _, t, _, x, h, y = cargar(datos)
    terreno = describir_relieve(g)
    cortes = VENTANAS + (CORTE_ADICIONAL,) if incluir_adicional else VENTANAS

    rng = np.random.default_rng(431)
    historia_v11 = HistorialEnlazado()
    parcial_v11 = None
    bloques = []

    for i_c, corte in enumerate(cortes):
        especial = corte == CORTE_ADICIONAL
        fin = FIN_OFICIAL if especial else CORTES[CORTES.index(corte) + 1]
        idx = np.flatnonzero((t >= corte) & (t < fin))
        v10, expertos = obtener_mapas(datos, cache_v12, corte, fin if especial else None)
        f_exp = atributos_expertos(g, x[idx], h[idx])
        objetivos = y[idx]

        if len(historia_v11) >= 2:
            datos_historia = historia_v11.snapshot()
            if especial:
                datos_historia = (*datos_historia[:-1], parcial_v11)
            estado_v11 = calibrar_v11(datos_historia)
            v11 = v10.copy()
            v11[..., 1] += estado_v11["v11_sesgo_t"]
            v11[..., 3] += corregir_viento_v(v10[..., 3], expertos[..., 3, :], f_exp, estado_v11["v11_regla_v"])
            evaluar = True
        else:
            v11 = v10.copy()
            evaluar = False

        ent = t < corte
        clima = np.stack([y[ent & (h == hora)].mean(0) for hora in range(24)])[h[idx]]
        control = (t[idx] >= f"{corte[:6]}2300") & (not especial)

        u3 = None
        v12 = None
        if evaluar:
            suf = f"{corte}-adicional" if especial else corte
            ruta_u3 = cache_v12 / f"unet-U3_unet24_anclado-{suf}.npz"
            if not ruta_u3.exists():
                raise FileNotFoundError(f"Falta caché U3 en {ruta_u3}")
            with np.load(ruta_u3, allow_pickle=False) as f_u3:
                u3 = f_u3["pred"]
            v12 = v11 + PESO_V12 * (u3 - v11)
            v12[..., 0] = np.clip(v12[..., 0], 0.0, 100.0)

        bloques.append({
            "corte": corte,
            "adicional": especial,
            "evaluar": evaluar,
            "idx": idx,
            "horas": h[idx],
            "y": objetivos,
            "v11": v11,
            "u3": u3,
            "v12": v12,
            "clima": clima,
            "control": control,
        })

        if especial:
            break
        puntos = rng.choice(g.dem.size, 40, replace=False)
        err_v10 = objetivos - v10
        dv = expertos[:, puntos, 3] - v10[:, puntos, 3, None]
        historia_v11.append(resumir_v11(f_exp, dv, err_v10, puntos))
        if incluir_adicional and corte == VENTANAS[-1]:
            anterior = t[idx] < CORTE_ADICIONAL
            parcial_v11 = resumir_v11(f_exp[anterior], dv[anterior], err_v10[anterior], puntos)

    return g, terreno, t, x, h, y, bloques


def obtener_u2(g, terreno, x_all, h_all, y_all, t_all, bloque, i_b, cache_v12, cache_v13, dispositivo):
    corte = bloque["corte"]
    ruta_v12 = cache_v12 / f"unet-U2_unet32_extremos-{corte}.npz"
    if ruta_v12.exists():
        with np.load(ruta_v12, allow_pickle=False) as f:
            return f["pred"], json.loads(str(f["costo"]))
    suf = f"{corte}-adicional" if bloque["adicional"] else corte
    ruta_v13 = cache_v13 / f"unet-U2_unet32_extremos-{suf}.npz"
    if ruta_v13.exists():
        with np.load(ruta_v13, allow_pickle=False) as f:
            return f["pred"], json.loads(str(f["costo"]))
    pred, costo = entrenar_unet_completo(
        g, terreno, x_all, h_all, y_all, t_all, corte, bloque["idx"],
        base_ch=32, peso_extremos=0.25, peso_bce=0.05, epocas=36,
        lr=1.5e-3, wd=2e-2, semilla=1501 + i_b * 19, dispositivo=dispositivo,
    )
    np.savez_compressed(ruta_v13, pred=pred, costo=json.dumps(costo))
    return pred, costo


def obtener_u4(g, terreno, x_all, h_all, y_all, t_all, bloque, i_b, cache_v13, dispositivo, nombre="U4_sat_viento", **kwargs):
    corte = bloque["corte"]
    suf = f"{corte}-adicional" if bloque["adicional"] else corte
    ruta = cache_v13 / f"unet-{nombre}-{suf}.npz"
    if ruta.exists():
        with np.load(ruta, allow_pickle=False) as f:
            return f["pred"], json.loads(str(f["costo"]))
    pred, costo = entrenar_u4_sat_viento(
        g, terreno, x_all, h_all, y_all, t_all, corte, bloque["idx"],
        semilla=1701 + i_b * 23, dispositivo=dispositivo, **kwargs,
    )
    np.savez_compressed(ruta, pred=pred, costo=json.dumps(costo))
    return pred, costo


def evaluar_combinacion(bloques, combinador):
    """Evalúa un combinador frente a v11 y frente a v12 en todos los tramos activos."""
    filas = []
    for b in bloques:
        if not b["evaluar"]:
            continue
        cand = combinador(b)
        cand[..., 0] = np.clip(cand[..., 0], 0.0, 100.0)
        fase = b["horas"] % 3 == 0
        tramos = (
            ("horario CSV", fase),
            ("control", fase & b["control"]),
            ("todas las horas", np.ones(len(b["horas"]), dtype=bool)),
        )
        for nom, m in tramos:
            if not m.any():
                continue
            s11, r11 = metricas(b["v11"][m], b["y"][m], b["clima"][m])
            s12, r12 = metricas(b["v12"][m], b["y"][m], b["clima"][m])
            s13, r13 = metricas(cand[m], b["y"][m], b["clima"][m])
            filas.append({
                "corte": b["corte"],
                "adicional": b["adicional"],
                "tramo": nom,
                "v11": s11,
                "v12": s12,
                "v13": s13,
                "delta_v11": s13 - s11,
                "delta_v12": s13 - s12,
                "rmse_v12": r12,
                "rmse_v13": r13,
                "extremos_v12": diagnosticar_extremos(b["v12"][m], b["y"][m]),
                "extremos_v13": diagnosticar_extremos(cand[m], b["y"][m]),
            })
    return filas


def resumir_v13(filas):
    d11 = [f["delta_v11"] for f in filas]
    d12 = [f["delta_v12"] for f in filas]
    j16 = [f for f in filas if f["corte"] == "2024061600" and f["tramo"] == "horario CSV"]
    j23 = [f for f in filas if f["corte"] == "2024062300" and f["tramo"] == "horario CSV"]
    return {
        "ganados_vs_v11": sum(x > 0 for x in d11),
        "ganados_vs_v12": sum(x > 0 for x in d12),
        "tramos_totales": len(filas),
        "medio_vs_v11": round(float(np.mean(d11)), 7),
        "min_vs_v11": round(float(np.min(d11)), 7),
        "medio_vs_v12": round(float(np.mean(d12)), 7),
        "min_vs_v12": round(float(np.min(d12)), 7),
        "jun16_vs_v11": round(float(j16[0]["delta_v11"]), 7) if j16 else None,
        "jun16_vs_v12": round(float(j16[0]["delta_v12"]), 7) if j16 else None,
        "jun23_vs_v11": round(float(j23[0]["delta_v11"]), 7) if j23 else None,
        "jun23_vs_v12": round(float(j23[0]["delta_v12"]), 7) if j23 else None,
    }


def imprimir_resumen(resumenes):
    ordenado = sorted(
        resumenes.items(),
        key=lambda kv: (kv[1]["ganados_vs_v12"], kv[1]["min_vs_v12"], kv[1]["medio_vs_v11"]),
        reverse=True,
    )
    print("\n=== Resumen comparativo v13 frente a v11 y v12 ===", flush=True)
    for nom, r in ordenado:
        j23_txt = f" | j23/v12 {r['jun23_vs_v12']:+.6f}" if r["jun23_vs_v12"] is not None else ""
        print(
            f"  {nom:28s} | >v11 {r['ganados_vs_v11']:2d}/{r['tramos_totales']:2d} ({r['medio_vs_v11']:+.6f}) "
            f"| >v12 {r['ganados_vs_v12']:2d}/{r['tramos_totales']:2d} (med {r['medio_vs_v12']:+.6f}, min {r['min_vs_v12']:+.6f}) "
            f"| j16/v12 {r['jun16_vs_v12']:+.6f}{j23_txt}",
            flush=True,
        )
    return dict(ordenado)


def imprimir_detalle_extremos(nombre, filas):
    print(f"\n--- Detalle de extremos: {nombre} (vs v12) ---", flush=True)
    for f in filas:
        if f["tramo"] != "horario CSV":
            continue
        r12, r13 = f["rmse_v12"], f["rmse_v13"]
        e12, e13 = f["extremos_v12"], f["extremos_v13"]
        print(
            f"  {f['corte']} d/v11={f['delta_v11']:+.6f} d/v12={f['delta_v12']:+.6f} | "
            f"RH {r12['RH']:.3f}->{r13['RH']:.3f} T {r12['T']:.3f}->{r13['T']:.3f} "
            f"U {r12['U']:.3f}->{r13['U']:.3f} V {r12['V']:.3f}->{r13['V']:.3f} | "
            f"seca {e12['RH_seca']['rmse']:.2f}->{e13['RH_seca']['rmse']:.2f} "
            f"sat {e12['RH_saturada']['sesgo']:+.2f}({e12['RH_saturada']['rmse']:.2f})->"
            f"{e13['RH_saturada']['sesgo']:+.2f}({e13['RH_saturada']['rmse']:.2f}) | "
            f"U8 {e12['U_viento_intenso']['rmse']:.2f}->{e13['U_viento_intenso']['rmse']:.2f} "
            f"V8 {e12['V_viento_intenso']['rmse']:.2f}->{e13['V_viento_intenso']['rmse']:.2f}",
            flush=True,
        )


def ejecutar(datos, cache_v12, destino, modo, incluir_adicional):
    dispositivo = dispositivo_entrenamiento()
    print(f"Dispositivo PyTorch activo: {dispositivo} | modo={modo} | adicional={incluir_adicional}", flush=True)
    destino.mkdir(parents=True, exist_ok=True)
    cache_v13 = destino / "cache"
    cache_v13.mkdir(parents=True, exist_ok=True)

    g, terreno, t_all, x_all, h_all, y_all, bloques = cargar_bloques_v11_y_v12(datos, cache_v12, incluir_adicional)

    necesita_u2 = modo in ("u2_u3", "ensamble")
    necesita_u4 = modo in ("u4", "ensamble")

    if necesita_u2:
        print("\n=== Preparando predicciones U2_unet32_extremos ===", flush=True)
        for i_b, b in enumerate(bloques):
            if not b["evaluar"]:
                continue
            b["u2"], costo = obtener_u2(g, terreno, x_all, h_all, y_all, t_all, b, i_b, cache_v12, cache_v13, dispositivo)
            fase = b["horas"] % 3 == 0
            s_u2, r_u2 = metricas(b["u2"][fase], b["y"][fase], b["clima"][fase])
            print(f"  {b['corte']} U2 solo={s_u2:.6f} (RH={r_u2['RH']:.3f} U={r_u2['U']:.3f} V={r_u2['V']:.3f}) [{costo['tiempo_ent_s']}s]", flush=True)

    if necesita_u4:
        print("\n=== Entrenando / cargando U4_sat_viento (techo suave RH + rapidez + microclima + EMA) ===", flush=True)
        for i_b, b in enumerate(bloques):
            if not b["evaluar"]:
                continue
            b["u4"], costo = obtener_u4(g, terreno, x_all, h_all, y_all, t_all, b, i_b, cache_v13, dispositivo)
            fase = b["horas"] % 3 == 0
            s_u4, r_u4 = metricas(b["u4"][fase], b["y"][fase], b["clima"][fase])
            print(
                f"  {b['corte']} U4 solo={s_u4:.6f} (RH={r_u4['RH']:.3f} T={r_u4['T']:.3f} U={r_u4['U']:.3f} V={r_u4['V']:.3f}) "
                f"[params={costo['params']:,}, {costo['tiempo_ent_s']}s, {costo['ms_24_cpu']} ms/24m]",
                flush=True,
            )

    candidatos = {}
    if modo in ("u2_u3", "ensamble"):
        candidatos["U2_0.10+U3_0.15"] = lambda b: b["v11"] + 0.10 * (b["u2"] - b["v11"]) + 0.15 * (b["u3"] - b["v11"])
        candidatos["U2_0.12+U3_0.18"] = lambda b: b["v11"] + 0.12 * (b["u2"] - b["v11"]) + 0.18 * (b["u3"] - b["v11"])
        candidatos["U2_0.08+U3_0.18_ch"] = lambda b: (
            b["v11"]
            + np.array([0.04, 0.10, 0.10, 0.10], dtype=np.float32) * (b["u2"] - b["v11"])
            + np.array([0.10, 0.18, 0.18, 0.18], dtype=np.float32) * (b["u3"] - b["v11"])
        )

    if modo in ("u4", "ensamble"):
        for w in (0.15, 0.20, 0.25):
            candidatos[f"U4_solo_w{w}"] = (lambda ww: lambda b: b["v11"] + ww * (b["u4"] - b["v11"]))(w)
        candidatos["U3_0.12+U4_0.15"] = lambda b: b["v11"] + 0.12 * (b["u3"] - b["v11"]) + 0.15 * (b["u4"] - b["v11"])
        candidatos["U3_0.15+U4_0.15"] = lambda b: b["v11"] + 0.15 * (b["u3"] - b["v11"]) + 0.15 * (b["u4"] - b["v11"])
        candidatos["U3_0.12+U4_0.18"] = lambda b: b["v11"] + 0.12 * (b["u3"] - b["v11"]) + 0.18 * (b["u4"] - b["v11"])
        candidatos["U3_0.10+U4_0.20"] = lambda b: b["v11"] + 0.10 * (b["u3"] - b["v11"]) + 0.20 * (b["u4"] - b["v11"])

    if modo == "ensamble":
        candidatos["U2_0.08+U3_0.12+U4_0.12"] = lambda b: (
            b["v11"] + 0.08 * (b["u2"] - b["v11"]) + 0.12 * (b["u3"] - b["v11"]) + 0.12 * (b["u4"] - b["v11"])
        )
        candidatos["U2_0.08+U3_0.10+U4_0.14"] = lambda b: (
            b["v11"] + 0.08 * (b["u2"] - b["v11"]) + 0.10 * (b["u3"] - b["v11"]) + 0.14 * (b["u4"] - b["v11"])
        )
        candidatos["U2+U3+U4_ch_extremos"] = lambda b: (
            b["v11"]
            + np.array([0.04, 0.08, 0.08, 0.08], dtype=np.float32) * (b["u2"] - b["v11"])
            + np.array([0.08, 0.12, 0.12, 0.12], dtype=np.float32) * (b["u3"] - b["v11"])
            + np.array([0.14, 0.14, 0.14, 0.14], dtype=np.float32) * (b["u4"] - b["v11"])
        )

    detalle, resumenes = {}, {}
    for nom, fn in candidatos.items():
        filas = evaluar_combinacion(bloques, fn)
        detalle[nom] = filas
        resumenes[nom] = resumir_v13(filas)

    ordenado = imprimir_resumen(resumenes)
    mejor = next(iter(ordenado))
    imprimir_detalle_extremos(mejor, detalle[mejor])

    ruta_json = destino / f"resultados_v13_{modo}{'_12' if incluir_adicional else '_10'}.json"
    ruta_json.write_text(json.dumps({"modo": modo, "incluir_adicional": incluir_adicional,
                                     "resumen": ordenado, "detalle": detalle}, indent=2), encoding="utf-8")
    print(f"\nResultados guardados en {ruta_json}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datos", type=Path, default=ROOT / "data")
    p.add_argument("--cache-v12", type=Path, default=ROOT / "salidas" / "experimentos_v12_cuda" / "cache")
    p.add_argument("--destino", type=Path, default=ROOT / "salidas" / "experimentos_v13_cuda")
    p.add_argument("--modo", choices=("u2_u3", "u4", "ensamble"), default="u2_u3")
    p.add_argument("--incluir-adicional", action="store_true")
    args = p.parse_args()
    ejecutar(args.datos, args.cache_v12, args.destino, args.modo, args.incluir_adicional)
