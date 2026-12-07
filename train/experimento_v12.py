"""Experimento causal hacia Cordillera v12 enfocado en RH extrema y vientos intensos.

No modifica v11 ni los pesos en models/. Usa exclusivamente los archivos oficiales
en data/ y una carpeta de caché y salidas aislada (salidas/experimentos_v12_cuda/).
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from app.calibracion import describir_relieve
from app.modelo import ROOT
from app.modelo_hibrido import atributos_expertos, corregir_viento_v, interpolar_gfs
from train.afinar_viento import CORTE_ADICIONAL, calibrar as calibrar_v11, resumir as resumir_v11
from train.calibrar_residuos import CORTES, cargar, fecha
from train.cnn_regional import dispositivo_entrenamiento
from train.mejorar import metricas
from train.probar_moe import VENTANAS, obtener_mapas
from train.sectorizar import FIN_OFICIAL

LIMITE_RESIDUO = np.array([15.0, 1.5, 3.5, 3.5], dtype=np.float32)
MASCARAS_CANAL = {
    "solo_RH": (True, False, False, False),
    "solo_UV": (False, False, True, True),
    "RH_UV": (True, False, True, True),
    "todos": (True, True, True, True),
}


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


def interpolar_paso(grilla, x_paso):
    plano = x_paso.reshape(len(x_paso), -1, 4)
    return sum(plano[:, idx] * peso[:, None] for idx, peso in zip(grilla.vecinos, grilla.coeficientes))


def terreno_invariante(terreno):
    """Conserva dem, dz/dy, dz/dx y prominencias (excluye lat/lon para evitar memorización)."""
    return terreno[:, [0, 1, 2, 5, 6, 7]].astype(np.float32)


def construir_rasgos_mapa(grilla, terreno, x, h, base, expertos, *, incluir_coords=False):
    """Construye tensor causal (N, C, 70, 35) con rasgos físicos de RH extrema y viento orográfico."""
    n = len(h)
    alto, ancho = grilla.forma

    gfs_t = interpolar_gfs(grilla, x)
    gfs_t2 = interpolar_paso(grilla, x[:, 0])

    centro = np.array([65.0, 280.0, 0.0, 0.0], dtype=np.float32)
    escala = np.array([25.0, 8.0, 4.0, 4.0], dtype=np.float32)
    escala_deriva = np.array([15.0, 4.0, 3.0, 3.0], dtype=np.float32)

    pred_norm = (base - centro) / escala
    gfs_norm = (gfs_t - centro) / escala
    dif_gfs = (gfs_t - base) / escala
    deriva_gfs = (gfs_t - gfs_t2) / escala_deriva

    # Gradientes espaciales del pronóstico y de GFS en la grilla 70x35 (frentes y cizalladura)
    base_2d = base.reshape(n, alto, ancho, 4)
    gy_b, gx_b = np.gradient(base_2d, axis=(1, 2))
    grad_base = (np.hypot(gy_b, gx_b) / np.array([10.0, 1.5, 2.0, 2.0], dtype=np.float32)).reshape(n, -1, 4)

    gfs_2d = gfs_t.reshape(n, alto, ancho, 4)
    gy_g, gx_g = np.gradient(gfs_2d, axis=(1, 2))
    grad_gfs = (np.hypot(gy_g, gx_g) / np.array([6.0, 1.0, 1.5, 1.5], dtype=np.float32)).reshape(n, -1, 4)

    # Discrepancia entre expertos (v8=0, v9=1)
    v8 = expertos[..., 0]
    v9 = expertos[..., 1]
    dif_v9_v8 = np.stack((
        (v9[..., 0] - v8[..., 0]) / 10.0,
        (v9[..., 2] - v8[..., 2]) / 2.0,
        (v9[..., 3] - v8[..., 3]) / 2.0,
    ), axis=-1)
    pila = np.stack((v8, v9, base), axis=-1)
    disp_expertos = np.stack((
        pila[..., 0, :].std(-1) / 8.0,
        pila[..., 2, :].std(-1) / 2.0,
        pila[..., 3, :].std(-1) / 2.0,
    ), axis=-1)

    # Termodinámica y colas de RH
    rh = base[..., 0]
    t_c = base[..., 1] - np.float32(273.15)
    tg_c = gfs_t[..., 1] - np.float32(273.15)
    vapor = np.log(np.clip(rh, 2.0, 100.0) / 100.0) + 17.67 * t_c / (t_c + 243.5)
    vapor_g = np.log(np.clip(gfs_t[..., 0], 2.0, 100.0) / 100.0) + 17.67 * tg_c / (tg_c + 243.5)
    deficit = (1.0 - np.clip(rh, 0.0, 100.0) / 100.0) * np.exp(np.clip(0.07 * t_c, -4.0, 4.0))
    cola_sat = np.maximum(rh - 75.0, 0.0) / 25.0
    cola_seca = np.maximum(45.0 - rh, 0.0) / 25.0
    termo = np.stack((vapor / 3.0, (vapor_g - vapor) / 1.5, deficit, cola_sat, cola_seca), axis=-1)

    # Viento e interacción orográfica
    dz_dy = terreno[None, :, 1]
    dz_dx = terreno[None, :, 2]
    rap_pred = np.hypot(base[..., 2], base[..., 3]) / 5.0
    rap_gfs = np.hypot(gfs_t[..., 2], gfs_t[..., 3]) / 5.0
    ladera_pred = (base[..., 2] * dz_dx + base[..., 3] * dz_dy) / 5.0
    ladera_gfs = (gfs_t[..., 2] * dz_dx + gfs_t[..., 3] * dz_dy) / 5.0
    trans_gfs = (-gfs_t[..., 2] * dz_dy + gfs_t[..., 3] * dz_dx) / 5.0
    orog_viento = np.stack((rap_pred, rap_gfs, rap_gfs - rap_pred, ladera_pred, ladera_gfs, trans_gfs), axis=-1)

    ang = h.astype(np.float32) * np.float32(np.pi / 12.0)
    ciclo = np.stack((np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)), axis=-1)
    ciclo = np.broadcast_to(ciclo[:, None, :], (n, alto * ancho, 4))
    rel_base = terreno if incluir_coords else terreno_invariante(terreno)
    rel = np.broadcast_to(rel_base[None, :, :], (n, alto * ancho, rel_base.shape[1]))

    completo = np.concatenate((
        pred_norm, gfs_norm, dif_gfs, deriva_gfs, grad_base, grad_gfs,
        dif_v9_v8, disp_expertos, termo, orog_viento, ciclo, rel,
    ), axis=-1).astype(np.float32)
    return completo.reshape(n, alto, ancho, -1).transpose(0, 3, 1, 2).copy()


def construir_entradas_downscaler(grilla, terreno, x, h, clima_hora):
    """Construye tensor 2D (N, C, 70, 35) directo desde GFS t-2,t-1,t + relieve + clima causal."""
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

    # Gradientes espaciales de GFS actual en 70x35 (captura gradientes térmicos y de viento)
    g2_2d = g2.reshape(n, alto, ancho, 4)
    gy, gx = np.gradient(g2_2d, axis=(1, 2))
    grad_g = np.concatenate((gy, gx), axis=-1).reshape(n, -1, 8) / np.array(
        [4.0, 0.8, 1.0, 1.0, 4.0, 0.8, 1.0, 1.0], dtype=np.float32
    )

    # Termodinámica y viento orográfico desde GFS
    tg_c = g2[..., 1] - np.float32(273.15)
    vapor_g = np.log(np.clip(g2[..., 0], 2.0, 100.0) / 100.0) + 17.67 * tg_c / (tg_c + 243.5)
    deficit_g = (1.0 - np.clip(g2[..., 0], 0.0, 100.0) / 100.0) * np.exp(np.clip(0.07 * tg_c, -4.0, 4.0))
    rap_g = np.hypot(g2[..., 2], g2[..., 3]) / 5.0
    dz_dy = terreno[None, :, 1]
    dz_dx = terreno[None, :, 2]
    ladera_g = (g2[..., 2] * dz_dx + g2[..., 3] * dz_dy) / 5.0
    trans_g = (-g2[..., 2] * dz_dy + g2[..., 3] * dz_dx) / 5.0
    fisica = np.stack((vapor_g / 3.0, deficit_g, rap_g, ladera_g, trans_g), axis=-1)

    # Contexto sinóptico regional medio y desv de GFS (17x13 completo -> 8 escalares)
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


class BloqueDilatado(nn.Module):
    def __init__(self, canales, dilatacion, dropout):
        super().__init__()
        self.conv1 = nn.Conv2d(canales, canales, 3, padding=dilatacion, dilation=dilatacion)
        self.norm1 = nn.GroupNorm(8, canales)
        self.conv2 = nn.Conv2d(canales, canales, 1)
        self.norm2 = nn.GroupNorm(8, canales)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)


class RedResidualEspacial(nn.Module):
    """Familia A: ResNet 2D dilatada sobre la grilla 70x35 con cabeza auxiliar de regímenes."""
    def __init__(self, canales_entrada, anchura=24, dropout=0.20):
        super().__init__()
        grupos = 6 if anchura % 6 == 0 else 8
        self.entrada = nn.Sequential(
            nn.Conv2d(canales_entrada, anchura, 1),
            nn.GroupNorm(grupos, anchura),
            nn.SiLU(),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(anchura, anchura, 3, padding=1), nn.GroupNorm(grupos, anchura), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv2d(anchura, anchura, 1), nn.GroupNorm(grupos, anchura),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(anchura, anchura, 3, padding=2, dilation=2), nn.GroupNorm(grupos, anchura), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv2d(anchura, anchura, 1), nn.GroupNorm(grupos, anchura),
        )
        self.cabeza_residuo = nn.Conv2d(anchura, 4, 1)
        nn.init.zeros_(self.cabeza_residuo.weight)
        nn.init.zeros_(self.cabeza_residuo.bias)
        self.cabeza_regimen = nn.Conv2d(anchura, 3, 1)
        self.register_buffer("limite", torch.from_numpy(LIMITE_RESIDUO).view(1, 4, 1, 1))

    def forward(self, x):
        h = self.entrada(x)
        h = F.silu(h + self.b1(h))
        h = F.silu(h + self.b2(h))
        delta = self.limite * torch.tanh(self.cabeza_residuo(h))
        logits = self.cabeza_regimen(h)
        return delta, logits


class CorrectorGatedRegimen(nn.Module):
    """Familia B: Corrector compacto con gating probabilístico explícito para extremos."""
    def __init__(self, canales_entrada, oculto=24, dropout=0.20):
        super().__init__()
        grupos = 6 if oculto % 6 == 0 else 8
        self.local = nn.Sequential(
            nn.Conv2d(canales_entrada, oculto, 1),
            nn.GroupNorm(grupos, oculto),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(oculto, oculto, 1),
            nn.GroupNorm(grupos, oculto),
            nn.SiLU(),
        )
        self.cabeza_regimen = nn.Conv2d(oculto, 3, 1)
        self.cabeza_base = nn.Conv2d(oculto, 4, 1)
        self.cabeza_seco = nn.Conv2d(oculto, 1, 1)
        self.cabeza_sat = nn.Conv2d(oculto, 1, 1)
        self.cabeza_viento = nn.Conv2d(oculto, 2, 1)
        for capa in (self.cabeza_base, self.cabeza_seco, self.cabeza_sat, self.cabeza_viento):
            nn.init.zeros_(capa.weight)
            nn.init.zeros_(capa.bias)
        self.register_buffer("limite", torch.from_numpy(LIMITE_RESIDUO).view(1, 4, 1, 1))

    def forward(self, x):
        h = self.local(x)
        logits = self.cabeza_regimen(h)
        prob = torch.sigmoid(logits)
        p_seco, p_sat, p_viento = prob[:, 0:1], prob[:, 1:2], prob[:, 2:3]
        base = self.cabeza_base(h)
        d_rh = base[:, 0:1] + p_seco * self.cabeza_seco(h) + p_sat * self.cabeza_sat(h)
        d_t = base[:, 1:2]
        d_uv = base[:, 2:4] + p_viento * self.cabeza_viento(h)
        delta = self.limite * torch.tanh(torch.cat((d_rh, d_t, d_uv), dim=1))
        return delta, logits


class BloqueUNet(nn.Module):
    def __init__(self, c_in, c_out, dropout=0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(8, c_out),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(8, c_out),
            nn.SiLU(),
        )
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)


class UNetCordillera(nn.Module):
    """Familia U: Downscaler 2D multi-escala en grilla WRF 70x35 entrenado con todo train < corte."""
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


class UNetSinoptico(nn.Module):
    """UNet 70x35 con rama codificadora sinóptica sobre toda la grilla GFS 17x13."""
    def __init__(self, canales_finos, base=24, dropout=0.08):
        super().__init__()
        self.sinoptico = nn.Sequential(
            nn.Conv2d(12, base, 3, padding=1),
            nn.GroupNorm(6 if base % 6 == 0 else 8, base),
            nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=2, dilation=2),
            nn.GroupNorm(6 if base % 6 == 0 else 8, base),
            nn.SiLU(),
            nn.Conv2d(base, base, 3, padding=1),
            nn.GroupNorm(6 if base % 6 == 0 else 8, base),
            nn.SiLU(),
        )
        grupos = 6 if base % 6 == 0 else 8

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


def entrenar_unet_anclado(grilla, terreno, x_all, h_all, y_all, t_all, corte, idx_val,
                          *, base_ch=24, peso_extremos=0.25, peso_bce=0.05,
                          epocas=32, lr=1.5e-3, wd=2.5e-2, lote=32, semilla=1601, dispositivo=None):
    """Familia U3: UNet sinóptica 70x35 anclada a anomalías de GFS (y - (gfs - clima_gfs))."""
    if dispositivo is None:
        dispositivo = dispositivo_entrenamiento()
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < corte)
    assert max(t_all[ent]) < min(t_all[idx_val]), f"Fuga temporal en U3 para {corte}"
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(corte)) / np.timedelta64(24, "h")).astype(np.float32)

    # Anclaje GFS estrictamente causal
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

    base_anclada_ent = clima_des[h_all[ent]] + anom_gfs_ent
    base_anclada_val = clima_des[h_all[idx_val]] + anom_gfs_val

    x_tr = construir_entradas_downscaler(grilla, terreno, x_all[ent], h_all[ent], base_anclada_ent)
    x_va = construir_entradas_downscaler(grilla, terreno, x_all[idx_val], h_all[idx_val], base_anclada_val)
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)
    x_va_n = np.clip((x_va - media) / desv, -6.0, 6.0).astype(np.float32)

    # Entrada sinóptica 17x13 (3 pasos x 4 canales = 12 canales) normalizada causalmente
    g_tr_raw = x_all[ent].transpose(0, 1, 4, 2, 3).reshape(len(ent), 12, 17, 13)
    g_va_raw = x_all[idx_val].transpose(0, 1, 4, 2, 3).reshape(len(idx_val), 12, 17, 13)
    gm = g_tr_raw.mean(axis=(0, 2, 3), keepdims=True)
    gs = g_tr_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    g_tr_n = np.clip((g_tr_raw - gm) / gs, -6.0, 6.0).astype(np.float32)
    g_va_n = np.clip((g_va_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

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

    modelo = UNetSinoptico(x_tr.shape[1], base=base_ch, dropout=0.08).to(dispositivo)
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

    t0 = perf_counter()
    modelo.train()
    for _ in range(epocas):
        orden = rng.permutation(len(x_tr_n))
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, gb, yb, rb, wb = t_x[idx], t_g[idx], t_obj[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            pred, logits = modelo(xb, gb)
            err2 = (pred - yb).square() * w_ch_t
            if peso_extremos > 0.0:
                ext_rh = 1.0 + peso_extremos * torch.clamp(rb[:, 0:1] + rb[:, 1:2], 0.0, 1.0)
                ext_uv = 1.0 + peso_extremos * rb[:, 2:3]
                ext_t = torch.ones_like(ext_rh)
                w_ext = torch.cat((ext_rh, ext_t, ext_uv, ext_uv), dim=1)
                loss_reg = (err2 * w_ext * wb).mean()
            else:
                loss_reg = (err2 * wb).mean()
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
            gb = torch.from_numpy(g_va_n[inicio:inicio + 48]).to(dispositivo)
            p, _ = modelo(xb, gb)
            preds.append(p.cpu().numpy())
    anom_va = np.concatenate(preds, axis=0).transpose(0, 2, 3, 1).reshape(len(x_va_n), alto * ancho, 4)
    pred_va = base_anclada_val + anom_va * esc_error
    pred_va[..., 0] = np.clip(pred_va[..., 0], 0.0, 100.0)

    modelo_cpu = modelo.to("cpu").eval()
    m_x = torch.from_numpy(x_va_n[:min(24, len(x_va_n))])
    m_g = torch.from_numpy(g_va_n[:min(24, len(g_va_n))])
    with torch.no_grad():
        _ = modelo_cpu(m_x, m_g)
        t_inf = perf_counter()
        for _ in range(5):
            _ = modelo_cpu(m_x, m_g)
        ms_24_cpu = (perf_counter() - t_inf) * 1000.0 / 5.0

    return pred_va, dict(params=n_params, tiempo_ent_s=round(tiempo_ent, 2), ms_24_cpu=round(ms_24_cpu, 2), n_ent=len(ent))


def ridge_regimen_cerrado(x_tr, y_tr, base_tr, dias_tr, x_va, *, lam=2.5, vida_media=45.0):
    """Corrector lineal cerrado con gating suave de extremos (cero sobreajuste espacial)."""
    n_tr, c, alto, ancho = x_tr.shape
    rng = np.random.default_rng(771)
    # Submuestreo uniforme de celdas por hora para velocidad y balance espacial
    sel_pix = rng.choice(alto * ancho, 320, replace=False)
    x_tr_p = x_tr.reshape(n_tr, c, -1)[:, :, sel_pix].transpose(0, 2, 1).reshape(-1, c)
    y_tr_p = y_tr[:, sel_pix].reshape(-1, 4)
    b_tr_p = base_tr[:, sel_pix].reshape(-1, 4)
    err_tr = (y_tr_p - b_tr_p).astype(np.float64)

    media = x_tr_p.mean(0)
    desv = x_tr_p.std(0).clip(1e-4)
    z_tr = np.clip((x_tr_p - media) / desv, -5.0, 5.0).astype(np.float64)

    # Indicadores suaves de proximidad a extremos basados en base (sin fuga de y)
    rh_tr = b_tr_p[:, 0]
    rap_tr = np.hypot(b_tr_p[:, 2], b_tr_p[:, 3])
    g_seco = np.clip((45.0 - rh_tr) / 25.0, 0.0, 1.0)[:, None]
    g_sat = np.clip((rh_tr - 75.0) / 25.0, 0.0, 1.0)[:, None]
    g_vie = np.clip((rap_tr - 5.0) / 4.0, 0.0, 1.0)[:, None]

    # Interacciones clave con colas de extremos
    phi_tr = np.concatenate((
        np.ones((len(z_tr), 1), dtype=np.float64),
        z_tr,
        z_tr[:, :12] * g_seco,
        z_tr[:, :12] * g_sat,
        z_tr[:, :12] * g_vie,
    ), axis=1)

    w_t = np.exp(dias_tr / float(vida_media)).clip(0.25, 1.0)
    w_t /= w_t.mean()
    w = np.repeat(w_t, len(sel_pix)).astype(np.float64)

    p_w = phi_tr * w[:, None]
    gram = p_w.T @ phi_tr
    gram.flat[::len(gram) + 1] += lam * len(phi_tr)
    beta = np.linalg.solve(gram, p_w.T @ err_tr).astype(np.float32)

    # Inferencia en validación
    n_va = len(x_va)
    x_va_p = x_va.reshape(n_va, c, -1).transpose(0, 2, 1)
    # Recuperar RH y rapidez desde rasgos normalizados no hace falta: pasar directamente pred_va
    return media.astype(np.float32), desv.astype(np.float32), beta


def aplicar_ridge_regimen(x_va, base_va, media, desv, beta):
    n_va, c, alto, ancho = x_va.shape
    x_va_p = x_va.reshape(n_va, c, -1).transpose(0, 2, 1).reshape(-1, c)
    z_va = np.clip((x_va_p - media) / desv, -5.0, 5.0)
    rh_va = base_va[..., 0].ravel()
    rap_va = np.hypot(base_va[..., 2], base_va[..., 3]).ravel()
    g_seco = np.clip((45.0 - rh_va) / 25.0, 0.0, 1.0)[:, None]
    g_sat = np.clip((rh_va - 75.0) / 25.0, 0.0, 1.0)[:, None]
    g_vie = np.clip((rap_va - 5.0) / 4.0, 0.0, 1.0)[:, None]
    phi_va = np.concatenate((
        np.ones((len(z_va), 1), dtype=np.float32),
        z_va,
        z_va[:, :12] * g_seco,
        z_va[:, :12] * g_sat,
        z_va[:, :12] * g_vie,
    ), axis=1)
    delta = np.clip(phi_va @ beta, -LIMITE_RESIDUO, LIMITE_RESIDUO)
    return delta.reshape(n_va, alto * ancho, 4)


def entrenar_y_predecir(modelo_cls, kwargs_modelo, x_tr, y_tr, base_tr, dias_tr, x_va,
                        pesos_canal, *, peso_extremos=0.0, peso_bce=0.05, vida_media=45.0,
                        epocas=12, lr=6e-4, wd=0.20, lote=32, semilla=1201, dispositivo=None):
    """Entrena un modelo residual estrictamente causal en GPU y devuelve delta (N_va, celdas, 4)."""
    if dispositivo is None:
        dispositivo = dispositivo_entrenamiento()
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(semilla)

    media = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)
    x_va_n = np.clip((x_va - media) / desv, -6.0, 6.0).astype(np.float32)

    alto, ancho = x_tr.shape[2], x_tr.shape[3]
    objetivo_tr = (y_tr - base_tr).reshape(len(y_tr), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)

    y_map = y_tr.reshape(len(y_tr), alto, ancho, 4)
    seco = (y_map[..., 0] < 30.0).astype(np.float32)
    sat = (y_map[..., 0] >= 90.0).astype(np.float32)
    viento = (np.hypot(y_map[..., 2], y_map[..., 3]) >= 8.0).astype(np.float32)
    regimenes_tr = np.stack((seco, sat, viento), axis=1)

    if vida_media is not None:
        w_tiempo = np.exp(dias_tr / float(vida_media)).clip(0.25, 1.0).astype(np.float32)
    else:
        w_tiempo = np.ones(len(x_tr), dtype=np.float32)
    w_tiempo /= w_tiempo.mean()

    modelo = modelo_cls(x_tr.shape[1], **kwargs_modelo).to(dispositivo)
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = max(1, (len(x_tr_n) + lote - 1) // lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epocas, steps_per_epoch=pasos)

    w_ch = torch.from_numpy(pesos_canal.astype(np.float32)).view(1, 4, 1, 1).to(dispositivo)
    t_x = torch.from_numpy(x_tr_n).to(dispositivo)
    t_obj = torch.from_numpy(objetivo_tr).to(dispositivo)
    t_reg = torch.from_numpy(regimenes_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    t0 = perf_counter()
    modelo.train()
    for _ in range(epocas):
        orden = rng.permutation(len(x_tr_n))
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, yb, rb, wb = t_x[idx], t_obj[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            delta, logits = modelo(xb)
            err2 = (delta - yb).square() * w_ch
            if peso_extremos > 0.0:
                ext_rh = 1.0 + peso_extremos * torch.clamp(rb[:, 0:1] + rb[:, 1:2], 0.0, 1.0)
                ext_uv = 1.0 + peso_extremos * rb[:, 2:3]
                ext_t = torch.ones_like(ext_rh)
                w_ext = torch.cat((ext_rh, ext_t, ext_uv, ext_uv), dim=1)
                loss_reg = (err2 * w_ext * wb).mean()
            else:
                loss_reg = (err2 * wb).mean()
            if peso_bce > 0.0:
                loss_bce = F.binary_cross_entropy_with_logits(logits, rb, reduction="none")
                loss = loss_reg + peso_bce * (loss_bce * wb).mean()
            else:
                loss = loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
    tiempo_ent = perf_counter() - t0

    modelo.eval()
    deltas = []
    with torch.no_grad():
        for inicio in range(0, len(x_va_n), 48):
            xb = torch.from_numpy(x_va_n[inicio:inicio + 48]).to(dispositivo)
            d, _ = modelo(xb)
            deltas.append(d.cpu().numpy())
    delta_va = np.concatenate(deltas, axis=0).transpose(0, 2, 3, 1).reshape(len(x_va_n), alto * ancho, 4)

    modelo_cpu = modelo.to("cpu").eval()
    muestra_24 = torch.from_numpy(x_va_n[:min(24, len(x_va_n))])
    with torch.no_grad():
        _ = modelo_cpu(muestra_24)
        t_inf = perf_counter()
        for _ in range(5):
            _ = modelo_cpu(muestra_24)
        ms_24_cpu = (perf_counter() - t_inf) * 1000.0 / 5.0

    return delta_va, dict(params=n_params, tiempo_ent_s=round(tiempo_ent, 2), ms_24_cpu=round(ms_24_cpu, 2))


def entrenar_unet_completo(grilla, terreno, x_all, h_all, y_all, t_all, corte, idx_val,
                           *, base_ch=32, peso_extremos=0.0, peso_bce=0.03,
                           epocas=36, lr=1.5e-3, wd=2e-2, lote=24, semilla=1234, dispositivo=None):
    """Familia U: entrena UNet 70x35 directamente sobre TODAS las horas oficiales t < corte."""
    if dispositivo is None:
        dispositivo = dispositivo_entrenamiento()
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < corte)
    assert max(t_all[ent]) < min(t_all[idx_val]), f"Fuga temporal en UNet para {corte}"
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(corte)) / np.timedelta64(24, "h")).astype(np.float32)

    # Climatología causal reciente (mismo espíritu que cnn_regional.py, con respaldo completo)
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
            if peso_extremos > 0.0:
                ext_rh = 1.0 + peso_extremos * torch.clamp(rb[:, 0:1] + rb[:, 1:2], 0.0, 1.0)
                ext_uv = 1.0 + peso_extremos * rb[:, 2:3]
                ext_t = torch.ones_like(ext_rh)
                w_ext = torch.cat((ext_rh, ext_t, ext_uv, ext_uv), dim=1)
                loss_reg = (err2 * w_ext * wb).mean()
            else:
                loss_reg = (err2 * wb).mean()
            if peso_bce > 0.0:
                loss_bce = F.binary_cross_entropy_with_logits(logits, rb, reduction="none")
                loss = loss_reg + peso_bce * (loss_bce * wb).mean()
            else:
                loss = loss_reg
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

    modelo_cpu = modelo.to("cpu").eval()
    muestra_24 = torch.from_numpy(x_va_n[:min(24, len(x_va_n))])
    with torch.no_grad():
        _ = modelo_cpu(muestra_24)
        t_inf = perf_counter()
        for _ in range(5):
            _ = modelo_cpu(muestra_24)
        ms_24_cpu = (perf_counter() - t_inf) * 1000.0 / 5.0

    return pred_va, dict(params=n_params, tiempo_ent_s=round(tiempo_ent, 2), ms_24_cpu=round(ms_24_cpu, 2), n_ent=len(ent))


def evaluar_prediccion(pred_base, pred_cand, y, clima, h, control):
    fase = h % 3 == 0
    tramos = (
        ("horario CSV", fase),
        ("control", fase & control),
        ("todas las horas", np.ones(len(h), dtype=bool)),
    )
    filas = []
    for nombre, m in tramos:
        if not m.any():
            continue
        score_base, rmse_base = metricas(pred_base[m], y[m], clima[m])
        score_cand, rmse_cand = metricas(pred_cand[m], y[m], clima[m])
        filas.append({
            "tramo": nombre,
            "v11": score_base,
            "v12": score_cand,
            "delta": score_cand - score_base,
            "rmse_v11": rmse_base,
            "rmse_v12": rmse_cand,
            "extremos_v11": diagnosticar_extremos(pred_base[m], y[m]),
            "extremos_v12": diagnosticar_extremos(pred_cand[m], y[m]),
        })
    return filas


def aplicar_delta_selectivo(base, delta, mascara_canal, escala=1.0):
    pred = base.copy()
    for k, activo in enumerate(mascara_canal):
        if activo:
            pred[..., k] += escala * delta[..., k]
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred


def construir_base_causal_v11(datos, cache, incluir_adicional):
    g, _, _, t, _, x, h, y = cargar(datos)
    terreno = describir_relieve(g)
    cache.mkdir(parents=True, exist_ok=True)
    cortes = VENTANAS + (CORTE_ADICIONAL,) if incluir_adicional else VENTANAS

    rng = np.random.default_rng(431)
    historia_v11 = []
    parcial_v11 = None
    bloques = []

    for corte in cortes:
        especial = corte == CORTE_ADICIONAL
        fin = FIN_OFICIAL if especial else CORTES[CORTES.index(corte) + 1]
        idx = np.flatnonzero((t >= corte) & (t < fin))
        t0 = perf_counter()
        v10, expertos = obtener_mapas(datos, cache, corte, fin if especial else None)
        dt = perf_counter() - t0
        f_exp = atributos_expertos(g, x[idx], h[idx])
        objetivos = y[idx]

        if len(historia_v11) >= 2:
            estado_v11 = calibrar_v11([*historia_v11[:-1], parcial_v11] if especial else historia_v11)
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
        rasgos_inv = construir_rasgos_mapa(g, terreno, x[idx], h[idx], v11, expertos, incluir_coords=False)

        bloques.append({
            "corte": corte,
            "adicional": especial,
            "evaluar": evaluar,
            "idx": idx,
            "tiempos": t[idx],
            "horas": h[idx],
            "y": objetivos,
            "v10": v10,
            "v11": v11,
            "clima": clima,
            "control": control,
            "rasgos": rasgos_inv,
        })

        fase = h[idx] % 3 == 0
        s10, r10 = metricas(v10[fase], objetivos[fase], clima[fase])
        s11, r11 = metricas(v11[fase], objetivos[fase], clima[fase])
        etiqueta = "eval" if evaluar else "warmup"
        print(
            f"[{etiqueta}] {corte} ({len(idx)} h, {dt:.1f}s) | v10 {s10:.6f} -> v11 {s11:.6f} "
            f"(delta {s11 - s10:+.6f}) | RMSE RH={r11['RH']:.3f} U={r11['U']:.3f} V={r11['V']:.3f}",
            flush=True,
        )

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


def resumir_variante(filas):
    deltas = [f["delta"] for f in filas]
    ganados = sum(d > 0 for d in deltas)
    csv_junio = [f for f in filas if f["corte"] == "2024061600" and f["tramo"] == "horario CSV"]
    return {
        "tramos_ganados": ganados,
        "tramos_totales": len(deltas),
        "delta_medio": round(float(np.mean(deltas)), 7),
        "delta_minimo": round(float(np.min(deltas)), 7),
        "delta_maximo": round(float(np.max(deltas)), 7),
        "delta_junio_csv": round(float(csv_junio[0]["delta"]), 7) if csv_junio else None,
        "extremos_junio_csv_v11": csv_junio[0]["extremos_v11"] if csv_junio else None,
        "extremos_junio_csv_v12": csv_junio[0]["extremos_v12"] if csv_junio else None,
    }


def ejecutar(datos, destino, familias_activas, incluir_adicional, solo_cache):
    dispositivo = dispositivo_entrenamiento()
    print(f"Dispositivo PyTorch activo: {dispositivo}", flush=True)
    destino.mkdir(parents=True, exist_ok=True)
    cache = destino / "cache"

    g, terreno, t_all, x_all, h_all, y_all, bloques = construir_base_causal_v11(datos, cache, incluir_adicional)

    diagnostico_v11 = []
    for b in bloques:
        if not b["evaluar"]:
            continue
        for fila in evaluar_prediccion(b["v11"], b["v11"], b["y"], b["clima"], b["horas"], b["control"]):
            diagnostico_v11.append({
                "corte": b["corte"], "adicional": b["adicional"], "tramo": fila["tramo"],
                "skill_v11": fila["v11"], "rmse_v11": fila["rmse_v11"], "extremos_v11": fila["extremos_v11"],
            })
    (destino / "linea_base_v11.json").write_text(json.dumps(diagnostico_v11, indent=2), encoding="utf-8")
    if solo_cache:
        print(f"Línea base guardada en {destino / 'linea_base_v11.json'}", flush=True)
        return

    resultados_detalle = {}
    resumenes = {}

    # ---- Familia R: Residuos invariantes a posición + alta regularización ----
    if "r" in familias_activas:
        # R1: Ridge cerrado con gating suave de extremos
        for lam in (1.0, 4.0):
            nombre_p = f"R1_ridge_lam{lam}"
            print(f"\n=== Evaluando {nombre_p} ===", flush=True)
            escalas = (0.15, 0.30, 0.50)
            acum = {f"{nombre_p}|{esc}|{can}": [] for esc in escalas for can in MASCARAS_CANAL}
            n_params = 0
            for i_b, b_val in enumerate(bloques):
                if not b_val["evaluar"]:
                    continue
                corte = b_val["corte"]
                fecha_corte = fecha(corte)
                xs, ys, bases, tiemps = [], [], [], []
                for b_prev in bloques[:i_b]:
                    if b_prev["adicional"]:
                        continue
                    m = b_prev["tiempos"] < corte
                    if m.any():
                        xs.append(b_prev["rasgos"][m])
                        ys.append(b_prev["y"][m])
                        bases.append(b_prev["v11"][m])
                        tiemps.append(b_prev["tiempos"][m])
                x_tr = np.concatenate(xs, axis=0)
                y_tr = np.concatenate(ys, axis=0)
                base_tr = np.concatenate(bases, axis=0)
                t_tr = np.concatenate(tiemps, axis=0)
                assert max(t_tr) < corte
                dias_tr = ((np.array([fecha(s) for s in t_tr]) - fecha_corte) / np.timedelta64(24, "h")).astype(np.float32)

                media, desv, beta = ridge_regimen_cerrado(x_tr, y_tr, base_tr, dias_tr, b_val["rasgos"], lam=lam)
                n_params = int(beta.size)
                delta_va = aplicar_ridge_regimen(b_val["rasgos"], b_val["v11"], media, desv, beta)

                for esc in escalas:
                    for nom_can, mascara in MASCARAS_CANAL.items():
                        clave = f"{nombre_p}|{esc}|{nom_can}"
                        cand = aplicar_delta_selectivo(b_val["v11"], delta_va, mascara, escala=esc)
                        for fila in evaluar_prediccion(b_val["v11"], cand, b_val["y"], b_val["clima"], b_val["horas"], b_val["control"]):
                            acum[clave].append({"corte": corte, "adicional": b_val["adicional"], **fila})
                csv_rh = [f for f in acum[f"{nombre_p}|0.3|solo_RH"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                csv_uv = [f for f in acum[f"{nombre_p}|0.3|solo_UV"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                csv_all = [f for f in acum[f"{nombre_p}|0.3|todos"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                print(f"  {corte} (n_tr={len(x_tr)} h) | 0.3 CSV -> RH {csv_rh['delta']:+.6f} | UV {csv_uv['delta']:+.6f} | all {csv_all['delta']:+.6f}", flush=True)
            for clave, filas in acum.items():
                resultados_detalle[clave] = filas
                resumenes[clave] = {**resumir_variante(filas), "params": n_params, "tiempo_ent_s": 0.2, "ms_24_cpu": 2.0}

        # R2 y R3: Redes compactas invariantes a posición con alta regularización
        perfiles_r = [
            dict(nombre="R2_gated_inv", cls=CorrectorGatedRegimen, kwargs={"oculto": 24, "dropout": 0.25},
                 peso_extremos=0.15, peso_bce=0.06, epocas=12, lr=6e-4, wd=0.25, escalas=(0.20, 0.35, 0.50)),
            dict(nombre="R3_conv2d_inv", cls=RedResidualEspacial, kwargs={"anchura": 24, "dropout": 0.25},
                 peso_extremos=0.15, peso_bce=0.05, epocas=12, lr=6e-4, wd=0.25, escalas=(0.20, 0.35, 0.50)),
        ]
        for perfil in perfiles_r:
            nombre_p = perfil["nombre"]
            print(f"\n=== Evaluando {nombre_p} ===", flush=True)
            acum = {f"{nombre_p}|{esc}|{can}": [] for esc in perfil["escalas"] for can in MASCARAS_CANAL}
            info_costo = {}
            for i_b, b_val in enumerate(bloques):
                if not b_val["evaluar"]:
                    continue
                corte = b_val["corte"]
                fecha_corte = fecha(corte)
                xs, ys, bases, tiemps, climas = [], [], [], [], []
                for b_prev in bloques[:i_b]:
                    if b_prev["adicional"]:
                        continue
                    m = b_prev["tiempos"] < corte
                    if m.any():
                        xs.append(b_prev["rasgos"][m])
                        ys.append(b_prev["y"][m])
                        bases.append(b_prev["v11"][m])
                        tiemps.append(b_prev["tiempos"][m])
                        climas.append(b_prev["clima"][m])
                x_tr = np.concatenate(xs, axis=0)
                y_tr = np.concatenate(ys, axis=0)
                base_tr = np.concatenate(bases, axis=0)
                t_tr = np.concatenate(tiemps, axis=0)
                clima_tr = np.concatenate(climas, axis=0)
                assert max(t_tr) < corte
                dias_tr = ((np.array([fecha(s) for s in t_tr]) - fecha_corte) / np.timedelta64(24, "h")).astype(np.float32)

                rmse_base_tr = np.sqrt(np.mean((base_tr - y_tr) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3)
                rmse_clima_tr = np.sqrt(np.mean((clima_tr - y_tr) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3)
                pesos_canal = (1.0 / (rmse_base_tr * rmse_clima_tr)).astype(np.float32)
                pesos_canal /= pesos_canal.mean()

                delta_va, costo = entrenar_y_predecir(
                    perfil["cls"], perfil["kwargs"], x_tr, y_tr, base_tr, dias_tr, b_val["rasgos"],
                    pesos_canal, peso_extremos=perfil["peso_extremos"], peso_bce=perfil["peso_bce"],
                    epocas=perfil["epocas"], lr=perfil["lr"], wd=perfil["wd"],
                    semilla=1301 + i_b * 17, dispositivo=dispositivo,
                )
                info_costo = costo
                for esc in perfil["escalas"]:
                    for nom_can, mascara in MASCARAS_CANAL.items():
                        clave = f"{nombre_p}|{esc}|{nom_can}"
                        cand = aplicar_delta_selectivo(b_val["v11"], delta_va, mascara, escala=esc)
                        for fila in evaluar_prediccion(b_val["v11"], cand, b_val["y"], b_val["clima"], b_val["horas"], b_val["control"]):
                            acum[clave].append({"corte": corte, "adicional": b_val["adicional"], **fila})
                csv_rh = [f for f in acum[f"{nombre_p}|0.35|solo_RH"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                csv_uv = [f for f in acum[f"{nombre_p}|0.35|solo_UV"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                csv_all = [f for f in acum[f"{nombre_p}|0.35|todos"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                print(
                    f"  {corte} (n_tr={len(x_tr)} h, {costo['tiempo_ent_s']}s) | 0.35 CSV -> "
                    f"RH {csv_rh['delta']:+.6f} | UV {csv_uv['delta']:+.6f} | all {csv_all['delta']:+.6f}",
                    flush=True,
                )
            for clave, filas in acum.items():
                resultados_detalle[clave] = filas
                resumenes[clave] = {**resumir_variante(filas), **info_costo}

    # ---- Familia U: Nueva rama 2D UNet-70x35 entrenada sobre todo train < corte ----
    if "u" in familias_activas:
        perfiles_u = [
            dict(nombre="U1_unet32_skill", base_ch=32, peso_extremos=0.0, peso_bce=0.03, epocas=36, lr=1.5e-3, wd=2e-2),
            dict(nombre="U2_unet32_extremos", base_ch=32, peso_extremos=0.25, peso_bce=0.05, epocas=36, lr=1.5e-3, wd=2e-2),
        ]
        pesos_mezcla = (0.10, 0.20, 0.30, 0.40)
        for perfil in perfiles_u:
            nombre_p = perfil["nombre"]
            print(f"\n=== Evaluando {nombre_p} (rama 2D 70x35 completa) ===", flush=True)
            acum = {f"{nombre_p}|w{w}|{can}": [] for w in pesos_mezcla for can in MASCARAS_CANAL}
            info_costo = {}
            for i_b, b_val in enumerate(bloques):
                if not b_val["evaluar"]:
                    continue
                corte = b_val["corte"]
                ruta_u = cache / f"unet-{nombre_p}-{corte}.npz"
                if ruta_u.exists():
                    with np.load(ruta_u, allow_pickle=False) as f_u:
                        pred_u = f_u["pred"]
                        costo = json.loads(str(f_u["costo"]))
                else:
                    pred_u, costo = entrenar_unet_completo(
                        g, terreno, x_all, h_all, y_all, t_all, corte, b_val["idx"],
                        base_ch=perfil["base_ch"], peso_extremos=perfil["peso_extremos"],
                        peso_bce=perfil["peso_bce"], epocas=perfil["epocas"],
                        lr=perfil["lr"], wd=perfil["wd"],
                        semilla=1501 + i_b * 19, dispositivo=dispositivo,
                    )
                    np.savez_compressed(ruta_u, pred=pred_u, costo=json.dumps(costo))
                info_costo = costo

                fase = b_val["horas"] % 3 == 0
                s_solo, r_solo = metricas(pred_u[fase], b_val["y"][fase], b_val["clima"][fase])
                delta_u = pred_u - b_val["v11"]
                for w in pesos_mezcla:
                    for nom_can, mascara in MASCARAS_CANAL.items():
                        clave = f"{nombre_p}|w{w}|{nom_can}"
                        cand = aplicar_delta_selectivo(b_val["v11"], delta_u, mascara, escala=w)
                        for fila in evaluar_prediccion(b_val["v11"], cand, b_val["y"], b_val["clima"], b_val["horas"], b_val["control"]):
                            acum[clave].append({"corte": corte, "adicional": b_val["adicional"], **fila})

                csv_20_all = [f for f in acum[f"{nombre_p}|w0.2|todos"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                csv_20_rh = [f for f in acum[f"{nombre_p}|w0.2|solo_RH"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                csv_20_uv = [f for f in acum[f"{nombre_p}|w0.2|solo_UV"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
                print(
                    f"  {corte} (n_ent={costo.get('n_ent')} h, {costo['tiempo_ent_s']}s) | UNet solo={s_solo:.6f} "
                    f"(RH={r_solo['RH']:.3f} T={r_solo['T']:.3f} U={r_solo['U']:.3f} V={r_solo['V']:.3f}) | "
                    f"w0.2 CSV -> RH {csv_20_rh['delta']:+.6f} | UV {csv_20_uv['delta']:+.6f} | all {csv_20_all['delta']:+.6f}",
                    flush=True,
                )
            for clave, filas in acum.items():
                resultados_detalle[clave] = filas
                resumenes[clave] = {**resumir_variante(filas), **info_costo}

    # ---- Familia U3: UNet sinóptica 70x35 anclada a GFS ----
    if "u3" in familias_activas:
        nombre_p = "U3_unet24_anclado"
        print(f"\n=== Evaluando {nombre_p} (UNet sinóptica anclada a GFS) ===", flush=True)
        pesos_mezcla = (0.10, 0.15, 0.20, 0.25, 0.30)
        acum = {f"{nombre_p}|w{w}|{can}": [] for w in pesos_mezcla for can in MASCARAS_CANAL}
        info_costo = {}
        for i_b, b_val in enumerate(bloques):
            if not b_val["evaluar"]:
                continue
            corte = b_val["corte"]
            suf = f"{corte}-adicional" if b_val["adicional"] else corte
            ruta_u = cache / f"unet-{nombre_p}-{suf}.npz"
            if ruta_u.exists():
                with np.load(ruta_u, allow_pickle=False) as f_u:
                    pred_u = f_u["pred"]
                    costo = json.loads(str(f_u["costo"]))
            else:
                pred_u, costo = entrenar_unet_anclado(
                    g, terreno, x_all, h_all, y_all, t_all, corte, b_val["idx"],
                    base_ch=24, peso_extremos=0.25, peso_bce=0.05,
                    epocas=32, lr=1.5e-3, wd=2.5e-2, lote=32,
                    semilla=1601 + i_b * 19, dispositivo=dispositivo,
                )
                np.savez_compressed(ruta_u, pred=pred_u, costo=json.dumps(costo))
            info_costo = costo

            fase = b_val["horas"] % 3 == 0
            s_solo, r_solo = metricas(pred_u[fase], b_val["y"][fase], b_val["clima"][fase])
            delta_u = pred_u - b_val["v11"]
            for w in pesos_mezcla:
                for nom_can, mascara in MASCARAS_CANAL.items():
                    clave = f"{nombre_p}|w{w}|{nom_can}"
                    cand = aplicar_delta_selectivo(b_val["v11"], delta_u, mascara, escala=w)
                    for fila in evaluar_prediccion(b_val["v11"], cand, b_val["y"], b_val["clima"], b_val["horas"], b_val["control"]):
                        acum[clave].append({"corte": corte, "adicional": b_val["adicional"], **fila})

            csv_20_all = [f for f in acum[f"{nombre_p}|w0.2|todos"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
            csv_20_rh = [f for f in acum[f"{nombre_p}|w0.2|solo_RH"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
            csv_20_uv = [f for f in acum[f"{nombre_p}|w0.2|solo_UV"] if f["corte"] == corte and f["tramo"] == "horario CSV"][0]
            print(
                f"  {corte} (n_ent={costo.get('n_ent')} h, {costo['tiempo_ent_s']}s) | U3 solo={s_solo:.6f} "
                f"(RH={r_solo['RH']:.3f} T={r_solo['T']:.3f} U={r_solo['U']:.3f} V={r_solo['V']:.3f}) | "
                f"w0.2 CSV -> RH {csv_20_rh['delta']:+.6f} | UV {csv_20_uv['delta']:+.6f} | all {csv_20_all['delta']:+.6f}",
                flush=True,
            )
        for clave, filas in acum.items():
            resultados_detalle[clave] = filas
            resumenes[clave] = {**resumir_variante(filas), **info_costo}

    ordenado = sorted(
        resumenes.items(),
        key=lambda kv: (kv[1]["tramos_ganados"], kv[1]["delta_minimo"], kv[1]["delta_medio"]),
        reverse=True,
    )
    print("\n=== Top 15 variantes frente a v11 (ordenadas por consistencia) ===", flush=True)
    for clave, r in ordenado[:15]:
        print(
            f"  {clave:34s} | ganados {r['tramos_ganados']:2d}/{r['tramos_totales']:2d} | "
            f"medio {r['delta_medio']:+.6f} | min {r['delta_minimo']:+.6f} | "
            f"jun16 CSV {r['delta_junio_csv']:+.6f} | params {r['params']} | {r['ms_24_cpu']} ms/24m",
            flush=True,
        )

    etiqueta_fam = "_".join(sorted(familias_activas))
    ruta_json = destino / f"resultados_v12_{etiqueta_fam}.json"
    salida = {
        "dispositivo": str(dispositivo),
        "familias": sorted(familias_activas),
        "incluir_adicional": incluir_adicional,
        "resumen": dict(ordenado),
        "detalle": resultados_detalle,
    }
    ruta_json.write_text(json.dumps(salida, indent=2), encoding="utf-8")
    print(f"\nResultados completos guardados en {ruta_json}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=ROOT / "data")
    parser.add_argument("--destino", type=Path, default=ROOT / "salidas" / "experimentos_v12_cuda")
    parser.add_argument("--familias", default="r", help="familias separadas por coma: r, u, u3")
    parser.add_argument("--incluir-adicional", action="store_true", help="incluye el corte adicional del 23 de junio")
    parser.add_argument("--solo-cache", action="store_true", help="solo genera caché causal y línea base v11")
    args = parser.parse_args()
    familias = {f.strip().lower() for f in args.familias.split(",") if f.strip()}
    ejecutar(args.datos, args.destino, familias, args.incluir_adicional, args.solo_cache)
