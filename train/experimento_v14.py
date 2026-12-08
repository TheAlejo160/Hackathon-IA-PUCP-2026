"""Experimento causal hacia Cordillera v14 frente a v11 (0.49273) y v13 (0.49978).

Incorpora dos ramas nuevas estrictamente causales dentro del contrato (3, 17, 13, 4):
1. M1_analog_neural: atención diferenciable sobre memoria histórica WRF con máscara |dt| >= 48 h.
2. U5_geo_multiescala: UNet 70x35 con proyección geográfica exacta 17x13 -> 70x35
   (grilla.vecinos/coeficientes, corrigiendo orientación Norte-Sur), modulación FiLM
   sinóptica, cabeza física dual RH/Magnus y EMA.

Reutiliza en solo lectura los cachés de v12 y v13 y escribe en salidas/experimentos_v14_cuda/.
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
from train.aprender_afinidad import base_espacial
from train.calibrar_residuos import CORTES, cargar, fecha
from train.cnn_regional import dispositivo_entrenamiento, preparar_entrenamiento
from train.estructuras_aprendizaje import HistorialEnlazado
from train.experimento_v13 import (
    BloqueSE,
    construir_entradas_downscaler,
    diagnosticar_extremos,
    interpolar_paso,
    rasgos_sinopticos_18,
    soft_clamp_rh,
)
from train.mejorar import metricas
from train.probar_moe import VENTANAS, obtener_mapas
from train.sectorizar import FIN_OFICIAL

PESO_V13_U2 = np.array([0.04, 0.08, 0.08, 0.08], dtype=np.float32)
PESO_V13_U3 = np.array([0.08, 0.12, 0.12, 0.12], dtype=np.float32)
PESO_V13_U4 = np.array([0.14, 0.14, 0.14, 0.14], dtype=np.float32)


def rasgos_sinopticos_26(x):
    """Entrada sinóptica (N, 26, 17, 13): 18 rasgos base + gradientes espaciales (dy, dx) de t."""
    base18 = rasgos_sinopticos_18(x)  # (N, 18, 17, 13)
    act = x[:, 2]  # (N, 17, 13, 4)
    gy, gx = np.gradient(act, axis=(1, 2))
    esc = np.array([10.0, 2.0, 2.5, 2.5], dtype=np.float32)
    grad = np.concatenate((gy / esc, gx / esc), axis=-1).transpose(0, 3, 1, 2).astype(np.float32)
    return np.concatenate((base18, grad), axis=1)


def construir_entradas_u5(grilla, terreno, x, h, base_anclada, anom_gfs):
    """Entradas finas para U5: base de downscaler + aceleración temporal GFS + anomalía GFS."""
    base_in = construir_entradas_downscaler(grilla, terreno, x, h, base_anclada)  # (N, C, 70, 35)
    n = len(h)
    alto, ancho = grilla.forma
    g0 = interpolar_paso(grilla, x[:, 0])
    g1 = interpolar_paso(grilla, x[:, 1])
    g2 = interpolar_paso(grilla, x[:, 2])
    acel = (g2 - 2.0 * g1 + g0) / np.array([10.0, 2.5, 2.0, 2.0], dtype=np.float32)
    an_n = anom_gfs / np.array([20.0, 5.0, 3.5, 3.5], dtype=np.float32)
    extra = np.concatenate((acel, an_n), axis=-1).reshape(n, alto, ancho, 8).transpose(0, 3, 1, 2).astype(np.float32)
    return np.concatenate((base_in, extra), axis=1)


# ============================================================================
# Familia M1: Recuperador Neuronal Diferenciable de Análogos WRF
# ============================================================================

class RecuperadorAnalogosNeural(nn.Module):
    """Codifica GFS 17x13 en 4 espacios de similitud (uno por variable) + atención horaria."""
    def __init__(self, in_ch=26, emb_dim=64, dropout=0.15):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, padding=2, dilation=2), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        # Pooling espacial por cuadrantes 2x2 + global = 5*64 = 320 + 4 ciclo horario = 324
        self.proy = nn.ModuleList([
            nn.Sequential(
                nn.Linear(324, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(128, emb_dim),
            )
            for _ in range(4)
        ])
        # Parámetros aprendibles por variable: temperatura de similitud, agudeza horaria y recencia
        self.log_temp = nn.Parameter(torch.full((4,), float(np.log(8.0))))
        self.log_hora = nn.Parameter(torch.full((4,), float(np.log(2.5))))
        self.log_rec = nn.Parameter(torch.full((4,), float(np.log(0.015))))

    def codificar(self, x_sin, ciclo_h):
        h = self.enc(x_sin)  # (N, 64, 17, 13)
        g_mean = h.mean(dim=(2, 3))
        q1 = h[:, :, :8, :6].mean(dim=(2, 3))
        q2 = h[:, :, :8, 6:].mean(dim=(2, 3))
        q3 = h[:, :, 8:, :6].mean(dim=(2, 3))
        q4 = h[:, :, 8:, 6:].mean(dim=(2, 3))
        feat = torch.cat((g_mean, q1, q2, q3, q4, ciclo_h), dim=1)
        embs = [F.normalize(p(feat), dim=-1) for p in self.proy]
        return torch.stack(embs, dim=0)  # (4, N, D)

    def forward(self, emb_q, h_q, emb_k, h_k, dias_k, mem_coef, mascara_excluir=None):
        # emb_q: (4, B, D), emb_k: (4, M, D), mem_coef: (4, M, R)
        temp = torch.exp(self.log_temp).clamp(1.0, 40.0).view(4, 1, 1)
        ag_h = torch.exp(self.log_hora).clamp(0.1, 15.0).view(4, 1, 1)
        rec_c = torch.exp(self.log_rec).clamp(1e-4, 0.10).view(4, 1, 1)

        sim = torch.bmm(emb_q, emb_k.transpose(1, 2))  # (4, B, M)
        fase = (torch.cos((h_q[:, None] - h_k[None, :]) * (np.pi / 12.0)) - 1.0)[None]  # (1, B, M)
        rec = dias_k[None, None, :]  # negativo (<= 0), más reciente = 0
        logits = temp * sim + ag_h * fase + rec_c * rec
        if mascara_excluir is not None:
            logits = logits.masked_fill(mascara_excluir[None], -1e9)
        pesos = torch.softmax(logits, dim=-1)
        return torch.bmm(pesos, mem_coef)  # (4, B, R)


def entrenar_m1_analogos(grilla, x_all, h_all, y_all, t_all, corte, idx_val,
                         *, rango=144, epocas=45, lr=1.2e-3, wd=3e-2, lote=64, semilla=1801, dispositivo=None):
    """Entrena M1_analog_neural estrictamente sobre t < corte con máscara |dt| >= 48 h."""
    if dispositivo is None:
        dispositivo = dispositivo_entrenamiento()
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < corte)
    assert max(t_all[ent]) < min(t_all[idx_val]), f"Fuga temporal en M1 para {corte}"
    fechas_ent = np.array([fecha(s) for s in t_all[ent]])
    dias = ((fechas_ent - fecha(corte)) / np.timedelta64(24, "h")).astype(np.float32)
    horas_abs = ((fechas_ent - fechas_ent[0]) / np.timedelta64(1, "h")).astype(np.float32)

    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    gfs_val = interpolar_paso(grilla, x_all[idx_val, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)])
    anom_gfs_ent = gfs_ent - clima_gfs[h_all[ent]]
    anom_gfs_val = gfs_val - clima_gfs[h_all[idx_val]]

    desajuste_ent = y_all[ent] - anom_gfs_ent
    foco = np.flatnonzero(dias >= -42.0)
    if len(foco) < 240:
        foco = np.arange(len(ent))
    clima_des = np.stack([
        desajuste_ent[foco[h_all[ent][foco] == k]].mean(0) if (h_all[ent][foco] == k).any()
        else desajuste_ent[h_all[ent] == k].mean(0) for k in range(24)
    ])
    clima_base = np.stack([y_all[ent[h_all[ent] == k]].mean(0) for k in range(24)])

    residuo_ent = (desajuste_ent - clima_des[h_all[ent]]).astype(np.float32)
    esc_error = np.sqrt(np.mean(residuo_ent[foco] ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    ref_clima = np.sqrt(np.mean((y_all[ent] - clima_base[h_all[ent]]) ** 2, axis=(0, 1), dtype=np.float64)).clip(1e-3).astype(np.float32)
    peso_ch = ((esc_error / ref_clima) ** 2).astype(np.float32)
    peso_ch /= peso_ch.mean()

    # Proyección SVD por canal para memoria compacta y rápida en GPU
    bases, coefs = [], []
    for c in range(4):
        campo = (residuo_ent[..., c] / esc_error[c]).astype(np.float32)  # (N_ent, 2450)
        b = base_espacial(campo, rango=rango).astype(np.float32)  # (R, 2450)
        bases.append(b)
        coefs.append((campo @ b.T).astype(np.float32))  # (N_ent, R)
    bases_np = np.stack(bases, axis=0)  # (4, R, 2450)
    coefs_np = np.stack(coefs, axis=0)  # (4, N_ent, R)

    g_tr_raw = rasgos_sinopticos_26(x_all[ent])
    g_va_raw = rasgos_sinopticos_26(x_all[idx_val])
    gm = g_tr_raw.mean(axis=(0, 2, 3), keepdims=True)
    gs = g_tr_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    g_tr_n = np.clip((g_tr_raw - gm) / gs, -6.0, 6.0).astype(np.float32)
    g_va_n = np.clip((g_va_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

    def ciclo_mat(hv):
        ang = hv.astype(np.float32) * np.float32(np.pi / 12.0)
        return np.stack((np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)), axis=-1)

    t_g_tr = torch.from_numpy(g_tr_n).to(dispositivo)
    t_c_tr = torch.from_numpy(ciclo_mat(h_all[ent])).to(dispositivo)
    t_h_tr = torch.from_numpy(h_all[ent].astype(np.float32)).to(dispositivo)
    t_dias = torch.from_numpy(dias).to(dispositivo)
    t_mem = torch.from_numpy(coefs_np).to(dispositivo)
    t_w_ch = torch.from_numpy(peso_ch).view(4, 1, 1).to(dispositivo)
    t_wt = torch.from_numpy((np.exp(dias / 38.0).clip(0.20, 1.0)).astype(np.float32)).to(dispositivo)
    t_wt = t_wt / t_wt.mean()

    # Máscara booleana de exclusión |dt| < 48 h para entrenamiento leave-window-out
    excl_full = torch.from_numpy(np.abs(horas_abs[:, None] - horas_abs[None, :]) < 48.0).to(dispositivo)

    modelo = RecuperadorAnalogosNeural(in_ch=g_tr_n.shape[1], emb_dim=64, dropout=0.15).to(dispositivo)
    modelo_ema = copy.deepcopy(modelo).eval()
    n_params = sum(p.numel() for p in modelo.parameters())
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    pasos = max(1, (len(ent) + lote - 1) // lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epocas, steps_per_epoch=pasos)

    t0 = perf_counter()
    paso_g = 0
    for _ in range(epocas):
        modelo.train()
        # Recalcula embeddings clave en cada época por bloques (con gradiente en los queries)
        orden = rng.permutation(len(ent))
        for inicio in range(0, len(orden), lote):
            idx_np = orden[inicio:inicio + lote]
            idx = torch.as_tensor(idx_np, device=dispositivo)
            opt.zero_grad(set_to_none=True)
            # Codifica toda la memoria en modo eval sin grad o con grad en un subconjunto:
            # para mantener gradiente exacto en queries y claves, muestreamos hasta 1024 claves por paso
            k_size = min(1024, len(ent))
            k_idx = torch.as_tensor(rng.choice(len(ent), size=k_size, replace=False), device=dispositivo)
            emb_q = modelo.codificar(t_g_tr[idx], t_c_tr[idx])
            emb_k = modelo.codificar(t_g_tr[k_idx], t_c_tr[k_idx])
            mask = excl_full[idx][:, k_idx]
            pred_c = modelo(emb_q, t_h_tr[idx], emb_k, t_h_tr[k_idx], t_dias[k_idx], t_mem[:, k_idx], mask)
            err2 = (pred_c - t_mem[:, idx]).square() * t_w_ch
            loss = (err2.mean(dim=-1) * t_wt[idx][None, :]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()
            paso_g += 1
            d_ema = min(0.99, (1.0 + paso_g) / (10.0 + paso_g))
            with torch.no_grad():
                for pe, pc in zip(modelo_ema.parameters(), modelo.parameters()):
                    pe.mul_(d_ema).add_(pc, alpha=1.0 - d_ema)
    tiempo_ent = perf_counter() - t0

    # Inferencia exacta contra TODA la memoria histórica t < corte
    modelo_ema.eval()
    with torch.no_grad():
        emb_mem = []
        for i in range(0, len(ent), 128):
            emb_mem.append(modelo_ema.codificar(t_g_tr[i:i + 128], t_c_tr[i:i + 128]))
        emb_k_all = torch.cat(emb_mem, dim=1)  # (4, N_ent, D)

        t_g_va = torch.from_numpy(g_va_n).to(dispositivo)
        t_c_va = torch.from_numpy(ciclo_mat(h_all[idx_val])).to(dispositivo)
        t_h_va = torch.from_numpy(h_all[idx_val].astype(np.float32)).to(dispositivo)
        pred_coefs = []
        for i in range(0, len(idx_val), 64):
            eq = modelo_ema.codificar(t_g_va[i:i + 64], t_c_va[i:i + 64])
            pc = modelo_ema(eq, t_h_va[i:i + 64], emb_k_all, t_h_tr, t_dias, t_mem, None)
            pred_coefs.append(pc.cpu().numpy())
        pred_c_np = np.concatenate(pred_coefs, axis=1)  # (4, N_val, R)

    res_va = np.stack([(pred_c_np[c] @ bases_np[c]) * esc_error[c] for c in range(4)], axis=-1)
    pred_va = clima_des[h_all[idx_val]] + anom_gfs_val + res_va
    pred_va[..., 0] = np.clip(pred_va[..., 0], 0.0, 100.0)
    return pred_va.astype(np.float32), dict(params=n_params, tiempo_ent_s=round(tiempo_ent, 2), n_ent=len(ent))


# ============================================================================
# Familia U5: UNet Geográficamente Alineada + FiLM + Cabeza Física Dual RH/Magnus
# ============================================================================

class BloqueSEFiLM(nn.Module):
    def __init__(self, c_in, c_out, dim_cond, dropout=0.06):
        super().__init__()
        self.base = BloqueSE(c_in, c_out, dropout=dropout)
        self.film = nn.Linear(dim_cond, c_out * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond):
        h = self.base(x)
        gb = self.film(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return h * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta


class UNetGeoMultiescala(nn.Module):
    """U5: proyección geográfica exacta 17x13 -> 70x35 + FiLM sinóptico + cabeza dual RH/Magnus."""
    def __init__(self, grilla, canales_finos, base=32, base_sin=48, dim_micro=8, dropout=0.08):
        super().__init__()
        self.forma = grilla.forma
        self.register_buffer("vecinos", torch.from_numpy(grilla.vecinos.astype(np.int64)), persistent=False)
        self.register_buffer("coeficientes", torch.from_numpy(grilla.coeficientes.astype(np.float32)), persistent=False)

        self.microclima = nn.Parameter(torch.zeros(1, dim_micro, self.forma[0], self.forma[1]))
        nn.init.normal_(self.microclima, std=0.05)

        # Codificador sinóptico 17x13 (26 canales -> 48 canales) con residuo dilatado
        self.sin_in = nn.Sequential(
            nn.Conv2d(26, base_sin, 3, padding=1), nn.GroupNorm(8, base_sin), nn.SiLU(),
        )
        self.sin_b1 = BloqueSE(base_sin, base_sin, dropout=dropout * 0.5)
        self.sin_dil = nn.Sequential(
            nn.Conv2d(base_sin, base_sin, 3, padding=2, dilation=2), nn.GroupNorm(8, base_sin), nn.SiLU(),
            nn.Conv2d(base_sin, base_sin, 3, padding=1), nn.GroupNorm(8, base_sin), nn.SiLU(),
        )
        # Compresión proyectada a 70x35 (48 -> 24 canales alineados geográficamente)
        self.sin_proj = nn.Sequential(
            nn.Conv2d(base_sin, 24, 1), nn.GroupNorm(6, 24), nn.SiLU(),
        )

        # Vector de condicionamiento sinóptico global FiLM: [mean, std, max] (3*48) + 4 ciclo horario
        dim_cond = 64
        self.cond_mlp = nn.Sequential(
            nn.Linear(base_sin * 3 + 4, 96), nn.SiLU(),
            nn.Linear(96, dim_cond), nn.SiLU(),
        )

        self.e1 = BloqueSEFiLM(canales_finos + dim_micro + 24, base, dim_cond, dropout=dropout * 0.5)
        self.e2 = BloqueSEFiLM(base + 24, base * 2, dim_cond, dropout=dropout)
        self.cuello = BloqueSEFiLM(base * 2 + 24, base * 3, dim_cond, dropout=dropout)
        self.d2 = BloqueSEFiLM(base * 3 + base * 2, base * 2, dim_cond, dropout=dropout)
        self.d1 = BloqueSEFiLM(base * 2 + base, base, dim_cond, dropout=dropout * 0.5)

        # Salida de 6 canales: [anom_RH, anom_T, anom_U, anom_V, anom_dd_magnus, gate_rh]
        self.salida = nn.Conv2d(base, 6, 1)
        self.regimen = nn.Conv2d(base, 3, 1)

    def _proyectar_geo(self, sin_map):
        # sin_map: (B, C, 17, 13) -> (B, C, 70, 35) con orientación Sur->Norte y lat/lon exactos
        bsz, ch, _, _ = sin_map.shape
        plano = sin_map.flatten(2)  # (B, C, 221)
        interp = (
            plano[:, :, self.vecinos[0]] * self.coeficientes[0]
            + plano[:, :, self.vecinos[1]] * self.coeficientes[1]
            + plano[:, :, self.vecinos[2]] * self.coeficientes[2]
            + plano[:, :, self.vecinos[3]] * self.coeficientes[3]
        )
        return interp.view(bsz, ch, self.forma[0], self.forma[1])

    def forward(self, x_fino, x_sin, ciclo_h):
        s = self.sin_b1(self.sin_in(x_sin))
        s = s + self.sin_dil(s)  # (B, 48, 17, 13)

        # Contexto sinóptico global FiLM
        s_mean = s.mean(dim=(2, 3))
        s_std = s.std(dim=(2, 3), unbiased=False)
        s_max = s.amax(dim=(2, 3))
        cond = self.cond_mlp(torch.cat((s_mean, s_std, s_max, ciclo_h), dim=1))

        # Proyección geográfica exacta 17x13 -> 70x35 (y sus escalas 35x17 y 17x8)
        g_70 = self.sin_proj(self._proyectar_geo(s))
        g_35 = F.avg_pool2d(g_70, 2)
        g_17 = F.avg_pool2d(g_35, 2)

        micro = self.microclima.expand(x_fino.shape[0], -1, -1, -1)
        f1 = self.e1(torch.cat((x_fino, micro, g_70), dim=1), cond)
        f2 = self.e2(torch.cat((F.avg_pool2d(f1, 2), g_35), dim=1), cond)
        b = self.cuello(torch.cat((F.avg_pool2d(f2, 2), g_17), dim=1), cond)

        u2 = F.interpolate(b, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat((u2, f2), dim=1), cond)
        u1 = F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.d1(torch.cat((u1, f1), dim=1), cond)
        return self.salida(u1), self.regimen(u1)


def reconstruir_fisico_u5(raw6, base_anclada, esc_t):
    """Combina RH directa (techo suave) con RH física Magnus desde depresión de punto de rocío."""
    anom4 = raw6[:, :4]
    pred_cruda = base_anclada + anom4 * esc_t
    rh_dir = soft_clamp_rh(pred_cruda[:, 0:1])
    t_pred = pred_cruda[:, 1:2]

    # Depresión de punto de rocío base aproximada desde base_anclada RH y T
    t_c = (t_pred - 273.15).clamp(-35.0, 45.0)
    rh_b = base_anclada[:, 0:1].clamp(2.0, 100.0)
    gamma_b = torch.log(rh_b / 100.0) + 17.67 * t_c / (t_c + 243.5)
    td_b = 243.5 * gamma_b / (17.67 - gamma_b).clamp(min=1.0)
    dd_base = (t_c - td_b).clamp(0.0, 35.0)

    dd = F.softplus(dd_base + raw6[:, 4:5] * 4.0, beta=1.5).clamp(0.0, 45.0)
    denom = ((t_c + 243.5) * (t_c - dd + 243.5)).clamp(min=100.0)
    rh_magnus = 100.0 * torch.exp((-17.67 * 243.5 * dd / denom).clamp(-10.0, 0.0))

    gate = torch.sigmoid(raw6[:, 5:6])
    rh_final = (1.0 - gate) * rh_dir + gate * rh_magnus
    return torch.cat((rh_final, t_pred, pred_cruda[:, 2:4]), dim=1)


def entrenar_u5_geo(grilla, terreno, x_all, h_all, y_all, t_all, corte, idx_val,
                    *, base_ch=32, base_sin=48, peso_sat=0.55, peso_seco=0.35, peso_viento=0.45,
                    peso_rapidez=0.15, peso_bce=0.05, ema_decay=0.992,
                    epocas=40, lr=1.3e-3, wd=2.5e-2, lote=32, semilla=1901, dispositivo=None):
    """Entrena U5_geo_multiescala estrictamente sobre t < corte."""
    if dispositivo is None:
        dispositivo = dispositivo_entrenamiento()
    preparar_entrenamiento(dispositivo, semilla)
    rng = np.random.default_rng(semilla)

    ent = np.flatnonzero(t_all < corte)
    assert max(t_all[ent]) < min(t_all[idx_val]), f"Fuga temporal en U5 para {corte}"
    dias = ((np.array([fecha(s) for s in t_all[ent]]) - fecha(corte)) / np.timedelta64(24, "h")).astype(np.float32)

    gfs_ent = interpolar_paso(grilla, x_all[ent, 2])
    gfs_val = interpolar_paso(grilla, x_all[idx_val, 2])
    clima_gfs = np.stack([gfs_ent[h_all[ent] == k].mean(0) for k in range(24)])
    anom_gfs_ent = (gfs_ent - clima_gfs[h_all[ent]]).astype(np.float32)
    anom_gfs_val = (gfs_val - clima_gfs[h_all[idx_val]]).astype(np.float32)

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

    x_tr = construir_entradas_u5(grilla, terreno, x_all[ent], h_all[ent], base_anclada_ent, anom_gfs_ent)
    x_va = construir_entradas_u5(grilla, terreno, x_all[idx_val], h_all[idx_val], base_anclada_val, anom_gfs_val)
    media = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    desv = x_tr.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    x_tr_n = np.clip((x_tr - media) / desv, -6.0, 6.0).astype(np.float32)
    x_va_n = np.clip((x_va - media) / desv, -6.0, 6.0).astype(np.float32)

    g_tr_raw = rasgos_sinopticos_26(x_all[ent])
    g_va_raw = rasgos_sinopticos_26(x_all[idx_val])
    gm = g_tr_raw.mean(axis=(0, 2, 3), keepdims=True)
    gs = g_tr_raw.std(axis=(0, 2, 3), keepdims=True).clip(1e-4)
    g_tr_n = np.clip((g_tr_raw - gm) / gs, -6.0, 6.0).astype(np.float32)
    g_va_n = np.clip((g_va_raw - gm) / gs, -6.0, 6.0).astype(np.float32)

    def ciclo_mat(hv):
        ang = hv.astype(np.float32) * np.float32(np.pi / 12.0)
        return np.stack((np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)), axis=-1)

    c_tr = ciclo_mat(h_all[ent])
    c_va = ciclo_mat(h_all[idx_val])

    alto, ancho = grilla.forma
    y_tr_2d = y_all[ent].reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    base_tr_2d = base_anclada_ent.reshape(len(ent), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)
    base_va_2d = base_anclada_val.reshape(len(idx_val), alto, ancho, 4).transpose(0, 3, 1, 2).astype(np.float32)

    reg_tr = np.stack((
        (y_tr_2d[:, 0] < 30.0).astype(np.float32),
        (y_tr_2d[:, 0] >= 90.0).astype(np.float32),
        (np.hypot(y_tr_2d[:, 2], y_tr_2d[:, 3]) >= 8.0).astype(np.float32),
    ), axis=1)

    w_tiempo = np.exp(dias / 38.0).clip(0.20, 1.0).astype(np.float32)
    w_tiempo /= w_tiempo.mean()

    modelo = UNetGeoMultiescala(grilla, x_tr.shape[1], base=base_ch, base_sin=base_sin, dim_micro=8, dropout=0.08).to(dispositivo)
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
    t_y = torch.from_numpy(y_tr_2d).to(dispositivo)
    t_base = torch.from_numpy(base_tr_2d).to(dispositivo)
    t_reg = torch.from_numpy(reg_tr).to(dispositivo)
    t_wt = torch.from_numpy(w_tiempo).view(-1, 1, 1, 1).to(dispositivo)

    t0 = perf_counter()
    modelo.train()
    paso_g = 0
    for _ in range(epocas):
        orden = rng.permutation(len(x_tr_n))
        for inicio in range(0, len(orden), lote):
            idx = torch.as_tensor(orden[inicio:inicio + lote], device=dispositivo)
            xb, gb, cb, yb, bb, rb, wb = t_x[idx], t_g[idx], t_c[idx], t_y[idx], t_base[idx], t_reg[idx], t_wt[idx]
            opt.zero_grad(set_to_none=True)
            raw6, logits = modelo(xb, gb, cb)
            pred_fis = reconstruir_fisico_u5(raw6, bb, esc_t)

            err2 = ((pred_fis - yb) / esc_t).square() * w_ch_t
            ext_rh = 1.0 + peso_seco * rb[:, 0:1] + peso_sat * rb[:, 1:2]
            ext_uv = 1.0 + peso_viento * rb[:, 2:3]
            w_ext = torch.cat((ext_rh, torch.ones_like(ext_rh), ext_uv, ext_uv), dim=1)
            loss_reg = (err2 * w_ext * wb).mean()

            rap_p = torch.sqrt(pred_fis[:, 2:3].square() + pred_fis[:, 3:4].square() + 1e-4)
            rap_y = torch.sqrt(yb[:, 2:3].square() + yb[:, 3:4].square() + 1e-4)
            loss_rap = (((rap_p - rap_y) / esc_rap).square() * ext_uv * wb).mean() * w_rap_norm
            loss_bce = (F.binary_cross_entropy_with_logits(logits, rb, reduction="none") * wb).mean()
            loss = loss_reg + peso_rapidez * loss_rap + peso_bce * loss_bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 2.0)
            opt.step()
            sched.step()

            paso_g += 1
            d_ema = min(ema_decay, (1.0 + paso_g) / (10.0 + paso_g))
            with torch.no_grad():
                for pe, pc in zip(modelo_ema.parameters(), modelo.parameters()):
                    pe.mul_(d_ema).add_(pc, alpha=1.0 - d_ema)
    tiempo_ent = perf_counter() - t0

    modelo_ema.eval()
    preds = []
    with torch.no_grad():
        for inicio in range(0, len(x_va_n), 48):
            xb = torch.from_numpy(x_va_n[inicio:inicio + 48]).to(dispositivo)
            gb = torch.from_numpy(g_va_n[inicio:inicio + 48]).to(dispositivo)
            cb = torch.from_numpy(c_va[inicio:inicio + 48]).to(dispositivo)
            bb = torch.from_numpy(base_va_2d[inicio:inicio + 48]).to(dispositivo)
            raw6, _ = modelo_ema(xb, gb, cb)
            pf = reconstruir_fisico_u5(raw6, bb, esc_t)
            preds.append(pf.cpu().numpy())
    pred_va = np.concatenate(preds, axis=0).transpose(0, 2, 3, 1).reshape(len(x_va_n), alto * ancho, 4)
    pred_va[..., 0] = np.clip(pred_va[..., 0], 0.0, 100.0)

    modelo_cpu = modelo_ema.to("cpu").eval()
    mx = torch.from_numpy(x_va_n[:min(24, len(x_va_n))])
    mg = torch.from_numpy(g_va_n[:min(24, len(g_va_n))])
    mc = torch.from_numpy(c_va[:min(24, len(c_va))])
    with torch.no_grad():
        _ = modelo_cpu(mx, mg, mc)
        t_inf = perf_counter()
        for _ in range(5):
            _ = modelo_cpu(mx, mg, mc)
        ms_24_cpu = (perf_counter() - t_inf) * 1000.0 / 5.0

    return pred_va.astype(np.float32), dict(
        params=n_params, tiempo_ent_s=round(tiempo_ent, 2), ms_24_cpu=round(ms_24_cpu, 2), n_ent=len(ent)
    )


# ============================================================================
# Carga de línea base v11 y v13 + Evaluación unificada en los 12 tramos
# ============================================================================

def cargar_bloques_hasta_v13(datos, cache_v12, cache_v13, incluir_adicional):
    g, _, _, t, _, x, h, y = cargar(datos)
    terreno = describir_relieve(g)
    cortes = VENTANAS + (CORTE_ADICIONAL,) if incluir_adicional else VENTANAS

    rng = np.random.default_rng(431)
    historia_v11 = HistorialEnlazado()
    parcial_v11 = None
    bloques = []

    for corte in cortes:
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

        u2 = u3 = u4 = v13 = None
        if evaluar:
            suf = f"{corte}-adicional" if especial else corte
            r_u2 = cache_v12 / f"unet-U2_unet32_extremos-{corte}.npz"
            if not r_u2.exists():
                r_u2 = cache_v13 / f"unet-U2_unet32_extremos-{suf}.npz"
            r_u3 = cache_v12 / f"unet-U3_unet24_anclado-{suf}.npz"
            r_u4 = cache_v13 / f"unet-U4_sat_viento-{suf}.npz"
            with np.load(r_u2, allow_pickle=False) as f: u2 = f["pred"]
            with np.load(r_u3, allow_pickle=False) as f: u3 = f["pred"]
            with np.load(r_u4, allow_pickle=False) as f: u4 = f["pred"]
            v13 = v11 + PESO_V13_U2 * (u2 - v11) + PESO_V13_U3 * (u3 - v11) + PESO_V13_U4 * (u4 - v11)
            v13[..., 0] = np.clip(v13[..., 0], 0.0, 100.0)

        bloques.append({
            "corte": corte, "adicional": especial, "evaluar": evaluar,
            "idx": idx, "horas": h[idx], "y": objetivos, "clima": clima, "control": control,
            "v11": v11, "u2": u2, "u3": u3, "u4": u4, "v13": v13,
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


def evaluar_combinacion(bloques, fn):
    filas = []
    for b in bloques:
        if not b["evaluar"]:
            continue
        cand = fn(b)
        cand[..., 0] = np.clip(cand[..., 0], 0.0, 100.0)
        fase = b["horas"] % 3 == 0
        for nom, m in (("horario CSV", fase), ("control", fase & b["control"]), ("todas las horas", np.ones(len(b["horas"]), dtype=bool))):
            if not m.any():
                continue
            s11, _ = metricas(b["v11"][m], b["y"][m], b["clima"][m])
            s13, r13 = metricas(b["v13"][m], b["y"][m], b["clima"][m])
            s14, r14 = metricas(cand[m], b["y"][m], b["clima"][m])
            filas.append({
                "corte": b["corte"], "adicional": b["adicional"], "tramo": nom,
                "v11": s11, "v13": s13, "v14": s14,
                "delta_v11": s14 - s11, "delta_v13": s14 - s13,
                "rmse_v13": r13, "rmse_v14": r14,
                "extremos_v13": diagnosticar_extremos(b["v13"][m], b["y"][m]),
                "extremos_v14": diagnosticar_extremos(cand[m], b["y"][m]),
            })
    return filas


def resumir_v14(filas):
    d11 = [f["delta_v11"] for f in filas]
    d13 = [f["delta_v13"] for f in filas]
    j16 = [f for f in filas if f["corte"] == "2024061600" and f["tramo"] == "horario CSV"]
    j23 = [f for f in filas if f["corte"] == "2024062300" and f["tramo"] == "horario CSV"]
    return {
        "ganados_vs_v11": sum(x > 0 for x in d11),
        "ganados_vs_v13": sum(x > 0 for x in d13),
        "tramos_totales": len(filas),
        "medio_vs_v11": round(float(np.mean(d11)), 7),
        "medio_vs_v13": round(float(np.mean(d13)), 7),
        "min_vs_v13": round(float(np.min(d13)), 7),
        "jun16_vs_v11": round(float(j16[0]["delta_v11"]), 7) if j16 else None,
        "jun16_vs_v13": round(float(j16[0]["delta_v13"]), 7) if j16 else None,
        "jun23_vs_v11": round(float(j23[0]["delta_v11"]), 7) if j23 else None,
        "jun23_vs_v13": round(float(j23[0]["delta_v13"]), 7) if j23 else None,
    }


def imprimir_resumen(resumenes):
    ordenado = sorted(
        resumenes.items(),
        key=lambda kv: (kv[1]["ganados_vs_v13"], kv[1]["min_vs_v13"], kv[1]["medio_vs_v11"]),
        reverse=True,
    )
    print("\n=== Resumen comparativo v14 frente a v11 y v13 ===", flush=True)
    for nom, r in ordenado:
        j23 = f" | j23/v13 {r['jun23_vs_v13']:+.6f}" if r["jun23_vs_v13"] is not None else ""
        print(
            f"  {nom:28s} | >v11 {r['ganados_vs_v11']:2d}/{r['tramos_totales']:2d} ({r['medio_vs_v11']:+.6f}) "
            f"| >v13 {r['ganados_vs_v13']:2d}/{r['tramos_totales']:2d} (med {r['medio_vs_v13']:+.6f}, min {r['min_vs_v13']:+.6f}) "
            f"| j16/v13 {r['jun16_vs_v13']:+.6f}{j23}",
            flush=True,
        )
    return dict(ordenado)


def imprimir_extremos(nombre, filas):
    print(f"\n--- Detalle de extremos: {nombre} (vs v13) ---", flush=True)
    for f in filas:
        if f["tramo"] != "horario CSV":
            continue
        r13, r14 = f["rmse_v13"], f["rmse_v14"]
        e13, e14 = f["extremos_v13"], f["extremos_v14"]
        print(
            f"  {f['corte']} d/v11={f['delta_v11']:+.6f} d/v13={f['delta_v13']:+.6f} | "
            f"RH {r13['RH']:.3f}->{r14['RH']:.3f} T {r13['T']:.3f}->{r14['T']:.3f} "
            f"U {r13['U']:.3f}->{r14['U']:.3f} V {r13['V']:.3f}->{r14['V']:.3f} | "
            f"seca {e13['RH_seca']['rmse']:.2f}->{e14['RH_seca']['rmse']:.2f} "
            f"sat {e13['RH_saturada']['sesgo']:+.2f}({e13['RH_saturada']['rmse']:.2f})->"
            f"{e14['RH_saturada']['sesgo']:+.2f}({e14['RH_saturada']['rmse']:.2f}) | "
            f"U8 {e13['U_viento_intenso']['rmse']:.2f}->{e14['U_viento_intenso']['rmse']:.2f} "
            f"V8 {e13['V_viento_intenso']['rmse']:.2f}->{e14['V_viento_intenso']['rmse']:.2f}",
            flush=True,
        )


def ejecutar(datos, cache_v12, cache_v13, destino, modo, incluir_adicional):
    dispositivo = dispositivo_entrenamiento()
    print(f"Dispositivo PyTorch activo: {dispositivo} | modo={modo} | adicional={incluir_adicional}", flush=True)
    destino.mkdir(parents=True, exist_ok=True)
    cache_v14 = destino / "cache"
    cache_v14.mkdir(parents=True, exist_ok=True)

    g, terreno, t_all, x_all, h_all, y_all, bloques = cargar_bloques_hasta_v13(datos, cache_v12, cache_v13, incluir_adicional)

    if modo in ("m1", "ensamble"):
        print("\n=== Entrenando / cargando M1_analog_neural ===", flush=True)
        for i_b, b in enumerate(bloques):
            if not b["evaluar"]:
                continue
            suf = f"{b['corte']}-adicional" if b["adicional"] else b["corte"]
            ruta = cache_v14 / f"m1-analog-{suf}.npz"
            if ruta.exists():
                with np.load(ruta, allow_pickle=False) as f:
                    b["m1"], costo = f["pred"], json.loads(str(f["costo"]))
            else:
                b["m1"], costo = entrenar_m1_analogos(
                    g, x_all, h_all, y_all, t_all, b["corte"], b["idx"],
                    semilla=1801 + i_b * 17, dispositivo=dispositivo,
                )
                np.savez_compressed(ruta, pred=b["m1"], costo=json.dumps(costo))
            fase = b["horas"] % 3 == 0
            sm, rm = metricas(b["m1"][fase], b["y"][fase], b["clima"][fase])
            print(f"  {b['corte']} M1 solo={sm:.6f} (RH={rm['RH']:.3f} T={rm['T']:.3f} U={rm['U']:.3f} V={rm['V']:.3f}) [{costo['tiempo_ent_s']}s]", flush=True)

    if modo in ("u5", "ensamble"):
        print("\n=== Entrenando / cargando U5_geo_multiescala (alineada N-S + FiLM + RH/Magnus + EMA) ===", flush=True)
        for i_b, b in enumerate(bloques):
            if not b["evaluar"]:
                continue
            suf = f"{b['corte']}-adicional" if b["adicional"] else b["corte"]
            ruta = cache_v14 / f"unet-U5_geo-{suf}.npz"
            if ruta.exists():
                with np.load(ruta, allow_pickle=False) as f:
                    b["u5"], costo = f["pred"], json.loads(str(f["costo"]))
            else:
                b["u5"], costo = entrenar_u5_geo(
                    g, terreno, x_all, h_all, y_all, t_all, b["corte"], b["idx"],
                    semilla=1901 + i_b * 29, dispositivo=dispositivo,
                )
                np.savez_compressed(ruta, pred=b["u5"], costo=json.dumps(costo))
            fase = b["horas"] % 3 == 0
            s5, r5 = metricas(b["u5"][fase], b["y"][fase], b["clima"][fase])
            print(
                f"  {b['corte']} U5 solo={s5:.6f} (RH={r5['RH']:.3f} T={r5['T']:.3f} U={r5['U']:.3f} V={r5['V']:.3f}) "
                f"[params={costo['params']:,}, {costo['tiempo_ent_s']}s, {costo['ms_24_cpu']} ms/24m]",
                flush=True,
            )

    candidatos = {}
    if modo == "m1":
        for w in (0.05, 0.10, 0.15, 0.20):
            candidatos[f"v13+M1_w{w}"] = (lambda ww: lambda b: b["v13"] + ww * (b["m1"] - b["v13"]))(w)
            candidatos[f"v11+M1_w{w}"] = (lambda ww: lambda b: b["v11"] + ww * (b["m1"] - b["v11"]))(w)

    if modo in ("u5", "ensamble"):
        for w in (0.20, 0.25, 0.30, 0.35):
            candidatos[f"v11+U5_w{w}"] = (lambda ww: lambda b: b["v11"] + ww * (b["u5"] - b["v11"]))(w)
        candidatos["v11+U4_0.12+U5_0.22"] = lambda b: b["v11"] + 0.12 * (b["u4"] - b["v11"]) + 0.22 * (b["u5"] - b["v11"])
        candidatos["v11+U3_0.10+U5_0.22"] = lambda b: b["v11"] + 0.10 * (b["u3"] - b["v11"]) + 0.22 * (b["u5"] - b["v11"])
        candidatos["v13+U5_0.12"] = lambda b: b["v13"] + 0.12 * (b["u5"] - b["v13"])
        candidatos["v13+U5_0.18"] = lambda b: b["v13"] + 0.18 * (b["u5"] - b["v13"])
        candidatos["v13+U5_0.24"] = lambda b: b["v13"] + 0.24 * (b["u5"] - b["v13"])
        candidatos["U2+U3+U4+U5_ch"] = lambda b: (
            b["v11"]
            + np.array([0.03, 0.06, 0.06, 0.06], dtype=np.float32) * (b["u2"] - b["v11"])
            + np.array([0.06, 0.08, 0.08, 0.08], dtype=np.float32) * (b["u3"] - b["v11"])
            + np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float32) * (b["u4"] - b["v11"])
            + np.array([0.16, 0.18, 0.18, 0.18], dtype=np.float32) * (b["u5"] - b["v11"])
        )

    if modo == "ensamble":
        candidatos["v13+U5_0.18+M1_0.08"] = lambda b: b["v13"] + 0.18 * (b["u5"] - b["v13"]) + 0.08 * (b["m1"] - b["v13"])
        candidatos["v13+U5_0.16+M1_0.05"] = lambda b: b["v13"] + 0.16 * (b["u5"] - b["v13"]) + 0.05 * (b["m1"] - b["v13"])
        candidatos["U2+U3+U4+U5+M1_ch"] = lambda b: (
            b["v11"]
            + np.array([0.03, 0.06, 0.06, 0.06], dtype=np.float32) * (b["u2"] - b["v11"])
            + np.array([0.06, 0.08, 0.08, 0.08], dtype=np.float32) * (b["u3"] - b["v11"])
            + np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float32) * (b["u4"] - b["v11"])
            + np.array([0.16, 0.18, 0.18, 0.18], dtype=np.float32) * (b["u5"] - b["v11"])
            + np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32) * (b["m1"] - b["v11"])
        )
        candidatos["U3+U4+U5+M1"] = lambda b: (
            b["v11"]
            + 0.08 * (b["u3"] - b["v11"])
            + 0.10 * (b["u4"] - b["v11"])
            + 0.18 * (b["u5"] - b["v11"])
            + 0.08 * (b["m1"] - b["v11"])
        )
        candidatos["v11+U4+U5+M1_compacto"] = lambda b: (
            b["v11"]
            + 0.12 * (b["u4"] - b["v11"])
            + 0.22 * (b["u5"] - b["v11"])
            + 0.06 * (b["m1"] - b["v11"])
        )

    detalle, resumenes = {}, {}
    for nom, fn in candidatos.items():
        filas = evaluar_combinacion(bloques, fn)
        detalle[nom] = filas
        resumenes[nom] = resumir_v14(filas)

    ordenado = imprimir_resumen(resumenes)
    mejor = next(iter(ordenado))
    imprimir_extremos(mejor, detalle[mejor])

    ruta_json = destino / f"resultados_v14_{modo}{'_12' if incluir_adicional else '_10'}.json"
    ruta_json.write_text(json.dumps({"modo": modo, "incluir_adicional": incluir_adicional,
                                     "resumen": ordenado, "detalle": detalle}, indent=2), encoding="utf-8")
    print(f"\nResultados guardados en {ruta_json}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datos", type=Path, default=ROOT / "data")
    p.add_argument("--cache-v12", type=Path, default=ROOT / "salidas" / "experimentos_v12_cuda" / "cache")
    p.add_argument("--cache-v13", type=Path, default=ROOT / "salidas" / "experimentos_v13_cuda" / "cache")
    p.add_argument("--destino", type=Path, default=ROOT / "salidas" / "experimentos_v14_cuda")
    p.add_argument("--modo", choices=("m1", "u5", "ensamble"), default="m1")
    p.add_argument("--incluir-adicional", action="store_true")
    args = p.parse_args()
    ejecutar(args.datos, args.cache_v12, args.cache_v13, args.destino, args.modo, args.incluir_adicional)
