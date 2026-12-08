"""Entrenador experimental de U5 con pérdida de viento vectorial.

Mantiene el bucle U5 original para conservar las huellas de V18.
Comparte la arquitectura y las funciones de preprocesamiento e inferencia.
"""
import copy
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from train.calibrar_residuos import fecha
from train.cnn_regional import dispositivo_entrenamiento, preparar_entrenamiento
from train.experimento_v14 import (
    UNetGeoMultiescala, construir_entradas_u5, interpolar_paso,
    rasgos_sinopticos_26, reconstruir_fisico_u5,
)


def perdida_vectorial(pred, wrf, viento_fuerte, peso_temporal, escala):
    """Proyecta el error U/V sobre los ejes del viento observado."""
    u, v = wrf[:, 2:3], wrf[:, 3:4]
    du, dv = pred[:, 2:3] - u, pred[:, 3:4] - v
    divisor = torch.sqrt(u.square() + v.square() + 1e-4) * escala
    paralelo = (du * u + dv * v) / divisor
    perpendicular = (dv * u - du * v) / divisor
    penalizacion = 1.5 * paralelo.square() + 0.25 * perpendicular.square()
    return (penalizacion * viento_fuerte * peso_temporal).mean()


def presion_vapor(rh, t_k):
    """Presión de vapor (hPa) por Magnus con las constantes de U5 (17,67; 243,5 °C)."""
    t_c = (t_k - 273.15).clamp(-35.0, 45.0)
    return 6.112 * torch.exp(17.67 * t_c / (t_c + 243.5)) * rh.clamp(0.0, 100.0) / 100.0


def entrenar_u5_vectorial(grilla, terreno, x_all, h_all, y_all, t_all, corte, idx_val,
                    *, base_ch=32, base_sin=48, peso_sat=0.55, peso_seco=0.35, peso_viento=0.45,
                    peso_rapidez=0.15, peso_bce=0.05, ema_decay=0.992,
                    epocas=40, lr=1.3e-3, wd=2.5e-2, lote=32, semilla=1901, dispositivo=None,
                    solo_termodinamica=False, peso_vapor=0.0, peso_temporal_uniforme=False):
    """Conserva U5 y cambia la pérdida para viento vectorial o RH/T exclusivamente."""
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
    if peso_vapor:
        # Escala del término auxiliar: RMS de la anomalía horaria de e WRF, solo con horas previas al corte.
        e_ent = presion_vapor(torch.from_numpy(y_all[ent, :, 0]), torch.from_numpy(y_all[ent, :, 1])).numpy()
        clima_e = np.stack([e_ent[h_all[ent] == k].mean(0) for k in range(24)])
        esc_vapor = float(np.sqrt(np.mean((e_ent - clima_e[h_all[ent]]) ** 2, dtype=np.float64)))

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

    if peso_temporal_uniforme:
        w_tiempo = np.ones(len(ent), dtype=np.float32)
    else:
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
            errores = err2 * w_ext * wb
            clasificacion = F.binary_cross_entropy_with_logits(logits, rb, reduction="none") * wb

            if solo_termodinamica:
                # Conserva el peso efectivo por canal del objetivo original.
                loss = 0.5 * errores[:, :2].mean() + (2.0 / 3.0) * peso_bce * clasificacion[:, :2].mean()
            elif peso_vapor or peso_temporal_uniforme:
                # El control U5 usa la pérdida escalar de rapidez.
                rap_p = torch.sqrt(pred_fis[:, 2:3].square() + pred_fis[:, 3:4].square() + 1e-4)
                rap_y = torch.sqrt(yb[:, 2:3].square() + yb[:, 3:4].square() + 1e-4)
                loss_rap = (((rap_p - rap_y) / esc_rap).square() * ext_uv * wb).mean() * w_rap_norm
                loss = errores.mean() + peso_rapidez * loss_rap + peso_bce * clasificacion.mean()
                if peso_vapor:
                    error_e = (presion_vapor(pred_fis[:, 0:1], pred_fis[:, 1:2])
                               - presion_vapor(yb[:, 0:1], yb[:, 1:2])) / esc_vapor
                    loss = loss + peso_vapor * (error_e.square() * w_ch_t[:, 0:1] * ext_rh * wb).mean()
            else:
                loss_rap = perdida_vectorial(pred_fis, yb, rb[:, 2:3], wb, esc_rap) * w_rap_norm
                loss = errores.mean() + peso_rapidez * loss_rap + peso_bce * clasificacion.mean()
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
