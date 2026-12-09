"""Inferencia NumPy de V14, de la corrección V17 y de los ensambles V18, V23 y V25.

Lo usan el visor (``--modelo v17`` o ``--pesos models/cordillera_v17.json``), el notebook de
envío y ``train/verificar_v17.py``. El manifiesto JSON fija rutas y SHA-256:

    {
      "version": "v17",
      "v14": {"ruta": "../salidas/candidato_v14_mps/cordillera_v14.npz", "sha256": "..."},
      "v11": {"ruta": "cordillera_v11.npz", "sha256": "..."},
      "v10": {"ruta": "cordillera_v10.npz", "sha256": "..."},
      "correccion": {"ruta": "../salidas/candidato_v17_mps/correccion_v17.npz", "sha256": "..."}
    }

Las rutas relativas se resuelven desde la carpeta del manifiesto. Sin ``correccion`` (y sin
``v10``) el modelo es V14 puro. Las funciones de red se copiaron literalmente de los
entrenadores (train/entrenar_v13.py, train/entrenar_v14.py, train/experimento_v13.py,
train/experimento_v14.py y train/experimento_v17.py). V23 usa predictores propios para
U4 geográfica y U5 ancha. ``predecir`` repite el orden de
operaciones de ``train.experimento_v17.exportar`` para que el CSV salga idéntico.

La hora de cada mapa es la de ``tiempos`` (UTC, 'YYYYMMDDHH'): la rama H0 de V17 actúa en
las 00 UTC, no en la medianoche de Lima.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from app.calibracion import describir_relieve
from app.modelo import ROOT, Grilla, horas_utc
from app.modelo_hibrido import ModeloHibrido

# Rutas por defecto (mismas que train/experimento_v17.py y train/candidato_v17.ipynb).
ESTATICOS = ROOT / "data" / "static.npz"
PESOS_V14 = ROOT / "salidas" / "candidato_v14_mps" / "cordillera_v14.npz"
CORRECCION_V17 = ROOT / "salidas" / "candidato_v17_mps" / "correccion_v17.npz"
PESOS_V11 = ROOT / "models" / "cordillera_v11.npz"
PESOS_V10 = ROOT / "models" / "cordillera_v10.npz"
VERIFICACION_V18 = ROOT / "salidas" / "candidato_v18_mps" / "verificacion_v18.json"
ESTADOS_V18 = tuple(
    VERIFICACION_V18.parent / "estados" / f"{rama}-{semilla}.npz"
    for rama, semillas in (
        ("u2", (11501, 21501)), ("u3", (11601, 21601)),
        ("u4", (11701, 21701)), ("u5", (11901, 21901)),
    )
    for semilla in semillas
)
DESTINO_V23 = ROOT / "salidas" / "candidato_v23_mps"
DESTINO_V25 = ROOT / "salidas" / "candidato_v25_mps"
SEMILLAS_V23 = {"u4geo": (1701, 11701, 21701), "u5ancha": (1901, 11901, 21901)}


def rutas_estados_v23(destino):
    return tuple(destino / "estados" / f"{rama}-{semilla}.npz"
                 for rama, semillas in SEMILLAS_V23.items() for semilla in semillas)

# Ensamble V14 (train/entrenar_v14.py).
PESO_V14_U2 = np.array([0.03, 0.06, 0.06, 0.06], dtype=np.float32)
PESO_V14_U3 = np.array([0.06, 0.08, 0.08, 0.08], dtype=np.float32)
PESO_V14_U4 = np.array([0.10, 0.10, 0.10, 0.10], dtype=np.float32)
PESO_V14_U5 = np.array([0.16, 0.18, 0.18, 0.18], dtype=np.float32)
PESO_V14_M1 = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float32)
PESOS_V14_ENSAMBLE = {
    "v14_peso_u2": PESO_V14_U2,
    "v14_peso_u3": PESO_V14_U3,
    "v14_peso_u4": PESO_V14_U4,
    "v14_peso_u5": PESO_V14_U5,
    "v14_peso_m1": PESO_V14_M1,
}

# Corrección V17 (train/experimento_v17.py).
ESCALAS = np.array([10.0, 1.0, 2.0, 2.0], dtype=np.float32)
ALPHA_RFF = np.array([0.40, 0.40, 0.15, 0.15], dtype=np.float32)
PESO_H0 = np.array([0.50, 0.70, 0.85, 0.85], dtype=np.float32)
PESO_U5_H0 = np.array([0.50, 0.30, 0.15, 0.15], dtype=np.float32)
VERSION_ESTADO = 1
CLAVES_CORRECCION = (
    "h0_media", "h0_desviacion", "h0_coeficientes",
    "rff_media", "rff_desviacion", "rff_proyeccion", "rff_coeficientes",
)


# --- Primitivas de red (train/entrenar_v13.py) ---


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


# --- Rasgos de entrada (train/experimento_v13.py y train/experimento_v14.py) ---


def interpolar_paso(grilla, x_paso):
    plano = x_paso.reshape(len(x_paso), -1, 4)
    return sum(plano[:, idx] * peso[:, None] for idx, peso in zip(grilla.vecinos, grilla.coeficientes))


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


def rasgos_sinopticos_18(x):
    """Construye entrada sinóptica (N, 18, 17, 13): 3 pasos x [RH, T, U, V, vapor, rapidez]."""
    t_c = x[..., 1] - np.float32(273.15)
    vapor = np.log(np.clip(x[..., 0], 2.0, 100.0) / 100.0) + 17.67 * t_c / (t_c + 243.5)
    rap = np.hypot(x[..., 2], x[..., 3])
    ext = np.concatenate((x, vapor[..., None], rap[..., None]), axis=-1)  # (N, 3, 17, 13, 6)
    return ext.transpose(0, 1, 4, 2, 3).reshape(len(x), 18, 17, 13).astype(np.float32)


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


# --- Ramas U2, U3 y U4 (train/entrenar_v13.py) ---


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


def predecir_u4_geografica_numpy(grilla, estado, x, horas, lote=24):
    p = _cargar_rama_f32(estado, "v13_u4_")
    clima_gfs = p["clima_gfs"] if "clima_gfs" in p else estado["ancla_clima_gfs"]
    clima_des = (estado["ancla_clima"] + estado["v13_clima_des_delta"].astype(np.float32)
                 if "v13_clima_des_delta" in estado else p["clima_des"])
    base_ch = int(p["base_ch"])
    g_b = 8 if base_ch % 8 == 0 else 6
    terreno = describir_relieve(grilla)
    alto, ancho = grilla.forma
    micro_base = p["microclima"]
    indices = estado["u4_geo_indices"]
    pesos = estado["u4_geo_pesos"]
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

        sin = (s.reshape(*s.shape[:2], -1)[:, :, indices] * pesos).sum(axis=2)
        b = _bloque_se_np(np.concatenate((p2, sin), axis=1), p, "cuello", base_ch * 3)
        u2 = _bloque_se_np(np.concatenate((_bilinear_np(b, f2.shape[2], f2.shape[3]), f2), axis=1), p, "d2", base_ch * 2)
        u1 = _bloque_se_np(np.concatenate((_bilinear_np(u2, f1.shape[2], f1.shape[3]), f1), axis=1), p, "d1", base_ch)
        anom = _conv2d_np(u1, p["salida_weight"], p["salida_bias"])
        anom = anom.transpose(0, 2, 3, 1).reshape(len(hb), alto * ancho, 4)
        pred = base_anclada + anom * p["esc_error"]
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        salidas.append(pred.astype(np.float32))
    return np.concatenate(salidas, axis=0)


# --- Ramas U5 y M1 (train/entrenar_v14.py) ---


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


def predecir_u5_ancha_numpy(grilla, estado, x, horas, lote=24):
    """Ejecuta U5_geo_multiescala en NumPy puro desde las claves v14_u5_* del .npz."""
    p = _cargar_rama_f32(estado, "v14_u5_")
    clima_gfs = estado["ancla_clima_gfs"]
    clima_des = (estado["ancla_clima"] + estado["v13_clima_des_delta"].astype(np.float32)
                 if "v13_clima_des_delta" in estado else p["clima_des"])
    base_ch = p["e1_base_conv1_weight"].shape[0]
    base_sin = p["sin_in_0_weight"].shape[0]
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

        # Codificador sinóptico 17x13
        s = _silu_np(_group_norm_np(_conv2d_np(xg_n, p["sin_in_0_weight"], p["sin_in_0_bias"], padding=1),
                                    p["sin_in_1_weight"], p["sin_in_1_bias"], 8))
        s = _bloque_se_np(s, p, "sin_b1", base_sin)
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


# --- Corrección V17 (train/experimento_v17.py) ---


def interpolar_alrededor(grilla, paso):
    actual = paso.reshape(len(paso), -1, 4)
    return [
        sum(actual[:, indices] * peso[:, None]
            for indices, peso in zip(direccion, grilla.coeficientes))
        for direccion in grilla.alrededor
    ]


def preparar_gfs(grilla, x):
    gfs = interpolar_paso(grilla, x[:, 2])
    alrededor = interpolar_alrededor(grilla, x[:, 2])
    return gfs, alrededor[1] - alrededor[0], alrededor[3] - alrededor[2]


def caracteristicas_h0(gfs, grad_ns, grad_ew, media=None, desviacion=None):
    tc = gfs[..., 1] - np.float32(273.15)
    gamma = np.log(np.clip(gfs[..., 0] / 100.0, 0.02, 1.0)) + 17.67 * tc / (tc + 243.5)
    td = 243.5 * gamma / np.maximum(17.67 - gamma, 1.0)
    raw = np.concatenate((gfs, grad_ns, grad_ew, (tc - td)[..., None]), axis=-1)
    if media is None:
        media = raw.mean(0, keepdims=True)
        desviacion = raw.std(0, keepdims=True).clip(1e-2)
    normal = np.clip((raw - media) / desviacion, -6.0, 6.0)
    sinoptico = np.broadcast_to(
        normal[..., :4].mean(1, keepdims=True), (*normal.shape[:2], 4)
    )
    rasgos = np.concatenate(
        (np.ones((*normal.shape[:2], 1), dtype=np.float32), normal, sinoptico), axis=-1
    )
    return rasgos.astype(np.float32), media.astype(np.float32), desviacion.astype(np.float32)


def predecir_h0(indices, gfs, grad_ns, grad_ew, modelo):
    media, desviacion, coeficientes = modelo
    rasgos, _, _ = caracteristicas_h0(
        gfs[indices], grad_ns[indices], grad_ew[indices], media, desviacion
    )
    pred = gfs[indices] + np.einsum("tpf,pfv->tpv", rasgos, coeficientes)
    pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
    return pred


def caracteristicas_rff(indices, horas, terreno, gfs, grad_ns, grad_ew, tendencia,
                        v10, expertos, puntos=None):
    base = v10[indices]
    ramas = expertos[indices]
    gl = gfs[indices]
    tc = gl[..., 1] - np.float32(273.15)
    gamma = np.log(np.clip(gl[..., 0] / 100.0, 0.02, 1.0)) + 17.67 * tc / (tc + 243.5)
    td = 243.5 * gamma / np.maximum(17.67 - gamma, 1.0)
    deficit = (tc - td)[..., None]
    upslope = (
        gl[..., 2] * terreno[None, :, 2]
        + gl[..., 3] * terreno[None, :, 1]
    )[..., None]
    adv_rh = (
        -(gl[..., 2] * grad_ew[indices, :, 0] + gl[..., 3] * grad_ns[indices, :, 0])
    )[..., None]
    adv_t = (
        -(gl[..., 2] * grad_ew[indices, :, 1] + gl[..., 3] * grad_ns[indices, :, 1])
    )[..., None]
    sinoptico = np.broadcast_to(gl.mean(1, keepdims=True), gl.shape)
    angulo = horas[indices].astype(np.float32) * np.float32(np.pi / 12.0)
    ciclo = np.broadcast_to(
        np.stack((np.sin(angulo), np.cos(angulo), np.sin(2 * angulo), np.cos(2 * angulo)), -1)[
            :, None, :
        ],
        (*gl.shape[:2], 4),
    )
    relieve = np.broadcast_to(terreno[None, :, :], (*gl.shape[:2], terreno.shape[1]))
    raw = np.concatenate(
        (
            base,
            ramas[..., 0] - base,
            ramas[..., 1] - base,
            ramas[..., 2] - base,
            gl,
            grad_ns[indices],
            grad_ew[indices],
            tendencia[indices],
            sinoptico,
            deficit,
            upslope,
            adv_rh,
            adv_t,
            ciclo,
            relieve,
        ),
        axis=-1,
    )
    return raw if puntos is None else raw[:, puntos]


def _rff(muestras, proyeccion):
    activacion = muestras @ proyeccion
    return np.concatenate(
        (np.ones((len(muestras), 1), dtype=np.float32), muestras * 0.35,
         np.cos(activacion), np.sin(activacion)),
        axis=1,
    )


def predecir_rff(indices, horas, terreno, gfs, grad_ns, grad_ew, tendencia,
                 v10, expertos, modelo):
    media, desviacion, proyeccion, coeficientes = modelo
    salida = np.empty((len(indices), v10.shape[1], 4), dtype=np.float32)
    for inicio in range(0, len(indices), 6):
        lote = indices[inicio:inicio + 6]
        raw = caracteristicas_rff(
            lote, horas, terreno, gfs, grad_ns, grad_ew, tendencia, v10, expertos
        )
        z = np.clip((raw - media) / desviacion, -6.0, 6.0).reshape(-1, len(media))
        salida[inicio:inicio + len(lote)] = (
            _rff(z, proyeccion) @ coeficientes
        ).reshape(len(lote), v10.shape[1], 4) * ESCALAS
    return salida


# --- Ensamble V14, corrección V17 y carga verificada ---

def sha256(ruta):
    digest = hashlib.sha256()
    with Path(ruta).open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def validar_pesos_v14(estado):
    for clave, peso in PESOS_V14_ENSAMBLE.items():
        if clave not in estado or not np.array_equal(estado[clave], peso):
            raise ValueError(f"El checkpoint no usa el ensamble V14 esperado: {clave}")


def mascara_h0(tiempos):
    """Horas 00 UTC, donde V17 reemplaza V14 por Ridge espacial + U5."""
    return horas_utc(tiempos) == 0


def leer_manifiesto(ruta):
    """Lee el manifiesto y comprueba el SHA-256 de cada archivo que declara."""
    ruta = Path(ruta)
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    archivos = {}
    for parte in ("v14", "v11", "v10", "correccion"):
        if parte not in datos:
            continue
        destino = Path(datos[parte]["ruta"])
        destino = destino if destino.is_absolute() else (ruta.parent / destino)
        if not destino.is_file():
            raise FileNotFoundError(f"Falta {parte} del manifiesto: {destino}")
        esperado = str(datos[parte]["sha256"]).lower()
        real = sha256(destino)
        if real != esperado:
            raise ValueError(f"SHA-256 de {parte} no coincide: {real} != {esperado} ({destino})")
        archivos[parte] = destino.resolve()
    if "v14" not in archivos or "v11" not in archivos:
        raise ValueError("El manifiesto necesita al menos v14 y v11.")
    if ("correccion" in archivos) != ("v10" in archivos):
        raise ValueError("La corrección V17 requiere v10 y v10 solo se usa con la corrección.")
    hashes = {parte: str(datos[parte]["sha256"]).lower() for parte in archivos}
    return archivos, hashes


def cargar_correccion(ruta, sha_v14, sha_v10):
    """Carga correccion_v17.npz y comprueba que corresponda a esos checkpoints base."""
    with np.load(ruta, allow_pickle=False) as archivo:
        faltan = [c for c in (*CLAVES_CORRECCION, "version", "base_v14_sha256", "base_v10_sha256",
                              "alpha_rff", "peso_h0", "peso_u5_h0") if c not in archivo.files]
        if faltan:
            raise ValueError(f"A correccion_v17.npz le faltan claves: {faltan}")
        if int(archivo["version"]) != VERSION_ESTADO:
            raise ValueError("La versión de la corrección V17 no es compatible.")
        if str(archivo["base_v14_sha256"].item()) != sha_v14:
            raise ValueError("La corrección V17 pertenece a otro checkpoint V14.")
        if str(archivo["base_v10_sha256"].item()) != sha_v10:
            raise ValueError("La corrección V17 pertenece a otro checkpoint V10.")
        if (not np.array_equal(archivo["alpha_rff"], ALPHA_RFF)
                or not np.array_equal(archivo["peso_h0"], PESO_H0)
                or not np.array_equal(archivo["peso_u5_h0"], PESO_U5_H0)):
            raise ValueError("La mezcla de la corrección V17 no coincide con el código.")
        h0 = tuple(archivo[c] for c in CLAVES_CORRECCION[:3])
        rff = tuple(archivo[c] for c in CLAVES_CORRECCION[3:])
    return h0, rff


def _cargar_estados_v18(rutas, posiciones=ESTADOS_V18):
    if len(rutas) != len(posiciones) or len(set(rutas)) != len(rutas):
        raise ValueError("Se requieren dos estados V18 distintos por rama reutilizada.")
    predeterminadas = {ruta.resolve(): ruta.relative_to(ROOT).as_posix() for ruta in ESTADOS_V18}
    esperados = {}
    if predeterminadas.keys() & set(rutas):
        esperados = json.loads(VERIFICACION_V18.read_text(encoding="utf-8"))["sha256"]
    estados, hashes = {}, {}
    for ruta, posicion in zip(rutas, posiciones):
        rama = posicion.stem.split("-")[0]
        digest = sha256(ruta)
        if ruta in predeterminadas and digest != esperados.get(predeterminadas[ruta]):
            raise ValueError(f"SHA-256 del estado V18 no coincide: {ruta}")
        with np.load(ruta, allow_pickle=False) as archivo:
            estado = {k: archivo[k] for k in archivo.files if k not in ("firma", "segundos")}
        version = "v14" if rama == "u5" else "v13"
        if f"{version}_{rama}_salida_weight" not in estado:
            raise ValueError(f"Se esperaba un estado {rama.upper()} en {ruta}.")
        estados.setdefault(rama, []).append(estado)
        hashes[posicion.stem] = digest
    return estados, hashes


def _cargar_estados_v23(destino):
    estados, hashes = {}, {}
    for ruta in rutas_estados_v23(destino):
        with np.load(ruta, allow_pickle=False) as archivo:
            if ruta.stem.startswith("u4geo-"):
                rama = "u4"
                valido = bool(archivo.get("u4_geo", False)) and all(
                    k in archivo for k in ("u4_geo_indices", "u4_geo_pesos", "v13_u4_salida_weight")
                )
            else:
                rama = "u5"
                valido = (archivo["v14_u5_e1_base_conv1_weight"].shape[0] == 48
                          and archivo["v14_u5_sin_in_0_weight"].shape[0] == 64)
            if not valido:
                raise ValueError(f"Estado V23 incompatible: {ruta}")
            estados.setdefault(rama, []).append({
                k: archivo[k] for k in archivo.files if k not in ("firma", "segundos")
            })
        hashes[ruta.stem] = sha256(ruta)
    return estados, hashes


def _verificar_exportacion(destino, version, estados_v18):
    manifiesto = destino / f"verificacion_{version}.json"
    esperados = json.loads(manifiesto.read_text(encoding="utf-8"))["sha256"]
    archivos = (ESTATICOS, PESOS_V10, PESOS_V11, PESOS_V14, CORRECCION_V17,
                *estados_v18, *rutas_estados_v23(destino))
    for ruta in archivos:
        clave = str(ruta.relative_to(ROOT) if ruta.is_relative_to(ROOT) else ruta)
        if sha256(ruta) != esperados.get(clave):
            raise ValueError(f"SHA-256 del insumo {version.upper()} no coincide: {ruta}")
    return manifiesto


class ModeloV17:
    """V14 (V11 + U2..U5 + M1) con corrección V17 y ensambles V18/V23/V25 en NumPy.

    - ``ModeloV17(pesos_v14, correccion_v17)``: rutas directas (``--modelo v17`` del visor).
      Con ``correccion_v17=None`` el modelo es V14 puro.
    - ``ModeloV17(estados_v18=ESTADOS_V18)``: V18 (``--modelo v18`` del visor).
      Las rutas siguen el orden U2, U3, U4, U5, con dos semillas por rama.
    - ``ModeloV17.desde_v23(destino)``: V23 con los estados del exportador verificados.
    - ``ModeloV17.desde_v25(destino)``: V25 con U5 ancha en RH/T y U5 de V18 en U/V.
    - ``ModeloV17.desde_manifiesto(ruta)``: rutas y SHA-256 fijados en un JSON
      (``--pesos models/cordillera_v17.json``).
    ``predecir`` devuelve ``(horas, 70, 35, 4)``; ``predecir_detalle`` da la base y su corrección.
    """

    def __init__(self, pesos_v14=PESOS_V14, correccion_v17=CORRECCION_V17, *,
                 pesos_v11=PESOS_V11, pesos_v10=PESOS_V10, grilla=None, hashes=None, ruta=None,
                 estados_v18=None, destino_v23=None, destino_v25=None, alfas=None):
        rutas_v18 = tuple(Path(r).resolve() for r in estados_v18) if estados_v18 is not None else ()
        if destino_v23 is not None and destino_v25 is not None:
            raise ValueError("Elige un destino V23 o V25.")
        destino_reemplazos = destino_v25 if destino_v25 is not None else destino_v23
        posiciones_v18 = ESTADOS_V18
        if destino_reemplazos is not None:
            variante = "v25" if destino_v25 is not None else "v23"
            if alfas is not None:
                # V26: interpola por canal entre las ramas U4/U5 de V18 y U4geo/U5ancha.
                variante = "v26"
            if rutas_v18 or correccion_v17 is None:
                raise ValueError(f"{variante.upper()} requiere sus propios estados U4/U5 y la corrección V17.")
            posiciones_v18 = {"v23": ESTADOS_V18[:4], "v25": ESTADOS_V18[:4] + ESTADOS_V18[6:],
                              "v26": ESTADOS_V18}[variante]
            rutas_v18 = tuple(r.resolve() for r in posiciones_v18)
        if rutas_v18 and correccion_v17 is None:
            raise ValueError("V18 requiere la corrección V17.")
        self.archivos = {"v14": Path(pesos_v14), "v11": Path(pesos_v11)}
        if correccion_v17 is not None:
            self.archivos.update(v10=Path(pesos_v10), correccion=Path(correccion_v17))
        # hashes ya verificados (desde_manifiesto) o calculados aquí.
        self.hashes = dict(hashes) if hashes else {p: sha256(r) for p, r in self.archivos.items()}
        self.ruta = Path(ruta) if ruta is not None else self.archivos["v14"]
        self.version = "v17" if correccion_v17 is not None else "v14"
        orden = (("v14", "v10", "v11", "correccion") if self.version == "v17" else ("v14", "v11"))
        huellas = [bytes.fromhex(self.hashes[p]) for p in orden] + [bytes.fromhex(sha256(ESTATICOS))]
        self.estados_v18 = {}
        if rutas_v18:
            self.estados_v18, hashes_v18 = _cargar_estados_v18(rutas_v18, posiciones_v18)
            self.hashes.update(hashes_v18)
            huellas.extend(bytes.fromhex(digest) for digest in hashes_v18.values())
            self.version = "v18"
        self.estados_v23 = {}
        if destino_reemplazos is not None:
            self.estados_v23, hashes_v23 = _cargar_estados_v23(Path(destino_reemplazos))
            self.hashes.update(hashes_v23)
            huellas.extend(bytes.fromhex(digest) for digest in hashes_v23.values())
            self.version = variante
        self.alfas = None
        # Miembros sin estado NumPy (p. ej. U5 vectorial): (rama, alfa, mapas por hora, tiempos).
        # Solo para exportar el CSV de comparación; el visor no los carga.
        self.extras = []
        self.sesgo = None  # (70, 35, 4) ya multiplicado por λ: corrección de sesgo suavizada (V32)
        if alfas is not None:
            if destino_reemplazos is None:
                raise ValueError("V26 requiere los estados U4geo/U5ancha exportados.")
            # (4,) por canal o (grupos, 4) por grupo horario UTC de igual tamaño.
            self.alfas = {k: np.asarray(alfas[k], dtype=np.float32) for k in ("a4", "a5")}
            if any(a.shape[-1] != 4 or a.ndim > 2 or 24 % len(np.atleast_2d(a)) for a in self.alfas.values()):
                raise ValueError("Pesos V26 con forma inválida.")
            huellas.append(json.dumps({k: v.tolist() for k, v in self.alfas.items()}, sort_keys=True).encode())
        self.id_modelo = hashlib.sha256(self.version.encode() + b"".join(huellas)).hexdigest()

        if grilla is None:
            with np.load(ESTATICOS, allow_pickle=False) as archivo:
                grilla = Grilla(archivo)
        self.grilla = grilla
        with np.load(self.archivos["v14"], allow_pickle=False) as archivo:
            self.estado_v14 = dict(archivo)
        validar_pesos_v14(self.estado_v14)
        with np.load(self.archivos["v11"], allow_pickle=False) as archivo:
            self.v11 = ModeloHibrido(grilla, dict(archivo), "numpy")
        self.correccion = None
        if correccion_v17 is not None:
            self.correccion = cargar_correccion(
                self.archivos["correccion"], self.hashes["v14"], self.hashes["v10"]
            )
            with np.load(self.archivos["v10"], allow_pickle=False) as archivo:
                estado_v10 = dict(archivo)
            estado_v8 = {k: v for k, v in estado_v10.items() if not k.startswith(("sup_", "hora_"))}
            estado_v9 = {k: v for k, v in estado_v10.items() if not k.startswith("hora_")}
            self.v8 = ModeloHibrido(grilla, estado_v8, "numpy")
            self.v9 = ModeloHibrido(grilla, estado_v9, "numpy")
            self.v10 = ModeloHibrido(grilla, estado_v10, "numpy")
            self.terreno = describir_relieve(grilla)

    @classmethod
    def desde_manifiesto(cls, ruta, grilla=None):
        archivos, hashes = leer_manifiesto(ruta)
        return cls(archivos["v14"], archivos.get("correccion"), pesos_v11=archivos["v11"],
                   pesos_v10=archivos.get("v10", PESOS_V10), grilla=grilla, hashes=hashes, ruta=ruta)

    @classmethod
    def desde_v23(cls, destino=DESTINO_V23):
        destino = Path(destino).resolve()
        manifiesto = _verificar_exportacion(destino, "v23", ESTADOS_V18[:4])
        return cls(destino_v23=destino, ruta=manifiesto)

    @classmethod
    def desde_v25(cls, destino=DESTINO_V25):
        destino = Path(destino).resolve()
        manifiesto = _verificar_exportacion(destino, "v25", ESTADOS_V18[:4] + ESTADOS_V18[6:])
        return cls(destino_v25=destino, ruta=manifiesto)

    @classmethod
    def desde_v26(cls, alfas, destino=DESTINO_V25):
        """V26: estados finales de V18 y los U4geo/U5ancha verificados de la exportación V25."""
        destino = Path(destino).resolve()
        manifiesto = _verificar_exportacion(destino, "v25", ESTADOS_V18[:4] + ESTADOS_V18[6:])
        return cls(destino_v23=destino, alfas=alfas, ruta=manifiesto)

    @staticmethod
    def _alfa_horaria(alfa, h, ndim):
        if alfa.ndim == 1:
            return alfa
        return alfa[np.asarray(h) // (24 // len(alfa))].reshape(len(h), *([1] * (ndim - 2)), 4)

    def _predecir_rama(self, rama, predictor, x, h, *, usar_reemplazos=True):
        reemplazos = self.estados_v23.get(rama) if usar_reemplazos else None
        original = self.estado_v14 | reemplazos[0] if reemplazos else self.estado_v14
        adicionales = reemplazos[1:] if reemplazos else self.estados_v18.get(rama)
        mapa = predictor(self.grilla, original, x, h)
        if adicionales:
            for estado in adicionales:
                mapa += predictor(self.grilla, self.estado_v14 | estado, x, h)
            mapa /= 3
        return mapa

    def predecir_v14(self, x, tiempos):
        """Aplica la mezcla de V14 a las ramas cargadas y devuelve U5 para H0."""
        h = horas_utc(tiempos)
        base = self.v11.predecir(x, tiempos)
        u2 = self._predecir_rama("u2", predecir_u2_numpy, x, h)
        u3 = self._predecir_rama("u3", predecir_u3_numpy, x, h)
        predecir_u4 = predecir_u4_geografica_numpy if self.estados_v23 else predecir_u4_numpy
        predecir_u5 = predecir_u5_ancha_numpy if self.estados_v23 else predecir_u5_numpy
        u4 = self._predecir_rama("u4", predecir_u4, x, h)
        u5 = self._predecir_rama("u5", predecir_u5, x, h)
        if self.version == "v26":
            u4_v18 = self._predecir_rama("u4", predecir_u4_numpy, x, h, usar_reemplazos=False)
            u5_v18 = self._predecir_rama("u5", predecir_u5_numpy, x, h, usar_reemplazos=False)
            a4, a5 = (self._alfa_horaria(self.alfas[k], h, u4.ndim) for k in ("a4", "a5"))
            u4 = u4_v18 + a4 * (u4 - u4_v18)
            u5 = u5_v18 + a5 * (u5 - u5_v18)
            for rama, alfa, mapas, horas_mapas in self.extras:
                fila = {str(t): i for i, t in enumerate(horas_mapas)}
                extra = mapas[[fila[str(t)] for t in tiempos]].reshape(u5.shape)
                a = self._alfa_horaria(np.asarray(alfa, np.float32), h, u5.ndim)
                if rama == "u4":
                    u4 = u4 + a * (extra - u4_v18)
                else:
                    u5 = u5 + a * (extra - u5_v18)
        elif self.version == "v25":
            u5_v18 = self._predecir_rama("u5", predecir_u5_numpy, x, h, usar_reemplazos=False)
            u5_v18[..., :2] = u5[..., :2]
            u5 = u5_v18
        m1 = predecir_m1_numpy(self.grilla, self.estado_v14, x, h)
        pred = (
            base
            + PESO_V14_U2 * (u2 - base)
            + PESO_V14_U3 * (u3 - base)
            + PESO_V14_U4 * (u4 - base)
            + PESO_V14_U5 * (u5 - base)
            + PESO_V14_M1 * (m1 - base)
        )
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        return pred, u5

    def _expertos_v10(self, x, h, tiempos):
        """Igual que train.experimento_v17._predecir_expertos_v10."""
        pred_v8 = self.v8.predecir(x, tiempos)
        pred_v9 = self.v9.predecir(x, tiempos)
        pred_v10 = self.v10.predecir(x, tiempos)
        horario = []
        for inicio in range(0, len(h), 24):
            _, _, _, campo = self.v10.predecir_campos_regionales(
                x[inicio:inicio + 24], h[inicio:inicio + 24]
            )
            if campo is None:
                raise ValueError("El checkpoint V10 no contiene el experto horario.")
            campo[..., (0, 2)] = pred_v10[inicio:inicio + 24, :, (0, 2)]
            horario.append(campo)
        return pred_v10, np.stack((pred_v8, pred_v9, np.concatenate(horario)), axis=-1)

    def corregir(self, x, tiempos, base, u5):
        """Aplica V17 sobre la predicción V14 (mismo orden que train.experimento_v17.exportar)."""
        h0, rff = self.correccion
        h = horas_utc(tiempos)
        pred_v10, expertos = self._expertos_v10(x, h, tiempos)
        gfs, grad_ns, grad_ew = preparar_gfs(self.grilla, x)
        tendencia = gfs - interpolar_paso(self.grilla, x[:, 0])
        pred = base.copy()
        horas_cero = h == 0
        if horas_cero.any():
            h0_pred = predecir_h0(np.flatnonzero(horas_cero), gfs, grad_ns, grad_ew, h0)
            pred[horas_cero] = (
                PESO_H0[None, None, :] * h0_pred
                + PESO_U5_H0[None, None, :] * u5[horas_cero]
            )
        horas_restantes = ~horas_cero
        if horas_restantes.any():
            residual = predecir_rff(
                np.flatnonzero(horas_restantes), h, self.terreno, gfs, grad_ns,
                grad_ew, tendencia, pred_v10, expertos, rff,
            )
            pred[horas_restantes] += ALPHA_RFF * np.clip(
                residual, -1.5 * ESCALAS, 1.5 * ESCALAS
            )
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        return pred

    def predecir_detalle(self, x, tiempos):
        """Devuelve la base y el mapa corregido con forma (horas, 2450, 4)."""
        x = np.asarray(x, dtype=np.float32)
        base, u5 = self.predecir_v14(x, tiempos)
        salida = {"v18_base" if self.version == "v18" else "v14": base}
        if self.correccion is not None:
            salida[self.version] = self.corregir(x, tiempos, base, u5)
        return salida

    def predecir(self, x, tiempos):
        pred = self.predecir_detalle(x, tiempos)[self.version]
        pred = pred.reshape(len(pred), *self.grilla.forma, 4)
        sesgo = getattr(self, "sesgo", None)  # objetos creados sin __init__ en pruebas
        return pred if sesgo is None else pred - sesgo
