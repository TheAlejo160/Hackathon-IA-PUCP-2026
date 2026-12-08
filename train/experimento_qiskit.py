"""Compara un MLP y una EstimatorQNN sobre residuos causales V de V14 en CPU."""
import hashlib
import json
import platform
import resource
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.primitives.containers import DataBin, PrimitiveResult, PubResult
from qiskit.providers import Options
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.gradients.base.base_estimator_gradient import BaseEstimatorGradient
from qiskit_machine_learning.gradients.base.estimator_gradient_result import EstimatorGradientResult
from qiskit_machine_learning.neural_networks import EstimatorQNN
from sklearn.kernel_approximation import RBFSampler
from torch import nn

from app.modelo import ROOT
from train.experimento_v13 import diagnosticar_extremos, interpolar_paso
from train.experimento_v14 import cargar_bloques_hasta_v13
from train.experimento_v15 import prediccion_v14
from train.experimento_v17 import sha256
from train.experimento_v19_residuo import indices_oof
from train.mejorar import metricas
from train.probar_moe import VENTANAS

CANAL = 3
CANALES = ("RH", "T", "U", "V")
FOLDS = (("2024051600", "2024060100"), ("2024060100", "2024061600"),
         ("2024061600", "2024070100"))
RASGOS = ("anomalia_v14_v", "anomalia_v14_u", "gfs_v_interpolado", "elevacion", "sin_utc", "cos_utc")
SEMILLAS = (0, 1, 2)
SEMILLA_MUESTRA = 314159
SEMILLA_BOOTSTRAP = 271828
QUIBITS = 6
REPS = 2
MUESTRAS = 4000
EPOCAS = 8
LOTE = 128
LOTE_INFERENCIA = 4096
LR = 0.01
PACIENCIA = 3
MIN_MEJORA_LOSS = 0.0001
ALPHA = 0.5
PERCENTILES = (1, 99)
EPSILON = 0.0003
BOOTSTRAPS = 1000
PENALIZACION = 0.05
COMPONENTES_RFF = 384
MAX_RMSE_V = 1.005
MAX_RMSE_EXTREMO = 1.01
MAX_AUMENTO_SESGO = 0.05
SALIDA = ROOT / "salidas/experimento_qiskit"
HISTORIAL_OOF = ("2024050100", *(corte for corte, _ in FOLDS))


class EstimadorVectorial(StatevectorEstimator):
    """Ejecuta juntos los Z_i del circuito real RY/CX, en doble precisión."""

    def __init__(self):
        super().__init__(default_precision=0.0)
        self.circuito = None
        self.evoluciones = 0
        self.expectativas = 0
        self.max_bytes_estados = 0
        base = np.arange(1 << QUIBITS)
        self.signo_z = 1.0 - 2.0 * ((base[:, None] >> np.arange(QUIBITS)) & 1)

    def preparar(self, circuito):
        if circuito is self.circuito:
            return
        if circuito.num_qubits != QUIBITS or circuito.num_clbits:
            raise ValueError("Circuito incompatible con el estimador RY/CX.")
        base = np.arange(1 << QUIBITS)
        posiciones = {p: i for i, p in enumerate(circuito.parameters)}
        operaciones = []
        for instruccion in circuito.data:
            puerta, bits = instruccion.operation, instruccion.qubits
            q = circuito.find_bit(bits[0]).index
            if puerta.name == "ry":
                i0 = base[(base & (1 << q)) == 0]
                operaciones.append((posiciones[puerta.params[0]], i0, i0 | (1 << q)))
            elif puerta.name == "cx":
                control = ((base >> q) & 1) != 0
                destino = circuito.find_bit(bits[1]).index
                operaciones.append((None, base ^ (control.astype(int) << destino), None))
            else:
                raise ValueError(f"Puerta incompatible: {puerta.name}")
        if sorted(i for i, _, _ in operaciones if i is not None) != list(range(len(posiciones))):
            raise ValueError("Se requiere un parámetro independiente por rotación RY.")
        self.circuito = circuito
        self.operaciones = operaciones

    def simular(self, circuito, angulos):
        self.preparar(circuito)
        estado = np.zeros((len(angulos), 1 << QUIBITS), dtype=np.float64)
        self.evoluciones += len(estado)
        self.max_bytes_estados = max(self.max_bytes_estados, estado.nbytes)
        estado[:, 0] = 1
        coseno = np.cos(angulos * 0.5)
        seno = np.sin(angulos * 0.5)
        for i, i0, i1 in self.operaciones:
            if i is None:
                estado = estado[:, i0]
            else:
                a, b = estado[:, i0], estado[:, i1]
                c, s = coseno[:, i, None], seno[:, i, None]
                estado[:, i0] = c * a - s * b
                estado[:, i1] = s * a + c * b
        return np.square(estado, out=estado) @ self.signo_z

    @staticmethod
    def observable_z(observable):
        (pauli, coef), = observable.items()
        if coef != 1 or len(pauli) != QUIBITS or pauli.count("Z") != 1 or pauli.count("I") != QUIBITS - 1:
            raise ValueError(f"Se requiere un solo Z_i: {observable}")
        return QUIBITS - 1 - pauli.index("Z")

    def _run(self, pubs):
        # EstimatorQNN emite un PUB escalar por observable con los mismos ángulos.
        pub0 = pubs[0]
        forma = pub0.parameter_values.shape
        valores = pub0.parameter_values.as_array(pub0.circuit.parameters)
        resultados = []
        for pub in pubs:
            if (pub.circuit is not pub0.circuit or pub.precision != 0 or pub.observables.shape
                    or not np.array_equal(pub.parameter_values.as_array(pub.circuit.parameters), valores)):
                raise ValueError("Se requieren PUBs exactos, con parámetros compartidos y un Z_i escalar.")
        medidas = self.simular(pub0.circuit, valores.reshape(-1, pub0.circuit.num_parameters))
        for pub in pubs:
            z = self.observable_z(pub.observables.tolist())
            evs = medidas[:, z].reshape(forma)
            self.expectativas += evs.size
            resultados.append(PubResult(
                DataBin(evs=evs, stds=np.zeros_like(evs), shape=forma),
                metadata={"target_precision": 0.0, "circuit_metadata": pub.circuit.metadata},
            ))
        return PrimitiveResult(resultados, metadata={"version": 2})


class GradienteVectorial(BaseEstimatorGradient):
    """Parameter shift exacto de RY, con los seis observables por estado desplazado."""

    def _run(self, circuits, observables, parameter_values, parameters, **options):
        circuito = circuits[0]
        n = len(circuits) // QUIBITS
        p = circuito.num_parameters
        valores = np.asarray(parameter_values).reshape(QUIBITS, n, p)
        parametros = tuple(circuito.parameters)
        if (any(c is not circuito for c in circuits)
                or any(tuple(ps) != parametros for ps in parameters)
                or not np.all(valores == valores[:1])):
            raise ValueError("El gradiente requiere los mismos parámetros para cada Z_i.")
        z = np.array([self._estimator.observable_z(dict(obs.to_list())) for obs in observables])
        por_z = z.reshape(QUIBITS, n)
        if not np.array_equal(por_z, np.broadcast_to(np.arange(QUIBITS)[:, None], por_z.shape)):
            raise ValueError("Orden de observables inesperado en EstimatorQNN.")

        # Agrupar todos los desplazamientos de un lote conserva la misma regla ±π/2.
        diag = np.arange(p)
        grad = np.empty((QUIBITS, n, p))
        for inicio in range(0, n, 16):
            fin = min(inicio + 16, n)
            angulos = valores[0, inicio:fin]
            desplazados = np.broadcast_to(angulos, (2, p, len(angulos), p)).copy()
            desplazados[0, diag, :, diag] += np.pi / 2
            desplazados[1, diag, :, diag] -= np.pi / 2
            evs = self._estimator.simular(circuito, desplazados.reshape(-1, p))
            self._estimator.expectativas += evs.size
            mas, menos = evs.reshape(2, p, len(angulos), QUIBITS)
            grad[:, inicio:fin] = ((mas - menos) * 0.5).transpose(2, 1, 0)
        return EstimatorGradientResult(
            gradients=list(grad.reshape(-1, p)),
            metadata=[{"parameters": ps} for ps in parameters],
            options=Options(**options),
        )


def circuito_qiskit():
    entradas = ParameterVector("x", QUIBITS)
    ansatz = real_amplitudes(QUIBITS, reps=REPS, entanglement="linear")
    original = QuantumCircuit(QUIBITS)
    for i, angulo in enumerate(entradas):
        original.ry(angulo, i)
    original.compose(ansatz, inplace=True)
    compilado = transpile(original, basis_gates=["ry", "cx"], optimization_level=0, seed_transpiler=0)
    obs = tuple(SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], QUIBITS) for i in range(QUIBITS))
    return original, compilado, entradas, ansatz.parameters, obs


def construir_modelo(cuantico, semilla, referencia=False):
    torch.manual_seed(semilla)
    entrada, salida = nn.Linear(len(RASGOS), QUIBITS), nn.Linear(QUIBITS, 1)
    if not cuantico:
        return nn.Sequential(entrada, nn.Tanh(), salida), None
    _, compilado, x, pesos, obs = circuito_qiskit()
    estimador = StatevectorEstimator() if referencia else EstimadorVectorial()
    grad = None if referencia else GradienteVectorial(estimador)
    qnn = EstimatorQNN(
        circuit=compilado, estimator=estimador, gradient=grad, observables=obs,
        input_params=x, weight_params=pesos, input_gradients=True, default_precision=0.0,
    )
    return nn.Sequential(entrada, TorchConnector(qnn), salida), estimador


def dividir_fold(tiempos, horas, presentes, corte, fin):
    ent = indices_oof(tiempos, presentes, corte)
    val = np.flatnonzero((tiempos >= corte) & (tiempos < fin) & (horas % 3 == 0))
    if not ent.size or not val.size or not np.all(presentes[val]):
        raise ValueError(f"Historial OOF o evaluación incompletos para {corte}.")
    return ent, val


def estadisticas(x, y):
    return dict(
        x_media=x.mean(0, dtype=np.float64).astype(np.float32),
        x_desv=x.std(0, dtype=np.float64).clip(1e-6).astype(np.float32),
        y_media=float(y.mean(dtype=np.float64)), y_desv=max(float(y.std(dtype=np.float64)), 1e-6),
        limites=np.percentile(y, PERCENTILES).astype(np.float32),
    )


def recursos(estimador):
    alto = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        rss_pico_proceso_acumulado_bytes=int(alto * (1 if platform.system() == "Darwin" else 1024)),
        circuitos_evolucionados=estimador.evoluciones if estimador else 0,
        expectativas_calculadas=estimador.expectativas if estimador else 0,
        bytes_max_matriz_estado=estimador.max_bytes_estados if estimador else 0,
    )


def corregir(base, residuo, stats):
    pred = base.copy()
    pred[..., CANAL] += ALPHA * np.clip(
        residuo.reshape(base.shape[:-1]) * stats["y_desv"] + stats["y_media"], *stats["limites"]
    )
    if pred.shape != base.shape or not np.isfinite(pred).all():
        raise ValueError("Predicción corregida con forma o valores inválidos.")
    return pred


def entrenar_pareado(cuantico, semilla, x, y, x_val, base, stats, destino):
    inicio = perf_counter()
    modelo, estimador = construir_modelo(cuantico, semilla)
    optim = torch.optim.Adam(modelo.parameters(), lr=LR)
    objetivo = torch.nn.MSELoss()
    orden = np.random.default_rng(semilla)
    mejor, estado, sin_mejora = float("inf"), None, 0
    perdida_epocas = []
    preparacion = perf_counter() - inicio
    inicio = perf_counter()
    for _ in range(EPOCAS):
        suma = 0.0
        for lote in np.array_split(orden.permutation(len(y)), np.arange(LOTE, len(y), LOTE)):
            optim.zero_grad(set_to_none=True)
            perdida = objetivo(modelo(x[lote]), y[lote, None])
            perdida.backward()
            optim.step()
            suma += perdida.item() * len(lote)
        media = suma / len(y)
        if not np.isfinite(media):
            raise ValueError("Pérdida de entrenamiento no finita.")
        perdida_epocas.append(media)
        if media < mejor - MIN_MEJORA_LOSS:
            mejor, sin_mejora = media, 0
            estado = {k: v.detach().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= PACIENCIA:
                break
    tiempo_ent = perf_counter() - inicio
    ent_rec = recursos(estimador)
    modelo.load_state_dict(estado)
    modelo.eval()
    torch.save(estado, destino)
    if estimador is not None:
        estimador.max_bytes_estados = 0
    inicio = perf_counter()
    with torch.no_grad():
        residuo = torch.cat([modelo(lote) for lote in x_val.split(LOTE_INFERENCIA)]).numpy()
    pred = corregir(base, residuo, stats)
    tiempo_inf = perf_counter() - inicio
    total = recursos(estimador)
    inf_rec = {**total}
    for k in ("circuitos_evolucionados", "expectativas_calculadas"):
        inf_rec[k] -= ent_rec[k]
    return pred, dict(
        preparacion_s=preparacion, entrenamiento_s=tiempo_ent, inferencia_s=tiempo_inf,
        inferencia_ms_por_lote_promedio=tiempo_inf * 1000 / ((len(x_val) - 1) // LOTE_INFERENCIA + 1),
        epocas=len(perdida_epocas), epoca_elegida=perdida_epocas.index(mejor) + 1,
        mse_entrenamiento=perdida_epocas,
        parametros=sum(p.numel() for p in modelo.parameters()),
        bytes_parametros=sum(p.numel() * p.element_size() for p in modelo.parameters()),
        entrenamiento_recursos=ent_rec, inferencia_recursos=inf_rec,
        estado_sha256=sha256(destino),
    )


def metricas_completas(pred, y, clima):
    score, _ = metricas(pred, y, clima)
    err = pred - y
    return dict(
        skill=score,
        rmse=dict(zip(CANALES, np.sqrt(np.mean(err ** 2, axis=(0, 1), dtype=np.float64)).tolist())),
        sesgo=dict(zip(CANALES, err.mean(axis=(0, 1), dtype=np.float64).tolist())),
        extremos=diagnosticar_extremos(pred, y),
    )


def comprobar_identidad(mlp, qnn, esperado):
    for clave, valor in esperado.items():
        if not np.array_equal(mlp[clave], valor) or not np.array_equal(qnn[clave], valor):
            raise ValueError(f"ID, fecha, semilla o fold no coincidente: {clave}")
    for corte, _ in FOLDS:
        clave = f"pred_{corte}"
        forma = (len(esperado["semillas"]), len(esperado[f"tiempos_{corte}"]),
                 len(esperado["celdas"]), len(CANALES))
        if mlp[clave].shape != forma or qnn[clave].shape != forma:
            raise ValueError(f"Forma incompatible en los mapas de {corte}: {forma}")
        if (not np.isfinite(mlp[clave]).all() or not np.isfinite(qnn[clave]).all()
                or not np.array_equal(mlp[clave][..., :CANAL], qnn[clave][..., :CANAL])):
            raise ValueError(f"Valores no finitos o diferencia en canales fuera de V: {corte}")


def bootstrap_pareado(mlp, qnn, y, clima, tiempos):
    dias, grupos = np.unique(np.asarray(tiempos, dtype="U8"), return_inverse=True)
    if len(dias) < 2:
        raise ValueError("El bootstrap necesita varios días de evaluación.")
    r = np.random.default_rng(SEMILLA_BOOTSTRAP)
    indices = r.integers(len(dias), size=(BOOTSTRAPS, len(dias)))
    pesos = np.array([np.bincount(i, minlength=len(dias)) for i in indices])

    def rmse_v(pred):
        errores = ((pred[..., CANAL] - y[..., CANAL]) ** 2).sum(axis=-1, dtype=np.float64)
        sumas = np.stack([errores[..., grupos == i].sum(axis=-1) for i in range(len(dias))])
        return np.sqrt((pesos @ sumas) / n.reshape((-1,) + (1,) * (sumas.ndim - 1)))

    n = (pesos @ np.bincount(grupos)) * y.shape[1]
    delta = (rmse_v(mlp) - rmse_v(qnn)) / (4 * rmse_v(clima)[:, None])
    return dict(
        n_dias=len(dias), n_resamples=BOOTSTRAPS,
        ic95_media_semillas=np.percentile(delta.mean(axis=1), [2.5, 97.5]).tolist(),
        ic95_por_semilla=np.percentile(delta, [2.5, 97.5], axis=0).T.tolist(),
    )


def cargar_datos(datos, caches):
    for corte in VENTANAS:
        if not (caches[0] / f"mapas-{corte}.npz").is_file():
            raise FileNotFoundError(f"Falta caché causal V10 para reconstruir V14 ({corte}).")
    g, _, t, x, h, y, bloques = cargar_bloques_hasta_v13(datos, *caches[:2], incluir_adicional=False)
    rasgos = np.full((*y.shape[:-1], len(RASGOS)), np.nan, dtype=np.float32)
    v14 = np.full_like(y, np.nan)
    presentes = np.zeros(len(t), dtype=bool)
    for b in bloques:
        if b["corte"] not in HISTORIAL_OOF:
            continue
        i = b["idx"]
        mapa, _ = prediccion_v14(b, caches[2])
        if mapa.shape != y[i].shape or presentes[i].any() or not np.isfinite(mapa).all():
            raise ValueError(f"Mapas V14 incompatibles para {b['corte']}.")
        v14[i], presentes[i] = mapa, True
        rasgos[i, :, 0] = mapa[..., 3] - b["clima"][..., 3]
        rasgos[i, :, 1] = mapa[..., 2] - b["clima"][..., 2]
        rasgos[i, :, 2] = interpolar_paso(g, x[i, 2])[..., 3]
        rasgos[i, :, 3] = g.dem.ravel()
        fase = h[i, None] * np.float32(2 * np.pi / 24)
        rasgos[i, :, 4], rasgos[i, :, 5] = np.sin(fase), np.cos(fase)
    return g.forma, t, h, y, v14, rasgos, presentes


def referencias_clasicas(x, y, x_val, base, verdad, clima, stats):
    referencias = {}
    for nombre in ("ridge", "rff"):
        if nombre == "rff":
            rff = RBFSampler(gamma=1 / len(RASGOS), n_components=COMPONENTES_RFF, random_state=SEMILLA_MUESTRA)
            f_ent, transformar = rff.fit_transform(x), rff.transform
        else:
            f_ent, transformar = x, np.asarray
        media = f_ent.mean(axis=0)
        f = (f_ent - media).astype(np.float64)
        w = np.linalg.solve(f.T @ f + PENALIZACION * len(f) * np.eye(f.shape[1]), f.T @ y)
        estimaciones = [(transformar(x_val[i:i + LOTE_INFERENCIA]) - media) @ w
                        for i in range(0, len(x_val), LOTE_INFERENCIA)]
        pred = corregir(base, np.concatenate(estimaciones) + y.mean(), stats)
        referencias[nombre] = metricas_completas(pred, verdad, clima)
    return referencias


def configuracion(run_id):
    original, compilado, *_ = circuito_qiskit()
    return dict(
        run_id=run_id, inicio_utc=datetime.now(timezone.utc).isoformat(),
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        plataforma=platform.platform(), dispositivo="cpu",
        versiones={n: version(n) for n in ("torch", "numpy", "qiskit", "qiskit-machine-learning",
                                          "scikit-learn", "scipy")},
        python=platform.python_version(), torch_hilos=torch.get_num_threads(),
        canal="V", base="V14 causal OOF, cachés de componentes MPS", objetivo="WRF−V14",
        rasgos=RASGOS, climatologia="WRF por celda y hora UTC, anterior al corte de cada mapa OOF",
        normalizacion="media y desv. de las 4000 muestras del fold, mínima 1e-6",
        folds=FOLDS, mascara_eval="UTC % 3 == 0", historial_oof=HISTORIAL_OOF,
        holdout=dict(corte=FOLDS[-1][0], usado_en_seleccion_v17=True,
                     usado_para_ajustar_este_experimento=False, independiente_proyecto=False),
        semillas=SEMILLAS, semilla_muestra=SEMILLA_MUESTRA, muestras=MUESTRAS,
        semilla_bootstrap=SEMILLA_BOOTSTRAP, n_bootstrap=BOOTSTRAPS,
        agregado_skill="media del skill de las tres semillas, sin promediar predicciones",
        mlp="Linear(6,6) → tanh → Linear(6,1)",
        qnn="Linear(6,6) → EstimatorQNN/TorchConnector → Linear(6,1)",
        optimizador="Adam", lr=LR, perdida="MSE", epocas_max=EPOCAS, lote=LOTE,
        lote_inferencia=LOTE_INFERENCIA, parada=dict(
            metrica="MSE en lotes de entrenamiento durante la época", paciencia=PACIENCIA,
            min_mejora=MIN_MEJORA_LOSS,
        ),
        alpha=ALPHA, clip_percentiles=PERCENTILES, epsilon=EPSILON,
        secundarios=dict(ridge_penalizacion=PENALIZACION, rff_componentes=COMPONENTES_RFF,
                         rff_gamma=1 / len(RASGOS), rff_semilla=SEMILLA_MUESTRA),
        guardrails=dict(max_rmse_v_rel_v14=MAX_RMSE_V, max_rmse_extremo_rel=MAX_RMSE_EXTREMO,
                        max_aumento_sesgo_abs_v_ms=MAX_AUMENTO_SESGO,
                        aplicar_a="cada semilla; V14 y MLP como referencia en viento intenso y sesgo"),
        circuito=dict(
            qubits=QUIBITS, codificacion="RY por qubit (1 capa)", ansatz="RealAmplitudes lineal",
            reps=REPS, observables=[f"Z_{i}" for i in range(QUIBITS)],
            profundidad_original=original.depth(), profundidad_transpilada=compilado.depth(),
            puertas_original=dict(original.count_ops()), puertas_transpilado=dict(compilado.count_ops()),
            basis_gates=["ry", "cx"], optimizacion=0, semilla_transpilador=0,
            backend="StatevectorEstimator V2 por lotes, exacto, NumPy float64, CPU",
            gradiente="parameter shift exacto ±π/2, incluidos los ángulos de entrada",
            shots=None, precision=0, usa_hardware_cuantico=False,
        ),
    )


def guardrails(v14, mlp, qnn):
    controles = dict(
        rmse_v=qnn["rmse"]["V"] <= MAX_RMSE_V * v14["rmse"]["V"],
        sesgo_v=all(abs(qnn["sesgo"]["V"]) <= abs(ref["sesgo"]["V"]) + MAX_AUMENTO_SESGO
                    for ref in (v14, mlp)),
    )
    extremo = "V_viento_intenso"
    for nombre, ref in (("v14", v14), ("mlp", mlp)):
        q, r = qnn["extremos"][extremo], ref["extremos"][extremo]
        controles[f"rmse_extremo_vs_{nombre}"] = q["rmse"] <= MAX_RMSE_EXTREMO * r["rmse"]
        controles[f"sesgo_extremo_vs_{nombre}"] = abs(q["sesgo"]) <= abs(r["sesgo"]) + MAX_AUMENTO_SESGO
    return controles


def escribir_json(ruta, objeto):
    temporal = ruta.with_suffix(".json.tmp")
    temporal.write_text(json.dumps(objeto, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporal.replace(ruta)


def ejecutar():
    inicio = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run_id = str(uuid4())
    SALIDA.mkdir(parents=True, exist_ok=True)
    destino_pesos = SALIDA / run_id
    destino_pesos.mkdir()
    config = configuracion(run_id)
    escribir_json(SALIDA / "configuracion.json", config)

    datos = ROOT / "data"
    caches = [ROOT / f"salidas/experimentos_v{n}_mps/cache" for n in (12, 13, 14)]
    archivos = [datos / f for f in ("train.npz", "static.npz")]
    archivos.extend(caches[0] / f"mapas-{c}.npz" for c in VENTANAS)
    for c in HISTORIAL_OOF:
        for indice, prefijo in ((0, "unet-U3_unet24_anclado"), (1, "unet-U2_unet32_extremos"),
                                (1, "unet-U4_sat_viento"), (2, "unet-U5_geo"), (2, "m1-analog")):
            ruta = caches[indice] / f"{prefijo}-{c}.npz"
            alternativa = caches[0] / ruta.name
            archivos.append(alternativa if prefijo == "unet-U2_unet32_extremos" and alternativa.exists() else ruta)
    fuentes = [Path(__file__).resolve(), *(ROOT / f"train/{n}.py" for n in (
        "experimento_v19_residuo", "experimento_v15", "experimento_v14", "experimento_v13",
        "experimento_v17", "calibrar_residuos", "afinar_viento", "probar_moe", "mejorar", "entrenar_v14",
    )), ROOT / "app/modelo.py", ROOT / "app/modelo_hibrido.py"]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in archivos}
    hashes_codigo = {str(p.relative_to(ROOT)): sha256(p) for p in fuentes}
    forma, t, h, y, v14, rasgos, presentes = cargar_datos(datos, caches)
    if forma != (70, 35) or (t[1:] <= t[:-1]).any():
        raise ValueError("Grilla WRF o timestamps oficiales inválidos.")
    celdas = np.arange(np.prod(forma), dtype=np.int32)
    identidad = dict(run_id=np.array(run_id), folds=np.array([c for c, _ in FOLDS]),
                     semillas=np.array(SEMILLAS), celdas=celdas, forma_grilla=np.array(forma))
    mlp, qnn, pendientes = {}, {}, []
    for corte, fin in FOLDS:
        ent, val = dividir_fold(t, h, presentes, corte, fin)
        identidad[f"tiempos_{corte}"] = t[val]
        n_celdas = len(celdas)
        indices = np.random.default_rng(SEMILLA_MUESTRA).choice(len(ent) * n_celdas, MUESTRAS, replace=False)
        i, j = ent[indices // n_celdas], indices % n_celdas
        muestra_x = rasgos[i, j]
        muestra_y = y[i, j, CANAL] - v14[i, j, CANAL]
        stats = estadisticas(muestra_x, muestra_y)
        x_ent = (muestra_x - stats["x_media"]) / stats["x_desv"]
        x_val = (rasgos[val].reshape(-1, len(RASGOS)) - stats["x_media"]) / stats["x_desv"]
        y_ent = (muestra_y - stats["y_media"]) / stats["y_desv"]
        if not all(np.isfinite(a).all() for a in (x_ent, x_val, y_ent)):
            raise ValueError(f"Normalización no finita para {corte}.")
        base = v14[val]
        verdad = y[val]
        clima_horas = np.stack([y[(t < corte) & (h == hora)].mean(0) for hora in range(24)])
        clima = clima_horas[h[val]]
        costos = []
        pred = ([], [])
        print(f"{corte}: {len(ent)} horas OOF; {len(val)} horas de evaluación", flush=True)
        for semilla in SEMILLAS:
            costo = {}
            for armado, (cuantico, nombre) in enumerate(((False, "mlp"), (True, "qnn"))):
                pesos = destino_pesos / f"{corte}-{nombre}-{semilla}.pt"
                p, rec = entrenar_pareado(
                    cuantico, semilla, torch.from_numpy(x_ent), torch.from_numpy(y_ent),
                    torch.from_numpy(x_val), base, stats, pesos,
                )
                pred[armado].append(p)
                costo[nombre] = dict(rec, estado=str(pesos.relative_to(SALIDA)))
                print(f"  {nombre} s{semilla}: ajuste {rec['entrenamiento_s']:.2f}s, "
                      f"inferencia {rec['inferencia_s']:.2f}s", flush=True)
            costos.append(costo)
        mlp[f"pred_{corte}"], qnn[f"pred_{corte}"] = map(np.stack, pred)
        muestreo = np.column_stack((i, j)).astype("<i4")
        np.save(destino_pesos / f"{corte}-muestra.npy", muestreo, allow_pickle=False)
        meta = dict(
            corte=corte, fin_exclusivo=fin, periodo="holdout_reutilizado_en_v17" if corte == FOLDS[-1][0] else "desarrollo",
            horas_oof=len(ent), desde_oof=str(t[ent[0]]), hasta_oof=str(t[ent[-1]]),
            desde_eval=str(t[val[0]]), hasta_eval=str(t[val[-1]]), horas_eval=len(val),
            base_mapas_sha256=hashlib.sha256(base.tobytes()).hexdigest(),
            muestra_sha256=hashlib.sha256(muestreo.tobytes()).hexdigest(),
            estadisticas={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in stats.items()},
        )
        pendientes.append((meta, base, verdad, clima, costos, x_ent, y_ent, x_val, stats))

    mlp.update(identidad)
    qnn.update(identidad)
    comprobar_identidad(mlp, qnn, identidad)
    detalle = []
    for meta, base, verdad, clima, costos, x_ent, y_ent, x_val, stats in pendientes:
        corte = meta["corte"]
        pm, pq = mlp[f"pred_{corte}"], qnn[f"pred_{corte}"]
        m14 = metricas_completas(base, verdad, clima)
        por_semilla = []
        for s, pred_m, pred_q, costo in zip(SEMILLAS, pm, pq, costos, strict=True):
            m, q = metricas_completas(pred_m, verdad, clima), metricas_completas(pred_q, verdad, clima)
            por_semilla.append(dict(
                semilla=s, mlp=m, qnn=q, delta_skill=q["skill"] - m["skill"],
                delta_qnn_v14=q["skill"] - m14["skill"], delta_mlp_v14=m["skill"] - m14["skill"],
                guardrails=guardrails(m14, m, q), costo=costo,
            ))
        medios = {a: float(np.mean([s[a]["skill"] for s in por_semilla])) for a in ("mlp", "qnn")}
        meta.update(
            v14=m14, por_semilla=por_semilla, skill_medio={**medios, "v14": m14["skill"]},
            delta_skill=medios["qnn"] - medios["mlp"],
            delta_qnn_v14=medios["qnn"] - m14["skill"], delta_mlp_v14=medios["mlp"] - m14["skill"],
            bootstrap=bootstrap_pareado(pm, pq, verdad, clima, identidad[f"tiempos_{corte}"]),
            referencias_secundarias=referencias_clasicas(x_ent, y_ent, x_val, base, verdad, clima, stats),
            tiempos_total_s={a: {k: sum(s[a][k] for s in costos)
                                for k in ("entrenamiento_s", "inferencia_s")} for a in ("mlp", "qnn")},
        )
        detalle.append(meta)
        print(f"{corte}: {m14['skill']:.8f} / {medios['mlp']:.8f} / {medios['qnn']:.8f}; "
              f"delta {meta['delta_skill']:+.8f}", flush=True)

    deltas = [f["delta_skill"] for f in detalle]
    ci = detalle[-1]["bootstrap"]["ic95_media_semillas"]
    gate = dict(
        desarrollo=all(d > EPSILON for d in deltas[:-1]),
        holdout_ci_positivo=ci[0] > 0,
        guardrails=all(all(s["guardrails"].values()) for f in detalle for s in f["por_semilla"]),
        holdout_independiente_proyecto=config["holdout"]["independiente_proyecto"],
    )
    gate["pasa_gate_numerico"] = gate["desarrollo"] and gate["holdout_ci_positivo"] and gate["guardrails"]
    gate["promovible"] = gate["pasa_gate_numerico"] and gate["holdout_independiente_proyecto"]

    rutas = [SALIDA / f"predicciones_{brazo}_qiskit.npz" for brazo in ("sin", "con")]
    temporales = [p.with_suffix(".tmp.npz") for p in rutas]
    for ruta, registros in zip(temporales, (mlp, qnn), strict=True):
        np.savez_compressed(ruta, **registros)
    with np.load(temporales[0], allow_pickle=False) as a, np.load(temporales[1], allow_pickle=False) as b:
        comprobar_identidad(a, b, identidad)
    for temporal, final in zip(temporales, rutas, strict=True):
        temporal.replace(final)
    informe = dict(
        run_id=run_id, configuracion=config, archivos_sha256=hashes, codigo_sha256=hashes_codigo,
        predicciones_sha256={p.name: sha256(p) for p in rutas},
        detalle=detalle, rango_observado=[min(deltas), max(deltas)],
        media_delta=float(np.mean(deltas)), mediana_delta=float(np.median(deltas)),
        gate=gate, rss_pico_proceso_bytes=recursos(None)["rss_pico_proceso_acumulado_bytes"],
        duracion_s=perf_counter() - inicio,
    )
    ruta = SALIDA / "comparacion_pareada.json"
    escribir_json(ruta, informe)
    print(f"IC95 holdout {ci}; gate {gate}; {ruta}", flush=True)


if __name__ == "__main__":
    ejecutar()
