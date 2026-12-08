# Continuar V15 con Codex

**Resultado del 7 de diciembre de 2026.** El backtest V15 MPS terminó y rechazó la corrección. V15 ganó 1 de 12 tramos frente a V14 MPS. Consulta las métricas y la ruta de reproducción en [CONTINUIDAD.md](CONTINUIDAD.md#resultado-del-backtest-v15-mps--7-de-diciembre-de-2026).

## Encargo

Continúa el trabajo de Cordillera V15 en este mismo repositorio y termina el backtest causal. Si pasa la validación, genera `submission_v15.csv`. No repitas trabajo ya hecho ni cambies el criterio de evaluación para ahorrar tiempo.

Antes de ejecutar algo, lee `AGENTS.md`, `docs/CONTEXTO_PROYECTO.md` y la sección más reciente de `CONTINUIDAD.md`.

## Estado comprobado

- La rama local es `main` y ya tenía dos commits por delante de `origin/main`. Hay cambios locales sin commit; no los descartes ni hagas `reset`, `checkout`, `clean`, `amend` o force-push.
- V14 MPS ya se entrenó con V13 MPS. Checkpoint: `salidas/candidato_v14_mps/cordillera_v14.npz`, SHA-256 `0a2176c8e7b83717b63d835720ee871304851388f4bbe1d257bac0a7a01cdcfe`. CSV base: `salidas/candidato_v14_mps/submission_v14.csv`, SHA-256 `3a9be847828d00b4cf665a3d944ecae2c86904a4c4566cd3611b4ca428520d88`. El checkpoint mide 104,96 MiB; déjalo fuera de Git.
- Ese artefacto MPS es experimental. No le atribuyas el **0,50378 de Kaggle**, que el equipo reportó para otro envío. V13 MPS tuvo diferencias elevadas entre PyTorch y NumPy en U2–U4.
- Los scripts de V15 y sus pruebas ya están creados: `train/experimento_v15.py`, `train/entrenar_v15.py`, `train/estructuras_aprendizaje.py` y `tests/test_experimento_v15.py`. La suite pasó con 27 pruebas; también pasaron `compileall` y `git diff --check`.
- La generación de cachés causales V12 MPS terminó. `salidas/experimentos_v12_mps/cache/` contiene predicciones U3 para las cinco ventanas evaluadas, incluido el corte adicional. La variante `U3_unet24_anclado|w0.15|todos` ganó 12/12, con delta medio `+0.0042389` y mínimo `+0.0015899`; es una validación local, no un nuevo puntaje de Kaggle.

## Orden de trabajo

1. Comprueba que no siga activo el comando `train.experimento_v12` que escribe en `salidas/experimentos_v12_mps/` y confirma que las cinco cachés U3 y `resultados_v12_u3.json` existan. No repitas esta etapa si ya terminó.
2. Con V12 completo, genera las cachés V13 causales:

   ```bash
   CORDILLERA_TORCH_DEVICE=mps .venv/bin/python -m train.experimento_v13 --cache-v12 salidas/experimentos_v12_mps/cache --destino salidas/experimentos_v13_mps --modo ensamble --incluir-adicional
   ```

3. Después genera las cachés V14:

   ```bash
   CORDILLERA_TORCH_DEVICE=mps .venv/bin/python -m train.experimento_v14 --cache-v12 salidas/experimentos_v12_mps/cache --cache-v13 salidas/experimentos_v13_mps/cache --destino salidas/experimentos_v14_mps --modo ensamble --incluir-adicional
   ```

4. Ejecuta el backtest V15:

   ```bash
   .venv/bin/python -m train.experimento_v15
   ```

   El programa debe comparar los 12 registros causales, incluidos los dos del corte adicional del 23 de junio. Solo acepta V15 si al menos un registro mejora y ninguno retrocede. Si lo rechaza o faltan registros, no cambies el umbral ni generes un CSV.

5. Solo si `salidas/experimentos_v15_mps/resultados_v15.json` indica `"aceptado": true`, exporta:

   ```bash
   .venv/bin/python -m train.entrenar_v15
   ```

   El destino es `salidas/candidato_v15_mps/submission_v15.csv`. El exportador comprueba que V14 coincide con su CSV y verifica 646 800 filas, encabezado, IDs, finitud y rango de RH. Registra el SHA-256.

## Reglas para ahorrar tiempo sin perder validez

- Usa MPS y conserva las carpetas de caché indicadas. No corras otro entrenamiento que compita por la GPU mientras un experimento MPS siga activo.
- No repitas V14 final: sus pesos y CSV MPS ya existen. El trabajo pendiente es producir predicciones causales por ventana y evaluar la corrección.
- No reduzcas las ventanas, cambies las fechas de corte ni ajustes árboles con datos del bloque que evalúan. Si encuentras una optimización que mantenga esos invariantes y reutilice exactamente las mismas predicciones, pruébala con una comparación antes/después.
- Si algo falla, conserva los artefactos, informa el error concreto y actualiza `CONTINUIDAD.md`. No presentes V15 como ganador sin resultados.

## Cierre

Al terminar, actualiza `CONTINUIDAD.md`, `README.md` y `REPORTE_PRODUCTO.md` con los resultados medidos. Ejecuta:

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m compileall -q train tests
git diff --check
```

Revisa el diff y añade solo archivos del proyecto. No incluyas `data/`, `salidas/`, CSV generados, checkpoints, `.venv/` ni `.impeccable/`. El usuario pidió publicar en `main`; haz push normal solo después de comprobar las pruebas y los archivos staged. No fuerces ni reescribas el historial.
