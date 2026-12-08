# Continuidad de Cordillera

Actualización: 8 de diciembre de 2026, Lima. Este archivo se puede editar al cerrar cada tanda de experimentos.

## Estado de Kaggle registrado por el equipo

| Archivo enviado | Puntaje público informado por el equipo |
| --- | ---: |
| `submission.csv` | 0,37420 |
| `submission_v2.csv` | 0,42730 |
| `submission_v3.csv` | 0,44985 |
| `submission_v4.csv` | 0,45394 |
| `submission_v6.csv` | 0,48426 |
| `submission_v7.csv` | 0,48548 |
| `submission_v8.csv` | 0,48959 |
| `submission_v9.csv` | 0,49199 |
| `submission_v10.csv` | 0,49236 |
| `submission_v11.csv` | 0,49273 |
| `submission_v12.csv` | 0,49718 |
| `submission_v13.csv` | 0,49978 |
| `submission_v14.csv` | 0,50378 |
| `submission_v16.csv` | 0,50315 |
| `submission_v17.csv` | 0,50664 |
| `submission_v18.csv` | 0,50886 |

El equipo reporta estos puntajes públicos. Falta adjuntar los comprobantes de Kaggle. V18 ganó **0,00222** frente a V17 y queda a **0,02511** del líder informado (**0,53397**). El resultado privado sigue pendiente. [Contexto para retomar el proyecto](docs/CONTEXTO_PROYECTO.md)

### V18 MPS · 8 de diciembre

- V18 entrenó dos semillas adicionales por rama U2, U3, U4 y U5 con las 2 935 horas oficiales. Promedió las salidas con la semilla original, conservó M1 y aplicó las correcciones V17. Los ocho entrenamientos tomaron aproximadamente **28:12** en MPS.
- La prueba causal del 16 de junio comparó el ensamble con V14 MPS. Registró **+0,00149944** en las horas del CSV, **+0,00021186** en las de control y **+0,00160646** en todas las horas. El control quedó bajo el mínimo **+0,0005**. Se generó el candidato con la excepción que registra `train/exportar_v18_autorizado.py`. Falta medir las demás ventanas y un periodo independiente para la combinación completa.
- El exportador reprodujo V14 y V17, y verificó en V18 las **646 800 filas**, el encabezado, el orden exacto de los IDs, la finitud y el rango de RH. CSV local: `salidas/candidato_v18_mps/submission_v18.csv`, SHA-256 `df1a5d78978caa16280fa95bcefe8be99d1169af4e0bb160fd16e95723b1fc8b`.
- Los ocho pesos adicionales y el manifiesto de verificación están en el [release de artefactos](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/artefactos-2026-12-08). El paquete `cordillera-v18-pesos.tar.gz` tiene SHA-256 `eab8dbddfb14cce52feb5a20d525c8dfd1acbb971ce88515ad82377e0e849b34`. Requiere los pesos V10, V11 y V14 MPS y la corrección V17, identificados por hash en el manifiesto.

### Ciclo posterior a V18 · control causal y viento

- `python -m train.diagnosticar_v18` reprodujo el *skill* de V17 exactamente en los tres tramos del 16 de junio y comparó el ensamble V18 completo, incluida la corrección. Las diferencias V18−V17 fueron **+0,00145961**, **+0,00020156** y **+0,00158875** en horario CSV, control y todas las horas. Es desarrollo reutilizado.
- En las horas del CSV, el RMSE de V18 fue **8,29918 pp** de RH, **0,81084 K** de T, **1,54436 m/s** de U y **1,48756 m/s** de V. En 10 711 celdas-hora con rapidez WRF ≥8 m/s, el sesgo de rapidez fue **−3,18880 m/s** y el RMSE **4,12897 m/s**. La RH ≥90 % también retrocedió frente a V17 (RMSE **11,02692 → 11,08507 pp**).
- Corre `CORDILLERA_TORCH_DEVICE=mps python -m train.experimento_v18_bagging --destino salidas/experimentos_v19_base_v18_mps`. Reutiliza las ocho cachés del 16 de junio y entrena las del 1 de junio. Lee `entrenamiento.log` en ese destino. Al terminar, pasa ese directorio a `train.diagnosticar_v18 --experimento` para comparar la combinación completa en ambos cortes. No confundas este ciclo con `train/experimento_v19_residuo.py`, que ya fue evaluado y rechazado.
- Una rampa sintética con las latitudes oficiales confirmó que el redimensionado por índices de U4 entrega un gradiente latitudinal invertido frente al nivel de acople WRF (correlación de Pearson **−1,000000**). La rama fina sí usa coordenadas geográficas. El ensayo sintético comprueba el desacople; medir si remuestrear los rasgos U4 por coordenadas tras el reentrenamiento mejora las predicciones.
- Después de aislar el remuestreo, comparar una pérdida auxiliar sobre componentes del error paralela y perpendicular al vector WRF en rapidez ≥8 m/s. Mantener MSE en U/V y usar las mismas semillas, fechas y mezcla del control. Diagnosticar RH seca y saturada por separado. [Downscaling de viento con dirección y relieve](https://doi.org/10.1029/2025EA004991).
- Los doce tramos históricos incluyen horas solapadas. Para promover, hace falta además un bloque independiente que no intervenga en la selección. Comparar Qiskit con un control clásico bajo el mismo protocolo cuando exista señal reproducible en el objetivo elegido. [Índice de salidas](salidas/README.md).

El piloto U4 geográfica usa las tres semillas de U4 en los dos cortes de V18 disponibles. Sustituye el remuestreo por índices por una interpolación en las coordenadas WRF de la rejilla interna. Comparte el entrenador, los pesos de mezcla, las ramas restantes y las correcciones causales con V18. Exige los cinco tramos de este piloto por encima de **+0,0005**, con regresión relativa máxima de **0,5 %** por canal y en los regímenes de RH seca, RH saturada y viento fuerte. El piloto solo decide si merece extenderse. No genera un CSV ni acredita los 12 tramos.

```bash
CORDILLERA_TORCH_DEVICE=mps python -u -m train.continuar_u4_geografica --publicar-main
```

El ejecutor espera a que el control V18 libere su bloqueo, conserva las semillas terminadas y publica únicamente las métricas agregadas del control y del piloto en `main`, también si pierde. El log del Mac queda en `salidas/experimentos_u4_geografica_mps/continuar.log`. Si un push falla, conserva los artefactos y registra la publicación pendiente. Consulta el proceso local antes de volver a lanzar MPS.

- **Piloto U4 geográfica terminado (17 min 32 s).** Mejoró frente a V18 en los cinco tramos del 1 y 16 de junio. Los dos tramos del 1 de junio quedaron bajo el margen (+0,000473 y +0,000462), así que se rechazó. En el horario CSV del 16 de junio, el RMSE de rapidez con viento fuerte bajó de 4,12897 a 4,11916 m/s, y el RMSE de RH saturada bajó de 11,08507 a 11,01575 pp. [Métricas del piloto](salidas/progreso_u4_geografica.json).
- **Siguiente comparación de desarrollo.** Probar un único factor fijo de 1,25 sobre la diferencia de mapas U4 geográfica − U4 original, elegida después de observar el piloto. Mantener el margen +0,0005, guardrails de 0,5 %, las mismas horas y la corrección V17 en ambos lados. Todavía son las mismas ventanas de desarrollo. En paralelo, preparar un tercer corte causal de V18 del 16 de mayo para una comparación fuera de esas dos ventanas. Los artefactos anteriores permanecen en sus carpetas.
- **Mezcla ×1,25 rechazada.** Validó por hash y reutilizó 12 mapas de semillas U4. Corrió en 9,19 s. El 1 de junio empeoró respecto al piloto ×1 y quedó en +0,000448 y +0,000432 frente a V18. El 16 de junio registró +0,001303, +0,000898 y +0,001228. Se mantiene V18. Gemini Hydrogen revisó los riesgos de extrapolación y Codex Sol verificó los cortes adicionales. El nuevo control de mayo se inició en MPS a las 03:45 Lima con dos semillas por rama U2–U5, además de las originales. Su log queda en `salidas/experimentos_v18_mayo16_mps/entrenamiento.log`.
- **Control del 16 de mayo terminado en 18 min 33 s.** Se verificaron los SHA-256 de las ocho predicciones causales. V18 completo superó a V17 en horario CSV (**+0,00126686**), control (**+0,00156961**) y todas las horas (**+0,00132460**). En el tramo de control el RMSE de RH creció **0,661 %**, por encima del límite de **0,5 %**. Allí el RMSE de rapidez con viento intenso subió de 3,96528 a 3,98211 m/s y el de RH saturada bajó de 9,69982 a 9,48697 pp. [Métricas de los ocho tramos de desarrollo](salidas/progreso_u4_geografica.json).
- **Ablación de RH de V17 dentro de V18, descartada.** Los otros tres canales se mantienen en V18. El cambio exacto del *skill* se obtiene como `(RMSE_RH_V18 − RMSE_RH_V17) / (4 × RMSE_RH_climatología)` a partir de los dos `diagnostico_v18.json` anteriores. Los deltas en orden cronológico y de tramo fueron **+0,000478**, **+0,000706**, **+0,000456**, **−0,000404**, **−0,000385**, **+0,000260**, **+0,000398** y **+0,000162**. Cinco tramos también empeoraron al menos un extremo de RH por encima de **0,5 %**. Una sustitución global pierde la mejora en RH del 1 de junio.
- **Control del 1 de mayo terminado en 14 min 53 s.** Se verificaron las ocho cachés por SHA-256. El ajuste usó 1 520 horas, hasta el 30 de abril a las 23 UTC. V18 mejoró ambos tramos frente a V17 (**+0,00213780** y **+0,00216158**), con menor RMSE en los cuatro canales. El RMSE de rapidez en viento fuerte subió de **4,66651 a 4,67564 m/s** en el tramo CSV. V18 lleva diez tramos de desarrollo comparados con V17. Persisten la regresión de humedad del 16 de mayo y la mejora inferior al margen en el control del 16 de junio.
- **Control del 23 de junio.** Ajusta ocho semillas adicionales con las 2 743 horas anteriores al corte. Reproduce V14 antes de entrenar y V17 antes de publicar. Usa los cachés históricos con sufijo `-adicional` y las mismas correcciones causales, con dos tramos sobre 192 horas. El bloque ya está contenido en el del 16 de junio. Es desarrollo reutilizado. Los resultados previos y el exportador autorizado de V18 conservan sus huellas.
- **Doce tramos históricos completos.** El corte del 23 de junio terminó en 26 min 46 s, con ocho hashes comprobados y deltas de V18−V17 de **+0,00257409** en horario CSV y **+0,00180113** en todas las horas. En horario CSV, V18 redujo el RMSE de los cuatro canales y el de viento fuerte pasó de **3,49089 a 3,46590 m/s**. En conjunto V18 ganó por signo **12/12** y por margen **11/12**, con delta mínimo **+0,00020156** y medio **+0,00183578**. También hubo cinco tramos cuya RH seca o saturada superó el límite relativo de **0,5 %**. No se ha verificado un bloque oficial intacto que cumpla la prueba independiente. Se mantiene el CSV V18 ya reportado.
- **Siguiente piloto U5.** Quitar solo la pérdida escalar auxiliar de rapidez (peso **0,15 → 0**) en las dos semillas extra U5 de cada corte de junio. Conservar semilla U5 original, MSE por canal, pesos por extremos, preprocesamiento, ramas U2–U4/M1 y correctores V17. El término escalar usa la rapidez en todos los regímenes y puede entrar en tensión con el ajuste de U/V. Esta ablación mide ese efecto antes de plantear una pérdida vectorial. La variante necesita superar **+0,0005** y el límite de **0,5 %** por canal y extremo en los cinco tramos. Son ventanas de desarrollo; este piloto no exporta un CSV.
- **U5 sin penalización escalar, rechazada.** Se verificaron los hashes de las cuatro semillas. En **17 min 45 s** ganó tres tramos por signo y ninguno por margen. Los deltas frente a V18 fueron **+0,00027491**, **+0,00025673**, **−0,00019610**, **+0,00027413** y **−0,00020791**. [Métricas completas](salidas/progreso_u4_geografica.json).
- **Piloto U5 vectorial.** Mantiene el peso auxiliar **0,15** y reemplaza el término de rapidez escalar por **1,5 × error paralelo² + 0,25 × error perpendicular²** al vector WRF. El término solo actúa con rapidez WRF de **8 m/s o más**, durante el entrenamiento. Se reentrenan las mismas cuatro semillas extra de junio. Se conservan el MSE, el resto del ensamble y el criterio del piloto anterior. El entrenador experimental comparte la arquitectura de U5 y mantiene intacto el código fijado por los hashes de V18.
- **U5 vectorial rechazada tras 17 min 48 s.** Redujo el RMSE de rapidez en viento fuerte en los cinco tramos, entre **0,00831 y 0,01646 m/s**. El *skill* empeoró en los dos tramos del 1 de junio y ninguno alcanzó el margen de **+0,0005**. Gemini Hydrogen comprobó las ecuaciones, la máscara usada solo en el entrenamiento y el control pareado.
- **Prueba de aplicación por régimen.** Usar la salida U5 vectorial solo para U/V donde la rapidez interpolada del GFS de la hora actual sea de al menos **6 m/s**. Conservar RH/T, el resto de celdas, la semilla U5 original y las demás ramas. La regla se eligió tras ver el piloto vectorial y se mide en los mismos cinco tramos de desarrollo. El criterio de aceptación se conserva. Reutiliza los mapas y no reentrena.

```bash
python -m train.validar_u4_siguiente mezcla --publicar-main
CORDILLERA_TORCH_DEVICE=mps python -u -m train.validar_u4_siguiente mayo --publicar-main
CORDILLERA_TORCH_DEVICE=mps python -u -m train.validar_u4_siguiente mayo --corte 2024050100 --publicar-main
CORDILLERA_TORCH_DEVICE=mps python -u -m train.experimento_v18_adicional --publicar-main
CORDILLERA_TORCH_DEVICE=mps python -u -m train.experimento_u5_sin_rapidez --publicar-main
CORDILLERA_TORCH_DEVICE=mps python -u -m train.experimento_u5_sin_rapidez --vectorial --publicar-main
python -m train.experimento_u5_vectorial_gfs --publicar-main
```

El puntaje de V17 y el puesto son datos informados por el equipo, aún sin recibo adjunto. La métrica oficial es un *skill score* normalizado contra la climatología; no es RMSE y no se traduce directamente desde las ventanas locales. El público y el privado evalúan particiones distintas. No uses el 12/12 local como pronóstico del leaderboard.

## Candidatos y pruebas

- Se comprobó que los **264 tiempos evaluados** del CSV son cada tres horas UTC, a las 00, 03, 06, 09, 12, 15, 18 y 21. El archivo pide las 2 450 celdas por hora. Se conserva la inferencia para cada hora del visor.
- El protocolo actual exige ajustar antes del 16 de junio. Comparar en mayo y junio sin usar observaciones posteriores al corte respectivo. El propietario autorizó un candidato separado con todo el entrenamiento oficial. V5 conserva la arquitectura congelada de v4 y vuelve a ajustar sus pesos. La validación se toma del modelo que dejó esas fechas fuera.
- V5 fue ajustada con las **2 935 horas oficiales hasta el 30 de junio** conservando la arquitectura de v4. Pesos y CSV en `salidas/candidato_v5/`. El exportador falló inicialmente al reducir timestamps Unicode con NumPy. Se corrigió el chequeo de fechas y se regeneró el CSV del checkpoint ya entrenado. El notebook se ejecutó completo y reprodujo los pesos y el CSV byte por byte.
- Se probaron 18 configuraciones de regularización, hora, recencia y ponderación de horas evaluadas con 3 pesos de la CNN en dos cortes. Dar peso 4 a las horas evaluadas mejoró junio y empeoró mayo. Se mantiene el entrenamiento que cubre las horas del visor.
- Los expertos separados de termodinámica y viento mejoraron ambos cortes en la exploración. V6 mejoró los cortes de abril, mayo y junio en el horario evaluado. Puntajes de v4 frente a la arquitectura de v6: abril 0,21160 → 0,21429, mayo 0,35449 → 0,35853, junio 0,38343 → 0,38681. El notebook v6 terminó y dejó los artefactos en `salidas/candidato_v6/`. Una segunda ejecución por CLI reprodujo el CSV y los pesos byte por byte. El puntaje de v5 sigue sin confirmarse.

| Modelo | SHA-256 del checkpoint | SHA-256 del CSV |
| --- | --- | --- |
| v5 | `77c5b93f394053ca1189304f14c75772f60020c16da8e5eeff965f9089c7cdda` | `c4961a2d8b9209cbf7bfc0d6af46a8e9666730a384bde81fb69bfccbbaea7fcc` |
| v6 | `7b91912ac148a05c6aa8b8d4e58761d37c77e5bc48c31d6ebcc56615f3413ab3` | `02c83c01aec222f8e342e024d9b22a1d914a75f8351b47be3d73ee0b1e2dbdca` |
| v7 | `b63f465111c0398b1fb0506ef464d9309e2f3c9756a9b7076afb03e889a387a9` | `c78b50d3cf5ca962eaf6a8ef591f0421a465c5b9e96bc639be1d920064730c1d` |
| v8 | `6fbf30af3103d90840c99db7d01650ffc1abafd3ec681ae06b16ba60f2bcebf0` | `674f05fcedeb5481b48d5092a874406414a2a19940558c5fb30dee7641f3a8c4` |
| v9 | `176df8fbd3db54530244e1914c5d01185fe95a51b86e599af46b465f82cf1efc` | `605ed6ce2084f876cd84f46f485c97ad17fa0357f161b753f4ddbe4dc014bed7` |
| v10 | `1b1b11608040961fa45b44039d7fb1f0aaa4abf79c8bb401f659ae31a882949c` | `0e03300fd606913137f52ed8d1018207cf540076ea4396aaf2717529af9f0aaa` |

- CSV v4, v5 y v6 verificados con **646 800 filas**, orden e IDs exactos, sin duplicados y con magnitudes finitas. En NumPy/MLX ambas variantes difieren como máximo en 0,0000305. Los visores v5 y v6 usan el GFS y el checkpoint correspondientes en los puertos 8004 y 8005.
- Con 10 % restante de la ventana corta se programó el recordatorio **Retomar Cordillera** para las **08:10 en Lima**, después del reinicio estimado para las 08:01. La tarea puede retomarse leyendo este archivo. Kaggle sigue pendiente.
- La creación del CSV y el entrenamiento usan solo `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` oficiales según el rol de cada archivo. El LLM y otras fuentes pertenecen al producto. La selección final de envíos y su publicación requieren autorización del propietario.

## Cómo retomar

1. Leer `AGENTS.md` y `REPORTE_PRODUCTO.md`. Ejecutar desde la raíz del repo en el entorno de Python 3.13.
2. Mantener v6 como respaldo confirmado. V5 permite aislar el efecto del ajuste con todo el historial oficial. Evaluar en la métrica de la competencia, con el mismo denominador de climatología por corte y las horas UTC realmente puntuadas.
3. Para otra variante, priorizar el error de humedad por altitud y saturación. Las pruebas de peso fuerte por hora se descartaron por falta de consistencia entre mayo y junio. Reproducir el notebook, validar las 646 800 filas e IDs contra `sample_submission.csv`, registrar hashes y comprobar el mismo checkpoint en el visor. Documentar el puntaje de Kaggle solo cuando haya evidencia del envío.
4. Mantener este archivo actualizado antes de una pausa. El cupo de Codex es compartido por cuenta. Los procesos locales no publican en Kaggle.


## Retoma tras v6

- El equipo informó **0,48426 público para submission_v6.csv**. El referente público informado sigue en **0,53031**. La diferencia es **0,04605**, equivalente a cerca de **8,93 % de reducción adicional** del error normalizado medio actual. El puntaje de v5 sigue sin confirmarse.
- Se inició un backtest de humedad en `salidas/experimentos_v7/humedad.py` con datos oficiales. Compara recuperar RH desde presión de vapor o ajustar su logit y mezcla 20/40/60 % solo en RH. Temperatura, U y V conservan el cálculo base. Cubre mayo y junio con las horas de Kaggle y sus tramos de ajuste y control.
- Se puede repetir con `PYTHONPATH=. .venv/bin/python salidas/experimentos_v7/humedad.py`. Las predicciones CNN por corte se conservaron en la misma carpeta ignorada. Los resultados se escriben en `comparacion.json` y `resultado.log`. Acepta una variante solo si reduce RMSE de humedad y mejora el skill en los dos bloques de control con un peso fijado en los bloques de ajuste.
- Queda el recordatorio **Retomar Cordillera**, programado para el 30 de noviembre a las **08:10 en Lima**, después del reinicio de la ventana corta. Continuar en este hilo y conservar v6 como respaldo. La publicación en Kaggle sigue bajo aprobación del propietario.

### Resultado de humedad

El backtest terminó. Se mantiene v6. En el control de mayo, la referencia marcó **0,36847** y la mejor mezcla con vapor marcó **0,36795**. En junio, logit al 20 % marcó **0,40369** frente a **0,40358**, pero el mismo ajuste bajó mayo a **0,36626**. El resultado completo tiene 42 mediciones. No se generó un nuevo CSV. Próximo ensayo: entrenar una corrección de humedad sobre residuos de predicciones por días excluidos y condicionarla por relieve y régimen nocturno. Comparar primero en control de mayo y de junio y probar en abril antes de reajustar el candidato con todo el entrenamiento oficial.

## Estado de v7

- [Notebook reproducible](train/candidato_v7.ipynb), [pesos v7](models/cordillera_v7.npz) y CSV local en `salidas/candidato_v7/submission_v7.csv`. El equipo confirmó **0,48548** público.
- `python -m train.calibrar_residuos --validar 2024061600` reentrena las dos arquitecturas para el corte de junio e imprime *skill*, RMSE y sesgo en extremos de humedad. Cambia el corte a `2024051600` o `2024041600` para reproducir las otras ventanas. `python -m train.calibrar_residuos` reproduce el ajuste completo.
- En horas del CSV, v7 ganó **0,002174** en abril, **0,000514** en mayo y **0,002089** en junio. Las mediciones locales y el punto débil de humedad están en el [reporte del candidato](REPORTE_PRODUCTO.md#candidato-v7). Los ensayos intermedios se conservan localmente en `salidas/experimentos_v7/`.
- Siguiente hipótesis para contrastar. Entrenar una corrección por régimen de humedad estimado con GFS y agrupar el diagnóstico por altitud y hora local. Probarla en cortes temporales con un criterio de selección fijado antes del entrenamiento. Las 27 reponderaciones de extremos que ya se ensayaron están en `salidas/experimentos_v7/extremos.json`.

## Estado de v8

- [Notebook reproducible](train/candidato_v8.ipynb), [pesos v8](models/cordillera_v8.npz) y CSV local en `salidas/candidato_v8/submission_v8.csv`. Kaggle registró **0,48959** público.
- `python -m train.anclar --validar 2024061600` reentrena v7 y v8 para el corte de junio. `python -m train.anclar` vuelve a entrenar con todo el historial oficial y genera los artefactos finales. El visor de v8 arranca con `python -m app.servidor --pesos models/cordillera_v8.npz --puerto 8008`. Añade `--motor mlx` en Mac Apple Silicon.
- El [reporte de v8](REPORTE_PRODUCTO.md#candidato-v8) documenta los cinco cortes y los errores de humedad y viento intenso. `salidas/experimentos_v8/` conserva los resultados por variante, los pronósticos de los cortes y el diagnóstico de extremos. `pesos_por_regimen.json` registra las 42 pruebas de mezcla adaptativa. La mejora más estable de v8 vino de la temperatura.
- Se conservan las cinco ventanas de v8 y se compara también la primera quincena de abril para medir cómo cambia el modelo con un historial más corto.

## Estado de v9

- [Notebook reproducible](train/candidato_v9.ipynb), [pesos v9](models/cordillera_v9.npz) y CSV local `salidas/candidato_v9/submission_v9.csv`. El CSV registrado por el equipo obtuvo **0,49199** público. V8 sigue como respaldo con **0,48959**.
- `python -m train.aprender_afinidad` entrena y genera v9. `python -m train.aprender_afinidad --validar 2024061600` compara con v8 usando las mismas fechas, y admite también `2024040100` para reproducir el retroceso observado en el corte adicional de abril. El visor usa `python -m app.servidor --pesos models/cordillera_v9.npz --puerto 8009` y admite `--motor mlx`.
- La asimetría de resultados sigue en `salidas/experimentos_v9/`. Afinidad supervisada recuperó **+0,002141** en la segunda mitad de junio. La primera mitad de abril perdió **0,001865**. La recuperación de residuos por vecinos y la mezcla con árbol binario no sostuvieron ganancias en los cinco cortes de selección. [Reporte de v9](REPORTE_PRODUCTO.md#candidato-v9)

## Optimización de v9

- El CSV candidato y el checkpoint conservan sus SHA-256. El decodificador espacial usa MLX para la interpolación y la mezcla de canales hasta obtener la salida. La mediana de 24 mapas pasó de **56,90 a 48,07 ms** en la comparación pareada. El máximo cambio frente al MLX anterior fue **0,0000305** en 792 mapas.
- `salidas/experimentos_v10/` contiene las pruebas de ajuste por escala espacial, transporte estimado por viento, detalle aprendido y reajuste de la mezcla. El mejor perfil que ganó los nueve tramos al ajustarlos juntos perdió esa ventaja cuando se excluyó una ventana del ajuste. Queda el CSV reproducible de v9 como candidato y v8 como respaldo con **0,48959** público.
- Para comparar una arquitectura nueva, fija los criterios de selección antes de evaluar cada ventana excluida. Prioriza las fuentes de error que persisten en humedad extrema y viento intenso. La referencia **0,53031** requiere reducir alrededor de **8 %** el error normalizado medio de v8.

## Afinidad horaria y corrección sobre residuos de v9

- Los ensayos están en `salidas/experimentos_v11/`. Con `PYTHONPATH=.:salidas/experimentos_v8:salidas/experimentos_v9:salidas/experimentos_v10` y el entorno del proyecto, ejecuta `python salidas/experimentos_v11/horarios.py` o `python salidas/experimentos_v11/residuo.py`. Ambos reutilizan los pronósticos causales de `salidas/experimentos_v10/`. `horarios.json` y `residuo.json` guardan las comparaciones con v9.
- La afinidad horaria más selectiva mejoró a v9 en los seis cortes con siete de 36 configuraciones evaluadas. Al exigir superar al mejor entre v8 y v9, la mejor mezcla fija ganó siete de nueve tramos. El reajuste por variable ganó los nueve tramos sobre los datos usados para elegir pesos y siete al evaluar cada ventana con pesos elegidos en las otras. Las pérdidas en esa última prueba fueron **−0,00052** en la primera mitad de abril y **−0,00019** en el control final de junio. El resultado completo está en `pesos-horarios.json`.
- La red residual empleó pronósticos anteriores a cada corte como entradas y WRF oficial como referencia. Ninguna de sus 24 configuraciones mejoró todos los tramos evaluados. El CSV de v9 se conserva como candidato. Reproduce ahora el ajuste de afinidad horaria con bases espaciales compactas y reserva una ventana adicional para comprobar el resultado antes de armar otro envío. V10 obtuvo posteriormente **0,49236** público.
- Al llegar al **10 %** de cupo en la ventana corta se programó un aviso único para el **30 de noviembre a las 13:15, hora de Lima**, después del reinicio. Los dos ensayos terminaron y sus resultados están guardados.

## Confianza por cantidad de historial

Se probaron 324 configuraciones que ajustan la contribución de v9 según cuántas horas oficiales preceden al corte. Se penalizaron las correcciones grandes al elegir los pesos de la rama horaria. La mezcla regularizada superó al mejor entre v8 y v9 en **9 de 9 tramos** al dejar cada ventana fuera de la selección de pesos. La ganancia fue de **+0,000143 a +0,002265**. Abril temprano pasó de 0,157016 a 0,158180. El control final de junio pasó de 0,409524 a 0,409666. La familia del experto horario ya se había explorado sobre estas fechas.

En `salidas/experimentos_v11/`, `confianza_regularizada.py` reajusta la mezcla por ventana y `confianza-verificacion.json` conserva la evaluación con RH acotada y la métrica original. Ese ensayo usó mapas ya generados. El recordatorio único de las 13:15 en Lima se completó.

## Estado de v10 y traspaso

- La [guía de contexto](docs/CONTEXTO_PROYECTO.md) y [AGENTS.md](AGENTS.md) están versionados en el repo privado. Los compañeros autorizados pueden reproducir los candidatos con los archivos de Kaggle. Los datos originales y los CSV generados se conservan fuera de Git.
- El [notebook de v10](train/candidato_v10.ipynb) y `python -m train.afinar_horas` reproducen `salidas/candidato_v10/submission_v10.csv`. Para probar la rama horaria sin alterar el envío de v9, usa `python -m train.afinar_horas --validar 2024061600` o los cortes adicionales `2024031800` y `2024032600`. El visor admite `--pesos models/cordillera_v10.npz --motor mlx --puerto 8012`. Los hashes están en la tabla anterior.
- V10 superó al mejor entre v8 y v9 en 15 comparaciones de desarrollo y en los dos cortes adicionales de marzo. El aumento va de **0,000075 a 0,000829** en desarrollo. En el corte principal de junio alcanzó **0,393929** en las horas del CSV. El equipo confirmó **0,49236** público para v10. [Informe de v10](REPORTE_PRODUCTO.md#candidato-v10)
- Prioridad para otra tanda. Medir primero el error de humedad seca y saturada y de los componentes del viento intenso en ventanas excluidas. Comparar contra v9 y v10 con los mismos horizontes. La rama de viento alineado con GFS y de humedad transformada ganó en algunos cortes y perdió al final de junio. `salidas/experimentos_v12/fisica.json` y `seleccion.json` conservan esos resultados locales. Al decidir el envío final, alinear el notebook canónico, el visor y los pesos con la misma versión.

## Selector binario de expertos · 30 de noviembre de 2026

- Ejecuta `python -m train.probar_moe --destino salidas/experimentos_moe`. Usa un destino nuevo cuando cambien datos o código de entrenamiento para regenerar los pronósticos. `resultados.json` registra *skill*, RMSE por variable y divisiones por candidato. `extremos.json` mide v10 en escenarios difíciles y `residuales.json` conserva la calibración supervisada. Se reentrenaron los expertos desde un directorio vacío y se reprodujeron los tres informes byte por byte.
- Cada experto se reentrena con horas anteriores al corte. Para escoger pesos y umbrales, el selector usa al menos dos ventanas de pronósticos anteriores, comparados con su WRF oficial. La regla separa por variable, altitud, ciclo horario o condiciones de GFS y elige cuánto sumar de v8, v9 o del experto horario. Se probaron seis perfiles.
- El mejor conteo fue **7 de 10 tramos**. Con mezcla máxima del 10 % y penalización 0,015, el promedio de los diez deltas fue **+0,000275**. En las fases de Kaggle el perfil ganó en ambas mitades de mayo y la primera de junio, y perdió **0,000095** del 16 al 30 de junio. Los seis perfiles perdieron en ese último tramo. Se conserva v10 y su CSV.
- En el horario de Kaggle de la segunda mitad de junio, v10 marcó **+5,37 pp** de sesgo con RH WRF menor de 30 % y **−8,33 pp** con RH de 90 % o más. Cuando la rapidez WRF fue al menos 8 m/s, el RMSE fue **3,70 m/s** en U y **3,17 m/s** en V.
- Doce calibraciones aprenden el error de v10 con el mapa estimado, su diferencia con GFS, relieve, fase del día y rapidez estimada. El modelo lineal con regularización 0,25 y aporte de 25 % ganó **4 de 6** tramos. El horario oficial de la segunda mitad de junio mejoró **+0,000649** y el peor tramo cayó **0,000524**. Se conserva como ensayo.
- Para continuar, separa el diagnóstico por hora, altitud y percentil de rapidez, y mide los sesgos seco y saturado en RH. Entrena una corrección pequeña por variable con residuos fuera de muestra y compara contra v10 con datos excluidos del ajuste. Antes de reentrenar el final con todas las horas, exige que la mejora llegue al bloque tardío y comprueba el costo de inferencia. [Procedencia y arquitectura](docs/CONTEXTO_PROYECTO.md)
- La caché de afinidad horaria mantiene las 24 horas UTC por checkpoint. MLX devolvió exactamente los mismos 792 mapas antes y después. NumPy y MLX difieren como máximo en 0,0000611. El CSV v10 se regeneró byte por byte. La mediana de 24 mapas fue 58,67 ms antes y 58,75 ms después en el Mac de prueba. Pasaron las 12 pruebas automatizadas y se verificó la consulta de viento mínimo con 24 horas de mañana y GFS actualizado.

## Candidato v11

- El [notebook](train/candidato_v11.ipynb) reproduce `salidas/candidato_v11/submission_v11.csv` y el [checkpoint del visor](models/cordillera_v11.npz). El equipo confirmó **0,49273** en Kaggle. V10 obtuvo **0,49236**.
- V11 aprende dos ajustes sobre predicciones causales de v10. El selector binario se aplica al componente norte-sur V. La temperatura incorpora una fracción del sesgo medio por celda. El CSV de 646 800 filas modificó T en **631 175** filas y V en **586 226**. RH y U conservan su valor.
- La ganancia de *skill* en los 10 tramos de desarrollo va de **+0,000110 a +0,000594**. Los 6 tramos del calibrador forman parte de esos mismos 10. El corte adicional del 23 de junio se reentrenó con datos anteriores y ganó **+0,000147** en las horas de Kaggle y **+0,000047** en todas las horas. Se usó un corte adicional que se solapa en fechas con el control previo. Las diferencias del leaderboard público y privado siguen pendientes.
- Pasaron **13 pruebas**, la reproducción byte por byte del CSV y los pesos, la comparación MLX con NumPy en 792 mapas y la prueba de mañana en escritorio e iPad emulado.
- CSV SHA-256 `2fd61ae470ca0d17b367ce7fc180001c9c9ef9b930580af5ede6d08efacab96c`. Checkpoint SHA-256 `d79d95cd2ed9a35989d9aa085112bc6fef74b5acc910f4111282b95db88a75dc`.

## Humedad extrema y aceleración del M4 Pro

- `python -m train.probar_humedad` reproduce **216 calibradores** y **48 búsquedas de análogos** en diez tramos. Cada ajuste usa exclusivamente GFS y WRF de bloques previos. Los mejores perfiles por desempeño en el peor tramo ganaron **5 de 10** y **3 de 10**, respectivamente.
- En el horario de Kaggle de la segunda mitad de junio, el sesgo condicionado a RH WRF de 90 % o más fue **−8,33 pp**. El perfil de análogos de menor pérdida en el peor tramo lo dejó en **−8,05 pp** y redujo el RMSE general de RH de **8,388 a 8,376 pp** en ese corte. Su peor tramo subió **0,226 pp** de RMSE. El calibrador con menor pérdida en el peor tramo también empeoró cinco tramos. V11 permanece como candidato y su CSV conserva su SHA-256.
- MLX calcula ahora los rasgos espaciales y la CNN en un bloque compilado. El árbol de V reutiliza la máscara de altura. Comparación pareada de 25 lotes de 24 mapas en Apple M4 Pro, de **51,32 a 40,89 ms** de mediana. Una primera compilación sin caché tomó **773 ms**. Sobre 792 mapas, la diferencia máxima fue **0,0000611** entre NumPy y MLX, y **0,0000305** frente al MLX anterior.
- Se reprodujo en CPU un corte completo con sus tres pronósticos expertos idénticos. CUDA es optativo y su ruta sin GPU devuelve un error explícito. Entrenar y medir en NVIDIA queda pendiente. Las 13 pruebas y el visor en escritorio e iPad emulado pasaron.
- La búsqueda de humedad se ejecuta con `python -m train.probar_humedad`. Sus resultados detallados quedan en `salidas/pruebas_v12/humedad_reproducible.json`, archivo local excluido de Git. Un perfil de análogos redujo el sesgo saturado, pero dañó otras ventanas y no pasa el criterio global. No lo incluyas en el checkpoint.
- MLX se prueba con `python -m train.medir --mlx --pesos models/cordillera_v11.npz`. El entrenamiento CUDA en NVIDIA aún no se ha probado. `CORDILLERA_TORCH_DEVICE=cuda` solo acelera CNN de PyTorch. Mide un entrenamiento completo y sus predicciones antes de comparar pesos.
- Próxima línea de precisión. Investiga análogos con características espaciales locales y estima probabilidad de saturación a partir de GFS y del mapa WRF estimado. Usa el RMSE total y el sesgo en los extremos como controles simultáneos. La [skill del proyecto](.agents/skills/cordillera/SKILL.md) resume el protocolo.

## Experimento y candidato v12 en CUDA · 7 de diciembre de 2026

- Se ejecutó el experimento causal en GPU NVIDIA GeForce GTX 1660 Ti (`CORDILLERA_TORCH_DEVICE=cuda`) con [train/experimento_v12.py](train/experimento_v12.py) y caché aislado en `salidas/experimentos_v12_cuda/`. La línea base causal reconstruida en CUDA coincidió al sexto decimal con `salidas/candidato_v11/validacion.json`. `models/cordillera_v11.npz` se conservó intacto (`d79d95cd2ed9a35989d9aa085112bc6fef74b5acc910f4111282b95db88a75dc`).
- Comparativa causal frente a `v11` (solo `train.npz` y `static.npz` oficiales):
  - Correctores residuales sobre ventanas previas: `B2_gated_extremos` (con `lat/lon`) ganó **3/10** tramos por sobreajuste espacial; al retirar `lat/lon` y reforzar regularización, `R3_conv2d_inv` (`0,2`, 13 279 parámetros) subió a **8/10** tramos (delta medio **+0,000222**, junio 16 CSV **+0,001448**, peor tramo **−0,002612**).
  - Nueva rama espacial 2D UNet `70 × 35` entrenada sobre todo el historial oficial `t < corte`: `U2_unet32_extremos` (`w=0,20`) ganó **10/10** tramos (delta medio **+0,003618**, junio 16 CSV **+0,001586**).
  - Ganador **`U3_unet24_anclado`** (UNet `70 × 35` anclada a anomalías de GFS + codificador sinóptico `17 × 13`, 264 319 parámetros, `w=0,20` sobre `v11`): ganó **12 de 12 tramos** (10 de desarrollo + 2 del corte adicional del 23 de junio, cuyas fechas del 23 al 30 se solapan con el control del corte del 16 de junio). Delta medio **+0,004576**, peor tramo **+0,001176**.
- Métricas de `U3_unet24_anclado` (`w=0,20`) frente a `v11`:
  - Corte `2024061600` (horario CSV): *skill* `0,392098 → 0,395792` (**+0,003694**); RMSE `RH 8,468 → 8,453 pp`, `T 0,842 → 0,832 K`, `U 1,575 → 1,568 m/s`, `V 1,522 → 1,511 m/s`. Extremos: `RH < 30 %` sesgo `+5,34 → +5,03 pp` (RMSE `9,01 → 8,77 pp`), `U >= 8 m/s` `3,71 → 3,67 m/s`, `V >= 8 m/s` `3,17 → 3,11 m/s`; limitación en `RH >= 90 %` (`11,39 → 11,51 pp`, aunque mejora en mayo 16 y junio 1).
  - Corte `2024061600` (control 23–30 junio): *skill* `0,407919 → 0,414476` (**+0,006557**).
  - Corte adicional `2024062300` (horario CSV, reentrenado con 2 743 h): *skill* `0,409133 → 0,414929` (**+0,005796**); RMSE `RH 7,781 → 7,764 pp`, `T 0,759 → 0,749 K`, `U 1,417 → 1,400 m/s`, `V 1,328 → 1,314 m/s`; rapidez `>= 8 m/s` `3,75 → 3,68 m/s`; `RH < 30 %` `10,13 → 9,86 pp`; `RH >= 90 %` `9,12 → 9,31 pp`.
  - Ensamble `U2 (0,10) + U3 (0,15)` en los 10 tramos de desarrollo: **10/10**, delta medio **+0,005704**, control de junio **+0,008233** (pendiente validar en `2024062300`).
- Candidato final entrenado sobre las **2 935 horas oficiales** en CUDA con [train/entrenar_v12.py](train/entrenar_v12.py) (`242,0 s`), guardado en `salidas/candidato_v12/` sin alterar `models/`:
  - `cordillera_v12.npz` (`100 767 211` bytes): SHA-256 `2332da9c7a379a6398b0c51e4b349f1cfec76b7e1ba27af03574900ba071992a`
  - `submission_v12.csv` (`29 615 084` bytes): SHA-256 `9c165eb4e33fcf6e0c2ed96a9d5ef8048ade807e310ce0081165c5377429e2b3`
  - Verificación de CSV: **646 800 filas**, encabezado `id,RH,T,U,V`, IDs exactos en orden oficial, 0 NaNs, 0 infinitos, `RH` en `[2,021 ; 100,000]`. Paridad NumPy puro vs PyTorch CUDA en 792 mapas: diferencia máxima **0,0001564**. Pasaron las **13 pruebas** del repositorio. El equipo reporta **0,49718** en Kaggle.
- Comandos reproducibles (PowerShell en Windows con GTX 1660 Ti):
  - Validación 12 tramos: `$env:CORDILLERA_TORCH_DEVICE="cuda"; .venv\Scripts\python.exe -m train.experimento_v12 --familias u3 --incluir-adicional`
  - Entrenamiento y exportación v12: `$env:CORDILLERA_TORCH_DEVICE="cuda"; .venv\Scripts\python.exe -m train.entrenar_v12`
- Siguiente paso: conservar la evidencia del puntaje reportado de Kaggle y usar los errores de humedad saturada para comparar futuros ensambles `U2 + U3`; si se promueve `v12` al producto, integrar las claves `v12_u3_*` en `app/modelo_hibrido.py` (NumPy + MLX), añadir `train/candidato_v12.ipynb` y actualizar `models/` y `.gitignore`.

## Experimento y candidato v13 en CUDA · 7 de diciembre de 2026

- Se creó [train/experimento_v13.py](train/experimento_v13.py) (salidas en `salidas/experimentos_v13_cuda/`) para atacar `RH >= 90 %`, `RH < 30 %` y vientos `>= 8 m/s` sumando `U4_sat_viento` (UNet `70 × 35` anclada a GFS con techo suave diferenciable en `RH`, pesos asimétricos en extremos, pérdida auxiliar de rapidez de viento, codificador sinóptico de 18 canales, mapa microclimático `(8, 70, 35)`, bloques SE y EMA) al ensamble con `U2` y `U3`.
- En los **12 tramos causales** (10 de desarrollo + 2 del corte adicional `2024062300`, cuyas fechas del 23 al 30 de junio se solapan con el control de `2024061600`), **`U2 + U3 + U4_ch_extremos`** (`U2 [0,04, 0,08, 0,08, 0,08]`, `U3 [0,08, 0,12, 0,12, 0,12]`, `U4 [0,14, 0,14, 0,14, 0,14]`) ganó **12/12 frente a `v11`** (delta medio **+0,007174**) y **12/12 frente a `v12`** (delta medio **+0,002597**, peor tramo **+0,000509**):
  - Corte `2024050100` (CSV): **+0,003793** vs `v11` (**+0,000747** vs `v12`).
  - Corte `2024051600` (CSV): **+0,010980** vs `v11` (**+0,004537** vs `v12`).
  - Corte `2024060100` (CSV): **+0,009662** vs `v11` (**+0,004026** vs `v12`).
  - Corte principal `2024061600` (horario CSV): *skill* `0,392098 (v11) → 0,395792 (v12) → 0,397018 (v13)` (**+0,004920** vs `v11`, **+0,001226** vs `v12`); RMSE `RH 8,439 pp`, `T 0,831 K`, `U 1,565 m/s`, `V 1,507 m/s`; extremos `RH < 30 %` `8,70 pp`, `RH >= 90 %` sesgo `−8,34 pp` (RMSE `11,42 pp`), `U >= 8 m/s` `3,64 m/s`, `V >= 8 m/s` `3,09 m/s`.
  - Corte adicional `2024062300` (horario CSV, 2 743 h): *skill* `0,409133 (v11) → 0,414929 (v12) → 0,417268 (v13)` (**+0,008135** vs `v11`, **+0,002339** vs `v12`); RMSE `RH 7,729 pp`, `T 0,747 K`, `U 1,395 m/s`, `V 1,308 m/s`; extremos `RH >= 90 %` `9,23 pp` (sesgo `−6,81 pp`), `U >= 8 m/s` `3,29 m/s`, `V >= 8 m/s` `2,54 m/s`.
- Entrenamiento final sobre las **2 935 horas oficiales** en CUDA (GTX 1660 Ti, `975,1 s` totales: `U2 286,7 s`, `U3 238,9 s`, `U4 + EMA 449,5 s`) con [train/entrenar_v13.py](train/entrenar_v13.py), conservando intactos `models/cordillera_v11.npz` y `salidas/candidato_v12/`. Los tensores 2D+ y deltas de climatología de `U2/U3/U4` se exportan en `float16` reutilizando `ancla_clima_gfs` de `v11`:
  - `cordillera_v13.npz` (`101 136 305` bytes / `96,45 MiB`, bajo el límite de 100 MiB de GitHub): SHA-256 `1d2d5b1ec5f227a60d27add48c82cabc385f6ab261b3b3a071ec334ab3397083`
  - `submission_v13.csv` (`29 616 117` bytes): SHA-256 `3018fc2f0f5473c21931c67af7394e857e18c3f5d13bd79e1eff7b517bbeebbe`
  - Verificación de CSV: **646 800 filas**, encabezado `id,RH,T,U,V`, IDs exactos en orden oficial, 0 NaNs, 0 infinitos, `RH` en `[1,869 ; 100,000]`. Paridad `float16` vs `float32` en 792 mapas (MAE final `v13`): `RH 0,0054 pp`, `T 0,00048 K`, `U 0,00085 m/s`, `V 0,00079 m/s` (paridad NumPy `float32` vs PyTorch CUDA previa: `<= 0,0001564`). Pasaron las **13 pruebas** del repositorio. El equipo reporta **0,49978** en Kaggle (**+0,00705** frente a v11).
- Comandos reproducibles (PowerShell en Windows con GTX 1660 Ti):
  - Validación 12 tramos: `$env:CORDILLERA_TORCH_DEVICE="cuda"; .venv\Scripts\python.exe -m train.experimento_v13 --modo ensamble --incluir-adicional`
  - Entrenamiento y exportación `float16` v13: `$env:CORDILLERA_TORCH_DEVICE="cuda"; .venv\Scripts\python.exe -m train.entrenar_v13`
- Próxima comprobación al retomar: prototipar `v14` con **`U5_geo_multiescala`** (corrigiendo la alineación geográfica Norte–Sur de la rama sinóptica `17 × 13` mediante `grilla.vecinos`/`grilla.coeficientes` + condicionamiento FiLM + cabeza dual `RH`/Magnus) y evaluar memoria de análogos neuronal diferenciable; al congelar el candidato final del equipo, integrar sus pesos en `app/modelo_hibrido.py` (NumPy + MLX), notebook reproducible y `models/`.

## Experimento y candidato v14 en CUDA · 7 de diciembre de 2026

- Se creó [train/experimento_v14.py](train/experimento_v14.py) (salidas en `salidas/experimentos_v14_cuda/`) evaluando dos ramas nuevas sobre los **12 tramos causales** frente a `v11` (`0,49273`) y `v13` (`0,49978`):
  - **`M1_analog_neural`** (`276 732` parámetros): recuperador neuronal diferenciable de análogos WRF entrenado en CUDA con enmascaramiento temporal `|Δt| >= 48 h`, cuatro espacios de similitud por variable y afinidad horaria aprendida (alcanzó `0,3805` individual en `2024062300`).
  - **`U5_geo_multiescala`** (`645 589` parámetros): UNet `70 × 35` anclada a GFS que corrige la proyección geográfica Norte–Sur `17 × 13 → 70 × 35` usando `grilla.vecinos`/`grilla.coeficientes`, agrega modulación sinóptica global FiLM, aceleración temporal de GFS y cabeza física dual `RH`/Magnus + EMA (alcanzó `0,3873` individual en `2024062300`).
- El ensamble **`U2 + U3 + U4 + U5 + M1_ch`** (`U2 [0,03, 0,06, 0,06, 0,06]`, `U3 [0,06, 0,08, 0,08, 0,08]`, `U4 [0,10, 0,10, 0,10, 0,10]`, `U5 [0,16, 0,18, 0,18, 0,18]`, `M1 [0,05, 0,05, 0,05, 0,05]`) ganó **12/12 frente a `v11`** (delta medio **+0,010636**) y **12/12 frente a `v13`** (delta medio **+0,003462**, mínimo **+0,000725**):
  - Corte principal `2024061600` (horario CSV): *skill* `0,392098 (v11) → 0,397018 (v13) → 0,400959 (v14)` (**+0,008861** vs `v11`, **+0,003941** vs `v13`); `RH 8,425 pp`, `T 0,823 K`, `U 1,552 m/s`, `V 1,498 m/s`; extremos `RH < 30 %` `8,66 pp`, `RH >= 90 %` sesgo `−8,19 pp` (RMSE `11,33 pp`), `U >= 8 m/s` `3,59 m/s`, `V >= 8 m/s` `3,05 m/s`.
  - Corte adicional `2024062300` (horario CSV, 2 743 h, fechas solapadas con el control del 16 de junio): *skill* `0,409133 (v11) → 0,417268 (v13) → 0,424996 (v14)` (**+0,015863** vs `v11`, **+0,007728** vs `v13`); `RH 7,686 pp`, `T 0,737 K`, `U 1,371 m/s`, `V 1,291 m/s`; extremos `RH >= 90 %` `8,93 pp` (sesgo `−6,54 pp`), `U >= 8 m/s` `3,17 m/s`, `V >= 8 m/s` `2,44 m/s`.
- Entrenamiento final sobre las **2 935 horas oficiales** en CUDA (GTX 1660 Ti, `705,2 s`: `M1 164,7 s`, `U5 + EMA 540,4 s`) con [train/entrenar_v14.py](train/entrenar_v14.py), reutilizando en solo lectura `U2, U3, U4` desde `salidas/candidato_v13/cordillera_v13.npz` y dejando intactos `models/cordillera_v11.npz`, `salidas/candidato_v12/` y `salidas/candidato_v13/`:
  - `cordillera_v14.npz` (`110 062 515` bytes / `104,96 MiB`, tensores 2D+ en `float16`): SHA-256 `da6a5a9e0250fc61bf73e123ed625d637f998778322490692ad98c041cbbde31`
  - `submission_v14.csv` (`29 616 924` bytes): SHA-256 `5e605b0f399fb5ed16cb4ee075860cbec9af7ab821463763a16d6e6946e30ff5`
  - Verificación de CSV: **646 800 filas**, encabezado `id,RH,T,U,V`, IDs exactos en orden oficial, 0 NaNs, 0 infinitos, `RH` en `[1,815 ; 100,000]`. Paridad NumPy `float16` vs PyTorch CUDA `float32` en 792 mapas: `M1` MAE `RH 0,0021 pp`, `T 0,00014 K`, `U 0,00026`, `V 0,00021`; `U5` MAE `RH 0,0028 pp`, `T 0,00029 K`, `U 0,00054`, `V 0,00049`. Pasaron las **13 pruebas** del repositorio. El equipo reporta **0,50378** en Kaggle.
- Comandos reproducibles (PowerShell en Windows con GTX 1660 Ti):
  - Validación 12 tramos: `$env:CORDILLERA_TORCH_DEVICE="cuda"; .venv\Scripts\python.exe -m train.experimento_v14 --modo ensamble --incluir-adicional`
  - Entrenamiento y exportación v14: `$env:CORDILLERA_TORCH_DEVICE="cuda"; .venv\Scripts\python.exe -m train.entrenar_v14`
- Siguiente paso de entrenamiento: tomar v14 como referencia y atacar el sesgo de RH saturada (**−8,19 pp** con RH WRF ≥ 90 %) y el viento intenso (RMSE **3,59 m/s U**, **3,05 m/s V**) con correcciones causales evaluadas en ventanas excluidas. Guardar la evidencia del **0,50378** reportado; antes de cambiar el visor, integrar y probar el checkpoint elegido en `app/modelo_hibrido.py` y el notebook final. El checkpoint v14 supera el límite de 100 MiB de GitHub y necesita un enlace accesible o almacenamiento LFS aprobado.

## Reproducción local · 7 de diciembre de 2026

- Se integraron los scripts V13–V14 de `origin/candidato-v14` y V12 de `origin/candidateo-v12`. El remoto no incluye checkpoints V12–V14; los generadores escriben en `salidas/`, que permanece fuera de Git.
- El historial causal de los experimentos usa `HistorialEnlazado`; el selector binario de `train/probar_moe.py` conserva la serialización anterior para no cambiar la inferencia. Las correcciones siguen aprendiendo de errores WRF supervisados, no de RL convencional.
- V12 terminó en esta Mac con CPU: 2 935 horas, 32 épocas, 897,56 s de entrenamiento y 7,33 s de inferencia NumPy para 792 mapas. `cordillera_v12.npz` (100 767 409 bytes) tiene SHA-256 `15900e7e1f0b8443a69edbd0269e8d6c84a7569d4d60eb2d399f41a42cadcf28`; `submission_v12.csv` (28 967 101 bytes) tiene SHA-256 `76f6ba1543209a04c2cce4b07b2f72327f1a50d60aa652daa8c86c79ae14a7af`. Pasó la verificación de 646 800 filas, encabezado, IDs exactos, finitud y RH `[0,100]`; la diferencia máxima NumPy/PyTorch fue `0,0002327`. Los artefactos quedan en `salidas/candidato_v12/`, fuera de Git.
- Esta Mac tiene Python 3.13, PyTorch 2.15 y MPS. El selector de los entrenadores v12–v14 ahora prioriza CUDA/ROCm, luego MPS y CPU; `CORDILLERA_TORCH_DEVICE` permite forzar una ruta. Al iniciar informa memoria VRAM/unificada/RAM según la exponga el backend. MPS usa `warn_only` por `index_put_with_accumulate_mps`; las repeticiones pueden variar.
- V12 conserva el artefacto ya entrenado en CPU. El reentrenamiento final V13 en MPS terminó en `salidas/candidato_v13_mps/`: 2 935 h, `621,94 s` (`U2 232,38 s`, `U3 153,83 s`, `U4 235,73 s`). El checkpoint SHA-256 es `151404ff604f3a6967e74019bc295c9f2234123ec26c26407b19fb9fa89b813c`; el CSV SHA-256 es `6e115c003b5ee539a64c3088b6ffebc92d0cd933aa85123f5289b13493cdeda1`. El CSV pasó 646 800 filas, IDs exactos y finitud. La diferencia máxima NumPy/PyTorch MPS fue `0,0861` en U2, `0,4442` en U3 y `0,3668` en U4; es mayor que la corrida CUDA guardada, así que este candidato queda experimental hasta revisar esa paridad y su calidad temporal.
- U2, U3, U4, U5 y M1 pasaron una prueba sintética de forward, pérdida y backward en MPS; se observó la advertencia conocida de operación no determinista. Esto comprueba compatibilidad básica, no valida calidad. V11 sigue intacto como modelo activo del visor. Para reproducir resultados históricos, fija CPU y usa una caché aislada por dispositivo.

## V14 MPS y experimento V15 · 7 de diciembre de 2026

- V14 terminó el ajuste final en MPS con los pesos V13 MPS: 2 935 horas, M1 en 173,27 s y U5 en 337,31 s. El checkpoint tiene 110 063 651 bytes (104,96 MiB), SHA-256 `0a2176c8e7b83717b63d835720ee871304851388f4bbe1d257bac0a7a01cdcfe`. El CSV local tiene SHA-256 `3a9be847828d00b4cf665a3d944ecae2c86904a4c4566cd3611b4ca428520d88`; pasó 646 800 filas, IDs exactos, finitud y rango RH válido. La inferencia NumPy para 792 mapas tardó 24,84 s. Las MAE máximas de paridad NumPy/PyTorch MPS fueron 0,001694/0,023342 pp RH en M1 y 0,003153/0,057594 pp en U5.
- Esta ejecución MPS es experimental y no debe confundirse con el V14 al que el equipo atribuye **0,50378** en Kaggle. V13 MPS había mostrado diferencias máximas elevadas en U2–U4, por lo que este V14 MPS necesita su propio backtest causal antes de promocionarse. El checkpoint supera el límite de 100 MiB de GitHub y queda fuera de Git; V11 sigue en el visor.
- Se añadieron `train/experimento_v15.py` y `train/entrenar_v15.py`. V15 ajusta árboles por canal con residuos de V14 y exporta el CSV solo si mejora al menos uno de los 12 registros comparados sin retroceder en los demás. Verifica además que el checkpoint V14 y la inferencia coincidan con el CSV usado.
- Terminó la generación de cachés causales V12 MPS en `salidas/experimentos_v12_mps/cache/`: cinco predicciones U3 para las ventanas evaluadas y el corte adicional. La variante `U3_unet24_anclado|w0.15|todos` ganó 12/12, con delta medio `+0,0042389` y mínimo `+0,0015899`. Es resultado de validación local, no un puntaje Kaggle ni un candidato final nuevo.
- La suite completa pasó con 26 pruebas; también pasaron `compileall`, la carga de ayuda de ambos comandos V15 y `git diff --check`.
- Comandos siguientes: `CORDILLERA_TORCH_DEVICE=mps .venv/bin/python -m train.experimento_v13 --cache-v12 salidas/experimentos_v12_mps/cache --destino salidas/experimentos_v13_mps --modo ensamble --incluir-adicional`; después `CORDILLERA_TORCH_DEVICE=mps .venv/bin/python -m train.experimento_v14 --cache-v12 salidas/experimentos_v12_mps/cache --cache-v13 salidas/experimentos_v13_mps/cache --destino salidas/experimentos_v14_mps --modo ensamble --incluir-adicional`; luego ` .venv/bin/python -m train.experimento_v15` y, si aprueba, ` .venv/bin/python -m train.entrenar_v15`.

### Reanudación con Codex · 7 de diciembre de 2026

- Se actualizó `origin` y se comprobó la integración local de V13 (`e6138d0`) y V14 (`082e522`) en `main`. Los dos scripts de V12 se cotejaron con `origin/candidateo-v12` (`34a568f`). Las diferencias locales corresponden al soporte MPS y al historial causal.
- Se cotejaron los SHA-256 de los artefactos V14 MPS con los del traspaso. El proceso original V12 MPS terminó. Se verificaron el informe, los 12 registros por perfil y las cinco cachés U3. U3 al 15 % mejoró 12 de 12 registros frente a V11, con delta medio +0,004239 y mínimo +0,001590. V13 MPS reutilizó esas cachés y V14 usó los pronósticos de ambos candidatos.
- La puerta de exportación V15 comprueba ahora el informe causal y el hash de V14. La paridad del CSV usa el mismo redondeo que el exportador original. La regla se mantiene en 12 registros, al menos uno positivo y ninguno negativo. Pasaron 27 pruebas, `compileall` y `git diff --check`.
- V13 MPS completó los 12 tramos. El ensamble previsto `U2+U3+U4_ch_extremos` mejoró 12 de 12 frente a V12, con delta medio +0,002455 y mínimo +0,000138. El informe está en `salidas/experimentos_v13_mps/resultados_v13_ensamble_12.json`. V14 MPS continuó con la evaluación causal de M1 y U5.

### Resultado del backtest V15 MPS · 7 de diciembre de 2026

- V14 MPS completó las cinco ventanas de M1 y U5. El ensamble fijo `U2+U3+U4+U5+M1_ch` mejoró **12/12** frente a V13 MPS. Delta medio de **+0,003274** y mínimo de **+0,000778**. El informe quedó en `salidas/experimentos_v14_mps/resultados_v14_ensamble_12.json`.
- V15 evaluó los 10 registros principales y los dos del corte adicional del 23 de junio. Ganó **1**, empató **2** y perdió **9** frente a V14 MPS. Delta medio de **−0,00035572**. El control de mayo desde el día 23 tuvo el peor resultado, **−0,00100499**. El informe marcó `resumen.aceptado = false`, sin estado ni CSV de V15.
- Los hashes del checkpoint y del CSV V14 MPS volvieron a coincidir con los del traspaso. El **0,50378** reportado en Kaggle corresponde al otro envío V14. La validación causal MPS se registra por separado.
- Se conservan las cachés de V12, V13 y V14 y el informe completo en `salidas/experimentos_v15_mps/resultados_v15.json`. SHA-256 del informe `f4b6a9caa999e0140c8d22659e26f6bde59027aa2906c6b6c641739337c9142e`. Para repetir el backtest con esas cachés, ejecuta `.venv/bin/python -m train.experimento_v15 --destino salidas/experimentos_v15_mps_repeticion`.
- La corrección V15 aumentó el RMSE de RH de **8,34028 a 8,36583 pp** en el horario CSV del corte principal. Conserva V14 como referencia. Si se prueba otra corrección, elige su configuración con ventanas previas y compruébala en periodos excluidos del ajuste.

## Candidato V16 MPS

- El ajuste supervisado con PyTorch aprende un residuo de U por celda. Usa la fase UTC, la anomalía frente a la climatología y las diferencias de los expertos U2, U3, U4, U5 y M1. La lista enlazada conserva las estadísticas de ventanas anteriores. La regresión usa penalización 0,05 y un aporte máximo del 12 %. El aporte disminuye para magnitudes pequeñas de U.
- Se reutilizaron las cachés causales de las cinco ramas. Los ensayos de mezcla global y búsqueda exacta de análogos para corregir residuos no sostuvieron la mejora en todos los tramos. V16 conserva la memoria vectorial de M1 y el árbol de viento de la rama V11. La corrección nueva actúa sobre U.
- V16 ganó **10 de 12** tramos frente al V14 MPS, empató dos y obtuvo **+0,00012500** de media. Los dos empates pertenecen al 1 de mayo, cuando el historial de residuos V14 aún está vacío. En el horario CSV del 16 de junio, el RMSE de U bajó de **1,55307 a 1,55226 m/s** y el skill subió de **0,402312 a 0,402403**. En el horario CSV del 23 de junio, el delta fue **+0,00008278**. Las 12 mediciones se usaron para explorar configuraciones, de modo que su resultado es de desarrollo y el puntaje de Kaggle sigue pendiente.
- `.venv/bin/python -m train.experimento_v16` ejecuta el backtest. Si aprueba, `.venv/bin/python -m train.experimento_v16 --exportar` reconstruye y coteja el CSV V14 antes de generar `salidas/candidato_v16_mps/submission_v16.csv`. El [notebook V16](train/candidato_v16.ipynb) reproduce el flujo en otra carpeta.
- CSV con **646 800 filas**, IDs oficiales en orden exacto y valores finitos. SHA-256 del CSV `7b480dee54379f06ac13906778ffff3cce8cdbf84c327c0e93c76fc799398c1f`. SHA-256 del estado `d1bbbdf489df3955d7fca58cc0dcca93aa9df63624eb838e004e56c279252c96`.
- Para 792 mapas, V14 tardó 23,60 s y la corrección V16 añadió 0,044 s en el M4 Pro. La inferencia y exportación se ejecutaron en NumPy y la verificación de CSV en pandas. Los archivos generados quedan en `salidas/`.
- Pasaron 28 pruebas, `compileall` y `git diff --check`. La ejecución completa del notebook reprodujo el CSV y el estado byte por byte. El CSV cambió U en 605 713 filas frente al CSV V14 MPS.

## Candidato V17 MPS · 7 de diciembre de 2026

- Se descartó la mezcla V17 anterior: ganó 10/12 y perdió los dos registros del corte adicional del 23 de junio. Su delta mínimo fue **−0,00026521**.
- La nueva corrección combina Ridge espacial para H0 con una regresión RFF sobre residuos de V10 causal para H>0. Reutiliza 1 947 horas con caché causal de V10; el modelo H0 se reajusta con todas las horas oficiales. No altera el checkpoint V14 ni los pesos del visor.
- El backtest de `train/experimento_v17.py` ganó **12/12** frente a V14 MPS, delta mínimo **+0,00071972** y medio **+0,00261292**. En el horario CSV del 16 de junio el delta fue **+0,00268968**; en el corte adicional del 23 de junio fue **+0,00224469** en horario CSV y **+0,00071972** en todas las horas. Este corte se solapa en fechas con el control del 16 de junio. Los tramos ya se habían usado para explorar la corrección, así que el 12/12 es un resultado de desarrollo, no una prueba ciega.
- Reproducción: `.venv/bin/python -m train.experimento_v17`. Exportación protegida por el backtest: `.venv/bin/python -m train.experimento_v17 --exportar`.
- El CSV `salidas/candidato_v17_mps/submission_v17.csv` pasó la verificación de **646 800 filas**, encabezado `id,RH,T,U,V`, IDs en orden exacto, sin NaN ni infinitos y RH entre 0 y 100. SHA-256 del CSV `1129e2e994d448de12dca7fd0bf8d6fbe167a3bb0ddff98fa5e9bde7f73b8cba`; de la corrección `2f06de88a132446c149f473d91b3516fa90c6c63041edfdf71c7111296717aa6`; del estado `593f1e6aa0f477001e02d622487030da4de0785a4b57fd7c556e7d64faaabc1a`.
- SHA-256 del V14 MPS base `0a2176c8e7b83717b63d835720ee871304851388f4bbe1d257bac0a7a01cdcfe`; del V10 `1b1b11608040961fa45b44039d7fb1f0aaa4abf79c8bb401f659ae31a882949c`. El equipo reporta **0,50664** para V17 en Kaggle; falta adjuntar el recibo. Los **0,50378** de V14 y **0,50315** de V16 son resultados separados. Antes de promover V17 al visor, valida la corrección en un periodo no usado para elegirla y solicita al líder autorización para el envío.
- **Diagnóstico estructural:** para H>0 `ajustar_rff` aprende `WRF − V10`, pero `exportar` suma esa corrección a V14. Es una transferencia entre bases que no se debe asumir equivalente. Próxima prueba recomendada: generar predicciones causales *out-of-fold* de V14 y aprender `WRF − V14`, comparando en un periodo reservado. V17 no usa directamente la lista enlazada ni el árbol binario en su corrección nueva.
- **Diagnóstico local por régimen:** el resumen de los 12 registros reportó RMSE medio por canal de RH **8,57916 → 8,54504**, T **0,81193 → 0,80492**, U **1,53206 → 1,52653** y V **1,40132 → 1,39834** (V14 MPS → V17). RH seca (<30 %) retrocedió aproximadamente **0,112 pp**; RH ≥90 % mejoró aproximadamente **0,101 pp**. Con rapidez WRF ≥8 m/s, el RMSE de rapidez subió de **3,89406 a 3,91218 m/s** y el sesgo negativo aumentó. Son diagnósticos de ventanas de desarrollo, no un control independiente; regenera estas cifras desde los artefactos antes de usarlas para una promoción.
- **Límite de entrada por comprobar:** `train.npz` termina en `2024063023`; `test.npz` empieza en `2024070200`, con 25 horas de separación. `app.modelo.ventanas` busca horas previas solo dentro del arreglo recibido y reemplaza las faltantes por la hora actual. El primer tiempo del `sample_submission.csv` es `2024070200`; de los 264 tiempos enviados, solo ese mapa (2 450 filas) cae en ese borde. Su impacto en el score no se ha medido. No atribuyas a este detalle la brecha con el líder sin una evaluación controlada.
- La validación 12/12 de desarrollo ya participó en la selección de V17; además, el corte adicional del 23 de junio se solapa en fechas con el control de junio. Para una promoción se requiere una ventana no usada al seleccionar el corrector, diagnóstico por RH/T/U/V y extremos, y la misma base y preprocesamiento en entrenamiento causal y aplicación.
- El visor continúa con V11. El CSV y `correccion_v17.npz` no integran V17 en la aplicación. Mantén separadas las cifras del envío y del producto hasta que se pruebe una ruta común de inferencia.
- Guía de arquitectura, riesgos y proceso: [Flujo del modelo y mejora](docs/FLUJO_MODELO_Y_MEJORA.md). Mantén allí las reglas estables; registra aquí los resultados medidos, hashes, comandos y próximos experimentos.

## V14 CUDA RTX 3060 y pruebas físicas · 8 de diciembre de 2026

- Se reentrenaron V13 y V14 en CUDA (RTX 3060). Checkpoint `salidas/candidato_v14/cordillera_v14.npz` (110 064 033 bytes), SHA-256 `e26c5ce57d8be73404dc6017960dedc9ba34105154a064d0cc94a0aba9c910d8`. CSV `salidas/candidato_v14/submission_v14.csv`, SHA-256 `d70e72a8d2019886a44b7881484987e4677b060141c51d410ace993c08ad4602`. Bases leídas: V11 `d79d95cd…a75dc`, V13 CUDA `8ddc2aa9…451ea`. Estos hashes difieren del V14 GTX 1660 Ti (`da6a5a9e…`, CSV `5e605b0f…`) al que el equipo atribuye **0,50378**; este binario no tiene puntaje Kaggle propio.
- Se volvió a verificar el CSV de forma independiente: 646 800 filas, `id,RH,T,U,V`, IDs idénticos a `sample_submission.csv`, valores finitos; RH 1,808–100, T 262,0–300,3 K, U −16,45–16,23, V −16,21–10,55 m/s, rapidez máxima 17,6 m/s, dentro de los rangos WRF de `train.npz`. Paridad NumPy f16 frente a PyTorch f32: MAE máxima 0,0029 pp RH, 0,0003 K T y 0,0006 m/s en viento; error máximo 0,060 pp, 0,0075 K y 0,032 m/s.
- **RH física (Magnus con Td de GFS):** sin entrenar se calculó una cota superior en el corte del 16 de junio (336 h): `RH = Magnus(Td GFS interpolado, T WRF real)`. Incluso con T perfecta, la RMSE de RH es **14,37 pp** en el horario CSV (todas las horas: 14,48), frente a **8,425 pp** del V14 causal registrado. Reemplazar la RH por la física empeora el resultado; se descarta. Una mezcla requiere predicciones V14 *out-of-fold*, que no existen en esta máquina. U5 ya incluye una cabeza Magnus aprendida.
- **`elevation` de Open-Meteo:** para el 20 de junio de 2024, la API histórica **sin** `elevation` reproduce exactamente `X` de `train.npz` (24 h, MAE y diferencia máxima 0 en los cuatro canales). Con `elevation=nan` se obtiene la orografía del modelo GFS: T difiere 1,82 K MAE (máx. 11,4 K), RH 1,59 pp (máx. 30) y viento hasta 3,5 m/s, porque también cambia la selección de celda. En el pronóstico actual la diferencia es similar (T 1,76 K MAE). `app/gfs_forecast.py` ya coincide con los datos de entrenamiento; no se debe fijar `elevation` ni sustituirla por `static.npz`, que describe la grilla WRF y no los puntos GFS. Esta descarga fue un diagnóstico de paridad, no datos de entrenamiento.
- Integración: el visor y `train/submission_notebook.ipynb` usan `models/cordillera.npz` (`fd3ee80d…`); la carpeta `app/` no tiene inferencia V14 (U2–U5, M1), que solo existe en `train/entrenar_v14.py` e importa PyTorch. Para cumplir §7d con V14 hay que llevar esa inferencia NumPy a `app/`, comprobar la paridad con el CSV y alojar el checkpoint de 105 MiB fuera de GitHub.

## Integración V14/V17 sin PyTorch · 8 de diciembre de 2026

- `app/modelo_v17.py` reúne la inferencia NumPy de V14 (U2, U3, U4, U5, M1 sobre V11) y de la corrección V17 (Ridge H0 + RFF con V10). Las funciones se copiaron literalmente de `train/`; `tests/test_modelo_v17.py` comprueba que sigan idénticas y que ningún archivo de `app/` importe `torch`. `predecir` repite el orden de `train.experimento_v17.exportar`.
- `app.modelo.Modelo` acepta un manifiesto JSON (`--pesos models/cordillera_v17.json`) que fija rutas y SHA-256 de V14 MPS `0a2176c8…`, V11, V10 y `correccion_v17.npz` `2f06de88…`. Con un `.npz`, la carga sigue igual: `models/cordillera.npz` continúa como arranque por defecto. El manifiesto usa las rutas de Rodrigo: `salidas/candidato_v14_mps/cordillera_v14.npz` y `salidas/candidato_v17_mps/correccion_v17.npz` (fuera de Git).
- Al integrar el commit `f7daf50` de Rodrigo (visor `--modelo v17`, `train/candidato_v17.ipynb`, V18–V21), su `app/modelo_v17.py` importaba `train.*` y por tanto PyTorch. Se unificó en un solo módulo NumPy que conserva su API (`ModeloV17(pesos_v14, correccion_v17)`, `PESOS_V14`, `CORRECCION_V17`, `id_modelo`, salida `(horas, 70, 35, 4)`) y añade `ModeloV17.desde_manifiesto`. `--modelo v17` y `--pesos models/cordillera_v17.json` cargan la misma inferencia y comparten la caché por `id_modelo`. El servidor ya no exige PyTorch ni pandas para V17.
- Paridad comprobada con el V14 RTX 3060: `train.verificar_v17` y el nuevo `train/submission_notebook.ipynb` regeneraron `submission_v14.csv` con el mismo SHA-256 `d70e72a8…` (792 mapas, 33 a las 00 UTC; unos 170–180 s en NumPy). El visor arrancó con `--pesos` y `torch` bloqueado, descargó el GFS actual y respondió una consulta en 14 s. La corrección V17 real queda pendiente de los archivos de Rodrigo.
- El notebook ya no reentrena el MLP de `train.entrenar`: carga el manifiesto con el mismo `Modelo` del visor, regenera `train/submission.csv` y exige el SHA-256 `1129e2e9…` del envío V17. Si el CSV se generó con otra BLAS (Mac), `train.verificar_v17` distingue diferencias de una unidad de redondeo de una falla real.
- `tests/test_dispositivos.py::test_descripcion_cpu_no_depende_de_sysconf` falla en Windows porque `os.sysconf` no existe; es previo a esta integración.

## Próximo ciclo de mejora

Este plan es una prioridad de trabajo, no un experimento ya ejecutado. Sigue las reglas de las Bases v1.3 §7a/§7d: modelos públicos de IA permitidos, pero solo los datos oficiales para entrenar y generar el CSV de Kaggle; el producto debe integrar como núcleo el mismo modelo del envío.

1. Añadir una prueba automatizada que exponga el fallback de `t-2,t-1` al inicio de `test.npz`. Confirmar si existen entradas GFS oficiales autorizadas para completarlo; si no, documentar el fallback y medir su efecto sin usar etiquetas externas.
2. Construir mapas V14 causales *out-of-fold* y aprender el residuo `WRF − V14`. Compararlo con el corrector V17 que aprende `WRF − V10`; fijar desde el inicio cortes, base, dispositivo, parámetros, tolerancias y métricas.
3. Medir ganancia y regresiones por tramo, canal y régimen; validar una sola vez en un periodo reservado. Si un tramo pierde más que `epsilon`, no promover. Si queda dentro de `±epsilon`, registrar empate, conservar el baseline y ajustar solo con datos de desarrollo. No convertir el holdout en feedback repetido.
4. Solo con el flujo anterior estable, hacer ensayos separados de capacidad (U-Net/atención/Transformer meteorológico), pesos públicos pequeños, un Transformer local para NLP de consultas y estructuras de recuperación. Para NLP, la salida debe ser una llamada estructurada validada por el servidor; no debe generar pronósticos.
5. No iniciar RL salvo que exista una política secuencial, recompensa válida basada en datos permitidos y prueba sin fuga. Para mapas continuos, mantener primero la pérdida supervisada contra WRF. No usar leaderboard, `test.npz` ni autoetiquetas no verificadas como recompensa.
6. Tras pasar los gates, verificar CSV, hashes, paridad de inferencia y producto; actualizar el notebook canónico y solicitar autorización al líder para envío o promoción.

Los gates, el formato de feedback, los criterios de empate/rechazo y el conjunto de pruebas están en la [skill Cordillera](.agents/skills/cordillera/SKILL.md) y en la [guía del flujo](docs/FLUJO_MODELO_Y_MEJORA.md). No hay aún un sistema automático que reentrene o promocione modelos; este procedimiento se registra y ejecuta de forma controlada.

## Experimento Qiskit · corrida c105924a · 8 de diciembre de 2026

- **Decisión:** se conserva el modelo clásico. La QNN no pasó el gate de desarrollo, el intervalo del holdout ni los guardrails. No se generó CSV ni se tocó el visor.
- **Diseño pareado:** una sola corrida entrenó un MLP de PyTorch y la misma arquitectura con el bloque no lineal reemplazado por una `EstimatorQNN` de 6 qubits (`real_amplitudes`, simulador `StatevectorEstimator` local, sin backend remoto). Canal V, objetivo `WRF − V14` causal *out-of-fold*, seis rasgos (anomalías V14 de V y U, V de GFS interpolado, elevación, seno y coseno de la hora UTC), 4 000 muestras de entrenamiento por fold y semillas {0, 1, 2}. Folds definidos por tiempo: desarrollo 16 de mayo y 1 de junio; holdout 16 de junio, que ya había intervenido en la selección de V17, aunque no en la de este ensayo.
- **Resultados (skill oficial en horario CSV, V14 / MLP / QNN, Δ QNN−MLP):**
  - 16 de mayo: 0,37910140 / 0,37835435 / 0,37797948 · Δ −0,00037487.
  - 1 de junio: 0,43565516 / 0,43531494 / 0,43415926 · Δ −0,00115568.
  - 16 de junio (holdout): 0,40231173 / 0,40219427 / 0,40229290 · Δ +0,00009863 · IC 95 % pareado por días [−0,00010190; +0,00026467].
  - Rango observado de Δ: [−0,00115568; +0,00009863]; media −0,00047731. Con `epsilon` = 0,0003, ningún fold de desarrollo supera la tolerancia y el límite inferior del IC no es positivo.
- **Lectura:** las dos ramas quedan por debajo de V14 sin corregir en los tres folds. El residuo de V para estos rasgos no tiene una señal que un corrector pequeño explote, sea clásico o cuántico. El resultado coincide con V19–V21 y con la baja persistencia del residuo por celda que midió `train/bitacora.py`.
- **Coste:** corrida completa de 127,8 s en CPU. Por fold, el MLP ajustó en ≈0,08 s e infirió en ≈0,025 s; la QNN tardó ≈36–38 s en ajustar y ≈3,4–3,8 s en inferir, unas 450 veces más lenta en el ajuste.
- **Reproducción:** `uv pip install --python .venv/bin/python -r requirements-qiskit.txt` (qiskit 2.6.3, qiskit-machine-learning 0.9.1) y `.venv/bin/python -m train.experimento_qiskit`. Código en revisión `df352a8` más `train/experimento_qiskit.py` (SHA-256 `3b39be05e7247797fd770a7c3e85fb0722a0dd94d565be8e325f09a9546274a4`). Informe `salidas/experimento_qiskit/comparacion_pareada.json` (SHA-256 `1e9ba3e1a166f15ab610678e55358b67bc35a2871276646e2549c4f8694a47c9`), fuera de Git con las predicciones pareadas.
