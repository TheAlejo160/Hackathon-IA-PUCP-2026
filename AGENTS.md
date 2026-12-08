# AGENTS.md

Canonical repository instructions. Keep `CLAUDE.md` synchronized with this file.

<!-- codebase-memory-mcp:start -->
For structural codebase exploration, use the installed `codebase-memory` skill.
<!-- codebase-memory-mcp:end -->

## Objetivo y fuentes

Cordillera participa en la Hackathon IA PUCP 2026. El reto pide convertir el GFS de unos 27 km en mapas de 3 km de humedad, temperatura y viento, competir en Kaggle y usar el mismo modelo en un producto. El visor ayuda a revisar qué celdas agrícolas requieren atención y a qué hora.

Para retomar el trabajo, lee primero el [contexto del proyecto](docs/CONTEXTO_PROYECTO.md), la [guía del flujo del modelo y mejora](docs/FLUJO_MODELO_Y_MEJORA.md) y [CONTINUIDAD.md](CONTINUIDAD.md). El contexto reúne arquitectura, datos, entrega y skills; la guía distingue los componentes reales y fija el protocolo de evaluación; continuidad registra puntajes, hashes, pruebas y cambios que el equipo aún debe verificar.

Consulta la [guía del equipo](docs/GUIA_EQUIPO.md) para el análisis de las bases v1.3, la guía de participantes, el kickoff y la guía de equipos de Kaggle. La [auditoría de requisitos](docs/AUDITORIA_HACKATHON.md) incluye la ronda de preguntas del kickoff. Las bases y las actualizaciones oficiales de la organización resuelven discrepancias. Por ejemplo, la guía indica cinco envíos diarios y el kickoff indica diez. Verifica el límite vigente en Kaggle antes de planificar los envíos. El [reporte del producto](REPORTE_PRODUCTO.md) conserva los resultados y las limitaciones medidos.

## Reglas del reto y del repositorio

- El equipo tiene de 2 a 4 integrantes. Cada integrante se inscribe en Luma. El líder registra al equipo en el formulario oficial y replica exactamente ese nombre en Kaggle. Inscripción hasta el **7 de diciembre de 2026, 23:59 en Lima**.
- Para el entrenamiento, la validación y las predicciones de Kaggle usa los archivos oficiales del concurso. El producto usa GFS actual de Open-Meteo y los mismos pesos y preprocesamiento que el envío elegido. Las bases permiten herramientas de IA y fuentes externas alrededor del núcleo del producto. Prohíben compartir código o predicciones entre equipos.
- Trabaja en el repositorio privado de `TheAlejo160` durante el desarrollo. El propietario decide quién recibe acceso. Pídele autorización antes de invitar o retirar colaboradores, cambiar la visibilidad o hacer un envío oficial. Usa la identidad Git autorizada por quien publica el cambio y revisa las coautorías. [Plantilla oficial](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026)
- Mantén fuera de Git los cuatro archivos originales, el ZIP de Kaggle, el CSV generado, los cachés, los entornos virtuales y las credenciales. Versiona el checkpoint de Cordillera y los archivos necesarios para reproducirlo.

## Archivos y comandos

| Archivo | Función |
| --- | --- |
| [README.md](README.md) | Instalación, arranque y acceso desde Mac, Windows e iPad. |
| [docs/FLUJO_MODELO_Y_MEJORA.md](docs/FLUJO_MODELO_Y_MEJORA.md) | Arquitectura real, ruta de datos, riesgos conocidos y reglas para evaluar mejoras. |
| [train/submission_notebook.ipynb](train/submission_notebook.ipynb) | Notebook del candidato. Guarda los resultados de ejecución y verifica el formato y los hashes. |
| [train/candidato_v5.ipynb](train/candidato_v5.ipynb) y [train/candidato_v6.ipynb](train/candidato_v6.ipynb) | Reajustan candidatos separados con todo el entrenamiento oficial. V6 especializa la afinidad por grupos de canales. |
| [train/candidato_v7.ipynb](train/candidato_v7.ipynb) y [train/calibrar_residuos.py](train/calibrar_residuos.py) | Reproducen el candidato v7. `--validar 2024061600` compara v6 y v7 con observaciones excluidas del ajuste. |
| [train/candidato_v8.ipynb](train/candidato_v8.ipynb) y [train/anclar.py](train/anclar.py) | Reproducen v8. `--validar 2024061600` compara v7 y v8 en el corte de junio. |
| [train/candidato_v9.ipynb](train/candidato_v9.ipynb) y [train/aprender_afinidad.py](train/aprender_afinidad.py) | Reproducen v9. `--validar 2024061600` compara v8 y v9 con la misma climatología del corte. |
| [train/candidato_v10.ipynb](train/candidato_v10.ipynb) y [train/afinar_horas.py](train/afinar_horas.py) | Reproducen la rama horaria. `--validar 2024032600` evalúa una ventana adicional con la arquitectura congelada. |
| [train/candidato_v11.ipynb](train/candidato_v11.ipynb) y [train/afinar_viento.py](train/afinar_viento.py) | Reproducen v11, miden 10 tramos y vuelven a entrenar el modelo base para comprobar el corte adicional del 23 de junio. |
| [train/entrenar_v12.py](train/entrenar_v12.py) y [train/experimento_v12.py](train/experimento_v12.py) | Reproducen v12 y sus validaciones causales; v12 añade la rama espacial U3 sobre v11. |
| [train/entrenar_v13.py](train/entrenar_v13.py) y [train/experimento_v13.py](train/experimento_v13.py) | Reproducen v13, con U2, U3 y U4; el checkpoint final v12 no es requisito para entrenar v13. |
| [train/entrenar_v14.py](train/entrenar_v14.py) y [train/experimento_v14.py](train/experimento_v14.py) | Reproducen v14, que parte del checkpoint v13 y añade M1 y U5; genera artefactos en `salidas/candidato_v14/`. |
| [train/experimento_v15.py](train/experimento_v15.py) y [train/entrenar_v15.py](train/entrenar_v15.py) | Evalúan una corrección causal por canal sobre v14. Solo exportan V15 si mejora al menos uno de los 12 tramos comparados y no retrocede en ninguno; dos registros corresponden al corte adicional. |
| [train/experimento_v16.py](train/experimento_v16.py) y [train/candidato_v16.ipynb](train/candidato_v16.ipynb) | Reutilizan las cachés MPS de V12–V14 para ajustar U por celda y verificar los 12 tramos antes de exportar. |
| [train/experimento_v17.py](train/experimento_v17.py) | Ajusta Ridge espacial para H0 y un corrector RFF con residuos causales de V10 para H>0, aplicado sobre V14; exporta tras ganar estrictamente los 12 tramos de desarrollo. |
| [train/probar_humedad.py](train/probar_humedad.py) | Compara calibradores y recuperación vectorial de residuos de RH con pronósticos causales. |
| [train/probar_moe.py](train/probar_moe.py) | Reentrena expertos por cortes, compara selectores binarios y calibradores de residuos. Guarda RMSE, reglas y errores en extremos por ventana. |
| [train/candidato_v4.ipynb](train/candidato_v4.ipynb) y [train/sectorizar.py](train/sectorizar.py) | Reproducen los expertos meteorológicos por sector y el CSV v4. El backtest de mayo corre con `--mayo`. |
| [train/candidato_v3.ipynb](train/candidato_v3.ipynb) y [train/repuntar.py](train/repuntar.py) | Entrenan las ramas regional y espacial de v3 y generan el segundo candidato de repunte. |
| [train/candidato_v2.ipynb](train/candidato_v2.ipynb) y [train/mejorar.py](train/mejorar.py) | Reproducen el candidato v2, comparan los bloques de junio y generan el CSV y los pesos en `salidas/candidato_v2/`. |
| [train/entrenar.py](train/entrenar.py) | Entrena el MLP con **PyTorch en CPU**, evalúa por corte temporal y genera `models/cordillera.npz` y `train/submission.csv`. |
| [app/modelo.py](app/modelo.py) | Preprocesamiento compartido y ejecución de los pesos con NumPy o MLX. |
| [app/gfs_forecast.py](app/gfs_forecast.py) y [app/servidor.py](app/servidor.py) | Obtienen GFS actual, ejecutan el modelo y sirven el visor. El caché reutiliza mapas y conserva horas vigentes del último pronóstico si la descarga falla. |
| [app/consultas.py](app/consultas.py) y [train/entrenar_consultas.py](train/entrenar_consultas.py) | Interpretan preguntas en español y reproducen el clasificador auxiliar `models/consultas.json`. Sus ejemplos de lenguaje pertenecen al visor, conforme a la regla 7d. |
| [app/web/](app/web/) | Visor con selección por celda, consultas, tabla horaria y actualización automática. |

Desde la raíz del repositorio, con un entorno virtual de Python 3.13 activado:

```bash
# Visor con los pesos existentes. Requiere data/static.npz.
python -m pip install -r requirements-app.txt
python -m app.servidor

# Entrenar de nuevo. Requiere los cuatro archivos en data/.
python -m pip install -r requirements.txt
python -m notebook train/submission_notebook.ipynb
```

El visor funciona en `http://127.0.0.1:8000`. En Windows puede servirse con NumPy. El iPad abre la interfaz en Safari conectado a un servidor de la misma red. En un Mac Apple Silicon con MLX instalado, `python -m app.servidor --motor mlx` ejecuta el mismo modelo. Mantén NumPy como arranque por defecto. El clasificador auxiliar se entrena con `python -m train.entrenar_consultas`. Para cada consulta calcula el indicador sobre la celda y las horas vigentes. Un único hilo de descarga renueva el pronóstico y el visor recibe el cambio sin recargar la página.

## Contrato del modelo y comprobaciones

- Coloca `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `data/`. Ajusta pesos, normalización y climatología con las horas anteriores al **16 de junio de 2024, 00:00 UTC**. Valida con las horas posteriores o iguales al corte. Conserva ese corte al comparar variantes. Con autorización del propietario se puede producir un candidato final separado con las 2 935 horas de `train.npz` oficial, después de congelar la arquitectura y registrar las comparaciones temporales. El ajuste final no recibe una métrica de validación sobre las horas que incorpora.
- El equipo reporta **0,49718 con v12**, **0,49978 con v13** y **0,50378 con v14** en Kaggle. V14 supera v13 en **0,00400** y conserva la mejor validación temporal local (*skill* **0,400959** frente a **0,397018** en el corte principal). Mantén sus capturas o registros como evidencia antes de etiquetar puntajes como verificados. La [skill Cordillera](.agents/skills/cordillera/SKILL.md) resume el flujo reproducible. Para promover otra arquitectura, conserva el corte del 16 de junio, evalúa fuera de las ventanas usadas para ajustar y reporta RMSE de RH, T, U y V por separado, incluidos los extremos de humedad y viento. Usa solo predicciones causales y WRF oficial anterior a cada corte para aprender correcciones. [Arquitectura y fuentes](docs/CONTEXTO_PROYECTO.md)
- V17 MPS ganó 12/12 tramos en las ventanas de desarrollo, con delta mínimo **+0,00071972** y medio **+0,00261292** frente a V14 MPS. El equipo reporta **0,50664 en Kaggle** y puesto **39/82**, pendiente de adjuntar comprobante. Como las ventanas ya se usaron para explorar la corrección, el 12/12 no es una validación ciega ni demuestra el puntaje de Kaggle. Consulta [CONTINUIDAD.md](CONTINUIDAD.md) antes de promoverlo.
- Los entrenadores PyTorch de v12–v14 detectan CUDA/ROCm, luego MPS y finalmente CPU. `CORDILLERA_TORCH_DEVICE` permite fijar `cpu`, `cuda`, `rocm` o `mps`; se informa el backend y la memoria expuesta por el sistema. MPS permite operaciones no deterministas con advertencia. La selección aún no ajusta lotes a la memoria, y MLX/Neural Engine no son backends de entrenamiento de estos candidatos.
- Usa tres horas de GFS `t-2, t-1, t` con forma `(3, 17, 13, 4)`; la salida por hora tiene forma `(70, 35, 4)`. Respeta el orden `RH, T, U, V`, las unidades `%, K, m/s, m/s` y la orientación de las grillas. La fila 0 es norte en GFS y sur en WRF. La columna 0 es oeste. Los timestamps de los datos son UTC.
- El CSV debe tener **646 800 filas**, columnas `id,RH,T,U,V`, los IDs en el orden exacto de `sample_submission.csv` y valores finitos. Registra los SHA-256 del CSV y del checkpoint. El *skill score* temporal local y el puntaje del leaderboard son mediciones distintas.
- Para aprender una corrección residual, usa predicciones causales *out-of-fold* de la misma versión base a la que aplicarás la corrección. No entrenes sobre `WRF − V10` para sumar el resultado a V14 sin justificar y validar causalmente esa transferencia. Conserva un periodo que no se use para elegir rasgos, pesos ni umbrales; si una ventana participó en esa selección, informa el resultado como desarrollo, aunque gane 12/12.
- En cada comparación reporta *skill*, RMSE de RH/T/U/V, sesgo y extremos (RH <30 %, RH ≥90 %, rapidez WRF ≥8 m/s), tanto por tramo como para las horas del CSV y todas las horas. Indica solapamientos, checkpoint base y dispositivo. No ocultes regresiones por canal detrás de una mejora promedio.
- Comprueba la continuidad de las entradas `t-2,t-1,t` al inicio de cada conjunto. `app.modelo.ventanas` rellena con la hora actual cuando una hora previa no existe en el arreglo recibido; documenta y prueba los límites de `train.npz`/`test.npz`, y no atribuyas un efecto en Kaggle hasta medirlo.
- Backtest, exportación y visor deben compartir la misma inferencia o demostrar paridad. No promociones una corrección al producto solo porque generó un CSV; integra y prueba explícitamente el checkpoint y la corrección. La guía [Flujo del modelo y mejora](docs/FLUJO_MODELO_Y_MEJORA.md) explica el estado actual y el orden de trabajo.
- Corre `python -m unittest discover -s tests`. Si modificas el entrenamiento, ejecuta el notebook completo y comprueba el CSV y el checkpoint. Si modificas la inferencia, prueba el visor con GFS actual y usa `python -m train.medir --mlx` en Mac para comprobar que MLX y NumPy siguen dando predicciones equivalentes.
- Al modificar las consultas, verifica mínimos, máximos, promedios, umbrales y hora de Lima con una serie de valores distintos. Prueba una pregunta fuera de alcance y un cambio de pregunta durante la actualización.
- Prueba la v2 con `python -m app.servidor --pesos models/cordillera_v2.npz --puerto 8001`. V3 puede probarse en el puerto 8002 con `--pesos models/cordillera_v3.npz`. Si cambian los pesos elegidos para Kaggle, actualiza el visor, el notebook y el reporte con el mismo candidato. Reinicia el servidor para cargar los nuevos pesos.

## Técnicas nuevas y feedback

- Antes de añadir Deep Learning, Transformer, fine-tuning, pesos públicos, una base vectorial, RL o una estructura de datos, define qué error medido resolvería y compáralo con el baseline. Las Bases v1.3 §7a/§7d permiten modelos públicos de IA, pero Kaggle solo puede entrenarse y predecirse con los datos oficiales. El producto debe usar como núcleo el mismo modelo del envío. Consulta la [auditoría](docs/AUDITORIA_HACKATHON.md), la [guía del equipo](docs/GUIA_EQUIPO.md) y la [skill Cordillera](.agents/skills/cordillera/SKILL.md).
- Para los campos meteorológicos, prioriza aprendizaje supervisado causal contra WRF. RL no es el método por defecto para regresión de mapas; solo se evalúa si existe una política y recompensa válidas sin fuga y compatibles con las reglas. Un LLM/Transformer pequeño puede probarse para interpretar lenguaje del producto y producir una solicitud tipada; el servidor valida y calcula, el LLM no genera los campos del CSV.
- No asumas que una “base vectorial”, árbol, lista enlazada o más parámetros mejorarán el resultado. Conserva la recuperación exacta por arreglos mientras cumpla latencia y memoria; prueba índices aproximados, estructuras adicionales o más capacidad solo con benchmark de exactitud, costo y generalización. Usa POO para contratos/estado claros y funciones puras para transformaciones; evita abstraer sin necesidad.
- Predeclara cortes, parámetros, tolerancia y guardrails. Un candidato debe ganar en las ventanas de desarrollo por más que una tolerancia basada en repetibilidad y no exceder regresiones permitidas por canal/régimen; después debe superar una ventana reservada con evaluación pareada. Una pérdida rechaza la promoción; un empate no es mejora y conserva el baseline. Si falla, itera solo con datos de desarrollo: no reutilices el holdout para ajustar. La skill define gates y pruebas.
- Genera siempre el CSV del candidato al terminar su evaluación, apruebe o no. Guárdalo en `salidas/candidato_vN_mps/`, verifica 646 800 filas, el encabezado `id,RH,T,U,V`, los IDs en orden oficial y valores finitos, y registra su SHA-256. Si el candidato no aprobó el gate, deja en esa carpeta una nota que lo diga y el resultado del bloque que perdió. Solo un candidato aprobado se recomienda como envío; el leaderboard nunca es feedback de entrenamiento ni de selección de hiperparámetros. Para ahorrar tiempo, reutiliza los estados finales ya entrenados con la misma firma: V23 y V25 comparten U4 geográfica y U5 ancha.
- Mejora por capas, de la más barata a la más cara. (1) Recombina miembros ya entrenados con `train/apilar.py`: pesos por canal o por grupo horario UTC, ajustados con origen rodante (cada bloque usa solo bloques previos sin solape) y evaluados con el gate. Corre en CPU, tarda minutos y su CSV reutiliza estados finales. (2) Agrega un miembro nuevo con `train/miembros.py` solo si ataca una causa medida y se equivoca distinto que los demás. Registra sus mapas causales en los siete bloques con las semillas de V18. (3) Reentrena arquitecturas o cambia el contrato de entrada solo con un ciclo completo y V18 medido de nuevo como base.
- Antes de proponer un miembro, localiza el error: canal, régimen (RH <30 %, RH ≥90 %, viento ≥8 m/s), hora UTC, relieve y tramo que falla. U/V es el canal con menor *skill*. Las horas GFS `t+1`/`t+2` como entrada y una pérdida alineada con la métrica oficial (`1 − RMSE/RMSE_clima` por canal) son las palancas pendientes de mayor techo; requieren autorización para cambiar el contrato `t-2..t` y un reentrenamiento completo.
- Cuida el equipo: corre como máximo dos trabajos de GPU a la vez y la CPU con `nice`. Vigila `ProcessInfo.thermalState` y pausa con `SIGSTOP` si llega a 2 (serio). Exporta el CSV en paralelo con la validación cuando el candidato ya esté congelado. En bucles de espera usa `pgrep -f "[n]ombre"` para que el patrón no coincida con el propio shell.
- Registra por ejecución la versión Git, hashes, semillas, dispositivo, datos, hiperparámetros, métricas por tramo/canal/régimen, tiempos, memoria y resultado del gate. Aprende de aciertos y errores con evidencia fuera de muestra; no uses el leaderboard ni etiquetas de `test.npz` como feedback de entrenamiento. No hay un orquestador automático de estos gates todavía: no afirmes que existe hasta implementarlo y probarlo.
- Para el experimento Qiskit, una misma corrida debe entrenar y evaluar una QNN y un control clásico pareado con idénticos folds, rasgos, objetivo y fechas. Registra ambos resultados, deltas por fold, rango observado, intervalo pareado, guardrails y costes; después de cada corrida, gane o pierda, publica el resumen reproducible en un commit directo a `main`. Mantén fuera de Git los datos, mapas, cachés, checkpoints y CSV generados. Qiskit solo pasa a ser la rama preferida junto con el resto del modelo si supera todas las ventanas de desarrollo por encima de `epsilon`, los guardrails, el holdout independiente con límite inferior del intervalo pareado mayor que cero, y las pruebas de reproducibilidad e integración local. Si falla o empata, conserva el baseline clásico y registra el resultado. Ejecuta el [experimento pareado](train/experimento_qiskit.py) según la [guía Qiskit](docs/EXPERIMENTO_QISKIT.md).

## Continuidad de experimentos

Mantén [CONTINUIDAD.md](CONTINUIDAD.md) con puntajes confirmados o informados (distingue ambos), comandos reproducibles, hashes, qué quedó ejecutándose, limitaciones y próxima comprobación. Para Qiskit, registra y publica en `main` un resumen por cada corrida, incluidas las que pierden o empatan; no subas sus artefactos generados. Actualízalo al terminar cada tanda y antes de una interrupción, en particular si el cupo disponible cae a 10–5 %. Actualiza también [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) cuando cambie la arquitectura, los resultados comprobados o el estado de integración; conserva el procedimiento duradero en la guía del flujo, no solo en el registro cronológico.

## Entrega

El **8 de diciembre de 2026 a las 23:59, hora de Lima**, cierran Kaggle y el formulario oficial. Selecciona los dos envíos finales. Completa el README con integrantes e instrucciones de ejecución, el notebook reproducible, los pesos o su enlace accesible y el reporte. Verifica que el repo público, la demo o su ejecución local y el video público de hasta 5 minutos sean accesibles antes de llenar el formulario. El filtro de preselección exige un *skill score* privado mayor que cero. La [lista de entrega y la rúbrica](docs/GUIA_EQUIPO.md#entrega-y-fechas-en-hora-de-lima) tienen el detalle.
