---
name: cordillera
description: Reproduce, validate, and improve Cordillera with causal GFS-to-WRF experiments, strict acceptance gates, auditable feedback, approved public pretrained models, product NLP, CSV export, and NumPy/MLX parity. Use for model experiments, regressions, architecture decisions, or competition handoff in this repo.
---

# Cordillera

Lee [AGENTS.md](../../../AGENTS.md), [contexto del proyecto](../../../docs/CONTEXTO_PROYECTO.md), la [guía del flujo y mejora](../../../docs/FLUJO_MODELO_Y_MEJORA.md), [CONTINUIDAD.md](../../../CONTINUIDAD.md) y el [reporte](../../../REPORTE_PRODUCTO.md). Confirma desde esos archivos cuál es la base actual, qué puntajes son reportados o verificados, qué dispositivo produjo los artefactos y si hay entrenamiento activo. No supongas que una arquitectura o una técnica mencionada como futura ya existe.

## Reglas del reto que limitan el diseño

- Las Bases v1.3, §7a y §7d, permiten modelos públicos de IA, pero para entrenar y generar el envío de Kaggle exigen exclusivamente el dataset oficial. El producto debe tener como núcleo el mismo modelo del envío, alimentado con GFS de Open-Meteo. Consulta las síntesis en [AUDITORIA_HACKATHON.md](../../../docs/AUDITORIA_HACKATHON.md) y [GUIA_EQUIPO.md](../../../docs/GUIA_EQUIPO.md); los documentos oficiales prevalecen ante discrepancias.
- La [Guía del participante](../../../docs/GUIA_EQUIPO.md), pp. 4–5, recomienda validación temporal y advierte que no se optimice solo para el leaderboard público. El leaderboard privado es el que cuenta.
- No uses etiquetas `test.npz`, predicciones de otros equipos ni fuentes externas para crear el CSV del reto. Las herramientas de IA pueden ayudar a desarrollar el código; eso no cambia la regla sobre datos.
- No subas los PDF originales ni datos de Kaggle a Git si están excluidos por las reglas del repo. La guía y la auditoría del proyecto resumen su contenido y procedencia.

## Qué está implementado y qué es una hipótesis

- El predictor actual es supervisado con WRF. V14 combina V11 con U2–U5 y M1; V17 usa Ridge para H0 y un RFF que aprende `WRF − V10` para H>0, cuya corrección se aplica sobre V14. Esa diferencia entre base de aprendizaje y base de aplicación es un riesgo, no una prueba de error causal. La siguiente hipótesis es entrenar `WRF − V14` con mapas causales *out-of-fold* de V14.
- M1 hace recuperación numérica con arreglos y pesos de checkpoints. No hay un servicio externo de base de datos vectorial. Las cachés de `salidas/experimentos_*` contienen resultados de backtest, no la memoria viva del visor.
- `HistorialEnlazado` y `ArbolBinarioExpertos` existen en el entrenamiento experimental. No se deben agregar una lista, árbol o vector database solo para cumplir una etiqueta: compara con arreglos/índices simples y mide exactitud, latencia, memoria y complejidad.
- La corrección meteorológica es regresión supervisada contra WRF, no RL. El parser local de consultas es NLP ligero; no es un LLM, un Transformer ni un sistema general de razonamiento. El visor sigue con V11 hasta que otra versión se integre y valide explícitamente.

## Flujo estructurado de experimento

1. **Fijar la pregunta.** Escribe la hipótesis, la variable/régimen al que apunta, el checkpoint base, los datos, dispositivo, semillas, parámetros que se probarán, métrica y criterio de aceptación antes de ejecutar.
2. **Comprobar el contrato de datos.** Verifica formas, tiempos, unidades, canales, orientación de grillas, continuidad de `t-2,t-1,t` y procedencia de cachés. Detecta el borde actual: `train.npz` termina en `2024063023` y `test.npz` empieza en `2024070200`; `ventanas()` rellena tiempos ausentes con la hora actual. No cambies ese fallback ni lo tapes con fuentes no autorizadas sin medir y documentar el efecto.
3. **Reproducir la referencia.** Usa el mejor checkpoint disponible como control y guarda hashes de pesos, entrada y configuración. Usa una carpeta de salida/caché nueva si cambian datos, checkpoint, código de características o dispositivo.
4. **Entrenar sin fuga.** Para todo corrector, los mapas de entrenamiento deben ser predicciones *out-of-fold* generadas antes de observar el WRF de esas horas. La base que produjo los mapas debe coincidir con la base a la que se aplica la corrección. Ajusta normalización, selección de rasgos, árboles, parámetros y early stopping solo con entrenamiento/desarrollo, nunca con el holdout sellado ni con `test.npz`.
5. **Elegir complejidad por evidencia.** Empieza con una ablación pequeña sobre V14 y errores medidos. U-Net, CNN, atención o Transformers para la parte meteorológica son hipótesis: la muestra temporal es limitada y más parámetros pueden sobreajustar. Incrementa capacidad solo si mejora los periodos excluidos y el costo de inferencia cabe en los objetivos del producto.
6. **Separar el NLP del pronóstico.** Para el visor, puede probarse un modelo público pequeño o Transformer en español como sustituto/complemento del clasificador local. Su salida debe ser una llamada estructurada con variable, operación, periodo y celda; el servidor valida tipo, rangos, hora Lima y alcance antes de calcular. Un LLM no genera RH/T/U/V ni altera el CSV.
7. **Tratar RL con cautela.** No apliques aprendizaje por refuerzo al predictor de campos continuos solo porque se solicita una “base de refuerzo”. Primero debe existir una política secuencial y una recompensa válida, derivada de datos permitidos y sin fuga temporal. Nunca uses el leaderboard público/privado o etiquetas de test como recompensa de entrenamiento. Para Cordillera, empieza por pérdidas supervisadas y correcciones causales.
8. **Medir por canal y régimen.** Reporta skill, RMSE y sesgo firmado de RH, T, U y V por tramo, horario del CSV y todas las horas. Incluye RH <30 %, RH ≥90 %, rapidez WRF ≥8 m/s, distribución por hora y elevación cuando corresponda. No aceptes que una media oculte una regresión relevante.

## Puertas de aceptación y feedback

Calcula `delta = skill_candidato − skill_base` para cada ventana temporal predefinida. Define antes de mirar el resultado una tolerancia `epsilon` a partir de la repetibilidad numérica de la corrida y el backend; no inventes ni ajustes el umbral después de ver el holdout.

| Resultado | Decisión |
| --- | --- |
| Error de datos, fuga causal, fallo de tests, artefactos no reproducibles o cambio de base no declarado | **Rechazar.** No exportar ni integrar. Corregir el origen y repetir desde una caché limpia. |
| Algún tramo de desarrollo `delta < -epsilon` o regresión que cruza un guardrail predefinido por canal/régimen | **No pasa.** Mantener el baseline, diagnosticar los tramos fallidos y modificar solo con datos de desarrollo. |
| Todos los tramos `delta > epsilon`, pero no hay evaluación reservada independiente | **Pasa desarrollo, no promoción.** Conservar como candidato y ejecutar la prueba sellada una vez. |
| `abs(delta) ≤ epsilon` o el intervalo pareado incluye cero | **Empate/no evidencia de mejora.** No sustituir el baseline. Revisar ablaciones, latencia, incertidumbre y causa del empate en desarrollo; no ajustar mirando el holdout. |
| Desarrollo aprobado, límite inferior del intervalo pareado por bloques/días del holdout mayor que cero y guardrails satisfechos | **Candidato promovible.** Reproducir CSV, integrar explícitamente en producto y obtener autorización del líder antes del envío. |

El umbral `epsilon` y los guardrails deben guardarse en la configuración antes de evaluar. Si el holdout falla o empata, se considera consumido para esa hipótesis: no se vuelve a entrenar contra él; se requiere otro periodo no usado. “Rehacer hasta que pase” solo significa iterar en desarrollo, nunca gastar repetidamente la prueba ciega.

Cada ejecución debe dejar un informe legible por máquina con `run_id`, versión Git, hashes de datos/modelos, semillas, dispositivo, parámetros, cortes, métricas por tramo/canal/régimen, tolerancias, tiempos, memoria y decisión del gate. El feedback conserva resultados positivos y negativos, pero solo transfiere un hallazgo a otra fecha/régimen si se reproduce fuera de las ventanas que lo sugirieron. No hay hoy un orquestador automático que implemente todos estos gates: aplica el protocolo manualmente hasta que exista código y tests para automatizarlo.

### Regla de promoción y publicación para Qiskit

- En una misma ejecución compara la QNN con un control clásico pareado y guarda ambas predicciones, métricas por fold, `delta_skill`, rango mínimo/máximo, intervalo pareado y costes. Los folds, rasgos, objetivo y periodo tienen que ser idénticos.
- Registra cada corrida en `CONTINUIDAD.md`, también si pierde o empata, y publica el resumen reproducible mediante un commit directo a `main`. Versiona código, configuración y métricas resumidas; no agregues datos oficiales, mapas OOF, cachés, checkpoints ni CSV generados.
- Qiskit no reemplaza ni elimina las ramas existentes por una mejora promedio. Pasa a la configuración preferida como rama híbrida adicional solo después de superar todas las ventanas predeclaradas por más de `epsilon`, respetar todos los guardrails, obtener un límite inferior del intervalo pareado mayor que cero en un holdout independiente de un solo uso y pasar las pruebas de reproducibilidad, latencia e inferencia local.
- Si no supera esos gates, registra el resultado negativo o empate y conserva la configuración clásica. El cambio de preferencia no es automático: requiere que el ejecutor, los tests y la integración del producto estén implementados y que las instrucciones del repo reflejen la evidencia. La política aún no significa que exista código de entrenamiento Qiskit.

## Pruebas que debe cubrir un candidato

- Integridad de los cuatro archivos oficiales, timestamps, huecos, dimensiones, unidades, orientación norte-sur y canales.
- Pruebas temporales que fallen si el ajuste ve WRF del bloque evaluado; procedencia y hashes de cada mapa *out-of-fold*.
- Reproducción del baseline y de la corrección con el mismo checkpoint y parámetros.
- Métrica por ventanas, variables y extremos; gate explícito para pérdidas y empates.
- CSV con 646 800 filas, encabezado `id,RH,T,U,V`, IDs únicos y en orden exacto, valores finitos y RH entre 0 y 100; hashes del CSV y checkpoint/corrección.
- Paridad entre backtest, exportación y visor; en Mac, paridad NumPy/MLX con tolerancia numérica medida. El producto debe correr con GFS actual y el candidato elegido, no con un modelo distinto.
- Pruebas NLP para consultas admitidas, fuera de alcance, horas UTC/Lima, límites/unidades, errores estructurados y latencia. Un modelo de lenguaje nunca debe eludir validaciones del servidor.

## Programación, estructuras y optimización

- Usa objetos cuando encapsulen estado y contrato claros (modelo, checkpoint, backend); usa funciones puras para transformaciones y métricas. Mantén tipos y validaciones explícitas y evita duplicar preprocesamiento entre backtest, exportador y app.
- Mantén la recuperación vectorial en arreglos y operaciones exactas mientras satisfaga latencia/memoria. Evalúa un índice aproximado o una base vectorial externa solo si el perfil real lo exige; mide el error de recuperación y la paridad respecto al método exacto antes de usarlo.
- Usa árbol/lista solo donde aporten una selección o historial causal medible. Para series de tamaño fijo, compara lista enlazada con arrays/ring buffers en tiempo, memoria y facilidad de serialización. No sustituyas código simple por estructuras más complejas sin benchmark.
- Ajusta hiperparámetros en una búsqueda acotada y predeclarada; guarda cada ensayo. Aumentar parámetros, usar un peso público pequeño, fine-tuning, cuantización o destilación son experimentos, no mejoras por defecto. Comprueba licencia, hash, consumo, reproducibilidad y mejora causal contra el baseline.

## Reproducción y comandos

- `python -m unittest discover -s tests` ejecuta las pruebas del repositorio.
- `python -m train.afinar_viento` reproduce V11; `train/candidato_v11.ipynb` conserva su flujo de entrenamiento.
- `python -m train.entrenar_v12`, `python -m train.entrenar_v13` y `python -m train.entrenar_v14` generan candidatos en `salidas/`; V14 requiere primero V13.
- `python -m train.experimento_v17` reproduce la evaluación; `python -m train.experimento_v17 --exportar` exporta solo con su gate actual. V17 ganó 12/12 ventanas ya exploradas; el equipo reporta 0,50664 Kaggle y falta recibo. El leaderboard informado y los detalles están en [CONTINUIDAD.md](../../../CONTINUIDAD.md).
- `python -m train.medir --mlx --pesos models/cordillera_v11.npz` mide mapas y compara con NumPy. Para rendimiento, usa comparación pareada en el mismo equipo y registra el máximo error numérico.
- `python -m app.servidor --pesos models/cordillera_v11.npz --motor mlx` prueba el producto con V11. Windows usa NumPy; en Apple Silicon MLX solo acelera inferencia, no entrena estos candidatos. Los entrenadores V12–V14 detectan CUDA/ROCm, MPS o CPU; fija `CORDILLERA_TORCH_DEVICE=cpu` para reproducir una corrida histórica y registra el backend.
- Si cambia la arquitectura, documenta las métricas y decisiones en [REPORTE_PRODUCTO.md](../../../REPORTE_PRODUCTO.md); registra cada ejecución y el próximo paso en [CONTINUIDAD.md](../../../CONTINUIDAD.md). No declares una mejora sin los artefactos y las pruebas correspondientes.
