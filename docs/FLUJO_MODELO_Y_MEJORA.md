# Flujo del modelo y reglas para mejorarlo

Este documento describe lo que Cordillera hace hoy y fija un punto de partida para evaluar cambios. Se actualiza cuando un experimento, una reproducción o una prueba del producto aporta evidencia nueva. Para cifras, comandos, hashes y estado de procesos, consulta [CONTINUIDAD.md](../CONTINUIDAD.md); para reglas obligatorias de trabajo, consulta [AGENTS.md](../AGENTS.md).

## Qué existe realmente

El predictor meteorológico es supervisado: aprende de GFS y de los campos WRF oficiales. No usa un LLM para razonar sobre el tiempo, ni aprende con recompensas de aprendizaje por refuerzo.

1. `app.modelo.ventanas` construye la ventana GFS `t-2, t-1, t`. `Grilla` interpola las entradas desde la malla GFS de `17 × 13` a las celdas WRF de `70 × 35` y agrega relieve, pendientes, posición, ciclo horario y climatología.
2. V11 es una base híbrida de predicción regional y espacial. V14 la combina con las diferencias de U2, U3, U4, U5 y M1. U5 es una rama espacial geográfica; M1 recupera análogos históricos mediante rasgos y pesos guardados en el checkpoint.
3. La recuperación llamada “vectorial” es una búsqueda numérica local sobre arreglos del modelo. No es un servicio de base de datos, RAG, FAISS ni una colección de vectores que el visor consulte remotamente. Las carpetas `salidas/experimentos_*/cache` guardan predicciones por rama y corte para reproducir experimentos; no son la caché operativa del pronóstico en vivo.
4. `HistorialEnlazado` conserva registros cronológicos en ciertos experimentos causales. `ArbolBinarioExpertos` es un selector pequeño con una condición y dos hojas que eligen experto y peso. No son un motor general de razonamiento y V17 no usa directamente esas estructuras en su corrector nuevo.
5. `app.consultas.py` interpreta preguntas del visor y calcula operaciones sobre los mapas ya pronosticados. No cambia la predicción meteorológica.

## V17: corrección actual y límite conocido

V17 mantiene V14 como base. Para las 00 UTC ajusta una regresión Ridge espacial con datos anteriores al corte y mezcla esa predicción con U5. Para las demás horas, el RFF se entrena con residuos `WRF − V10` y su salida se suma a V14. Por tanto, el corrector aprende contra una base y se aplica a otra. Puede funcionar si los errores de ambas bases son suficientemente parecidos, pero esa semejanza no debe suponerse.

La siguiente prueba de residuos debe partir de mapas causales *out-of-fold* de V14 y ajustar `WRF − V14`. Cada mapa usado para entrenar el corrector debe proceder de un V14 que no vio el WRF de ese periodo. El V14 al que se aplica la corrección debe usar los mismos pesos, preprocesamiento y definición de entrada que generaron esos mapas. Si se conserva el diseño V10→V14, debe justificarse con una comparación causal independiente y reportarse como una decisión deliberada.

V17 ganó 12/12 tramos locales frente a V14 MPS, pero esas ventanas ya intervinieron en la exploración de la corrección y una ventana adicional se solapa con otras fechas. Es un resultado de desarrollo, no una prueba ciega ni una predicción del puntaje Kaggle. El equipo reporta 0,50664 en Kaggle; hasta guardar el recibo, se registra como puntaje informado, no verificado. El visor continúa con V11: la exportación de V17 no integra automáticamente su corrección en la aplicación.

El diagnóstico resumido de los 12 registros mostró RMSE medio por canal de RH **8,57916 → 8,54504**, T **0,81193 → 0,80492**, U **1,53206 → 1,52653** y V **1,40132 → 1,39834** (V14 MPS → V17). Por régimen, RH seca (<30 %) retrocedió alrededor de **0,112 pp** y RH ≥90 % mejoró alrededor de **0,101 pp**. Cuando la rapidez WRF fue ≥8 m/s, el RMSE de rapidez subió de **3,89406 a 3,91218 m/s** y aumentó el sesgo negativo. Son cifras de desarrollo con ventanas exploradas; hay que regenerarlas desde los artefactos y comprobarlas en datos reservados antes de decidir una corrección.

## Entrada, grillas y CSV

El archivo de entrenamiento termina en `2024063023`; `test.npz` empieza en `2024070200`. Hay 25 horas entre ambos archivos. `ventanas()` busca los tiempos anteriores dentro del arreglo que recibe y, si no los encuentra, sustituye la hora faltante por la hora actual. Por eso el primer tiempo del test no tiene sus dos entradas GFS previas. El primer timestamp del `sample_submission.csv` es `2024070200`, con 2 450 celdas; esa es una sola de las 264 horas solicitadas y representa 2 450 de las 646 800 filas.

Este caso se debe tratar como un riesgo de construcción de entrada, no como explicación demostrada de la diferencia de Kaggle. No se ha medido el efecto sobre el puntaje. Antes de cambiar la política, confirma si existe una fuente oficial autorizada para las horas faltantes. Si no existe, deja el fallback explícito, cuantifica qué predicciones afecta y añade una prueba que detecte el límite. No rellenes historia con etiquetas WRF ni con datos externos no permitidos.

El exportador toma los tiempos y píxeles desde los IDs de `sample_submission.csv`, conserva su orden y redondea las variables a tres decimales. La verificación registrada para V17 comprobó 646 800 filas, encabezado, IDs exactos, valores finitos y RH dentro de rango. No hay evidencia de un error general de orden o formato. Mantén esa verificación y los SHA-256 del CSV y de los checkpoints en cada nuevo candidato.

## Cómo medir una mejora

- Usa la métrica oficial normalizada contra la climatología. Un *skill score* mayor es mejor, pero no equivale a RMSE ni permite convertir directamente la validación local en puntaje de Kaggle. El leaderboard público y el privado usan partes distintas de la prueba; registra por separado la métrica local, el puntaje público y el privado.
- Conserva el corte principal del 16 de junio y los cortes adicionales definidos por el equipo. Congela pesos y reglas antes de evaluar cada periodo. No llames “ciego” a un corte que se usó para escoger características, pesos, umbrales o mezclas; documenta también la superposición entre ventanas.
- Para seleccionar una corrección, usa validación temporal *out-of-fold*: cada predicción de entrenamiento debe generarse sin observar el WRF de su periodo. Reserva además un periodo que no participe en la selección. Un resultado 12/12 en ventanas reutilizadas sirve para describir desarrollo, no para afirmar generalización.
- Informa *skill* y RMSE separados para RH, T, U y V, además del sesgo y los extremos: RH menor de 30 %, RH de 90 % o más y rapidez WRF de al menos 8 m/s. Muestra cada tramo, las horas oficiales del CSV y todas las horas por separado. Una mejora media no debe ocultar deterioros en un régimen.
- Compara contra el mismo checkpoint base, con el mismo dispositivo cuando corresponda, preprocesamiento, datos y ventanas. Registra hashes. No mezcles un resultado V14 CUDA con una referencia V14 MPS sin indicarlo.
- Mantén una única especificación de inferencia para backtest, CSV y producto, o demuestra la paridad entre ellas. Antes de integrar un candidato al visor, verifica que este cargue la misma base, corrección y preprocesamiento usados para producir el envío.

## Técnicas candidatas, no componentes actuales

Las bases v1.3 permiten usar modelos públicos de IA, mientras que la regla 7d limita el entrenamiento y el CSV de Kaggle a los datos oficiales. El producto puede añadir otras herramientas y fuentes alrededor del predictor, pero el downscaling de Kaggle debe seguir siendo su núcleo. La [auditoría](AUDITORIA_HACKATHON.md) resume las bases y la [guía](GUIA_EQUIPO.md) el protocolo; conserva los originales en `docs/materiales-oficiales/`, excluidos de Git.

- **ML/DL meteorológico:** supervisión con WRF es la referencia. U-Net, CNN, atención y modelos temporales/Transformer pueden ensayarse mediante ablaciones causales. El tamaño del modelo no es un objetivo: justificar cada capacidad nueva con mejora fuera de muestra, consumo de memoria/tiempo y paridad de inferencia.
- **Pesos públicos y fine-tuning:** las reglas permiten modelos públicos, pero no otros datasets para Kaggle. Registra nombre y versión, licencia, procedencia, hash, capas congeladas/ajustadas, datos oficiales usados, costos y reproducibilidad. Evalúa primero congelar un encoder pequeño y luego fine-tuning acotado; no asumas que pesos generales contienen información útil para downscaling andino.
- **NLP/Transformer local:** puede probarse como mejora del clasificador de consultas en español. Debe traducir la pregunta a una estructura tipada (campo, operación, periodo, celda); el parser y el servidor comprueban unidades, rangos, horas de Lima y funciones permitidas. Conserva el clasificador actual como baseline y mide exactitud por intención, errores críticos, latencia y memoria. No permitas que el componente conversacional invente valores meteorológicos.
- **RL y feedback:** el predictor de campos continuos tiene objetivos observados WRF, por lo que primero se corrigen errores con aprendizaje supervisado causal. RL solo se considera si se define una política secuencial, una recompensa válida y datos de entrenamiento permitidos. Nunca se premia al modelo con el leaderboard o con etiquetas del test. Los aciertos y errores se guardan por corte, canal y régimen; una regla se transfiere a otra fecha solo después de comprobarlo con datos excluidos.
- **Vectores y estructuras:** la recuperación actual usa arreglos locales, no un servicio vectorial externo. Compara recuperación exacta con una aproximada solo si el perfil muestra que el costo actual es relevante; mide desviación de vecinos y efecto en score. La lista enlazada y el árbol de un nivel son auxiliares experimentales. Compara estructuras alternativas antes de ampliar; aplica POO donde encapsule contrato/estado y funciones puras para cálculos repetibles.
- **Computación cuántica:** Qiskit no está integrado ni ha demostrado una mejora en Cordillera. Si se evalúa, genera en la misma ejecución las predicciones pareadas de una QNN híbrida y un control MLP clásico con los mismos residuos causales *out-of-fold*, rasgos, fechas e IDs. Informa el delta por fold y el rango observado, además de Ridge, RFF y V14 como referencias; no confundas ese rango local con el score de Kaggle. Empieza en simulador y no conectes el envío ni el visor a un backend remoto sin gates aprobados. El diseño y sus límites están en [Experimento Qiskit](EXPERIMENTO_QISKIT.md).

La regla para promover Qiskit es la misma que para cualquier candidato: debe superar cada fold de desarrollo por más de `epsilon`, respetar los guardrails y obtener un límite inferior del intervalo pareado mayor que cero en un holdout independiente de un solo uso. Solo después de validar la ejecución local y la integración pasa a ser la rama preferida junto con las ramas existentes. Cada resultado, también negativo o empatado, se resume en `CONTINUIDAD.md` y se publica mediante commit directo a `main`; los datos y artefactos generados permanecen fuera de Git. [Ejecutor pareado](../train/experimento_qiskit.py) · [Diseño y comandos](EXPERIMENTO_QISKIT.md).

## Feedback y puertas automáticas

El protocolo de aprendizaje debe capturar éxitos y fallos en un informe por ejecución: versión Git, hashes, semilla, dispositivo, base, parámetros, cortes, métricas por tramo/canal/régimen, tiempos, memoria y gate. La automatización de esta bitácora aún no está implementada; hasta entonces se registra manualmente en `CONTINUIDAD.md` y en artefactos reproducibles de `salidas/`.

Define `epsilon` con la variabilidad observada al repetir el baseline y fija guardrails antes de evaluar. En desarrollo, una ventana con `delta < -epsilon` o una regresión que cruza guardrail rechaza la promoción. Si `abs(delta) ≤ epsilon`, se declara empate, se conserva la referencia y solo se reevalúa una hipótesis nueva con datos de desarrollo. Para pasar, todas las ventanas predeclaradas deben superar `epsilon`; después el candidato debe obtener un intervalo pareado por días con límite inferior mayor que cero en un holdout que no haya participado en la selección. Un holdout fallido o empatado no se reutiliza para ajustar hiperparámetros: la siguiente prueba requiere otro periodo no usado.

| Puerta | Requisito |
| --- | --- |
| Datos | Cuatro archivos oficiales con procedencia, formas, canales, UTC, continuidad temporal y huecos documentados. |
| Causalidad | Ningún WRF del bloque evaluado interviene en pesos, normalización, selección, corrección o hiperparámetros del predictor que lo genera. |
| Desarrollo | Reproducción del baseline; mejora por encima de `epsilon` en ventanas fijadas; sin violar guardrails por variable/régimen. |
| Holdout | Una evaluación sellada, pareada por periodo, con incertidumbre temporal e intervalo inferior mayor que cero. No se usa para otra ronda de ajuste. |
| Artefactos | CSV, checkpoint y corrección reproducibles con hashes; IDs/forma/unidades/rangos validados; modelo del producto ligado al candidato. |
| Producto | Inferencia con GFS actual, mismas transformaciones, paridad numérica, pruebas funcionales y presupuesto de latencia/memoria documentado. |

Si un gate falla, conserva el baseline y genera un informe de diagnóstico; no repitas el mismo experimento sin una hipótesis concreta. “Volver a entrenar hasta pasar” aplica solo al conjunto de desarrollo. El holdout no debe convertirse en una señal de feedback iterativa.

## Orden de trabajo recomendado

1. Añadir una prueba automatizada para el inicio de `test.npz` y resolver o documentar explícitamente las horas GFS ausentes.
2. Generar predicciones causales *out-of-fold* de V14 para los bloques disponibles y comprobar su procedencia y hashes.
3. Entrenar el corrector `WRF − V14`, sin reutilizar como etiquetas los periodos evaluados. Compararlo con V14 y con el corrector actual V17.
4. Medir canales y regímenes, y seleccionar hiperparámetros solo en periodos de desarrollo predefinidos.
5. Evaluar una vez en un periodo reservado. Si hay mejoras, exportar el CSV, validar IDs, forma, unidades, límites y hashes; después probar paridad con el visor.
6. Solo después, ensayar por separado pesos públicos pequeños, un Transformer de NLP para el visor o una política RL con recompensa válida. La hipótesis y los gates siguen siendo los mismos; estas técnicas no sustituyen el entrenamiento oficial ni justifican añadir complejidad por sí solas.
7. Actualizar [CONTINUIDAD.md](../CONTINUIDAD.md) con comandos, resultados, límites y próximo paso; actualizar este documento si cambió el conocimiento del sistema; resumir en [REPORTE_PRODUCTO.md](../REPORTE_PRODUCTO.md) solo resultados que puedan sostenerse con esa evidencia.

## Fuentes de implementación

- Ventanas, proyección, variables y exportación: `app/modelo.py`, `train/entrenar.py`.
- Ensamble V14: `train/experimento_v14.py`, `train/entrenar_v14.py`.
- Corrección, evaluación y exportación V17: `train/experimento_v17.py`.
- Historial y árbol: `train/estructuras_aprendizaje.py`, `train/experimento_v15.py`, `train/entrenar_v15.py`.
- Consultas del visor: `app/consultas.py`.
