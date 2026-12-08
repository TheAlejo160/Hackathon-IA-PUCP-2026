# Encargo para el siguiente modelo · mejorar Cordillera V18 en Kaggle

Trabaja en [TheAlejo160/Hackathon-IA-PUCP-2026](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026). Antes de entrenar, lee [AGENTS.md](../AGENTS.md), [CONTINUIDAD.md](../CONTINUIDAD.md), la [guía del modelo](FLUJO_MODELO_Y_MEJORA.md) y las [métricas publicadas](../salidas/progreso_u4_geografica.json). Comprueba si ya hay un proceso MPS o CUDA activo y reutiliza sus resultados. Este traspaso recoge el estado comprobado hasta el commit `4f591d8` del 8 de diciembre de 2026.

## Modelo de referencia y entrega

El objetivo es mejorar el **0,50886** reportado para V18 y superar el **0,53397** informado para el líder. La diferencia es **0,02511**. V17 registró **0,50664**. Los puntajes públicos son los informados por el equipo. La validación local, el leaderboard público y el resultado privado son mediciones distintas.

V18 promedia tres semillas por rama U2, U3, U4 y U5. Mantiene V11, el experto de análogos M1 y la corrección de V17. Esta corrección combina Ridge espacial a las 00 UTC con RFF en las demás horas. El piloto vectorial y las demás variantes posteriores quedaron como experimentos. **El último CSV utilizable sigue siendo V18.**

| Artefacto | Ubicación |
| --- | --- |
| CSV congelado, 646 800 filas de datos | `salidas/candidato_v18_mps/submission_v18.csv` |
| SHA-256 del CSV | `df1a5d78978caa16280fa95bcefe8be99d1169af4e0bb160fd16e95723b1fc8b` |
| Ocho estados adicionales de U2–U5 y manifiesto de hashes | [Release público hasta V18](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/artefactos-2026-12-08) |
| CSV históricos y cachés disponibles para el equipo | [Release borrador para colaboradores](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/untagged-ad294c94bd4ed3f038c5) |
| Ajuste y exportación histórica | [Experimento V18](../train/experimento_v18_bagging.py) · [Exportación excepcional de V18](../train/exportar_v18_autorizado.py) |

El ajuste final de V18 usó las **2 935 horas** de entrenamiento oficial. Su exportador histórico registra una excepción de autorización para esa versión. Los experimentos nuevos deben cumplir los criterios de promoción vigentes.

## Qué se hizo y qué aprendimos

Reconstruí V17 y V18 con predicciones causales y la misma climatología por tramo. Corrí los cortes del **1 y 16 de mayo** y del **1, 16 y 23 de junio de 2024**, preservando las predicciones originales y registrando los hashes. V18 mejoró a V17 en **12/12 por signo** y **11/12** por encima de **+0,0005**. El delta medio fue **+0,00183578** y el mínimo **+0,00020156**. El RMSE de RH subió **0,661 %** en el control del 16 de mayo. Cinco tramos superaron el límite de regresión en RH seca o saturada. El corte del 23 de junio está contenido en el bloque del 16 de junio.

| Experimento sobre V18 | Resultado y decisión |
| --- | --- |
| Remuestreo geográfico de U4, tres semillas por cada corte de junio | La prueba sintética confirmó la inversión del gradiente norte–sur al redimensionar por índices. Tras corregirla, los cinco tramos ganaron por signo. El 1 de junio quedó en **+0,000473** y **+0,000462**, bajo el margen. La mezcla de la diferencia por **1,25** tampoco pasó. |
| Sustituir globalmente RH de V18 por RH de V17 | Perdió los dos tramos del 1 de junio y empeoró extremos de RH en otros. Se descartó la sustitución global. |
| Quitar la pérdida auxiliar escalar de rapidez de U5 | En MPS reentrené las dos semillas adicionales por corte de junio. Tres de cinco tramos mejoraron por signo y ninguno cruzó el margen. |
| Pérdida vectorial de viento en U5 | Reentrené las mismas cuatro semillas. Conservé el MSE principal y el peso auxiliar de **0,15**. El término auxiliar pasó a penalizar **1,5 × error paralelo² + 0,25 × error perpendicular²** solo en celdas con viento WRF ≥8 m/s durante el ajuste. Bajó el RMSE de rapidez del viento fuerte en los cinco tramos entre **0,00831 y 0,01646 m/s**. El *skill* cayó en los dos tramos del 1 de junio y ninguno alcanzó el margen. |
| Usar los cambios de viento U5 solo con GFS local ≥6 m/s | Reutilicé las predicciones anteriores. En el horario CSV del 16 de junio la condición cubrió **3 de 10 711** celdas-hora con viento WRF fuerte. El mayor cambio absoluto de *skill* fue menor de **0,00000029**. Se descartó la puerta. |

Los pilotos anteriores no produjeron otro CSV. Los cambios y resultados, incluidos los rechazos, están en `main`. La verificación posterior en NumPy puro reprodujo **646 800 filas y el SHA-256 del CSV congelado**. El visor admite `--modelo v18` y el cuaderno de V18 usa esa misma ruta y verifica el hash del archivo regenerado. El cuaderno histórico de V17 se conserva. [Cuaderno V18](../train/candidato_v18.ipynb) · [Paridad completa](../salidas/candidato_v18_mps/paridad_producto_v18.json)

El diagnóstico posterior de humedad y el piloto V22 de U5 ancha quedaron bajo el criterio de promoción. V23 combina U4 geográfica con U5 ancha. Ganó por signo los doce tramos de desarrollo y los tres de abril, pero no aprobó: 9/12 tramos pasaron el margen, el 23 de junio superó el límite de viento fuerte y el intervalo de abril en horario CSV incluyó cero. Su prueba de abril comparte V10 en ambos lados y aísla las dos ramas, mientras que los doce tramos de desarrollo comparan contra V18 completo. Lee los resultados terminados y comprueba el alcance de cada prueba antes de lanzar otro ajuste o exportar. [Continuidad de V22 y V23](../CONTINUIDAD.md#ciclo-posterior-a-v18--control-causal-y-viento)

## Qué probar a continuación

1. **Reproduce el control antes de cambiar pesos.** Usa los informes y cachés de V18. Para junio, `python -m train.diagnosticar_v18 --experimento salidas/experimentos_v19_base_v18_mps`. Para el resto, busca los informes del 1 y 16 de mayo y del 23 de junio en el índice de métricas. El código y los cachés históricos de V18 están ligados por SHA-256. Un cambio experimental debe usar otro destino.
2. **Prioriza la humedad en los regímenes que fallaron.** Diagnostica residuos de RH por hora UTC, cuartil de elevación, RH/temperatura y depresión del punto de rocío de GFS, y desacuerdo entre las ramas. Usa WRF para definir y medir los regímenes en el ajuste y en el diagnóstico. Para seleccionar el régimen durante la inferencia usa solo GFS, relieve y predicciones disponibles. Si aparece una señal consistente, prueba una sola corrección de RH regularizada sobre `WRF − V18`, ajustada con predicciones causales anteriores a cada corte. Mantén T/U/V y la base fija para atribuir el resultado. Si el primer corte carece de historia *out-of-fold* de V18 previa, genera esa historia con un corte anterior válido o declara el tramo sin evidencia para la corrección.
3. **Evalúa viento por separado.** El resultado vectorial fue mejor en rapidez extrema, pero insuficiente para el objetivo global. Cuantifica primero si los rasgos de relieve, dirección local y desacuerdo entre expertos identifican viento fuerte fuera de muestra. Conserva una comparación pareada por canal y por régimen. Evita volver a probar la puerta GFS ≥6 m/s o repetir las mismas pérdidas con otras semillas sin una hipótesis medible. El ensayo Qiskit anterior perdió frente al control clásico. Retómalo si un objetivo físico nuevo ya muestra señal en un control clásico causal. [Protocolo Qiskit](EXPERIMENTO_QISKIT.md)
4. **Verifica el resultado antes de gastar un envío.** Registra los doce tramos, el mínimo de *skill* y qué canales o extremos retroceden. Congela pesos y parámetros antes del bloque independiente. El historial actual no certifica un bloque oficial intacto. Si no puedes acreditar uno, documenta el resultado como desarrollo y conserva V18 como candidato. No prometas una puntuación de Kaggle a partir del backtest.

## Reglas de ejecución y promoción

- Usa solo `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` oficiales. Ajusta pesos, estadísticas, rasgos aprendidos y correctores con WRF anterior a cada corte. `test.npz` se reserva para inferencia del envío. No uses el leaderboard, datos del producto ni predicciones externas para ajustar el candidato.
- Conserva las ventanas `t−2,t−1,t`, entrada GFS `(3,17,13,4)` y salida WRF `(70,35,4)`. GFS empieza por el norte y WRF por el sur. Mantén las columnas **RH, T, U, V** en **%, K, m/s, m/s**, con timestamps UTC. El CSV evalúa cada tres horas, con encabezado `id,RH,T,U,V`, IDs únicos en orden oficial y valores finitos.
- Usa `1 − media(RMSE_modelo / RMSE_climatología)` sobre los cuatro canales. Para los pilotos ya registrados, el margen por tramo es **>+0,0005** y el límite de regresión relativa de RMSE es **0,5 %**. Reporta también sesgo, RH <30 %, RH ≥90 % y rapidez WRF ≥8 m/s. En un candidato nuevo predeclara el protocolo, conserva los doce tramos y exige un bloque oficial temporal independiente para promoverlo. Incluye intervalo pareado por días. Los tramos solapados se reportan explícitamente.
- Registra revisión de Git, hashes, backend, semillas, horas de ajuste y evaluación, hiperparámetros, métricas y tiempos. Publica en `main` el código y los resultados agregados. Mantén fuera del historial público los CSV, datos y cachés. Si se aprueba un nuevo candidato, verifica filas, orden, rangos, hashes y paridad con el visor y el notebook. Deja al propietario la selección y el envío a Kaggle.

**Entrega esperada del siguiente modelo.** Una hipótesis comprobable, el control V18 reproducido, comandos ejecutados, métricas pareadas y una decisión fundada. Si aprueba, entrega la ruta del CSV y los hashes. Si se rechaza, registra en qué tramo y variable perdió y preserva el CSV de V18.
