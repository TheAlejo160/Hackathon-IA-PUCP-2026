# Arquitectura de Cordillera

El modelo aprende a estimar campos WRF a 3 km a partir de GFS de unos 27 km. Los envíos finales V30 y V31 usan la mezcla V27g2. El visor y el CSV de V32 comparten la mezcla V26h y su corrección de sesgo. Las tres versiones conservan la base V14, la corrección V17 y el promedio de semillas de V18. [Resultados y comandos](../CONTINUIDAD.md)

## Entrada, grillas y unidades

Para pronosticar la hora `t`, tomamos los campos GFS de `t-2`, `t-1` y `t`. Una ventana tiene forma `(3, 17, 13, 4)` y el mapa de salida por hora tiene forma `(70, 35, 4)`. Los cuatro canales, en ese orden, son RH (humedad relativa, %), T (temperatura, K), U (viento este-oeste, m/s) y V (viento norte-sur, m/s). Los tiempos de entrada, los cortes y los grupos del modelo usan UTC. El visor presenta las horas en horario de Lima.

La fila 0 de GFS está al norte y la fila 0 de WRF, al sur. La columna 0 está al oeste en ambas grillas. `Grilla` usa las coordenadas oficiales para interpolar de GFS a WRF y obtiene de `static.npz` el relieve y la posición de cada celda. Con esos datos construye rasgos como las pendientes y la hora del día, junto con la normalización y la climatología del modelo. [Ventanas y grilla](../app/modelo.py)

Cuando falta una hora anterior, `ventanas()` usa GFS de la hora actual en su lugar. Esto ocurre al comienzo de `test.npz`, en `2024070200`, y no se ha medido su efecto sobre el puntaje de Kaggle. [Límites de entrada y exportación](FLUJO_MODELO_Y_MEJORA.md#entrada-grillas-y-csv)

## V14, V17 y V18

V14 combina una base regional y espacial (V11) con las diferencias que aportan U2, U3, U4, U5 y M1. La combinación usa pesos por canal. Cada rama estima los cuatro campos sobre la grilla WRF.

| Rama | Qué aporta | Implementación |
| --- | --- | --- |
| U2 | U-Net que estima el mapa directamente en la grilla fina. | [Experimento V13](../train/experimento_v13.py) |
| U3 | U-Net que usa como referencia la anomalía de GFS respecto de su climatología. | [Experimento V12](../train/experimento_v12.py) |
| U4 | U-Net anclada a GFS con un mapa aprendido por celda y términos de ajuste para humedad y viento. | [Experimento V13](../train/experimento_v13.py) |
| U5 | U-Net geográfica multiescala con una reconstrucción física de los campos. | [Experimento V14](../train/experimento_v14.py) |
| M1 | Recuperación de análogos meteorológicos a partir de rasgos y pesos locales. | [Entrenamiento y exportación V14](../train/entrenar_v14.py) |

V17 corrige esa combinación según la hora UTC. A las 00:00 (H0), mezcla la salida de una regresión Ridge espacial con U5. Para las demás horas, estima un residuo con una regresión sobre características aleatorias de Fourier (RFF) y suma una parte acotada del resultado a la base. El RFF se ajustó con residuos `WRF − V10` y se aplica sobre V14. Esa transferencia se evaluó en ventanas de desarrollo ya exploradas. [Experimento V17](../train/experimento_v17.py) · [Alcance de la validación](FLUJO_MODELO_Y_MEJORA.md#v17-corrección-actual-y-límite-conocido)

V18 conserva la combinación de V14 y la corrección de V17. Promedia las predicciones de tres semillas para cada rama U2, U3, U4 y U5, y mantiene M1. La U5 que entra a la corrección de H0 es la que corresponde a la mezcla de cada candidato. [Ensamble V18](../train/experimento_v18_bagging.py) · [Inferencia NumPy](../app/modelo_v17.py)

## Miembros y mezcla por hora UTC

- **U4 geográfica** remuestrea por coordenadas para respetar la diferencia de orientación entre GFS y WRF. **U5 ancha** aumenta la capacidad de U5 a 48/64 canales. Sus estados finales se reutilizan desde V25. [Experimento V23](../train/experimento_v23.py) · [Exportación de V25](../train/exportar_v25_autorizado.py)
- **U5 vectorial** sustituye el término escalar de rapidez por una pérdida vectorial de viento. Para los ensayos se guardan sus predicciones por bloque y semilla. La exportación en Kaggle usa mapas precalculados para las horas de prueba. [Entrenamiento de U5 vectorial](../train/entrenar_u5_vectorial.py) · [Registro de miembros](../train/miembros.py)

El combinador ajusta coeficientes por canal y por grupo horario UTC. Para un grupo y un canal, cada rama de V18 conserva su predicción como referencia y suma una fracción de la diferencia de cada miembro de esa rama. Los coeficientes se eligen en una rejilla de pesos no negativos cuya suma por rama se limita a 1 en las versiones finales. Para evaluar un bloque, se ajustan los coeficientes con los bloques anteriores sin solape. La mezcla de U4 y U5 se aplica dentro del predictor, antes de la corrección V17. [Combinador rodante](../train/apilar.py) · [Bloques y ventanas anteriores](../train/experimento_v26_apilado.py)

V27g2 usa U4 geográfica, U5 ancha y U5 vectorial con dos grupos UTC de 12 horas. V26h usa U4 geográfica y U5 ancha con cuatro grupos UTC de 6 horas. Esta última mezcla es la que ejecuta el visor, ya que U5 vectorial se exportó con mapas de prueba precalculados. [Comparación de los candidatos](../CONTINUIDAD.md#ciclo-posterior-a-v18--control-causal-y-viento)

## Corrección de sesgo por celda

Para cada celda y canal, calculamos la media de `predicción − WRF` de la propia mezcla, usando mapas generados sin ver el WRF de su periodo. Suavizamos ese mapa con un filtro gaussiano por canal. Luego restamos del pronóstico el mapa suavizado multiplicado por λ. σ indica el ancho del filtro en celdas y λ qué fracción del sesgo se resta. Los valores siguen el orden RH, T, U, V. [Corrección, exportación y verificación](../train/sesgo_suave.py)

| Candidato | Base y fuente de residuos | σ (celdas) | λ |
| --- | --- | --- | --- |
| V30 | V27g2 | (2, 2, 2, 2) | (0 / 0,25 / 0,25 / 0,25) |
| V31 | V27g2 | (2, 2, 6, 3) | (0 / 0,25 / 0,35 / 0,35) |
| V32 | V26h | (2, 2, 2, 2) | (0 / 0,25 / 0,25 / 0,25) |

En desarrollo, el mapa de sesgo de cada bloque se calcula con residuos de bloques anteriores sin solape. Para exportar, se usa el promedio de los residuos causales de los siete bloques. El peso de RH es cero en las tres versiones. V30 y V31 aplican la resta al CSV de V27g2 por ID de celda. V32 la aplica en la inferencia del modelo antes de exportar. El cuaderno comprueba las 646 800 filas, los IDs en el orden de `sample_submission.csv`, los valores finitos, el rango de RH y el SHA-256. [Cuaderno final](../train/submission_notebook.ipynb)

## Validación causal

El corte principal se fija en el **16 de junio de 2024 a las 00:00 UTC**. Para cada corte local se ajustan los pesos, la normalización y la climatología con fechas anteriores y se pronostica el periodo posterior. En el apilado rodante, el ajuste de mezcla y de sesgo usa predicciones causales de los bloques previos sin solape. Por ejemplo, al evaluar el bloque del 23 de junio, se excluye el del 16 de junio por compartir fechas.

Comparamos con el mismo modelo de referencia en las horas del CSV y en todas las horas. Registramos el *skill* frente a la climatología, el RMSE y el sesgo por canal, junto con los errores en RH seca (<30 %), RH saturada (≥90 %) y viento fuerte (rapidez WRF ≥8 m/s). El criterio de promoción exige superar un margen predefinido en cada tramo de desarrollo y respetar los límites de regresión. La confirmación usa un periodo reservado con una comparación pareada y un intervalo cuyo límite inferior debe ser positivo. Las pruebas de sesgo de V30 y V31 se reportan como desarrollo, con el criterio local de promoción sin aprobar. [Protocolo](FLUJO_MODELO_Y_MEJORA.md#cómo-medir-una-mejora) · [Registro de decisiones](../CONTINUIDAD.md#ciclo-posterior-a-v18--control-causal-y-viento)

## Inferencia del visor

Con `python -m app.servidor --modelo v32`, el servidor lee los coeficientes en `verificacion_v26h.json` y construye V26h con `ModeloV17.desde_v26`. Luego carga `sesgo_v32.npz`, multiplica el mapa por λ y lo guarda como `sesgo` de forma `(70, 35, 4)`. `ModeloV17.predecir` calcula el pronóstico y le resta ese mapa. El exportador de V32 llama al mismo método. El equipo registró una diferencia máxima de 0,0005 entre visor y CSV para `2024070200`, considerando el redondeo a tres decimales. [Servidor](../app/servidor.py) · [Inferencia](../app/modelo_v17.py) · [Paridad registrada](../CONTINUIDAD.md#ciclo-posterior-a-v18--control-causal-y-viento)

El servidor consulta el GFS actual de Open-Meteo y guarda los mapas en memoria y disco. El navegador actualiza el mapa y la tabla cuando cambia el pronóstico. Las preguntas en español se interpretan por separado y se responden con operaciones sobre los mapas, como calcular la rapidez a partir de U y V. El reporte del producto registra **3,4 s de inferencia para 24 horas** y **1,0 s de carga de pesos** con NumPy en CPU en un Apple M4 Pro, en la medición documentada junto a V26h. [Descarga GFS](../app/gfs_forecast.py) · [Consultas](../app/consultas.py) · [Medición del producto](../REPORTE_PRODUCTO.md#1-qué-modelo-o-arquitectura-usaron)
