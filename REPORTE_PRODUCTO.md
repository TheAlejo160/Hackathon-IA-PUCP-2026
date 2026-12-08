# Reporte del producto · Cordillera

- **Producto** · aplicación local, ver [README](README.md).
- **Equipo** · Machine Unlearning. Líder: Rodrigo Apcho (@TheAlejo160). Integrantes: Joaquin Cárdenas, Juan Bernedo y Leonardo Becerra.
- **Video pitch** · pendiente.

El equipo reporta **0,50886** en Kaggle con V18 MPS y **0,50664** con V17. V18 promedia tres semillas para cada rama U2, U3, U4 y U5, conserva M1 y aplica la corrección V17. Su evaluación local inicial cubrió un corte y quedó por debajo del umbral en el tramo de control. El visor puede reproducir V17 con `--modelo v17`. Para entregar el producto con V18 falta comprobar que el visor y el cuaderno producen sus mismas predicciones. [Resultados y artefactos de V18](CONTINUIDAD.md#v18-mps--8-de-diciembre)

La comprobación posterior aplicó la corrección V17 a ambos modelos. V18 ganó frente a V17 en los doce tramos de desarrollo de cinco cortes, con once por encima del margen. Superó el límite de regresión de humedad en el control del 16 de mayo y quedó bajo el margen de mejora en el control del 16 de junio. El remuestreo geográfico de U4 ganó en cinco tramos de junio y dos quedaron bajo el margen. Una mezcla con factor 1,25 también falló. V18 sigue como referencia para el envío informado. [Diagnóstico por tramo, canal y régimen](salidas/progreso_u4_geografica.json)

## 1. ¿Qué modelo o arquitectura usaron?

Un MLP residual predice cuatro anomalías sobre la climatología horaria del tramo de entrenamiento. Por cada celda WRF recibe 47 atributos construidos con la ventana GFS de tres horas, sus vecinos espaciales, el contexto del dominio, el relieve, las pendientes, la ubicación y la hora. La red usa dos capas ocultas de 96 unidades y pérdida MSE sobre las anomalías normalizadas.

El entrenamiento usa PyTorch en CPU para ajustar los pesos a partir de GFS y WRF. El visor carga los pesos exportados y calcula sus predicciones con NumPy o MLX.

| Indicador | Resultado |
| --- | --- |
| Parámetros entrenables | 14 308 |
| Pesos y estadísticas para inferencia | 920 524 bytes |
| Corte temporal | Validación desde 2024-06-16 00:00 UTC |
| Skill score local frente a la climatología | 0,2890 |
| RMSE por canal | RH 10,2872 % · T 1,0756 K · U 1,8540 m/s · V 1,7311 m/s |
| Score público del MLP | 0,37420 |
| Mejor puntaje público confirmado hasta v4 (dato histórico) | 0,45394 |
| Score privado de Kaggle | Se conoce al cierre |

El perfil espacial elevó el *skill score* local de 0,1955 a 0,2890. La sesión de la CNN oficial registró 0,3377 en ese corte. Cordillera es el candidato compacto y portátil, con latencia y equivalencia de motores comprobables mediante `python -m train.medir --mlx`.

En un Mac con M4 Pro, para 24 mapas de 70 × 35 celdas, NumPy tardó 25,0 ms en el primer pase y 16,3 ms de mediana en los siguientes. MLX tardó 125,9 ms en el primer pase y 11,2 ms de mediana después. La diferencia máxima entre predicciones fue 0,0000305 en las unidades originales. La primera consulta HTTP local con descarga de GFS tardó 2,08 s. Doce consultas repetidas a la API local dieron una mediana de 1,10 ms.

## 2. ¿Para quién es y qué problema le resuelve?

Para agricultores y técnicos que supervisan parcelas en el Callejón de Huaylas. Una parcela puede quedar en una celda con condiciones distintas a las de otros puntos del valle. El usuario puede comparar la mínima prevista y su hora para priorizar las parcelas que conviene revisar.

## 3. ¿Cuál es la propuesta de valor del producto?

Elige una celda en el mapa o indica sus coordenadas. Puedes comparar mínimos, máximos, promedios y valores horarios de temperatura, humedad relativa y viento. Las consultas de helada señalan si alguna hora prevista baja de 0 °C. Para una pregunta como «¿superará el viento los 20 km/h?», el visor informa cuántas horas rebasan el umbral y la primera de ellas.

## 4. ¿Por qué tu producto es diferente a algo usual?

La consulta trabaja sobre la grilla de 3 km y mantiene visible la celda elegida. Combina el mapa con una decisión concreta sobre qué punto revisar y cuándo. El visor abre en navegador y requiere un solo servidor, que puede ser el equipo del usuario.

## 5. ¿Cómo usa el producto la salida de tu modelo?

Open-Meteo entrega el GFS actual. El servidor construye las mismas ventanas que el notebook y carga `models/cordillera.npz`. La salida horaria contiene los cuatro campos en la grilla fina. La velocidad a 10 m se obtiene de la magnitud de U y V. El mapa y la tabla usan las mismas horas que la respuesta.

El visor interpreta términos en español con un clasificador lineal entrenado sobre secuencias de 2 a 4 caracteres. Sus pesos ocupan 84 725 bytes y se ajustan con `python -m train.entrenar_consultas`. Usa ejemplos escritos para el producto, según la regla 7d. El modelo meteorológico se entrena con los datos oficiales y genera el envío y el pronóstico del visor.

El servidor conserva las horas vigentes en memoria y disco. Al caducar el ciclo, una descarga en segundo plano calcula y publica el pronóstico completo. El navegador visible consulta los cambios y actualiza el resultado conservando la celda, la consulta y cualquier borrador.

### Verificación del 30 de noviembre de 2026

- Seis pruebas automatizadas pasaron. Cubren 22 preguntas de interpretación y rechazo, reducciones con viento variable, hora de Lima, continuidad entre preguntas y cuatro solicitudes durante una única descarga.
- En 30 consultas HTTP locales con el pronóstico guardado, la mediana fue **1,05 ms**, incluida la lectura del JSON. La espera de Open-Meteo se mide por separado.
- Con 24 mapas de 70 × 35, las medianas fueron **16,68 ms en NumPy** y **11,30 ms en MLX**. La diferencia absoluta máxima fue **0,0000305**. Los SHA-256 del checkpoint de Kaggle y del CSV coinciden con los registrados en el notebook.
- Chrome mostró correctamente los resultados en escritorio y en tamaños de iPad y móvil. Se comprobó que una respuesta antigua no sustituye la consulta más reciente y que el refresco conserva una pregunta sin enviar.

## 6. Limitaciones y próximos pasos

El modelo aproxima la simulación WRF. Un punto corresponde a una celda de 3 km y puede diferir de la temperatura medida en una parcela. El umbral de 0 °C es orientativo y la velocidad del viento a 10 m corresponde al campo previsto, sin estimación de ráfagas. La prueba de calidad local es temporal. El MLP registró 0,37420 público. La captura confirma 0,42730 para v2, 0,44985 para v3 y 0,45394 para v4. El privado se conoce al cierre. Falta contrastar las alertas con observaciones de campo.

El visor admite varias operaciones en una variable y consultas compuestas que indican una operación por variable. Cada mapa muestra una variable y una operación. La descarga cubre hasta 48 horas y permite consultar el día siguiente completo en Lima. Las respuestas indican el intervalo realmente disponible. Las combinaciones de umbrales entre variables, las ráfagas y la lluvia quedan fuera del alcance actual.

El iPad se conecta al servidor por navegador. Para inferencia en un iPad compatible con Apple Silicon como aplicación nativa, habría que portar el preprocesamiento y probar una versión Swift con los mismos pesos. Windows usa el motor NumPy del servidor. [MLX Swift](https://github.com/ml-explore/mlx-swift) · [Plataformas de MLX Python](https://ml-explore.github.io/mlx/build/html/install.html)

## Exploración del mapa

En el visor actualizado se puede mover el marcador con el dedo, el mouse o las flechas. Mientras se mueve, el mapa muestra el valor de la celda sin enviar consultas. Al confirmar la posición se actualizan la respuesta y la serie horaria. Los controles de variable y vista permiten consultar otra capa, incluido el mapa de una hora concreta. «¿En qué zona habrá menos viento?» selecciona el mínimo en la grilla completa.

Las pruebas en Chrome cubrieron escritorio, iPad emulado y móvil. Se verificó que el movimiento no genera solicitudes por cada celda, que el mapa horario coincide con una sola hora y que el mínimo regional y el marcador señalan la misma celda.


## Candidato v2

Cordillera v2 aprende anomalías WRF a partir de tres horas de GFS. Proyecta el estado meteorológico en 256 componentes principales y aplica 1 536 pares de senos y cosenos con frecuencias aleatorias fijas. Una regresión regularizada estima las amplitudes de 128 modos espaciales WRF. Se ponderan más las horas del entrenamiento desde el 16 de abril y la zona central de GFS. Los pesos y las estadísticas se ajustaron con horas anteriores al 16 de junio. El archivo de pesos contiene parámetros y estadísticas agregadas.

| Ventana de junio de 2024 | MLP enviado | Cordillera v2 |
| --- | ---: | ---: |
| Ajuste, 16–22 | 0,25265 | 0,32862 |
| Control, 23–30 | 0,30560 | 0,37076 |
| Total, 336 horas disponibles | 0,28897 | **0,35719** |

| Variable | RMSE MLP | RMSE v2 |
| --- | ---: | ---: |
| RH (%) | 10,28961 | 8,78762 |
| T (K) | 1,07587 | 0,96963 |
| U (m/s) | 1,85466 | 1,67364 |
| V (m/s) | 1,73170 | 1,62945 |

Se ensayaron una CNN sobre la grilla gruesa con un decodificador por celda (0,3180), una regresión con núcleo gaussiano (0,3626) y la aproximación de Fourier empaquetada (0,3572). La aproximación elegida permite inferencia con NumPy y MLX usando solo parámetros y estadísticas agregadas. Su archivo ocupa 11 085 479 bytes. En el Mac, la mediana para 24 mapas fue **0,78 ms con NumPy** y **1,34 ms con MLX**, con diferencia absoluta máxima de **0,0000801**.

El [notebook de v2](train/candidato_v2.ipynb) reproduce el CSV y sus pesos. El MLP de la rama principal conserva el resultado público **0,37420**. V2 queda pendiente de evaluación en Kaggle. El ranking público se calcula con aproximadamente el 30 % de la prueba y el resultado final con el 70 % restante.

La decisión de priorización ordena las celdas con horas estimadas bajo 0 °C por el primer cruce y, en caso de empate, la mínima. El usuario puede ir a una celda de la lista y revisar su serie. La elevación del archivo oficial sirve de contexto. Esta señal describe el pronóstico de la celda. Para estimar daños reales harían falta mediciones y umbrales específicos del cultivo.

## Candidato v3

La rama regional pondera las celdas GFS cercanas al área WRF y las horas más recientes de la ventana. Calcula dos variables a partir de las cuatro originales, un indicador del vapor de agua y la magnitud del viento. Proyecta los campos en 512 componentes principales y ajusta una regresión regularizada con dos escalas espaciales del núcleo. Reconstruye la salida sobre 160 modos espaciales WRF. La CNN codifica las tres horas gruesas y combina esos rasgos con relieve, vecindad y valores aprendidos por celda. Se eligen 42 épocas y se fija la mezcla **75 % regional / 25 % espacial** tras comparar el tramo de ajuste. Ambas ramas se ajustan con horas anteriores al 16 de junio.

| Ventana de junio de 2024 | V2 | V3 |
| --- | ---: | ---: |
| 16–22, ajuste | 0,32862 | **0,34815** |
| 23–30, control temporal | 0,37076 | **0,39379** |
| Total | 0,35719 | **0,37859** |

| Variable | RMSE v2 | RMSE v3 |
| --- | ---: | ---: |
| RH (%) | 8,78762 | **8,54793** |
| T (K) | 0,96963 | **0,91443** |
| U (m/s) | 1,67364 | **1,63047** |
| V (m/s) | 1,62945 | **1,58062** |

En 3 000 remuestreos con reemplazo de los 14 días disponibles de validación, el intervalo percentil del 95 % del incremento de *skill* fue **+0,01679 a +0,02672**. Describe la variación de esta ventana temporal, sin estimar el salto en Kaggle. Tras esa iteración el equipo informó **0,44985** público. La referencia de primer puesto aportada por el equipo es **0,53031**. La diferencia pública es **0,08046**. Un *skill* de 1 exigiría error nulo en los cuatro canales bajo la métrica del reto.

El [notebook](train/candidato_v3.ipynb) volvió a producir los SHA-256 del CSV y del checkpoint. Para 24 mapas, las medianas locales fueron **33,65 ms con NumPy** y **29,53 ms con la rama espacial en MLX**. La diferencia absoluta máxima entre motores fue **0,0000305**. El servidor probado con GFS actual recuperó 48 horas y mostró las 24 de mañana en Lima.

La prueba siguiente debe registrar en Kaggle v3 y conservar el registro público/privado por candidato. Entre cambios de modelo, una evaluación temporal en varios cortes internos con la configuración congelada ayuda a distinguir mejoras estables de ajustes a una sola semana. Un modelo climático con más parámetros se justifica si mejora el RMSE de los cuatro campos o el *skill* de manera consistente en esos cortes.


## Candidato v4

El diagnóstico del corte de junio encontró menor *skill* en la madrugada de Lima (**0,34176** entre 00:00 y 05:00) y en el relieve entre 2 500 y 4 000 m (**0,35195**). V4 reemplaza la afinidad regional uniforme de v3 por cuatro expertos con mayor peso en las celdas GFS próximas a cada sector. Las predicciones se combinan suavemente según la ubicación de cada celda fina. La CNN sigue aportando un 25 %. Se mantiene la ventana causal de tres horas y la salida RH, T, U, V.

| Evaluación | V3 | V4 | Diferencia |
| --- | ---: | ---: | ---: |
| 16–30 de mayo, ambos entrenados hasta el 15 | 0,35230 | **0,35902** | +0,00672 |
| 16–22 de junio | 0,34815 | **0,34918** | +0,00103 |
| 23–30 de junio | 0,39379 | **0,40014** | +0,00635 |
| 16–30 de junio, ambos entrenados hasta el 15 | 0,37859 | **0,38265** | +0,00406 |

En todo el corte de junio bajaron temperatura y viento. El RMSE de humedad subió de 8,54793 a 8,58506 puntos porcentuales, aunque mejoró en el bloque del 23 al 30. En mayo mejoraron los cuatro canales. Un remuestreo por día del corte de junio sitúa la diferencia de *skill* entre **+0,00163 y +0,00696** en el intervalo percentil del 95 %. El remuestreo describe los 14 días observados y no anticipa el tablero privado.

| Verificación | Resultado |
| --- | --- |
| CSV | 646 800 filas, IDs exactos, RH entre 0 y 100 y valores finitos |
| Pesos | 25 662 369 bytes. El notebook reprodujo los pesos y el CSV |
| Inferencia de 24 mapas | 37,60 ms de mediana NumPy y 32,73 ms con la rama CNN en MLX |
| Equivalencia entre motores | Diferencia absoluta máxima 0,0000305 |
| Producto | Verificado con GFS actual y pronóstico de mañana |

La CNN de grilla fina por sí sola y la corrección neuronal entrenada con predicciones que excluyen un día quedaron por debajo de v4 en el corte de junio. Se priorizó el modelo más consistente en mayo y junio.

### Qué hipótesis conviene probar para acercarse a 0,53031

El 0,44985 público deja un error relativo promedio de **0,55015** según la métrica. Igualar 0,53031 exigiría llevarlo a **0,46969**, una reducción adicional de **14,6 %** sobre ese error. Un avance local de 0,00406 justifica evaluar un candidato, pero su equivalente público es desconocido.

La prueba con mayor señal fue **incorporar semanas oficiales más cercanas al periodo de predicción**. Se mantuvo fija la arquitectura regional de cuatro sectores y la climatología de referencia de cada validación. Solo cambió cuánto historial oficial entró al ajuste. Esta prueba evalúa la rama regional por separado.

| Bloque de validación | Con datos hasta dos semanas antes | Con las últimas dos semanas previas |
| --- | ---: | ---: |
| 16–30 de mayo | 0,21376 | **0,35032** |
| 16–30 de junio | 0,32586 | **0,37652** |

Se congelaron las comparaciones y el propietario autorizó candidatos separados ajustados con todo `train.npz` oficial. Para comparar variantes se conserva el corte del **16 de junio**. El archivo `test.npz` se usa al generar predicciones sin etiquetas. Las fuentes externas y el enrutador de lenguaje quedan en el producto según la regla 7d.


## Candidatos v5 y v6

La captura del equipo confirma **0,37420 → 0,42730 → 0,44985 → 0,45394** en los primeros cuatro envíos. El equipo informó **0,48426** para v6. Con la referencia de **0,53031**, quedan **0,04605** de diferencia. Eso equivale a reducir aproximadamente **8,93 %** el error normalizado medio de v6. El *skill* llega a 1 cuando los cuatro RMSE llegan a cero.

**V5** separa el efecto de incorporar datos recientes. Conserva la arquitectura de v4 y ajusta con las **2 935 horas oficiales** hasta el 30 de junio a las 23:00 UTC. La validación previa de v4 se conserva. El candidato final ya vio el bloque de junio durante su entrenamiento y su próxima referencia de desempeño es Kaggle.

**V6** usa cuatro sectores y dos afinidades especializadas en cada uno. Una pondera los rasgos termodinámicos de GFS y otra los componentes y magnitud del viento. Conserva una parte de afinidad global y el 25 % de aporte de la CNN de v4. La selección preliminar se hizo en cortes temporales anteriores al ajuste completo.

| Ventana y alcance | V4 | Arquitectura de v6 |
| --- | ---: | ---: |
| Abril, horas del CSV | 0,21160 | **0,21429** |
| Mayo, todas las horas | 0,35902 | **0,36244** |
| Mayo, horas del CSV | 0,35449 | **0,35853** |
| Junio, todas las horas | 0,38265 | **0,38571** |
| Junio, horas del CSV | 0,38343 | **0,38681** |

Las horas de evaluación pública/privada corresponden al patrón del CSV oficial, a intervalos de tres horas UTC. Se ensayaron 18 perfiles de afinidad horaria, regularización temporal y ponderación de las horas puntuadas, con tres mezclas de CNN en ambos cortes. Dar peso 4 a las horas puntuadas subió la validación de junio y la redujo en mayo. La especialización por pares de variables mejoró mayo y junio y también el corte adicional de abril y mantuvo la frecuencia horaria del producto.

En junio, v6 reduce el RMSE respecto a v4 de **0,89846 a 0,88741 K** en temperatura, de **1,62491 a 1,62002 m/s** en U y de **1,56506 a 1,55622 m/s** en V. La humedad permanece casi igual entre ambas, **8,58506 frente a 8,58401 puntos porcentuales**. Es la principal oportunidad para otra rama especializada.

Los candidatos finales se entrenan solo con los cuatro archivos oficiales, respetando el rol de cada uno. La interpretación de preguntas, los datos externos y el enrutador del visor no intervienen en el puntaje. Un experimento posterior con humedad debería comparar vapor de agua, ajuste por saturación y diferencias entre valle y alta montaña, antes de gastar un envío público.

### Reproducción y producto

Los CSV de v5 y v6 tienen 646 800 filas, IDs en el orden exacto del archivo oficial y valores finitos. Se verificó que el último tiempo de `train.npz` sea anterior al primer tiempo de `test.npz`. Cada candidato se ejecutó dos veces y reprodujo los pesos y el CSV byte por byte. Los SHA-256 están en los notebooks y el [registro de continuidad](CONTINUIDAD.md).

En el Mac de pruebas, la mediana para 24 mapas fue **40,25 ms en NumPy y 37,35 ms con MLX para v5**. Para v6 fue **47,95 ms y 46,34 ms**, respectivamente. La diferencia absoluta máxima entre motores fue 0,0000305 en ambas variantes. Las consultas y la selección de celdas siguen usando el mismo visor y su caché.

## Candidato v7

V7 conserva los expertos regionales y la CNN de v6. Para aprender de sus errores, primero ajusta la rama regional antes de cada bloque de fechas y pronostica el bloque. Luego entrena una regresión regularizada sobre las diferencias entre esos pronósticos y WRF. Usa predictores derivados del GFS, del pronóstico regional, de la hora y del relieve. Las variables de Fourier aleatorias permiten aprender relaciones no lineales con pocos parámetros. La inferencia suma el 25 % de la corrección acotada a cada variable.

Se compararon 192 configuraciones de calibración, 144 ponderaciones adaptativas de las ramas, 12 variantes con un área GFS más amplia y 80 configuraciones de árboles para corregir humedad. También se probó promediar pesos de la CNN entre las épocas 42 y 69. Ampliar el contexto o entrenar más épocas dio ganancias aisladas. Se eligió la calibración de 42 días por sus ganancias en los tres cortes y en sus tramos desde el día 23. Estos mismos cortes se usaron para seleccionar la variante.

| Corte, cada tres horas UTC | V6 | V7 | Diferencia |
| --- | ---: | ---: | ---: |
| Abril | 0,214290 | 0,216465 | +0,002174 |
| Mayo | 0,358531 | 0,359045 | +0,000514 |
| Junio | 0,386805 | 0,388894 | +0,002089 |

En mayo el RMSE de humedad subió de **9,06845 a 9,07666 puntos porcentuales**. La temperatura y la componente U sí mejoraron en ese corte. En junio el RMSE de humedad bajó de **8,51723 a 8,41855 puntos** y el de temperatura de **0,87215 a 0,86720 K**. U y V cambiaron menos de **0,00012 m/s de RMSE** en junio.

En celdas con humedad WRF por debajo del 30 %, v7 sobreestimó en promedio **14,15 puntos** en mayo y **5,36** en junio. Con humedad WRF de 90 % o más, subestimó **7,21 puntos** en mayo y **8,36** en junio. Los extremos se agruparon con WRF únicamente para medir el error. Se probaron 27 configuraciones que ponderan más los extremos durante el ajuste. Ninguna mejoró el *skill* global de v7 en las tres ventanas.

### Reentrenamiento y pruebas

La variante final reajusta v6 con **2 935 horas de `train.npz`**. Para la corrección usa **960 horas** de pronósticos generados con datos anteriores a cada bloque y **184 320 muestras de celda y hora**. El notebook reproduce los pesos y el CSV byte por byte. Se verificaron **646 800 filas**, orden exacto de IDs, encabezado `id,RH,T,U,V`, magnitudes finitas y RH entre 0 y 100 %. V7 obtuvo **0,48548** público, una mejora de **0,00122** frente a v6. [Notebook de v7](train/candidato_v7.ipynb)

V7 pasó las nueve pruebas del repositorio. En el Mac, 24 mapas tardaron **86,33 ms con NumPy y 78,94 ms con MLX** de mediana. La diferencia máxima entre motores fue **0,0000305**. Se comprobó el pronóstico del día siguiente con GFS actual y el mapa horario en Chrome de escritorio y en una vista de iPad emulada.

## Candidato v8

V8 usa los cambios de GFS respecto a su promedio por hora UTC. Calcula ese promedio solo con el tramo de entrenamiento, interpola el GFS a cada celda WRF y retira su anomalía del objetivo. La nueva rama regional ajusta el detalle que falta. En inferencia vuelve a sumar la anomalía y mezcla la diferencia respecto a la rama regional original. Aplica un peso de **0,40 en temperatura** y **0,20 en RH, U y V**, con RH entre 0 y 100 %. Comparte las afinidades de los expertos para evitar repetir el cálculo.

En la búsqueda se ensayaron **144 configuraciones de afinidad**, **96 de regresión local**, **128 de calibración con los errores de ambas ramas**, **64 de árboles** y **12 de anclaje**. También se contrastaron cuatro configuraciones con una sola rama regional y 42 pesos que cambian con el relieve, la hora o el estado del GFS. Se eligió el anclaje con peso fijo por variable. Se fijaron los pesos en los tres cortes de la segunda quincena y se comprobaron además las primeras quincenas de mayo y junio.

| Ventana en horas del CSV | V7 | V8 |
| --- | ---: | ---: |
| 16–30 de abril | 0,216465 | **0,219965** |
| 1–15 de mayo | 0,245137 | **0,247781** |
| 16–31 de mayo | 0,359045 | **0,363564** |
| 1–15 de junio | 0,419012 | **0,421973** |
| 16–30 de junio | 0,388894 | **0,391607** |

En el corte del 16 de junio el RMSE de temperatura bajó de **0,86720 a 0,84782 K**. Por encima de 3 500 m bajó de **0,85344 a 0,82891 K**. En la segunda mitad de mayo, el RMSE de RH bajó de **9,07666 a 9,01692 puntos porcentuales**. En la segunda mitad de junio quedó prácticamente igual, de **8,41855 a 8,41997**.

Persisten los errores en humedad extrema. En la segunda mitad de mayo, cuando WRF marcó menos de 30 % de RH, el modelo sobreestimó **13,69 puntos porcentuales** de media. En la segunda mitad de junio, cuando WRF marcó al menos 90 %, subestimó **8,38 puntos**. En ese mismo corte el RMSE de U fue **5,68 m/s** en las celdas con magnitud WRF de U de al menos 8 m/s, frente a **1,58 m/s** en el conjunto del corte. Estos grupos se definieron con WRF para diagnosticar el error.

El remuestreo pareado por días dio, para junio desde el día 16, un intervalo descriptivo del 95 % de **+0,00155 a +0,00404** en *skill*. Cubre la variación entre días del corte bajo ese remuestreo. La captura del equipo confirmó **0,48959** público para v8, **0,00411** más que v7. La brecha pública frente a la referencia informada de **0,53031** es **0,04072**. La captura muestra un puntaje agregado. El RMSE por variable de esta sección corresponde a la validación local.

El notebook y el entrenamiento por terminal generaron el mismo checkpoint y CSV byte por byte. El CSV cumple las **646 800 filas**, encabezado, orden de IDs y rangos verificados. Pasaron las diez pruebas. En el Mac, la mediana para 24 mapas fue de **84,38 ms en NumPy y 57,78 ms en MLX**. En los **792 mapas** oficiales, la diferencia máxima entre motores fue **0,0000611**. Se comprobó el pronóstico del día siguiente y el mapa horario con GFS actual en escritorio e iPad emulado. El checkpoint de v8 ocupa **54,5 MiB**, frente a **33,9 MiB** de v7. [Notebook de v8](train/candidato_v8.ipynb)

## Candidato v9

La nueva rama aprende a representar cada hora de GFS en dos espacios vectoriales mediante objetivos WRF históricos. Un espacio agrupa humedad y temperatura. El otro agrupa las componentes del viento. Combina la distancia supervisada y la distancia meteorológica regional con pesos de **70 %** y **30 %**, respectivamente. Los expertos recuperan mapas de anomalías con un núcleo regularizado que tiene en cuenta la hora UTC. V9 incorpora **15 %** del pronóstico de esta rama. El índice vectorial, la base espacial y los coeficientes se guardan en el checkpoint.

El ensayo comparó 72 configuraciones de recuperación o regresión de residuos por análogos, 27 de rango completo, 60 de transformación de humedad, 54 de ajuste de mezcla, una CNN adicional a 3 km y 48 variantes de similitud supervisada. Dentro del ajuste de mezcla se probaron 27 configuraciones con una división binaria por régimen. Las divisiones binarias y la búsqueda directa de residuos dieron ganancias aisladas. La similitud supervisada sostuvo la mejora al pasar de la prueba inicial a los pesos comprimidos. Los archivos temporales de los ensayos se conservan en `salidas/experimentos_v9/`.

Los modelos anteriores aportan predicciones para comparar errores en validación temporal. El ajuste supervisado usa WRF de `train.npz` como objetivo y deriva sus entradas del GFS y del relieve oficiales. `test.npz` se usa para producir la predicción del envío. Los puntajes públicos se registran como resultados del equipo. [Notebook de v9](train/candidato_v9.ipynb)

| Ventana en horas del CSV | V8 | V9 | Diferencia |
| --- | ---: | ---: | ---: |
| 1–15 de abril, corte adicional | 0,157016 | 0,155151 | −0,001865 |
| 16–30 de abril | 0,219965 | 0,221216 | +0,001251 |
| 1–15 de mayo | 0,247781 | 0,248143 | +0,000362 |
| 16–31 de mayo | 0,363564 | 0,365472 | +0,001908 |
| 1–15 de junio | 0,421973 | 0,423182 | +0,001209 |
| 16–30 de junio | 0,391607 | 0,393748 | +0,002141 |

Sobre todas las horas de validación desde el 16 de junio, v9 alcanzó **0,391802** frente a **0,389786** de v8. Para las horas de Kaggle del mismo corte, el RMSE de humedad bajó de **8,41997 a 8,38830 puntos porcentuales**. El de temperatura bajó de **0,84782 a 0,84211 K**. El de U bajó de **1,57716 a 1,57144 m/s** y el de V de **1,52394 a 1,52151 m/s**. En la primera quincena de abril, con solo **903 horas de entrenamiento** antes del corte, temperatura y viento empeoraron.

Al diagnosticar los extremos con WRF, v9 mantiene un sesgo de **+13,46 puntos de RH** para valores inferiores al 30 % en la segunda mitad de mayo. En junio, para valores WRF de 90 % o más, el sesgo es de **−8,33 puntos**. En el mismo corte de junio, el RMSE de U con magnitud WRF de 8 m/s o más bajó de **5,68 a 5,63 m/s**. El remuestreo pareado por días dio un intervalo descriptivo de **+0,00127 a +0,00308** en *skill* para el corte del 16 de junio.

El notebook y el entrenamiento por terminal reprodujeron los pesos y el CSV byte por byte. El CSV tiene **646 800 filas**, IDs únicos en el orden oficial y valores finitos. Pasaron las **11 pruebas** y los **792 mapas** de prueba coinciden entre NumPy y MLX con una diferencia absoluta máxima de **0,0000611**. En el Mac, la mediana para 24 mapas fue de **91,77 ms con NumPy y 65,05 ms con MLX**. El checkpoint pesa **78,1 MiB**. Se comprobó el pronóstico con GFS actual en escritorio y en iPad emulado. El equipo confirmó **0,49199** para v9 y quedó a **0,03832** del primer puesto informado.

### Comprobación adicional de precisión y latencia

Se compararon 20 cambios de amplitud espacial, 18 configuraciones con desplazamiento estimado por el viento y 24 correcciones aprendidas de detalle. Cada familia produjo mejoras aisladas frente a v9. Se optimizaron también nueve perfiles de mezcla con un criterio que penaliza el peor tramo. Al ajustar y volver a medir sobre las mismas ventanas, un perfil superó al mejor entre v8 y v9 en los nueve tramos, con una ganancia media de **0,00063**. Al recalcular sus pesos dejando cada ventana fuera del ajuste, ese perfil ganó **2 de 9 tramos**. La evaluación con ventanas excluidas es la referencia para decidir otro envío. Se conserva v9 como candidato. Los ensayos reproducibles se conservan localmente en `salidas/experimentos_v10/`.

En la versión optimizada de v9, el bloque espacial mantiene su interpolación, contexto y decodificación en MLX. Una comparación pareada de 24 mapas en el mismo Mac pasó de **56,90 a 48,07 ms** de mediana, una reducción del **15,5 %**. Sobre los 792 mapas, la diferencia máxima fue de **0,0000305** frente al MLX anterior y de **0,0000611** frente a NumPy. El CSV de Kaggle se conserva byte por byte.

### Ensayos de afinidad horaria y regresión residual

Se compararon **36 configuraciones** que dan más peso a horas con ciclos meteorológicos parecidos. Siete mejoraron a v9 en los seis cortes. La mejor mezcla de peso fijo frente al mejor entre v8 y v9 mejoró **siete de nueve tramos**. El mayor avance de ese perfil fue **+0,00420** en el control de mayo desde el día 23. Los otros dos tramos retrocedieron en **0,00007** y **0,00002**.

La búsqueda de pesos por variable mostró ganancias en los nueve tramos usados para ajustarlos. Al elegir los pesos dejando una ventana fuera cada vez, mejoró en **siete de nueve tramos**. Las pérdidas quedaron en la primera mitad de abril y al final de junio. La red neuronal pequeña sobre errores de v9 previos al corte se probó en **24 configuraciones**. Sus ganancias dependieron del periodo. Se conserva el envío de v9 como candidato mientras se contrasta la afinidad horaria en una ventana adicional. Los resultados están en `salidas/experimentos_v11/`.

## Candidato v10

V10 reutiliza la base vectorial de v9. La rama nueva combina distancia espacial y proximidad de hora UTC. Ajusta los mapas sobre las anomalías de GFS y comprime cada grupo a **144 componentes espaciales**. El checkpoint guarda las proyecciones de temperatura y V. Su aporte a la mezcla es de **2,5 %** y **5 %**, respectivamente. La confianza del experto supervisado aumenta entre 960 y 1 120 horas de entrenamiento y se mantiene al máximo con las **2 935 horas oficiales** del ajuste final.

Se compararon bases de 96, 128, 144 y 160 componentes. La de 96 con los pesos iniciales perdió **0,000081** en el control final de junio. Se corrigió limitando la contribución y priorizando temperatura y V. También se probaron **48 combinaciones** de humedad transformada y viento rotado respecto al flujo de GFS. Dieron ganancias aisladas y el incremento en la segunda mitad de junio fue irregular. Los resultados quedan en `salidas/experimentos_v12/`.

El perfil de v10 superó al mejor entre v8 y v9 en **15 de 15 comparaciones** de las seis ventanas de desarrollo. El conteo incluye el horario de Kaggle, los controles desde el día 23 y todas las horas. Al repetir la selección de pesos por canal dejando cada ventana fuera, la mejora también conservó el signo positivo para el perfil de 144 componentes. Las ventanas usadas para escoger la familia y el rango forman parte del conjunto de desarrollo.

| Horas de Kaggle | Mejor entre v8 y v9 | V10 |
| --- | ---: | ---: |
| 18–20 de marzo, ventana adicional | 0,239119 | **0,239471** |
| 26–31 de marzo, ventana adicional | 0,234143 | **0,234600** |
| 1–15 de abril | 0,157016 | **0,157299** |
| 16–31 de mayo | 0,365472 | **0,365956** |
| 16–30 de junio | 0,393748 | **0,393929** |
| Control de junio desde el día 23 | 0,409524 | **0,409602** |

V10 obtuvo **0,49236** público, una mejora de **0,00037** sobre v9. La referencia del primer puesto es **0,53031**. La precisión en humedad extrema y viento intenso sigue siendo la prioridad para acercarse a esa referencia.

El notebook completo y un segundo ajuste de la rama horaria sobre el checkpoint verificado de v9 generaron los mismos pesos y CSV byte por byte. Se verificaron las **646 800 filas**, el orden de IDs y los valores finitos. El checkpoint ocupa **93,5 MiB**. Pasaron **12 pruebas**. La diferencia máxima entre MLX y NumPy en los **792 mapas** fue **0,0000611**. En una comparación pareada en Mac, la mediana MLX por 24 mapas pasó de **54,12 ms con v9 a 59,76 ms con v10**. El visor pasó las pruebas con GFS actual en escritorio y iPad emulado. [Notebook v10](train/candidato_v10.ipynb)

### Selector de expertos y caché horaria

El ensayo reproducible ajusta un selector binario por variable a partir de predicciones de expertos sobre fechas excluidas de su entrenamiento. Ganó hasta 7 de 10 tramos. Los seis perfiles perdieron en el horario oficial de la segunda mitad de junio, por lo que el candidato se mantiene en v10. Al precalcular las afinidades por hora UTC, los 792 mapas MLX y el CSV oficial conservaron sus valores exactos. La latencia para 24 mapas se mantuvo alrededor de 59 ms en Mac Apple Silicon. El visor pasó la prueba de pronóstico de mañana en escritorio e iPad emulado. [Ensayo y protocolo](CONTINUIDAD.md#selector-binario-de-expertos--30-de-noviembre-de-2026)

## Candidato v11

Aplica una corrección de sesgo térmico por celda de peso 0,125 y un selector de viento norte-sur de aporte máximo 0,10. Para cada corte, ambas correcciones se entrenaron sobre pronósticos de bloques anteriores y su WRF oficial. V11 mejoró el *skill* del corte principal en las horas de Kaggle de **0,393929 a 0,394254**. T bajó de **0,84163 a 0,83959 K** y V de **1,52059 a 1,52004 m/s**. El corte adicional del 23 de junio ganó en promedio de variables, con una subida de RMSE de V de **1,36549 a 1,36585 m/s** al evaluar todas las horas. [Reproducción y resultados](CONTINUIDAD.md#candidato-v11)

## Candidatos v12–v14

El equipo reporta en Kaggle **0,49718 con v12**, **0,49978 con v13** y **0,50378 con v14**. V14 mejora **0,00400** sobre V13 y superó a ese candidato en los 12 tramos causales; en el corte principal obtuvo *skill* **0,400959**, frente a **0,397018**. Ese mismo corte deja trabajo pendiente: sesgo de **−8,19 pp** cuando RH WRF es al menos 90 %, y RMSE de **3,59 m/s en U** y **3,05 m/s en V** con viento WRF de al menos 8 m/s. La próxima tanda debe usar V14 como referencia, entrenar cualquier corrección solo con predicciones causales y exigir mejora en ventanas excluidas. El visor conserva V11 hasta integrar y validar otro checkpoint. El selector de correcciones usa un árbol binario de un nivel; los registros históricos se recorren en orden causal mediante una lista enlazada. El ajuste es supervisado con WRF, no aprendizaje por refuerzo convencional. [Resultados, hashes y reproducción](CONTINUIDAD.md)

La reproducción final V14 en MPS, basada en el checkpoint V13 MPS, tardó **510,58 s** y verificó el CSV completo. La paridad entre NumPy y PyTorch fue cercana para M1 y U5; aun así, esta corrida no es la que obtuvo el puntaje Kaggle reportado y requiere backtest temporal propio porque V13 MPS tuvo diferencias elevadas en U2–U4. V11 permanece activo en el visor.

La validación causal MPS de la rama U3 de V12 terminó en cinco ventanas, incluido el corte adicional. La mezcla por canal `U3_unet24_anclado|w0.15|todos` ganó **12/12** comparaciones; el delta medio fue **+0,0042389** y el mínimo **+0,0015899** frente a V11. Es una medición local de desarrollo, no un puntaje Kaggle ni un CSV de envío nuevo.

V15 ya tiene un flujo de validación causal que selecciona árboles por canal sobre residuos de predicciones V14 anteriores. El CSV solo se genera si una mejora aparece entre los 12 registros comparados y ninguno retrocede, incluido el corte adicional del 23 de junio. V12 y V13 MPS completaron las cachés causales. El ensamble previsto de V13 mejoró los **12 tramos** frente a V12, con delta medio de **+0,002455**. V14 MPS completó las cinco ventanas de M1 y U5. El ensamble fijo mejoró **12/12** tramos frente a V13 MPS, con delta medio de **+0,003274**. [Estado y comandos](CONTINUIDAD.md#v14-mps-y-experimento-v15--7-de-diciembre-de-2026)


### Decisión sobre V15 MPS

El backtest causal comparó el ensamble V14 MPS con su corrección por canal. El historial enlazado conserva los errores de cortes anteriores. El selector de cada canal aprende su división binaria con ese historial. V15 ganó un tramo, empató dos y perdió nueve. La media fue **−0,00035572** y el peor delta fue **−0,00100499** en el control de mayo.

| Corte en horas del CSV | Skill V14 MPS | Skill V15 | Delta |
| --- | ---: | ---: | ---: |
| `2024050100` | 0,253898 | 0,253898 | +0,000000 |
| `2024051600` | 0,379101 | 0,378469 | −0,000633 |
| `2024060100` | 0,435655 | 0,435343 | −0,000313 |
| `2024061600` | 0,402312 | 0,401755 | −0,000557 |
| `2024062300` | 0,422988 | 0,422957 | −0,000031 |

En el corte principal, el RMSE de RH subió de **8,34028 a 8,36583 pp**. En el corte adicional, el RMSE de RH saturada bajó de **9,11325 a 9,02223 pp**, mientras el skill conjunto bajó **0,0000315**. V15 no cumplió el criterio de exportación. [Resultado y reproducción](CONTINUIDAD.md#resultado-del-backtest-v15-mps--7-de-diciembre-de-2026)

### Candidato V16 MPS

La calibración de U con estadísticos por celda y penalización de PyTorch corrigió más tramos que el selector V15. En las 12 comparaciones, ganó 10 y empató dos. Las otras tres variables conservan los valores del CSV V14 MPS. En el corte principal de junio, el RMSE de U bajó **0,00081 m/s** y el skill global subió **0,00009105**. La ganancia más alta de skill fue **+0,00028788** en el horario CSV del 1 de junio. El CSV conserva la validación de formato y el orden de IDs. [Resultados y hashes](CONTINUIDAD.md#candidato-v16-mps)

## Estado actual del modelo y plan de mejora · 7 de diciembre de 2026

El equipo reporta **0,50664** para V17, frente a **0,50315** para V16 y **0,50378** para V14. El primer puesto reportado es **0,53397**, una diferencia de **0,02733**; el equipo figura **39/82**. Faltan recibos de Kaggle en el repositorio. Estos valores son *skill score* del leaderboard, normalizados frente a la climatología; no equivalen a RMSE local. El leaderboard público y la evaluación privada tampoco son la misma medición.

### Arquitectura observada

V14 combina V11 con las ramas U2, U3, U4, U5 y M1. M1 recupera análogos con operaciones sobre vectores y parámetros del checkpoint; no usa una base vectorial externa. Las cachés de `salidas/experimentos_*` guardan predicciones para backtests. `HistorialEnlazado` conserva registros en orden causal y `ArbolBinarioExpertos` selecciona entre ramas con una división y dos hojas; son estructuras de entrenamiento/experimento, no un sistema general de razonamiento. `app.consultas.py` interpreta preguntas sobre mapas existentes, pero no participa en la predicción meteorológica.

V17 deja V14 como base. Para H0 usa Ridge espacial y U5; para H>0 ajusta un corrector RFF con `WRF − V10` y lo suma a V14. Aprender el residuo contra V10 y aplicarlo a V14 puede introducir un desajuste de base. La prueba prioritaria es usar predicciones causales *out-of-fold* de V14 y entrenar `WRF − V14`, con un periodo reservado que no participe en la selección.

En el resumen local de los 12 registros, el RMSE medio de V14 MPS → V17 fue RH **8,57916 → 8,54504**, T **0,81193 → 0,80492**, U **1,53206 → 1,52653** y V **1,40132 → 1,39834**. RH seca (<30 %) retrocedió alrededor de **0,112 pp**, mientras RH ≥90 % mejoró alrededor de **0,101 pp**. Para rapidez WRF ≥8 m/s, el RMSE subió de **3,89406 a 3,91218 m/s** y se agravó el sesgo negativo. Como las ventanas participaron en el desarrollo, estos promedios orientan el siguiente diagnóstico, pero no demuestran una mejora independiente.

El resultado 12/12 de V17 es desarrollo: sus ventanas ya se usaron para explorar la corrección y parte de ellas se solapan. No acredita generalización independiente ni predice el score de Kaggle. Toda nueva comparación debe mostrar cada tramo, RMSE de RH/T/U/V, sesgos y extremos de RH seca/saturada y viento intenso, además del skill agregado.

### Riesgo de ventana inicial y exportación

`train.npz` termina en `2024063023` y `test.npz` empieza en `2024070200`. La función `ventanas()` busca las horas anteriores dentro del archivo que recibe; cuando faltan, repite la entrada actual. El primer timestamp de envío (`2024070200`) carece de sus dos GFS previos y afecta 2 450 filas de las 646 800. No se ha medido el efecto en el score. Debe confirmarse si hay una fuente oficial autorizada para completar esas entradas; si no, el fallback debe quedar explícito y cubierto por una prueba automatizada.

El exportador mapea los resultados al orden de `sample_submission.csv`, redondea a tres decimales y la verificación registrada para V17 comprobó filas, encabezado, IDs, finitud y rango de RH. No hay evidencia actual de que el orden o formato del CSV explique la diferencia con el líder. El visor sigue ejecutando V11; un CSV y un archivo de corrección V17 no despliegan esa versión por sí solos.

El proceso reproducible, límites de la evidencia y próximos pasos están en la [guía del flujo del modelo](docs/FLUJO_MODELO_Y_MEJORA.md) y el estado medido en [CONTINUIDAD.md](CONTINUIDAD.md#candidato-v17-mps--7-de-diciembre-de-2026). Actualiza este reporte al verificar un nuevo resultado o integrar un candidato; no reemplaces métricas locales por puntajes de leaderboard.

### Técnicas que se probarán con evidencia

El punto de partida es el aprendizaje supervisado causal con WRF. Las bases permiten modelos públicos de IA, pero los datos de entrenamiento y las predicciones del CSV de Kaggle deben salir solo de los archivos oficiales. Un modelo Transformer de clima, fine-tuning de pesos públicos, o una búsqueda vectorial aproximada son hipótesis: se comparan con el baseline y no se incorporan por el número de parámetros o por novedad.

Un Transformer pequeño en español podría mejorar la interpretación de consultas del producto, no los campos meteorológicos. Su respuesta tendría que limitarse a variable, operación, periodo y celda; el servidor valida los argumentos y calcula con el pronóstico. RL tampoco forma parte del entrenamiento actual. Solo tendría sentido con una política secuencial y una recompensa válida, sin usar el leaderboard ni etiquetas de test.

Para registrar feedback se guardarán métricas y errores por corrida, corte, canal y régimen, junto con hashes, parámetros, semilla y dispositivo. Si un candidato pierde un tramo fuera de la tolerancia predefinida, se conserva el baseline y se revisa el error con datos de desarrollo; un empate se registra como tal y tampoco se promueve. El periodo reservado se evalúa una vez y no se usa para otra ronda de ajuste. Estas reglas describen el procedimiento; la automatización del gate aún no existe. [Gates, pruebas y política de datos](docs/FLUJO_MODELO_Y_MEJORA.md)
