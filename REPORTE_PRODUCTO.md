# Reporte del producto · Cordillera

- **Producto** · aplicación local, ver [README](README.md).
- **Equipo** · Machine Unlearning. Líder: Rodrigo Apcho (@TheAlejo160). Integrantes: Joaquin Cárdenas, Juan Bernedo y Leonardo Becerra.
- **Video pitch** · pendiente.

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
| Score público de Kaggle | 0,37420 |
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

El modelo aproxima la simulación WRF. Un punto corresponde a una celda de 3 km y puede diferir de la temperatura medida en una parcela. El umbral de 0 °C es orientativo y la velocidad del viento a 10 m corresponde al campo previsto, sin estimación de ráfagas. La prueba de calidad local es temporal. El leaderboard público de este candidato es 0,37420; el privado se conoce al cierre. Falta contrastar las alertas con observaciones de campo.

El visor admite varias operaciones en una variable y consultas compuestas que indican una operación por variable. Cada mapa muestra una variable y una operación. El horizonte llega hasta 24 horas y las respuestas indican el intervalo realmente disponible. Las combinaciones de umbrales entre variables, las ráfagas y la lluvia quedan fuera del alcance actual.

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
