# Reporte del producto · Cordillera

- **Producto** · aplicación local, ver [README](README.md).
- **Responsable del repositorio** · @TheAlejo160. Nombre registrado e integrantes de la entrega pendientes.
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
| Score público y privado de Kaggle | Pendientes |

El perfil espacial elevó el *skill score* local de 0,1955 a 0,2890. La sesión de la CNN oficial registró 0,3377 en ese corte. Cordillera es el candidato compacto y portátil, con latencia y equivalencia de motores comprobables mediante `python -m train.medir --mlx`.

En un Mac con M4 Pro, para 24 mapas de 70 × 35 celdas, NumPy tardó 25,0 ms en el primer pase y 16,3 ms de mediana en los siguientes. MLX tardó 125,9 ms en el primer pase y 11,2 ms de mediana después. La diferencia máxima entre predicciones fue 0,0000305 en las unidades originales. La primera consulta HTTP local con descarga de GFS tardó 2,08 s. Doce consultas repetidas a la API local dieron una mediana de 1,10 ms.

## 2. ¿Para quién es y qué problema le resuelve?

Para agricultores y técnicos que supervisan parcelas en el Callejón de Huaylas. Una parcela puede quedar en una celda con condiciones distintas a las de otros puntos del valle. El usuario puede comparar la mínima prevista y su hora para priorizar las parcelas que conviene revisar.

## 3. ¿Cuál es la propuesta de valor del producto?

Al tocar una celda o indicar sus coordenadas, Cordillera muestra la mínima prevista, si cruza los 0 °C y en qué hora local sucede. La tabla horaria permite revisar cómo evoluciona la temperatura en ese punto. Las consultas de viento y humedad reutilizan el mismo pronóstico.

## 4. ¿Por qué tu producto es diferente a algo usual?

La consulta trabaja sobre la grilla de 3 km y mantiene visible la celda elegida. Combina el mapa con una decisión concreta sobre qué punto revisar y cuándo. El visor abre en navegador y requiere un solo servidor, que puede ser el equipo del usuario.

## 5. ¿Cómo usa el producto la salida de tu modelo?

Open-Meteo entrega el GFS actual. El servidor construye las mismas ventanas que el notebook y carga `models/cordillera.npz`. La salida horaria contiene los cuatro campos en la grilla fina. El visor usa esa salida para la temperatura mínima, la marca de 0 °C, la velocidad máxima del viento y la humedad máxima.

Un enrutador por palabras clave selecciona el indicador solicitado. Cada actualización del GFS calcula la grilla una vez. El servidor guarda el resultado en disco durante una hora y reutiliza en memoria las reducciones por tipo. Si la API falla, sirve las horas que aún cubre el pronóstico guardado e indica cuándo se descargó.

## 6. Limitaciones y próximos pasos

El modelo aproxima la simulación WRF. Un punto corresponde a una celda de 3 km y puede diferir de la temperatura medida en una parcela. El umbral de 0 °C es orientativo y la velocidad del viento a 10 m corresponde al campo previsto, sin estimación de ráfagas. La prueba de calidad es temporal y local. Hace falta medir el desempeño en Kaggle y contrastar las alertas con observaciones de campo.

El vocabulario actual cubre consultas concretas sobre los cuatro campos. Laya sería una opción para interpretar frases que el enrutador no reconoce. Su prueba debe comparar aciertos en español, memoria y latencia con ejemplos del producto. El caché de expertos de llama.cpp conserva pesos de redes MoE durante la inferencia. Aquí el coste principal de una primera consulta es traer el GFS y se amortiza guardando las predicciones. La ubicación se resuelve sobre los ejes de una grilla regular. Una base vectorial tendría sentido para buscar documentos o parcelas por descripciones, si se incorpora esa función. [Laya](https://github.com/NandhaKishorM/laya) · [Caché de expertos en llama.cpp](https://github.com/ggml-org/llama.cpp/discussions/24528)

El iPad se conecta al servidor por navegador. Para inferencia en un iPad compatible con Apple Silicon como aplicación nativa, habría que portar el preprocesamiento y probar una versión Swift con los mismos pesos. Windows usa el motor NumPy del servidor. [MLX Swift](https://github.com/ml-explore/mlx-swift) · [Plataformas de MLX Python](https://ml-explore.github.io/mlx/build/html/install.html)
