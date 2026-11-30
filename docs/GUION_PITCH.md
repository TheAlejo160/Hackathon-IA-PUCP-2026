# Cordillera · pitch de Machine Unlearning

**Duración objetivo: 4 min 20 s.** Usa la versión del visor vinculada al envío final. La grabación debe mostrar datos que aparezcan en pantalla y resultados de Kaggle efectivamente registrados.

| Tiempo | Qué mostrar | Narración |
| --- | --- | --- |
| 0:00–0:30 | Visor y mapa de Cordillera Blanca. Abre una parcela. | «Somos Machine Unlearning. Un técnico agrícola que supervisa varias parcelas necesita decidir cuál revisar primero antes de una madrugada fría. En la Cordillera Blanca la altura y el relieve pueden producir condiciones distintas a pocos kilómetros. Cordillera ayuda a comparar esas celdas y ubicar la hora de mayor riesgo». |
| 0:30–1:00 | Cambia el mapa de temperatura mínima a valor horario. Muestra la fecha de descarga. | «Recibimos tres horas del pronóstico GFS de Open-Meteo, de unos 27 kilómetros. Nuestro modelo estima humedad, temperatura y dos componentes del viento en una grilla de 3 kilómetros. Aplicamos el modelo a cada hora disponible y mostramos las horas en Lima». |
| 1:00–2:05 | Pregunta «¿Cuál será la temperatura mínima mañana de madrugada?». Muestra la hora y abre la tabla. Después prueba «¿La temperatura bajará de cero mañana de madrugada?». | «Primero revisamos la parcela seleccionada. El resultado resume la mínima estimada y señala cuándo ocurre. Con un umbral de cero grados, el visor cuenta las horas que lo cruzan y muestra la primera. Si ninguna lo cruza, el técnico puede concentrarse en otras zonas o elegir otro periodo». |
| 2:05–2:55 | Arrastra el punto hasta otra celda. Pregunta «¿En qué zona hará más frío mañana?». Compara la respuesta de las dos parcelas. | «Al mover el marcador vemos el valor local usando el mapa ya cargado. Al soltar actualizamos la tabla. La consulta regional nos lleva a la celda con la mínima prevista. Así podemos decidir qué punto vale la pena revisar primero y a qué hora». |
| 2:55–3:40 | Abre la página del resultado de Kaggle o muestra una captura del equipo. Enseña el notebook y el ajuste temporal. | «Entrenamos con los datos oficiales de Kaggle. Comparamos sobre las mismas horas de junio que dejamos fuera del entrenamiento. Los pesos del modelo elegido son los que corre esta demo. El notebook reproduce el entrenamiento y genera el CSV con los mismos IDs». |
| 3:40–4:20 | Regresa a la última comparación de parcelas. Muestra hora de Lima, fecha de descarga y README. | «Una celda representa un área de 3 kilómetros. La señal de cero grados sirve para priorizar una inspección y la temperatura de una parcela puede diferir. El visor sigue mostrando el último pronóstico vigente si falla la descarga. En el README están los pasos para ejecutarlo». |

## Datos para decir en la toma final

- **Demo MLP vigente.** «Obtuvimos 0,37420 en el leaderboard público. En la comparación local, el MLP marcó 0,28897».
- **Si el equipo envía y elige v2.** Muestra el resultado real de ese envío. En local mide 0,35719 frente a 0,28897 del MLP. Describe v2 como regresión que aprende anomalías meteorológicas con características de Fourier y patrones espaciales del WRF.
- **Si el equipo envía y elige v3.** Muestra su puntaje real y la mejora local de 0,35719 a 0,37859. El modelo combina la regresión regional y la CNN espacial.
- Verifica con antelación la fecha de mañana y dos celdas visualmente contrastables usando el GFS actual del modelo elegido. Si ambas tienen temperaturas positivas, muestra ese comportamiento y compara el orden del riesgo.
- Antes de grabar, deja el caché vigente, confirma que la UI y el CSV corresponden al mismo checkpoint y prepara el README. Después comprueba duración, audio, legibilidad y que la URL se abra sin iniciar sesión.
- La presentación en vivo de finalistas es otro pitch. Las bases indican que la organización comparte su rúbrica aparte.
