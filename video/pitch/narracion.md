# Narración del video pitch · Cordillera (Machine Unlearning)

Voz: español latinoamericano, tono sereno, claro y cercano, ritmo pausado (~135 palabras por minuto). Duración objetivo: 4 min 30 s.

## 01 · El problema (0:00–0:30)

Somos Machine Unlearning y este es Cordillera. En el Callejón de Huaylas, un técnico agrícola cuida parcelas a distintas alturas. Antes de una madrugada fría tiene que decidir cuál revisar primero. El problema es que el pronóstico global llega en celdas de veintisiete kilómetros, y en la cordillera la temperatura puede cambiar mucho en pocos kilómetros.

## 02 · Qué hace el modelo (0:30–1:05)

Cordillera toma tres horas seguidas del pronóstico GFS y las convierte en mapas de tres kilómetros con cuatro variables: humedad, temperatura y las dos componentes del viento. El núcleo es el mismo modelo que enviamos a Kaggle: un conjunto de redes expertas sobre una base regional, con una corrección causal y un combinador que decide cuánto confiar en cada experta. El visor lo ejecuta con el pronóstico actual de Open-Meteo y muestra las horas en Lima.

## 03 · Demo: helada y tabla horaria (1:05–2:00)

Elegimos una parcela haciendo clic en el mapa. Preguntamos en lenguaje natural: ¿habrá helada mañana de madrugada? El visor responde con la temperatura mínima estimada para esa celda y la hora en que ocurre. Debajo, la tabla horaria muestra cada valor, para que el técnico vea cómo baja la temperatura durante la noche y cuántas horas cruzan el umbral de cero grados.

## 04 · Demo: viento, promedio y prioridad (2:00–2:50)

Ahora el viento. Pedimos el mínimo y luego el máximo de mañana. Después preguntamos solo: ¿y el promedio? El visor entiende que seguimos hablando del viento y del mismo periodo, y la tabla horaria muestra las horas que usó para calcularlo. Por último, el botón Priorizar heladas ordena las celdas que bajarán de cero grados, con la primera hora bajo cero y cuántas horas siguen así. Esa lista responde a la pregunta del técnico: qué parcela revisar primero.

## 05 · Cómo mejoramos el modelo (2:45–3:45)

Entrenamos solo con los datos oficiales de la competencia. Para mejorar no basta con que un número suba: cada candidato tiene que ganar en doce ventanas de validación por más de cinco diezmilésimas, sin empeorar ningún canal ni los casos extremos, como la humedad muy seca, la saturada o el viento fuerte, en más de medio por ciento. Además debe superar un bloque de fechas que no usó para ajustarse. Si empata, nos quedamos con el modelo anterior. También publicamos lo que falla: por ejemplo, una pérdida de presión de vapor que no pasó, y una variante que perdió en abril. El combinador aprende con periodos pasados, por canal y por hora del día, cuánto pesar cada experta.

## 06 · Reproducibilidad y límites (3:45–4:15)

Todo está en el repositorio: el código, los comandos, las métricas por tramo y el cuaderno que reproduce el archivo de Kaggle con su huella SHA doscientos cincuenta y seis. El visor corre en local, en Mac o Windows, y se puede abrir desde un iPad en la misma red. Una celda representa un área de tres kilómetros: sirve para priorizar una inspección, pero una parcela puntual puede diferir.

## 07 · Resultado y cierre (4:15–4:35)

En el tablero público de Kaggle, nuestro mejor envío obtiene cero coma cincuenta y uno cero veintidós. Es una variante que todavía no pasa todas las ventanas de nuestro control, y así lo documentamos. Cordillera ayuda a decidir qué parcela revisar primero y a qué hora. Gracias.
