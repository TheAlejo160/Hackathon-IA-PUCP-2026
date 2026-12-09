# Cordillera

Cordillera convierte el pronóstico global GFS de unos 27 km en mapas de 3 km para el Callejón de Huaylas. Los agricultores y técnicos agrícolas pueden comparar las celdas donde se ubican sus parcelas y decidir cuál revisar primero y a qué hora de Lima si se prevén heladas, aire seco o viento fuerte.

## Integrantes

**Machine Unlearning**, equipo de la Hackathon IA PUCP 2026.

- Rodrigo Apcho, líder ([@TheAlejo160](https://github.com/TheAlejo160)).
- Joaquin Cárdenas.
- Juan Bernedo.
- Leonardo Becerra.

Video pitch: [enlace de YouTube]

## Ejecución local

El producto se ejecuta en local; no está desplegado en la nube. El visor usa NumPy y necesita conexión a internet para descargar el GFS actual de Open-Meteo.

Clona o descarga el repositorio, abre una terminal en su raíz e instala Python 3.13. Descarga `static.npz` de la pestaña **Data** de la competencia en Kaggle y guárdalo en `data/static.npz`. [Instrucciones para obtener los datos oficiales](data/README.md)

### Pesos del visor

1. Descarga los artefactos de V18. Extrae `cordillera-v18-pesos.tar.gz` dentro de `salidas/candidato_v18_mps/` para que `estados/` quede allí y guarda `verificacion_v18.json` en esa misma carpeta. Coloca el checkpoint V14 MPS en `salidas/candidato_v14_mps/cordillera_v14.npz` y la corrección V17 en `salidas/candidato_v17_mps/correccion_v17.npz`. Los pesos V10 y V11 ya están en `models/`. [Release de artefactos hasta V18](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/artefactos-2026-12-08)
2. Para V32, descarga `cordillera-finales-v30-v33.tar.gz` del release final, con SHA-256 `f00886542d201ad370bed6591ed6444893b080b658ef8f30b4737ec94bbe93c3`, y extráelo en la raíz del repositorio. Trae los estados de U4 geográfica y U5 ancha, las verificaciones de V25 y V26h y los artefactos de V30 a V33. [Release de artefactos finales](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/artefactos-2026-12-08)
3. El mapa de sesgo de V32 está en `salidas/candidato_v32_mps/sesgo_v32.npz`.

### macOS

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-app.txt
python -m app.servidor --modelo v32
```

### Windows (PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m app.servidor --modelo v32
```

Abre [Cordillera en localhost](http://127.0.0.1:8000). La primera consulta espera la descarga y el cálculo si todavía no hay un pronóstico vigente. El visor incorpora las actualizaciones sin recargar la página.

Si solo descargaste los artefactos de V18, usa `python -m app.servidor --modelo v18` en macOS o `.\.venv\Scripts\python.exe -m app.servidor --modelo v18` en PowerShell.

### iPad

Conecta el iPad y el Mac o PC a la misma red. Agrega `--host 0.0.0.0` al comando de arranque del servidor. Consulta la IP local del servidor en los ajustes de red del Mac o con `ipconfig` en Windows. En Safari abre `http://IP-DEL-SERVIDOR:8000` con esa IP. La inferencia se ejecuta en el Mac o PC.

## Resultados

| Candidato | Puntaje público informado por el equipo |
| --- | ---: |
| V14 | 0,50378 |
| V17 | 0,50664 |
| V18 | 0,50886 |
| V25 | 0,50961 |
| V26 | 0,51012 |
| V26h | 0,51017 |
| V27h | 0,50997 |
| V27 | 0,51009 |
| V27g2 | 0,51022 |
| V28a | 0,51016 |
| V29h | 0,51022 |
| V29c | 0,51042 |
| V30 | **0,51058** (final) |
| V31 | 0,51054 (final) |
| V32 | 0,51053 |
| V33 | 0,51046 |

Seleccionamos V30 y V31 como envíos finales. V32 es el modelo que sirve el visor. V25 a V33 no aprobaron el protocolo local de promoción; V30 a V33 son resultados de desarrollo además de los puntajes públicos informados. El *skill* local y el puntaje público no son la misma medición. [Registro del equipo](CONTINUIDAD.md#estado-de-kaggle-registrado-por-el-equipo) · [Capturas de envíos](docs/evidencia/)

## Arquitectura y estructura

Cordillera convierte GFS de unos 27 km en mapas WRF de 3 km. Para la hora `t`, usa tres horas GFS: `t-2`, `t-1` y `t`. Cada entrada tiene forma `(3, 17, 13, 4)` y contiene humedad relativa, temperatura y las componentes U y V del viento. La salida por hora tiene forma `(70, 35, 4)`.

El entrenamiento usa los cuatro archivos oficiales de Kaggle: `train.npz` aporta GFS y observaciones WRF, `test.npz` aporta las entradas de predicción, `static.npz` aporta el relieve y la posición de la grilla y `sample_submission.csv` fija los 646 800 resultados y su orden. Ajustamos pesos y normalización antes de cada corte temporal. El corte principal fue el 16 de junio de 2024 a las 00:00 UTC, y las variantes posteriores usaron bloques anteriores sin solape.

La base conjunta es **V14 + V17 + V18**:

- V14 combina una predicción regional con ramas espaciales U2, U3, U4 y U5, además de recuperación M1 de análogos.
- V17 corrige la salida por hora UTC con Ridge y RFF.
- V18 promedia tres semillas de las ramas U2 a U5 y conserva M1 y V17.
- U4 geográfica y U5 ancha sirven como miembros adicionales. V26h los combina por canal y por grupos UTC de seis horas.
- V27g2 combina U4 geográfica, U5 ancha y U5 vectorial en dos grupos de doce horas. V30 y V31 aplican sobre esa mezcla correcciones de sesgo por celda.
- V32 aplica sobre V26h la corrección de sesgo utilizada por el visor. V33 probó corregir el viento por rapidez predicha, pero no aprobó el gate y no sustituyó a V30 o V31.

El visor descarga GFS actual de Open-Meteo, construye las ventanas `t-2, t-1, t`, ejecuta V32 con NumPy y calcula consultas sobre los cuatro campos pronosticados. El modelo meteorológico no lee el CSV ni usa resultados de Kaggle en vivo. Los detalles de ramas, unidades, orientación y validación están en [la arquitectura](docs/ARQUITECTURA.md), y el registro completo de decisiones está en [CONTINUIDAD.md](CONTINUIDAD.md).

```text
app/                    Servidor, descarga GFS, inferencia y consultas
train/                  Entrenamiento, validación y exportación de Kaggle
models/                 Checkpoints históricos pequeños
data/                   Rutas e instrucciones para los datos oficiales
docs/                   Arquitectura, guía, historial y evidencia
salidas/                Resultados y artefactos locales; excluidos por regla general
tests/                  Pruebas de modelo, servidor y consultas
video/                  Guion y fuentes del video pitch
```

## Reproducibilidad

**Visor con el modelo final.** `python -m app.servidor --modelo v32` sirve V32: V26h más la corrección de sesgo suavizada, con los mismos pesos y mapa que generaron `submission_v32.csv` (0,51053 público).

**Envíos finales.** [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb) reconstruye V26h, V27g2, V29c y V30 desde los estados entrenados del release, con solo la data oficial, y verifica filas, IDs, valores y SHA-256 de cada CSV. Las salidas guardadas muestran los cuatro SHA correctos. El envío V17 anterior está en [`train/envio_v17.ipynb`](train/envio_v17.ipynb).

El ajuste, la validación y la exportación para Kaggle usan solo archivos oficiales. Coloca `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `data/`. Instala `requirements.txt` en el entorno de Python 3.13 para usar los cuadernos y los exportadores. [Dependencias de entrenamiento](requirements.txt) · [Dependencias del visor](requirements-app.txt)

**V18.** Con los pesos del release en sus rutas, inicia Jupyter con `python -m jupyter notebook train/candidato_v18.ipynb` y ejecuta todas las celdas. El cuaderno utiliza `static.npz`, `test.npz` y `sample_submission.csv` para reconstruir `salidas/reproduccion_v18/submission_v18.csv` y verificar su SHA-256. El cuaderno histórico `train/submission_notebook.ipynb` corresponde a V17. [Cuaderno de V18](train/candidato_v18.ipynb) · [Cuaderno histórico de V17](train/submission_notebook.ipynb)

**V26h.** Para exportar en Mac, reutiliza los estados finales y el manifiesto de V25. Si faltan, el primer comando los genera con el conjunto oficial de entrenamiento y requiere MPS. El segundo usa la mezcla horaria registrada en `resultados_v26h.json` y genera `salidas/candidato_v26h_mps/submission_v26h.csv` y `verificacion_v26h.json`. Ejecuta los exportadores desde la raíz de una copia sin los CSV de esas versiones si ya tienes exportaciones que conservar. [Mezcla y evaluación de V26h](salidas/experimentos_v26h_mps/resultados_v26h.json) · [Exportador de V25](train/exportar_v25_autorizado.py) · [Exportador de V26h](train/exportar_v26_autorizado.py)

```bash
python -m train.exportar_v25_autorizado
python -m train.exportar_v26_autorizado --experimento v26h
```

Los CSV verificados tienen 646 800 filas, el encabezado `id,RH,T,U,V`, los IDs en el orden oficial y valores finitos. Compara el SHA-256 de los archivos generados con las huellas registradas. [Registro de verificación](CONTINUIDAD.md)

| Archivo | SHA-256 |
| --- | --- |
| `cordillera-v18-pesos.tar.gz` | `eab8dbddfb14cce52feb5a20d525c8dfd1acbb971ce88515ad82377e0e849b34` |
| `submission_v18.csv` | `df1a5d78978caa16280fa95bcefe8be99d1169af4e0bb160fd16e95723b1fc8b` |
| `submission_v25.csv` | `00e3244ec9dd6839ce04030581927df4c23802141587667ac3215ae2a2e860dc` |
| `submission_v26.csv` | `c19f04fe7948c7e1d77f272f34692e9f57346a03f730785dc586e1d65335098a` |
| `submission_v26h.csv` | `e731f844cc48cf8031ba4dc81afcbd564b5f2b24ea22b8a79ecdcdcfa4af4062` |

## Qué puedes preguntar

- «¿Cuál será el viento mínimo?» y después «¿y el máximo?». La segunda pregunta conserva la variable y el periodo de la primera.
- «Humedad máxima entre las 9:00 y las 12:00» o «temperatura promedio de las próximas 6 horas».
- «¿Superará el viento los 20 km/h?» o «¿habrá helada esta madrugada?». La señal de helada usa la temperatura prevista por debajo de 0 °C.
- «¿Qué parcelas conviene revisar primero por helada mañana?». El visor ordena hasta cinco celdas por su primera hora bajo 0 °C y luego por su mínima.
- «¿Qué temperatura habrá dentro de cuatro horas?» o «¿en qué zona habrá menos viento?». En la segunda consulta, el mapa selecciona la celda donde ocurre el mínimo regional.
- «Temperatura media y viento máximo durante las próximas tres horas». Indica la operación de cada variable. El visor muestra ambos valores y dibuja la primera variable en el mapa.

Arrastra el marcador o usa las flechas con el mapa enfocado. El valor de la celda se lee del mapa ya cargado durante el movimiento. Al soltar, el visor actualiza la serie horaria. Con **Variable** y **Vista del mapa** puedes cambiar entre mínimo, máximo, promedio y una hora disponible.

El clasificador entrenado en español reconoce la variable. El servidor calcula los valores sobre las horas de Cordillera. Para regenerar el clasificador del visor, ejecuta `python -m train.entrenar_consultas`. Ejecuta `python -m unittest discover -s tests -v` para comprobar consultas, cálculos y caché.

La recuperación de análogos del predictor usa arreglos y pesos de checkpoints `.npz`; no es una base de datos vectorial externa ni un motor de razonamiento. Las cachés de `salidas/experimentos_*` son mapas para backtests, no la caché en vivo del visor. El árbol binario y la lista enlazada son estructuras auxiliares de ciertos experimentos. [Arquitectura real, límites y protocolo de mejora](docs/FLUJO_MODELO_Y_MEJORA.md).

El clasificador actual de consultas es NLP local ligero, no un LLM ni un Transformer. Se puede comparar con un modelo público pequeño para convertir preguntas en parámetros tipados; la predicción meteorológica sigue en el modelo supervisado y el servidor valida cualquier solicitud. RL, Transformers meteorológicos, pesos preentrenados y bases vectoriales externas son hipótesis, no componentes actuales ni mejoras garantizadas. La skill Cordillera y el flujo de mejora fijan cómo evaluarlos sin usar datos de test.

## Cómo funciona Cordillera

```mermaid
flowchart LR
    D["Datos oficiales de entrenamiento<br/>GFS + WRF"] --> T["Entrenar y validar"]
    T --> P["Congelar pesos del candidato"]
    X["test.npz<br/>GFS oficial sin etiquetas"] --> WK["Construir ventanas"]
    P --> IK["Inferencia de test"]
    WK --> IK
    IK --> PK["Mapas horarios RH, T, U, V"]
    PK --> M["Mapear IDs y redondear"]
    SID["sample_submission.csv<br/>orden oficial de IDs"] --> M
    M --> VC["Validar filas, IDs y valores<br/>registrar hashes"]
    VC --> K["CSV de Kaggle"]
    O["Open-Meteo<br/>GFS global de hasta 48 h"] --> WP["Ventanas t−2, t−1 y t"]
    P --> A["Pesos y mezcla del envío V26h"]
    A --> IP["Inferencia meteorológica<br/>NumPy"]
    WP --> IP
    IP --> C["Caché de mapas de 3 km<br/>Temperatura, humedad, U y V"]
    Q["Pregunta en español o selección en el mapa"] --> R["Clasificador y decisión<br/>consultar, comparar o priorizar"]
    R --> CALC["Cálculo por celda y hora de Lima"]
    C --> CALC
    DEM["Elevación oficial de static.npz"] --> CALC
    CALC --> VIEW["Mapa, serie horaria y primeras celdas bajo 0 °C"]
```

El exportador aplica los pesos y la mezcla de V26h a `test.npz`, ordena las predicciones según los IDs de `sample_submission.csv` y verifica filas, valores y hashes. El visor carga los mismos pesos y coeficientes con `--modelo v26h` y aplica la inferencia a GFS actual.

El clasificador local y las reglas de consulta producen una decisión de un catálogo cerrado, siguiendo el enfoque de decisiones tipadas de Laya. Los cálculos consultan los mapas numéricos y la elevación oficial. El ajuste meteorológico y la interpretación de preguntas tienen pesos y entrenamientos independientes. [Proyecto Laya](https://github.com/NandhaKishorM/laya)

## MLX en Apple Silicon para checkpoints históricos

```bash
.venv/bin/python -m pip install mlx==0.32.5
.venv/bin/python -m app.servidor --motor mlx
```

Los comandos de esta sección usan el checkpoint histórico predeterminado. Puedes comparar sus motores con `.venv/bin/python -m train.medir --mlx` y los datos oficiales. V26h y V18 requieren NumPy en el visor.

## Historial de entrenamiento para Kaggle

El equipo ajustó los pesos con PyTorch. Esta sección conserva las variantes anteriores y los comandos para repetir sus experimentos. [Entrenamiento e inferencia en la guía](docs/GUIA_EQUIPO.md#dónde-se-usa-pytorch)

### Candidato v2 para probar en Kaggle

V2 logró **0,35719** en la validación temporal frente a **0,28897** del candidato enviado. El **0,37420** es el resultado público registrado del MLP. La tabla pública usa aproximadamente el 30 % de la prueba y la clasificación final usa el 70 % restante.

Ejecuta [candidato_v2.ipynb](train/candidato_v2.ipynb) o corre estos comandos desde la raíz con el entorno activado.

```bash
python -m train.mejorar
python -m app.servidor --pesos models/cordillera_v2.npz --puerto 8001
```

El primero genera `salidas/candidato_v2/submission_v2.csv` y sus pesos. El CSV tiene encabezado y 646 800 filas en el orden del archivo oficial. El segundo permite revisar V2 con GFS actual.

### Cordillera v3 · candidato de repunte

| Variante | Validación local, 16–30 de junio |
| --- | ---: |
| MLP espacial del primer envío | 0,28897 |
| V2 con características de Fourier | 0,35719 |
| V3 regional + espacial | **0,37859** |

V3 combina un **75 % de regresión regional** con un **25 % de CNN espacial**. Aprovecha temperatura, humedad y componentes del viento. Deriva el vapor y la rapidez del viento a partir de los datos oficiales. La CNN entrenada con PyTorch usa el relieve, la climatología y características aprendidas por celda. El [reporte](REPORTE_PRODUCTO.md#candidato-v3) muestra el RMSE por variable y la comparación en ambos bloques de junio.

```bash
python -m train.repuntar
python -m app.servidor --pesos models/cordillera_v3.npz --puerto 8002
```

El [notebook de v3](train/candidato_v3.ipynb) reproduce `salidas/candidato_v3/submission_v3.csv` y los pesos. El CSV tiene **646 800 filas** y encabezado `id,RH,T,U,V`. V3 obtuvo **0,44985** público. En un Mac Apple Silicon puedes añadir `--motor mlx` para acelerar la rama espacial. La regresión regional conserva el cálculo NumPy con el que se generó el CSV.

### Cordillera v4 · expertos por sector

La rama regional usa cuatro sectores solapados para ponderar más el GFS cercano a cada celda. Conserva el 25 % de contribución de la CNN espacial. Con las mismas entradas y la misma climatología de referencia que v3, v4 logró **0,35902 frente a 0,35230** en el corte de mayo y **0,38265 frente a 0,37859** en el de junio.

```bash
python -m train.sectorizar
python -m app.servidor --pesos models/cordillera_v4.npz --puerto 8003
```

El [notebook de v4](train/candidato_v4.ipynb) genera `salidas/candidato_v4/submission_v4.csv` y los pesos correspondientes. El pronóstico usa GFS real y el CSV usa exclusivamente los archivos oficiales del concurso. V4 obtuvo **0,45394** público. La [evaluación de v4](REPORTE_PRODUCTO.md#candidato-v4) documenta sus límites y la prueba de sensibilidad a semanas de entrenamiento más recientes.

### Candidatos v5 y v6 · ajuste final con los datos oficiales

V5 conserva la arquitectura de v4 y ajusta con las **2 935 horas de `train.npz`**. V6 vuelve a entrenar con esas mismas horas y especializa por sector las semejanzas meteorológicas de temperatura/humedad y del viento. `test.npz` aporta entradas de inferencia al final para crear el CSV.

La comparación temporal usa checkpoints entrenados **antes** de cada ventana evaluada. Kaggle solicita ocho horas cada día, a intervalos de tres horas en UTC. El visor conserva todos los pronósticos horarios.

| Validación en el horario del CSV | V4 | Arquitectura de v6, antes del ajuste final |
| --- | ---: | ---: |
| 16–30 de abril | 0,21160 | **0,21429** |
| 16–30 de mayo | 0,35449 | **0,35853** |
| 16–30 de junio | 0,38343 | **0,38681** |

```bash
python -m train.sectorizar --final-oficial
python -m train.sectorizar --final-oficial --canales
python -m app.servidor --pesos models/cordillera_v6.npz --puerto 8005
```

Los [notebooks de v5](train/candidato_v5.ipynb) y [v6](train/candidato_v6.ipynb) guardan la ejecución con los datos oficiales. Los CSV quedan en `salidas/candidato_v5/` y `salidas/candidato_v6/`. V6 obtuvo **0,48426** público. El equipo aún no confirmó el puntaje de v5.

### Cordillera v7 · aprender de errores en días apartados

V7 entrena el modelo regional antes de cada bloque y pronostica ese bloque sin haber visto sus observaciones WRF. Una regresión regularizada aprende parte del error con el relieve, la hora, la humedad, el viento y los cambios del GFS. La inferencia suma un cuarto de esa corrección al mapa combinado. Los ajustes están acotados a **5 puntos porcentuales en RH, 0,625 K en temperatura y 1 m/s por componente de viento**. [Evaluación y diagnóstico](REPORTE_PRODUCTO.md#candidato-v7)

```mermaid
flowchart LR
    G["GFS de 3 horas, ~27 km"] --> R["Expertos regionales · 75 %"]
    G --> E["CNN espacial · 25 %"]
    R --> M["Mapa combinado"]
    E --> M
    R --> C["Corrección según GFS, hora y relieve"]
    G --> C
    M --> F["RH, T, U, V · grilla de 3 km"]
    C -->|"25 % de la corrección acotada"| F
    F --> V["Visor con el candidato integrado"]
```

| Corte local en horas del CSV | V6 | V7 |
| --- | ---: | ---: |
| Desde el 16 de abril | 0,214290 | **0,216465** |
| Desde el 16 de mayo | 0,358531 | **0,359045** |
| Desde el 16 de junio | 0,386805 | **0,388894** |

```bash
python -m train.calibrar_residuos --validar 2024061600
python -m train.calibrar_residuos
python -m app.servidor --pesos models/cordillera_v7.npz --puerto 8006
```

El primer comando reentrena para el corte elegido y compara v6 y v7 con las mismas horas. El segundo reproduce el ajuste final con los **2 935 registros horarios oficiales**, igual que el [notebook v7](train/candidato_v7.ipynb). El CSV queda en `salidas/candidato_v7/submission_v7.csv`. V7 obtuvo **0,48548** público.

### Cordillera v8 · corrección del detalle local de GFS

La rama anclada interpola GFS a 3 km y calcula cuánto se aparta del promedio histórico para esa hora UTC. Durante el entrenamiento, los expertos regionales aprenden la diferencia entre WRF y ese cambio de GFS. Al pronosticar, recuperan el detalle local y la mezcla final incorpora más de esa corrección en temperatura. Ambas ramas comparten el cálculo de afinidades regionales. [Arquitectura y errores por variable](REPORTE_PRODUCTO.md#candidato-v8)

| Corte local en horas del CSV | V7 | V8 |
| --- | ---: | ---: |
| 16–30 de junio | 0,388894 | **0,391607** |
| 16–31 de mayo | 0,359045 | **0,363564** |
| 16–30 de abril | 0,216465 | **0,219965** |

```bash
python -m train.anclar --validar 2024061600
python -m train.anclar
python -m app.servidor --pesos models/cordillera_v8.npz --puerto 8008
```

El primer comando compara v7 y v8 en junio. El segundo reproduce el entrenamiento del [notebook v8](train/candidato_v8.ipynb) y genera `salidas/candidato_v8/submission_v8.csv`. El tercero sirve el mismo checkpoint con GFS actual. En Mac Apple Silicon añade `--motor mlx`. V8 obtuvo **0,48959** público.

### Cordillera v9 · similitud meteorológica entrenada con WRF

V9 aprende dos espacios vectoriales. Uno representa patrones de humedad y temperatura y el otro patrones de viento. Para cada hora consultada pondera los vectores históricos según su similitud y el ciclo horario. Los expertos por sector recuperan estimaciones del detalle de WRF y el ensamble toma un **15 %** de esa predicción junto a v8. El índice va dentro del checkpoint y usa exclusivamente el entrenamiento oficial. [Evaluación y diagnóstico de v9](REPORTE_PRODUCTO.md#candidato-v9)

```bash
python -m train.aprender_afinidad --validar 2024061600
python -m train.aprender_afinidad
python -m app.servidor --pesos models/cordillera_v9.npz --puerto 8009
```

El [notebook v9](train/candidato_v9.ipynb) reproduce el entrenamiento y el CSV `salidas/candidato_v9/submission_v9.csv`. V9 obtuvo **0,49199** público. El visor admite NumPy y MLX. Al elegir el envío final, registra su checkpoint en el visor y su flujo en `submission_notebook.ipynb`. [Registro de continuidad](CONTINUIDAD.md)

### Cordillera v10 · afinidad horaria

V10 da más peso a situaciones que ocurren en horas UTC cercanas. Usa una rama horaria comprimida para temperatura y la componente norte-sur del viento. Regula la contribución de la rama supervisada según la cantidad de historial. El [notebook v10](train/candidato_v10.ipynb) genera `salidas/candidato_v10/submission_v10.csv`. V10 obtuvo **0,49236** público. La [guía de arquitectura](docs/CONTEXTO_PROYECTO.md#aprendizaje-y-selección-de-expertos) registra los ensayos de selección de expertos y cómo reproducirlos. [Resultados locales](REPORTE_PRODUCTO.md#candidato-v10)

```bash
python -m train.afinar_horas --validar 2024061600
python -m train.afinar_horas
python -m app.servidor --pesos models/cordillera_v10.npz --puerto 8012
```

## Entrega del equipo

- [Reporte del producto](REPORTE_PRODUCTO.md), [lista de entrega](docs/GUIA_EQUIPO.md#entrega-y-fechas-en-hora-de-lima) y [auditoría de requisitos](docs/AUDITORIA_HACKATHON.md). [Guion del video pitch](docs/GUION_PITCH.md).
- [AGENTS.md](AGENTS.md) reúne las reglas y las comprobaciones para trabajar en el repositorio.
- [Contexto del proyecto](docs/CONTEXTO_PROYECTO.md) reúne la arquitectura, el protocolo de validación y los pasos de entrega para el equipo.
- [Starter de la plantilla](train/starter_notebook.ipynb) y [copia del notebook de Kaggle](train/starter-notebook.ipynb). [Sesión original en Kaggle](https://www.kaggle.com/code/danielmalcalpez/starter-notebook?cellIds=1&kernelSessionId=372736433)
- Proyecto creado desde la plantilla de DSC PUCP e IA-PUCP. [Repositorio oficial](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026)

### Cordillera v11 · viento norte-sur y temperatura por celda

V11 mejoró frente a v10 en **10 de 10 tramos** de validación temporal, incluidos los **6 de 6** usados en la comparación de calibradores. Pasó también el corte adicional del 23 de junio. Obtuvo **0,49273** público, **+0,00037** frente a v10. [Protocolo y SHA-256](CONTINUIDAD.md#candidato-v11)

```bash
python -m train.afinar_viento
python -m app.servidor --pesos models/cordillera_v11.npz --puerto 8014
```

El [notebook v11](train/candidato_v11.ipynb) reproduce `salidas/candidato_v11/submission_v11.csv`. El visor carga ese mismo checkpoint con NumPy o, en Apple Silicon, con `--motor mlx`.

### Candidatos v12, v13 y v14

V12, V13 y V14 se reproducen con los cuatro archivos oficiales de `data/`. Sus experimentos guardan cachés y resultados en `salidas/`. V17 MPS combina una corrección Ridge espacial para H0 con un RFF que aprende residuos de V10 para H>0 y se aplica sobre V14. Ganó 12/12 tramos de desarrollo ya usados para explorar la corrección. La diferencia entre la base que enseña el RFF y la base a la que se suma es un riesgo conocido. [Guía del flujo](docs/FLUJO_MODELO_Y_MEJORA.md)

En el backtest MPS, U3 al 15 % de V12 ganó **12/12** tramos frente a V11, con delta medio de **+0,004239**. El ensamble previsto de V13 ganó **12/12** frente a V12, con delta medio de **+0,002455**. Son resultados de validación temporal local. [Continuidad de V15](CONTINUIDAD.md#reanudación-con-codex--7-de-diciembre-de-2026)

```bash
python -m train.entrenar_v12
python -m train.entrenar_v13
python -m train.entrenar_v14
```

V14 requiere `salidas/candidato_v13/cordillera_v13.npz`. PyTorch detecta el dispositivo disponible: CUDA/ROCm, después Apple MPS y, como último recurso, CPU. Puedes fijarlo con `CORDILLERA_TORCH_DEVICE=cpu`, `cuda`, `rocm` o `mps`. Al iniciar muestra el dispositivo y la memoria que el backend expone. En MPS algunas operaciones no son deterministas; se permiten con advertencia, así que valida las métricas y no esperes reproducibilidad bit a bit. La selección todavía no ajusta el tamaño de lote según la memoria. El selector de expertos es un árbol binario de un nivel entrenado solo con ventanas anteriores. La lista enlazada mantiene esos registros en orden causal. El ajuste aprende correcciones supervisadas con WRF, no es aprendizaje por refuerzo convencional.

### Corrección causal v15

V15 ajusta árboles por canal con residuos de predicciones causales de V14. El backtest MPS ganó **1 de 12** tramos, empató 2 y perdió 9. El resultado quedó rechazado y no se generó `submission_v15.csv`. V14 conserva la mejor referencia. [Resultados y reproducción](CONTINUIDAD.md#resultado-del-backtest-v15-mps--7-de-diciembre-de-2026)

```bash
CORDILLERA_TORCH_DEVICE=mps python -m train.experimento_v12 --destino salidas/experimentos_v12_mps --familias u3 --incluir-adicional
CORDILLERA_TORCH_DEVICE=mps python -m train.experimento_v13 --cache-v12 salidas/experimentos_v12_mps/cache --destino salidas/experimentos_v13_mps --modo ensamble --incluir-adicional
CORDILLERA_TORCH_DEVICE=mps python -m train.experimento_v14 --cache-v12 salidas/experimentos_v12_mps/cache --cache-v13 salidas/experimentos_v13_mps/cache --destino salidas/experimentos_v14_mps --modo ensamble --incluir-adicional
CORDILLERA_TORCH_DEVICE=mps python -m train.entrenar_v13 --destino salidas/candidato_v13_mps
CORDILLERA_TORCH_DEVICE=mps python -m train.entrenar_v14 --base-v13 salidas/candidato_v13_mps/cordillera_v13.npz --destino salidas/candidato_v14_mps
python -m train.experimento_v15
python -m train.entrenar_v15
```

El último comando produce `salidas/candidato_v15_mps/submission_v15.csv` solo después de aprobar la validación y comprobar que el checkpoint V14 coincide con el usado en el backtest. El corte del 23 de junio usa únicamente registros anteriores a esa fecha.

### Dispositivos y pruebas de rendimiento

En las versiones históricas con soporte MLX, el M4 Pro ejecuta en GPU los rasgos espaciales del GFS, la CNN y el corrector neuronal. La búsqueda exacta de expertos usa NumPy. El selector del viento usa una máscara de altitud calculada al cargar los pesos. [Apple Core ML](https://developer.apple.com/documentation/coreml/mlcomputeunits)

Para reproducir exactamente una corrida histórica, fija `CORDILLERA_TORCH_DEVICE=cpu` y usa una carpeta de caché nueva si cambias de dispositivo. CUDA/ROCm, MPS y CPU entrenan con PyTorch; MLX sigue siendo una ruta aparte de inferencia, y el Neural Engine/otras NPU aún no tienen adaptador de entrenamiento. La selección automática comprueba disponibilidad, no estima si cada modelo cabe en la memoria libre. El hardware de entrenamiento probado aquí es el M4 Pro; CUDA/ROCm deben validarse en la máquina que los ejecute. [PyTorch CUDA](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_available.html) · [Instalación MLX](https://ml-explore.github.io/mlx/build/html/install.html)

La [skill Cordillera](.agents/skills/cordillera/SKILL.md) y el [registro de continuidad](CONTINUIDAD.md) indican cómo reproducir y evaluar la siguiente variante.

### Cordillera V16

V16 corrige el viento este-oeste por celda usando errores causales de V14 MPS. Ganó **10 de 12** tramos y empató dos. El delta local promedio fue **+0,000125**. [Validación y reproducibilidad](CONTINUIDAD.md#candidato-v16-mps)

```bash
python -m train.experimento_v16
python -m train.experimento_v16 --exportar
```

El [notebook V16](train/candidato_v16.ipynb) usa los cuatro archivos oficiales, las cachés causales de V12–V14 y el checkpoint V14 MPS. El CSV de 646 800 filas se guarda en `salidas/candidato_v16_mps/`. El equipo reporta **0,50315** público en Kaggle. [Continuidad](CONTINUIDAD.md#estado-de-kaggle-registrado-por-el-equipo)

### Estado de V17 y siguiente mejora

V17 es una corrección de salida, no un reentrenamiento integral de V14. Para H0 predice con Ridge y U5; para H>0 aprende residuos contra V10 y los suma a V14. La próxima comparación debería aprender `WRF − V14` con predicciones causales *out-of-fold* de V14 y reservar fechas no usadas para ajustar el corrector. Diagnostica RH, T, U y V por separado, con extremos de humedad y viento: una mejora promedio no basta si oculta regresiones.

El exportador respeta los IDs oficiales y verifica las 646 800 filas. El último GFS de entrenamiento es `2024063023` y el test empieza en `2024070200`. En el primer timestamp del CSV, `ventanas()` rellena con la hora actual las entradas previas que faltan. Su impacto en el puntaje está pendiente de medir. [Registro de V17](CONTINUIDAD.md#candidato-v17-mps--7-de-diciembre-de-2026) · [Guía de flujo](docs/FLUJO_MODELO_Y_MEJORA.md)

## Referencia de la data

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

## Licencia

Código bajo licencia [MIT](LICENSE). La data de la competencia no se redistribuye: se descarga de Kaggle y solo se usa con fines académicos no comerciales.
