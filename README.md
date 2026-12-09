# Cordillera

Cordillera convierte el pronóstico global GFS de unos 27 km en mapas de 3 km para el Callejón de Huaylas. Los agricultores y técnicos agrícolas pueden comparar las celdas donde se ubican sus parcelas y decidir cuál revisar primero y a qué hora de Lima si se prevén heladas, aire seco o viento fuerte.

Video pitch: [enlace de YouTube]

## Integrantes

**Machine Unlearning**, equipo de la Hackathon IA PUCP 2026.

- Rodrigo Apcho, líder ([@TheAlejo160](https://github.com/TheAlejo160)).
- Joaquin Cárdenas.
- Juan Bernedo.
- Leonardo Becerra.

## Resultados

Seleccionamos **V30 (0,51058)** y **V31 (0,51054)** como envíos finales en Kaggle. El visor usa **V32 (0,51053)**, que aplica la misma técnica de corrección de sesgo sobre una mezcla que podemos ejecutar en vivo. [Captura de la selección de envíos](docs/evidencia/kaggle_finales_2026-12-08.png)

| Candidato | Puntaje público de Kaggle |
| --- | ---: |
| V1 | 0,37420 |
| V2 | 0,42730 |
| V4 | 0,45394 |
| V9 | 0,49199 |
| V12 | 0,49718 |
| V14 | 0,50378 |
| V17 | 0,50664 |
| V18 | 0,50886 |
| V26h | 0,51017 |
| V30 | 0,51058 |
| V31 | 0,51054 |
| V32 | 0,51053 |
| V33 | 0,51046 |

La tabla pública usa alrededor del 30 % de los días de prueba. La clasificación final la decide la parte privada. Estos son puntajes públicos registrados por el equipo. [Resultados y evidencia por envío](CONTINUIDAD.md#estado-de-kaggle-registrado-por-el-equipo)

## Cómo funciona el visor

Open-Meteo entrega el GFS actual, con un nuevo ciclo cada seis horas. Cuando vence la caché, el servidor busca una actualización en segundo plano. Usa el mismo predictor meteorológico que generó el CSV de V32 para obtener mapas horarios de humedad relativa, temperatura y las dos componentes del viento. Conserva las horas vigentes del ciclo anterior si falla la descarga.

Elige una celda en el mapa para ver su tabla por hora o pregunta en español «¿cuál será el viento máximo?» o «¿qué parcelas conviene revisar primero por helada mañana?». El servidor interpreta la pregunta y calcula la respuesta sobre los mapas. El navegador actualiza los resultados sin recargar la página. [Consultas en español](app/consultas.py)

## Arquitectura del modelo

Las ramas de V14 estiman el detalle que se pierde en la grilla de GFS. V17 ajusta la salida según la hora UTC y V18 promedia tres semillas por rama. Sobre esa base, ajustamos la mezcla por canal y grupo horario con bloques anteriores, y luego restamos parte del sesgo que se repite en cada celda. [Arquitectura, validación y ruta de inferencia](docs/ARQUITECTURA.md)

```mermaid
flowchart TD
    G["GFS t-2, t-1, t y relieve"] --> A["V14: ramas U2–U5 y M1"]
    A --> B["V17: Ridge a las 00 UTC y RFF en las otras horas"]
    B --> C["V18: promedio de tres semillas por rama"]
    C --> D["Miembros: U4 geográfica, U5 ancha y U5 vectorial"]
    D --> E["Mezcla rodante por canal y grupo UTC (train/apilar.py)"]
    E --> F["Sesgo por celda suavizado (train/sesgo_suave.py)"]
    F --> K["CSV: V30 y V31 sobre V27g2"]
    F --> V["CSV y visor: V32 sobre V26h"]
```

## Estructura del repositorio

```text
app/                          Servidor, descarga de GFS, inferencia y consultas
├── web/                      Mapa, selección de celda y tabla horaria en el navegador
├── servidor.py               Arranque local y caché del pronóstico
└── modelo_v17.py             Inferencia NumPy del ensamble y las correcciones
data/                         Instrucciones para descargar los cuatro archivos oficiales
train/                        Entrenamiento, validación y exportación de CSV
├── exploracion/              Experimentos de diagnóstico y correcciones
├── submission_notebook.ipynb Cuaderno de los envíos finales y de la variante del visor
├── apilar.py                 Mezcla de miembros por canal y grupo UTC
└── sesgo_suave.py            Corrección de sesgo suavizada por celda
models/                       Pesos históricos y del clasificador de consultas
docs/                         Arquitectura, historial, guía y evidencia
salidas/                      Artefactos generados, con excepciones JSON y NPZ en .gitignore
tests/                        Pruebas de inferencia, servidor y consultas
video/                        Fuentes, guion y capturas del pitch
REPORTE_PRODUCTO.md            Respuestas a las seis preguntas de la entrega
CONTINUIDAD.md                 Resultados, comandos y hashes de los candidatos
requirements.txt              Dependencias de entrenamiento y exportación
requirements-app.txt          Dependencias del visor
LICENSE                       Licencia MIT del código
```

<a id="arranque-local"></a>

## Ejecución local

El producto se ejecuta en local. El visor usa NumPy y necesita conexión a internet para descargar el GFS actual de Open-Meteo.

Clona o descarga el repositorio, abre una terminal en su raíz e instala Python 3.13. Descarga `static.npz` de la pestaña **Data** de la competencia en Kaggle y guárdalo en `data/static.npz`. [Instrucciones para obtener los datos oficiales](data/README.md)

### Pesos del visor

1. Descarga los artefactos de V18. Extrae `cordillera-v18-pesos.tar.gz` dentro de `salidas/candidato_v18_mps/` para que `estados/` quede allí y guarda `verificacion_v18.json` en esa misma carpeta. Coloca el checkpoint V14 MPS en `salidas/candidato_v14_mps/cordillera_v14.npz` y la corrección V17 en `salidas/candidato_v17_mps/correccion_v17.npz`. Si un archivo del release lleva el prefijo de su carpeta seguido de `__`, quita ese prefijo al guardarlo. Los pesos V10 y V11 ya están en `models/`. [Release de artefactos hasta V18](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/artefactos-2026-12-08)
2. Para V32, descarga del mismo release `cordillera-finales-v30-v32.tar.gz` (SHA-256 `c56ce2cb0a533f75e219ccbd5058f4fc631080bc3b7fb6db8d7f185ec0d817da`) y extráelo en la raíz del repositorio con `tar -xzf cordillera-finales-v30-v32.tar.gz`. Trae los estados de U4 geográfica y U5 ancha en `salidas/candidato_v25_mps/estados/`, `verificacion_v25.json`, `verificacion_v26h.json` y los CSV, verificaciones y mapas de sesgo de V30, V31 y V32. [Release de artefactos](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/artefactos-2026-12-08)
3. El mapa de sesgo de V32 está en `salidas/candidato_v32_mps/sesgo_v32.npz`. [Mapa de sesgo](salidas/candidato_v32_mps/sesgo_v32.npz)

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

### MLX en Apple Silicon para checkpoints históricos

```bash
.venv/bin/python -m pip install mlx==0.32.5
.venv/bin/python -m app.servidor --motor mlx
```

Los comandos de esta sección usan el checkpoint histórico predeterminado. Puedes comparar sus motores con `.venv/bin/python -m train.medir --mlx` y los datos oficiales. V32, V26h y V18 requieren NumPy en el visor.

## Reproducibilidad

Coloca `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `data/`. Para Kaggle usamos exclusivamente esos archivos para ajustar, validar y predecir. Instala las dependencias de entrenamiento con `python -m pip install -r requirements.txt` en el entorno de Python 3.13. [Carpeta de datos](data/README.md) · [Dependencias](requirements.txt)

Abre `train/submission_notebook.ipynb` con `python -m jupyter notebook train/submission_notebook.ipynb` y ejecuta las celdas en orden. El cuaderno reutiliza los CSV presentes y reconstruye los que falten si están disponibles los artefactos requeridos. Verifica el SHA-256 de V26h, V27g2, V29c, V30, V31, V32 y V33, además de las 646 800 filas, el encabezado `id,RH,T,U,V`, los IDs en orden, la finitud y el rango de RH. Las salidas guardadas muestran las siete verificaciones de SHA-256. El cuaderno parte de estados entrenados y cachés causales. El reentrenamiento completo desde cero va por los scripts de `train/`. [Cuaderno de los envíos finales](train/submission_notebook.ipynb)

Para exportar V26h, el primer comando genera los estados y el manifiesto de V25 si faltan (requiere MPS). El segundo reutiliza la mezcla registrada en `resultados_v26h.json`. [Resultado causal de V26h](salidas/experimentos_v26h_mps/resultados_v26h.json)

```bash
python -m train.exportar_v25_autorizado
python -m train.exportar_v26_autorizado --experimento v26h
```

Para ejecutar estas correcciones desde la raíz, prepara las cachés causales de los miembros. V30 y V31 también requieren el CSV de V27g2, cuya reconstrucción usa los mapas de prueba de U5 vectorial en `salidas/miembros_mps/test/`. V32 usa los estados de V26h y genera también el mapa de sesgo que carga el visor. Ejecuta los exportadores en una copia aparte si ya tienes CSV que quieres conservar. [Comandos, métricas y hashes](CONTINUIDAD.md#ciclo-posterior-a-v18--control-causal-y-viento)

```bash
python -m train.sesgo_suave
python -m train.sesgo_suave --sigma 2 2 6 3 --lam 0 0.25 0.35 0.35 --nombre v31
python -m train.sesgo_suave --base v26h --nombre v32
```

El corte principal es el **16 de junio de 2024 a las 00:00 UTC**. En la evaluación por origen rodante, cada bloque se pronostica con ajustes previos y la mezcla se estima con bloques anteriores sin solape. El criterio de promoción exige superar el margen por tramo, respetar los límites de regresión por canal y régimen y confirmar la mejora en un periodo reservado. Los ensayos de sesgo de V30 y V31 corresponden a desarrollo. [Protocolo causal](docs/ARQUITECTURA.md#validación-causal) · [Registro de decisiones](CONTINUIDAD.md)

Con los pesos de V18 en sus rutas, `python -m jupyter notebook train/candidato_v18.ipynb` permite reconstruir y verificar su CSV. Para comprobar consultas, cálculos y caché, ejecuta `python -m unittest discover -s tests -v`. [Cuaderno de V18](train/candidato_v18.ipynb) · [Cuaderno histórico de V17](train/envio_v17.ipynb) · [SHA-256 históricos](docs/HISTORIAL_CANDIDATOS.md#sha-256-registrados-antes-de-los-envíos-finales)

## Reglas y uso de datos

Descarga los archivos de la competencia desde Kaggle y úsalos con fines académicos no comerciales. Los archivos originales, los CSV de predicción y las cachés de entrenamiento quedan fuera del repositorio. El visor obtiene GFS actual de Open-Meteo y usa `static.npz` para el relieve de la grilla. El clasificador de preguntas se entrena por separado con ejemplos en español escritos para el producto. [Reglas del reto](docs/GUIA_EQUIPO.md)

## Licencia

El código se publica bajo licencia [MIT](LICENSE).

## Referencia de la data

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143

## Documentación adicional

- [Reporte del producto](REPORTE_PRODUCTO.md)
- [Continuidad de los experimentos](CONTINUIDAD.md)
- [Arquitectura](docs/ARQUITECTURA.md)
- [Historial de candidatos](docs/HISTORIAL_CANDIDATOS.md)
- [Flujo del modelo y reglas para mejorarlo](docs/FLUJO_MODELO_Y_MEJORA.md)
- [Guía del equipo y lista de entrega](docs/GUIA_EQUIPO.md)
