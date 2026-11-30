# Cordillera

Pronóstico de 3 km para agricultores y técnicos del Callejón de Huaylas. Elige una celda y pregunta por heladas, temperatura, viento o humedad. El visor muestra el valor más relevante, la hora en Lima y el pronóstico hora a hora.

## Arranque local

Coloca el archivo oficial `static.npz` en `data/`. El visor carga los pesos incluidos en `models/cordillera.npz` y obtiene el GFS actual de Open-Meteo.

**macOS o Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m app.servidor
```

**Windows (PowerShell con Python 3.13)**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.venv\Scripts\python.exe -m app.servidor
```

Abre [Cordillera en localhost](http://127.0.0.1:8000). La primera consulta obtiene el GFS y predice las próximas 24 horas. Las consultas siguientes aprovechan el pronóstico guardado.

**iPad**

Inicia el servidor en el Mac o PC con `--host 0.0.0.0`. Con los dos equipos en la misma red, abre `http://IP-DEL-SERVIDOR:8000` en Safari. La inferencia se ejecuta en el servidor.

## MLX en Apple Silicon

```bash
.venv/bin/python -m pip install mlx==0.32.5
.venv/bin/python -m app.servidor --motor mlx
```

MLX y NumPy cargan los mismos pesos. Para comparar tiempos y verificar la equivalencia numérica, ejecuta `.venv/bin/python -m train.medir --mlx` con los datos oficiales.

## Entrenamiento para Kaggle

El entrenamiento del candidato usa **PyTorch** para ajustar los pesos. El visor ejecuta esos pesos con NumPy o MLX. [Entrenamiento e inferencia en la guía](docs/GUIA_EQUIPO.md#dónde-se-usa-pytorch)

1. Coloca los [cuatro archivos oficiales](data/README.md) juntos en `data/`.
2. Con Python 3.13, instala `requirements.txt` en un entorno virtual y abre [submission_notebook.ipynb](train/submission_notebook.ipynb).
3. Ejecuta todas las celdas. Se generan `train/submission.csv` y `models/cordillera.npz`. El notebook verifica el orden de los 646 800 IDs y registra los SHA-256. En Kaggle o Colab, asigna `PUCP_REPO` a la raíz de una copia completa del repo, `PUCP_DATOS` a la carpeta con los datos oficiales y `PUCP_SALIDA` a una carpeta con permisos de escritura.

El CSV es un candidato reproducible. Su *skill score* local es **0,2890**, con corte desde el 16 de junio de 2024. El puntaje de Kaggle queda pendiente.

## Entrega del equipo

- Responsable del repositorio: [@TheAlejo160](https://github.com/TheAlejo160). El nombre registrado y la lista final de integrantes quedan pendientes.
- [Reporte del producto](REPORTE_PRODUCTO.md) y [guía del equipo](docs/GUIA_EQUIPO.md). Video pitch pendiente.
- [AGENTS.md](AGENTS.md) reúne las reglas y las comprobaciones para trabajar en el repositorio.
- [Starter de la plantilla](train/starter_notebook.ipynb) y [copia del notebook de Kaggle](train/starter-notebook.ipynb). [Sesión original en Kaggle](https://www.kaggle.com/code/danielmalcalpez/starter-notebook?cellIds=1&kernelSessionId=372736433)
- Proyecto creado desde la plantilla de DSC PUCP e IA-PUCP. [Repositorio oficial](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026)
