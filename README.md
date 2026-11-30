# Cordillera

Pronóstico de 3 km para agricultores y técnicos del Callejón de Huaylas. Elige una celda y pregunta por heladas, temperatura, viento o humedad. El visor muestra el valor pedido, el mapa y el pronóstico hora a hora en Lima.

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

Abre [Cordillera en localhost](http://127.0.0.1:8000). Si falta un pronóstico vigente, la primera consulta espera el GFS y calcula hasta 24 horas. Con un pronóstico guardado, puedes seguir consultando mientras el servidor lo renueva. El visor incorpora la nueva descarga sin recargar la página.

**iPad**

Inicia el servidor en el Mac o PC con `--host 0.0.0.0`. Con los dos equipos en la misma red, abre `http://IP-DEL-SERVIDOR:8000` en Safari. La inferencia se ejecuta en el servidor.

## Qué puedes preguntar

- «¿Cuál será el viento mínimo?» y después «¿y el máximo?». La segunda pregunta conserva la variable y el periodo de la primera.
- «Humedad máxima entre las 9:00 y las 12:00» o «temperatura promedio de las próximas 6 horas».
- «¿Superará el viento los 20 km/h?» o «¿habrá helada esta madrugada?». La señal de helada usa la temperatura prevista por debajo de 0 °C.
- «¿Qué temperatura habrá dentro de cuatro horas?» o «¿en qué zona habrá menos viento?». En la segunda consulta, el mapa selecciona la celda donde ocurre el mínimo regional.
- «Temperatura media y viento máximo durante las próximas tres horas». Indica la operación de cada variable. El visor muestra ambos valores y dibuja la primera variable en el mapa.

Arrastra el marcador o usa las flechas con el mapa enfocado. El valor de la celda se lee del mapa ya cargado durante el movimiento. Al soltar, el visor actualiza la serie horaria. Con **Variable** y **Vista del mapa** puedes cambiar entre mínimo, máximo, promedio y una hora disponible.

El clasificador entrenado en español reconoce la variable. El servidor calcula los valores sobre las horas de Cordillera. Para regenerar el clasificador del visor, ejecuta `python -m train.entrenar_consultas`. Ejecuta `python -m unittest discover -s tests -v` para comprobar consultas, cálculos y caché.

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

El CSV es un candidato reproducible. Su *skill score* local es **0,2890**, con corte desde el 16 de junio de 2024. En el leaderboard público de Kaggle ese envío marcó **0,37420**. El puntaje privado se conoce al cierre.

### Candidato v2 para probar en Kaggle

V2 logró **0,35719** en la validación temporal frente a **0,28897** del candidato enviado. El **0,37420** es el resultado público registrado del MLP. La tabla pública usa aproximadamente el 30 % de la prueba y la clasificación final usa el 70 % restante.

Ejecuta [candidato_v2.ipynb](train/candidato_v2.ipynb) o corre estos comandos desde la raíz con el entorno activado.

```bash
python -m train.mejorar
python -m app.servidor --pesos models/cordillera_v2.npz --puerto 8001
```

El primero genera `salidas/candidato_v2/submission_v2.csv` y sus pesos. El CSV tiene encabezado y 646 800 filas en el orden del archivo oficial. El segundo permite revisar la v2 con GFS actual. El arranque habitual en el puerto 8000 usa los pesos del envío que obtuvo 0,37420.

## Entrega del equipo

- Equipo **Machine Unlearning**. Líder: Rodrigo Apcho ([@TheAlejo160](https://github.com/TheAlejo160)). Integrantes: Joaquin Cárdenas, Juan Bernedo y Leonardo Becerra.
- [Reporte del producto](REPORTE_PRODUCTO.md) y [guía del equipo](docs/GUIA_EQUIPO.md). Video pitch pendiente.
- [AGENTS.md](AGENTS.md) reúne las reglas y las comprobaciones para trabajar en el repositorio.
- [Starter de la plantilla](train/starter_notebook.ipynb) y [copia del notebook de Kaggle](train/starter-notebook.ipynb). [Sesión original en Kaggle](https://www.kaggle.com/code/danielmalcalpez/starter-notebook?cellIds=1&kernelSessionId=372736433)
- Proyecto creado desde la plantilla de DSC PUCP e IA-PUCP. [Repositorio oficial](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026)
