# Hackathon IA PUCP 2026

Proyecto de equipo para convertir pronósticos GFS de aproximadamente 27 km en mapas de humedad, temperatura y viento de 3 km para la Cordillera Blanca. El reto combina un modelo reproducible en Kaggle con un producto que use esos mismos pesos y ayude a un usuario a tomar una decisión.

El repositorio de trabajo pertenece a [@TheAlejo160](https://github.com/TheAlejo160). El producto, los integrantes del equipo y el video se documentarán una vez confirmados.

## Primer arranque

1. Descarga los cuatro archivos oficiales de la competencia y colócalos en [`data/`](data/README.md). Si abriste la copia local preparada para el equipo, los archivos ya están en esa carpeta. [Datos de la competencia](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data)
2. Desde la raíz del repositorio, instala las dependencias y abre el notebook oficial. El arranque se comprobó con Python 3.13.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   jupyter notebook train/starter_notebook.ipynb
   ```

3. Ejecuta todas las celdas. El notebook guarda `submission.csv` en su directorio de ejecución y `models/modelo.pt` en el repositorio. En Kaggle, adjunta los cuatro archivos de la competencia y activa la GPU T4 para entrenar si está disponible.

## Starter de Kaggle

La [copia del notebook de Kaggle](train/starter-notebook.ipynb) conserva las celdas del archivo descargado. Para trabajar desde esta carpeta, abre `train/starter_notebook.ipynb` de la plantilla, que busca los datos en `data/` y exporta los pesos. [Abrir la sesión original en Kaggle](https://www.kaggle.com/code/danielmalcalpez/starter-notebook?cellIds=1&kernelSessionId=372736433)

## Ejemplo de producto

```bash
python app/ejemplo_producto.py
```

El ejemplo oficial descarga GFS de Open-Meteo y guarda un mapa en `app/salidas/alerta_heladas.png`. Genera la predicción por interpolación y corrección de altura. Para la entrega, el producto deberá cargar los pesos y usar el preprocesamiento del modelo seleccionado en Kaggle.

## Documentación

- [Guía del equipo](docs/GUIA_EQUIPO.md) con el análisis de los materiales, el acceso a GitHub, el flujo de Kaggle y la lista de entrega.
- [Reporte del producto](REPORTE_PRODUCTO.md) con las seis preguntas de la plantilla que debe completar el equipo.
- [Notebook de partida](train/starter_notebook.ipynb) y [adaptador de GFS](app/gfs_forecast.py) de la plantilla oficial del DSC PUCP e IA-PUCP. [Repositorio de origen](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026)
