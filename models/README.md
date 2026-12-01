# Pesos del modelo

`cordillera.npz` contiene pesos de Cordillera, normalización GFS y estadísticas de climatología del tramo de entrenamiento. El notebook y el producto usan este mismo archivo. El visor lee aparte el `static.npz` oficial para la geometría y el relieve.

Para regenerar los pesos y producir el CSV, ejecuta [submission_notebook.ipynb](../train/submission_notebook.ipynb). Guarda el hash que imprime el notebook junto al registro de cada envío de Kaggle.

`cordillera_v2.npz` contiene el candidato de regresión de Fourier reproducible con
[el notebook de v2](../train/candidato_v2.ipynb). Para usarlo en el visor, pásalo con
`python -m app.servidor --pesos models/cordillera_v2.npz --puerto 8001`.

`cordillera_v3.npz` contiene los parámetros de la CNN, el estado de la regresión
regional y sus representaciones reducidas. Se genera con
[el notebook v3](../train/candidato_v3.ipynb). El CSV candidato se conserva en
`salidas/candidato_v3/submission_v3.csv`.

`cordillera_v4.npz` agrega cuatro expertos regionales a la arquitectura de v3.
El [notebook v4](../train/candidato_v4.ipynb) reproduce el checkpoint y el CSV.

`cordillera_v5.npz` vuelve a ajustar el modelo de v4 con todo `train.npz` oficial.
`cordillera_v6.npz` usa expertos termodinámicos y de viento por sector con el mismo periodo.
Los [notebooks de v5](../train/candidato_v5.ipynb) y [v6](../train/candidato_v6.ipynb) reproducen los CSV.

`cordillera_v7.npz` añade una corrección aprendida de errores en ventanas excluidas del ajuste. El [notebook v7](../train/candidato_v7.ipynb) reproduce los pesos y el CSV desde los cuatro archivos oficiales.

`cordillera_v8.npz` añade una rama que ajusta el detalle de WRF a los cambios locales de GFS. El [notebook v8](../train/candidato_v8.ipynb) reproduce el checkpoint y el CSV con los datos oficiales.

`cordillera_v9.npz` añade vectores GFS supervisados con WRF y una mezcla regional por similitud. El [notebook v9](../train/candidato_v9.ipynb) reproduce el checkpoint y el CSV.

`cordillera_v10.npz` añade un experto horario comprimido para temperatura y viento norte-sur. El [notebook v10](../train/candidato_v10.ipynb) reproduce el checkpoint y el CSV.
