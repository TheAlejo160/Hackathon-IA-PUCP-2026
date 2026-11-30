# Pesos del modelo

`cordillera.npz` contiene pesos de Cordillera, normalización GFS y estadísticas de climatología del tramo de entrenamiento. El notebook y el producto usan este mismo archivo. El visor lee aparte el `static.npz` oficial para la geometría y el relieve.

Para regenerar los pesos y producir el CSV, ejecuta [submission_notebook.ipynb](../train/submission_notebook.ipynb). Guarda el hash que imprime el notebook junto al registro de cada envío de Kaggle.

`cordillera_v2.npz` contiene el candidato de regresión de Fourier reproducible con
[el notebook de v2](../train/candidato_v2.ipynb). Para usarlo en el visor, pásalo con
`python -m app.servidor --pesos models/cordillera_v2.npz --puerto 8001`.
