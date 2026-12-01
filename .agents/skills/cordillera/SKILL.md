---
name: cordillera
description: Reproduce, validates, and improves Cordillera for Hackathon IA PUCP 2026 using causal GFS-to-WRF backtests, official Kaggle CSV export, and NumPy/MLX parity. Use for model experiments, forecast regressions, or competition handoff in this repo.
---

# Cordillera

Lee [AGENTS.md](../../../AGENTS.md), [CONTINUIDAD.md](../../../CONTINUIDAD.md) y [contexto del proyecto](../../../docs/CONTEXTO_PROYECTO.md) para identificar el checkpoint y el mejor resultado confirmado. Obtén los cuatro archivos oficiales en `data/`. Consulta el protocolo y las restricciones de publicación en AGENTS.md.

## Entrenamiento y validación

1. Conserva el mejor checkpoint público como referencia. Reutiliza sus predicciones causales para diagnosticar errores por variable, hora y régimen. Calcula RMSE y sesgo firmado para RH menor de 30 %, RH de 90 % o más y viento WRF de 8 m/s o más.
2. Para aprender residuos, usa predicciones de cada bloque generadas por un modelo que entrenó antes de ese bloque. Ajusta calibradores y selectores solo con bloques anteriores al que evalúas. Evalúa las horas UTC cada tres horas y el conjunto horario completo. Expón pérdidas por tramo y por canal, aun si mejora el promedio.
3. Conserva el corte del 16 de junio. Un corte posterior que comparte fechas con otro control ofrece una medición complementaria. Registra esa superposición. Reajusta con todo el entrenamiento oficial después de elegir la arquitectura. Usa `test.npz` al inferir el CSV y nunca como fuente de etiquetas.
4. Verifica 646 800 filas, encabezado `id,RH,T,U,V`, IDs exactos en el orden oficial, variables finitas y RH entre 0 y 100. Registra SHA-256 de CSV y pesos. Publica el checkpoint y el notebook en el repo privado autorizado. El líder gestiona envíos a Kaggle.

## Comandos y alcance

- `python -m train.afinar_viento` reproduce v11 con los pesos v10 y datos oficiales. El notebook `train/candidato_v11.ipynb` conserva una ejecución verificada.
- `python -m unittest discover -s tests` prueba el modelo y las consultas.
- `python -m train.medir --mlx --pesos models/cordillera_v11.npz` mide 24 mapas y verifica paridad con NumPy en Mac. Para reportar una mejora de rendimiento, compara por pares en el mismo equipo y añade el máximo de error numérico de 792 mapas.
- `python -m app.servidor --pesos models/cordillera_v11.npz --motor mlx` prueba el producto con el checkpoint del envío. En Windows usa NumPy. El iPad accede al visor por la red. En Apple Silicon MLX ejecuta la CNN en la GPU. Usa CPU para reproducir pesos existentes y documenta el dispositivo de cada entrenamiento.
- Usa una carpeta de caché distinta cuando cambien los datos, la base o el dispositivo del entrenamiento. Solo reutiliza artefactos cuya procedencia puedas verificar.
