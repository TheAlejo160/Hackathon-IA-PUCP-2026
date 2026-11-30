# Continuidad de Cordillera

Actualización: 30 de noviembre de 2026, Lima. Este archivo se puede editar al cerrar cada tanda de experimentos.

## Estado confirmado

| Archivo enviado | Puntaje público |
| --- | ---: |
| `submission.csv` | 0,37420 |
| `submission_v2.csv` | 0,42730 |
| `submission_v3.csv` | 0,44985 |
| `submission_v4.csv` | 0,45394 |

La captura del equipo confirma los cuatro nombres y puntajes. El referente público informado es **0,53031**. La brecha observada es **0,07637**. El resultado privado queda pendiente. El último candidato confirmado se reproduce con `train/candidato_v4.ipynb`. Su checkpoint es `models/cordillera_v4.npz` y su CSV local está en `salidas/candidato_v4/`.

## Candidatos y pruebas

- Se comprobó que los **264 tiempos evaluados** del CSV son cada tres horas UTC, a las 00, 03, 06, 09, 12, 15, 18 y 21. El archivo pide las 2 450 celdas por hora. Se conserva la inferencia para cada hora del visor.
- El protocolo actual exige ajustar antes del 16 de junio. Comparar en mayo y junio sin usar observaciones posteriores al corte respectivo. El propietario autorizó un candidato separado con todo el entrenamiento oficial. V5 conserva la arquitectura congelada de v4 y vuelve a ajustar sus pesos. La validación se toma del modelo que dejó esas fechas fuera.
- V5 fue ajustada con las **2 935 horas oficiales hasta el 30 de junio** conservando la arquitectura de v4. Pesos y CSV en `salidas/candidato_v5/`. El exportador falló inicialmente al reducir timestamps Unicode con NumPy. Se corrigió el chequeo de fechas y se regeneró el CSV del checkpoint ya entrenado. El notebook se ejecutó completo y reprodujo los pesos y el CSV byte por byte.
- Se probaron 18 configuraciones de regularización, hora, recencia y ponderación de horas evaluadas con 3 pesos de la CNN en dos cortes. Dar peso 4 a las horas evaluadas mejoró junio y empeoró mayo. Se mantiene el entrenamiento que cubre las horas del visor.
- Los expertos separados de termodinámica y viento mejoraron ambos cortes en la exploración. V6 mejoró los cortes de abril, mayo y junio en el horario evaluado. Puntajes de v4 frente a la arquitectura de v6: abril 0,21160 → 0,21429, mayo 0,35449 → 0,35853, junio 0,38343 → 0,38681. El notebook v6 terminó y dejó los artefactos en `salidas/candidato_v6/`. Una segunda ejecución por CLI reprodujo el CSV y los pesos byte por byte. No hay resultados públicos de v5 o v6 todavía.

| Modelo | SHA-256 del checkpoint | SHA-256 del CSV |
| --- | --- | --- |
| v5 | `77c5b93f394053ca1189304f14c75772f60020c16da8e5eeff965f9089c7cdda` | `c4961a2d8b9209cbf7bfc0d6af46a8e9666730a384bde81fb69bfccbbaea7fcc` |
| v6 | `7b91912ac148a05c6aa8b8d4e58761d37c77e5bc48c31d6ebcc56615f3413ab3` | `02c83c01aec222f8e342e024d9b22a1d914a75f8351b47be3d73ee0b1e2dbdca` |

- CSV v4, v5 y v6 verificados con **646 800 filas**, orden e IDs exactos, sin duplicados y con magnitudes finitas. En NumPy/MLX ambas variantes difieren como máximo en 0,0000305. Los visores v5 y v6 usan el GFS y el checkpoint correspondientes en los puertos 8004 y 8005.
- Con 10 % restante de la ventana corta se programó el recordatorio **Retomar Cordillera** para las **08:10 en Lima**, después del reinicio estimado para las 08:01. La tarea puede retomarse leyendo este archivo. Kaggle sigue pendiente.
- La creación del CSV y el entrenamiento usan solo `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` oficiales según el rol de cada archivo. El LLM y otras fuentes pertenecen al producto. La selección final de envíos y su publicación requieren autorización del propietario.

## Cómo retomar

1. Leer `AGENTS.md` y `REPORTE_PRODUCTO.md`. Ejecutar desde la raíz del repo en el entorno de Python 3.13.
2. Registrar primero el puntaje público de v6 si el equipo elige enviarlo. V5 permite aislar el efecto del ajuste con todo el historial oficial. Mantener v4 como respaldo confirmado. Evaluar en la métrica de la competencia, con el mismo denominador de climatología por corte y las horas UTC realmente puntuadas.
3. Para otra variante, priorizar el error de humedad por altitud y saturación. Las pruebas de peso fuerte por hora se descartaron por falta de consistencia entre mayo y junio. Reproducir el notebook, validar las 646 800 filas e IDs contra `sample_submission.csv`, registrar hashes y comprobar el mismo checkpoint en el visor. Documentar el puntaje de Kaggle solo cuando haya evidencia del envío.
4. Mantener este archivo actualizado antes de una pausa. El cupo de Codex es compartido por cuenta. Los procesos locales no publican en Kaggle.
