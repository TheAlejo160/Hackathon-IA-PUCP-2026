# Salidas y progreso de Cordillera

Actualización del 8 de diciembre de 2026, Lima. [Historial desde V1](../CONTINUIDAD.md) · [Pesos publicados hasta V18](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/artefactos-2026-12-08).

| Medición | V17 | V18 |
| --- | ---: | ---: |
| Kaggle público, informado por el equipo | 0,50664 | 0,50886 |
| Corte causal del 16 de junio, horario del CSV | 0,40500141 | 0,40646102 |
| Corte causal del 16 de junio, tramo de control | 0,42655527 | 0,42675683 |
| Corte causal del 16 de junio, todas las horas | 0,40047321 | 0,40206197 |

La comparación local aplica la corrección V17 a ambos controles y usa la U5 correspondiente a cada ensamble. Los datos de ajuste son anteriores al corte. La mejora del tramo de control (**+0,00020156**) queda bajo el margen **+0,0005**. Estas ventanas se usaron durante el desarrollo.

- **CSV de V18 en local** · `salidas/candidato_v18_mps/submission_v18.csv`, 646 800 filas y SHA-256 `df1a5d78978caa16280fa95bcefe8be99d1169af4e0bb160fd16e95723b1fc8b`.
- **Pesos de V18** · Descarga `cordillera-v18-pesos.tar.gz` y `verificacion_v18.json` desde el release público. El manifiesto identifica los pesos base y la corrección V17 por sus hashes.
- **CSV y cachés para el equipo** · El [borrador de referencias internas](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026/releases/tag/untagged-ad294c94bd4ed3f038c5) contiene 17 CSV locales verificados y ocho cachés causales de V18. Está disponible para colaboradores con permiso de escritura. Los cuatro datos originales se obtienen desde Kaggle. [Carpeta de datos](../data/README.md).
- **Control de V18** · Terminaron los cinco cortes. V18 mejora los 12 tramos frente a V17 y pasa el margen en 11. El control del 16 de mayo excedió el límite de regresión de RH y el del 16 de junio quedó por debajo del margen de mejora. El corte del 23 de junio comparte fechas con el control del 16 de junio.

El piloto U4 geográfica mejoró los cinco tramos frente a V18. Dos quedaron por debajo de +0,0005, por lo que se rechazó. [Métricas por tramo y canal](progreso_u4_geografica.json) · [Comando, criterio y continuidad](../CONTINUIDAD.md#ciclo-posterior-a-v18--control-causal-y-viento).

Quitar el término escalar en U5 ganó tres tramos por signo y ninguno por margen. La pérdida vectorial redujo el RMSE de rapidez en viento fuerte en los cinco tramos, pero ninguno superó el margen de *skill*. Aplicar esa variante solo con GFS ≥6 m/s tuvo un efecto menor a 0,00000029 y se descartó. [Métricas y resultados](progreso_u4_geografica.json).

V23 combinó U4 geográfica con U5 ancha. Pasó el criterio completo en **9/12** tramos de desarrollo. En la comparación de abril con V10 causal en ambos lados, el intervalo de *skill* para el horario CSV incluyó cero. El diagnóstico por rama vincula la regresión en viento fuerte del 23 de junio con U5 ancha. Aplicar U5 ancha solo a RH eliminó esa regresión, pero pasó **10/12** y también se descartó. [Decisión de V23](experimentos_v23_mps/resultados_v23.json) · [Atribución por rama](experimentos_v23_mps/atribucion_v23.json).

Duplicar en U5 el peso de RH seca mejoró por signo en seis tramos. Ninguno superó el margen y los seis intervalos incluyeron cero. [Métricas del piloto](progreso_u4_geografica.json).

La U5 con pesos temporales uniformes redujo el RMSE de humedad general, seca y saturada en los seis tramos, con T/U/V idénticas a V18. Pasaron dos tramos por margen. V18 sigue siendo el candidato que conserva la referencia de entrega. [Métricas completas](progreso_u4_geografica.json).

```bash
python -m train.diagnosticar_v18
```

El diagnóstico reproduce V17, reconstruye V18 desde las ocho semillas del corte y registra *skill*, RMSE, sesgo y extremos. Consulta `salidas/experimentos_v19_base_v18_mps/diagnostico_v18.json` después de ejecutarlo.
