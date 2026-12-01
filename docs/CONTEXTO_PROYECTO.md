# Continuar Cordillera

Cordillera es el modelo y visor del equipo Machine Unlearning para la Hackathon IA PUCP 2026. Convierte cada pronóstico GFS de aproximadamente 27 km en un mapa WRF estimado de 3 km para la Cordillera Blanca. El visor permite explorar temperatura, humedad, viento y heladas por celda y hora.

## Estado competitivo

V11 registró **0,49273** público, **+0,00037** frente a v10. La referencia de primer puesto informada es **0,53031**. Igualarla requiere reducir el error normalizado medio del tramo público aproximadamente **7,41 %**. La tabla pública usa aproximadamente el 30 % de la prueba y el resultado final usa el 70 % restante. Registra los nuevos resultados en [CONTINUIDAD.md](../CONTINUIDAD.md).

## Datos y separación temporal

Descarga los cuatro archivos desde la competencia y colócalos en `data/`. Las copias del repo contienen código, notebooks y checkpoints. Cada integrante obtiene los datos originales desde Kaggle.

| Archivo | Función |
| --- | --- |
| `train.npz` | 2 935 horas de GFS y WRF oficiales de febrero a junio de 2024. WRF sirve como objetivo. |
| `test.npz` | 792 horas de GFS de julio y agosto. Se usa para generar predicciones del envío. |
| `static.npz` | Relieve, coordenadas y orden de canales de las dos grillas. |
| `sample_submission.csv` | Esquema y orden oficial de 646 800 IDs. |

El modelo recibe las horas UTC `t−2, t−1, t` en una grilla `17 × 13 × 4`. Los huecos se resuelven con el mismo método del starter. La salida por hora es `70 × 35 × 4`. GFS empieza en el norte y WRF empieza en el sur. Ambos empiezan en el oeste. El CSV usa `id,RH,T,U,V`, humedad en %, temperatura en K y viento en m/s. El visor convierte temperatura a °C, rapidez del viento a km/h y las horas a Lima.

La referencia local es `1 − promedio(RMSE por variable / RMSE climatológico por variable)`. Ajusta pesos, normalización y climatología antes de cada corte y mide las fechas posteriores. Usa siempre el corte del 16 de junio y compara también abril, mayo y la primera mitad de junio. Reporta las horas cada tres UTC y, por separado, todas las horas. Guarda métricas por variable. Para el candidato final autorizado, congela la arquitectura y reajusta con todo `train.npz`. [Reglas y protocolo](../AGENTS.md)

## Arquitectura

```mermaid
flowchart LR
    A["GFS de 3 horas y relieve"] --> B["CNN espacial de PyTorch"]
    A --> C["Expertos regionales por sector"]
    A --> D["Anomalías locales de GFS"]
    C --> E["Corrección de errores de ventanas previas"]
    C --> F["Similitud vectorial supervisada"]
    D --> G["Mapas regionales anclados"]
    B --> H["Mezcla de pronósticos"]
    E --> H
    F --> L["Afinidad horaria por variable"]
    L --> H
    G --> H
    C --> H
    H --> I["RH, T, U y V a 3 km"]
    I --> J["CSV oficial"]
    I --> K["Visor y consultas"]
```

V9 aprende dos espacios vectoriales de GFS con objetivos WRF. Uno agrupa humedad y temperatura. El otro agrupa viento. El checkpoint guarda los vectores, las bases espaciales y los coeficientes. La memoria vectorial usa similitud exacta en el proceso local. Los ensayos de árbol binario de mezcla por régimen quedaron registrados en el reporte. La rama horaria de v10 reutiliza las mismas distancias espaciales y añade afinidad más selectiva por hora y una regla de confianza según el historial.

El visor interpreta preguntas en `app/consultas.py`. El intérprete decide variable, periodo, operación y umbral. `app/servidor.py` calcula los resultados con el pronóstico del checkpoint que se indique al arrancar. El servidor conserva en caché el ciclo de pronóstico. Los pesos de Kaggle se ejecutan en NumPy. MLX acelera partes de la inferencia en Mac Apple Silicon. Un iPad usa el visor desde Safari por la red local. [Reporte de arquitectura y métricas](../REPORTE_PRODUCTO.md)

## Aprendizaje y selección de expertos

La regresión regional recupera análogos dentro de los 2 935 registros GFS oficiales en el ajuste final. Los vectores y las proyecciones viven en el checkpoint. La búsqueda exacta permite conservar los resultados y evita una dependencia de base de datos en Windows y Mac. V10 comparte las distancias entre ramas y precalcula las afinidades de las 24 horas UTC al cargar los pesos. [Analog Ensemble, Delle Monache et al.](https://doi.org/10.1175/MWR-D-12-00281.1)

El selector experimental de `train/probar_moe.py` aplica una división binaria por variable. Cada hoja elige candidato y peso según sus errores WRF de ventanas cronológicas anteriores. Las mezclas son acotadas. Ganó hasta 7 de 10 tramos y los seis perfiles perdieron en el horario oficial de la segunda mitad de junio. La rama se conserva como ensayo. La calibración lineal y cuadrática aprende correcciones acotando su contribución sobre el mapa final. La mejor en promedio ganó cuatro de seis comparaciones. Para otro ajuste, evalúa por separado los extremos de humedad y viento y valida cualquier mezcla aprendida contra v10 en un bloque excluido. [Adaptive Mixtures of Local Experts](https://www.cs.toronto.edu/~fritz/absps/jjnh91.pdf) · [Gradient-boosted mixture regression para posprocesamiento meteorológico](https://arxiv.org/abs/2412.09583)

El ciclo de mejora supervisada compara pronósticos con WRF oficial, estudia sus errores, ajusta la corrección y repite con otras fechas. DeepSeek-R1 usa recompensas verificables en un contexto de aprendizaje por refuerzo. En Cordillera la señal directa es el error por variable. Un LLM opcional del visor puede convertir preguntas libres a una consulta estructurada, validada antes de calcular sobre el mapa. El CSV y el mapa provienen del mismo modelo meteorológico. [DeepSeek-R1](https://arxiv.org/abs/2501.12948)

V11 toma el aporte que más se sostuvo en el ensayo, el selector del viento norte-sur, y añade una corrección de temperatura por celda. Conserva el cálculo de humedad y del componente este-oeste. La regla de viento puede escoger entre v8, v9 y el experto horario con un aporte máximo del 10 %. La temperatura incorpora el 12,5 % del error medio local aprendido con WRF anterior al corte. [Validación y artefactos](../CONTINUIDAD.md#candidato-v11)

## Reproducción y entrega

Desde la raíz del repo, usa el entorno de Python 3.13 y ejecuta estos comandos según lo que necesites verificar.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m unittest discover -s tests
python -m train.afinar_viento --solo-validar
python -m train.probar_humedad
python -m train.medir --mlx --pesos models/cordillera_v11.npz
python -m app.servidor --pesos models/cordillera_v11.npz --motor mlx --puerto 8014
```

El [notebook v11](../train/candidato_v11.ipynb) reproduce `salidas/candidato_v11/submission_v11.csv` y el checkpoint versionado en `models/cordillera_v11.npz`. La skill local del proyecto está en [`.agents/skills/cordillera/SKILL.md`](../.agents/skills/cordillera/SKILL.md). Ejecuta `python -m train.afinar_viento --solo-validar` para reconstruir el control antes del envío final. El detalle de la ganancia y los límites pendientes está en [CONTINUIDAD.md](../CONTINUIDAD.md#candidato-v11).

1. Revisa el esquema del CSV, sus 646 800 filas, IDs únicos en el orden oficial y valores finitos. Guarda los SHA-256.
2. El líder registra el puntaje real y selecciona los dos envíos finales según las bases. Revisa los permisos antes de publicar el repo o enviar el formulario.
3. Cuando el equipo elija el modelo de producto, sincroniza `train/submission_notebook.ipynb`, los pesos del visor, el README y el reporte. Verifica la demo con GFS actual y sus controles de tiempo y ubicación.
4. Conserva las fuentes originales fuera de Git. Comparte entre integrantes autorizados el repo privado y los enlaces oficiales. La organización exige un repo accesible para la entrega final. La visibilidad y los colaboradores los decide el propietario.
5. Completa el formulario, el reporte y el video de hasta cinco minutos. [Calendario y rúbrica](GUIA_EQUIPO.md#entrega-y-fechas-en-hora-de-lima)

## Skills para retomar

- **codebase-memory** para localizar la ruta entre entrenamiento, inferencia, exportación y visor. Verifica los archivos relevantes con el código fuente y usa `rg` como respaldo.
- **Ponytail** para reducir duplicación y conservar checkpoints anteriores reproducibles. Prefiere comparar un cambio a la vez.
- **Caveman** para reportar resultados de forma breve, con unidades y alcance de la prueba.
- **Impeccable y UX Heuristics** al tocar el visor. Prueba teclado, interacción táctil, estados de actualización y legibilidad.
- **PDF** para contrastar bases y guía cuando cambie un requisito. Prioriza los documentos oficiales y usa el video y el starter para aclarar detalles.

Las skills son herramientas de trabajo opcionales para los agentes. El entrenamiento, las pruebas y el visor se ejecutan con las dependencias del repo.
