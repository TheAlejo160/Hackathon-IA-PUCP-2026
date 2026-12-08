# Continuar Cordillera

Cordillera es el modelo y visor del equipo Machine Unlearning para la Hackathon IA PUCP 2026. Convierte cada pronóstico GFS de aproximadamente 27 km en un mapa WRF estimado de 3 km para la Cordillera Blanca. El visor permite explorar temperatura, humedad, viento y heladas por celda y hora.

## Estado competitivo

El equipo reporta en Kaggle **0,49718 para V12**, **0,49978 para V13**, **0,50378 para V14**, **0,50315 para V16**, **0,50664 para V17 MPS** y **0,50886 para V18 MPS**. V18 gana **0,00222** frente a V17 y queda a **0,02511** del primer puesto informado (**0,53397**). Falta adjuntar los comprobantes de Kaggle. El visor tiene un modo V17 explícito. Si el equipo elige V18 para la entrega, falta comprobar la paridad del visor y del notebook con V18. Registra resultados y hashes en [CONTINUIDAD.md](../CONTINUIDAD.md).

## Datos y separación temporal

Descarga los cuatro archivos desde la competencia y colócalos en `data/`. Las copias del repo contienen código, notebooks y checkpoints. Cada integrante obtiene los datos originales desde Kaggle.

| Archivo | Función |
| --- | --- |
| `train.npz` | 2 935 horas de GFS y WRF oficiales de febrero a junio de 2024. WRF sirve como objetivo. |
| `test.npz` | 792 horas de GFS de julio y agosto. Se usa para generar predicciones del envío. |
| `static.npz` | Relieve, coordenadas y orden de canales de las dos grillas. |
| `sample_submission.csv` | Esquema y orden oficial de 646 800 IDs. |

El modelo recibe las horas UTC `t−2, t−1, t` en una grilla `17 × 13 × 4`. La salida por hora es `70 × 35 × 4`. GFS empieza en el norte y WRF empieza en el sur. Ambos empiezan en el oeste. El CSV usa `id,RH,T,U,V`, humedad en %, temperatura en K y viento en m/s. El visor convierte temperatura a °C, rapidez del viento a km/h y las horas a Lima.

Hay un borde conocido en los datos oficiales: `train.npz` termina en `2024063023` y `test.npz` comienza en `2024070200`. `app.modelo.ventanas` no combina ambos archivos para reconstruir el historial; si no encuentra `t−2` o `t−1` en su arreglo, repite la hora actual. Esto afecta la entrada del primer timestamp de envío (`2024070200`, 2 450 celdas), pero su efecto en el puntaje no se ha medido. Consulta [Flujo del modelo y mejora](FLUJO_MODELO_Y_MEJORA.md) para el protocolo y la regla de tratamiento.

La referencia local es `1 − promedio(RMSE por variable / RMSE climatológico por variable)`. Ajusta pesos, normalización y climatología antes de cada corte y mide las fechas posteriores. Usa siempre el corte del 16 de junio y compara también abril, mayo y la primera mitad de junio. Reporta las horas cada tres UTC y, por separado, todas las horas. Guarda métricas por variable. Para el candidato final autorizado, congela la arquitectura y reajusta con todo `train.npz`. [Reglas y protocolo](../AGENTS.md)

Las bases v1.3 permiten modelos públicos de IA, pero el entrenamiento y el CSV de Kaggle deben usar exclusivamente los datos oficiales; el producto puede añadir herramientas alrededor del modelo enviado. La [auditoría](AUDITORIA_HACKATHON.md) y la [guía del equipo](GUIA_EQUIPO.md) resumen las reglas. Un Transformer, fine-tuning, RL o una base vectorial externa son solo opciones de experimento: primero define qué error resuelven, conserva validación causal y supera el baseline en un periodo reservado. [Protocolo especializado y gates](FLUJO_MODELO_Y_MEJORA.md)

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

V12 añade la rama espacial U3; V13 combina U2, U3 y U4; V14 suma el recuperador neural de análogos M1 y la red geográfica U5. V15 prueba una corrección por canal sobre esas cinco ramas, ajustada solo con residuos causales de ventanas anteriores. El árbol binario selecciona experto por régimen y la lista enlazada conserva los registros cronológicos. El entrenamiento es supervisado con errores frente a WRF, no aprendizaje por refuerzo convencional. V15 solo exporta un CSV si mejora al menos uno de los 12 registros comparados y no retrocede en ninguno.

V17 deja V14 como base. Ajusta Ridge espacial para H0 y un corrector RFF para H>0. Ese RFF aprende `WRF − V10`, aunque su corrección se suma a V14; la siguiente prueba recomendada es aprender sobre predicciones causales *out-of-fold* de V14 y corregir `WRF − V14`. Un 12/12 en ventanas ya usadas para elegir la corrección es desarrollo, no validación ciega. La recuperación vectorial usa arreglos y pesos en checkpoints, no una base de datos externa; las cachés de `salidas/experimentos_*` son artefactos de backtest. El árbol y la lista son estructuras auxiliares, no razonamiento general. El [flujo real y las reglas de evaluación](FLUJO_MODELO_Y_MEJORA.md) describen estos límites y el orden de trabajo.

El visor interpreta preguntas en `app/consultas.py`. El intérprete decide variable, periodo, operación y umbral. `app/servidor.py` calcula los resultados con el pronóstico del checkpoint que se indique al arrancar. El servidor conserva en caché el ciclo de pronóstico. Los pesos de Kaggle se ejecutan en NumPy. MLX acelera partes de la inferencia en Mac Apple Silicon. Un iPad usa el visor desde Safari por la red local. [Reporte de arquitectura y métricas](../REPORTE_PRODUCTO.md)

## Aprendizaje y selección de expertos

La regresión regional recupera análogos dentro de los 2 935 registros GFS oficiales en el ajuste final. Los vectores y las proyecciones viven en el checkpoint. La búsqueda exacta permite conservar los resultados y evita una dependencia de base de datos en Windows y Mac. V10 comparte las distancias entre ramas y precalcula las afinidades de las 24 horas UTC al cargar los pesos. [Analog Ensemble, Delle Monache et al.](https://doi.org/10.1175/MWR-D-12-00281.1)

El selector experimental de `train/probar_moe.py` aplica una división binaria por variable. Cada hoja elige candidato y peso según sus errores WRF de ventanas cronológicas anteriores. Las mezclas son acotadas. Ganó hasta 7 de 10 tramos y los seis perfiles perdieron en el horario oficial de la segunda mitad de junio. La rama se conserva como ensayo. La calibración lineal y cuadrática aprende correcciones acotando su contribución sobre el mapa final. La mejor en promedio ganó cuatro de seis comparaciones. Para otro ajuste, evalúa por separado los extremos de humedad y viento y valida cualquier mezcla aprendida contra v10 en un bloque excluido. [Adaptive Mixtures of Local Experts](https://www.cs.toronto.edu/~fritz/absps/jjnh91.pdf) · [Gradient-boosted mixture regression para posprocesamiento meteorológico](https://arxiv.org/abs/2412.09583)

El ciclo de mejora supervisada compara pronósticos con WRF oficial, estudia sus errores, ajusta la corrección y repite con otras fechas. DeepSeek-R1 usa recompensas verificables en un contexto de aprendizaje por refuerzo. En Cordillera la señal directa es el error por variable. Un LLM opcional del visor puede convertir preguntas libres a una consulta estructurada, validada antes de calcular sobre el mapa. La entrega requiere integrar en el visor el candidato seleccionado para Kaggle; hoy el visor conserva V11 y V17 aún no está integrado. [DeepSeek-R1](https://arxiv.org/abs/2501.12948)

V16 ajusta el error de U por celda con PyTorch usando los pronósticos causales de V14. Reutiliza el historial enlazado y las cinco ramas expertas de V14. El aporte se reduce cuando la componente U estimada es débil. [Backtest y exportación V16](../CONTINUIDAD.md#candidato-v16-mps)

V11 sigue siendo la referencia desplegada en el visor. V12–V17 se entrenan o corrigen por separado y escriben en `salidas/`; no cambian los pesos de producto automáticamente. El CSV V17 reportado en Kaggle no integra por sí solo esa corrección al visor. [Resultados, hashes y validación](../CONTINUIDAD.md)

## Reproducción y entrega

Desde la raíz del repo, usa el entorno de Python 3.13 y ejecuta estos comandos según lo que necesites verificar.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m train.afinar_viento --solo-validar
python -m train.probar_humedad
python -m train.medir --mlx --pesos models/cordillera_v11.npz
python -m app.servidor --pesos models/cordillera_v11.npz --motor mlx --puerto 8014
```

El [notebook v11](../train/candidato_v11.ipynb) reproduce `salidas/candidato_v11/submission_v11.csv` y el checkpoint versionado en `models/cordillera_v11.npz`. La skill local del proyecto está en [`.agents/skills/cordillera/SKILL.md`](../.agents/skills/cordillera/SKILL.md). Ejecuta `python -m train.afinar_viento --solo-validar` para reconstruir el control antes del envío final. El detalle de la ganancia y los límites pendientes está en [CONTINUIDAD.md](../CONTINUIDAD.md#candidato-v11).

Para generar los candidatos más nuevos, ejecuta en orden `python -m train.entrenar_v12`, `python -m train.entrenar_v13` y `python -m train.entrenar_v14`. V14 lee el checkpoint v13 desde `salidas/candidato_v13/`; ninguno de estos comandos cambia el checkpoint del visor.

Los entrenadores v12–v14 usan PyTorch y seleccionan CUDA/ROCm, MPS y CPU por disponibilidad, en ese orden. `CORDILLERA_TORCH_DEVICE=cpu|cuda|rocm|mps` permite fijar una ruta. MPS registra una advertencia porque algunas operaciones no son deterministas; compara métricas antes de promover pesos. La detección no ajusta el tamaño de lote a la memoria libre. MLX, Neural Engine y otras NPU requieren adaptadores separados y todavía no entrenan estos candidatos.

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
