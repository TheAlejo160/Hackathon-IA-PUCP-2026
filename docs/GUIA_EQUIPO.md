# Guía del equipo para la Hackathon IA PUCP 2026

## Acceso y propiedad en GitHub

El repositorio [TheAlejo160/Hackathon-IA-PUCP-2026](https://github.com/TheAlejo160/Hackathon-IA-PUCP-2026) se creó desde la plantilla oficial en la cuenta personal de `TheAlejo160`. Empieza con un historial propio. Se mantiene privado durante el desarrollo y el dueño decide a quién invitar.

- Para dar acceso a un integrante, abre **Settings → Collaborators → Add people**, busca su usuario exacto e invítalo. Revisa la lista de accesos y las invitaciones pendientes en esa misma pantalla.
- **Collaborators** controla el acceso al repositorio. La lista **Contributors** se construye a partir de los commits integrados en la rama predeterminada. Antes de fusionar cambios, revisa su autor y los créditos de coautoría. Usa tu propia identidad de Git al guardar tus cambios.
- La entrega B exige un repositorio **público**. Cuando se cumpla la lista de entrega, el dueño puede cambiar la visibilidad desde **Settings → General → Danger Zone → Change repository visibility**. En público cualquiera podrá leer y bifurcar el código. La escritura directa en el original queda bajo los accesos que conceda el dueño. [Permisos de un repositorio personal en GitHub](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/permission-levels-for-a-personal-account-repository)

## Inscripción y equipo en Kaggle

El equipo registrado es **Machine Unlearning**. Líder: Rodrigo Apcho. Integrantes: Joaquin Cárdenas, Juan Bernedo y Leonardo Becerra. Ese nombre tiene que coincidir, carácter por carácter, en el formulario oficial y en **Team Name** de Kaggle.

1. Reúne **2 a 4 integrantes**. Pueden ser estudiantes de pregrado o posgrado de cualquier universidad, o egresados del ciclo 2026-1. Cada uno necesita cuentas en GitHub y Kaggle y se inscribe individualmente en [Luma](https://luma.com/rdg0awcq).
2. El líder registra al equipo en el formulario oficial. Guarda el nombre exacto del equipo. Las bases indican que los equipos son fijos desde la inscripción.
3. Tras el correo de confirmación, cada integrante entra a la competencia con su propia cuenta y acepta sus reglas. La invitación oficial se recibe por el canal de participantes.
4. El líder abre **Team** en Kaggle. Escribe en **Team Name** exactamente el nombre del formulario y pulsa **Save Changes**. En **Team Members → Send Invitation** invita a los integrantes ya inscritos en la competencia. Comprueba que todos aceptaron.
5. Genera un envío inicial y comprueba que Kaggle lo asocia al equipo registrado. Guarda un registro del puntaje local y de cada envío. La guía indica que se eligen **dos envíos finales** y que el ranking válido se conoce en el leaderboard privado.

**Discrepancias de los materiales.** La Guía del participante (pág. 5) indica **5 envíos al día**. La presentación del reto (lámina 6) indica **10**. Planifica con 5 hasta confirmar el límite en la competencia o con la organización. El DOCX y las diapositivas hablan del nombre usado en Luma. La regla 7g de las bases y la Guía del participante indican usar el nombre del **formulario de registro del equipo**.

## Qué predice el modelo

Para una hora objetivo `t`, el modelo recibe tres horas de GFS (`t-2`, `t-1`, `t`) y el relieve. Devuelve cuatro mapas de 70 × 35 celdas, a 3 km, para la Cordillera Blanca. El orden de los canales es **RH** (humedad relativa a 2 m, %), **T** (temperatura a 2 m, K), **U** (viento hacia el este a 10 m, m/s) y **V** (viento hacia el norte a 10 m, m/s).

| Archivo | Contenido |
| --- | --- |
| `train.npz` | `X` GFS `(2935, 17, 13, 4)`, `Y` WRF `(2935, 70, 35, 4)` y tiempos, de febrero a junio de 2024. |
| `test.npz` | `X` GFS `(792, 17, 13, 4)` y tiempos, de julio a agosto de 2024. |
| `static.npz` | Relieve `(70, 35)` en metros, coordenadas de ambas grillas y nombres de canales. |
| `sample_submission.csv` | Climatología oficial y formato de envío. Contiene 646 800 filas de datos, con 2 450 celdas para cada una de 264 horas evaluadas. |

El ZIP y la carpeta descargada contienen los mismos cuatro archivos. En GFS la fila 0 apunta al **norte**. En WRF y el relieve apunta al **sur**. Las columnas empiezan al oeste en ambas grillas. Los tiempos usan `YYYYMMDDHH` en UTC. Para mostrar la hora de Lima, resta cinco horas.

## Dónde se usa PyTorch

**Cordillera sí aprende de los datos.** Durante el entrenamiento, recibe GFS y relieve como entradas y usa WRF como objetivo. PyTorch calcula el error de la predicción, obtiene los gradientes y actualiza los pesos del MLP con AdamW. El entrenamiento actual corre en CPU y usa la validación temporal para elegir el checkpoint con mejor *skill score* local.

| Tarea | Dependencias | Resultado |
| --- | --- | --- |
| Entrenar y reproducir el candidato | `requirements.txt`, que incluye PyTorch | Notebook con resultados, pesos `models/cordillera.npz` y CSV `train/submission.csv`. |
| Servir el visor con los pesos existentes | `requirements-app.txt`, con NumPy y Requests | Pronóstico interactivo con GFS actual. |
| Ejecutar la inferencia con Apple Silicon | MLX opcional con `--motor mlx` | Mismas entradas y pesos. El benchmark compara sus salidas con NumPy. |

En el visor, la inferencia aplica los pesos ya aprendidos. Un clasificador auxiliar entrenado con términos en español identifica el indicador del visor. La selección de horas y las operaciones se calculan sobre las predicciones de Cordillera. El clasificador se reproduce con `python -m train.entrenar_consultas` y sus ejemplos de lenguaje se usan solo en el producto, conforme a la regla 7d. PyTorch es una elección de implementación para el entrenamiento del equipo. Las bases permiten elegir las herramientas, exigen reproducir el envío con los datos oficiales y usar ese modelo como núcleo del producto.

### Ejecutar el candidato

Con Python 3.13 y un entorno virtual activado, corre desde la raíz:

```bash
python -m pip install -r requirements-app.txt
python -m app.servidor
```

Abre [el visor local](http://127.0.0.1:8000). Usa `data/static.npz`, `models/cordillera.npz` y acceso a Open-Meteo para refrescar el pronóstico. Para instalación en Windows, conexión desde iPad y activación de MLX, sigue el [README](../README.md#arranque-local).

Para regenerar los pesos y el CSV, coloca los cuatro archivos de Kaggle en `data/`, instala `requirements.txt` y ejecuta todas las celdas de [`train/submission_notebook.ipynb`](../train/submission_notebook.ipynb). El cuaderno registra el *skill score* y los SHA-256. Si prefieres Terminal, `python -m train.entrenar` ejecuta el mismo entrenamiento y guarda los dos archivos en sus rutas habituales. Reinicia el visor para usar los nuevos pesos.

## Entrenamiento y evaluación

La [copia del starter de Kaggle](../train/starter-notebook.ipynb) conserva las 16 celdas de la descarga con las salidas limpiadas. La sesión descargada llegó a un *skill score* de validación local de **0,3377** tras 25 épocas y se detuvo al buscar `sample_submission.csv`. Antes de correrla, verifica que Kaggle haya montado los cuatro archivos. El notebook de la plantilla añade búsqueda en `data/` y exportación de pesos, así que es el punto de partida para trabajar localmente. [Notebook en Kaggle](https://www.kaggle.com/code/danielmalcalpez/starter-notebook) · [Vista incrustada de la sesión](https://www.kaggle.com/embed/danielmalcalpez/starter-notebook?cellIds=1&kernelSessionId=372736433)

1. Corre el [starter oficial](../train/starter_notebook.ipynb) con los archivos de `data/`. Para comprobar el flujo con dos épocas, inicia Jupyter con `QUICK=1 jupyter notebook train/starter_notebook.ipynb` desde un entorno activado. El entrenamiento normal usa 25 épocas. El starter de la organización reporta una referencia aproximada de 0,40 en Kaggle.
2. Mantén un corte temporal. El starter entrena con las horas anteriores al **16 de junio de 2024 a las 00:00 UTC** y valida desde ese corte. Ajusta las estadísticas y la climatología únicamente con el tramo de entrenamiento. Compara cada variante con el mismo corte.
3. El *skill score* del starter es `1 − promedio(RMSE del modelo / RMSE de la climatología)` sobre las cuatro variables. Más alto es mejor. Registra también el error por variable para identificar qué cambios ayudan.
4. Conserva las columnas `id,RH,T,U,V` y el orden de IDs de `sample_submission.csv`. Cada ID sigue `YYYYMMDDHH_fila_columna`. El test trae pronósticos horarios para construir las ventanas y el envío contiene únicamente las horas del ejemplo, cada tres horas.
5. Antes de la entrega, guarda el pipeline definitivo en `train/submission_notebook.ipynb`. Incluye semillas, dependencias con versión y salidas de ejecución. Debe reproducir `submission.csv` con los datos oficiales. Registra qué versión del código y qué pesos generaron cada envío que consideres final.

**Datos permitidos.** Las bases permiten herramientas de IA y prohíben compartir código o predicciones entre equipos. Para entrenar y generar envíos a Kaggle usa exclusivamente los datos oficiales. El GFS de Open-Meteo entra en la inferencia del producto. Las fuentes adicionales que la organización permite alrededor del producto quedan fuera del entrenamiento y de la generación del CSV para Kaggle.

**Pruebas locales del 29 de noviembre.** El starter de la plantilla completó dos épocas en CPU con Python 3.13 y obtuvo **0,2256**. El candidato Cordillera obtuvo **0,2890**, produjo las 646 800 filas esperadas y reprodujo los mismos pesos y CSV en otra ejecución local. El visor usa ese checkpoint con GFS actual. El envío de `train/submission.csv` marcó **0,37420** en el leaderboard público. El puntaje privado se conoce al cierre.

### Repunte medido con Cordillera v2

[candidato_v2.ipynb](../train/candidato_v2.ipynb) reproduce los pesos y un CSV candidato con 646 800 filas, encabezado e IDs en el orden de `sample_submission.csv`. V2 usa una regresión regularizada de anomalías WRF con una base espacial aprendida y características de Fourier de GFS. Se ajusta con los datos oficiales anteriores al 16 de junio.

El *skill score* local pasa de **0,28897** a **0,35719**. Para comparar ambas versiones con la misma referencia de climatología, consulta el [reporte del producto](../REPORTE_PRODUCTO.md#candidato-v2). El leaderboard público usa alrededor del 30 % de la prueba y el privado evalúa el 70 % restante. Registra por separado el resultado de cada versión que envíe el líder.

## Del notebook al producto

El candidato actual ya enlaza ambas piezas. [`train/submission_notebook.ipynb`](../train/submission_notebook.ipynb) genera el CSV y los pesos de Cordillera. [El visor](../README.md#arranque-local) carga ese checkpoint, consulta GFS en vivo y permite explorar la predicción por celda desde un navegador.

Flujo esperado: **GFS actual de Open-Meteo → ventanas y normalización de entrenamiento → mismos pesos del modelo de Kaggle → mapas de 3 km → decisión del usuario**.

1. Define primero a quién va dirigido y qué decisión puede tomar con la predicción. Considera, por ejemplo, revisar qué parcelas requieren atención ante una mínima pronosticada o comparar ventanas de viento para planificar una ruta.
2. Reutiliza [`app/gfs_forecast.py`](../app/gfs_forecast.py) para obtener el GFS. Prueba que sus ventanas y tratamiento de huecos coincidan con los del entrenamiento. El starter interpreta las horas por su sello UTC. El ejemplo del producto construye ventanas por posición.
3. Guarda con la entrega la configuración que hace reproducible la inferencia. El `state_dict` del starter contiene los pesos de la red. La normalización GFS, la climatología por hora y la escala de anomalías se calculan fuera de la red y el producto necesita recuperarlas también. Usa `static.npz` para la geometría y el relieve siguiendo la estrategia de distribución que permita la organización.
4. Si se elige otro modelo para el envío final, actualiza el cargador del visor y comprueba que apunta a los mismos pesos que generaron ese CSV. El visor actual guarda la última predicción y muestra su hora si falla la descarga. [Documentación de GFS en Open-Meteo](https://open-meteo.com/en/docs/gfs-api)
5. Actualiza el [reporte del producto](../REPORTE_PRODUCTO.md) con el resultado de Kaggle, los integrantes y el video. Distingue resultados de validación con WRF de cualquier medición de campo.

## Entrega y fechas en hora de Lima

| Hito | Fecha |
| --- | --- |
| Kickoff virtual | Lunes 23 de noviembre, 19:00. La organización comparte la grabación con los equipos confirmados después del kickoff. |
| Mentorías opcionales | 24 de noviembre al 8 de diciembre. Reserva con 6 h de anticipación según la guía. |
| Inscripción individual y registro del equipo | Lunes 7 de diciembre, 23:59. |
| Kaggle y formulario de entregables | **Martes 8 de diciembre, 23:59.** |
| Anuncio de finalistas | Jueves 10 de diciembre, por correo. |
| Final presencial en el auditorio de FACI, PUCP | Sábado 12 de diciembre, 14:00 a 17:00. Al menos un integrante debe asistir. |

- [ ] **A. Kaggle.** Dejar elegidos los dos envíos finales a nombre del equipo antes del cierre.
- [ ] **B. GitHub.** Entregar una URL pública con README del producto, instrucciones, integrantes, video, notebook reproducible, pesos o enlace accesible, dependencias y reporte. Verificar que el historial esté libre de datos de Kaggle y credenciales antes de abrirlo.
- [ ] **C. Producto.** Registrar el enlace al aplicativo o las instrucciones de ejecución local en el README. Una persona ajena al equipo debe poder instalarlo y probarlo siguiendo esas instrucciones. Si los pesos superan 100 MB, la guía indica alojarlos en Drive y enlazarlos con acceso para el jurado.
- [ ] **D. Video pitch.** Compartir una URL pública de un video de hasta 5 minutos con una demo del producto.
- [ ] Abrir los enlaces sin sesión y registrar los cuatro entregables en el formulario oficial que comparte la organización.

La preselección exige los cuatro entregables a tiempo, un *skill score* privado mayor que cero, un producto que use el modelo de Kaggle y acceso al repo y al video. La rúbrica asigna **35** puntos al modelo, **20** al valor para el usuario, **15** al uso del modelo y funcionamiento, **10** a originalidad, **10** a reproducibilidad y **10** al video. Se eligen entre seis y ocho finalistas. En caso de empate, decide el puntaje privado de Kaggle.

Para grabar la demo, muestra primero qué decide el agricultor. Después elige una celda, consulta heladas y abre la tabla horaria. Compara viento mínimo y máximo. Pide «¿y el promedio?» y coteja el intervalo mostrado con la tabla horaria. Cierra con el resultado de Kaggle que obtenga el equipo y la limitación de una celda de 3 km.

## Materiales revisados

La [auditoría de requisitos](AUDITORIA_HACKATHON.md) coteja la grabación con las bases, la guía, las diapositivas y el repositorio oficial. El [guion del pitch](GUION_PITCH.md) está preparado para la grabación del equipo.

- *Bases Hackathon IA PUCP 2026*, v1.3, secciones 2 a 8. Las bases prevalecen ante una contradicción.
- *Guía del participante*, v1.0, secciones 1 a 8. Detalla el reto, la rúbrica y la entrega.
- *Hackathon IA PUCP — El reto*, diapositivas del kickoff. Resume el problema, los entregables y las mentorías.
- *Guía Crear Team Kaggle*, capturas de **Team Name** y **Send Invitation**.
- Paquete de Kaggle `hackathon-ia-pucp-2026.zip` y su carpeta extraída, verificados localmente. [Plantilla oficial](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026)
