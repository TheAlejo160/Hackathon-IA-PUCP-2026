# Auditoría de Cordillera para la Hackathon IA PUCP 2026

Corte de revisión: **30 de noviembre de 2026**, hora de Lima. Equipo registrado en la documentación del proyecto: **Machine Unlearning**.

**Conclusión.** Cordillera cumple técnicamente el flujo central del reto con el MLP asociado al puntaje público reportado de **0,37420**. El producto descarga GFS actual, ejecuta esos pesos y usa sus pronósticos de 3 km en las consultas y el mapa. Cordillera v3 alcanza **0,37859 local** frente a **0,35719** de v2, baja el RMSE en los cuatro canales y tiene un CSV reproducido listo para evaluar. La captura del equipo confirma **0,45394** como su mejor marca pública. La captura compartida muestra **0,53031** en primer lugar para SciTeX. Los cuatro CSV aparecen identificados en el registro de continuidad. La adopción de un candidato como entrega depende del envío oficial y de dejar el visor, el notebook y el reporte vinculados a los pesos elegidos. El cierre administrativo sigue abierto.

## Fuentes y procedencia

- Las **Bases v1.3** son la referencia ante contradicciones. La **Guía del participante**, las **diapositivas del reto** y el **kickoff** ayudan a interpretar la implementación. Los tres PDF recibidos con sufijo «(1)» coinciden byte por byte con las copias anteriores. La captura de preguntas frecuentes coincide con la sección 08, p. 8, de la Guía.
- El [repositorio oficial de partida](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026) aporta la estructura `train/`, `models/`, `app/`, el starter, `gfs_forecast.py` y el ejemplo de heladas. Cordillera conserva su procedencia, reutiliza el flujo GFS y desarrolla sus propios modelos, visor y pruebas. El starter oficial es una CNN. Su notebook se conserva como referencia.
- Los materiales entregados están en la carpeta local `docs/materiales-oficiales/`, junto con la transcripción automática. La grabación dura **49:50**. Las marcas de tiempo de esta auditoría permiten contrastar lo hablado con la grabación. Los materiales se conservan localmente y están excluidos de Git.

## Cumplimiento de la entrega

| Requisito | Estado y evidencia | Qué falta |
| --- | --- | --- |
| **Inscripción y equipo** | El README identifica a los cuatro integrantes y al líder. Las bases permiten 2–4 integrantes y exigen cuentas individuales de Kaggle y GitHub. | Cotejar el correo de confirmación, Luma de cada integrante y que `Machine Unlearning` coincida exactamente entre el formulario oficial y **Team Name** en Kaggle. |
| **A. Kaggle** | Marca del equipo **0,45394 pública**, confirmada por la captura de envíos. El MLP anterior registró **0,37420**. Se comprobaron los CSV de MLP, v2 y v3 con encabezado, 646 800 IDs únicos en el orden oficial y valores finitos. | La captura identifica `submission_v4.csv`. Evaluar los candidatos finales nuevos si el líder decide enviarlos. Seleccionar los dos envíos finales y comprobar el puntaje privado al cierre. La guía indica que debe ser positivo para pasar el filtro. |
| **B. Repositorio** | Código propio, integrantes, guía de instalación, los notebooks ejecutados, pesos, dependencias fijadas y reporte de seis preguntas. El desarrollo está en un repo privado. | Publicarlo al entregar, tras aprobación del propietario. Dejar el candidato elegido en el notebook canónico `train/submission_notebook.ipynb`, con salidas guardadas y un README coherente. |
| **C. Producto** | El visor usa GFS actual y el MLP del envío puntuado por defecto. V2 y v3 tienen un arranque de comparación explícito. El mapa, las consultas y los valores horarios dependen del pronóstico de la red o la regresión. | Conseguir que una persona ajena al equipo arranque el proyecto con el README y `static.npz` de los archivos oficiales. Probar el entorno del jurado y escoger un motor probado. |
| **D. Video pitch** | El [guion de grabación](GUION_PITCH.md) cubre el usuario, la decisión, el producto funcionando, el modelo, el puntaje y sus límites. | Grabar la demo del equipo, comprobar que dura como máximo 5 minutos, compartir una URL accesible sin sesión y añadirla al README y al formulario. La grabación del kickoff es material de referencia. |
| **Formulario y cierre** | Las bases establecen **8 de diciembre, 23:59** como cierre de Kaggle y entregables en Lima. Luma y registro de equipos cierran el **7 de diciembre, 23:59**. | Verificar los enlaces en una ventana sin sesión, registrar los cuatro entregables y guardar la confirmación del formulario. |
| **Final presencial** | Anuncio el **10 de diciembre**. Final en FACI, PUCP, el **12 de diciembre, 14:00–17:00**, según las bases y la guía. Basta un integrante. | Confirmar el horario en la convocatoria si el equipo pasa. La rúbrica de la final se comunica a los finalistas. |

### Dos discrepancias que afectan al equipo

1. **Envíos diarios.** La Guía p. 5 dice cinco y el kickoff escrito, lámina 6, dice diez. La guía de equipos y la lámina 13 también usan «nombre en Luma» como atajo. Las bases §7g y la Guía p. 5 identifican el **nombre del formulario de registro del equipo**. Planifica con cinco envíos hasta verificar el límite real en la competencia o con la organización.
2. **Nombre del notebook y correspondencia de pesos.** GitHub pide `submission_notebook.ipynb`. Hoy ese archivo reproduce el MLP de **0,37420**, que usa el visor normal. `candidato_v2.ipynb` reproduce v2 y `candidato_v3.ipynb` reproduce v3. Si se elige otra versión oficialmente, actualiza el notebook canónico, el checkpoint de arranque, el reporte y la demo juntos. Registra el nombre del envío, los SHA-256 del CSV y del checkpoint, los puntajes y la versión de Git asociada.

## Respuestas a la Guía y a la captura de preguntas frecuentes

| Pregunta | Respuesta aplicada a Cordillera |
| --- | --- |
| **¿Otro dataset para entrenar en Kaggle?** | Usa exclusivamente los datos de la competencia para entrenar y producir el CSV. Sí puedes derivar rasgos: anomalías horarias, pendientes del relieve oficial, contrastes espaciales o ciclos horarios. La guía también permite modelos preentrenados públicos. Si se prueba alguno para el downscaling, registra checkpoint, procedencia y la reproducción con las entradas oficiales. El MLP y v2 ya se reproducen con las cuatro piezas oficiales. |
| **¿Otros datos, un LLM o traducción?** | Sí, en el producto. El flujo recomendado para un LLM auxiliar es «pregunta → herramienta estructurada con campo, operación, periodo y celda → números del servidor → respuesta». El enrutador actual ya permite variaciones en español. Un auxiliar estilo Laya puede ampliar comprensión o traducción si en pruebas mejora las frases difíciles y mantiene la rapidez. Su salida debe validarse como la del clasificador actual. Una capa de lluvia de Open-Meteo o estaciones de campo puede aportar contexto si muestra su fuente, resolución y fecha. |
| **¿Reentrenar para el producto?** | Sí, si el modelo mejorado se vuelve a enviar y es el que integra la entrega. Cualquier cambio de pesos, normalización, combinación de modelos o posprocesado que cambie el downscaling debe quedar ligado al CSV y al producto. Tampoco entrenes con GFS actual de Open-Meteo para generar el CSV del reto. |
| **¿Pronóstico de mañana si el modelo da una hora?** | Ordena las horas GFS, toma dos antecedentes para cada objetivo y ejecuta el mismo checkpoint sobre cada ventana. Selecciona la fecha local de mañana, de 00:00 a 23:00. En UTC corresponde a 05:00 del día de mañana hasta 04:00 del siguiente. Se amplió la descarga a 48 horas. El rango por defecto sigue siendo de hasta 24 horas y el visor muestra lo que cubre la descarga vigente. La fuente puede ofrecer un horizonte mayor, cuya precisión a plazos más largos habría que medir. [Open-Meteo GFS](https://open-meteo.com/en/docs/gfs-api) |
| **¿UTC o Perú?** | Los datos y los IDs del CSV van en UTC. Las consultas por fecha y las horas del visor usan Lima, UTC−5. Se comprobó que la misma hora del reloj de hoy y mañana produce timestamps distintos. |
| **¿Necesito GPU o pagar?** | El MLP se entrena con PyTorch en CPU y v2 usa NumPy para ajustar la regresión. La GPU es opcional para la inferencia con MLX en Apple Silicon. El costo del arranque también depende de Open-Meteo. El tiempo aproximado que menciona la Guía es el del *starter* con GPU gratuita. |
| **¿Y si Open-Meteo falla en la demo?** | El visor conserva la última grilla vigente, identifica su fecha de descarga y renueva por detrás. Prepara el caché del checkpoint exacto antes de grabar. Si faltan horas de mañana, muestra la cobertura y repite el intento con una descarga sana. La prueba de respaldo simula una caída. La organización no da extensiones por fallas de plataformas externas. |
| **¿Dónde pregunto lo demás?** | En el grupo oficial para reglas, datos, Kaggle y logística. En mentorías opcionales para decisiones técnicas de modelo, producto, demo y pitch. Llevar el nombre del equipo, una duda puntual y reservar con al menos 6 horas de anticipación según la Guía p. 8. |

## Respuestas a las preguntas frecuentes de las bases

- **Dominio y experiencia.** Se puede participar sin experiencia previa en Kaggle, hackathons o meteorología. Para Cordillera conviene explicar la diferencia entre GFS, WRF y mediciones de campo al presentar la solución.
- **Inscripción tardía.** Hasta el 7 de diciembre, con Luma de cada integrante y formulario del líder. Tras confirmación se accede a Kaggle, la grabación y el grupo.
- **Cambios de equipo.** Las bases dicen que el equipo queda fijo desde la inscripción.
- **Universidad y egreso.** Pueden participar estudiantes de pregrado o posgrado de cualquier universidad y egresados del ciclo 2026-1. Se permiten equipos mixtos.
- **GPU y pago.** No se requieren, cada integrante usa sus propias cuentas.
- **Mentorías.** Son opcionales, disponibles del 24 de noviembre al 8 de diciembre.
- **Despliegue.** El producto local está permitido si el README permite reproducir el flujo con GFS actual. Un localhost en la máquina del equipo sirve para grabar. Para entregar se usa el README o una URL pública funcional.
- **Asistencia a la final.** Al menos un integrante si el equipo clasifica. Las bases recomiendan la asistencia de todo el equipo.
- **Premios.** Primer puesto con acceso al Summer Camp en IA y certificado por integrante. Los demás finalistas reciben su certificado correspondiente. Los participantes que completan los entregables reciben certificado de participación.

## Grabación del kickoff y preguntas de cierre

Se revisó la grabación completa mediante transcripción local, con una segunda pasada por segmentos para recuperar el cierre. Las marcas son aproximadas. Los pasajes ambiguos se cotejaron con los documentos escritos.

| Momento | Pregunta o explicación | Respuesta y aplicación |
| --- | --- | --- |
| 00:00–09:55 | ¿Qué resuelve el downscaling? | GFS da el contexto de gran escala y WRF aporta el objetivo fino. La comparación de celdas muestra la variabilidad que se perdería al mirar solo la grilla gruesa. La plantilla detalla los tensores y la referencia valida la métrica. |
| 10:06–11:26 | ¿Qué se puede poner alrededor del modelo? | Chatbot, traducción, alertas, mapas y fuentes nuevas pueden transformar la salida en una decisión. La entrada meteorológica obligatoria es GFS actual y el producto depende del mismo downscaling de Kaggle. |
| 12:00–15:13 | ¿Qué se entrega y cómo se evalúa? | Los cuatro entregables son obligatorios. En el pitch, máximo cinco minutos, el equipo demuestra su producto y explica su valor. En el directo se menciona UI/UX al hablar de valor y que el producto reproducible se puede ejecutar localmente. |
| 17:13–18:07 | ¿De dónde se parte? | Del repositorio de plantilla con starter, helper GFS y demo. Esto coincide con la procedencia de Cordillera. La competencia y el repositorio documentan el formato de datos. |
| 27:43–28:10 y 36:42–37:42 | ¿Cómo se agenda una mentoría? | El grupo de participantes recibe una hoja con mentores, especialidades y sus agendas. Se reserva con el mentor elegido. Las dudas normativas o de datos van a la organización. |
| 37:52–38:28 y 39:40–40:02 | ¿Puede participar alguien desde otro país? ¿El tema es libre? | El kickoff da el ejemplo de Ecuador y pide que al menos un integrante asista si el equipo llega a la final. No se ofrecen pasajes. El reto meteorológico es fijo, y el equipo elige el caso de uso del producto. |
| 38:28–38:59 | ¿Se puede mejorar después de la entrega del 8? | Se habla de pulir el pitch y mejorar el producto de cara a la final. La explicación no autoriza cambiar el ranking cerrado ni sustituir los pesos del envío final. Congela la versión entregada y pregunta al grupo si el equipo quiere presentar otra versión meteorológica en la final. |
| 38:59–40:56 y 41:39–42:25 | ¿Cómo confirmamos a los cuatro? ¿Qué pasa si falta un correo? ¿Dónde están el PPT, la grabación, los enlaces y el grupo? | El organizador explica los correos de confirmación y el grupo oficial de confirmados, distinto al general. Ahí anuncia el material, el repositorio y el acceso a Kaggle. Si ya se anunció el envío y falta el enlace o un integrante, contactar al staff por el canal oficial. La hora mencionada en el video se refiere al envío de esa noche. |
| 40:55–41:25 | ¿Pueden repetir el reto? ¿Dónde armo grupo y dónde leo el paper? | Se remite a la grabación para volver a ver el reto y al grupo general para buscar equipo. El paper está referenciado desde Kaggle y la plantilla. Sirve como antecedente técnico, con un dataset reprocesado para el reto. |
| 41:52–42:05, 42:36–42:55 y 44:54–45:44 | ¿Se puede usar más información climática, El Niño o modelos complementarios? | Sí como explicación o capa del producto. El downscaling para Kaggle se ajusta y reproduce con los datos oficiales. Se repiten como ejemplos el contexto regional y los auxiliares de traducción o conversación. |
| 43:22–43:42 | ¿Datos sintéticos y cuántos meses hay? | El audio menciona la posibilidad de generar datos sintéticos sin detallar su procedencia. Para Kaggle, aplica §7d y usa solo transformaciones reproducibles derivadas de lo oficial. Si proponen un sintetizador externo, verifica el caso con la organización antes de usarlo. El paquete local trae 2 935 horas de febrero a junio y 792 horas de julio a agosto. La plantilla indica qué parte se evalúa. |
| 44:02–44:12 | ¿Cómo se audita la data? | Se revisa el notebook que genera el envío final. Deja rastreable qué archivos lee, el corte, los pesos, el CSV y las comprobaciones. |
| 45:44–46:30 | ¿Vale un dashboard interactivo? | Sí, si las decisiones que permite dependen del modelo del reto. También puede ser un chatbot o un sistema de alertas. Un dashboard que solo muestra datos externos carece del núcleo exigido. |
| 46:42–49:30 | ¿Cómo entro al grupo y cuándo termina la inscripción? | Registro y correo de confirmación para el grupo. El cierre de inscripción es el 7 de diciembre y el material se entrega a participantes confirmados. |

## Cómo ganar puntos con evidencia

| Rúbrica de preselección | Qué mostrar con Cordillera |
| --- | --- |
| **Modelo — 35** | La métrica es proporcional al score privado frente al mejor. El **≈0,40** de referencia del starter es una meta orientativa en los materiales. El filtro escrito es **score privado mayor que cero**. En local, el corte de junio dio **0,28897 → 0,35719 → 0,37859** y bajó el RMSE de los cuatro canales. El puntaje privado de cualquier candidato solo se conoce al cierre. |
| **Valor — 20** | Caso único: un técnico agrícola decide qué parcelas debe revisar primero antes de una noche fría. Consulta «¿bajará de 0 °C mañana de madrugada?» y compara dos celdas. Reporta la primera hora y las horas bajo el umbral que existan en el pronóstico. |
| **Uso del modelo y funcionamiento — 15** | Ejecuta con GFS explícitamente global, muestra la hora de descarga y la serie, cambia el punto y señala cómo cambia la predicción. Se conecta el peso exportado al mismo preprocesamiento que el CSV. |
| **Originalidad — 10** | Muestra la decisión con el mapa regional de mínimo, el arrastre y la comparación de celdas. Se implementó la lista priorizada por primera hora bajo 0 °C y mínima. El usuario puede abrir una celda de la lista y consultar su elevación oficial y serie. |
| **Reproducibilidad — 10** | Clona en limpio, instala con un entorno virtual, coloca los archivos oficiales y ejecuta. Comprueba CSV y pesos del modelo seleccionado. Añade el enlace público correspondiente el día de la entrega. |
| **Video — 10** | Guion de 4:20 con captura real del visor. Muestra una decisión, una segunda celda y la evidencia del modelo. Deja tiempo para una toma repetida y comprueba la URL sin iniciar sesión. |

### Orden de trabajo recomendado

1. **Seguimiento de candidatos.** Usa el CSV verificado y conserva los dos modelos como referencia. Registra el puntaje de los próximos candidatos y el tramo temporal de validación. Usa la diferencia local y los cuatro RMSE para interpretar cualquier discrepancia con Kaggle. Antes de probar más modelos, fija un bloque temporal nuevo para comparar sin elegir hiperparámetros sobre él.
2. **Un solo hilo para la demo.** Una decisión agrícola, dos celdas y el pronóstico de mañana con la hora de Lima. Si se agregan parcelas o umbrales por cultivo, distingue las estimaciones de 3 km de cualquier medición puntual. El modelo predice los campos del WRF, no daño agronómico.
3. **Fuentes y lenguaje adicionales.** Primero valida el valor del flujo con una persona externa. Después mide un enrutador local pequeño sobre preguntas fuera del corpus, comparando identificación correcta, latencia y errores de unidades/horas. Si se incorpora lluvia o estaciones, etiquetas y capa separada con procedencia. El CSV no usa ninguna de estas fuentes.
4. **Cierre.** Define qué envíos quedarán seleccionados, vincula el notebook canónico al modelo de la demo, graba el pitch, verifica el repo público y el enlace del video, y registra los cuatro entregables antes del cierre.

Las bases y la guía entregadas son las referencias de cumplimiento. La plantilla oficial explica la estructura del código y la preparación técnica. [Repositorio oficial de la Hackathon](https://github.com/D4rkPatata/Hackathon-IA-PUCP-2026)
