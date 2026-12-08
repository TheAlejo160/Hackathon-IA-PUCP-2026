# Experimento de computación cuántica híbrida con Qiskit

**Estado:** protocolo documentado, aún no implementado. Qiskit no forma parte del entrenamiento, la inferencia, el visor ni el CSV actuales de Cordillera; no existe el ejecutor pareado y no se ha medido una mejora. Esta guía define cómo comparar y cuándo promoverlo, pero no afirma que el entrenamiento ya produzca esos resultados.

## Resumen

Qiskit es un SDK para construir, compilar y ejecutar circuitos cuánticos. Por sí solo no es un modelo meteorológico ni una biblioteca de entrenamiento supervisado. Para probar redes y kernels cuánticos se necesita además **Qiskit Machine Learning**, que ofrece componentes como `EstimatorQNN`, `SamplerQNN`, kernels cuánticos y un conector con PyTorch.

La hipótesis razonable para Cordillera es acotada: probar si una capa cuántica pequeña aporta una representación útil para **predecir residuos locales** sobre un candidato clásico. No se propone pasar los mapas completos de 70 × 35 a un circuito, ni reescribir las CNN, la exportación o el visor. Una llamada a un dispositivo cuántico por celda y hora tendría un coste desproporcionado para esta prueba.

La primera comparación debe ejecutarse en un simulador local y usar únicamente datos oficiales permitidos. Si el circuito no mejora de forma consistente a Ridge, RFF y una red neuronal clásica con las mismas entradas y cortes, se descarta. Usar hardware cuántico es una fase posterior, condicionada a resultados locales, costes aceptables y autorización para enviar datos de entrada al proveedor.

## Qué problema se intentaría resolver

El candidato que se evalúe debe partir de mapas causales *out-of-fold* de la misma versión base a la que se aplicará la corrección. Para una base V14, el objetivo correcto de la primera prueba sería:

```text
residuo = WRF - predicción_V14_causal
predicción_corregida = predicción_V14 + corrección_aprendida
```

No se debe reutilizar sin más la transferencia de V17, que aprende `WRF − V10` y aplica la salida sobre V14. Antes de atribuir una mejora a Qiskit, hay que construir una referencia clásica causal sobre V14 y confirmar la procedencia de sus predicciones. Qiskit no corrige una discrepancia entre la base que genera los residuos y la base a la que se suma la corrección.

La prueba inicial se limitará a **un canal y un régimen de error**, elegidos a partir de un diagnóstico reproducible. Una opción es U o V en viento intenso; otra es RH seca o saturada. No se optimizarán simultáneamente cuatro canales, muchas regiones y muchos circuitos sobre los mismos cortes.

## Cómo encajaría Qiskit

Una red neuronal cuántica parametrizada transforma un vector corto de características en medidas de observables. En una arquitectura híbrida, una parte clásica prepara los rasgos, el circuito codifica esos valores y aplica parámetros entrenables, y una cabeza clásica convierte las mediciones en una corrección. El conector `TorchConnector` permite acoplar una QNN compatible con PyTorch a una red clásica.

Otra opción es un *quantum kernel*: el circuito calcula similitudes entre muestras y el algoritmo clásico usa esa matriz en un regresor, por ejemplo un SVR. Puede ser útil como comparación pequeña, pero calcular muchas similitudes puede ser costoso; no es una base vectorial que mejore por sí misma la recuperación actual de M1.

| Componente | Función en el ensayo | Límite |
| --- | --- | --- |
| Qiskit SDK | Construir y compilar circuitos, trabajar con primitivas y backends | No define por sí mismo el objetivo meteorológico ni el protocolo temporal |
| Qiskit Machine Learning | QNN, kernels cuánticos e integración con PyTorch | Es una dependencia adicional; hay que fijar versiones compatibles |
| Simulador local | Verificar forma, entrenamiento y reproducibilidad del circuito | Simular muchos qubits o muchas evaluaciones también consume recursos clásicos |
| Hardware cuántico remoto | Ejecutar circuitos en un backend real | Añade colas, ruido, shots, compilación, coste y transferencia de datos |

Una medición cuántica es probabilística en hardware real. El ruido y el número de *shots* pueden cambiar la salida entre ejecuciones. La transpilación adapta el circuito a las instrucciones y conectividad del backend; por eso hay que registrar el circuito original y el compilado, profundidad, puertas de dos qubits, backend, shots y semilla cuando exista.

### Flujo propuesto de entrenamiento e inferencia

El diagrama muestra el experimento aislado: Qiskit aprende una corrección sobre predicciones V14 causales; los controles clásicos usan los mismos rasgos y cortes. El holdout participa solo en la decisión, no en el ajuste. Si el candidato no supera los gates, el sistema conserva V14.

```mermaid
flowchart TD
    A["train.npz oficial<br/>GFS + WRF"]
    B["Generar V14 causal out-of-fold<br/>cada bloque excluye su WRF"]
    C["Mismo fold y rasgos<br/>GFS, V14, relieve y hora"]
    D["Objetivo de entrenamiento<br/>WRF - V14"]
    E["Rama con Qiskit<br/>QNN + cabeza PyTorch"]
    F["Rama sin Qiskit<br/>MLP clásico pareado"]
    G["Predicción Qiskit<br/>V14 + corrección Q"]
    H["Predicción clásica<br/>V14 + corrección MLP"]
    I["Métricas de ambos<br/>mismas fechas e IDs"]
    J["Delta por fold y rango observado<br/>skill Qiskit - skill clásico"]
    K{"¿Supera epsilon,<br/>guardrails y pruebas?"}
    L["No promover<br/>conservar V14"]
    M["Registrar hashes, parámetros,<br/>métricas, coste y dispositivo"]
    N["Reentrenar candidato aprobado<br/>con datos autorizados"]
    O["Exportar CSV e integrar producto<br/>con inferencia y pesos coherentes"]

    A --> B --> C
    D --> E
    D --> F
    C --> E --> G
    C --> F --> H
    G --> I
    H --> I
    I --> J --> K
    K -- "No" --> L
    K -- "Sí" --> M --> N --> O
```

En la primera ejecución, Qiskit debe usar un simulador local. El hardware remoto no forma parte de este flujo de entrenamiento por defecto ni debe ser un requisito de inferencia del producto.

## Diseño recomendado para Cordillera

### 1. Preparar muestras causales

1. Fijar el checkpoint, el preprocesamiento y el corte temporal antes de entrenar.
2. Generar predicciones V14 de bloques *out-of-fold*: el modelo que pronostica un bloque debe haberse ajustado sin observar el WRF de ese bloque.
3. Guardar para cada predicción el corte, el hash del checkpoint, la versión Git, el dispositivo y la procedencia de la caché.
4. Calcular el objetivo como `WRF − V14` solo en los bloques de entrenamiento. Las etiquetas del bloque evaluado no participan en el ajuste, la normalización, selección de rasgos, PCA, early stopping ni selección del circuito.
5. Mantener intactos `test.npz` y sus predicciones. No son datos de entrenamiento ni una fuente de feedback.

Las observaciones de celdas cercanas y horas próximas están correlacionadas. Por eso se divide por bloques cronológicos, no mezclando píxeles al azar entre entrenamiento y validación. Si se usa un muestreo de celdas para reducir el coste, la regla de muestreo se fija antes de comparar candidatos y se aplica igual a todas las ramas.

### 2. Reducir el problema a un vector pequeño

El circuito no recibe el mapa completo. Para cada celda o unidad espacial seleccionada, se prepara un vector compacto con señales disponibles en la inferencia:

- predicción base del canal objetivo y su diferencia con GFS;
- predicciones de expertos y desacuerdo entre ellos, si están disponibles en la base seleccionada;
- variables GFS relevantes y gradientes espaciales;
- elevación, pendiente o componente física pertinente;
- codificación cíclica de la hora UTC;
- régimen calculado exclusivamente con las entradas del pronóstico.

Se estandarizan las características con estadísticas del conjunto de entrenamiento de cada fold. Se prueban primero cuatro a ocho características, seleccionadas por una regla fijada de antemano. Si se utiliza PCA, se ajusta dentro del fold y se compara también con selección de características sin PCA. No se introducen rasgos calculados a partir del WRF futuro.

### 3. Probar una sola cabeza híbrida

Prototipo inicial:

- codificar cada vector reducido en un circuito de **4 a 8 qubits**;
- usar un mapa de características poco profundo y un ansatz variacional con una o dos capas;
- medir un conjunto pequeño de observables;
- predecir un residuo escalar normalizado para **un canal**;
- acotar la corrección con una transformación y límites definidos con los datos de entrenamiento;
- conservar el resto del pronóstico base sin cambios.

El rango de qubits y profundidad es un límite inicial de coste para este experimento, no una afirmación de que sea óptimo. Si la implementación real no permite entrenar de forma estable con esa configuración, se documenta el fallo y no se amplía automáticamente el circuito.

Se comparan dos formulaciones, sin combinarlas en una búsqueda enorme:

1. **QNN híbrida:** QNN de Qiskit Machine Learning conectada a un módulo PyTorch, con cabeza de regresión pequeña.
2. **Kernel cuántico:** kernel de fidelidad con un regresor clásico, solo sobre una muestra de entrenamiento pequeña y fijada.

El primer prototipo debe preferir la QNN híbrida si el objetivo es integrar una capa en el flujo PyTorch. El kernel sirve como experimento separado, no como requisito de producción.

### 4. Comparar contra controles justos

Con los mismos ejemplos, rasgos, particiones temporales, objetivo y presupuesto de ajuste, ejecutar:

- V14 sin corrección;
- Ridge o regresión lineal regularizada;
- RFF actual o un corrector RFF causal sobre V14;
- MLP pequeño de PyTorch;
- QNN híbrida local;
- opcionalmente, kernel cuántico y regresor clásico.

Fijar semillas, número de pruebas y rango de hiperparámetros antes de mirar el bloque de evaluación. Usar el mismo tratamiento de normalización y el mismo presupuesto razonable de búsqueda para el control clásico y el candidato cuántico. De otro modo, no se podrá atribuir la diferencia al circuito.

### Resultado pareado obligatorio

Cada ejecución debe producir **dos candidatos comparables** sobre exactamente los mismos folds:

1. **Sin Qiskit (control principal):** corrector MLP de PyTorch sobre los rasgos y residuos `WRF − V14`.
2. **Con Qiskit (candidato):** reemplazar el bloque no lineal clásico por la QNN de Qiskit, conservando entrada, salida, cabeza clásica, objetivo, folds, presupuesto de búsqueda y procedimiento de parada.

Ambos parten del mismo mapa V14 causal y generan predicciones para las mismas fechas y celdas. V14 sin corregir, Ridge y RFF siguen como referencias secundarias para saber si cualquiera de las dos ramas aporta algo. El control principal MLP permite aislar mejor el efecto de la capa cuántica que una comparación contra una arquitectura distinta.

Para cada fold `i`, guardar:

```text
delta_skill[i] = skill_con_qiskit[i] - skill_sin_qiskit[i]
rango_observado = [min(delta_skill), max(delta_skill)]
```

El informe debe incluir también el promedio y la mediana de los deltas, el intervalo pareado por días y los cambios de RMSE/sesgo por canal y régimen. Calcular el intervalo mediante remuestreo pareado de días dentro del bloque correspondiente; no mezclar días de entrenamiento con evaluación. Reportar por separado los deltas frente a V14 sin corregir y frente al MLP. El rango es lo observado en los folds predefinidos, no una promesa ni una estimación del leaderboard de Kaggle.

Un mismo `run_id` debe escribir dos artefactos de predicciones y un informe que los enlace por hash, fold, timestamps e IDs. Nombres propuestos: `predicciones_sin_qiskit.npz`, `predicciones_con_qiskit.npz` y `comparacion_pareada.json`, dentro de `salidas/experimento_qiskit/`. Registrar en el informe las métricas por tramo, semillas, hiperparámetros, versiones, dispositivo/backend, tiempo y memoria. Si las formas, los IDs o los periodos no coinciden, el comparador debe fallar y no calcular una mejora.

La estimación de `epsilon` y los guardrails se fija antes de ejecutar. Solo los folds de desarrollo pueden servir para seleccionar el modelo. El holdout reservado se evalúa una vez con ambos candidatos congelados y no se usa para escoger circuitos o hiperparámetros. No se genera un CSV oficial de Kaggle en esta fase.

Al finalizar **cada** corrida, añade a `CONTINUIDAD.md` el `run_id`, commit de código, hashes, resultado de ambas ramas por fold, rango de `delta_skill`, intervalo pareado, guardrails, coste y decisión. Publica el resumen reproducible mediante un commit directo a `main`, incluso si Qiskit pierde o empata. No publiques los mapas, datos oficiales, checkpoints, cachés ni CSV generados; conserva esos artefactos en `salidas/` según las reglas del repo.

## Implementación en el repositorio

La primera etapa es experimental y opcional; no añade Qiskit a las dependencias de la aplicación ni a los entornos de entrenamiento ya reproducibles.

1. Crear un módulo aislado, por ejemplo `train/experimento_qiskit.py`, que lea predicciones causales ya verificadas y en una ejecución entrene y evalúe las ramas pareadas con y sin Qiskit para un único canal. Debe validar la igualdad de folds e IDs y guardar las dos predicciones y `comparacion_pareada.json`. No debe modificar `app.modelo`, los pesos del visor ni el exportador oficial.
2. Crear un entorno de experimento o un archivo opcional `requirements-qiskit.txt` después de comprobar compatibilidad entre Python, PyTorch, Qiskit y Qiskit Machine Learning. No cambiar `requirements.txt` ni `requirements-app.txt` para una hipótesis todavía no validada.
3. Fijar versiones exactas de dependencias, registrar plataforma y backend, y guardar configuración, semilla, hashes de datos/modelo y métricas en `salidas/experimento_qiskit/` (directorio fuera de Git según las reglas del repo).
4. Añadir pruebas pequeñas que no requieran acceso remoto: forma de entrada/salida, predicciones finitas, guardado/carga de parámetros, determinismo que soporte el backend escogido y rechazo de características incompatibles.
5. Ejecutar el mismo evaluador temporal del baseline. No crear un CSV de envío ni integrar una ruta de inferencia del producto en esta etapa.
6. Solo si la prueba simulada supera las puertas de desarrollo y una evaluación reservada, diseñar una integración opcional. Para el producto, la inferencia no debe depender de una conexión a IBM Quantum; los parámetros aprendidos deben poder aplicarse localmente o la rama se descarta para producción.

La API concreta de Qiskit Machine Learning cambia entre versiones. Antes de escribir el módulo, fijar una versión compatible y verificar las clases disponibles en su documentación de esa versión. No copiar ejemplos antiguos de `opflow` o de primitivas retiradas sin comprobarlos contra el entorno.

## Evaluación y criterio para continuar

Informar, para cada tramo y para el horario puntuado del CSV:

- *skill score* con el mismo cálculo y climatología del baseline;
- RMSE y sesgo firmado del canal probado;
- métricas de los regímenes relevantes, en particular RH <30 %, RH ≥90 % y rapidez WRF ≥8 m/s cuando aplique;
- latencia por lote, memoria, número de circuitos evaluados, shots y duración de entrenamiento;
- resultados por semilla y variabilidad debida a mediciones, si corresponde.

Usar los gates vigentes de [AGENTS.md](../AGENTS.md) y [Flujo del modelo y mejora](FLUJO_MODELO_Y_MEJORA.md): `epsilon` y guardrails definidos antes del ensayo, sin regresiones no permitidas en desarrollo y evaluación reservada independiente. Un “12/12” en ventanas ya usadas para escoger el circuito no demuestra generalización. No ajustar repetidamente contra el holdout.

**Hacer de Qiskit la rama preferida solo si** la mejora del score y del error objetivo supera el baseline clásico más allá de la tolerancia predefinida en cada fold de desarrollo, se mantiene en el holdout temporal independiente con límite inferior del intervalo pareado mayor que cero, respeta los guardrails, es reproducible y el coste cabe en el flujo de entrenamiento/inferencia local. En ese caso Qiskit se integra como rama híbrida adicional junto con las ramas clásicas que sigan aportando; no se borran controles ni se sustituye el resto del modelo sin evidencia separada. Una mejora aislada en un tramo, un circuito más grande o una mejora solo en simulación no basta para promoverlo.

Si empata o pierde, conservar el resultado como evidencia negativa y mantener el modelo clásico. No aumentar qubits, profundidad, muestras o rondas de búsqueda sin una hipótesis nueva y un conjunto de desarrollo disponible.

## Hardware remoto, privacidad y reglas del reto

La ejecución en un backend de IBM u otro proveedor implica transmitir circuitos y posiblemente valores de características a un servicio remoto. Antes de hacerlo:

- confirmar con el propietario del repositorio y el líder del equipo que la prueba está autorizada;
- verificar las bases oficiales, los términos del proveedor y la política del repositorio sobre datos y credenciales;
- no enviar archivos Kaggle completos, etiquetas WRF, checkpoints privados ni secretos a un servicio remoto;
- empezar con características sintéticas o una muestra mínima autorizada, y registrar exactamente qué se envió;
- no tratar el acceso a un backend ni una cuenta IBM como requisito reproducible del proyecto.

Para el envío de Kaggle se conservan las restricciones de datos documentadas en las bases: entrenar y producir predicciones solo con el material oficial autorizado. No se usarán fuentes meteorológicas externas, leaderboard, etiquetas de `test.npz` ni predicciones de otros equipos para crear o seleccionar la corrección.

## Referencias

- [Qiskit SDK](https://github.com/Qiskit/qiskit) — SDK abierto para circuitos, operadores y primitivas cuánticas.
- [IBM Qiskit](https://www.ibm.com/quantum/qiskit) — descripción del SDK, compilación, ejecución y herramientas del ecosistema.
- [Qiskit Machine Learning](https://github.com/qiskit-community/qiskit-machine-learning) — QNN, kernels cuánticos y conectores de ML.
- [Documentación de Qiskit Machine Learning](https://qiskit-community.github.io/qiskit-machine-learning/) — API y guías; consultar la versión fijada al implementar.
- [Guía de transpilación de IBM Quantum](https://quantum.cloud.ibm.com/docs/guides/transpile) — adaptación de circuitos a las restricciones de un backend.
- [Flujo del modelo y mejora de Cordillera](FLUJO_MODELO_Y_MEJORA.md) — arquitectura actual y protocolo de aceptación.
- [Continuidad de experimentos](../CONTINUIDAD.md) — puntajes, estado y artefactos registrados por el equipo.

Esta propuesta no modifica los resultados vigentes ni implica que Cordillera ya use Qiskit. Cualquier resultado futuro debe añadirse a `CONTINUIDAD.md` con sus artefactos, hashes, comandos y límites, y al reporte solo después de reproducirlo.
