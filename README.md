# Clasificación de flores Iris · CE_5073 3.2

El proyecto predice la especie de una flor a partir de la **longitud** y la **anchura del pétalo**, en centímetros. Entrena cuatro clasificadores con scikit-learn y permite consultar cada uno desde un formulario web o desde un cliente Python.

## Ejecución

Abre una terminal con Conda en la carpeta del proyecto. En Windows puedes utilizar Anaconda Prompt.

### 1. Crear el entorno

Ejecuta este comando una sola vez. Si el entorno `iris-ce5073` ya está creado con las dependencias del proyecto, pasa al siguiente apartado.

```bash
conda env create -f environment.yml
```

### 2. Entrenar y arrancar Flask

```bash
conda activate iris-ce5073
python entrenamiento.py
python servidor.py
```

El entrenamiento genera los cuatro modelos y el escalador en `modelos/` mediante Pickle. Al ejecutar el proyecto por primera vez, conviene regenerar los cinco archivos en el mismo entorno en el que se ejecutará el servidor. Carga únicamente archivos Pickle de confianza.

Con el servidor en ejecución, abre [el formulario local](http://127.0.0.1:8000/). Introduce las dos medidas y selecciona uno de los cuatro modelos. El navegador mostrará la respuesta en JSON.

### 3. Ejecutar el cliente

Deja Flask en ejecución. En una segunda terminal, desde la misma carpeta, ejecuta lo siguiente.

```bash
conda activate iris-ce5073
python cliente.py
```

El cliente envía dos flores a cada modelo y muestra el estado HTTP, las medidas, la especie y la etiqueta. Al finalizar las ocho solicitudes debe aparecer `Respuestas recibidas sin error: 8/8`. Para detener Flask, pulsa `Ctrl+C` en la primera terminal.

## Datos y evaluación

El conjunto Iris se carga con `load_iris()`. De sus cuatro atributos se seleccionan las columnas 2 y 3, correspondientes al pétalo. Las etiquetas son 0 para Iris Setosa, 1 para Iris Versicolour y 2 para Iris Virginica.

La división estratificada conserva la proporción de las tres clases. Con `random_state=42`, se destinan 105 muestras al entrenamiento (70 %) y 45 a la prueba (30 %). El escalador `StandardScaler` calcula la media y la desviación típica solo con las 105 muestras de entrenamiento. El mismo escalador transforma las muestras de prueba y las nuevas flores.

| Clasificador | Servicio HTTP | Aciertos en prueba | Exactitud |
|---|---|---:|---:|
| Regresión logística | `POST /predict/logistic` | 41/45 | 91,11 % |
| SVM con núcleo RBF | `POST /predict/svm` | 41/45 | 91,11 % |
| Árbol de decisión | `POST /predict/tree` | 43/45 | 95,56 % |
| K vecinos más cercanos (k = 5) | `POST /predict/knn` | 41/45 | 91,11 % |

En esta partición, el árbol de decisión clasificó correctamente dos flores más que cada uno de los otros modelos.

## Ejemplo de predicción

Los cuatro servicios reciben las medidas originales en centímetros. El servidor aplica la normalización antes de predecir.

**Petición** a `POST /predict/logistic`

```json
{
  "longitud_petalo": 1.4,
  "anchura_petalo": 0.2
}
```

**Respuesta** con estado HTTP 200

```json
{
  "modelo": "regresion_logistica",
  "longitud_petalo": 1.4,
  "anchura_petalo": 0.2,
  "target": 0,
  "especie": "Iris Setosa"
}
```

## Prueba de los servicios

| Longitud del pétalo | Anchura del pétalo | Predicción de los cuatro modelos | Respuestas HTTP 200 |
|---:|---:|---|---:|
| 1,4 cm | 0,2 cm | Iris Setosa (0) | 4/4 |
| 5,8 cm | 2,2 cm | Iris Virginica (2) | 4/4 |

Las ocho respuestas confirman el funcionamiento de la comunicación entre el cliente y el servidor. La exactitud de cada clasificador se calcula por separado con las 45 muestras de prueba.
