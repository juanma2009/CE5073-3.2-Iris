"""CE_5073 3.2. Predicción de la especie de una flor Iris con Flask."""

import math
import pickle
from pathlib import Path

from flask import Flask, jsonify, request

app = Flask(__name__)
ruta_modelos = Path(__file__).resolve().parent / "modelos"
especies = ["Iris Setosa", "Iris Versicolour", "Iris Virginica"]


# 1. Cargar una sola vez los archivos generados por entrenamiento.py.
def cargar(nombre):
    with open(ruta_modelos / f"{nombre}.pkl", "rb") as archivo:
        return pickle.load(archivo)


escalador = cargar("escalador")
modelos = {
    "regresion_logistica": cargar("regresion_logistica"),
    "svm": cargar("svm"),
    "arbol_decision": cargar("arbol_decision"),
    "knn": cargar("knn"),
}


# 2. Leer las medidas del cliente JSON o del formulario web.
def predecir(nombre):
    datos = request.get_json(silent=True) if request.is_json else request.form

    try:
        longitud = datos["longitud_petalo"]
        anchura = datos["anchura_petalo"]
        if isinstance(longitud, bool) or isinstance(anchura, bool):
            raise ValueError
        longitud, anchura = float(longitud), float(anchura)
        if not all(math.isfinite(x) and x > 0 for x in (longitud, anchura)):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        return jsonify(error="Indica longitud_petalo y anchura_petalo positivas en cm."), 400

    # Conservar el orden de los atributos y el escalado del entrenamiento.
    entrada = escalador.transform([[longitud, anchura]])
    resultado = int(modelos[nombre].predict(entrada)[0])

    return jsonify(
        modelo=nombre,
        longitud_petalo=longitud,
        anchura_petalo=anchura,
        target=resultado,
        especie=especies[resultado],
    )


# 3. Un servicio POST por cada clasificador.
@app.post("/predict/logistic")
def regresion_logistica():
    return predecir("regresion_logistica")


@app.post("/predict/svm")
def svm():
    return predecir("svm")


@app.post("/predict/tree")
def arbol_decision():
    return predecir("arbol_decision")


@app.post("/predict/knn")
def knn():
    return predecir("knn")


# 4. Probar los mismos servicios desde el navegador.
@app.get("/")
def inicio():
    return """
    <!doctype html>
    <html lang="es">
    <meta charset="utf-8">
    <title>Clasificación de flores Iris</title>
    <h1>Clasificación de flores Iris</h1>
    <form method="post">
      <p><label>Longitud del pétalo (cm)
        <input name="longitud_petalo" type="number" step="any" min="0" required>
      </label></p>
      <p><label>Anchura del pétalo (cm)
        <input name="anchura_petalo" type="number" step="any" min="0" required>
      </label></p>
      <p>Elige el modelo para obtener la predicción en JSON.</p>
      <button formaction="/predict/logistic">Regresión logística</button>
      <button formaction="/predict/svm">SVM</button>
      <button formaction="/predict/tree">Árbol de decisión</button>
      <button formaction="/predict/knn">KNN</button>
    </form>
    </html>
    """


if __name__ == "__main__":
    print("Escalador y 4 modelos cargados correctamente.")
    app.run(host="127.0.0.1", port=8000)
