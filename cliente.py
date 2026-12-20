"""CE_5073 3.2. Cliente que envía dos flores a cada clasificador Iris."""

import requests

URL_BASE = "http://127.0.0.1:8000"
RUTAS = ["/predict/logistic", "/predict/svm", "/predict/tree", "/predict/knn"]

# Medidas del pétalo en centímetros. El servidor aplica el escalado.
FLORES = [
    {"longitud_petalo": 1.4, "anchura_petalo": 0.2},
    {"longitud_petalo": 5.8, "anchura_petalo": 2.2},
]


def main():
    enviadas = 0
    correctas = 0

    # Cada modelo recibe las mismas dos flores para comparar las respuestas.
    for ruta in RUTAS:
        for flor in FLORES:
            enviadas += 1
            try:
                respuesta = requests.post(URL_BASE + ruta, json=flor, timeout=10)
                print(f"{enviadas}. POST {ruta} | HTTP {respuesta.status_code}")
                respuesta.raise_for_status()
                datos = respuesta.json()
                print(
                    f"   {datos['modelo']} | {datos['longitud_petalo']} x "
                    f"{datos['anchura_petalo']} cm | {datos['especie']} | "
                    f"target={datos['target']}"
                )
                correctas += 1
            except (requests.RequestException, KeyError, TypeError) as error:
                print(f"   Error en {ruta}: {error}")

    print(f"\nRespuestas recibidas sin error: {correctas}/{enviadas}")


if __name__ == "__main__":
    main()
