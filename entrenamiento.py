
import pickle
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Cargar el conjunto de datos Iris
iris = load_iris()

# 2. Seleccionar longitud y anchura del pétalo
X = iris.data[:, 2:4]
y = iris.target

# 3. Dividir los datos en entrenamiento (70%) y prueba (30%)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 4. Normalizar los datos
escalador = StandardScaler()

X_train = escalador.fit_transform(X_train)
X_test = escalador.transform(X_test)

# 5. Comprobar la preparación de los datos
print("Total de muestras:", len(X))
print("Atributos utilizados:", iris.feature_names[2:4])
print("Muestras de entrenamiento:", len(X_train))
print("Muestras de prueba:", len(X_test))
print("Media:", X_train.mean(axis=0).round(2))
print("Desviación típica:", X_train.std(axis=0).round(2))

# 6. Configurar los cuatro modelos de clasificación

modelos = {
    "regresion_logistica": LogisticRegression(
        max_iter=1000
    ),
    "svm": SVC(
        kernel="rbf"
    ),
    "arbol_decision": DecisionTreeClassifier(
        random_state=42
    ),
    "knn": KNeighborsClassifier(
        n_neighbors=5
    )
}
# 7. Entrenar y evaluar los modelos

print("\nRESULTADOS DE LOS MODELOS")
print("----------------------------------------")

for nombre, modelo in modelos.items():

    # Entrenar el modelo
    modelo.fit(X_train, y_train)

    # Realizar predicciones
    predicciones = modelo.predict(X_test)

    # Calcular la exactitud
    exactitud = accuracy_score(y_test, predicciones)

    # Calcular el número de aciertos
    aciertos = (predicciones == y_test).sum()

    # Mostrar los resultados
    print(f"Modelo: {nombre}")
    print(f"Exactitud: {exactitud:.2%}")
    print(f"Aciertos: {aciertos}/{len(y_test)}")
    print("----------------------------------------")

    # 8. Serialización de los modelos

# Crear el directorio donde se guardarán los modelos
ruta_modelos = Path(__file__).resolve().parent / "modelos"
ruta_modelos.mkdir(exist_ok=True)

# Guardar el escalador
with open(ruta_modelos / "escalador.pkl", "wb") as archivo:
    pickle.dump(escalador, archivo)

print("\nEscalador guardado correctamente")

# Guardar los cuatro modelos entrenados
for nombre, modelo in modelos.items():

    ruta_archivo = ruta_modelos / f"{nombre}.pkl"

    with open(ruta_archivo, "wb") as archivo:
        pickle.dump(modelo, archivo)

    print(f"Modelo guardado: {nombre}.pkl")

print("\nSerialización finalizada correctamente")