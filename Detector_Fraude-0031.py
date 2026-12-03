# Arevalo Rafael NC: 0031
# UIII Act 10 - Deteccion de lavado de dinero

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

print("=" * 50)
print("DETECTOR DE LAVADO DE DINERO")
print("=" * 50)

# 1. Crear carpeta de datos
os.makedirs("datos-0031", exist_ok=True)

# 2. Crear conjunto de datos
datos_lavado_dinero = {
    "Cuenta_ID": [f"CTA-{i:03d}" for i in range(1, 13)],
    "Depositos_Efectivo_Mes": [2, 3, 45, 52, 1, 3, 2, 4, 48, 55, 42, 50],
    "Paises_Destino": [1, 1, 9, 11, 1, 2, 1, 1, 8, 10, 9, 12],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]
}

df = pd.DataFrame(datos_lavado_dinero)

# 3. Guardar CSV
df.to_csv(
    "datos-0777/transacciones-0031.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDATOS ORIGINALES:")
print(df.to_string(index=False))

# 4. Seleccionar características
X = df[[
    "Depositos_Efectivo_Mes",
    "Paises_Destino"
]]

# 5. Normalizar datos
escalador = StandardScaler()
X_escalado = escalador.fit_transform(X)

# 6. Seleccionar datos para entrenamiento
mascara = df["Etiqueta"].isin([0, -1])
X_entrenamiento = X_escalado[mascara]

# 7. Crear modelo semisupervisado
modelo = IsolationForest(
    n_estimators=200,
    contamination=0.25,
    random_state=42
)

modelo.fit(X_entrenamiento)

# 8. Realizar predicciones
predicciones = modelo.predict(X_escalado)

df["Resultado_Modelo"] = [
    "Inusual" if p == -1 else "Normal"
    for p in predicciones
]

df["Prediccion"] = [
    1 if p == -1 else 0
    for p in predicciones
]

# 9. Mostrar resultados
df["Resultado_Final"] = df.apply(
    lambda fila:
    "Normal confirmada" if fila["Etiqueta"] == 0
    else "Sospechosa confirmada" if fila["Etiqueta"] == 1
    else "Posible actividad inusual" if fila["Prediccion"] == 1
    else "Sin anomalia detectada",
    axis=1
)

print("\nRESULTADOS DE DETECCION:")
print(df[[
    "Cuenta_ID",
    "Depositos_Efectivo_Mes",
    "Paises_Destino",
    "Etiqueta",
    "Resultado_Modelo",
    "Resultado_Final"
]].to_string(index=False))

# 10. Evaluar con datos etiquetados
mascara_eval = df["Etiqueta"].isin([0, 1])

y_real = df.loc[mascara_eval, "Etiqueta"]
y_pred = df.loc[mascara_eval, "Prediccion"]

print("\nMATRIZ DE CONFUSION:")
print(confusion_matrix(y_real, y_pred, labels=[0, 1]))

print("\nREPORTE DE CLASIFICACION:")
print(classification_report(
    y_real,
    y_pred,
    labels=[0, 1],
    target_names=["Normal", "Sospechosa"],
    zero_division=0
))

# 11. Guardar resultados
df.to_csv(
    "datos-0777/resultados-deteccion-0031.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nPROCESO TERMINADO")
print("Archivos guardados correctamente.")
print("Arevalo Rafael NC:0031")