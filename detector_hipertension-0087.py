# Alonso López García NC = 0087 | Fecha 3/12/2026
print("Alonso López García NC = 0087 | Fecha 3/12/2026")
print("Ejercicio No 34: Diagnóstico de hipertensión arterial")

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

os.makedirs("datos", exist_ok=True)
np.random.seed(42)

# 1. Generamos los datos de los pacientes
datos_hipertension = {
    "Paciente_ID": [f"HTA-{i:03d}" for i in range(1, 13)],
    "Presion_Sistolica": [115, 118, 155, 165, 112, 120, 116, 114, 160, 170, 152, 162],
    "Presion_Diastolica": [75, 78, 98, 105, 72, 79, 76, 74, 100, 108, 96, 102],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]
}

# 2. Convertimos los datos en un DataFrame
df = pd.DataFrame(datos_hipertension)

# Guardamos los datos en un archivo CSV
df.to_csv("datos/hipertension.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(
    df["Etiqueta"].value_counts().rename({
        -1: "Sin Etiquetar (-1)",
        0: "Normotenso (0)",
        1: "Hipertenso (1)"
    })
)

# 3. Separamos las características y las etiquetas
X = df[["Presion_Sistolica", "Presion_Diastolica"]]
y_semi = df["Etiqueta"]

# 4. Estandarizamos los datos
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 5. Definimos el algoritmo base
modelo_base = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 6. Creamos el modelo semisupervisado
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 7. Entrenamos el modelo con los datos etiquetados y sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# 8. Obtenemos las predicciones finales
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)

df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "Normotenso",
    1: "HIPERTENSIÓN DETECTADA"
})

# 9. Mostramos los resultados
print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())

print("\nEjemplos de pacientes diagnosticados automáticamente:")
print(
    df[
        (df["Etiqueta"] == -1) &
        (df["Prediccion_Final"] == 1)
    ].head(5)
)

# 10. Generamos las gráficas
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Datos iniciales
sns.scatterplot(
    data=df,
    x="Presion_Sistolica",
    y="Presion_Diastolica",
    hue="Etiqueta",
    palette={
        -1: "lightgray",
        0: "dodgerblue",
        1: "crimson"
    },
    s=100,
    ax=axes[0]
)

axes[0].set_title("1. Datos Iniciales (Pacientes Sin Etiquetar en Gris) - 0087")
axes[0].set_xlabel("Presión Sistólica (mmHg)")
axes[0].set_ylabel("Presión Diastólica (mmHg)")

# Gráfica 2: Resultados del modelo semisupervisado
sns.scatterplot(
    data=df,
    x="Presion_Sistolica",
    y="Presion_Diastolica",
    hue="Estado_Final",
    palette={
        "Normotenso": "dodgerblue",
        "HIPERTENSIÓN DETECTADA": "crimson"
    },
    s=100,
    ax=axes[1]
)

axes[1].set_title("2. Resultado Semisupervisado - 0087")
axes[1].set_xlabel("Presión Sistólica (mmHg)")
axes[1].set_ylabel("Presión Diastólica (mmHg)")

plt.tight_layout()
plt.show()

# 11. Mostramos la tabla completa
print("\n--- TABLA FINAL DE DIAGNÓSTICOS ---")
print(df.to_string(index=False))

# Guardamos los resultados finales
df.to_csv("datos/resultados_hipertension.csv", index=False)

print("\nArchivos guardados correctamente en la carpeta datos.")
