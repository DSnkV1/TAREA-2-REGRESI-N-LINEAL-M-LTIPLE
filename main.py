# Tarea 2: Regresión Lineal Múltiple

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Datos entregados
datos = {
    'Superficie_m2': [50, 70, 65, 90, 45],
    'Num_Habitaciones': [1, 2, 2, 3, 1],
    'Distancia_Metro_km': [0.5, 1.2, 0.8, 0.2, 2.0],
    'Precio_UF': [2500, 3800, 3500, 5200, 2100]
}

# Creación del DataFrame
df = pd.DataFrame(datos)
print("Datos originales:\n", df, "\n")

# Separaración de variables independientes y dependientes.
X = df[['Superficie_m2', 'Num_Habitaciones', 'Distancia_Metro_km']]
y = df['Precio_UF']

# Creación del modelo
modelo = LinearRegression()
modelo.fit(X, y)

# Predicciones del modelo
y_pred = modelo.predict(X)

# Evaluación de rendimiento
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print("Predicciones del modelo:\n", y_pred, "\n")
print("Coeficientes:", modelo.coef_)
print("Intercepto:", modelo.intercept_, "\n")

print("Error cuadrático medio (MSE):", round(mse, 2))
print("Coeficiente de determinación (R²):", round(r2, 4))

# Ejemplo: predicción de un nuevo departamento
nuevo = pd.DataFrame({
    'Superficie_m2': [80],
    'Num_Habitaciones': [2],
    'Distancia_Metro_km': [0.5]
})
prediccion = modelo.predict(nuevo)
print(f"\nEjemplo: Precio estimado para un depto de 80 m², 2 hab., a 0.5 km del metro: {prediccion[0]:.2f} UF")
