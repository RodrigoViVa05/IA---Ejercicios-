# Tarea: Clasificación con KNN

Materia: Fundamentos de Inteligencia Artificial
Alumno: Rodrigo Villegas Valdez
No. de control: 23170371

## Descripción

Clasificador KNN que determina el **grado de madurez de un tomate** (Verde, Pintón, Maduro o Sobremaduro) a partir de
cuatro mediciones: matiz del color, firmeza, grados Brix y emisión de etileno. El dataset es simulado y tiene
12,000 registros (3,000 por etapa).

## Archivos

| Archivo | Contenido |
|---|---|
| `modelo_knn_tomate.ipynb` | Cuaderno completo: dataset, exploración, KNN manual, ajuste de K, evaluación |
| `dataset_madurez_tomate.csv` | Dataset de 12,000 registros |
| `modelo_knn_tomate.joblib` | Modelo entrenado (escalador + KNN) |
| `requirements.txt` | Librerías necesarias |

## Contenido del cuaderno

1. Planteamiento del problema y explicación de KNN.
2. Generación del dataset con distribuciones normales multivariadas (variables correlacionadas, etapas traslapadas).
3. Exploración: datos faltantes, balance de clases, cajas, dispersión y correlación.
4. División 75 % entrenamiento / 25 % prueba, estratificada.
5. KNN programado desde cero con NumPy y comparación con scikit-learn.
6. Efecto de escalar las variables.
7. Selección de K con validación cruzada de 5 partes y `GridSearchCV` (K, `weights`, distancia).
8. Evaluación final: exactitud, reporte por clase, matriz de confusión y análisis de errores.
9. Curva de exactitud según tamaño de entrenamiento y regiones de decisión.
10. Clasificación de frutos nuevos con probabilidades y guardado del modelo.

## Resultados

- Mejores parámetros: K = 13, distancia Manhattan, votos uniformes.
- Exactitud en prueba: **91.9 %** (entrenamiento 92.2 %).
- Verde se reconoce casi sin errores; todos los fallos son entre etapas contiguas, sobre todo en Maduro.

## Ejecución

```bash
pip install -r requirements.txt
jupyter notebook modelo_knn_tomate.ipynb
```

Uso del modelo guardado:

```python
import joblib, numpy as np
modelo = joblib.load("modelo_knn_tomate.joblib")
print(modelo.predict(np.array([[40, 20, 5.0, 2.4]])))   # ['Maduro']
```
