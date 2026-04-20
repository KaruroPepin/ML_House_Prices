# ML_House_Prices# Predictor de Precios de Viviendas en California

Proyecto de Machine Learning completo que predice el precio de viviendas en California usando técnicas progresivas desde regresión lineal hasta XGBoost optimizado, desplegado como aplicación web con Streamlit.

---

## Resultados del modelo

| Modelo | R² | MAE |
|---|---|---|
| Regresión lineal | 57.58% | ~$50,000 |
| Random Forest | 80.51% | $32,754 |
| **XGBoost optimizado** | **84.09%** | **$29,659** |

---

## Estructura del proyecto

```
ml-viviendas/
│
├── fase1_exploracion.ipynb       # EDA y exploración del dataset
├── fase2_modelo.ipynb            # Regresión lineal baseline
├── fase3_random_forest.ipynb     # Decision Tree y Random Forest
├── fase4_optimizacion.ipynb      # XGBoost + GridSearchCV + Pipelines
├── modelo_viviendas.pkl          # Modelo entrenado serializado
├── app.py                        # Aplicación web con Streamlit
└── README.md
```

---

## Dataset

**California Housing Dataset** — incluido en scikit-learn, no requiere descarga manual.

```python
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing(as_frame=True)
```

### Variables del dataset

| Variable | Descripción |
|---|---|
| `MedInc` | Ingreso medio del vecindario (×$10k) |
| `HouseAge` | Antigüedad de la vivienda en años |
| `AveRooms` | Promedio de habitaciones por hogar |
| `AveBedrms` | Promedio de dormitorios por hogar |
| `Population` | Población del bloque |
| `AveOccup` | Promedio de ocupantes por hogar |
| `Latitude` | Latitud geográfica |
| `Longitude` | Longitud geográfica |
| `MedHouseVal` | **Precio medio de la vivienda** (variable objetivo, ×$100k) |

---

## Instalación

### Requisitos

- Python 3.8 o superior
- pip

### Instalar dependencias

```bash
pip install jupyter pandas numpy matplotlib seaborn scikit-learn xgboost streamlit joblib
```

---

## Uso

### 1. Exploración y entrenamiento

Abre los notebooks en orden en VS Code o Jupyter:

```bash
# Abrir Jupyter en el navegador (opcional)
jupyter notebook
```

Ejecuta los notebooks en este orden:

1. `fase1_exploracion.ipynb` — análisis exploratorio
2. `fase2_modelo.ipynb` — regresión lineal
3. `fase3_random_forest.ipynb` — Random Forest
4. `fase4_optimizacion.ipynb` — XGBoost optimizado y guardado del modelo

### 2. Lanzar la aplicación web

```bash
streamlit run app.py
```

La app se abre automáticamente en `http://localhost:8501`.

---

## Metodología

### Fase 1 — Análisis exploratorio (EDA)
- Carga del dataset con scikit-learn
- Revisión de valores nulos y tipos de datos
- Visualización de la distribución de precios
- Mapa de correlación entre variables
- Hallazgo clave: `MedInc` tiene la mayor correlación con el precio (≈ 0.69)

### Fase 2 — Regresión lineal (baseline)
- Split 80/20 entrenamiento/prueba con `train_test_split`
- Entrenamiento de `LinearRegression`
- Evaluación con MAE, RMSE y R²
- R² baseline: **57.58%**

### Fase 3 — Random Forest
- Comparación con `DecisionTreeRegressor`
- Demostración de overfitting en árbol sin restricciones
- `RandomForestRegressor` con 100 estimadores
- Cross-validation de 5 folds para evaluación honesta
- Importancia de variables: `MedInc` y ubicación geográfica dominan
- R²: **80.51%** (+22.93 puntos sobre baseline)

### Fase 4 — XGBoost optimizado
- Pipeline con `StandardScaler` + `XGBRegressor`
- Búsqueda de hiperparámetros con `GridSearchCV` (18 combinaciones × 5 folds)
- Mejores hiperparámetros encontrados automáticamente
- Serialización del modelo con `joblib`
- R² final: **84.09%** (+26.51 puntos sobre baseline)

---

## Aplicación web

La app construida con Streamlit permite:

- Ajustar todas las variables de entrada con sliders interactivos
- Obtener el precio estimado al instante
- Ver un desglose de los factores clave de la estimación

### Captura de pantalla

```
┌─────────────────────────────────────────────┐
│  🏠 Predictor de precios de viviendas        │
│  California · XGBoost · R² = 84.09%         │
├──────────────────┬──────────────────────────┤
│  Ingreso medio   │  Población del bloque    │
│  Antigüedad      │  Ocupantes por hogar     │
│  Habitaciones    │  Latitud / Longitud      │
├──────────────────┴──────────────────────────┤
│        [ Estimar precio ]                   │
│                                             │
│   Precio estimado: $287,450                 │
└─────────────────────────────────────────────┘
```

---

## Stack tecnológico

| Categoría | Herramienta |
|---|---|
| Lenguaje | Python 3 |
| Entorno | Jupyter Notebook / VS Code |
| Manipulación de datos | pandas, numpy |
| Visualización | matplotlib, seaborn |
| Machine Learning | scikit-learn, XGBoost |
| Interfaz web | Streamlit |
| Serialización | joblib |
| Dataset | sklearn.datasets (open source) |

---

## Conceptos aprendidos

- Análisis exploratorio de datos (EDA)
- Train/test split y validación cruzada (cross-validation)
- Métricas de regresión: MAE, RMSE, R²
- Overfitting vs underfitting
- Feature importance con Random Forest
- Pipelines de scikit-learn
- Optimización de hiperparámetros con GridSearchCV
- Despliegue de modelos con Streamlit

---

## Próximos pasos

- [ ] Incorporar datos externos (índices económicos, tasas de interés)
- [ ] Probar modelos de series de tiempo para predicción temporal
- [ ] Migrar el pipeline a Azure Machine Learning
- [ ] Implementar reentrenamiento automático con nuevos datos
- [ ] Añadir monitoreo de drift del modelo en producción

---

## Licencia

Proyecto de aprendizaje de uso libre. Dataset original de StatLib, distribuido con scikit-learn bajo licencia BSD.