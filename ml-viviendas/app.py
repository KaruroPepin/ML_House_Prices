import streamlit as st
import joblib
import pandas as pd

# --- Configuración de la página ---
st.set_page_config(
    page_title="Predictor de viviendas · California",
    page_icon="🏠",
    layout="centered"
)

# --- Cargar el modelo ---
@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_viviendas.pkl')

modelo = cargar_modelo()

# --- Título ---
st.title("🏠 Predictor de precios de viviendas")
st.markdown("Ingresa las características de una vivienda en California y obtén una estimación de su precio.")
st.divider()

# --- Inputs del usuario ---
col1, col2 = st.columns(2)

with col1:
    medinc = st.slider(
        "Ingreso medio del vecindario (×$10k)",
        min_value=0.5, max_value=15.0, value=5.0, step=0.1
    )
    house_age = st.slider(
        "Antigüedad de la vivienda (años)",
        min_value=1, max_value=52, value=20
    )
    ave_rooms = st.slider(
        "Habitaciones promedio",
        min_value=1.0, max_value=15.0, value=6.0, step=0.5
    )
    ave_bedrms = st.slider(
        "Dormitorios promedio",
        min_value=0.5, max_value=5.0, value=1.1, step=0.1
    )

with col2:
    population = st.number_input(
        "Población del bloque",
        min_value=10, max_value=10000, value=1200, step=50
    )
    ave_occup = st.slider(
        "Ocupantes por hogar",
        min_value=1.0, max_value=10.0, value=3.0, step=0.1
    )
    latitude = st.slider(
        "Latitud",
        min_value=32.5, max_value=42.0, value=34.0, step=0.1
    )
    longitude = st.slider(
        "Longitud",
        min_value=-124.0, max_value=-114.0, value=-118.0, step=0.1
    )

# --- Predicción ---
st.divider()

if st.button("Estimar precio", type="primary", use_container_width=True):
    datos = pd.DataFrame([{
        'MedInc':     medinc,
        'HouseAge':   house_age,
        'AveRooms':   ave_rooms,
        'AveBedrms':  ave_bedrms,
        'Population': population,
        'AveOccup':   ave_occup,
        'Latitude':   latitude,
        'Longitude':  longitude
    }])

    precio = modelo.predict(datos)[0]
    precio_dolares = precio * 100_000

    st.success(f"### Precio estimado: ${precio_dolares:,.0f}")

    # Desglose visual
    st.markdown("**Factores clave de esta estimación:**")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Ingreso del vecindario", f"${medinc*10_000:,.0f}/año")
    col_b.metric("Antigüedad", f"{house_age} años")
    col_c.metric("Habitaciones", f"{ave_rooms:.1f} prom.")

# --- Footer ---
st.divider()
st.caption("Modelo: XGBoost optimizado con GridSearchCV · Dataset: California Housing (sklearn) · R² = 84.09%")