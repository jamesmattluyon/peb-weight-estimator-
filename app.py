import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.multioutput import MultiOutputRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import euclidean_distances
import os

try:
    import gspread
    from google.oauth2.service_account import Credentials
    GSPREAD_AVAILABLE = True
except ImportError:
    GSPREAD_AVAILABLE = False

st.set_page_config(page_title="GIC Steel Weight Estimator", layout="centered")
st.title("GIC Steel Weight Estimator")
st.markdown("Predict total steel weight per m² for your building project.")

# --- CONFIG ---
SPREADSHEET_URL = "https://docs.google.com/spreadsheets/d/1B3zF8r8SddmgRQfhF4wCSFAkzU8fGMJMTNRTSj8nYTM/edit?gid=0#gid=0"

NUM_FEATURES_ALL = [
    'building_area_m²', 'number_of_floors', 'eave_height_m', 'roof_slope',
    'bay_spacing_m', 'roof_dead_load_kPa', 'wind_speed_kph',
    'dist_from_seismic_km', 'mezzanine_area_m²', 'mezzanine_span_m',
    'mezzanine_dead_load_kpa', 'mezzanine_live_load_kpa', 'canopy_span_m',
    'canopy_area_m²', 'ridge_vent_area_m²', 'ridge_vent_span_m', 'rafter_length_m'
]

TARGETS = ['total_steel_weight_per_m²', 'purlin_weight_per_m²', 'mezzanine_weight_per_area_m²']

FEATURES_TO_REMOVE = [
    'number_of_floors', 'wind_speed_kph', 'mezzanine_area_m²', 'mezzanine_span_m',
    'mezzanine_dead_load_kpa', 'mezzanine_live_load_kpa', 'canopy_span_m',
    'canopy_area_m²', 'ridge_vent_area_m²', 'ridge_vent_span_m', 'building_area_m²',
    'eave_height_m', 'dist_from_seismic_km', 'roof_dead_load_kPa', 'rafter_length_m'
]


def engineer_features(df_input):
    """Calculates structural features and returns the updated DF plus new feature names."""
    df = df_input.copy()

    new_cols = [
        'rafter_density',
        'log_wind_moment',
        'log_span_x_height',
        'seismic_proximity',
        'gravity_moment'
    ]

    df['rafter_density'] = df['rafter_length_m'] / df['building_area_m²']
    df['wind_moment'] = df['eave_height_m'] * df['wind_speed_kph']
    df['log_wind_moment'] = np.log1p(df['wind_moment'])
    df['log_span_x_height'] = np.log1p(df['rafter_length_m'] * df['eave_height_m'])

    dist_clipped = df['dist_from_seismic_km'].clip(lower=2, upper=15)
    df['seismic_proximity'] = 1 / dist_clipped

    df['gravity_moment'] = df['roof_dead_load_kPa'] * (df['rafter_length_m'] ** 2)

    return df, new_cols


def find_similar_projects(input_dict, df_history, num_features, top_n=3):
    """Find similar historical projects using weighted euclidean distance."""
    input_df = pd.DataFrame([input_dict])
    input_df_engineered, _ = engineer_features(input_df)

    hist_features = df_history[num_features].copy()
    curr_features = input_df_engineered[num_features].copy()

    scaler = StandardScaler()
    hist_scaled = scaler.fit_transform(hist_features)
    curr_scaled = scaler.transform(curr_features)

    feature_weights = {
        'eave_height_m': 1.5,
        'rafter_length_m': 1.5,
        'bay_spacing_m': 1.0,
        'roof_slope': 0.2
    }

    for i, col in enumerate(num_features):
        weight = feature_weights.get(col, 1.0)
        hist_scaled[:, i] *= weight
        curr_scaled[:, i] *= weight

    distances = euclidean_distances(curr_scaled, hist_scaled).flatten()
    best_indices = distances.argsort()[:top_n]

    results = []
    for idx in best_indices:
        proj = df_history.iloc[idx]
        score = 1 / (1 + distances[idx])
        results.append({
            'JO': proj.get('JO', 'N/A'),
            'Match': f"{score:.1%}",
            'Height (m)': proj['eave_height_m'],
            'Span (m)': proj['rafter_length_m'],
            'Actual Weight (kg/m²)': round(proj['total_steel_weight_per_m²'], 2)
        })

    return pd.DataFrame(results)


EXCEL_FILE = os.path.join(os.path.dirname(__file__), "data", "PEB_WEIGHT_MASTER_DATABASE.xlsx")

# Fix mangled column names (² gets corrupted when reading xlsx)
COL_RENAME = {
    'building_area_m\ufffd': 'building_area_m²',
    'mezzanine_area_m\ufffd': 'mezzanine_area_m²',
    'canopy_area_m\ufffd': 'canopy_area_m²',
    'ridge_vent_area_m\ufffd': 'ridge_vent_area_m²',
    'total_steel_weight_per_m\ufffd': 'total_steel_weight_per_m²',
    'mezzanine_weight_per_area_m\ufffd': 'mezzanine_weight_per_area_m²',
    'rigid_frame_weight_per_m\ufffd': 'rigid_frame_weight_per_m²',
    'purlin_weight_per_m\ufffd': 'purlin_weight_per_m²',
    'girt_weight_per_m\ufffd': 'girt_weight_per_m²',
    'bracing_weight_per_m\ufffd': 'bracing_weight_per_m²',
}


def load_dataframe():
    """Load data from Google Sheets if credentials exist, otherwise from local Excel."""
    try:
        has_creds = GSPREAD_AVAILABLE and "gcp_service_account" in st.secrets
    except Exception:
        has_creds = False

    if has_creds:
        scopes = [
            "https://www.googleapis.com/auth/spreadsheets.readonly",
            "https://www.googleapis.com/auth/drive.readonly",
        ]
        creds = Credentials.from_service_account_info(
            st.secrets["gcp_service_account"], scopes=scopes
        )
        gc = gspread.authorize(creds)
        worksheet = gc.open_by_url(SPREADSHEET_URL).sheet1
        data = worksheet.get_all_values()
        df = pd.DataFrame(data[1:], columns=data[0])
        source = "Google Sheets"
    else:
        df = pd.read_excel(EXCEL_FILE)
        df.rename(columns=COL_RENAME, inplace=True)
        source = "Local Excel"
    return df, source


@st.cache_resource
def load_and_train_model():
    """Load data and train both models."""
    df, source = load_dataframe()

    for col in NUM_FEATURES_ALL + TARGETS:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    num_features = [f for f in NUM_FEATURES_ALL if f not in FEATURES_TO_REMOVE]

    df, created_features = engineer_features(df)
    num_features.extend(created_features)

    cat_features = ['Exposure']

    df.dropna(subset=num_features + TARGETS, inplace=True)
    df = df[df['total_steel_weight_per_m²'] > 0]

    # Filter
    mask = (
        (df['mezzanine_area_m²'] <= 0) &
        (df['total_steel_weight_per_m²'] < 70) &
        (df['rafter_length_m'] < 40) &
        (df['eave_height_m'] > 1) &
        (df['building_area_m²'] < 15000) &
        (df['roof_dead_load_kPa'] <= 1)
    )
    df_simple = df[mask].copy()

    # Outlier removal
    X_out = df_simple[num_features]
    y_out = df_simple[TARGETS]
    outlier_data = pd.concat([X_out, y_out['total_steel_weight_per_m²']], axis=1)
    iso = IsolationForest(contamination=0.10, random_state=42)
    outliers = iso.fit_predict(outlier_data)
    df_refined = df_simple[outliers == 1].copy()

    # Train
    X = df_refined[num_features + cat_features]
    y = df_refined[TARGETS]

    preprocessor = ColumnTransformer(
        transformers=[('num', RobustScaler(), num_features)]
    )

    # Random Forest model
    base_rf = RandomForestRegressor(
        n_estimators=100, max_depth=3, min_samples_leaf=3, random_state=42
    )
    model_rf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', MultiOutputRegressor(base_rf))
    ])

    # Huber Regressor model
    base_hr = HuberRegressor(epsilon=1.35)
    model_hr = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', MultiOutputRegressor(base_hr))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model_rf.fit(X_train, y_train)
    model_hr.fit(X_train, y_train)

    r2_rf = r2_score(y_test, model_rf.predict(X_test))
    r2_hr = r2_score(y_test, model_hr.predict(X_test))

    return model_rf, model_hr, num_features, r2_rf, r2_hr, df_refined, source


@st.cache_resource
def load_demo_model():
    """Train model with sample data for demo/testing purposes."""
    np.random.seed(42)
    n = 80

    sample_raw = pd.DataFrame({
        'building_area_m²': np.random.uniform(500, 10000, n),
        'eave_height_m': np.random.uniform(4, 14, n),
        'rafter_length_m': np.random.uniform(5, 35, n),
        'bay_spacing_m': np.random.uniform(4, 12, n),
        'roof_dead_load_kPa': np.random.uniform(0.1, 1.0, n),
        'wind_speed_kph': np.random.uniform(100, 300, n),
        'dist_from_seismic_km': np.random.uniform(1, 25, n),
        'roof_slope': np.random.uniform(3, 30, n),
        'mezzanine_area_m²': np.zeros(n),
        'Exposure': np.random.choice(['B', 'C', 'D'], n),
    })

    sample_raw, created_features = engineer_features(sample_raw)

    num_features = ['roof_slope', 'bay_spacing_m'] + created_features

    sample_targets = pd.DataFrame({
        'total_steel_weight_per_m²': 20 + sample_raw['rafter_density'] * 200 + sample_raw['log_wind_moment'] * 2 + np.random.normal(0, 3, n),
        'purlin_weight_per_m²': 5 + sample_raw['gravity_moment'] * 0.01 + np.random.normal(0, 1, n),
        'mezzanine_weight_per_area_m²': np.random.uniform(0, 5, n),
    })

    preprocessor = ColumnTransformer(
        transformers=[('num', RobustScaler(), num_features)]
    )

    base_rf = RandomForestRegressor(
        n_estimators=100, max_depth=3, min_samples_leaf=3, random_state=42
    )
    model_rf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', MultiOutputRegressor(base_rf))
    ])

    base_hr = HuberRegressor(epsilon=1.35)
    model_hr = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', MultiOutputRegressor(base_hr))
    ])

    X = sample_raw[num_features + ['Exposure']]
    y = sample_targets

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_rf.fit(X_train, y_train)
    model_hr.fit(X_train, y_train)

    r2_rf = r2_score(y_test, model_rf.predict(X_test))
    r2_hr = r2_score(y_test, model_hr.predict(X_test))

    # Create a fake history df for similarity
    sample_raw['total_steel_weight_per_m²'] = sample_targets['total_steel_weight_per_m²']
    sample_raw['JO'] = [f"DEMO-{i:04d}" for i in range(n)]

    return model_rf, model_hr, num_features, r2_rf, r2_hr, sample_raw


# --- LOAD MODEL ---
demo_mode = False
has_excel = os.path.exists(EXCEL_FILE)
try:
    has_gsheets = GSPREAD_AVAILABLE and "gcp_service_account" in st.secrets
except Exception:
    has_gsheets = False

if has_excel or has_gsheets:
    try:
        model_rf, model_hr, num_features, r2_rf, r2_hr, df_history, source = load_and_train_model()
        st.caption(f"RF R²: {r2_rf:.4f} | Huber R²: {r2_hr:.4f} | Source: {source}")
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.stop()
else:
    st.warning("No data file found. Running in **Demo Mode** with sample data.")
    model_rf, model_hr, num_features, r2_rf, r2_hr, df_history = load_demo_model()
    st.caption(f"Demo Mode | RF R²: {r2_rf:.4f} | Huber R²: {r2_hr:.4f}")
    demo_mode = True

# --- INPUT FORM ---
st.header("Project Parameters")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        building_area = st.number_input("Building Area (m²)", min_value=100.0, value=5100.0, step=100.0)
        eave_height = st.number_input("Eave Height (m)", min_value=1.0, value=9.0, step=0.5)
        rafter_length = st.number_input("Rafter Length (m)", min_value=1.0, value=25.0, step=0.5)
        bay_spacing = st.number_input("Bay Spacing (m)", min_value=1.0, value=7.5, step=0.5)
        roof_slope = st.number_input("Roof Slope (degrees)", min_value=0.0, value=10.0, step=0.5)

    with col2:
        roof_dead_load = st.number_input("Roof Dead Load (kPa)", min_value=0.0, value=0.55, step=0.05)
        wind_speed = st.number_input("Wind Speed (kph)", min_value=50.0, value=250.0, step=10.0)
        dist_seismic = st.number_input("Distance from Seismic Source (km)", min_value=0.0, value=5.5, step=0.5)
        exposure = st.selectbox("Exposure Category", options=["B", "C", "D"], index=1)

    submitted = st.form_submit_button("Predict Steel Weight", use_container_width=True)

# --- PREDICTION ---
if submitted:
    input_dict = {
        'building_area_m²': building_area,
        'eave_height_m': eave_height,
        'rafter_length_m': rafter_length,
        'bay_spacing_m': bay_spacing,
        'roof_dead_load_kPa': roof_dead_load,
        'wind_speed_kph': wind_speed,
        'dist_from_seismic_km': dist_seismic,
        'roof_slope': roof_slope,
        'mezzanine_area_m²': 0,
    }

    input_df = pd.DataFrame([input_dict])
    input_df_engineered, _ = engineer_features(input_df)

    prediction_rf = model_rf.predict(input_df_engineered)[0]
    prediction_hr = model_hr.predict(input_df_engineered)[0]

    st.divider()
    st.header("Prediction Results")

    st.subheader("Random Forest Model")
    rf_col1, rf_col2, rf_col3 = st.columns(3)
    rf_col1.metric("Total Steel Weight", f"{prediction_rf[0]:.2f} kg/m²")
    rf_col2.metric("Purlin Weight", f"{prediction_rf[1]:.2f} kg/m²")
    rf_col3.metric("Mezzanine Weight", f"{prediction_rf[2]:.2f} kg/m²")

    st.subheader("Huber Regressor Model")
    hr_col1, hr_col2, hr_col3 = st.columns(3)
    hr_col1.metric("Total Steel Weight", f"{prediction_hr[0]:.2f} kg/m²")
    hr_col2.metric("Purlin Weight", f"{prediction_hr[1]:.2f} kg/m²")
    hr_col3.metric("Mezzanine Weight", f"{prediction_hr[2]:.2f} kg/m²")

    total_rf_kg = prediction_rf[0] * building_area
    st.info(f"Estimated total steel (RF) for {building_area:.0f} m² building: **{total_rf_kg:,.0f} kg** ({total_rf_kg/1000:,.1f} tons)")

    # --- SIMILAR PROJECTS ---
    st.divider()
    st.header("Similar Historical Projects")
    similar_df = find_similar_projects(input_dict, df_history, num_features)
    st.dataframe(similar_df, use_container_width=True, hide_index=True)
