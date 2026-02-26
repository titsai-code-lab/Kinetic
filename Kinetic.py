import streamlit as st
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import plotly.graph_objects as go

st.set_page_config(page_title="SPR/BLI Kinetic Analysis", layout="wide")

def langmuir_1_to_1(t, conc, ka, kd, rmax, t_assoc):
    """1:1 Langmuir binding model for association and dissociation."""
    response = np.zeros_like(t)
    
    # Association phase
    mask_assoc = t <= t_assoc
    t_assoc_array = t[mask_assoc]
    kobs = ka * conc + kd
    
    if kobs > 0:
        req = (ka * conc * rmax) / kobs
        response[mask_assoc] = req * (1 - np.exp(-kobs * t_assoc_array))
        
        # Dissociation phase
        mask_dissoc = t > t_assoc
        if np.any(mask_dissoc):
            t_dissoc_array = t[mask_dissoc]
            r_t_assoc = req * (1 - np.exp(-kobs * t_assoc))
            response[mask_dissoc] = r_t_assoc * np.exp(-kd * (t_dissoc_array - t_assoc))
            
    return response

def global_residuals(params, t, response_matrix, conc_array, t_assoc):
    """Calculate residuals for global fitting across all concentrations."""
    ka, kd, rmax = params
    residuals = []
    for i, conc in enumerate(conc_array):
        model_y = langmuir_1_to_1(t, conc, ka, kd, rmax, t_assoc)
        residuals.append(response_matrix[:, i] - model_y)
    return np.concatenate(residuals)

st.title("Kinetic Analysis Web App")
st.markdown("A Streamlit app inspired by KinetiHub for analyzing biosensor data (SPR/Octet BLI) and extracting **$k_a$**, **$k_d$**, and **$K_D$** via 1:1 Langmuir global fitting.")

st.sidebar.header("Data Input")
use_sample = st.sidebar.checkbox("Use sample Octet/SPR data", value=True)

if use_sample:
    # Synthetic antibody-antigen binding data
    t_data = np.linspace(0, 300, 300)
    conc_array = np.array([10e-9, 20e-9, 40e-9, 80e-9])
    t_assoc = 150.0
    ka_true, kd_true, rmax_true = 2e5, 1e-3, 1.5
    
    df = pd.DataFrame({"Time (s)": t_data})
    for c in conc_array:
        y = langmuir_1_to_1(t_data, c, ka_true, kd_true, rmax_true, t_assoc)
        df[f"{c*1e9} nM"] = y + np.random.normal(0, 0.02, size=len(t_data))
    
    conc_input = "10e-9, 20e-9, 40e-9, 80e-9"
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV (Col 1: Time, Cols 2+: Responses)", type=['csv'])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        t_data = df.iloc[:, 0].values
    else:
        st.info("Please upload a CSV file or check 'Use sample data'.")
        st.stop()
        
    conc_input = st.sidebar.text_input("Concentrations (M), comma-separated", "10e-9, 20e-9, 40e-9, 80e-9")
    t_assoc = st.sidebar.number_input("Association Time (s)", min_value=1.0, value=150.0)

try:
    conc_array = np.array([float(x.strip()) for x in conc_input.split(",")])
except ValueError:
    st.error("Please enter valid numerical concentrations separated by commas.")
    st.stop()

time_col = df.columns[0]
response_cols = df.columns[1:]
response_matrix = df[response_cols].values

if len(conc_array) != len(response_cols):
    st.warning(f"Number of concentrations ({len(conc_array)}) must match the number of response columns ({len(response_cols)}).")
    st.stop()

@st.fragment
def render_analysis(t_data, response_matrix, conc_array, response_cols, t_assoc):
    st.subheader("1:1 Langmuir Global Fit Results")
    
    initial_guess = [1e5, 1e-3, np.max(response_matrix)]
    # Bounds ensure ka, kd, and rmax remain positive values
    bounds = ([0, 0, 0], [np.inf, np.inf, np.inf])
    
    with st.spinner("Fitting data..."):
        result = least_squares(
            global_residuals, 
            initial_guess, 
            bounds=bounds,
            args=(t_data, response_matrix, conc_array, t_assoc)
        )
        
    ka_fit, kd_fit, rmax_fit = result.x
    KD_fit = kd_fit / ka_fit
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Association Rate ($k_a$ or $k_{on}$)", f"{ka_fit:.2e} M⁻¹s⁻¹")
    col2.metric("Dissociation Rate ($k_d$ or $k_{off}$)", f"{kd_fit:.2e} s⁻¹")
    col3.metric("Equilibrium Constant ($K_D$)", f"{KD_fit:.2e} M")
    
    fig = go.Figure()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, col_name in enumerate(response_cols):
        color = colors[i % len(colors)]
        
        # Plot Raw Data
        fig.add_trace(go.Scatter(
            x=t_data, y=response_matrix[:, i], 
            mode='markers', 
            marker=dict(size=4, opacity=0.5, color=color), 
            name=f"{col_name} (Data)"
        ))
        
        # Plot Fit Line
        model_y = langmuir_1_to_1(t_data, conc_array[i], ka_fit, kd_fit, rmax_fit, t_assoc)
        fig.add_trace(go.Scatter(
            x=t_data, y=model_y, 
            mode='lines', 
            line=dict(color=color, width=2), 
            name=f"{col_name} (Fit)"
        ))
        
    fig.update_layout(
        xaxis_title="Time (s)", 
        yaxis_title="Response (nm / RU)", 
        template="plotly_white",
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=1.01)
    )
    
    st.plotly_chart(fig, use_container_width=True)

render_analysis(t_data, response_matrix, conc_array, response_cols, t_assoc)
