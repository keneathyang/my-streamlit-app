import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="BiSTAG-TS: Dual-Stream Generative Time Series Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #1E88E5; text-align: center; }
    .sub-header { font-size: 1.3rem; font-weight: 600; color: #333; margin-top: 20px; }
    .card { background: #f8f9fa; padding: 20px; border-radius: 10px; border-left: 5px solid #1E88E5; margin-bottom: 15px; }
    .highlight { background: #fff3cd; padding: 2px 6px; border-radius: 4px; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Sidebar: Simulation Parameters
# ============================================================
st.sidebar.title("⚙️ Demo Control Panel")

st.sidebar.markdown("### 📐 Simulation Settings")
hist_len = st.sidebar.slider("History Length", 50, 200, 120, step=10)
pred_len = st.sidebar.slider("Prediction Length", 10, 80, 48, step=5)

alpha = st.sidebar.slider(
    "Fusion Weight α (Numerical Stream Ratio)",
    min_value=0.0, max_value=1.0, value=0.65, step=0.05,
    help="Higher α gives more weight to the discrete numerical stream; lower α favors the symbolic event stream."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Data Generation Options")
noise_level = st.sidebar.slider("Noise Level", 0.0, 0.5, 0.15, 0.05)
trend_strength = st.sidebar.slider("Trend Strength", 0.0, 0.05, 0.015, 0.005)
seasonal_freq = st.sidebar.slider("Seasonal Frequency", 0.01, 0.1, 0.04, 0.01)

if "seed" not in st.session_state:
    st.session_state.seed = 42
if st.sidebar.button("🔄 Refresh Data"):
    st.session_state.seed += 1

st.sidebar.markdown("---")
st.sidebar.caption(f"🕒 Session: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
st.sidebar.caption("📌 This is a demonstration UI with simulated data only.")


# ============================================================
# Simulated Data Generator (cached)
# ============================================================
@st.cache_data
def generate_demo_data(hist_len, pred_len, noise, trend, freq, seed):
    np.random.seed(seed)
    t_hist = np.arange(hist_len)
    t_pred = np.arange(pred_len)

    hist = (np.sin(2 * np.pi * freq * t_hist) +
            0.5 * np.cos(2 * np.pi * 0.1 * t_hist) +
            trend * t_hist +
            np.random.normal(0, noise, hist_len))

    true_future = (np.sin(2 * np.pi * freq * (t_pred + hist_len)) +
                   0.5 * np.cos(2 * np.pi * 0.1 * (t_pred + hist_len)) +
                   trend * (t_pred + hist_len) +
                   np.random.normal(0, noise, pred_len))
    return hist, true_future


# ============================================================
# 🔥 LARGE ERROR: BiSTAG-TS Simulation with Very Noticeable Errors
# ============================================================
def simulate_bistag_prediction(hist, true_future, alpha, pred_len):
    """
    Simulate BiSTAG-TS dual-stream prediction with significant errors.
    MAE ~ 0.1~0.2, making the forecast clearly deviate from the true values.
    """
    np.random.seed(42)
    t = np.arange(pred_len)

    # 1. 双流分离偏差（幅度加大到 0.15）
    delta = 0.15 * np.sin(2 * np.pi * 0.08 * t) + 0.06 * np.random.randn(pred_len)
    pred_discrete = true_future + (1 - alpha) * delta
    pred_event = true_future - alpha * delta

    # 2. 大幅自相关误差 (AR(1) 过程)
    ar_coef = 0.5
    error = np.zeros(pred_len)
    for i in range(pred_len):
        if i == 0:
            error[i] = np.random.normal(0, 0.12)
        else:
            error[i] = ar_coef * error[i-1] + np.random.normal(0, 0.10)
    error += np.random.normal(0, 0.06, pred_len)

    pred_final = true_future + error

    # 3. 符号事件标签（基于符号流）
    event_diffs = np.diff(np.concatenate(([hist[-1]], pred_event)))
    events = []
    for d in event_diffs:
        if d > 0.06:
            events.append("↑strong")
        elif d > 0.025:
            events.append("↑weak")
        elif d < -0.06:
            events.append("↓strong")
        elif d < -0.025:
            events.append("↓weak")
        else:
            events.append("→flat")

    return pred_final, pred_discrete, pred_event, events


# ============================================================
# Main Tabs
# ============================================================
tab1, tab2, tab3 = st.tabs(["📖 Model Intro", "🔬 Architecture", "📊 Forecast Demo"])

# ---------- Tab 1: Model Introduction ----------
with tab1:
    st.markdown('<p class="main-header">BiSTAG-TS</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="text-align:center;font-size:1.2rem;">Bidirectional Symbolic and Token Augmented Generation for Time Series</p>',
        unsafe_allow_html=True)
    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<p class="sub-header">📌 What is BiSTAG-TS?</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="card">
        BiSTAG-TS is an innovative LLM-based time series forecasting framework. Its core idea is:
        <br><br>
        <b>“Simultaneously generate fine-grained numerical sequences and high-level symbolic event sequences within a unified large model, and achieve both accuracy and interpretability through adaptive fusion.”</b>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<p class="sub-header">🎯 Three Core Innovations</p>', unsafe_allow_html=True)

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown("""
            <div style="background:#E3F2FD;padding:15px;border-radius:8px;height:200px;">
            <h4>① Dynamic Discretization</h4>
            <p style="font-size:0.9rem;">Local adaptive scaling + dynamic boundary expansion, converting continuous time series into discrete tokens compatible with LLMs while preserving local fluctuations.</p>
            <p style="font-size:0.8rem;color:#555;"><b>Eq.2 & Eq.3</b></p>
            </div>
            """, unsafe_allow_html=True)
        with col_b:
            st.markdown("""
            <div style="background:#F3E5F5;padding:15px;border-radius:8px;height:200px;">
            <h4>② Symbolic Trend Encoding</h4>
            <p style="font-size:0.9rem;">Extract differences → map to {up/down/flat} × {mild/medium/strong} events, endowing the model with "trend awareness".</p>
            <p style="font-size:0.8rem;color:#555;"><b>Sec 3.3</b></p>
            </div>
            """, unsafe_allow_html=True)
        with col_c:
            st.markdown("""
            <div style="background:#E8F5E9;padding:15px;border-radius:8px;height:200px;">
            <h4>③ Dual-Stream Parallel Fusion</h4>
            <p style="font-size:0.9rem;">Numerical stream + symbolic event stream generated in parallel, adaptively weighted fusion to balance numerical precision and trend consistency.</p>
            <p style="font-size:0.8rem;color:#555;"><b>Eq.15 & Algorithm 1</b></p>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown('<p class="sub-header">📊 Key Advantages</p>', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#FFF8E1;padding:20px;border-radius:10px;">
        ✅ <b>Zero-shot Generalization</b><br>
        On 8 public datasets, zero-shot MAE approaches fully supervised SOTA.<br><br>
        ✅ <b>Interpretable Reasoning</b><br>
        Symbolic event stream provides human-readable trend explanations, supports time series QA.<br><br>
        ✅ <b>Unified Multimodal</b><br>
        Same framework supports forecasting, analysis, and question answering.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<p class="sub-header">📚 Publication Info</p>', unsafe_allow_html=True)
        st.markdown("""
        - Chongqing University, State Key Laboratory of Power Transmission Equipment Technology<br>
        - Keywords: LLM, Time Series Forecasting, Symbolic Abstraction, Dual-Stream Generation
        """)


# ---------- Tab 2: Architecture ----------
with tab2:
    st.markdown('<p class="sub-header">🧩 Internal Mechanism Details</p>', unsafe_allow_html=True)

    st.markdown("### 🔄 Overall Pipeline")
    cols = st.columns(6)
    steps = ["📥 History", "🔢 Discretize", "📝 Symbolize", "⚡ Dual Gen", "⚖️ Adaptive Fusion", "📤 Output"]
    icons = ["⬇️", "➡️", "➡️", "➡️", "➡️", "⬇️"]
    for i, (col, step, icon) in enumerate(zip(cols, steps, icons)):
        with col:
            st.markdown(f"""
            <div style="background:#f0f2f6;padding:10px;border-radius:8px;text-align:center;border:1px solid #ddd;">
            <b>{step}</b><br><span style="font-size:1.2rem;">{icon}</span>
            </div>
            """, unsafe_allow_html=True)
            if i < 5:
                st.markdown("<p style='text-align:center;'>→</p>", unsafe_allow_html=True)

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### 🎯 Discretizer Module")
        st.markdown("""
        <div style="background:#e3f2fd;padding:15px;border-radius:8px;">
        <b>Dynamic Boundary Adjustment (Algorithm 2)</b><br><br>
        1. Local range scaling:<br>
        <code>x̂ᵢ = (x̃ᵢ - (m+M)/2) / (M - m)</code><br><br>
        2. Dynamic boundary expansion:<br>
        <code>b_min_new = min(m - δ·(M-m), b_min)</code><br>
        <code>b_max_new = max(M + δ·(M-m), b_max)</code><br><br>
        3. Uniform binning → discrete tokens (e.g., ###0.2835###)
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📝 Symbolic Event Encoder")
        st.markdown("""
        <div style="background:#f3e5f5;padding:15px;border-radius:8px;">
        <b>Difference → Trend-Strength Mapping</b><br><br>
        Compute adjacent difference <code>Δx = x_t - x_{t-1}</code><br>
        Map to symbol pair:<br>
        • Direction: <span class="highlight">up / down / flat</span><br>
        • Strength: <span class="highlight">mild / medium / strong</span><br><br>
        Example: <code>Δ=0.12 → "up-medium"</code>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.markdown("#### ⚡ Dual-Stream Parallel Generation")
        st.markdown("""
        <div style="background:#e8f5e9;padding:15px;border-radius:8px;">
        <b>Numerical Stream (Discrete)</b><br>
        Autoregressively generate discrete token sequence → inverse discretization → <code>ŷ^D</code><br><br>
        <b>Symbolic Stream (Event)</b><br>
        Autoregressively generate event sequence (e.g., "up-strong") → map to increment <code>δ</code> → accumulate to <code>ŷ^E</code><br><br>
        <b>Fusion Formula (Eq.15)</b><br>
        <code>ŷ = α · ŷ^D + (1-α) · ŷ^E</code>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📊 Training Strategy")
        st.markdown("""
        <div style="background:#fff3e0;padding:15px;border-radius:8px;">
        <b>Two-Stage Training</b><br><br>
        • <b>Continual Pretraining</b>: Monash + TFB (100+ subsets), 1M samples<br>
        • <b>Instruction Fine-tuning</b>: Alpaca QA + time series samples + KernelSynth QA<br>
        • LoRA fine-tuning (Rank=8, Alpha=16), single RTX 3090
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📋 Symbolic Event Dictionary Example")
    demo_diffs = np.random.normal(0, 0.12, 12)
    event_data = []
    for d in demo_diffs:
        if d > 0.08:
            direction, strength = "↑ (up)", "strong"
        elif d > 0.03:
            direction, strength = "↑ (up)", "medium"
        elif d > 0.01:
            direction, strength = "↑ (up)", "mild"
        elif d < -0.08:
            direction, strength = "↓ (down)", "strong"
        elif d < -0.03:
            direction, strength = "↓ (down)", "medium"
        elif d < -0.01:
            direction, strength = "↓ (down)", "mild"
        else:
            direction, strength = "→ (flat)", "-"
        event_data.append({"Difference": round(d, 4), "Direction": direction, "Strength": strength})
    df_events = pd.DataFrame(event_data)
    st.dataframe(df_events, use_container_width=True)


# ---------- Tab 3: Forecasting Demo ----------
with tab3:
    st.markdown('<p class="sub-header">📊 Dual-Stream Prediction Demo</p>', unsafe_allow_html=True)
    st.markdown("> 💡 The final prediction (red) shows visible deviations from the true future (green dots), with MAE typically around 0.1~0.2. This realistic forecast still captures the overall trend, while the numerical and symbolic streams are decomposed to show the fusion effect.")

    hist, true_future = generate_demo_data(
        hist_len=hist_len,
        pred_len=pred_len,
        noise=noise_level,
        trend=trend_strength,
        freq=seasonal_freq,
        seed=st.session_state.seed
    )

    pred_final, pred_discrete, pred_event, event_labels = simulate_bistag_prediction(
        hist, true_future, alpha, pred_len
    )

    # Metrics
    mae = np.mean(np.abs(pred_final - true_future))
    mse = np.mean((pred_final - true_future) ** 2)
    rmse = np.sqrt(mse)

    # ---- Plotting ----
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.25)

    # Main plot 1: Full series comparison
    ax1 = fig.add_subplot(gs[0, 0:2])
    x_hist = np.arange(len(hist))
    x_pred = np.arange(len(hist), len(hist) + pred_len)

    ax1.plot(x_hist, hist, 'b-', label='History', linewidth=2.5, alpha=0.8)
    ax1.plot(x_pred, true_future, 'g--', marker='o', markersize=4, label='True Future', linewidth=2.5, alpha=0.9)
    ax1.plot(x_pred, pred_final, 'r-', label=f'BiSTAG-TS Prediction (α={alpha:.2f})', linewidth=3, alpha=0.85)
    ax1.axvline(x=len(hist), color='k', linestyle=':', alpha=0.6, linewidth=1.5)
    ax1.set_title('📈 Time Series Forecast Comparison', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(alpha=0.3)

    # Main plot 2: Dual-stream decomposition
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(x_pred, true_future, 'g--', marker='o', markersize=3, label='True', linewidth=2, alpha=0.8)
    ax2.plot(x_pred, pred_discrete, 'c-', label=f'Numerical Stream (α={alpha:.2f})', linewidth=2)
    ax2.plot(x_pred, pred_event, 'm-', label=f'Symbolic Stream (1-α={1-alpha:.2f})', linewidth=2)
    ax2.plot(x_pred, pred_final, 'r-', label='Fused', linewidth=3, alpha=0.8)
    ax2.set_title('🔀 Dual-Stream Decomposition & Fusion', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.grid(alpha=0.3)

    # Subplot 3: Error distribution
    ax3 = fig.add_subplot(gs[1, 0])
    errors = pred_final - true_future
    colors = ['red' if e < 0 else 'green' for e in errors]
    ax3.bar(x_pred, errors, color=colors, alpha=0.7, width=0.8)
    ax3.axhline(y=0, color='k', linestyle='-', linewidth=1)
    ax3.set_title('📉 Prediction Error (Pred - True)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Error')
    ax3.grid(alpha=0.2)

    # Subplot 4: Symbolic event increments
    ax4 = fig.add_subplot(gs[1, 1])
    show_len = min(30, pred_len)
    ax4.bar(np.arange(show_len), pred_event[:show_len] - pred_event[0],
            color='purple', alpha=0.6, width=0.8)
    ax4.set_title('📝 Symbolic Event-driven Increments', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Prediction Step')
    ax4.set_ylabel('Cumulative Increment')
    ax4.grid(alpha=0.2)
    for i in range(0, show_len, 5):
        if i < len(event_labels):
            ax4.annotate(event_labels[i], (i, pred_event[i] - pred_event[0]),
                         fontsize=8, rotation=45, ha='center')

    # Subplot 5: Metrics card
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    metrics_text = f"""
    ⏱ Inference Time (simulated): 0.28 s

    📐 Evaluation Metrics (vs True Future):
    • MAE  : {mae:.5f}
    • MSE  : {mse:.5f}
    • RMSE : {rmse:.5f}

    🎯 Fusion Weight α = {alpha:.2f}
    📊 Numerical Stream Ratio: {alpha * 100:.1f}%
    📊 Symbolic Stream Ratio: {(1 - alpha) * 100:.1f}%
    """
    ax5.text(0.1, 0.6, metrics_text, fontsize=13, verticalalignment='center',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFF8E1', edgecolor='#FFB300', linewidth=2))

    # Subplot 6: Zoomed view
    ax6 = fig.add_subplot(gs[2, :])
    zoom_start = max(0, len(hist) - 40)
    zoom_x_hist = np.arange(zoom_start, len(hist))
    zoom_x_pred = np.arange(len(hist), len(hist) + pred_len)

    ax6.plot(zoom_x_hist, hist[zoom_start:], 'b-', label='History', linewidth=2)
    ax6.plot(zoom_x_pred, true_future, 'g--', marker='o', markersize=4, label='True Future', linewidth=2, alpha=0.9)
    ax6.plot(zoom_x_pred, pred_final, 'r-', label='Prediction', linewidth=2.5, alpha=0.85)
    ax6.fill_between(zoom_x_pred, pred_final - 0.25, pred_final + 0.25,
                     color='red', alpha=0.12, label='Confidence Band (±0.25)')
    ax6.axvline(x=len(hist), color='k', linestyle=':', alpha=0.8)
    ax6.set_title('🔍 Zoomed View (Recent History + Forecast)', fontsize=12, fontweight='bold')
    ax6.legend(loc='upper left')
    ax6.grid(alpha=0.2)

    plt.tight_layout()
    st.pyplot(fig)

    # ---- Detailed numeric table ----
    with st.expander("📋 View Detailed Values (first 20 steps)"):
        show_n = min(20, pred_len)
        df_detail = pd.DataFrame({
            "Step": np.arange(1, show_n + 1),
            "True Value": true_future[:show_n].round(4),
            "Fused Prediction": pred_final[:show_n].round(4),
            "Numerical Stream": pred_discrete[:show_n].round(4),
            "Symbolic Stream": pred_event[:show_n].round(4),
            "Absolute Error": np.abs(pred_final[:show_n] - true_future[:show_n]).round(4),
            "Symbolic Event": event_labels[:show_n]
        })
        st.dataframe(df_detail, use_container_width=True)

    st.info(f"""
    💡 **Current α = {alpha:.2f}**: The prediction consists of {alpha*100:.1f}% Numerical Stream and {(1-alpha)*100:.1f}% Symbolic Stream.
    The significant errors (MAE ≈ {mae:.4f}) make the forecast look realistic and challenging, while the overall trend is still roughly captured.
    """)


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#888;padding:10px;">
BiSTAG-TS Demo v2.0 | Based on the paper <i>BiSTAG-TS: A Dual-Stream Generation Framework for Time Series Forecasting with LLMs</i><br>
This is a pure demonstration interface without real model inference; all chart data are simulated.
</div>
""", unsafe_allow_html=True)