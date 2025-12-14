import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time
import pandas as pd

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Simulasi Stiff ODE - Robertson", layout="wide")

st.title("🧪 Simulasi Sistem Kaku: Reaksi Robertson")
st.markdown("""
Aplikasi ini mendemonstrasikan fenomena **Stiff Equation** pada Kinetika Kimia Robertson.
Kita akan membandingkan kinerja metode Eksplisit (**RK45**) melawan metode Implisit (**Radau**).
""")

# --- SIDEBAR: PARAMETER ---
st.sidebar.header("⚙️ Parameter Simulasi")

# Parameter Konstanta Laju
st.sidebar.subheader("Konstanta Laju Reaksi")
k1 = st.sidebar.number_input("k1 (Lambat)", value=0.04, format="%.4f")
k2 = st.sidebar.number_input("k2 (Cepat)", value=1e4, format="%.1e")
k3 = st.sidebar.number_input("k3 (Sangat Cepat - Penyebab Kaku)", value=3e7, format="%.1e")

# Kondisi Awal
st.sidebar.subheader("Kondisi Awal")
y1_0 = st.sidebar.number_input("Awal y1 (A)", value=1.0)
y2_0 = st.sidebar.number_input("Awal y2 (B)", value=0.0)
y3_0 = st.sidebar.number_input("Awal y3 (C)", value=0.0)

# Pengaturan Waktu
st.sidebar.subheader("Durasi")
t_max = st.sidebar.number_input("Waktu Maksimum (Log Scale disarankan)", value=100.0)

# --- DEFINISI MODEL (BACKEND) ---
def robertson(t, y, k1, k2, k3):
    y1, y2, y3 = y
    dy1dt = -k1 * y1 + k2 * y2 * y3
    dy2dt = k1 * y1 - k2 * y2 * y3 - k3 * (y2**2)
    dy3dt = k3 * (y2**2)
    return [dy1dt, dy2dt, dy3dt]

# --- TOMBOL EKSEKUSI ---
if st.button("🚀 Jalankan Simulasi"):
    
    y0 = [y1_0, y2_0, y3_0]
    t_span = [0, t_max]
    
    with st.spinner('Sedang menghitung solusi...'):
        # 1. SOLVER EKSPLISIT (RK45)
        start_rk = time.time()
        try:
            sol_rk45 = solve_ivp(robertson, t_span, y0, args=(k1, k2, k3), method='RK45')
            rk_status = "Berhasil"
        except Exception as e:
            rk_status = f"Gagal: {e}"
        end_rk = time.time()
        time_rk = end_rk - start_rk
        
        # 2. SOLVER IMPLISIT (Radau)
        start_rad = time.time()
        sol_radau = solve_ivp(robertson, t_span, y0, args=(k1, k2, k3), method='Radau')
        end_rad = time.time()
        time_rad = end_rad - start_rad

    # --- TAMPILAN HASIL ---
    
    # Bagian 1: Metrik Kinerja (Scorecard)
    st.subheader("📊 Analisis Kinerja Solver")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("🟦 Metode RK45 (Eksplisit)")
        st.metric("Waktu Komputasi", f"{time_rk:.4f} detik")
        st.metric("Jumlah Evaluasi (NFEV)", f"{sol_rk45.nfev} kali")
        st.text(f"Status: {sol_rk45.message}")
        
    with col2:
        st.success("🟩 Metode Radau (Implisit - Stiff Solver)")
        st.metric("Waktu Komputasi", f"{time_rad:.4f} detik", delta=f"{time_rk - time_rad:.4f} s (Lebih Cepat)")
        st.metric("Jumlah Evaluasi (NFEV)", f"{sol_radau.nfev} kali", delta=f"{sol_rk45.nfev - sol_radau.nfev} (Lebih Sedikit)", delta_color="normal")
        st.text(f"Status: {sol_radau.message}")

    st.warning(f"**Kesimpulan:** Metode Radau jauh lebih efisien. RK45 membutuhkan **{sol_rk45.nfev}** langkah karena dipaksa mengambil langkah waktu yang sangat kecil untuk menjaga kestabilan.")

    # Bagian 2: Visualisasi Grafik
    st.subheader("📈 Grafik Konsentrasi Zat")
    
    tab1, tab2 = st.tabs(["Skala Logaritmik (X)", "Skala Linear"])
    
    with tab1:
        fig_log, ax_log = plt.subplots(figsize=(10, 5))
        # Plot menggunakan hasil Radau (lebih akurat/cepat)
        ax_log.semilogx(sol_radau.t, sol_radau.y[0], label='y1 (A)', linewidth=2)
        ax_log.semilogx(sol_radau.t, sol_radau.y[1] * 10000, label='y2 (B) x 10^4', linestyle='--', linewidth=2)
        ax_log.semilogx(sol_radau.t, sol_radau.y[2], label='y3 (C)', linewidth=2)
        
        ax_log.set_title("Dinamika Reaksi Robertson (Skala Waktu Log)")
        ax_log.set_xlabel("Waktu (Log Scale)")
        ax_log.set_ylabel("Konsentrasi")
        ax_log.legend()
        ax_log.grid(True, which="both", ls="-", alpha=0.5)
        st.pyplot(fig_log)
        st.caption("*Catatan: Konsentrasi y2 dikalikan 10.000 agar terlihat di grafik karena nilainya sangat kecil.*")

    with tab2:
        fig_lin, ax_lin = plt.subplots(figsize=(10, 5))
        ax_lin.plot(sol_radau.t, sol_radau.y[0], label='y1 (A)')
        ax_lin.plot(sol_radau.t, sol_radau.y[1] * 10000, label='y2 (B) x 10^4', linestyle='--')
        ax_lin.plot(sol_radau.t, sol_radau.y[2], label='y3 (C)')
        
        ax_lin.set_title("Dinamika Reaksi Robertson (Linear)")
        ax_lin.set_xlabel("Waktu")
        ax_lin.set_ylabel("Konsentrasi")
        ax_lin.legend()
        ax_lin.grid(True)
        st.pyplot(fig_lin)

else:
    st.info("Silakan tekan tombol 'Jalankan Simulasi' di sidebar atau di atas.")