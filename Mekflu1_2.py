from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

st.set_page_config(page_title="Poiseuille Transien", layout="wide")

FLUIDS = {
    "Air": {"rho": 998.0, "mu": 1.002e-3},
    "Oli": {"rho": 891.0, "mu": 0.29},
    "Gliserin": {"rho": 1260.0, "mu": 1.50},
}


def solve_cn(rho, mu, H, G, total_time, n_space, n_time):
    """Menyelesaikan persamaan momentum dengan skema Crank–Nicolson."""
    nu = mu / rho

    y = np.linspace(0.0, H, n_space)
    t = np.linspace(0.0, total_time, n_time + 1)
    dy = y[1] - y[0]
    dt = t[1] - t[0]
    r = nu * dt / dy**2

    n_inner = n_space - 2

    # Matriks tridiagonal dalam format solve_banded.
    ab = np.zeros((3, n_inner))
    ab[0, 1:] = -0.5 * r
    ab[1, :] = 1.0 + r
    ab[2, :-1] = -0.5 * r

    U = np.zeros((n_time + 1, n_space))
    source = G * dt / rho

    for k in range(n_time):
        old = U[k]

        rhs = (
            0.5 * r * old[:-2]
            + (1.0 - r) * old[1:-1]
            + 0.5 * r * old[2:]
            + source
        )

        U[k + 1, 1:-1] = solve_banded((1, 1), ab, rhs)

    return y, t, U


def analytical_solution(y, t, rho, mu, H, G, n_terms=101):
    """Solusi analitik deret Fourier untuk pembanding."""
    nu = mu / rho
    yy, tt = np.meshgrid(y, t)

    steady = G * yy * (H - yy) / (2.0 * mu)
    transient = np.zeros_like(steady)

    for n in range(1, n_terms + 1, 2):
        transient += (
            np.sin(n * np.pi * yy / H)
            / n**3
            * np.exp(-n**2 * np.pi**2 * nu * tt / H**2)
        )

    return steady - (
        4.0 * G * H**2 / (mu * np.pi**3)
    ) * transient


def first_t99(t, center_velocity, steady_center):
    """Mencari waktu pertama saat kecepatan mencapai 99% nilai tunak."""
    target = 0.99 * steady_center
    indices = np.flatnonzero(center_velocity >= target)

    if len(indices) == 0:
        return np.nan

    return float(t[indices[0]])


def safe_filename(name):
    """Membuat nama file yang aman digunakan di sistem operasi."""
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )


st.title("Dashboard Simulasi Aliran Poiseuille Transien")
st.warning(
    "Hasil yang ditampilkan merupakan hasil simulasi, "
    "bukan data pengukuran eksperimen."
)

with st.sidebar:
    st.header("Parameter simulasi")

    H = st.number_input(
        "Jarak antarpelat H (m)",
        min_value=1e-5,
        value=0.01,
        format="%.5g",
    )

    G = st.number_input(
        "Gradien tekanan G (Pa/m)",
        min_value=1e-6,
        value=100.0,
        format="%.5g",
    )

    total_time = st.number_input(
        "Durasi simulasi (s)",
        min_value=1e-6,
        value=2.0,
        format="%.5g",
    )

    n_space = st.slider(
        "Jumlah titik ruang",
        min_value=21,
        max_value=201,
        value=61,
        step=10,
    )

    n_time = st.slider(
        "Jumlah langkah waktu",
        min_value=100,
        max_value=2000,
        value=500,
        step=100,
    )

    selected_fluids = st.multiselect(
        "Fluida",
        options=list(FLUIDS.keys()),
        default=list(FLUIDS.keys()),
    )

if not selected_fluids:
    st.info("Pilih sedikitnya satu fluida pada panel kiri.")
    st.stop()

results = {}
summary_rows = []

for fluid_name in selected_fluids:
    rho = FLUIDS[fluid_name]["rho"]
    mu = FLUIDS[fluid_name]["mu"]

    y, t, U = solve_cn(
        rho=rho,
        mu=mu,
        H=H,
        G=G,
        total_time=total_time,
        n_space=n_space,
        n_time=n_time,
    )

    nu = mu / rho
    characteristic_time = H**2 / nu
    steady_center = G * H**2 / (8.0 * mu)

    center_index = int(np.argmin(np.abs(y - H / 2.0)))
    center_velocity = U[:, center_index]

    t99 = first_t99(t, center_velocity, steady_center)

    analytical_final = analytical_solution(
        y=y,
        t=np.array([t[-1]]),
        rho=rho,
        mu=mu,
        H=H,
        G=G,
    )[0]

    rms_error = float(
        np.sqrt(np.mean((U[-1] - analytical_final) ** 2))
    )

    results[fluid_name] = {
        "rho": rho,
        "mu": mu,
        "nu": nu,
        "y": y,
        "t": t,
        "U": U,
        "center": center_velocity,
        "tc": characteristic_time,
        "t99": t99,
        "umax": steady_center,
        "rms": rms_error,
    }

    summary_rows.append(
        {
            "Fluida": fluid_name,
            "rho (kg/m³)": rho,
            "mu (Pa·s)": mu,
            "nu (m²/s)": nu,
            "tc (s)": characteristic_time,
            "t99 simulasi (s)": t99,
            "umax tunak (m/s)": steady_center,
            "RMS akhir (m/s)": rms_error,
        }
    )

st.subheader("Ringkasan hasil")
st.dataframe(
    pd.DataFrame(summary_rows),
    use_container_width=True,
)

# Grafik profil kecepatan untuk fluida pertama yang dipilih.
first_name = list(results.keys())[0]
first_result = results[first_name]

col1, col2 = st.columns(2)

with col1:
    st.subheader(f"Profil kecepatan: {first_name}")

    fig_profile, ax_profile = plt.subplots()
    time_indices = np.unique(
        np.linspace(0, len(first_result["t"]) - 1, 5).astype(int)
    )

    for idx in time_indices:
        ax_profile.plot(
            first_result["U"][idx],
            first_result["y"],
            label=f"t = {first_result['t'][idx]:.4g} s",
        )

    ax_profile.set_xlabel("Kecepatan u (m/s)")
    ax_profile.set_ylabel("Posisi y (m)")
    ax_profile.grid(True)
    ax_profile.legend()
    st.pyplot(fig_profile)
    plt.close(fig_profile)

with col2:
    st.subheader("Respons kecepatan garis tengah")

    fig_center, ax_center = plt.subplots()

    for fluid_name, result in results.items():
        ax_center.plot(
            result["t"],
            result["center"],
            label=fluid_name,
        )

    ax_center.set_xlabel("Waktu (s)")
    ax_center.set_ylabel("Kecepatan garis tengah (m/s)")
    ax_center.grid(True)
    ax_center.legend()
    st.pyplot(fig_center)
    plt.close(fig_center)

st.subheader("Perbandingan solusi numerik dan analitik")

comparison_fluid = st.selectbox(
    "Pilih fluida untuk pemeriksaan solusi",
    options=list(results.keys()),
)

comparison = results[comparison_fluid]
analytical_final = analytical_solution(
    y=comparison["y"],
    t=np.array([comparison["t"][-1]]),
    rho=comparison["rho"],
    mu=comparison["mu"],
    H=H,
    G=G,
)[0]

fig_compare, ax_compare = plt.subplots()
ax_compare.plot(
    comparison["U"][-1],
    comparison["y"],
    "o-",
    markersize=3,
    label="Crank–Nicolson",
)
ax_compare.plot(
    analytical_final,
    comparison["y"],
    "--",
    label="Solusi analitik",
)
ax_compare.set_xlabel("Kecepatan u (m/s)")
ax_compare.set_ylabel("Posisi y (m)")
ax_compare.grid(True)
ax_compare.legend()
st.pyplot(fig_compare)
plt.close(fig_compare)

st.subheader("Unduh hasil")

summary_csv = pd.DataFrame(summary_rows).to_csv(index=False).encode("utf-8")

st.download_button(
    label="Unduh ringkasan simulasi CSV",
    data=summary_csv,
    file_name="ringkasan_poiseuille.csv",
    mime="text/csv",
)

for fluid_name, result in results.items():
    profile_df = pd.DataFrame(
        {
            "y_m": result["y"],
            "u_akhir_m_s": result["U"][-1],
        }
    )

    st.download_button(
        label=f"Unduh profil akhir {fluid_name} CSV",
        data=profile_df.to_csv(index=False).encode("utf-8"),
        file_name=f"profile_{safe_filename(fluid_name)}.csv",
        mime="text/csv",
        key=f"download_{safe_filename(fluid_name)}",
    )

    center_df = pd.DataFrame(
        {
            "t_s": result["t"],
            "u_center_m_s": result["center"],
        }
    )

    st.download_button(
        label=f"Unduh respons garis tengah {fluid_name} CSV",
        data=center_df.to_csv(index=False).encode("utf-8"),
        file_name=f"centerline_{safe_filename(fluid_name)}.csv",
        mime="text/csv",
        key=f"centerline_{safe_filename(fluid_name)}",
    )

st.caption(
    "Catatan: jika t99 tampil sebagai NaN, fluida belum mencapai "
    "99% kecepatan tunaknya selama durasi simulasi."
)
