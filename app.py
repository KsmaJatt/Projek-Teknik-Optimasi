"""Dasbor portofolio Mean-VaR. Jalankan: python -m streamlit run app.py

Rumus dan parameter sama dengan notebooks/optimasi_portofolio.ipynb.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
from scipy.optimize import linprog

DATA = Path(__file__).resolve().parent / "data"
WARNA = {"PSO + mutasi": "#257de0", "PSO biasa": "#f47230", "LP eksak": "#4a4a4a"}


@st.cache_data
def muat_data():
    harga = pd.read_csv(DATA / "harga_adjclose.csv", index_col=0, parse_dates=True)
    volume = pd.read_csv(DATA / "volume.csv", index_col=0, parse_dates=True)
    ret = harga.pct_change().iloc[1:].copy()
    tgl = pd.Timestamp("2020-07-28")
    if ret.loc[tgl, "BCIC.JK"] < -0.99:  # lonjakan harga palsu BCIC
        ret.loc[tgl, "BCIC.JK"] = 0.0
    tidak_likuid = ((volume.reindex(ret.index) == 0).mean() > 0.30) | ((ret == 0).mean() > 0.40)
    return ret, tidak_likuid


def mean_var(R, w, k):
    return float(-np.partition(R @ w, k - 1)[:k].mean())


def perbaiki(X, c=None):
    """Potong negatif, normalisasi; bila ada batas c, kelebihannya dibagi ke saham lain."""
    X = np.maximum(X, 0.0)
    s = X.sum(axis=1, keepdims=True)
    nol = s[:, 0] < 1e-12
    if nol.any():
        X[nol] = 1.0 / X.shape[1]
        s[nol] = 1.0
    X = X / s
    if c is None:
        return X
    for _ in range(X.shape[1]):
        if not (X > c + 1e-12).any():
            break
        X = np.minimum(X, c)
        sisa = 1 - X.sum(axis=1, keepdims=True)
        longgar = X < c - 1e-12
        dasar = np.where(longgar, X, 0.0)
        dasar = np.where(dasar.sum(axis=1, keepdims=True) > 1e-12, dasar, longgar * 1.0)
        X = X + sisa * dasar / np.maximum(dasar.sum(axis=1, keepdims=True), 1e-300)
    return X


def pso(R, mu, k, seed, c=None, mutasi=True, Np=50, max_iter=500, patience=100, tol=1e-10,
        omega=0.7298, c1=1.49618, c2=1.49618, v_max=0.2, p_mut=0.05, sigma_mut=0.05):
    def fitness(X):
        rho = -np.partition(R @ X.T, k - 1, axis=0)[:k].mean(axis=0)
        return -(X @ mu) / np.maximum(rho, 1e-8)

    N = R.shape[1]
    rng = np.random.default_rng(seed)
    X = rng.dirichlet(np.ones(N), Np)
    if c is not None:
        X = perbaiki(X, c)
    V = rng.uniform(-0.1, 0.1, (Np, N))
    F = fitness(X)
    P, Fp = X.copy(), F.copy()
    j = int(np.argmin(F))
    w, Fw = X[j].copy(), float(F[j])
    riwayat, diam = [Fw], 0
    for _ in range(max_iter):
        r1, r2 = rng.random((Np, N)), rng.random((Np, N))
        V = np.clip(omega * V + c1 * r1 * (P - X) + c2 * r2 * (w - X), -v_max, v_max)
        X = X + V
        if mutasi:
            kena = rng.random(Np) < p_mut
            X[kena] += rng.normal(0, sigma_mut, (kena.sum(), N))
        X = perbaiki(X, c)
        F = fitness(X)
        baik = F < Fp
        P[baik], Fp[baik] = X[baik], F[baik]
        j = int(np.argmin(Fp))
        if Fp[j] < Fw - tol:
            w, Fw, diam = P[j].copy(), float(Fp[j]), 0
        else:
            diam += 1
        riwayat.append(Fw)
        if diam >= patience:
            break
    return w, -np.array(riwayat)


def lp_cvar(R, mu, k, c=None):
    T, N = R.shape
    A = [sp.hstack([sp.csr_matrix(-R), sp.csr_matrix(-np.ones((T, 1))), -sp.identity(T)]),
         sp.csr_matrix(np.r_[np.zeros(N), 1.0, np.ones(T) / k])]
    b = [np.zeros(T), [1.0]]
    if c is not None:
        A.append(sp.hstack([sp.csr_matrix(np.eye(N) - c), sp.csr_matrix((N, 1 + T))]))
        b.append(np.zeros(N))
    res = linprog(np.r_[-mu, 0.0, np.zeros(T)], A_ub=sp.vstack(A).tocsr(), b_ub=np.concatenate(b),
                  bounds=[(0, None)] * N + [(None, None)] + [(0, None)] * T, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    y = res.x[:N]
    return y / y.sum()


@st.cache_data(show_spinner="Menghitung...")
def hitung(alpha, batas, seed, likuid_saja):
    ret, tidak_likuid = muat_data()
    if likuid_saja:
        ret = ret.loc[:, ~tidak_likuid].copy()
    R = ret.to_numpy()
    mu = R.mean(axis=0)
    k = int(np.floor((1 - alpha) * (len(R) - 1) + 1e-9)) + 1
    w_mut, h_mut = pso(R, mu, k, seed, batas)
    w_pso, h_pso = pso(R, mu, k, seed, batas, mutasi=False)
    bobot = pd.DataFrame({"PSO + mutasi": w_mut, "PSO biasa": w_pso, "LP eksak": lp_cvar(R, mu, k, batas)},
                         index=[t[:4] + (" *" if tidak_likuid[t] else "") for t in ret.columns])
    ringkas = pd.DataFrame({n: {"E[R]": mu @ w, "Mean-VaR": mean_var(R, w, k)} for n, w in bobot.items()}).T
    ringkas["Rasio"] = ringkas["E[R]"] / ringkas["Mean-VaR"]
    ringkas["Di saham tidak likuid"] = bobot[bobot.index.str.endswith("*")].sum()
    return bobot, ringkas, {"PSO + mutasi": h_mut, "PSO biasa": h_pso}, k


st.set_page_config(page_title="Portofolio Saham Bank", layout="wide")
st.title("Pembagian dana terbaik di saham bank Indonesia")
st.write("Mencari porsi dana tiap saham yang memaksimalkan **untung rata-rata dibagi rugi rata-rata di hari terburuk** "
         "(E[R] / Mean-VaR). Data harian 2020-2025.")

with st.sidebar:
    st.header("Ubah parameter")
    alpha = st.select_slider("Tingkat kepercayaan (α)", [0.90, 0.95, 0.975, 0.99], value=0.95, key="alpha",
                             help="0,95 berarti risiko dihitung dari sekitar 5% hari terburuk.")
    batas = st.select_slider("Batas porsi per saham", [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, None], value=None, key="batas",
                             format_func=lambda c: "tanpa batas" if c is None else f"{c:.0%}")
    likuid_saja = st.checkbox("Buang saham yang jarang diperdagangkan", key="likuid")
    run = st.number_input("Run ke- (1-25)", 1, 25, 1, key="run",
                          help="PSO memakai angka acak, jadi tiap run bisa berbeda. LP selalu sama.")

bobot, ringkas, riwayat, k = hitung(alpha, batas, 2026 + run, likuid_saja)
optimum = ringkas.loc["LP eksak", "Rasio"]

for kolom, nama in zip(st.columns(3), ["LP eksak", "PSO + mutasi", "PSO biasa"]):
    rasio = ringkas.loc[nama, "Rasio"]
    kolom.metric(f"Rasio {nama}", f"{rasio:.6f}")
    kolom.caption("jawaban terbaik yang mungkin" if nama.startswith("LP") else f"{max(0, 1 - rasio / optimum):.3%} di bawah optimum")

skala = alt.Scale(domain=list(WARNA), range=list(WARNA.values()))
legenda = alt.Legend(title=None, orient="top", labelLimit=0)
kiri, kanan = st.columns([1, 1.4])

with kiri:
    st.subheader("Konvergensi")
    n_iter = max(map(len, riwayat.values()))
    garis = pd.concat([pd.DataFrame({"Iterasi": range(len(h)), "Rasio": h, "Metode": n}) for n, h in riwayat.items()]
                      + [pd.DataFrame({"Iterasi": [0, n_iter - 1], "Rasio": optimum, "Metode": "LP eksak"})])
    st.altair_chart(alt.Chart(garis).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("Iterasi:Q"), y=alt.Y("Rasio:Q", scale=alt.Scale(domain=[0.94 * optimum, 1.005 * optimum]), title="Rasio terbaik sejauh ini"),
        color=alt.Color("Metode:N", scale=skala, legend=legenda),
        strokeDash=alt.condition("datum.Metode == 'LP eksak'", alt.value([5, 4]), alt.value([1, 0])),
        tooltip=["Metode", "Iterasi", alt.Tooltip("Rasio:Q", format=".6f")]).properties(height=360), width="stretch")

with kanan:
    st.subheader("Porsi dana tiap saham")
    tampil = bobot[(bobot > 0.005).any(axis=1)].sort_values("LP eksak", ascending=False)
    batang = tampil.rename_axis("Saham").reset_index().melt("Saham", var_name="Metode", value_name="Porsi")
    st.altair_chart(alt.Chart(batang).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Saham:N", sort=list(tampil.index), title="* = jarang diperdagangkan"),
        xOffset=alt.XOffset("Metode:N", sort=list(WARNA)),
        y=alt.Y("Porsi:Q", axis=alt.Axis(format="%"), title="Porsi dana"),
        color=alt.Color("Metode:N", scale=skala, legend=legenda),
        tooltip=["Saham", "Metode", alt.Tooltip("Porsi:Q", format=".1%")]).properties(height=360), width="stretch")

porsi_sulit = ringkas.loc["LP eksak", "Di saham tidak likuid"]
if porsi_sulit > 0.001:
    st.warning(f"{porsi_sulit:.1%} dana di solusi optimum ada pada saham yang jarang diperdagangkan (tanda *). "
               "Tampak aman karena harganya jarang berubah, padahal sulit dijual.")

st.subheader("Rincian")
st.dataframe(ringkas.style.format({"E[R]": "{:.6f}", "Mean-VaR": "{:.6f}", "Rasio": "{:.6f}", "Di saham tidak likuid": "{:.1%}"}))
with st.expander("Tabel porsi dana"):
    st.dataframe(tampil.style.format("{:.2%}"))
st.caption(f"Risiko dihitung dari {k} hari terburuk. Diuji pada data yang sama dengan data optimasinya (in-sample); bukan saran investasi.")
