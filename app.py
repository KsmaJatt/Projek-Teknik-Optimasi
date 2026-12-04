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
WARNA = {"PSO + mutasi": "#257de0", "PSO biasa": "#f47230", "GA": "#00b894", "BA + mutasi": "#f2a600", "BA": "#ee7fac",
         "LP eksak": "#4a4a4a"}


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


class Catatan:
    """Solusi terbaik sejauh ini; berhenti bila 100 iterasi tidak membaik."""

    def __init__(self, X, F):
        j = int(np.argmin(F))
        self.w, self.F, self.diam, self.riwayat = X[j].copy(), float(F[j]), 0, [float(F[j])]

    def selesai(self, X, F, patience=100, tol=1e-10):
        j = int(np.argmin(F))
        if F[j] < self.F - tol:
            self.w, self.F, self.diam = X[j].copy(), float(F[j]), 0
        else:
            self.diam += 1
        self.riwayat.append(self.F)
        return self.diam >= patience


def mutasikan(rng, X, p_mut=0.05, sigma=0.05):
    kena = rng.random(len(X)) < p_mut
    X[kena] += rng.normal(0, sigma, (kena.sum(), X.shape[1]))


def pso(fitness, X, rng, c, mutasi=False, max_iter=500, omega=0.7298, c1=1.49618, c2=1.49618, v_max=0.2):
    V = rng.uniform(-0.1, 0.1, X.shape)
    F = fitness(X)
    P, Fp, cat = X.copy(), F.copy(), Catatan(X, F)
    for _ in range(max_iter):
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = np.clip(omega * V + c1 * r1 * (P - X) + c2 * r2 * (cat.w - X), -v_max, v_max)
        X = X + V
        if mutasi:
            mutasikan(rng, X)
        X = perbaiki(X, c)
        F = fitness(X)
        baik = F < Fp
        P[baik], Fp[baik] = X[baik], F[baik]
        if cat.selesai(P, Fp):
            break
    return cat


def ga(fitness, X, rng, c, max_iter=500, n_elite=2, tour_size=3, p_cross=0.9, sigma=0.05):
    Np, N = X.shape
    n_anak = Np - n_elite
    F = fitness(X)
    cat = Catatan(X, F)
    for _ in range(max_iter):
        elit = X[np.argsort(F)[:n_elite]]
        idx = rng.integers(0, Np, (n_anak, 2, tour_size))  # seleksi turnamen
        ortu = np.take_along_axis(idx, np.argmin(F[idx], axis=2)[..., None], axis=2)[..., 0]
        a, b = X[ortu[:, 0]], X[ortu[:, 1]]
        beta = rng.random((n_anak, 1))
        silang = rng.random((n_anak, 1)) < p_cross
        anak = np.where(silang, beta * a + (1 - beta) * b, a)
        anak = anak + (rng.random(anak.shape) < 1 / N) * rng.normal(0, sigma, anak.shape)
        X = perbaiki(np.vstack([elit, anak]), c)
        F = fitness(X)
        if cat.selesai(X, F):
            break
    return cat


def ba(fitness, X, rng, c, mutasi=False, max_iter=500, f_max=2.0, pulse0=0.5, alpha_A=0.9, gamma_r=0.9, langkah=0.05):
    Np = len(X)
    V, loud, pulse = np.zeros(X.shape), rng.uniform(1, 2, Np), np.full(Np, pulse0)
    F = fitness(X)
    cat = Catatan(X, F)
    for i in range(1, max_iter + 1):
        V = V + (X - cat.w) * (f_max * rng.random((Np, 1)))
        Xn = X + V
        lokal = rng.random(Np) > pulse  # jalan lokal di sekitar solusi terbaik
        Xn[lokal] = cat.w + langkah * rng.uniform(-1, 1, (lokal.sum(), X.shape[1])) * loud.mean()
        if mutasi:
            mutasikan(rng, Xn)
        Xn = perbaiki(Xn, c)
        Fn = fitness(Xn)
        terima = (rng.random(Np) < loud) & (Fn < F)
        X[terima], F[terima] = Xn[terima], Fn[terima]
        loud[terima] *= alpha_A
        pulse[terima] = pulse0 * (1 - np.exp(-gamma_r * i))
        if cat.selesai(Xn, Fn):
            break
    return cat


ALGO = {"PSO + mutasi": lambda *a: pso(*a, mutasi=True), "PSO biasa": pso, "GA": ga,
        "BA + mutasi": lambda *a: ba(*a, mutasi=True), "BA": ba}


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
def hitung_semua(alpha, batas, seed, likuid_saja):
    ret, tidak_likuid = muat_data()
    if likuid_saja:
        ret = ret.loc[:, ~tidak_likuid].copy()
    R = ret.to_numpy()
    mu = R.mean(axis=0)
    k = int(np.floor((1 - alpha) * (len(R) - 1) + 1e-9)) + 1

    def fitness(X):
        rho = -np.partition(R @ X.T, k - 1, axis=0)[:k].mean(axis=0)
        return -(X @ mu) / np.maximum(rho, 1e-8)

    bobot, riwayat = {}, {}
    for nama, algo in ALGO.items():
        rng = np.random.default_rng(seed)
        X = rng.dirichlet(np.ones(len(mu)), 50)  # populasi awal sama untuk semua algoritma
        cat = algo(fitness, X if batas is None else perbaiki(X, batas), rng, batas)
        bobot[nama], riwayat[nama] = cat.w, -np.array(cat.riwayat)
    bobot["LP eksak"] = lp_cvar(R, mu, k, batas)
    bobot = pd.DataFrame(bobot, index=[t[:4] + (" *" if tidak_likuid[t] else "") for t in ret.columns])
    ringkas = pd.DataFrame({n: {"E[R]": mu @ w, "Mean-VaR": mean_var(R, w, k)} for n, w in bobot.items()}).T
    ringkas["Rasio"] = ringkas["E[R]"] / ringkas["Mean-VaR"]
    ringkas["Di saham tidak likuid"] = bobot[bobot.index.str.endswith("*")].sum()
    return bobot, ringkas, riwayat, k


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
                          help="PSO, GA, dan BA memakai angka acak, jadi tiap run bisa berbeda. LP selalu sama.")

bobot, ringkas, riwayat, k = hitung_semua(alpha, batas, 2026 + run, likuid_saja)
optimum = ringkas.loc["LP eksak", "Rasio"]

for kolom, nama in zip([*st.columns(3), *st.columns(3)], ["LP eksak", "GA", "PSO + mutasi", "PSO biasa", "BA + mutasi", "BA"]):
    rasio = ringkas.loc[nama, "Rasio"]
    kolom.metric(f"Rasio {nama}", f"{rasio:.6f}")
    kolom.caption("jawaban terbaik yang mungkin" if nama.startswith("LP") else f"{max(0, 1 - rasio / optimum):.3%} di bawah optimum")

st.info("Angka di atas hanya dari **satu run**, jadi urutannya bisa berubah. Rata-rata 25 run (31 saham, α 0,95, tanpa batas): "
        "GA 0,06504; PSO + mutasi 0,06464; PSO biasa 0,06342; BA + mutasi 0,06332; BA 0,06297.")

pilihan = st.multiselect("Metode yang ditampilkan di grafik (LP eksak selalu tampil)", list(ALGO),
                         default=["PSO + mutasi", "GA", "BA"], key="pilihan")
urutan = [n for n in WARNA if n in pilihan or n == "LP eksak"]  # warna tiap metode tetap
skala = alt.Scale(domain=urutan, range=[WARNA[n] for n in urutan])
legenda = alt.Legend(title=None, orient="top", labelLimit=0)
kiri, kanan = st.columns([1, 1.4])

with kiri:
    st.subheader("Konvergensi")
    riwayat = {n: h for n, h in riwayat.items() if n in pilihan}
    n_iter = max(map(len, riwayat.values()), default=2)
    bawah = min([0.94 * optimum] + [0.99 * h[-1] for h in riwayat.values()])  # semua garis akhir tetap terlihat
    garis = pd.concat([pd.DataFrame({"Iterasi": range(len(h)), "Rasio": h, "Metode": n}) for n, h in riwayat.items()]
                      + [pd.DataFrame({"Iterasi": [0, n_iter - 1], "Rasio": optimum, "Metode": "LP eksak"})])
    st.altair_chart(alt.Chart(garis).mark_line(strokeWidth=2, clip=True).encode(
        x=alt.X("Iterasi:Q"), y=alt.Y("Rasio:Q", scale=alt.Scale(domain=[bawah, 1.005 * optimum]), title="Rasio terbaik sejauh ini"),
        color=alt.Color("Metode:N", scale=skala, legend=legenda),
        strokeDash=alt.condition("datum.Metode == 'LP eksak'", alt.value([5, 4]), alt.value([1, 0])),
        tooltip=["Metode", "Iterasi", alt.Tooltip("Rasio:Q", format=".6f")]).properties(height=360), width="stretch")

with kanan:
    st.subheader("Porsi dana tiap saham")
    tampil = bobot.loc[(bobot[urutan] > 0.01).any(axis=1), urutan].sort_values("LP eksak", ascending=False)
    batang = tampil.rename_axis("Saham").reset_index().melt("Saham", var_name="Metode", value_name="Porsi")
    st.altair_chart(alt.Chart(batang).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Saham:N", sort=list(tampil.index), title="* = jarang diperdagangkan"),
        xOffset=alt.XOffset("Metode:N", sort=urutan),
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
