"""Cocokkan angka dasbor dengan hasil notebook. Jalankan: python src/uji_dasbor.py"""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

AKAR = Path(__file__).resolve().parents[1]
HASIL = AKAR / "output" / "hasil"


def buka(**ubah):
    at = AppTest.from_file(str(AKAR / "app.py"), default_timeout=120)
    for kunci, nilai in ubah.items():
        at.session_state[kunci] = nilai
    at.run()
    assert not at.exception, at.exception
    return {m.label.removeprefix("Rasio "): float(m.value) for m in at.metric}


def cek(nama, dapat, harap):
    print(f"{nama:32s} dasbor {dapat:.6f}  notebook {harap:.6f}")
    assert abs(dapat - harap) < 1e-6, nama


for berkas, likuid in [("run_31saham.csv", False), ("run_likuid.csv", True)]:
    run = pd.read_csv(HASIL / berkas).set_index(["metode", "run"])["RAR"]
    for r in (1, 2):
        rasio = buka(run=r, likuid=likuid)
        for metode, nama in [("PSO-Mutasi", "PSO + mutasi"), ("PSO", "PSO biasa"), ("GA", "GA")]:
            cek(f"{berkas} {metode} run {r}", rasio[nama], run[metode, r])
for a, rar in pd.read_csv(HASIL / "sens_alpha.csv").set_index("alpha")["RAR"].items():
    cek(f"LP alpha {a}", buka(alpha=a)["LP eksak"], rar)
for c, rar in pd.read_csv(HASIL / "sens_batas_bobot.csv").set_index("c")["RAR"].drop("tanpa").items():
    cek(f"LP batas {c}", buka(batas=float(c))["LP eksak"], rar)
print("SEMUA COCOK")
