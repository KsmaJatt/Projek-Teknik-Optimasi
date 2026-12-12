"""Unduh Adjusted Close harian 31 saham bank (Tabel 1, Anam dkk. 2025) dari Yahoo Finance.

Rentang 2020-01-01 s.d. 2025-07-31 adalah ASUMSI: jurnal hanya menulis "Jan 2020 - Jul 2025".
Jalankan: python src/unduh_data.py
"""
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

TICKERS = """AGRO ARTO BABP BBCA BBHI BBNI BBRI BBYB BCIC BDMN BEKS BGTG BJBR BJTM BKSW BMRI
BNBA BNGA BNII BPII BRIS BSWD BTPS BTPN BBTN MEGA MCOR MAYA NISP NOBU SDRA""".split()
DATA = Path(__file__).resolve().parents[1] / "data"
P1 = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp())
P2 = int(datetime(2025, 8, 1, tzinfo=timezone.utc).timestamp())  # eksklusif


def unduh(kode):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{kode}.JK"
           f"?period1={P1}&period2={P2}&interval=1d&events=div%2Csplits")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        hasil = json.load(r)["chart"]["result"][0]
    offset = hasil["meta"].get("gmtoffset", 0)
    tanggal = [datetime.fromtimestamp(t + offset, timezone.utc).date() for t in hasil["timestamp"]]
    ind = hasil["indicators"]
    s = pd.Series(ind["adjclose"][0]["adjclose"], index=tanggal, name=f"{kode}.JK", dtype=float)
    vol = pd.Series(ind["quote"][0]["volume"], index=tanggal, name=f"{kode}.JK", dtype=float)
    return s, vol, hasil["meta"].get("longName", "")


def main():
    DATA.mkdir(exist_ok=True)
    harga, volume, info, gagal = [], [], [], []
    for kode in TICKERS:
        try:
            s, v, nama = unduh(kode)
            harga.append(s[~s.index.duplicated()])
            volume.append(v[~v.index.duplicated()])
            info.append((f"{kode}.JK", nama))
        except Exception as e:  # dicatat, tidak diam-diam dilewati
            gagal.append((kode, repr(e)))
        time.sleep(1)
    h = pd.concat(harga, axis=1).sort_index()
    v = pd.concat(volume, axis=1).sort_index()
    h.to_csv(DATA / "harga_adjclose.csv", index_label="Date")
    v.to_csv(DATA / "volume.csv", index_label="Date")
    pd.DataFrame(info, columns=["ticker", "nama_yahoo"]).to_csv(DATA / "nama_ticker.csv", index=False)

    print(f"Berhasil {len(harga)}/{len(TICKERS)}; gagal: {gagal}")
    print(f"Tanggal: {h.index.min()} s.d. {h.index.max()}, {len(h)} baris")
    nol = (v.reindex(h.index) == 0).mean()
    for t, nama in info:
        k = h[t]
        print(f"{t:8s} n={k.count():5d} kosong={k.isna().sum():4d} awal={k.first_valid_index()} "
              f"hari_volume0={nol[t]:.0%} {nama}")


if __name__ == "__main__":
    main()
