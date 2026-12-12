# Optimisasi Portofolio Mean-VaR Saham Bank Indonesia

Proyek UAS Teknik Optimasi Kelompok 10 (Unesa, S1 Sains Data). Replikasi Anam dkk. (2025), *JUTIF* 6(4):2648-2666, DOI 10.52436/1.jutif.2025.6.4.5191, ditambah tolok ukur optimum eksak (LP-CVaR).

**Hasil utama memakai 31 saham seperti jurnal.** Versi 26 saham tanpa saham tidak likuid hanya pembanding untuk analisis kritis.

> Peringatan: 39,1% bobot optimum eksak 31 saham berada pada saham tidak likuid. Hasil ini untuk keperluan akademik, bukan rekomendasi investasi.

## Membaca hasil (tanpa menjalankan apa pun)

Buka `notebooks/Optimasi_portofolio Finale.ipynb`. Semua tabel, angka, dan grafik sudah tersimpan di output sel.

## Dasbor interaktif (Streamlit)

Akses langsung secara daring di: https://demo-projek-teknik-optimasi.streamlit.app/

Atau jalankan secara lokal:

```
python -m streamlit run app.py
```

Terbuka di http://localhost:8501. Geser tingkat kepercayaan, batas porsi per saham, pilihan saham likuid, dan nomor run; rasio, grafik konvergensi, dan porsi dana ikut berubah. Perlu folder `data/`, tanpa internet. Tutup dengan Ctrl+C di terminal.

`python src/uji_dasbor.py` mencocokkan angka dasbor dengan hasil notebook.

## Menjalankan ulang semuanya (satu perintah)

Dari folder proyek:

```
python -m pip install -r requirements-notebook.txt
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/Optimasi_portofolio Finale.ipynb"
```

Baris pertama hanya diperlukan sekali. Baris kedua menjalankan seluruh sel `notebooks/Optimasi_portofolio Finale.ipynb` dan memperbarui output di dalam notebook. Diuji dengan Python 3.13 (Colab) dan Python 3.11 (Windows).

## Struktur

| Lokasi | Isi |
|---|---|
| `notebooks/Optimasi_portofolio Finale.ipynb` | seluruh kode: data, model, LP, QP, PSO, GA, verifikasi, eksperimen, grafik |
| `app.py`, `src/uji_dasbor.py` | dasbor Streamlit dan ujinya |
| `src/unduh_data.py` | pengunduh data Yahoo Finance (tidak perlu dijalankan; CSV sudah ada) |
| `data/` | `harga_adjclose.csv`, `volume.csv`, `nama_ticker.csv`, `README_data.md` |

## Reproducibility

- Seed run ke-r adalah `2026 + r` (r = 1..25); semua algoritma memakai populasi awal yang sama.
- BLAS dibatasi satu thread.
- Angka optimisasi deterministik pada mesin dan versi pustaka yang sama. Kolom waktu (`waktu_s`) berubah antar mesin dan antar eksekusi.
- Menjalankan ulang `src/unduh_data.py` dapat mengubah data karena Yahoo merevisi *Adjusted Close*; hindari bila ingin angka yang sama.

## Catatan data

Return BCIC pada 28 Jul 2020 (artefak harga 5.000.000 ke 560) di-nol-kan di dalam notebook; CSV mentah tidak diubah.

Aturan likuiditas adalah ketetapan kami (bukan jurnal): hari volume 0 > 30% atau hari return nol > 40%, yaitu BABP, BCIC, BEKS, BPII, BSWD. Aturannya ada di Bagian 2 notebook.

## Belum dikerjakan

GA Mean-Variance dan VaR Monte Carlo/deterministik/bootstrap dari jurnal; uji out-of-sample dan bootstrap data.
