# Data harga saham bank

Diunduh 26 Nov 2026 dari Yahoo Finance dengan `python src/unduh_data.py` (izin pengguna). Berkas: `harga_adjclose.csv`, `volume.csv`, `nama_ticker.csv`.

- 31/31 ticker dari Tabel 1 jurnal (hlm. 2651) berhasil. Rentang 2020-01-02 s.d. 2025-07-31 (tanggal pasti adalah asumsi), 1343 harga, 1342 return, tanpa nilai kosong.
- CSV berisi data mentah. Pembersihan dilakukan di dalam `notebooks/optimasi_portofolio.ipynb`: 31 ticker dipertahankan, hanya return BCIC 28 Jul 2020 yang di-nol-kan (keputusan pengguna).
- Hasil utama memakai 31 saham (keputusan pengguna). Saham tidak likuid menurut ketetapan kami (volume 0 > 30% hari atau return nol > 40% hari: BABP, BCIC, BEKS, BPII, BSWD) hanya dikeluarkan pada eksperimen pembanding.

## Masalah yang ditemukan
1. **BCIC harga rusak:** 5.000.000 (volume 0) sampai 27 Jul 2020, lalu 560 pada 28 Jul 2020. Menghasilkan return palsu -100%.
2. **Saham tidak likuid** (hari volume 0): BSWD 95%, BPII 62%, BCIC 37%, MAYA 13%. Fraksi return nol: BSWD 96%, BPII 79%, BEKS 70%, BCIC 50%, BABP 42%. Return nol mengecilkan risiko semu. Tidak adanya nilai kosong bukan bukti data lengkap.
3. **Nama di Tabel 1 jurnal tidak cocok dengan Yahoo:**

| Ticker | Menurut jurnal | Menurut Yahoo |
|---|---|---|
| BPII | Bank Panin Dubai Syariah | PT Batavia Prosperindo Internasional (nama tidak menunjukkan bank) |
| BEKS | Bank Bumi Arta (eks Pundi) | Bank Pembangunan Daerah Banten |
| BSWD | Bank Sahabat Sampoerna | Bank of India Indonesia |
| BCIC | Bank Capital Indonesia | Bank JTrust Indonesia |

Dugaan (belum terverifikasi): Bank Panin Dubai Syariah berkode PNBS.
4. Lima ticker yang dibuang jurnal (36 menjadi 31) tidak disebutkan.
