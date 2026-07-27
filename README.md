# WebSI — WebSpasial-Intelligence

**Program Komputer Deteksi Dini Penyakit Tanaman Lada (_Piper nigrum_ L.) Berbasis Spasial**

Mesin inti **Spatial-Weighted Support Vector Machine (SW-SVM)**: kernel Radial Basis
Function (RBF) yang diinjeksi matriks pembobotan spasial **Inverse Distance Weighting
(IDW)**, sehingga model klasifikasi memperhitungkan autokorelasi spasial sebaran
penyakit antar-tanaman/petak.

> Luaran tambahan Tahun-1 hibah **Penelitian Fundamental Reguler (PFR) DRTPM 2026**,
> Universitas Cokroaminoto Palopo.

---

## Deskripsi

WebSI mengklasifikasikan status kesehatan tanaman lada ke dalam tiga kelas — **sehat**,
**terinfeksi patogen**, dan **terserang hama** — dengan memperhitungkan lokasi geografis
tiap sampel. Program mengubah keluaran label tunggal menjadi keputusan yang dapat
dipercaya melalui lapisan konformal (zona ambiguitas) dan menyajikannya sebagai peta
risiko berformat GeoJSON untuk media WebGIS.

## Arsitektur / Modul

| No | Modul | Fungsi |
|----|-------|--------|
| 1 | Ekstraksi Fitur (25-dim) | Warna HSV (6), tekstur GLCM (8), bentuk Hu (7), geometri (4) |
| 2 | Pembobotan Spasial IDW | `w(cᵢ,cⱼ) = 1 / (1 + (dᵢⱼ / σₛ)ᵖ)` |
| 3 | Kernel Spatial-Weighted | `K_SW = exp(-γ‖xᵢ-xⱼ‖²) · w` dan varian hybrid RBF-anchored |
| 4 | Mesin Klasifikasi SW-SVM | SVM kernel precomputed, positive semi-definite |
| 5 | Validasi Ganda | Acak terstratifikasi + blok spasial (leave-one-region-out) |
| 6 | Lapisan Konformal | Set prediksi Mondrian → zona ambiguitas |
| 7 | Peta Risiko WebGIS | Keluaran GeoJSON (AMAN / WASPADA / BAHAYA) |

## Kebutuhan Sistem

- Python 3.10 atau lebih baru
- Berjalan pada CPU (tanpa GPU); lintas-platform (Windows/Linux/macOS)

## Instalasi

```bash
pip install -r requirements.txt
```

## Cara Menjalankan

Jalankan demonstrasi pipeline end-to-end (menyertakan pembangkit data sintetis):

```bash
python Algoritma_WebSI.py
```

Untuk data nyata, gunakan fungsi modular dari dalam skrip Anda:

```python
from Algoritma_WebSI import SpatialWeightedSVM, validasi_blok_spasial, peta_risiko_geojson

model = SpatialWeightedSVM(mode="hybrid", gamma=0.01, sigma_s=50.0, alpha=0.25)
model.fit(X, y, coords)                 # X: fitur 25-dim, coords: centroid (x,y) meter
pred = model.predict(X_baru, coords_baru)
```

## Keluaran

- Metrik validasi acak dan validasi blok spasial (akurasi, macro-F1, MCC).
- Persentase zona ambiguitas (kasus yang dirujuk ke pakar).
- Berkas peta risiko **GeoJSON** dengan kategori AMAN/WASPADA/BAHAYA untuk WebGIS.

## Pengujian (White-box)

```bash
pip install -r requirements-dev.txt
coverage run --branch -m pytest test_websi_whitebox.py
coverage report -m
```

Hasil: **29 kasus uji lulus**, **statement coverage 100%**, **branch coverage 100%**.

## Struktur Berkas

```
Algoritma_WebSI.py        # program utama (7 modul)
test_websi_whitebox.py    # test suite white-box (coverage 100%)
requirements.txt          # pustaka runtime
requirements-dev.txt      # pustaka pengujian
LICENSE                   # pernyataan hak cipta
```

## Pencipta

Syafriadi · Nirsal · Iriansa · Andi Jumardi · Akramunnisa · Sukmawati  ·
Program Studi Informatika, Fakultas Teknik Komputer, Universitas Cokroaminoto Palopo.

## Pendanaan

Penelitian Fundamental Reguler (PFR), DRTPM, Tahun Anggaran 2026.

## Sitasi

> Syafriadi, Nirsal, Iriansa, Ichwan Muis. _WebSI (WebSpasial-Intelligence): Program
> Komputer Deteksi Dini Penyakit Tanaman Lada Berbasis Spatial-Weighted Support Vector
> Machine._ Universitas Cokroaminoto Palopo, 2026.

## Lisensi / Hak Cipta

Hak Cipta © 2026 Universitas Cokroaminoto Palopo. Seluruh hak dilindungi.
Lihat berkas [LICENSE](LICENSE).
