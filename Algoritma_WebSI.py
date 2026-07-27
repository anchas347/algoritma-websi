# -*- coding: utf-8 -*-
# ============================================================================
#  PROGRAM KOMPUTER: ALGORITMA WebSI  (WebSpasial-Intelligence)
#  Deteksi Dini Penyakit Tanaman Lada (Piper nigrum L.) Berbasis Spasial
# ----------------------------------------------------------------------------
#  Jenis Ciptaan : Program Komputer
#  Judul Ciptaan : "Program Komputer Algoritma WebSI (WebSpasial-Intelligence)
#                   untuk Deteksi Dini Penyakit Tanaman Lada Berbasis Spasial"
#  Pencipta      : Syafriadi; Nirsal; Iriansa; Ichwan Muis
#  Pemegang Hak  : Universitas Cokroaminoto Palopo, Palopo, Sulawesi Selatan
#  Tahun         : 2026
#  Sumber Dana   : Penelitian Fundamental Reguler (PFR) - DRTPM, Tahun 2026
#
#  Hak Cipta (C) 2026 Universitas Cokroaminoto Palopo. Seluruh hak dilindungi.
#  Ciptaan ini didaftarkan sebagai luaran tambahan Tahun-1 hibah PFR 2026.
# ----------------------------------------------------------------------------
#  RINGKASAN
#  Algoritma WebSI merekayasa mesin klasifikasi Spatial-Weighted Support Vector
#  Machine (SW-SVM): kernel Radial Basis Function (RBF) yang diinjeksi matriks
#  pembobotan spasial Inverse Distance Weighting (IDW) sehingga model
#  memperhitungkan autokorelasi spasial sebaran penyakit antar-tanaman/petak.
#  Program terdiri atas tujuh modul yang saling terhubung:
#    (1) Ekstraksi fitur 25 dimensi (warna HSV, tekstur GLCM, bentuk Hu, geometri)
#    (2) Matriks bobot spasial IDW
#    (3) Kernel spatial-weighted (multiplikatif) + varian hybrid RBF-anchored
#    (4) Mesin klasifikasi SW-SVM (kernel precomputed, positive semi-definite)
#    (5) Validasi ganda: acak terstratifikasi + blok spasial (leave-region-out)
#    (6) Lapisan konformal (zona ambiguitas) untuk keputusan yang dapat dipercaya
#    (7) Keluaran peta risiko WebGIS (GeoJSON) untuk media WebSI
# ============================================================================

from __future__ import annotations
import json
import math
import numpy as np

# ---- Dependensi ilmiah (scikit-learn / scipy) ------------------------------
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

# ---- Dependensi ekstraksi fitur citra (opsional saat runtime) --------------
try:
    import cv2
    from skimage.feature import graycomatrix, graycoprops
    _CITRA_OK = True
except Exception:                       # program tetap dapat diimpor tanpa cv2/skimage
    _CITRA_OK = False


# ============================================================================
#  KONSTANTA GLOBAL
# ============================================================================
KELAS = ["healthy", "pathogen", "pest"]          # 0=sehat, 1=patogen, 2=hama
NAMA_FITUR = [
    # Warna HSV (6)
    "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std",
    # Tekstur GLCM (8)
    "glcm_contrast_mean", "glcm_homogeneity_mean", "glcm_energy_mean",
    "glcm_correlation_mean", "glcm_contrast_std", "glcm_homogeneity_std",
    "glcm_energy_std", "glcm_correlation_std",
    # Bentuk Hu moments (7)
    "hu1", "hu2", "hu3", "hu4", "hu5", "hu6", "hu7",
    # Geometri (4)
    "geo_w", "geo_h", "geo_area", "geo_aspect",
]
DIM_FITUR = len(NAMA_FITUR)                       # = 25


# ============================================================================
#  MODUL 1 — EKSTRAKSI FITUR 25 DIMENSI
#  Merepresentasikan setiap kotak-batas (bounding box) daun/tanaman menjadi
#  vektor 25 dimensi yang bermakna agronomis: warna, tekstur, bentuk, geometri.
# ============================================================================
def ekstraksi_fitur(citra_bgr: np.ndarray, bbox: tuple) -> np.ndarray:
    """Ekstrak 25 fitur dari satu bounding box pada citra.

    Parameter
    ---------
    citra_bgr : np.ndarray  Citra BGR (format OpenCV).
    bbox      : (x, y, w, h) Koordinat kotak-batas objek.

    Keluaran
    --------
    np.ndarray shape (25,) sesuai urutan NAMA_FITUR.
    """
    if not _CITRA_OK:
        raise RuntimeError("cv2/skimage tidak tersedia; gunakan fitur pra-ekstraksi.")
    x, y, w, h = [int(v) for v in bbox]
    patch = citra_bgr[y:y + h, x:x + w]
    if patch.size == 0:
        return np.zeros(DIM_FITUR, dtype=float)

    # (a) Warna — statistik kanal HSV
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h_mean, s_mean, v_mean = hsv.reshape(-1, 3).mean(axis=0)
    h_std, s_std, v_std = hsv.reshape(-1, 3).std(axis=0)

    # (b) Tekstur — Gray-Level Co-occurrence Matrix pada 4 orientasi
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, distances=[1],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=256, symmetric=True, normed=True)
    tex = {}
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        vals = graycoprops(glcm, prop).ravel()      # 1 x 4 orientasi
        tex[prop + "_mean"] = float(vals.mean())
        tex[prop + "_std"] = float(vals.std())

    # (c) Bentuk — 7 Hu moments (invarian translasi/rotasi/skala), log-transform
    hu = cv2.HuMoments(cv2.moments(gray)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)

    # (d) Geometri — dimensi kotak-batas
    geo_w, geo_h = float(w), float(h)
    geo_area = geo_w * geo_h
    geo_aspect = geo_w / geo_h if geo_h > 0 else 0.0

    return np.array([
        h_mean, s_mean, v_mean, h_std, s_std, v_std,
        tex["contrast_mean"], tex["homogeneity_mean"], tex["energy_mean"],
        tex["correlation_mean"], tex["contrast_std"], tex["homogeneity_std"],
        tex["energy_std"], tex["correlation_std"],
        hu[0], hu[1], hu[2], hu[3], hu[4], hu[5], hu[6],
        geo_w, geo_h, geo_area, geo_aspect,
    ], dtype=float)


# ============================================================================
#  MODUL 2 — MATRIKS PEMBOBOTAN SPASIAL (INVERSE DISTANCE WEIGHTING)
#  w(c_i, c_j) = 1 / (1 + (d_ij / sigma_s)^p)
#  d_ij : jarak Euclid (meter) antar-centroid; sigma_s : bandwidth; p : eksponen.
# ============================================================================
def jarak_euclid(coords: np.ndarray) -> np.ndarray:
    """Matriks jarak Euclid berpasangan (meter) dari koordinat centroid (n x 2)."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def bobot_idw(coords_a: np.ndarray, coords_b: np.ndarray,
              sigma_s: float, p: int = 2) -> np.ndarray:
    """Matriks bobot spasial IDW antara dua himpunan centroid.

    w = 1 / (1 + (d / sigma_s)^p);  p in {1, 2} menjaga sifat PSD.
    """
    diff = coords_a[:, None, :] - coords_b[None, :, :]
    d = np.sqrt((diff ** 2).sum(axis=-1))
    return 1.0 / (1.0 + (d / float(sigma_s)) ** p)


# ============================================================================
#  MODUL 3 — KERNEL SPATIAL-WEIGHTED (MULTIPLIKATIF & HYBRID RBF-ANCHORED)
# ============================================================================
def kernel_rbf(Xa: np.ndarray, Xb: np.ndarray, gamma: float) -> np.ndarray:
    """Kernel RBF fitur: K = exp(-gamma * ||xa - xb||^2)."""
    a2 = (Xa ** 2).sum(1)[:, None]
    b2 = (Xb ** 2).sum(1)[None, :]
    d2 = np.maximum(a2 + b2 - 2.0 * Xa @ Xb.T, 0.0)
    return np.exp(-gamma * d2)


def kernel_sw(Xa, Xb, Ca, Cb, gamma, sigma_s, p=2):
    """Kernel spatial-weighted MULTIPLIKATIF (Hadamard product):
        K_SW = exp(-gamma||xi-xj||^2) * w(ci, cj).
    Bersifat positive semi-definite (RBF PSD x IDW PSD).
    """
    return kernel_rbf(Xa, Xb, gamma) * bobot_idw(Ca, Cb, sigma_s, p)


def kernel_hybrid(Xa, Xb, Ca, Cb, gamma, sigma_s, alpha=0.25, p=2):
    """Kernel HYBRID RBF-anchored (bentuk aditif, anti-collapse lintas-wilayah):
        K_hybrid = (1-alpha) * K_RBF + alpha * K_SW
                 = K_RBF * ((1-alpha) + alpha * w).
    Saat w -> 0 (tak ada tetangga dalam bandwidth), K_hybrid -> (1-alpha)K_RBF > 0,
    sehingga classifier tidak degenerate pada ekstrapolasi lintas-kebun.
    """
    Krbf = kernel_rbf(Xa, Xb, gamma)
    w = bobot_idw(Ca, Cb, sigma_s, p)
    return (1.0 - alpha) * Krbf + alpha * (Krbf * w)


# ============================================================================
#  MODUL 4 — MESIN KLASIFIKASI SPATIAL-WEIGHTED SVM
#  Membungkus sklearn SVC(kernel='precomputed') dengan kernel SW/hybrid.
# ============================================================================
class SpatialWeightedSVM:
    """Spatial-Weighted Support Vector Machine (SW-SVM).

    Parameter
    ---------
    mode     : 'sw' (multiplikatif) atau 'hybrid' (RBF-anchored).
    gamma    : bandwidth kernel RBF fitur.
    sigma_s  : bandwidth spasial IDW (meter).
    alpha    : bobot spasial pada mode hybrid (0..1), default 0.25.
    p        : eksponen peluruhan IDW (1 atau 2).
    C        : parameter regularisasi SVM.
    """

    def __init__(self, mode="hybrid", gamma=0.01, sigma_s=50.0,
                 alpha=0.25, p=2, C=1.0, class_weight="balanced"):
        self.mode = mode
        self.gamma = gamma
        self.sigma_s = sigma_s
        self.alpha = alpha
        self.p = p
        self.C = C
        self.class_weight = class_weight
        self._scaler = StandardScaler()

    def _kernel(self, Xa, Xb, Ca, Cb):
        if self.mode == "sw":
            return kernel_sw(Xa, Xb, Ca, Cb, self.gamma, self.sigma_s, self.p)
        return kernel_hybrid(Xa, Xb, Ca, Cb, self.gamma, self.sigma_s,
                             self.alpha, self.p)

    def fit(self, X, y, coords):
        """Latih SW-SVM. X: fitur (n x 25); y: label; coords: centroid (n x 2)."""
        self._Xtr = self._scaler.fit_transform(X)
        self._Ctr = np.asarray(coords, float)
        Ktr = self._kernel(self._Xtr, self._Xtr, self._Ctr, self._Ctr)
        self._svc = SVC(kernel="precomputed", C=self.C,
                        class_weight=self.class_weight, probability=True)
        self._svc.fit(Ktr, y)
        return self

    def _kernel_test(self, X, coords):
        Xte = self._scaler.transform(X)
        Cte = np.asarray(coords, float)
        return self._kernel(Xte, self._Xtr, Cte, self._Ctr)

    def predict(self, X, coords):
        return self._svc.predict(self._kernel_test(X, coords))

    def predict_proba(self, X, coords):
        return self._svc.predict_proba(self._kernel_test(X, coords))


# ============================================================================
#  MODUL 5 — VALIDASI GANDA (ACAK TERSTRATIFIKASI & BLOK SPASIAL)
#  Validasi blok spasial mencegah kebocoran spasial (spatial leakage) dan
#  mengungkap bias optimistik yang disembunyikan oleh validasi acak.
# ============================================================================
def validasi_acak(model_factory, X, y, coords, n_splits=5, seed=42):
    """Cross-validation acak terstratifikasi. Mengembalikan metrik rerata+std."""
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    acc, f1, mcc = [], [], []
    for tr, te in skf.split(X, y):
        m = model_factory().fit(X[tr], y[tr], coords[tr])
        yp = m.predict(X[te], coords[te])
        acc.append(accuracy_score(y[te], yp))
        f1.append(f1_score(y[te], yp, average="macro"))
        mcc.append(matthews_corrcoef(y[te], yp))
    return _ringkas(acc, f1, mcc)


def validasi_blok_spasial(model_factory, X, y, coords, region, seed=42):
    """Leave-one-region-out (blok spasial): satu kebun jadi uji, sisanya latih."""
    region = np.asarray(region)
    acc, f1, mcc = [], [], []
    for r in np.unique(region):
        te = region == r
        tr = ~te
        if len(np.unique(y[tr])) < 2 or te.sum() == 0:
            continue
        m = model_factory().fit(X[tr], y[tr], coords[tr])
        yp = m.predict(X[te], coords[te])
        acc.append(accuracy_score(y[te], yp))
        f1.append(f1_score(y[te], yp, average="macro"))
        mcc.append(matthews_corrcoef(y[te], yp))
    return _ringkas(acc, f1, mcc)


def _ringkas(acc, f1, mcc):
    return {
        "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
        "macroF1_mean": float(np.mean(f1)), "macroF1_std": float(np.std(f1)),
        "MCC_mean": float(np.mean(mcc)), "MCC_std": float(np.std(mcc)),
        "n_fold": len(acc),
    }


# ============================================================================
#  MODUL 6 — LAPISAN KONFORMAL (ZONA AMBIGUITAS)
#  Memberikan keputusan yang dapat dipercaya: set prediksi dengan jaminan
#  cakupan per-kelas (Mondrian). Kasus |C(x)|>1 = zona ambiguitas (dirujuk
#  ke pakar), kasus singleton = keputusan otomatis. Menjadi dasar peta risiko.
# ============================================================================
def _qhat(skor: np.ndarray, alpha: float) -> float:
    """Kuantil konformal terkoreksi hingga (finite-sample)."""
    n = len(skor)
    if n == 0:
        return np.inf
    k = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(skor, k, method="higher"))


def ambang_mondrian(P_kalibrasi: np.ndarray, y_kalibrasi: np.ndarray,
                    alpha: float = 0.10) -> np.ndarray:
    """Ambang konformal per-kelas (Mondrian) dengan skor LAC s = 1 - p_y."""
    K = P_kalibrasi.shape[1]
    q = np.zeros(K)
    for c in range(K):
        skor_c = 1.0 - P_kalibrasi[y_kalibrasi == c, c]
        q[c] = _qhat(skor_c, alpha)
    return q


def set_prediksi(P: np.ndarray, q_kelas: np.ndarray) -> np.ndarray:
    """Set prediksi konformal: label c masuk set bila (1 - p_c) <= q_c."""
    return (1.0 - P) <= q_kelas[None, :]


def kategori_risiko(set_mask_row: np.ndarray) -> str:
    """Terjemahkan set prediksi menjadi kategori risiko untuk peta WebSI.

    Singleton {sehat}       -> 'AMAN'      (keputusan otomatis)
    Singleton {patogen/hama}-> 'BAHAYA'    (keputusan otomatis, terinfeksi)
    |set| > 1 (ambigu)      -> 'WASPADA'   (zona ambiguitas, rujuk pakar)
    set kosong              -> 'WASPADA'   (di luar jaminan, rujuk pakar)
    """
    idx = np.where(set_mask_row)[0]
    if len(idx) == 1:
        return "AMAN" if idx[0] == 0 else "BAHAYA"
    return "WASPADA"


# ============================================================================
#  MODUL 7 — KELUARAN PETA RISIKO WebGIS (GeoJSON)
#  Menyusun lapisan peta risiko per-petak untuk ditampilkan pada media WebSI.
# ============================================================================
def peta_risiko_geojson(lon, lat, kategori, prob_maks, path_keluaran=None):
    """Bangun FeatureCollection GeoJSON titik-risiko untuk WebGIS.

    Setiap titik: koordinat (lon, lat), kategori risiko, dan probabilitas.
    Warna disematkan agar langsung dapat dirender di peta daring.
    """
    warna = {"AMAN": "#2ca02c", "WASPADA": "#ff7f0e", "BAHAYA": "#d62728"}
    fitur = []
    for i in range(len(lon)):
        fitur.append({
            "type": "Feature",
            "geometry": {"type": "Point",
                         "coordinates": [float(lon[i]), float(lat[i])]},
            "properties": {
                "kategori_risiko": str(kategori[i]),
                "probabilitas": round(float(prob_maks[i]), 4),
                "warna": warna.get(str(kategori[i]), "#7f7f7f"),
            },
        })
    fc = {"type": "FeatureCollection",
          "name": "WebSI_Peta_Risiko_Penyakit_Lada",
          "features": fitur}
    if path_keluaran:
        with open(path_keluaran, "w", encoding="utf-8") as f:
            json.dump(fc, f, ensure_ascii=False, indent=2)
    return fc


# ============================================================================
#  PIPELINE UTAMA — DEMONSTRASI END-TO-END ALGORITMA WebSI
# ============================================================================
def _data_sintetis(n=360, seed=7):
    """Bangkitkan data sintetis berlabel + koordinat spasial berklaster
    (untuk demonstrasi/pengujian bila dataset lapangan tidak tersedia)."""
    rng = np.random.default_rng(seed)
    per = n // 3
    pusat_fitur = {0: 0.0, 1: 1.4, 2: 2.6}          # pergeseran per kelas
    pusat_kebun = np.array([[0, 0], [500, 40], [60, 520]], float)
    X, y, C, reg = [], [], [], []
    for c in range(3):
        X.append(rng.normal(pusat_fitur[c], 1.0, size=(per, DIM_FITUR)))
        y += [c] * per
        k = rng.integers(0, 3, size=per)            # kebun acak
        C.append(pusat_kebun[k] + rng.normal(0, 25, size=(per, 2)))
        reg += list(k)
    X = np.vstack(X); C = np.vstack(C)
    y = np.array(y); reg = np.array(reg)
    idx = rng.permutation(len(y))
    return X[idx], y[idx], C[idx], reg[idx]


def main():
    print("=" * 68)
    print(" ALGORITMA WebSI — Demonstrasi Pipeline Deteksi Dini Berbasis Spasial")
    print("=" * 68)

    # 1) Data (fitur 25-dim + koordinat centroid + label kebun)
    X, y, coords, region = _data_sintetis()
    print(f"[1] Data       : {X.shape[0]} sampel, {X.shape[1]} fitur, "
          f"{len(np.unique(region))} kebun")

    # 2) Bandwidth spasial otomatis (persentil ke-50 jarak berpasangan)
    d = jarak_euclid(coords)
    sigma_s = float(np.percentile(d[d > 0], 50))
    print(f"[2] IDW        : sigma_s (median jarak) = {sigma_s:.1f} m")

    factory = lambda: SpatialWeightedSVM(mode="hybrid", gamma=0.01,
                                         sigma_s=sigma_s, alpha=0.25, p=2, C=1.0)

    # 3) Validasi ganda
    r_acak = validasi_acak(factory, X, y, coords)
    r_blok = validasi_blok_spasial(factory, X, y, coords, region)
    print(f"[3] Val acak   : acc={r_acak['accuracy_mean']:.3f}±{r_acak['accuracy_std']:.3f} "
          f"F1={r_acak['macroF1_mean']:.3f} MCC={r_acak['MCC_mean']:.3f}")
    print(f"    Val blok   : acc={r_blok['accuracy_mean']:.3f}±{r_blok['accuracy_std']:.3f} "
          f"F1={r_blok['macroF1_mean']:.3f} (mengungkap bias spasial)")

    # 4) Latih model final + lapisan konformal (zona ambiguitas)
    ntr = int(0.6 * len(y)); nca = int(0.8 * len(y))
    m = factory().fit(X[:ntr], y[:ntr], coords[:ntr])
    Pcal = m.predict_proba(X[ntr:nca], coords[ntr:nca])
    q = ambang_mondrian(Pcal, y[ntr:nca], alpha=0.10)
    Pte = m.predict_proba(X[nca:], coords[nca:])
    setmask = set_prediksi(Pte, q)
    kategori = [kategori_risiko(setmask[i]) for i in range(len(setmask))]
    zona_ambigu = float((setmask.sum(1) > 1).mean())
    print(f"[4] Konformal  : ambang per-kelas={np.round(q,3)} "
          f"| zona ambiguitas={zona_ambigu*100:.1f}% dirujuk ke pakar")

    # 5) Peta risiko WebGIS (koordinat demo dipetakan ke lon/lat lokal)
    lon = 120.00 + coords[nca:, 0] / 111320.0
    lat = -2.50 + coords[nca:, 1] / 110540.0
    fc = peta_risiko_geojson(lon, lat, kategori, Pte.max(1))
    dist = {k: kategori.count(k) for k in ("AMAN", "WASPADA", "BAHAYA")}
    print(f"[5] Peta WebGIS: {len(fc['features'])} titik risiko  distribusi={dist}")
    print("=" * 68)
    print(" Selesai. Algoritma WebSI siap diintegrasikan ke antarmuka WebGIS.")
    return fc


if __name__ == "__main__":
    main()
