# -*- coding: utf-8 -*-
"""
PENGUJIAN WHITE-BOX — Program Komputer Algoritma WebSI
=======================================================
Structural testing berbasis struktur internal kode (statement, branch, dan
basis-path coverage) untuk modul Algoritma_WebSI.py. Setiap kasus uji (ID
T-XXn) menargetkan cabang/jalur logika tertentu; lihat Laporan Pengujian.
Kerangka: pytest.  Ukur coverage: coverage.py (branch=True).
"""
import json
import math
import numpy as np
import pytest

import Algoritma_WebSI as W


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------
def _psd_min_eig(K):
    """Nilai eigen terkecil dari matriks simetris (untuk uji PSD)."""
    Ks = 0.5 * (K + K.T)
    return float(np.linalg.eigvalsh(Ks).min())


# ===========================================================================
# MODUL 1 — ekstraksi_fitur  (3 cabang: _CITRA_OK False, patch kosong, normal)
# ===========================================================================
def test_EF1_ekstraksi_normal():
    """T-EF1: jalur normal (_CITRA_OK True) menghasilkan vektor 25-dim finit."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    v = W.ekstraksi_fitur(img, (8, 8, 40, 40))
    assert v.shape == (W.DIM_FITUR,) == (25,)
    assert np.all(np.isfinite(v))

def test_EF2_patch_kosong():
    """T-EF2: cabang patch.size==0 -> mengembalikan vektor nol."""
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    v = W.ekstraksi_fitur(img, (100, 100, 10, 10))   # di luar citra -> kosong
    assert v.shape == (25,) and np.count_nonzero(v) == 0

def test_EF3_tanpa_pustaka_citra(monkeypatch):
    """T-EF3: cabang _CITRA_OK False -> RuntimeError."""
    monkeypatch.setattr(W, "_CITRA_OK", False)
    with pytest.raises(RuntimeError):
        W.ekstraksi_fitur(np.zeros((10, 10, 3), np.uint8), (0, 0, 5, 5))

def test_EF4_fallback_import(monkeypatch):
    """T-EF4: cabang except pada guard import (cv2/skimage tak tersedia) ->
    _CITRA_OK menjadi False saat modul dimuat ulang tanpa pustaka citra."""
    import builtins, importlib, sys
    real_import = builtins.__import__
    def fake_import(name, *a, **k):
        if name == "cv2" or name.startswith("skimage"):
            raise ImportError("diblokir untuk pengujian")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    M = importlib.reload(W)
    assert M._CITRA_OK is False           # cabang except tereksekusi
    monkeypatch.undo()                    # pulihkan import asli
    importlib.reload(M)                   # muat ulang ke keadaan normal
    assert M._CITRA_OK is True


# ===========================================================================
# MODUL 2 — jarak_euclid & bobot_idw
# ===========================================================================
def test_JE1_jarak_euclid():
    """T-JE1: matriks jarak benar, diagonal nol, simetris."""
    C = np.array([[0.0, 0.0], [3.0, 4.0]])
    D = W.jarak_euclid(C)
    assert D[0, 0] == 0 and D[1, 1] == 0
    assert math.isclose(D[0, 1], 5.0)          # 3-4-5
    assert np.allclose(D, D.T)

def test_IDW1_p2_dan_d0():
    """T-IDW1: p=2 (default); w=1 saat d=0; menurun monoton terhadap jarak."""
    C = np.array([[0.0, 0.0], [10.0, 0.0], [100.0, 0.0]])
    Wm = W.bobot_idw(C, C, sigma_s=10.0, p=2)
    assert math.isclose(Wm[0, 0], 1.0)                       # d=0 -> w=1
    assert Wm[0, 1] > Wm[0, 2]                                # makin jauh makin kecil
    assert np.all((Wm > 0) & (Wm <= 1))

def test_IDW2_p1_branch():
    """T-IDW2: cabang eksponen p=1 menghitung 1/(1+d/sigma)."""
    Ca = np.array([[0.0, 0.0]]); Cb = np.array([[10.0, 0.0]])
    w = W.bobot_idw(Ca, Cb, sigma_s=10.0, p=1)[0, 0]
    assert math.isclose(w, 1.0 / (1.0 + 1.0))                # d/sigma=1 -> 0.5


# ===========================================================================
# MODUL 3 — kernel_rbf / kernel_sw / kernel_hybrid  (+ PSD, non-collapse)
# ===========================================================================
def test_RBF1_sifat_dan_psd():
    """T-RBF1: diagonal=1, simetris, nilai (0,1], positive semi-definite."""
    rng = np.random.default_rng(1); X = rng.normal(size=(12, 5))
    K = W.kernel_rbf(X, X, gamma=0.1)
    assert np.allclose(np.diag(K), 1.0)
    assert np.allclose(K, K.T)
    assert np.all((K > 0) & (K <= 1 + 1e-12))
    assert _psd_min_eig(K) > -1e-8

def test_SW1_multiplikatif_dan_psd():
    """T-SW1: K_SW = K_RBF * w (Hadamard) dan tetap PSD."""
    rng = np.random.default_rng(2); X = rng.normal(size=(10, 4)); C = rng.normal(size=(10, 2)) * 30
    Ksw = W.kernel_sw(X, X, C, C, gamma=0.05, sigma_s=20.0, p=2)
    ref = W.kernel_rbf(X, X, 0.05) * W.bobot_idw(C, C, 20.0, 2)
    assert np.allclose(Ksw, ref)
    assert _psd_min_eig(Ksw) > -1e-8

def test_HY1_aditif_dan_psd():
    """T-HY1: K_hybrid = (1-a)K_RBF + a*K_SW, PSD."""
    rng = np.random.default_rng(3); X = rng.normal(size=(10, 4)); C = rng.normal(size=(10, 2)) * 30
    a = 0.25
    Kh = W.kernel_hybrid(X, X, C, C, gamma=0.05, sigma_s=20.0, alpha=a, p=2)
    Krbf = W.kernel_rbf(X, X, 0.05); Ksw = W.kernel_sw(X, X, C, C, 0.05, 20.0, 2)
    assert np.allclose(Kh, (1 - a) * Krbf + a * Ksw)
    assert _psd_min_eig(Kh) > -1e-8

def test_HY2_non_collapse():
    """T-HY2: saat w->0 (sigma sangat kecil, koordinat jauh), kernel SW runtuh
    ke ~0 tetapi kernel hybrid tetap > 0 (sifat anti-collapse)."""
    X = np.array([[0.0, 0.0], [0.01, 0.0]])          # fitur sangat mirip -> RBF~1
    C = np.array([[0.0, 0.0], [1000.0, 0.0]])        # koordinat sangat jauh -> w~0
    Ksw = W.kernel_sw(X, X, C, C, gamma=0.1, sigma_s=1.0, p=2)
    Kh = W.kernel_hybrid(X, X, C, C, gamma=0.1, sigma_s=1.0, alpha=0.25, p=2)
    assert Ksw[0, 1] < 1e-3                            # SW collapse
    assert Kh[0, 1] > 0.5                             # hybrid tetap kokoh (~0.75)


# ===========================================================================
# MODUL 4 — SpatialWeightedSVM  (mode 'hybrid' dan 'sw')
# ===========================================================================
@pytest.fixture(scope="module")
def data():
    return W._data_sintetis(n=90, seed=11)

def test_SVM1_hybrid_fit_predict(data):
    """T-SVM1: mode hybrid -> predict & predict_proba bentuk benar, proba jumlah 1."""
    X, y, C, _ = data
    m = W.SpatialWeightedSVM(mode="hybrid", gamma=0.02, sigma_s=100.0, alpha=0.25).fit(X, y, C)
    yp = m.predict(X, C); P = m.predict_proba(X, C)
    assert yp.shape == (len(y),)
    assert P.shape == (len(y), 3)
    assert np.allclose(P.sum(1), 1.0, atol=1e-6)

def test_SVM2_mode_sw(data):
    """T-SVM2: cabang mode='sw' (kernel multiplikatif) berjalan."""
    X, y, C, _ = data
    m = W.SpatialWeightedSVM(mode="sw", gamma=0.02, sigma_s=100.0).fit(X, y, C)
    assert m.predict(X[:5], C[:5]).shape == (5,)


# ===========================================================================
# MODUL 5 — validasi_acak & validasi_blok_spasial (termasuk cabang skip)
# ===========================================================================
def test_VA1_validasi_acak(data):
    """T-VA1: 5-fold, metrik lengkap dan dalam rentang valid."""
    X, y, C, _ = data
    f = lambda: W.SpatialWeightedSVM(mode="hybrid", gamma=0.02, sigma_s=100.0)
    r = W.validasi_acak(f, X, y, C, n_splits=5, seed=1)
    assert r["n_fold"] == 5
    assert 0 <= r["accuracy_mean"] <= 1 and -1 <= r["MCC_mean"] <= 1

def test_VB1_blok_spasial(data):
    """T-VB1: leave-one-region-out normal menghasilkan >=1 fold."""
    X, y, C, reg = data
    f = lambda: W.SpatialWeightedSVM(mode="hybrid", gamma=0.02, sigma_s=100.0)
    r = W.validasi_blok_spasial(f, X, y, C, reg)
    assert r["n_fold"] >= 1

def test_VB2_cabang_skip_kelas_tunggal():
    """T-VB2: region dgn <2 kelas pada data latih -> cabang skip (continue)."""
    # 3 region; buat sedemikian sehingga menyisakan hanya 1 kelas saat satu region diuji
    X = np.random.default_rng(5).normal(size=(30, 25))
    y = np.array([0] * 10 + [1] * 10 + [0] * 10)      # region 2 diuji -> latih kelas {0,1}? atur:
    region = np.array([0] * 10 + [1] * 10 + [2] * 10)
    # region 0 -> latih y[10:]= [1]*10+[0]*10 (2 kelas, ok); region 1 -> latih [0]*10+[0]*10 (1 kelas -> skip)
    y = np.array([0] * 10 + [1] * 10 + [0] * 10)
    f = lambda: W.SpatialWeightedSVM(mode="sw", gamma=0.05, sigma_s=50.0)
    r = W.validasi_blok_spasial(f, X, y, np.zeros((30, 2)), region)
    assert r["n_fold"] < 3                              # minimal satu region ter-skip


# ===========================================================================
# MODUL 6 — _qhat / ambang_mondrian / set_prediksi / kategori_risiko
# ===========================================================================
def test_Q1_qhat_kosong():
    """T-Q1: cabang n==0 -> inf."""
    assert W._qhat(np.array([]), 0.1) == np.inf

def test_Q2_qhat_cap_1():
    """T-Q2: n kecil + (1-alpha) tinggi -> k dibatasi 1.0 (kuantil = maksimum)."""
    s = np.array([0.1, 0.2, 0.3])
    assert math.isclose(W._qhat(s, 0.1), 0.3)          # ceil(4*0.9)/3=4/3 -> cap 1 -> max

def test_AM_SP_mondrian_dan_set():
    """T-AM1/T-SP1: ambang per-kelas (LAC) dan set prediksi konsisten."""
    P = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.2, 0.2, 0.6],
                  [0.5, 0.4, 0.1], [0.1, 0.2, 0.7], [0.33, 0.33, 0.34]])
    y = np.array([0, 1, 2, 0, 2, 1])
    q = W.ambang_mondrian(P, y, alpha=0.10)
    assert q.shape == (3,)
    mask = W.set_prediksi(P, q)
    assert mask.dtype == bool and mask.shape == P.shape
    # label sejati selalu tercakup pada data kalibrasi sendiri (LAC)
    assert all(mask[i, y[i]] for i in range(len(y)))

@pytest.mark.parametrize("row,expect", [
    (np.array([True, False, False]),  "AMAN"),     # T-KR1 singleton sehat
    (np.array([False, True, False]),  "BAHAYA"),   # T-KR2 singleton patogen
    (np.array([False, False, True]),  "BAHAYA"),   # T-KR2b singleton hama
    (np.array([True, True, False]),   "WASPADA"),  # T-KR3 ambigu (>1)
    (np.array([False, False, False]), "WASPADA"),  # T-KR4 set kosong (len!=1)
])
def test_KR_kategori_risiko(row, expect):
    """T-KR1..4: keempat cabang keputusan kategori risiko."""
    assert W.kategori_risiko(row) == expect


# ===========================================================================
# MODUL 7 — peta_risiko_geojson  (tanpa file, dengan file, warna default)
# ===========================================================================
def test_PG1_struktur_tanpa_file():
    """T-PG1: FeatureCollection valid + pemetaan warna kategori dikenal."""
    fc = W.peta_risiko_geojson([120.0, 120.1], [-2.5, -2.6],
                               ["AMAN", "BAHAYA"], [0.9, 0.8])
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) == 2
    f0 = fc["features"][0]
    assert f0["geometry"]["type"] == "Point"
    assert f0["properties"]["warna"] == "#2ca02c"      # AMAN hijau

def test_PG2_tulis_file(tmp_path):
    """T-PG2: cabang penulisan berkas GeoJSON -> file valid JSON."""
    out = tmp_path / "peta.geojson"
    W.peta_risiko_geojson([120.0], [-2.5], ["WASPADA"], [0.5], path_keluaran=str(out))
    obj = json.loads(out.read_text(encoding="utf-8"))
    assert obj["features"][0]["properties"]["kategori_risiko"] == "WASPADA"

def test_PG3_warna_default():
    """T-PG3: kategori tak dikenal -> cabang warna default '#7f7f7f'."""
    fc = W.peta_risiko_geojson([120.0], [-2.5], ["TAKDIKENAL"], [0.5])
    assert fc["features"][0]["properties"]["warna"] == "#7f7f7f"


# ===========================================================================
# PIPELINE — _data_sintetis & main  (integrasi / statement coverage)
# ===========================================================================
def test_DS1_data_sintetis():
    """T-DS1: bentuk keluaran benar, 3 kelas, region dalam {0,1,2}."""
    X, y, C, reg = W._data_sintetis(n=120, seed=3)
    assert X.shape == (120, 25) and C.shape == (120, 2)
    assert set(np.unique(y)) == {0, 1, 2}
    assert set(np.unique(reg)).issubset({0, 1, 2})

def test_MAIN1_integrasi(capsys):
    """T-MAIN1: pipeline utama berjalan end-to-end dan mengembalikan GeoJSON."""
    fc = W.main()
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) > 0
    out = capsys.readouterr().out
    assert "ALGORITMA WebSI" in out and "Peta WebGIS" in out
