# PanganLink - AI Service

Layanan *AI Service* untuk platform **PanganLink** yang dibangun menggunakan **Python** dan **FastAPI** untuk prediksi tren harga pasar komoditas pangan (beras, cabai merah, bawang merah) dan rekomendasi bagi petani.

---

## Fitur & Komponen

- **REST API Prediksi & Health Check** (`app/api/v1/endpoints/ai.py`, `health.py`).
- **Pipeline Machine Learning (`ml/`)**:
  - Preprocessing, splitting, training, dan evaluasi (`ml/preprocess.py`, `ml/split.py`, `ml/train.py`, `ml/train_huber.py`, `ml/eval.py`).
  - Artefak model terlatih **Huber Regression** (`ml/models/run_huber_20260610_200808/`) untuk komoditas beras, cabai merah, dan bawang merah, serta eksperimen **Prophet** (`app/services/prophet_model.py`, `data/try_prophet_beras.py`).
- **Dataset Historis (`data/raw/`)**: Data harga komoditas 2022–2026 (`komoditas_beras_2022_2026.csv`, `komoditas_cabai_merah_2022_2026.csv`, `komoditas_bawang_merah_2022_2026.csv`).

---

## Teknologi

- **Python 3.11+**, **FastAPI**, **Uvicorn**, **Pydantic v2**
- **scikit-learn**, **Prophet**, **pandas**, **matplotlib**, **joblib**
- **SQLAlchemy**, **PyMySQL**
- **Docker** & **Docker Compose** (`Dockerfile`, `docker-compose.yml`)
- **pytest**, **httpx**, **ruff**

---

## Dokumentasi

- [API Documentation](./API_DOCUMENTATION.md) — Daftar endpoint untuk mengakses prediksi AI.
- [AI Documentation](./AI_DOCUMENTATION.md) — Detail arsitektur model dan pipeline AI.

---

## Setup & Instalasi

### Persyaratan
- **Python 3.11+**
- **uv** (atau `pip`)

### Langkah-langkah
1. Salin file environment:
   ```bash
   cp .env.example .env
   ```
2. Sesuaikan konfigurasi database dan storage di `.env`.
3. Instal dependensi:
   ```bash
   pip install uv
   uv pip install --system -e '.[dev]'
   ```
4. Jalankan server FastAPI:
   ```bash
   uvicorn app.main:app --reload
   ```
   Server berjalan di `http://localhost:8000` (dokumentasi interaktif di `/docs`).

### Testing & Docker
```bash
pytest
docker build -t be-panganlink-ai-service .
```

---

## Tim Pengembang

Proyek tugas mata kuliah Komputasi Awan oleh:
Ghinova Klarisa Irawadi, Felix Angga Resky, Parisan Apro, Raelqiansyah Putranta Dibrata, Difie Anggely.
