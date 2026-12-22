# ⚓ AnchorIQ

**AnchorIQ** is an autonomous business intelligence and data analytics platform. It ingests business datasets (`CSV`, `Excel`, `JSON`), validates business relevance, cleans data in memory, generates automated exploratory data analysis (EDA) visualizations, benchmarks multiple scikit-learn models with leak-free holdout evaluation, produces AI executive insights and PDF reports, and supports real-time prediction, A/B testing, and grounded dataset Q&A.

---

## 🌟 Implemented Features

- **Upload Validation & Business Gate (`app/main.py`, `services/relevance.py`)**: Enforces allowed extensions (`.csv`, `.xlsx`, `.xls`, `.json` with HTTP `400`), configurable size cap (`MAX_UPLOAD_SIZE_MB`, default `20` MB with HTTP `413`), and business-relevance filtering (HTTP `422` for non-business datasets).
- **Automated Inspection & Cleaning (`services/inspection.py`, `services/cleaning.py`)**: Priority-based target detection, duplicate removal, string trimming, numeric/datetime coercion, and median/mode imputation.
- **Automated Exploratory Data Analysis (`services/eda.py`)**: Renders 5 in-memory Matplotlib/Seaborn charts (*Feature Distributions*, *Correlation Heatmap*, *Target Distribution*, *Categorical Impact*, *Numerical Box Plots*) plus a *Top Feature Drivers* chart, uploaded to Cloudinary (`warnings` surfaced if any upload fails).
- **Leak-Free Scikit-Learn AutoML (`services/modeling.py`)**:
  - Splits train/test (`80/20`) **before** any fitting; performs 5-fold cross-validation (`StratifiedKFold` / `KFold`), probability calibration, and classification cost-threshold tuning (`$500 FN / $50 FP`) strictly on training data, then reports untouched test-set metrics (ROC-AUC/PR-AUC & accuracy for classification; R² & MAE for regression).
  - Evaluates `Logistic Regression`, `Decision Tree`, `HistGradientBoosting`, `Random Forest`, `Extra Trees` (classification) and `Ridge`, `ElasticNet`, `Lasso`, `Decision Tree`, `HistGradientBoosting`, `Random Forest`, `Extra Trees` (regression), plus a Top-3 soft-voting/averaging `Ensemble`.
  - Memory-safe defaults for 512 MB hosts: caps modeling at `10,000` rows (stratified for classification) with a response warning, bounds tree depths, enforces `n_jobs=1`, and saves a single compressed pipeline (`joblib` `compress=3`, `< 10 MB`).
- **Feature Importance Attribution (`services/explanations.py`, `services/predictor.py`)**: Generates the *Top Feature Drivers* visualization and top-3 decision drivers for single-row predictions.
- **AI Insights & Grounded Assistant Chat (`services/insights.py`, `services/agent.py`)**: Uses Groq (`GROQ_MODEL`, default `openai/gpt-oss-120b`) with automatic rule-based fallback; grounds Q&A strictly in stored run facts, dataset/model tools, and prompt-injection defenses.
- **Statistical A/B Testing & On-Demand PDF Reports (`services/ab_testing.py`, `services/pdf_report.py`)**: Runs two-sample hypothesis tests and streams ReportLab executive PDFs directly from memory.
- **Async Background Jobs (`app/main.py`, `database/db.py`)**: `POST /analyze/async` returns `202` immediately (`429` if 2 jobs are already queued/running) and `GET /jobs/{job_id}` reports live stage progress under a shared single-job concurrency lock (`_ANALYSIS_SEMAPHORE`), preventing reverse-proxy HTTP timeouts.
- **Interactive Web UI (`streamlit_app.py`)**: 9-tab Streamlit dashboard with Supabase Auth sign-in/sign-up, stage progress polling, benchmark cards, charts, PDF export, A/B testing, live prediction form, and assistant chat.

---

## 🏗️ Architecture

```text
[ Browser / Streamlit Community Cloud (streamlit_app.py) ]
              │  Bearer <Supabase JWT>
              ▼
┌─────────────────────────────────────────────────────────────────┐
│             FastAPI Backend (app/main.py, --workers 1)        │
│   GET /health  │  POST /analyze  │  POST /analyze/async (202)   │
│   GET /jobs/{id}  │  GET/DELETE /runs/{id}  │  GET /report      │
│   GET /predict/schema/{id}  │  POST /predict/{id}               │
│   POST /ab_test  │  POST /chat/{id}                             │
└─────────────────────────────────────────────────────────────────┘
         │                       │                        │
         ▼                       ▼                        ▼
   [ Supabase ]            [ Cloudinary ]             [ Groq ]
   Auth + Postgres         Public EDA PNGs +          Insights &
   (runs, charts, jobs)    Private .pkl / .csv        Grounded Chat
```

---

## 🚀 Local Setup

1. **Prerequisites:** Python `3.10+` (`3.12` in Docker), Supabase project, Cloudinary account, optional Groq API key.
2. **Install dependencies:**
   ```bash
   git clone https://github.com/Rohitkushwaha1310/AnchorIQ-.git
   cd AnchorIQ
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Database setup:** Paste and run [database/schema.sql](database/schema.sql) in the Supabase SQL Editor.
4. **Configure `.env`:** Copy [.env.example](.env.example) to `.env` and fill in your credentials (`SUPABASE_DB_URL` using Supabase's Session Pooler URI, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `CLOUDINARY_*`, optional `GROQ_API_KEY`).
5. **Run Backend (single worker required for background jobs & memory safety):**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
6. **Run Streamlit UI:**
   ```bash
   streamlit run streamlit_app.py
   ```

---

## ☁️ Cloud Deployment (Free Tier Ready)

### 1. Backend on Google Cloud Run (Recommended for Longer Runs)
Cloud Run builds directly from [Dockerfile](Dockerfile) (`python:3.12-slim`, listens on `${PORT:-7860}` with `--workers 1`) and allows up to a 900s request timeout:
```bash
gcloud run deploy anchoriq-api \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 512Mi \
  --cpu 1 \
  --concurrency 1 \
  --timeout 900 \
  --min-instances 0
```
Set your environment variables/secrets (`SUPABASE_DB_URL`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET`, `GROQ_API_KEY`, `GROQ_MODEL`, `CORS_ORIGINS`) in Cloud Run.

### 2. Backend on Render (512 MB Free Docker Web Service)
1. Create a **New Web Service** connected to your GitHub repo with **Environment = Docker** (uses [Dockerfile](Dockerfile), which reads `$PORT` automatically and runs `--workers 1`).
2. Add all required backend variables from [.env.example](.env.example) under **Environment**.
3. Set `CORS_ORIGINS` to your Streamlit Community Cloud URL (e.g. `https://your-app.streamlit.app`).
4. Note: Render Free has 512 MB RAM and sleeps after 15 minutes of inactivity; Streamlit's `POST /analyze/async` + `GET /jobs/{job_id}` polling avoids Render's HTTP proxy timeout and tolerates wake-up retries.

### 3. Frontend on Streamlit Community Cloud
1. Deploy `streamlit_app.py` from your GitHub repository using [requirements.txt](requirements.txt) (UTF-8).
2. Add **App Secrets**:
   ```toml
   API_URL = "https://your-backend-url"
   SUPABASE_URL = "https://[project-ref].supabase.co"
   SUPABASE_ANON_KEY = "your_anon_key"
   ANALYZE_TIMEOUT = "900"
   ```

---

## 📡 API Reference

| Method | Endpoint | Description | Auth |
|---|---|---|---|
| `GET` | `/` | Root service health check | Public |
| `GET` | `/health` | DB, Cloudinary, and Groq readiness flags | Public |
| `POST` | `/analyze` | Synchronous full pipeline (shared 1-job lock) | Bearer JWT |
| `POST` | `/analyze/async` | Queue background analysis job (`202`, `429` if 2 active) | Bearer JWT |
| `GET` | `/jobs/{job_id}` | Poll background job status, stage, and `run_id` | Owner |
| `GET` | `/runs` | List runs owned by authenticated user | Owner |
| `GET` | `/runs/{run_id}` | Fetch saved run details, charts, and insights | Owner |
| `DELETE` | `/runs/{run_id}` | Delete run and associated Cloudinary assets | Owner |
| `GET` | `/runs/{run_id}/report` | Stream on-demand executive PDF report | Owner |
| `GET` | `/predict/schema/{run_id}` | Fetch input validation schema for saved run | Owner |
| `POST` | `/predict/{run_id}` | Run single-row prediction with top-3 drivers | Owner |
| `POST` | `/ab_test` | Statistical two-sample hypothesis test | Owner |
| `POST` | `/chat/{run_id}` | Evidence-grounded business Q&A assistant | Owner |

---

## 🧪 Testing

Install dev dependencies and run the test suite (runs cleanly offline with `TESTING=1` using in-memory SQLite):
```bash
pip install -r requirements.txt -r requirements-dev.txt
TESTING=1 pytest tests/ -v
```
On Windows PowerShell:
```powershell
$env:TESTING="1"; pytest tests/ -v
```
GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) automatically runs all pytest tests and verifies the `docker build` on pushes and pull requests.

---

## ⚠️ Operational Limits
- **Upload Size:** Files over `MAX_UPLOAD_SIZE_MB` (default `20` MB) are rejected with HTTP `413`.
- **Modeling Row Cap:** Datasets exceeding `10,000` valid rows are stratified/randomly sampled to `10,000` rows for model training with a warning included in the response; full cleaned data is retained for EDA charts, A/B testing, and asset storage.
- **Concurrency:** `/analyze/async` accepts up to `2` queued/running jobs (`HTTP 429` above that) and executes one analysis at a time to stay safely within 512 MB RAM.
