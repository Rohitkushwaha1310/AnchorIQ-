---
title: AnchorIQ API
emoji: ⚓
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
---

# ⚓ AnchorIQ

**AnchorIQ** is an autonomous business intelligence and data analytics platform. It automatically ingests business data (CSV, Excel, JSON), validates and cleans it, performs exploratory data analysis (generating high-resolution charts), benchmarks multiple machine learning algorithms, tunes classification decision thresholds, and generates an executive AI business insights report alongside an exportable executive PDF report.

---

## 🌟 Features

### Built & Functional (v2.0)
- **Automated Inspection (`services/inspection.py`)**: Smart target detection (4 priority levels), column typing, missing values profiling, and duplicate analysis.
- **Auto Data Cleaning (`services/cleaning.py`)**: Deduplication, string whitespace trimming, date/datetime coercion, and null imputation using medians (numeric) or modes (categorical).
- **Automated Exploratory Data Analysis (`services/eda.py`)**: Generates 8 server-safe Matplotlib/Seaborn charts (Distributions, Correlation Matrix, Target Distribution, Categorical vs Target, Boxplots, Outliers, Missing Matrix, and Feature Importance).
- **Multi-Model Machine Learning Engine (`services/modeling.py`)**:
  - Automatically handles both classification and regression.
  - Benchmarks Logistic Regression / Ridge, Random Forest, and XGBoost with standard scaling.
  - Cross-validation with StratifiedKFold / KFold.
  - Automated threshold cost-tuning for classification ($FN = \$500, FP = \$50$).
  - Uploads trained pipelines to authenticated Cloudinary storage; local model files are retained only when cloud storage is unavailable.
- **AI Executive Insights (`services/insights.py`)**:
  - Generates strategic business analysis using Groq's free LLM tiers (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`).
  - Seamlessly falls back to a deterministic rule-based business intelligence engine if no API key is provided or offline.
- **Upload Safety & Validation (`app/main.py`)**: Allowed extensions check (`.csv`, `.xlsx`, `.xls`, `.json`) with HTTP 400 rejection and configurable upload size cap (default 20 MB via `MAX_UPLOAD_SIZE_MB`) with HTTP 413 rejection.
- **Automated PDF Report Generation (`services/pdf_report.py`)**: Generates a downloadable C-suite ready PDF report via ReportLab.
- **Manual Prediction Engine (`services/predictor.py`)**: Predicts outcomes and assesses risk for individual records using the saved session model.
- **A/B Testing Analysis (`services/ab_testing.py`)**: Compares two cohorts via two-sample t-tests and relative uplift metrics.
- **Interactive Web UI (`streamlit_app.py`)**: Complete Streamlit dashboard with KPI cards, charts viewer, interactive manual prediction form, and PDF export.

### Planned Features
- Polite rejection of non-business datasets (e.g., computer vision or NLP text files).
- Interactive conversational AI data agent (chat with your dataset).
- Advanced automated segmentation and cohort retention heatmaps.

---

## 🏗️ Architecture

```text
[ User / Browser / Streamlit ]
              │
              ▼  (HTTP Multipart Upload: CSV / Excel / JSON)
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend (app/main.py)               │
│                                                                 │
│   1. Upload Safeguards (Extension check + 20MB Size limit)      │
│   2. Inspection (Type inference, target detection)              │
│   3. Auto Clean (Deduplication, type fix, missing imputation)   │
│   4. Auto EDA (8 charts saved to /charts/{session_id})          │
│   5. Auto Model (Logistic/Ridge + Random Forest + XGBoost)      │
│   6. AI Insights (Groq LLM with offline rule-based fallback)     │
│   7. ReportLab PDF Export (/generate_report)                    │
└─────────────────────────────────────────────────────────────────┘
              │                           │
              ▼                           ▼
        [ Supabase ]                  [ Cloudinary ]
        Runs, insights, predictions   Charts + private datasets/models/PDFs
                    │
                  SQLite/local emergency fallback
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- Python 3.10+
- `pip` and virtual environment support

### 2. Clone and Create Virtual Environment
```bash
# Clone the repository
git clone https://github.com/Rohitkushwaha1310/AnchorIQ-.git
cd AnchorIQ

# Create and activate a clean virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate

# On Linux / macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
Install dependencies from the UTF-8 `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Edit `.env` with your Supabase and Cloudinary credentials:
```ini
# Supabase: Project Settings > Database > Connection string.
# Use the Session pooler URI for deployed/serverless environments.
SUPABASE_DB_URL=postgresql://postgres.[project-ref]:[password]@[pooler-host]:6543/postgres?sslmode=require

# Cloudinary: Dashboard > API Environment variable values.
CLOUDINARY_CLOUD_NAME=your_cloud_name
CLOUDINARY_API_KEY=your_api_key
CLOUDINARY_API_SECRET=your_api_secret

# Optional: Free tier Groq API key (https://console.groq.com)
GROQ_API_KEY=your_key_here

# Maximum upload limit in Megabytes (default: 20)
MAX_UPLOAD_SIZE_MB=20
```
> **Note**: Keep credentials only in `.env` or your deployment secret manager; never commit them. Supabase PostgreSQL is the primary database. If it is not configured or becomes unavailable, AnchorIQ switches to the emergency SQLite file configured by `ANCHORIQ_EMERGENCY_DB_PATH`; inspect `/health` for the active storage mode. Cloudinary stores charts publicly and datasets, model artifacts, and PDF reports as authenticated raw assets. If Cloudinary upload fails, those artifacts stay local as emergency fallback copies. Set `GROQ_API_KEY` blank to use rule-based insights.

### Supabase schema setup
Run the SQL in [database/schema.sql](database/schema.sql) in the Supabase SQL Editor before the first deployment. Configure Supabase Row Level Security and network access according to your deployment; the app connects through the PostgreSQL connection string and does not require the Supabase service-role key.

---

## 🏃 Running the Application

### Start the FastAPI Backend
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```
> **Important for Production (Docker / Hugging Face Spaces):** Always run a **single worker (`--workers 1`)** so in-process background jobs (`POST /analyze/async` + `GET /jobs/{job_id}`) and the global concurrency semaphore share memory safely without multiplying RAM usage.

- API Base URL: `http://localhost:8000`
- Interactive Swagger UI: `http://localhost:8000/docs`

### Deploy Backend on Hugging Face Spaces (Docker) + UI on Streamlit Community Cloud
1. **Supabase**: Run [database/schema.sql](database/schema.sql) in the Supabase SQL Editor (creates `runs`, `charts`, `insights`, `chat_messages`, `predictions`, and `jobs`).
2. **Hugging Face Space (Backend)**:
   - Create a new Space selecting **Docker** SDK (`cpu-basic`, 16 GB RAM free).
   - Push this repository (includes [Dockerfile](Dockerfile), [.dockerignore](.dockerignore), and the YAML header above with `app_port: 7860`).
   - Add **Space Secrets / Variables**: `SUPABASE_DB_URL`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `CLOUDINARY_CLOUD_NAME`, `CLOUDINARY_API_KEY`, `CLOUDINARY_API_SECRET`, `GROQ_API_KEY`, `MAX_UPLOAD_SIZE_MB=20`, `CORS_ORIGINS=https://<your-app>.streamlit.app`.
3. **Streamlit Community Cloud (Frontend)**:
   - Deploy from the same GitHub repository with main file `streamlit_app.py`.
   - Add **App Secrets**: `API_URL="https://<your-hf-username>-<your-space-name>.hf.space"`, `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `ANALYZE_TIMEOUT="900"`.

### Start the Streamlit UI
In a separate terminal window (with `.venv` activated):
```bash
streamlit run streamlit_app.py
```
- Streamlit UI: `http://localhost:8501`

---

## 📡 API Reference Summary

| Method | Endpoint | Description | Status Codes |
|---|---|---|---|
| `GET` | `/` | Root health probe for Docker / Hugging Face Spaces | `200` |
| `GET` | `/health` | Healthcheck and API version | `200` |
| `POST` | `/analyze` | Upload file (`csv`, `xlsx`, `xls`, `json`) and execute full BI pipeline synchronously | `200`, `400`, `413`, `422`, `500` |
| `POST` | `/analyze/async` | Validate upload and start background analysis job (avoids 60s gateway timeouts) | `202`, `400`, `413`, `422` |
| `GET` | `/jobs/{job_id}` | Poll background analysis job status, current stage, and `run_id` | `200`, `404` |
| `POST` | `/generate_report` | Run pipeline and stream downloadable PDF report | `200` (PDF binary), `400`, `413`, `500` |
| `POST` | `/predict` | Run manual single-row prediction against a session model | `200`, `404` (model not found), `500` |
| `POST` | `/ab_test` | Run statistical two-sample t-test between group A and B | `200`, `400`, `500` |
| `GET` | `/charts/{session_id}/{filename}` | Static file endpoint for generated charts | `200`, `404` |

---

## 🧪 Testing

AnchorIQ comes with a comprehensive pytest test suite validating all service modules, FastAPI endpoints, edge cases, and upload safeguards.

Run all tests:
```bash
pytest tests/test_api_and_services.py
```

### Edge Cases Covered:
1. Normal small CSV datasets.
2. Datasets with missing values and duplicate rows.
3. Empty files (properly rejected with HTTP 400).
4. Single-column datasets (gracefully processed without server crashes).
5. Targets with only a single unique class (returns a clear explanatory error).
6. Small sample datasets (<30 rows).
7. End-to-end full dataset regression testing on `telco_churn.csv`.
8. Upload safeguards: rejection of disallowed file types (`.exe` with HTTP 400) and payloads exceeding the file limit (HTTP 413).

---

## ⚠️ Limitations
- **File Size**: Uploads exceeding 20 MB (configurable via `MAX_UPLOAD_SIZE_MB`) are rejected by design to prevent out-of-memory errors on free-tier deployments.
- **Supervised ML Requirements**: Predictive modeling requires at least 15 valid sample rows and at least 2 distinct outcome classes in the target column.
- **LLM Rate Limits**: Free Groq API keys operate under standard free-tier rate limits. When limits are exceeded or keys are absent, AnchorIQ falls back to deterministic rule-based insights without interruption.
