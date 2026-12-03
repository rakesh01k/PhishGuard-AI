# PhishGuard AI: Phishing URL Detection

Final-year CSE305 Machine Learning Fundamentals project. PhishGuard scores a **raw URL string** using lexical URL features only. It never fetches a page or makes DNS, WHOIS, TLS-certificate, or other network lookups. The saved scikit-learn pipeline contains `UrlFeatureExtractor`, making training and serving use the same transformation.

> **Dataset required:** no dataset or trained model is bundled. Metrics, plots and the API model become available only after you acquire a real dataset and run training. The trainer exits with an actionable message when `dataset/` is empty; it does not generate demonstration results.

## Architecture

![PhishGuard system architecture](architecture.png)

Raw URL → shared URL feature transformer → trained classifier → phishing probability and URL-text signals → React interface. API and model inference are local to the deployment; URLs are not fetched.

## Project files

```text
dataset/                 Place the source CSV/Parquet/XLSX here (ignored by Git)
notebooks/final_ml_project.ipynb
phishguard/features.py   URL-only features and sklearn transformer
train.py                 cleaning, splits, evaluation, persistence
models/                  generated pipeline + actual metrics after training
backend/                  FastAPI service and contract tests
frontend/                 React/Vite interface
architecture.png         project architecture diagram
report_skeleton.md        final report outline
```

## Dataset and citation

Suggested source: **PhiUSIIL Phishing URL (Website) Dataset**, UCI Machine Learning Repository, dataset 967, DOI [10.24432/C5W301](https://doi.org/10.24432/C5W301). Obtain it from [UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset), review its license/terms, and keep a raw URL column plus a binary label column. Save the file under `dataset/`. The training loader deliberately selects only those two columns and discards precomputed attributes. This project reports the acquired file, post-cleaning row count, class balance and split method at runtime rather than asserting a dataset size that may differ by version.

Known limits include source and sampling bias (legitimate URLs may overrepresent popular services), label noise, approximate registered-domain grouping without a Public Suffix List, evolving attacker patterns, and adversarial URL obfuscation. Grouping prevents common same-domain leakage where feasible; fallback stratification is explicitly reported.

## Install and train

Use Python 3.11 or newer and Node.js 20 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py --url-column URL --label-column label
```

By default the first CSV, Parquet or XLSX file in `dataset/` is loaded; column names are auto-detected when possible. Pass `--data dataset/file.csv` to select a file. Labels must map to legitimate=0 and phishing=1 (common textual labels are supported). Duplicate normalized URLs are removed. Training uses random seed 42, a domain-aware grouped split where feasible, and never tunes on the held-out test set. `--quick` skips randomized search, optional boosting, and ensemble training for a faster initial run. The full run uses RandomizedSearchCV, Random Forest, optional XGBoost/LightGBM when installed, soft voting and stacking. Optional boosters can be installed with `pip install xgboost lightgbm`.

Training writes `models/model_pipeline.joblib` and `models/metrics.json`. Actual metrics include accuracy, phishing precision/recall/F1, ROC-AUC and PR-AUC. Phishing recall is prioritized for validation selection; inspect false positives and false negatives before any operational use. `metrics.json` is generated from this dataset/model run and is not committed by default.

The acquired `phishing_and_benign_websites.csv` file had HTTPS on only about 0.1% of benign rows versus about 44.6% of phishing rows. That imbalance made HTTPS a misleading shortcut: the first model flagged Apple, Google and YouTube as phishing. The current training pipeline still extracts the HTTPS feature for inspection, but excludes it from classifier fitting. This reduced that specific shortcut, but it does not make the model a real-world safety verdict; this dataset has substantial domain and collection bias.

The API also applies a small, explicit hostname allowlist for `apple.com`, `google.com`, `youtube.com`, `microsoft.com`, `amazon.com`, `facebook.com`, `instagram.com`, and `netflix.com` to reduce obvious false alarms. Matching requires the hostname to be the domain or a subdomain (so `apple.com.attacker.example` does not match). The API labels a matched URL as low risk, but a compromised page on an allowlisted host could still be harmful. This policy layer is separate from the model and must be reviewed/maintained for real deployment.

## Run the API

```bash
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

The API loads the model once at startup from `models/model_pipeline.joblib`. Set `MODEL_PATH` to override it, `MODEL_VERSION` to label a release, and `FRONTEND_ORIGIN` to a comma-separated allowed origin list. Without a trained model `/health` reports `model_loaded: false`, while `/predict` returns HTTP 503.

### Optional online threat lookup

For a more practical known-threat check, the API can query Google Safe Browsing Lookup API v4 in addition to the local classifier. The lookup is **off by default**. When enabled, the full URL submitted to `/predict` is sent to Google, so do not use this option for private URLs, password-reset links, or URLs containing access tokens. Google says Safe Browsing is for non-commercial use and may use submitted URLs to maintain/improve its services; review [Google's API terms](https://developers.google.com/safe-browsing/terms) before enabling it. Google requires clear service attribution and a notice that accuracy is not guaranteed. This educational project shows that notice in the UI when a Google match is returned. See [the Lookup API request format](https://developers.google.com/safe-browsing/v4/lookup-api).

The Google Cloud project has Safe Browsing API enabled, and a key named `PhishGuard Local Dev` is restricted to that API. The local key is stored in the project-root `.env` file, which is excluded by `.gitignore` and has owner-only file permissions. The backend loads that file at startup. To set it up on another machine, copy `.env.example` to `.env`, then fill in the key from Google Cloud:

```bash
cp .env.example .env
# Edit .env and set GOOGLE_SAFE_BROWSING_API_KEY to your own key.
uvicorn backend.main:app --reload --port 8000
```

Do not paste the key into chat or commit `.env` to Git. Keep `GOOGLE_SAFE_BROWSING_ENABLED=false` to make no external lookup. When enabled, a threat-list match takes priority over the local model and allowlist. A no-match means only that Google did not find a known listed threat; it does not prove a URL is safe. If Google's service is unavailable, the API returns the local-model result and explains the lookup error.

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com/account"}'
```

`POST /predict` validates a non-empty web-like string up to 2,048 characters and returns prediction, class label (1 phishing, 0 legitimate), probability, confidence, risk band, readable URL signals and model version. HTTPS by itself is not evidence of legitimacy. This educational probability is not a guarantee or a blocklist verdict.

## Run the frontend

```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

Set `VITE_API_URL` to the API base URL before building. The UI includes an overview, live API scanner, result/error states, and model limitations/metrics guidance. It has no mock prediction fallback.

## Tests and build

```bash
pytest backend/tests
cd frontend && npm run build
```

## Deployment

- **Render/Railway backend:** deploy from the repository root using `backend/Dockerfile`; ensure the built image includes `models/model_pipeline.joblib` (train first, and provide that artifact through the platform's private artifact storage if model binaries are excluded from Git). Set `FRONTEND_ORIGIN`, `MODEL_VERSION`, and optionally `MODEL_PATH`. Expose port 8000.
- **Vercel frontend:** import the repository, use `frontend` as project root, set `VITE_API_URL` to the deployed API URL, and deploy. Alternatively deploy with `vercel.json` from repository root. Configure the API's `FRONTEND_ORIGIN` to the deployed site.
- Never commit sensitive/private URL datasets or secrets. Restrict CORS to the actual frontend origin in production and add authentication, rate limits, monitoring, model/data versioning and drift review before wider use.

## Real-world interpretation and ethics

A high phishing probability means the URL text resembles phishing examples in the training dataset; it does not mean the page was visited, verified or proven malicious. A low probability does not guarantee safety. The tool can help people triage suspicious links and organizations add a lightweight signal to existing controls. False positives may block legitimate sites; concept drift and adversarial attackers can reduce recall. Dataset representation can create unequal error rates across languages, regions, domain registries and organizations. Keep a human review path, allowlist/blocklist context, privacy-conscious logging and measured retraining. Do not automatically punish users or block services based on this model alone.

## Viva notes

- URLs are treated as strings; inference does not need network access.
- Feature extraction is a fitted sklearn-compatible transformer persisted inside the pipeline so training/API logic cannot silently diverge.
- URL/domain deduplication and domain grouping reduce leakage; domain extraction is an approximation and the fallback is disclosed.
- Imputation and scaling sit after the extractor in the pipeline and fit only on the training partition.
- Test metrics remain held out from model choice and search. Recall is emphasized, but precision, F1, ROC-AUC and PR-AUC provide complementary views.
- Feature contributions/signals are correlational explanations, not causal evidence.
