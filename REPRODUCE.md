# Reproducing the Pipeline

Setup and deployment notes from the hackathon, kept for reference. See the [README](README.md) for results and limitations.

> **Status:** The project is closed and we no longer have access to the match data or the AWS account. The steps below need your own TF15 data and AWS resources. PQI output is not valid until the [known issue](README.md#known-issue-pqi-values-are-not-valid) is fixed.

## Step 1. Environment setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env                                # fill in values (see table below)
cp project_start.sh.template project_start.sh       # fill in SM_ROLE_ARN, SM_IMAGE_URI, CHALLENGE_PREFIX
source project_start.sh                             # activates venv + SSO login + exports env vars
```

**.env variables:**

| Variable | Description | Default |
|----------|-------------|---------|
| `AWS_PROFILE` | SSO profile name (from `aws configure sso`) | - |
| `AWS_DEFAULT_REGION` | AWS region | `eu-central-1` |
| `HACKATHON_BUCKET` | S3 bucket name provided by AWS | - |
| `BEDROCK_MODEL_ID` | Bedrock model for narratives | `eu.amazon.nova-lite-v1:0` |

**project_start.sh variables:**

| Variable | Description |
|----------|-------------|
| `SM_ROLE_ARN` | SageMaker execution role ARN |
| `SM_IMAGE_URI` | ECR image URI for the Processing container |
| `CHALLENGE_PREFIX` | S3 prefix for match data (no trailing slash) |

> Re-run `source project_start.sh` when the SSO token expires (~60 min).

## Step 2. Build the Docker container (once)

```bash
./pipelines/build_and_push.sh
```

Builds a Python 3.11-slim image and pushes it to ECR. Only needed once, or after changes to `src/` or `scripts/`.

## Step 3. Run the compute pipeline

**Option A: SageMaker (recommended, ~15-20 min)**

```bash
python pipelines/sagemaker_pipeline.py --action run
```

Submits 10 parallel jobs (5 matches x AWI + PQI), waits for completion, downloads and concatenates results. Measured end-to-end wall-clock time for the 5-match run is ~15-20 minutes. (Per-job runtime and instance sizing for a full-season cost projection are a separate question and not yet instrumented.)

**Option B: Local notebooks (fallback, ~90-120 min)**

```bash
# In Jupyter, run in order:
notebooks/run_awi_pipeline.ipynb       # -> results/awi_full.csv + results/match_moments.csv
notebooks/run_pqi_pipeline.ipynb       # -> results/pqi_full.csv
```

Checkpoint-based: completed phases are skipped on re-run after token expiry.

**Outputs after this step:**

| File | Content |
|------|---------|
| `results/awi_full.csv` | 400 rows: AWI + enrichment (HBD, pre-pass AWI, scan direction) |
| `results/pqi_full.csv` | 400 rows: PQI + sub-scores (orientation, stance, proximity) |
| `results/match_moments.csv` | Top-5 pre-pass scan moments per match |

## Step 4. Analyse results and generate figures

No S3 access required from here on. Runs from the CSVs produced in Step 3.

```bash
# In Jupyter:
notebooks/analysis_awi_results.ipynb           # AWI leaderboard, position breakdown
notebooks/analysis_awi_pqi_combined.ipynb       # Combined analysis -> figures/
notebooks/benchmark_cross_sport.ipynb           # Cross-domain benchmarking (Track 3) -> figures/
```

## Step 5. Generate AI scouting narratives

Requires Bedrock access (`eu.amazon.nova-lite-v1:0` by default).

```bash
# In Jupyter:
notebooks/bedrock_reports.ipynb                # -> results/narratives.csv
```

To use Claude Sonnet instead, set `BEDROCK_MODEL_ID=eu.anthropic.claude-sonnet-4-6` in `.env`.

> Always use an inference profile ID (prefixed `eu.`, `us.`, or `global.`). Bare model IDs are not supported for on-demand invocation.

## Step 6. Launch the dashboard

```bash
bash dashboard/run_dashboard.sh                # http://localhost:8501
```

The dashboard reads `results/awi_full.csv` and `results/pqi_full.csv` directly (merges on the fly). Narratives from `results/narratives.csv` are loaded if available but not required.

**Six tabs:**

| Tab | Purpose | Track |
|-----|---------|-------|
| Player Profile | Per-player AWI/PQI gauges, radar, PQI decomposition, phase trends | 1 |
| Match Overview | Quadrant scatter, role comparison, fatigue analysis, team AWI | 1 |
| Leaderboard | Sortable table, position-adjusted PQI toggle, role heatmap | 1 |
| Fan View | Top-3 awareness counter, 4-quadrant classification, Body Intelligence leaderboard | 2 |
| Broadcast Demo | DFL-styled live overlay mockup with AWI/PQI gauges and ticker | 2 |
| Benchmark | Cross-domain validation: qualitative parallels with aviation, NBA, NFL, tennis, rugby | 3 |

Sidebar filters: Match, Phase, Position (DFL codes), Min Coverage %. Collapsible expanders explain all metrics and DFL position codes.

The Broadcast Demo tab is also available as a standalone app:

```bash
streamlit run dashboard/broadcast_demo.py
```

---

## Deployment: Streamlit Community Cloud

The dashboard can be hosted on [Streamlit Community Cloud](https://share.streamlit.io) without any local setup:

1. Deploy from the GitHub repo, main file: `dashboard/app.py`
2. In app settings, add secrets (`.streamlit/secrets.toml` format):

```toml
[aws]
bucket = "-your-s3-bucket-name"
results_prefix = "results"
aws_access_key_id = "-your-aws-access-key-id"
aws_secret_access_key = "-your-aws-secret-access-key"
aws_session_token = "..."
region_name = "-your-aws-default-region"
```

The S3 data loader (`src/s3_data_loader.py`) reads these secrets automatically. See `.streamlit/secrets.toml.example` for the template.

> **Note:** The hackathon account uses SSO with temporary credentials (no long-lived IAM keys). The `aws_session_token` field is required and expires after ~60 minutes. Refresh before a demo session with:
> ```bash
> bash scripts/refresh_streamlit_secrets.sh
> ```
> This logs in via SSO and prints the secrets in ready-to-paste TOML format. Copy the output into Streamlit Cloud settings.

---

## Windows Users

Install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) and enable Docker Desktop's WSL2 backend. Run all commands inside a WSL2 terminal. The shell scripts (`.sh`) require bash.

Alternative without WSL2:

```powershell
# Create venv
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Load .env manually
Get-Content .env | Where-Object { $_ -notmatch '^#' -and $_ -match '=' } | ForEach-Object {
    $k, $v = $_ -split '=', 2
    [System.Environment]::SetEnvironmentVariable($k.Trim(), $v.Trim(), 'Process')
}

# SSO login
aws sso login --profile $env:AWS_PROFILE

# Launch dashboard
streamlit run dashboard/app.py --server.port 8501
```
