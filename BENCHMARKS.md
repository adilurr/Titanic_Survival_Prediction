# Benchmarks — `adilurr/Titanic_Survival_Prediction`

- **Date:** 2026-12-07 (`2026-12-07T17:55:17+05:30`)
- **Commit:** `6384a689cb0ac6ddecfdbc286f2c1df6b5be047c`
- **Raw Logs:** [`benchmarks/logs/`](benchmarks/logs/)

## Machine & Runtime Environment

| Component | Value |
| --- | --- |
| CPU | `11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz` (2 cores, 4 logical processors, 2995 MHz) |
| RAM | `7.79 GB` (`8,362,713,088` bytes) |
| OS | `Microsoft Windows 11 Home Single Language 10.0.26300` (Build `26300`, 64-bit) |
| Python | `3.11.9` |
| Docker | Not installed (`docker` command not recognized) |

---

## Summary of Findings

| Category | Metric | Status / Result | Log |
| --- | --- | --- | --- |
| Existing tests | Pass count / coverage | **Not applicable** — repository contains no test suite (`LICENSE`, `README.md`, `Titanic_Survival_Prediction.ipynb` only) | [`repro_check.log`](benchmarks/logs/repro_check.log) |
| Notebook execution & model metrics | Training & test accuracy (`LogisticRegression`) | **Not reproducible** — dataset `/content/train.csv` (and `train.csv`) is not included in the repository; additionally, global Python lacks notebook dependencies (`numpy`, `pandas`, `seaborn`, `pyngrok`) | [`notebook_exec.log`](benchmarks/logs/notebook_exec.log), [`repro_check.log`](benchmarks/logs/repro_check.log) |
| Flask + ngrok API latency | Latency (`GET /`, `POST /predict`) | **Not reproducible** — saved weights `logistic_regression_model.pkl` are missing (require training on missing `train.csv`) and ngrok authtoken placeholder `"#enter your auth token here"` is unset | [`repro_check.log`](benchmarks/logs/repro_check.log) |
| Peak memory | Training / serving RSS | **Not reproducible** — training/serving cannot run without the dataset and serialized model | — |
| Docker image size | `docker build` | **Not applicable / Not reproducible** — no `Dockerfile` in repository and Docker is not installed | — |

*(Note: `Titanic_Survival_Prediction.ipynb` contains static pre-saved outputs from a prior Google Colab session, which were not executed here and are excluded per the requirement to report only numbers measured on this machine.)*

---

## Verification Commands & Raw Output

### 1. Repository & Artifact Presence Check
**Command:**
```powershell
cd "m:\Titanic_Survival_Prediction"
@'
import os, json
nb = json.load(open("Titanic_Survival_Prediction.ipynb", encoding="utf-8"))
print("Files in repo:", sorted(os.listdir(".")))
print("Code cells count:", sum(1 for c in nb["cells"] if c["cell_type"] == "code"))
for p in ["/content/train.csv", "train.csv", "logistic_regression_model.pkl"]:
    print(f"Exists {p}: {os.path.exists(p)}")
'@ | python - 2>&1 | Tee-Object -FilePath "m:\Titanic_Survival_Prediction\benchmarks\logs\repro_check.log"
```
**Raw Output ([`benchmarks/logs/repro_check.log`](benchmarks/logs/repro_check.log)):**
```text
Files in repo: ['.git', 'LICENSE', 'README.md', 'Titanic_Survival_Prediction.ipynb', 'benchmarks']
Code cells count: 43
Exists /content/train.csv: False
Exists train.csv: False
Exists logistic_regression_model.pkl: False
```

### 2. Notebook Execution Check
**Command:**
```powershell
cd "m:\Titanic_Survival_Prediction"
@'
import json, traceback
nb = json.load(open("Titanic_Survival_Prediction.ipynb", encoding="utf-8"))
ns = {}
for idx, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if not src.strip() or src.strip().startswith("!"):
        continue
    try:
        exec(compile(src, f"cell_{idx}", "exec"), ns)
        print(f"Cell {idx}: OK")
    except Exception as e:
        print(f"Cell {idx}: FAILED with {type(e).__name__}: {e}")
        break
'@ | python - 2>&1 | Tee-Object -FilePath "m:\Titanic_Survival_Prediction\benchmarks\logs\notebook_exec.log"
```
**Raw Output ([`benchmarks/logs/notebook_exec.log`](benchmarks/logs/notebook_exec.log)):**
```text
Cell 2: FAILED with ModuleNotFoundError: No module named 'numpy'
```
Even if dependencies were installed, Cell 4 (`pd.read_csv('/content/train.csv')`) and Cell 49 (`joblib.load('logistic_regression_model.pkl')`) cannot execute because neither file exists in the repository.
