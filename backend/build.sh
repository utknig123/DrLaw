#!/usr/bin/env bash
# exit on error
set -o errexit

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[build.sh] Script dir: ${SCRIPT_DIR}"
echo "[build.sh] Running build script in $(pwd)"
echo "[build.sh] Python: $(python -V 2>&1)"

if [ "${RENDER}" = "true" ]; then
	echo "[build.sh] Render free instance: slim install (no PyTorch)"
	python -m pip install --upgrade pip
	python -m pip install --no-cache-dir -r "${SCRIPT_DIR}/requirements-slim.txt"
	export SKIP_BACKGROUND_INIT=1
	export EMBEDDING_BACKEND=fastembed
	export RERANK_BACKEND=fastembed
	export ENABLE_MODEL_B_PARALLEL_CRITIQUE=false
	export FASTEMBED_CACHE_PATH="${SCRIPT_DIR}/.cache/fastembed"
	mkdir -p "${FASTEMBED_CACHE_PATH}"
	python -m nltk.downloader punkt || true
	python -m nltk.downloader punkt_tab || true
	echo "[build.sh] Building the legal search index into the deploy slug"
	python -c "import app; app.initialize_rag_system()"
	echo "[build.sh] Render build finished"
	exit 0
fi

echo "[build.sh] Upgrading pip/setuptools/wheel"
python -m pip install --upgrade pip
python -m pip install setuptools==75.3.0 wheel==0.44.0

echo "[build.sh] Installing requirements (using constraints.txt if present)"
REQ_FILE="${SCRIPT_DIR}/requirements.txt"
CONSTRAINTS_FILE="${SCRIPT_DIR}/constraints.txt"
if [ -f "${CONSTRAINTS_FILE}" ]; then
	echo "[build.sh] Using requirements: ${REQ_FILE} with constraints: ${CONSTRAINTS_FILE}"
	python -m pip install --no-cache-dir -r "${REQ_FILE}" -c "${CONSTRAINTS_FILE}"
else
	echo "[build.sh] Using requirements: ${REQ_FILE} (no constraints found)"
	python -m pip install --no-cache-dir -r "${REQ_FILE}"
fi

echo "[build.sh] Checking installed package compatibility with 'pip check'"
python -m pip check || echo "[build.sh] pip check reported issues (see above)"

echo "[build.sh] Verifying critical packages import cleanly"
python - <<'PY'
import importlib, sys

def check(pkg):
    try:
        m = importlib.import_module(pkg)
        v = getattr(m, '__version__', 'unknown')
        print(f"[build.sh] OK import {pkg} (version={v})")
        return True
    except Exception as e:
        print(f"[build.sh] MISSING/BROKEN {pkg}: {e}")
        return False

ok = True
for pkg in ("authlib", "qdrant_client", "redis", "rank_bm25", "torch", "sentence_transformers", "peft"):
    ok = check(pkg) and ok

if not ok:
    sys.exit(2)
PY

echo "[build.sh] pip freeze (top 60 lines)"
python -m pip freeze | sed -n '1,60p' || true

echo "[build.sh] build script finished"
