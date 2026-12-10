#!/bin/sh
set -eu

export HOME=/tmp
export NUMBA_CACHE_DIR=/tmp/numba_cache
export MPLCONFIGDIR=/tmp/matplotlib

MAP_SENTINEL=/app/artifacts/embeddings/reference_map.npz
UMAP_SENTINEL=/app/artifacts/embeddings/reference_umap.joblib
if [ ! -f "$MAP_SENTINEL" ] || [ ! -f "$UMAP_SENTINEL" ]; then
    ARCHIVE=/tmp/olfactomap-v1.0.0-artifacts.tar.gz
    ARTIFACTS_URL=${OLF_ARTIFACTS_URL:-https://github.com/kirtanswamy/olfactomap/releases/download/v1.0.0/olfactomap-v1.0.0-artifacts.tar.gz}
    curl -fsSL "$ARTIFACTS_URL" -o "$ARCHIVE"
    if [ -n "${OLF_ARTIFACTS_SHA256:-}" ]; then
        printf '%s  %s\n' "$OLF_ARTIFACTS_SHA256" "$ARCHIVE" | sha256sum -c -
    fi
    tar -xzf "$ARCHIVE" -C /app
fi

if [ ! -f "$MAP_SENTINEL" ] || [ ! -f "$UMAP_SENTINEL" ]; then
    echo "Required OlfactoMap reference map artifacts were not found after extraction." >&2
    exit 1
fi

exec uvicorn smell.api:app --host 0.0.0.0 --port "${PORT:-7860}" --workers 1
