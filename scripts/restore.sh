#!/usr/bin/env bash
# scripts/restore.sh — PostgreSQL リストア
# 使い方:
#   DATABASE_URL=postgres://... ./scripts/restore.sh backups/portal_YYYYmmdd_HHMMSS.sql.gz
set -euo pipefail

: "${DATABASE_URL:?DATABASE_URL is required}"
FILE="${1:?backup file path required}"

if [[ ! -f "$FILE" ]]; then
  echo "backup file not found: $FILE" >&2
  exit 1
fi

echo "[restore] restoring from $FILE"
gunzip -c "$FILE" | psql "$DATABASE_URL"
echo "[restore] done"
