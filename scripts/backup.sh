#!/usr/bin/env bash
# scripts/backup.sh — PostgreSQL バックアップ（pg_dump）
# 使い方:
#   DATABASE_URL=postgres://... BACKUP_DIR=/var/backups ./scripts/backup.sh
set -euo pipefail

: "${DATABASE_URL:?DATABASE_URL is required}"
BACKUP_DIR="${BACKUP_DIR:-./backups}"
mkdir -p "$BACKUP_DIR"

STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$BACKUP_DIR/portal_${STAMP}.sql.gz"

echo "[backup] dumping to $OUT"
pg_dump --no-owner --no-acl --format=plain "$DATABASE_URL" | gzip -9 > "$OUT"
echo "[backup] done: $(du -h "$OUT" | cut -f1)"

# 7 日より古いバックアップを削除
find "$BACKUP_DIR" -name 'portal_*.sql.gz' -type f -mtime +7 -delete
echo "[backup] rotated old backups (>7d removed)"
