#!/usr/bin/env bash
#
# backup-db.sh - Nightly dump of the Edinburgh feedback database
# Usage: ./backup-db.sh        (run by heinrich's crontab on Colossus at 02:30)
#
# The feedback store (decisions, outcomes, agent scores, verdicts) is the one
# thing on Colossus that cannot be regenerated. This dumps it with pg_dump,
# keeps two weeks of dumps beside the app, and copies each one to the TrueNAS
# share, where a year of them is kept.
#
# The database URL comes from the app's own env file, so there is no second
# copy of the password to keep in step.
#
# Exit codes: 0 dumped and copied to the NAS; 3 dumped locally but the NAS
# share is not mounted; anything else, the dump itself failed.
#
# Restore a dump with:
#   pg_restore --clean --if-exists --no-owner -d <database-url> <file>.dump
set -euo pipefail
umask 077   # the dumps hold the whole track record: heinrich's eyes only

ENV_FILE="${EDINBURGH_ENV_FILE:-$HOME/edinburgh/.env}"
LOCAL_DIR="${EDINBURGH_BACKUP_DIR:-$HOME/edinburgh/backups}"
NAS_DIR="${EDINBURGH_BACKUP_NAS_DIR:-/mnt/truenas/edinburgh}"
KEEP_LOCAL_DAYS=14
KEEP_NAS_DAYS=365

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

url=$(grep -E '^TRADINGAGENTS_FEEDBACK_DB_URL=' "$ENV_FILE" | tail -n 1 | cut -d= -f2-)
if [[ $url != postgresql* ]]; then
    log "ERROR: no Postgres TRADINGAGENTS_FEEDBACK_DB_URL in $ENV_FILE"
    exit 1
fi
# The app's URL names SQLAlchemy's driver; libpq wants the plain scheme.
url="${url/+psycopg/}"

mkdir -p "$LOCAL_DIR"
name="edinburgh-$(date +%Y-%m-%d-%H%M).dump"
tmp="$LOCAL_DIR/.$name.partial"
trap 'rm -f "$tmp"' EXIT

# Custom format: compressed, and pg_restore can pull out a single table.
pg_dump --dbname="$url" --format=custom --file="$tmp"
# A dump that cannot be read back is not a backup: have pg_restore walk the
# whole archive before the file takes its final name.
pg_restore --file=/dev/null "$tmp"
mv "$tmp" "$LOCAL_DIR/$name"
log "dumped $name ($(du -h "$LOCAL_DIR/$name" | cut -f1))"

# Old dumps go only after a new one has landed.
find "$LOCAL_DIR" -maxdepth 1 -name 'edinburgh-*.dump' -mtime +"$KEEP_LOCAL_DAYS" -delete

# Only ever write to the real share: with the NAS unmounted the folder is an
# empty directory on Colossus's own disk, and a copy there protects nothing.
if ! mountpoint -q "$NAS_DIR"; then
    log "ERROR: $NAS_DIR is not mounted; $name is on Colossus only"
    exit 3
fi
cp "$LOCAL_DIR/$name" "$NAS_DIR/.$name.partial"
cmp "$LOCAL_DIR/$name" "$NAS_DIR/.$name.partial"
mv "$NAS_DIR/.$name.partial" "$NAS_DIR/$name"
find "$NAS_DIR" -maxdepth 1 -name 'edinburgh-*.dump' -mtime +"$KEEP_NAS_DAYS" -delete
log "copied $name to $NAS_DIR"
