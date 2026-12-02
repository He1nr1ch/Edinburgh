#!/usr/bin/env bash
#
# backup-db.sh - Nightly dump of the databases on Colossus
# Usage: ./backup-db.sh        (run by heinrich's crontab on Colossus at 02:30)
#
# Two databases, neither of which can be regenerated:
#   edinburgh  the feedback store (decisions, outcomes, agent scores, verdicts)
#   trading    Dublin's database, on the same Postgres
# Each is dumped with pg_dump; two weeks of dumps are kept beside the app and
# every one is copied to the TrueNAS share, where a year of them is kept.
#
# Edinburgh's URL comes from the app's own env file, so there is no second copy
# of the password to keep in step. "trading" belongs to the heinrich role, which
# Postgres admits over its local socket as the heinrich user, no password at all.
#
# One database failing does not stop the other. Exit codes: 0 everything dumped
# and copied to the NAS; 3 dumped locally but the NAS share is not mounted;
# 1 at least one dump or copy failed.
#
# Any exit but 0 is emailed, with the run's log lines, through the worker's own
# mailer (tradingagents/worker/notify.py) in a throwaway container of the
# deployed image: the same account and recipient as the desk's other alerts.
# A night the script never runs at all (Colossus off, cron stopped) sends nothing.
#
# Restore a dump with:
#   pg_restore --clean --if-exists --no-owner -d <database-url> <file>.dump
set -uo pipefail
umask 077   # the dumps hold the whole track record: heinrich's eyes only

ENV_FILE="${EDINBURGH_ENV_FILE:-$HOME/edinburgh/.env}"
LOCAL_DIR="${EDINBURGH_BACKUP_DIR:-$HOME/edinburgh/backups}"
NAS_DIR="${EDINBURGH_BACKUP_NAS_DIR:-/mnt/truenas/edinburgh}"
KEEP_LOCAL_DAYS=14
KEEP_NAS_DAYS=365
IMAGE="${EDINBURGH_IMAGE:-mobyius/edinburgh-kilty-machaggis:latest}"

lines=""
log() {
    local line
    line="$(date '+%Y-%m-%d %H:%M:%S') $*"
    echo "$line"
    lines+="$line"$'\n'
}

status=0
fail() { log "ERROR: $*"; [[ $status -eq 0 || $status -eq 3 ]] && status=1; }

# On the way out, whatever the way out: a failed night is emailed.
alert() {
    [[ $status -eq 0 ]] && return
    if timeout 120 docker run --rm --network host --env-file "$ENV_FILE" \
        -e BACKUP_ALERT_BODY="$lines" --entrypoint python "$IMAGE" -c '
import os, sys
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.worker.notify import send_email
sent = send_email("Colossus: the nightly database backup failed", os.environ["BACKUP_ALERT_BODY"], DEFAULT_CONFIG)
sys.exit(0 if sent else 1)'; then
        log "failure emailed"
    else
        log "ERROR: the failure could not be emailed"
    fi
}
trap alert EXIT

mkdir -p "$LOCAL_DIR" || { status=1; log "ERROR: cannot create $LOCAL_DIR"; exit 1; }
stamp=$(date +%Y-%m-%d-%H%M)

# Only ever write to the real share: with the NAS unmounted the folder is an
# empty directory on Colossus's own disk, and a copy there protects nothing.
nas_up=1
if ! mountpoint -q "$NAS_DIR"; then
    nas_up=0
    status=3
    log "ERROR: $NAS_DIR is not mounted; tonight's dumps are on Colossus only"
fi

# backup <name> <libpq connection string or URL>
backup() {
    local name=$1 conn=$2
    local file="$name-$stamp.dump"
    local tmp="$LOCAL_DIR/.$file.partial"

    # Custom format: compressed, and pg_restore can pull out a single table.
    # A dump that cannot be read back is not a backup: pg_restore walks the
    # whole archive before the file takes its final name.
    if ! pg_dump --dbname="$conn" --format=custom --file="$tmp" \
        || ! pg_restore --file=/dev/null "$tmp"; then
        rm -f "$tmp"
        fail "$name: dump failed"
        return
    fi
    mv "$tmp" "$LOCAL_DIR/$file"
    log "dumped $file ($(du -h "$LOCAL_DIR/$file" | cut -f1))"
    # Old dumps go only after a new one has landed.
    find "$LOCAL_DIR" -maxdepth 1 -name "$name-*.dump" -mtime +"$KEEP_LOCAL_DAYS" -delete

    [[ $nas_up -eq 1 ]] || return
    if ! cp "$LOCAL_DIR/$file" "$NAS_DIR/.$file.partial" \
        || ! cmp "$LOCAL_DIR/$file" "$NAS_DIR/.$file.partial" \
        || ! mv "$NAS_DIR/.$file.partial" "$NAS_DIR/$file"; then
        rm -f "$NAS_DIR/.$file.partial"
        fail "$name: copy to $NAS_DIR failed; $file is on Colossus only"
        return
    fi
    find "$NAS_DIR" -maxdepth 1 -name "$name-*.dump" -mtime +"$KEEP_NAS_DAYS" -delete
    log "copied $file to $NAS_DIR"
}

url=$(grep -E '^TRADINGAGENTS_FEEDBACK_DB_URL=' "$ENV_FILE" | tail -n 1 | cut -d= -f2-)
if [[ $url == postgresql* ]]; then
    # The app's URL names SQLAlchemy's driver; libpq wants the plain scheme.
    backup edinburgh "${url/+psycopg/}"
else
    fail "edinburgh: no Postgres TRADINGAGENTS_FEEDBACK_DB_URL in $ENV_FILE"
fi

backup trading "dbname=trading"

exit $status
