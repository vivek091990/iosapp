#!/usr/bin/env bash
# Copy everything the hairline work needs that is NOT on GitHub into one folder, for a
# USB drive or cloud drive, so a new Mac can be restored with restore-workspace.sh.
#
#   bash setup/backup-workspace.sh /Volumes/USB            # photos, training data, LoRAs, reports, git extras
#   bash setup/backup-workspace.sh /Volumes/USB --with-keys  # also the API keys (keep that drive private)
#   bash setup/backup-workspace.sh /Volumes/USB --dry-run    # only show what would be copied, and sizes
#
# Writes DEST/hairline-backup/ (re-running updates it). Never deletes or changes anything on this Mac.
# Skips the folders we decided not to use (see EXCLUDES in workspace.sh) and rebuildable caches.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=workspace.sh
source "$HERE/workspace.sh"

DEST_ROOT="" WITH_KEYS=0 DRY=0
for arg in "$@"; do
  case "$arg" in
    --with-keys) WITH_KEYS=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    -*) echo "Unknown option: $arg" >&2; exit 2 ;;
    *) DEST_ROOT="$arg" ;;
  esac
done
[[ -n "$DEST_ROOT" ]] || { sed -n '2,10p' "$0"; exit 2; }
[[ -d "$DEST_ROOT" ]] || { echo "No such folder: $DEST_ROOT (plug in the drive first?)" >&2; exit 1; }
DEST="$DEST_ROOT/hairline-backup"

rsync_excludes=() prune=()
for e in "${EXCLUDES[@]}"; do
  rsync_excludes+=(--exclude "$e")
  if [[ "$e" == */ ]]; then prune+=(-o -path "*/${e%/}"); else prune+=(-o -name "$e"); fi
done
# Files under a folder, skipping the excluded paths (to check the copy is complete).
count_files() { find "$1" \( -false "${prune[@]}" \) -prune -o -type f -print | wc -l | tr -d ' '; }

echo "Backing up to $DEST"
manifest="$DEST/MANIFEST.txt"
if [[ $DRY == 1 ]]; then echo "(dry run: nothing is copied)"; manifest=/dev/null; else mkdir -p "$DEST/data"; fi
{ echo "Hairline workspace backup, $(date '+%Y-%m-%d %H:%M') from $(scutil --get ComputerName 2>/dev/null || hostname)"; echo; } > "$manifest"

status=0
for d in "${DATA_DIRS[@]}"; do
  src="$DOCS/$d"
  if [[ ! -d "$src" ]]; then printf '  %-22s not on this Mac, skipped\n' "$d"; continue; fi
  n_src=$(count_files "$src")
  size=$(du -sh "$src" 2>/dev/null | cut -f1)
  if [[ $DRY == 1 ]]; then printf '  %-22s %6s files  (%s before skipping excluded folders)\n' "$d" "$n_src" "$size"; continue; fi
  rsync -a "${rsync_excludes[@]}" "$src" "$DEST/data/"
  n_dst=$(count_files "$DEST/data/$d")
  if [[ "$n_dst" -ge "$n_src" ]]; then mark=ok; else mark="INCOMPLETE ($n_dst of $n_src)"; status=1; fi
  printf '  %-22s %6s files  %s\n' "$d" "$n_src" "$mark" | tee -a "$manifest"
done
echo "  skipped on purpose: ${EXCLUDES[*]}" | tee -a "$manifest"

if [[ -d "$REPO_DIR/.git" ]]; then
  echo "  repo extras (local branches, stash, uncommitted changes)"
  if [[ $DRY == 0 ]]; then
    g=(git -C "$REPO_DIR")
    mkdir -p "$DEST/git"
    "${g[@]}" bundle create "$DEST/git/iosapp.bundle" --all 2>/dev/null
    "${g[@]}" status --short --branch > "$DEST/git/status.txt"
    "${g[@]}" diff HEAD > "$DEST/git/local-changes.patch"  # staged + unstaged, e.g. Config.swift
    "${g[@]}" stash list > "$DEST/git/stashes.txt"
    i=0
    while "${g[@]}" rev-parse -q --verify "stash@{$i}" >/dev/null; do
      "${g[@]}" stash show -p "stash@{$i}" > "$DEST/git/stash-$i.patch"
      i=$((i + 1))
    done
    unpushed=$("${g[@]}" log --branches --not --remotes --oneline | wc -l | tr -d ' ')
    { echo; echo "git: bundle of all branches; $unpushed unpushed commits; $i stash(es); local changes in local-changes.patch"; } >> "$manifest"
  fi
fi

if [[ $WITH_KEYS == 1 && -d "$KEYS_DIR" ]]; then
  echo "  keys from $KEYS_DIR"
  if [[ $DRY == 0 ]]; then
    mkdir -p "$DEST/keys" && chmod 700 "$DEST/keys"
    cp -p "$KEYS_DIR"/* "$DEST/keys/" && chmod 600 "$DEST/keys"/*
    echo "keys: included (treat this backup as private)" >> "$manifest"
  fi
elif [[ $WITH_KEYS == 0 ]]; then
  echo "  keys: not included (make new ones on the new Mac, or re-run with --with-keys)"
fi

[[ $DRY == 1 ]] && exit 0
cp "$HERE/restore-workspace.sh" "$HERE/workspace.sh" "$DEST/"  # so the backup can restore itself
echo
du -sh "$DEST" | awk '{print "Backup size: " $1}'
if [[ $status == 0 ]]; then echo "Backup complete. Details in $DEST/MANIFEST.txt"; else echo "Some folders did not copy fully; see above." >&2; fi
exit $status
