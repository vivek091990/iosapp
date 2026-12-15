#!/usr/bin/env bash
# Put a hairline backup (made by backup-workspace.sh) back on a Mac, in the same folders.
#
#   bash setup/restore-workspace.sh /Volumes/USB/hairline-backup
#
# Never overwrites a file that already exists on this Mac, so it is safe to run twice.
# Clones the repo from the backup if it isn't there yet (GitHub stays the remote). Needs git:
# on a brand-new Mac, typing `git` once offers to install Apple's command-line tools.
set -euo pipefail

BACKUP="${1:-}"
[[ -n "$BACKUP" && -d "$BACKUP/data" ]] || { sed -n '2,7p' "$0"; echo "Expected a hairline-backup folder containing data/." >&2; exit 2; }
BACKUP="$(cd "$BACKUP" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=workspace.sh
source "$HERE/workspace.sh"

echo "Restoring from $BACKUP into $DOCS"
mkdir -p "$DOCS"
for src in "$BACKUP"/data/*/; do
  d="$(basename "$src")"
  rsync -a --ignore-existing "$src" "$DOCS/$d/"
  printf '  %-22s restored\n' "$d"
done

if [[ -f "$BACKUP/git/iosapp.bundle" ]]; then
  patch="$BACKUP/git/local-changes.patch"
  if [[ -d "$REPO_DIR/.git" ]]; then
    echo "  repo already at $REPO_DIR, left as is"
    [[ -s "$patch" ]] && echo "  uncommitted changes from the old Mac (e.g. Config.swift) are in $patch"
  else
    git clone -q "$BACKUP/git/iosapp.bundle" "$REPO_DIR"
    # Keep every branch from the old Mac as a local branch, then point origin back at GitHub.
    git -C "$REPO_DIR" for-each-ref --format='%(refname:strip=3)' refs/remotes/origin | while read -r b; do
      [[ "$b" == HEAD ]] || git -C "$REPO_DIR" show-ref -q --verify "refs/heads/$b" || git -C "$REPO_DIR" branch -q "$b" "origin/$b"
    done
    git -C "$REPO_DIR" remote set-url origin "$REPO_URL"
    git -C "$REPO_DIR" fetch -q origin 2>/dev/null || echo "  (offline: run 'git fetch' later)"
    echo "  repo cloned from the backup with all its branches; origin set to GitHub"
    if [[ -s "$patch" ]]; then
      if git -C "$REPO_DIR" apply --check "$patch" 2>/dev/null; then
        git -C "$REPO_DIR" apply "$patch" && echo "  re-applied uncommitted changes (e.g. Config.swift)"
      else
        echo "  uncommitted changes did not apply cleanly; they are in $patch"
      fi
    fi
  fi
  if ls "$BACKUP"/git/stash-*.patch >/dev/null 2>&1; then
    echo "  old stashes kept as patches in $BACKUP/git/ (apply with: git apply <file>)"
  fi
fi

if [[ -d "$BACKUP/keys" ]]; then
  mkdir -p "$KEYS_DIR" && chmod 700 "$KEYS_DIR"
  for f in "$BACKUP"/keys/*; do
    [[ -e "$KEYS_DIR/$(basename "$f")" ]] || cp -p "$f" "$KEYS_DIR/"
  done
  chmod 600 "$KEYS_DIR"/*
  echo "  keys restored to $KEYS_DIR"
fi
echo "Done. Next: bash \"$REPO_DIR/setup/new-mac.sh\" to install tools and the Python environment."
