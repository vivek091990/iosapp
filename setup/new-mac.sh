#!/usr/bin/env bash
# Set up a Mac for HairStyle work: tools, the repo, the Python environment and keys.
#
#   bash setup/new-mac.sh                 # tools, repo, backend venv, keys, tests
#   bash setup/new-mac.sh --local-model   # also install mflux for the local klein model
#
# Safe to run again: every step checks first and skips what is already done.
# Keys are typed at a hidden prompt and stored only in ~/.config/hairline (mode 600).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source-path=SCRIPTDIR source=workspace.sh
source "$HERE/workspace.sh"

LOCAL_MODEL=0
for arg in "$@"; do
  case "$arg" in
    --local-model) LOCAL_MODEL=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n== %s\n' "$*"; }
ok() { printf '   ok: %s\n' "$*"; }
todo=()

step "Mac and Homebrew"
[[ "$(uname -s)" == "Darwin" ]] || { echo "This script is for macOS." >&2; exit 1; }
if ! command -v brew >/dev/null 2>&1; then
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [[ -x "$b" ]]; then eval "$("$b" shellenv)"; fi
  done
fi
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is not installed. Install it from https://brew.sh, open a new terminal, then run this again."
  exit 1
fi
ok "Homebrew $(brew --version 2>/dev/null | awk 'NR==1{print $2}')"

step "Command-line tools"
xcode-select -p >/dev/null 2>&1 || { echo "Installing Apple's command-line tools (a dialog opens); run this script again when it finishes."; xcode-select --install || true; exit 1; }
for pkg in git python@3.12 uv gh; do
  if brew list --versions "$pkg" >/dev/null 2>&1; then ok "$pkg"; else brew install "$pkg"; fi
done

step "Repository at $REPO_DIR"
if [[ -d "$REPO_DIR/.git" ]]; then
  ok "already cloned ($(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD))"
else
  gh auth status >/dev/null 2>&1 || gh auth login --hostname github.com --git-protocol https --web
  gh auth setup-git
  mkdir -p "$DOCS"
  git clone "$REPO_URL" "$REPO_DIR"
fi

step "Backend Python environment (backend/.venv)"
cd "$REPO_DIR/backend"
[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -q -r requirements-dev.txt -r requirements-training.txt
ok "$(.venv/bin/python --version)"

step "Keys in $KEYS_DIR"
mkdir -p "$KEYS_DIR" && chmod 700 "$KEYS_DIR"
ask_key() {  # file, label, env name
  local file="$KEYS_DIR/$1" value
  if [[ -s "$file" ]]; then ok "$2 present"; return; fi
  read -rsp "   Paste your $2 (Enter to skip): " value; echo
  if [[ -n "$value" ]]; then
    (umask 077; printf '%s\n' "$value" > "$file"); ok "$2 saved"
  else
    todo+=("Add your $2 later: run this script again, or put it in $file")
  fi
}
ask_key fal_key "fal.ai key (FAL_KEY)"
ask_key gemini_key "Gemini API key (GEMINI_API_KEY)"
# One file the server and scripts can source: it reads the key files at run time.
cat > "$KEYS_DIR/env.sh" <<'ENV'
# Source this before running the backend: source ~/.config/hairline/env.sh
d="$HOME/.config/hairline"
[ -s "$d/fal_key" ] && export FAL_KEY="$(cat "$d/fal_key")"
[ -s "$d/gemini_key" ] && export GEMINI_API_KEY="$(cat "$d/gemini_key")"
unset d
ENV
chmod 600 "$KEYS_DIR"/*

if [[ $LOCAL_MODEL == 1 ]]; then
  step "Local klein model (mflux)"
  if command -v mflux-generate-flux2-edit >/dev/null 2>&1; then ok "mflux installed"; else uv tool install --python 3.12 mflux; fi
  todo+=("The first local klein run downloads the 4-bit model (several GB); keep to one model job at a time on a 16 GB Mac")
fi

step "Tests"
if .venv/bin/python -m pytest -q 2>&1 | tail -3; then ok "tests ran"; fi

step "Done"
cat <<NEXT
Start the server:   cd "$REPO_DIR/backend" && source ~/.config/hairline/env.sh && .venv/bin/uvicorn main:app --reload --port 8000
Restore your data:  bash "$REPO_DIR/setup/restore-workspace.sh" /path/to/backup
Still to do by hand:
  - Install Xcode from the App Store, open ios/HairStyle/HairStyle.xcodeproj, and pick your team under Signing.
  - Claude desktop app: Settings > Claude Code > Remote Control, switch it on and add the folder $DOCS.
NEXT
for t in ${todo[@]+"${todo[@]}"}; do echo "  - $t"; done  # bash 3.2-safe on an empty list
