# shellcheck shell=bash disable=SC2034
# Shared paths for the setup, backup and restore scripts. Sourced, not run.
# The same layout on every Mac keeps scripts, notes and project memory valid.
DOCS="${HAIRLINE_DOCS:-$HOME/Documents}"
REPO_DIR="$DOCS/iosapp"
REPO_URL="https://github.com/vivek091990/iosapp.git"
KEYS_DIR="$HOME/.config/hairline"

# Folders outside git that the hairline work depends on, relative to $DOCS.
DATA_DIRS=(
  hairline-photos        # test selfies
  hairline-training      # training sources: synthetic/, friends*/, group-*/, real/, test_before/, consent.txt
  hairline-test-local    # LoRA files (lora_flux3klein/), eval sheets, datasets, training packs
  reports                # research reports
  research_notes         # notes behind the reports
)

# Never copied: photos we decided not to train on (stock downloads), and rebuildable caches.
EXCLUDES=(
  "hairline-training/portraits/"
  "hairline-training/mine/"
  "hairline-training/mine2/"
  ".venv/"
  "__pycache__/"
  ".DS_Store"
)
