# Moving to a new Mac

Everything the hairline work needs is either on GitHub (code) or in a few folders on the Mac
(photos, training data, trained models, keys). These scripts move the second part and set up
the tools, so a new Mac works the same as the old one, with the same folder layout.

| What | Where | Moved by |
| --- | --- | --- |
| Code, all branches | GitHub `vivek091990/iosapp` (+ a git bundle in the backup) | `git clone` / backup |
| Uncommitted changes (e.g. `Config.swift`), stashes | old Mac only | backup (`git/` folder) |
| Test selfies | `~/Documents/hairline-photos` | backup |
| Training photos, consent record, made-up faces | `~/Documents/hairline-training` (not `portraits/`, `mine/`, `mine2/`) | backup |
| Trained LoRA files (v1 to v3), eval sheets, datasets | `~/Documents/hairline-test-local` | backup |
| Research reports and notes | `~/Documents/reports`, `~/Documents/research_notes` | backup |
| API keys | `~/.config/hairline/` (`fal_key`, `gemini_key`) | new keys, or backup `--with-keys` |
| Python env, mflux, Hugging Face model cache | rebuilt | `new-mac.sh` |

The backup is about 4 GB; any USB drive or a cloud-drive folder works.

## On the old Mac, before you hand it back

```bash
cd ~/Documents/iosapp && git pull
bash setup/backup-workspace.sh /Volumes/YourDrive --dry-run   # see what will be copied
bash setup/backup-workspace.sh /Volumes/YourDrive             # copy it
```

It writes `/Volumes/YourDrive/hairline-backup/` and checks every folder copied completely
(`MANIFEST.txt`). Add `--with-keys` to include the API keys; then keep that drive private.
Making new keys on the new Mac is safer, and the fal key should be replaced anyway.

## On the new Mac

**Easiest:** use Apple's Migration Assistant during setup. It moves all of the above, keys
and Homebrew included. Then run `bash ~/Documents/iosapp/setup/new-mac.sh` once to check
that everything works.

**From the backup instead:**

```bash
bash /Volumes/YourDrive/hairline-backup/restore-workspace.sh /Volumes/YourDrive/hairline-backup
bash ~/Documents/iosapp/setup/new-mac.sh                 # add --local-model for the local klein model
```

`restore-workspace.sh` puts the folders back in the same places, clones the repo from the
backup with all its branches (GitHub stays the remote) and re-applies uncommitted changes. It
never overwrites a file that is already there. `new-mac.sh` installs Homebrew packages
(`git`, `python@3.12`, `uv`, `gh`), builds `backend/.venv`, asks for the API keys at a hidden
prompt, and runs the tests. Both are safe to run again.

## By hand, once

1. **Xcode:** install it from the App Store, open `ios/HairStyle/HairStyle.xcodeproj`, and
   choose your team under Signing & Capabilities.
2. **Claude:** in the Claude desktop app, open Settings > Claude Code > Remote Control,
   switch it on and add the `~/Documents` folder, so Claude can work on the new Mac as before.
3. **Old Mac:** once the new one works, sign out of iCloud and erase it.
