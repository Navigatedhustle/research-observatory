# Security and safe updates

This publication copy starts with clean history. Original working files/history stay on the owner's machine. No real account credentials, databases, contact leads, business correspondence, browser sessions, runtime logs, model weights, screenshots or document exports are included. Synthetic generators/fixtures are explicitly retained.

Install Gitleaks from its official release, then run `bash scripts/install-hooks.sh`. Both commit and push hooks fail closed if the scanner is missing. `python3 scripts/security_check.py --history` scans actual staged blobs and all local commit history, and rejects excluded artifact paths. A `.gitignore` alone cannot remove material from history. Automated scans supplement ownership, data and license review; they do not prove the absence of every kind of confidential information.

For an update, inspect the original runtime changes; copy only approved source into this publication repository. Do not sync `.git`, models, environments, live data or hidden authentication folders. Review `git diff`, stage explicit source paths, run appropriate tests, run the security check, commit, and push normally. Never force-push, mirror-push or import original history. Verify destination owner, recorded approved visibility and exact commit before each push. Use `bash scripts/push-reviewed.sh`; the destination guard permits PUBLIC only when explicit owner approval is recorded as true in `.publication.json`. If a credential is ever exposed, rotate/revoke the affected credential before relying on file removal.

See [LICENSE](LICENSE) for the original source terms. Keep separate notices with third party materials.
