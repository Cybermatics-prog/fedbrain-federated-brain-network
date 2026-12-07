# SPDX-License-Identifier: MIT
# Archival, DOI and fresh-install readiness

This page records how the v1.0.0 snapshot is archived and how a reviewer verifies it from a
clean machine. It is the checklist referenced by the release notes.

## What the archive contains

Only git-tracked files are archived. That is: `fedbrain/`, `web/`, `configs/`, `scripts/`,
`tests/`, `docs/` (including `docs/images/`), the two recorded run records under `runs/`,
`Makefile`, `setup.sh`, `setup.ps1`, `start.ps1`, `pyproject.toml`, `requirements.txt`,
`requirements-lock.txt`, `CITATION.cff`, `.zenodo.json`, `codemeta.json`, `REUSE.toml`,
`LICENSE`, `LICENSES/` and this page.

Not archived, and rebuilt locally: the ~2 GB ABIDE-I derivatives (`data/`), the FC/BOLD
cache (`artifacts/`), model checkpoints (`*.pt`) and browser QA screenshots (`web/qa/`).

## Fresh install, from nothing

```bash
git clone https://github.com/Cybermatics-prog/fedbrain-federated-brain-network.git
cd fedbrain-federated-brain-network
python scripts/pipeline.py setup          # creates .venv and installs requirements.txt
python scripts/pipeline.py verify         # compliance, English scan, tests, data checks
```

`setup --exact` installs `requirements-lock.txt` instead, which pins every dependency to the
version used for the published measurements. Expect the first install to download PyTorch
(roughly 2 GB on a CUDA build); a CPU-only wheel is enough for the tests and the interface.

Then, to run the pipeline end to end:

```bash
python scripts/pipeline.py data           # downloads the public ABIDE-I derivatives
python scripts/pipeline.py features       # builds the FC/BOLD cache for the health views
python scripts/pipeline.py demo           # trains the recorded eight-round demo trace
python scripts/pipeline.py serve --port 8765
```

## Checklist used for v1.0.0

| Item | Command or action | Expected |
|---|---|---|
| Clone and install | `python scripts/pipeline.py setup` | `.venv/` created, dependencies installed |
| Test suite | `python scripts/pipeline.py test` | 91 tests pass |
| Verification bundle | `python scripts/pipeline.py verify` | compliance and English checks pass; tests pass; the browser check runs when data and playwright are present |
| Public data | `python scripts/pipeline.py data` | 465 subjects, 0 failures, `data/abide/manifest.json` written |
| Health cache | `python scripts/pipeline.py features` | 465 subjects / 241 HC / 224 ASD, 116x116 matrices |
| Demo trace | `python scripts/pipeline.py demo` | `runs/demo-run/` with eight rounds and a recorded trace |
| Interface | `python scripts/pipeline.py serve --port 8765` | interface at http://127.0.0.1:8765, federated data-flow figure populated |

## Archival steps

1. Tag the release: `git tag -a v1.0.0 -m "v1.0.0" && git push origin v1.0.0`.
2. Publish a GitHub release for `v1.0.0`; GitHub stores an immutable source tarball.
3. Zenodo, one of two ways. Either enable the repository in the Zenodo GitHub integration and
   (re)publish the `v1.0.0` release, or deposit through the API with a personal token:

   ```bash
   ZENODO_TOKEN=<token with deposit:write> python scripts/zenodo_deposit.py --tag v1.0.0
   ```

   The script reads `.zenodo.json`, uploads `git archive` of the tag and publishes the
   deposition, printing the DOI. The v1.0.0 deposit is 10.5281/zenodo.24920152 (https://zenodo.org/records/24920152); the DOI is
   recorded in `CITATION.cff` (field `doi`) and in the README archiving section.
4. Software Heritage: submit the repository URL through *Save code now*, or run

   ```bash
   curl -X POST "https://archive.softwareheritage.org/api/1/origin/save/git/url/https://github.com/Cybermatics-prog/fedbrain-federated-brain-network/"
   ```

   and record the returned `save_request_status_url`. The v1.0.0 request was accepted on
   2026-12-07 and archived as `swh:1:snp:2d2c15a991607b5aba9f47ee9cfba9c70aeda2df` (visit status `full`).
5. Keep `fedbrain-osf-readiness.patch` in the repository root: it is the self-contained diff
   that made this snapshot archival-ready, for reviewers who want to see the exact change.

## Metadata files

| File | Consumer | Purpose |
|---|---|---|
| `CITATION.cff` | GitHub, Zenodo, reference managers | citation metadata |
| `.zenodo.json` | Zenodo | deposit title, creators, license, keywords |
| `codemeta.json` | Software Heritage, CodeMeta tools | software metadata |
| `requirements-lock.txt` | `pipeline.py setup --exact` | exact dependency versions |
| `REUSE.toml` + SPDX headers | license audits | per-file license identifiers |
