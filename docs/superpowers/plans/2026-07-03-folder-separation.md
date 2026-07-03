# Folder Separation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the restored Python rebuild to `legacy_rebuild/`, create a clean `modern_rebuild/` workspace, and update public documentation so GitHub readers understand the portfolio structure.

**Architecture:** The current `rebuild/` package becomes the preserved legacy baseline. `modern_rebuild/` starts as an empty but documented workspace for the profiled segment-first detector. Legacy docs move under `docs/legacy/`, modernization docs under `docs/modern/`, and portfolio-facing narrative under `docs/portfolio/`.

**Tech Stack:** Git, Python package directory structure, Markdown documentation, pytest/ruff verification from the renamed legacy package.

---

### Task 1: Preserve The Existing Rebuild As Legacy

**Files:**
- Move: `rebuild/` -> `legacy_rebuild/`
- Modify: `.gitignore`

- [ ] **Step 1: Remove local generated environment/cache before moving**

Run:

```bash
rm -rf rebuild/.venv rebuild/.pytest_cache rebuild/.ruff_cache rebuild/tests/__pycache__ .DS_Store rebuild/.DS_Store
```

Expected: command exits 0.

- [ ] **Step 2: Rename the tracked package folder**

Run:

```bash
git mv rebuild legacy_rebuild
```

Expected: `git status --short` shows `R  rebuild/... -> legacy_rebuild/...` entries.

- [ ] **Step 3: Update root ignore rules**

Modify `.gitignore` so ignored local environment paths use `legacy_rebuild/.venv/` and `modern_rebuild/.venv/`.

- [ ] **Step 4: Verify no tracked `.venv` or cache files**

Run:

```bash
git status --short | rg '\.venv|\.pytest_cache|\.ruff_cache|__pycache__' && exit 1 || true
```

Expected: command exits 0 with no matching tracked cache/environment files.

### Task 2: Create The Modern Workspace

**Files:**
- Create: `modern_rebuild/README.md`
- Create: `modern_rebuild/src/.gitkeep`
- Create: `modern_rebuild/tests/.gitkeep`
- Create: `modern_rebuild/data/profiles/.gitkeep`
- Create: `modern_rebuild/outputs/.gitkeep`

- [ ] **Step 1: Create workspace directories**

Run:

```bash
mkdir -p modern_rebuild/src modern_rebuild/tests modern_rebuild/data/profiles modern_rebuild/outputs
```

Expected: directories exist.

- [ ] **Step 2: Add modern workspace README**

Create `modern_rebuild/README.md` with the Phase 1 purpose: profiled ROI, `HoughLinesP` segments, golden-frame ranking, regression validation, and no mutation of `legacy_rebuild/`.

- [ ] **Step 3: Add `.gitkeep` files**

Run:

```bash
touch modern_rebuild/src/.gitkeep modern_rebuild/tests/.gitkeep modern_rebuild/data/profiles/.gitkeep modern_rebuild/outputs/.gitkeep
```

Expected: git can track the empty workspace directories.

### Task 3: Reorganize Documentation

**Files:**
- Move: `docs/2026-07-02_python_rebuild_plan.md` -> `docs/legacy/2026-07-02_python_rebuild_plan.md`
- Move: `docs/algorithm_notes.md` -> `docs/legacy/algorithm_notes.md`
- Move: `docs/evaluation_protocol.md` -> `docs/legacy/evaluation_protocol.md`
- Move: `docs/portfolio_writeup.md` -> `docs/portfolio/legacy_rebuild_writeup.md`
- Create: `docs/modern/README.md`

- [ ] **Step 1: Create documentation directories**

Run:

```bash
mkdir -p docs/legacy docs/modern docs/portfolio
```

Expected: directories exist.

- [ ] **Step 2: Move legacy and portfolio docs**

Run:

```bash
git mv docs/2026-07-02_python_rebuild_plan.md docs/legacy/2026-07-02_python_rebuild_plan.md
git mv docs/algorithm_notes.md docs/legacy/algorithm_notes.md
git mv docs/evaluation_protocol.md docs/legacy/evaluation_protocol.md
git mv docs/portfolio_writeup.md docs/portfolio/legacy_rebuild_writeup.md
```

Expected: git tracks these as renames.

- [ ] **Step 3: Add modern docs README**

Create `docs/modern/README.md` summarizing the planned modern Phase 1 track and pointing to `docs/superpowers/specs/2026-07-03-modern-classical-cv-design.md`.

### Task 4: Update Public Documentation And Verify

**Files:**
- Modify: `README.md`
- Modify: `legacy_rebuild/README.md`

- [ ] **Step 1: Update root README paths**

Replace `rebuild/` references with `legacy_rebuild/`, add `modern_rebuild/`, and point docs links at `docs/legacy/`, `docs/modern/`, and `docs/portfolio/`.

- [ ] **Step 2: Update legacy package README**

Modify `legacy_rebuild/README.md` so setup commands use:

```bash
cd legacy_rebuild
python3.13 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
```

- [ ] **Step 3: Recreate legacy verification environment**

Run:

```bash
cd legacy_rebuild
python3.13 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

Expected: installation exits 0.

- [ ] **Step 4: Run verification from renamed legacy package**

Run:

```bash
cd legacy_rebuild
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

Expected:

```text
18 passed
All checks passed!
```

- [ ] **Step 5: Commit folder separation**

Run:

```bash
git add -A
git commit -m "chore: separate legacy and modern rebuild folders"
```

Expected: commit succeeds and `git status --short --branch` is clean.

