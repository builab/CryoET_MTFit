# CLAUDE.md

Operating notes for Claude Code in this repo. Read this before making changes —
it captures gotchas that otherwise get rediscovered the hard way every session.

## What this project is

`CryoET_MTFit` builds a ChimeraX plugin (`ChimeraX-MTFit`) for fitting and
refining microtubule/cilia particle picks in cryo-ET tomograms. Core pipeline:
**Fit → Clean → Connect → Predict/Twist**.

- Fit: initial curve fitting and clustering into tubes (assigns `rlnHelicalTubeID`)
- Clean: removes overlapping/duplicate tube fragments
- Connect: joins broken tube segments via trajectory extrapolation
- Predict: Tilt/Psi from the fitted line, direction and Rot from the original
  picks — the right choice for **cilia**
- Twist: assigns a synthetic per-particle Rot ramp — the right choice for **MT**
  (microtubules are near-rotationally-symmetric, so Predict's per-particle Rot
  is unreliable for them; see "Angle conventions" below)

Code layout:
- `ChimeraX-MTFit/src/tool.py` — the GUI (ToolInstance, Qt panel)
- `ChimeraX-MTFit/src/mt_fit.py` — CLI entry point, one subcommand per step
- `ChimeraX-MTFit/src/utils/` — core logic (`fit.py`, `clean.py`, `connect.py`,
  `predict.py`, `sort.py`, `setops.py` (Compare), `io.py`, and `plot.py` for the `*_angles.png` diagnostic
  that Batch saves for each file after Predict)
- `ChimeraX-MTFit/src/__init__.py` — bundle entry point, auto-installs deps

## Data model & flow

A `.star` file is a table of particles, one row per picked point along a
filament. The columns that matter:

- `rlnCoordinateX/Y/Z` — 3D position in the tomogram (pixels)
- `rlnAngleRot/Tilt/Psi` — RELION ZYZ Euler angles describing 3D orientation
- `rlnHelicalTubeID` — which tube/filament a particle belongs to
- `rlnTomoName`, `rlnImagePixelSize` — bookkeeping
- `rlnLCCmax` (raw picks only) — template-matching confidence score

How a file actually transforms as it moves through the pipeline:

1. **Raw picks** (from external template-matching software): scattered
   points with real — if sometimes noisy — 3D orientation from genuine
   cross-correlation search. No `rlnHelicalTubeID` yet.
2. **Fit**: clusters nearby points into tubes, fits a polynomial curve
   through each, and resamples at a fixed step size. This is where
   `rlnHelicalTubeID` first appears — and where fresh `rlnAngleTilt`/`Psi`
   get fabricated from pure coordinate-tangent geometry for every resampled
   point (`rlnAngleRot` set to 0), since resampled points don't correspond
   1:1 to the original raw picks anymore. `rlnLCCmax` and other picking-only
   columns are dropped here.
3. **Clean**: removes duplicate/overlapping tube fragments (compares tubes
   pairwise, deletes the shorter one where they overlap).
4. **Connect**: merges genuinely broken segments of the same tube, re-running
   Fit's own resample on just the merged tube.
5. **Predict**: takes each angle from the source that knows it best. Tilt/Psi
   come from the line through the tube's particles. The raw picks (the
   "template") vote on which way that line points, as single picks are often
   reversed, and give Rot, which is fitted smoothly along the tube. Rot drifts
   by 10-40° along a cilium, so outliers are judged against that trend, never
   against the tube's average. For cilia, this is the final, trusted angle assignment. For MT, only the
   *polarity* signal from this step is trusted — Rot itself is not reliable
   for a near-rotationally-symmetric microtubule (see "Angle conventions").
6. **Twist** (MT only): adds a synthetic per-particle `rlnAngleRot` ramp on
   top of whatever's already there, modeling the real biological twist
   between protofilament dimers. The original picks vote on each tube's
   direction, which sets Tilt/Psi, and the ramp follows that direction, so all
   tubes twist with the same handedness. The direction is a prediction: with a
   13-PF template it is expected to be right for 13-PF microtubules but can be
   wrong for 14-PF ones, even when the picks agree. That is a separate, open
   problem.

7. **Sort** (cilia, optional, run on its own after Predict): groups tubes into cilia and
   numbers the doublets clockwise around each, looking along the direction the particles
   point. Tube IDs then *mean* something: 1-9 is cilium 1, 11-19 is cilium 2, and 101
   onwards are stray tubes. `rlnCiliaGroup` holds the cilium, 0 for strays. So Sort
   comes last: every other step renumbers tubes from most to fewest particles.
   Numbering comes from the tubes' positions, not from Rot. The picture
   (`*_cross_section.png`) is a true view; don't mirror it, or the numbers stop being
   clockwise. Each sort writes `*_grouping.json`, and Batch reuses one whose `method`
   is `manual`, finding the tubes by position because IDs change once sorted.

8. **Compare** (`compare` CLI, also called `intersect`, `utils/setops.py`): compares the list with a second
   one. Particles within a radius (default 40 Å) in the same tomogram count as the
   same. Intersect and Difference keep A's particles with / without one of B's close
   by; Union adds B's particles that have none of A's close by, with A's columns only
   and B's tubes numbered after A's (no renumbering by size). Tomograms are matched by
   name without endings like `_14.00Apx`, since raw picks use `rlnMicrographName`
   with the pixel size and MTFit writes `rlnTomoName` without it. A tomogram missing
   from B is left unchanged and reported, never dropped.

The GUI's Manual Tube Join and the `join` CLI subcommand operate directly on
this same model: merging two `rlnHelicalTubeID` groups and re-running Fit's
resample on just the merged tube, leaving every other tube's rows untouched.

## Build & install workflow

After **any** change to `ChimeraX-MTFit/src/`, it must be rebuilt and
reinstalled into ChimeraX before it takes effect:

```bash
cd ChimeraX-MTFit
rm -rf build
/Applications/ChimeraX-*.app/Contents/MacOS/ChimeraX --nogui --exit --cmd "devel build . ; exit"
/Applications/ChimeraX-*.app/Contents/MacOS/ChimeraX --nogui --exit --cmd "devel install . ; exit"
```

Gotchas:
- **Always `rm -rf build` first.** A `git checkout` (or anything else that
  rewrites files without changing their content) can bump `build/lib`'s
  mtimes newer than `src/`, which makes `devel build`'s mtime-based check
  silently skip recompiling changed files. Deleting `build/` forces a full,
  correct rebuild every time.
- **Don't chain `devel build ; devel install` in one `--cmd` string.** They
  race on the same `build/bdist` directory and the second step can fail
  intermittently. Run them as two separate ChimeraX invocations.
- **ChimeraX must be restarted** after reinstalling. A running session keeps
  the old bundle code loaded in memory — rebuilding on disk does nothing for
  a session that's already open.
- Verify sync before testing: `diff -q src/tool.py build/lib/chimerax/mtfit/tool.py`
  (repeat for any other changed files) should print nothing.

## Environment

- **ChimeraX has its own bundled Python**, entirely separate from Anaconda,
  system Python, or this repo's `.venv`. It lives inside
  `ChimeraX-*.app/Contents/Library/Frameworks/Python.framework/...`, with a
  second site-packages directory at
  `~/Library/Application Support/ChimeraX/<version>/lib/python/site-packages/`
  where the bundle itself and its auto-installed dependencies live. ChimeraX
  also ships its own `scipy`/`matplotlib` for internal use, separate from
  what MTFit installs.
- Dependencies auto-install via `_ensure_dependencies()` in `__init__.py`,
  **one package at a time** (not a combined `pip install` call) — `copick`
  pulls in `cryptography`, which fails to build from source on machines
  without a Rust/OpenSSL toolchain, and used to silently block every other
  package in the same batch from installing too, including `scikit-learn`.
  If dependency-related errors resurface (e.g. `No module named 'sklearn'`),
  check this function first before assuming it's something else.
- This repo's own `.venv` was previously symlinked into Anaconda; it's now
  rebuilt against python.org's Python 3.11, independent of Anaconda.

## One copy of the processing code

`ChimeraX-MTFit/src/` holds the only copy of the processing code. The command-line
tools in `scripts/` use it too:
- `scripts/mt_fit.py` just runs `ChimeraX-MTFit/src/mt_fit.py`.
- The root `utils/` package redirects `utils.fit`, `utils.connect`, etc. to
  `ChimeraX-MTFit/src/utils/`. Only `view.py` really lives in the root folder.

Don't add processing modules back to the root `utils/`. Unlike the ChimeraX
plugin, the command line picks up changes in `src/` without a rebuild.

## Where project context lives

- **`Microtubule Picking.md`** (repo root) — the PI's running weekly log,
  newest entries at top. This is the primary source of truth for what's been
  decided, deferred, or is currently in flux. **It is intentionally not
  committed to git** (local notes only, per the user's explicit request) —
  don't add it to a commit unless asked.
- **`TODO.md`** (repo root, tracked in git) — an older, version-tagged
  changelog/TODO list. Less actively maintained than the weekly log but has
  useful historical context (e.g. known deferred items like microtubule
  polarity detection).
- Claude's own persistent memory (outside this repo) tracks session-to-session
  decisions, fixes, and PI feedback in more detail than either file above —
  check it for recent context before re-deriving something from scratch.

## Git conventions

- Only commit/push when explicitly asked.
- Stage specific files, not `git add -A` — this repo accumulates scratch
  test outputs (`.star` files, screenshots) in `example/` and elsewhere that
  should not be swept into commits.
- Keep `build/` and `dist/` in sync with `src/` in the same commit (they're
  tracked despite being build artifacts, so changes need `git add -f`).
- Write commit messages around the *why*, not a line-by-line diff summary.

## Testing workflow

Claude cannot click through the ChimeraX GUI or view the 3D render directly.
The standard loop for anything GUI/visual:

1. Make the fix, rebuild, reinstall.
2. Tell the user to restart ChimeraX and retest.
3. Ask for the actual output file, not just a description — comparing two
   `.star` files numerically is far more reliable than eyeballing a 3D
   render or trusting a verbal description of "it looks wrong."
4. Use `scripts/compare_rot_smoothness.py before.star after.star --angle
   <column>` for angle-smoothness comparisons (reports per-tube consecutive-
   particle jump, the actual wobble metric, plus a separate raw value-shift
   check — don't conflate the two).

When a bug report doesn't match the code's expected behavior, verify the
*actual installed* bundle matches `src/` before doing anything else — several
bugs this project has hit turned out to be a stale build, not a real code
issue.

## Angle/orientation conventions

Worth getting right if touching `predict.py`, `connect.py`, or `fit.py`:

- **`fit.py`'s `resample()`** computes `rlnAngleTilt`/`rlnAnglePsi` from pure
  coordinate-tangent geometry (which way consecutive fitted points move) —
  a self-invented scheme for fabricating plausible angles on freshly-generated
  points. This is **not** the same convention that genuine template-matching
  output follows.
- **Genuine RELION-convention angles** (e.g. raw template-matching picks):
  verified numerically against ArtiaX's actual `RELIONEulerRotation` code —
  `rlnAngleTilt`/`rlnAnglePsi` together fully determine which way a
  particle's long axis points; **`rlnAngleRot` has zero effect on
  direction** (confirmed by holding Tilt/Psi fixed and varying Rot across
  0/30/90/180 — identical resulting direction vector every time). Rot is
  purely the roll around that axis.
- Don't invert one convention's angles using the other's formula — they are
  not interchangeable, and mixing them produces confident-looking garbage
  (this happened twice while building the polarity-aware Twist feature;
  the tell was a suspiciously lopsided result, like 9-out-of-10 or 0-out-of-10
  tubes needing the same correction, instead of a plausible mixed split).
