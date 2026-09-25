# Development, CI, and releasing

## Build from source

```bash
git clone https://github.com/ALJainProjects/TurboLoader.git && cd TurboLoader
python -m venv .venv && . .venv/bin/activate
pip install pybind11 setuptools_scm numpy pytest pytest-timeout black==25.11.0 flake8
pip install -e .                                   # or: python setup.py build_ext --inplace
```

`setup.py` is the build (CMake is used only for the C++ GoogleTest suite). Requirements: C++20 compiler, libjpeg-turbo, lz4, libcurl. macOS arm64 compiles Metal automatically (`.mm` files get `-fobjc-arc`; `TURBOLOADER_OBJC_ARC=0` exists solely for the leak regression test). CUDA flags: see [[Installation]]. Verify the build with `turboloader.features()`.

Gotchas learned the hard way:
- `pip wheel` can produce a **stale `.so`** even after `rm -rf build` and `--no-cache-dir`; the reliable path is `python setup.py build_ext --inplace` (verify `features()`), then `bdist_wheel` from the same objects, then a fresh-venv install check *before* attaching anything.
- Piping a build through `| grep -m1` kills it with SIGPIPE.
- Editable installs put the extension next to the package; a stale `_turboloader*.so` elsewhere on `sys.path` shadows it.
- On macOS, `-Wl,-headerpad_max_install_names` is required or delocate's wheel repair fails once the video frameworks are linked.

## Tests

```bash
python -m pytest tests/ -q                                  # Python suite (~450 tests, ~15 s); CUDA/Metal tests skip where unavailable
mkdir build && cd build && cmake .. && make -j && ctest     # C++ GoogleTest suite
```

Conventions: tests pin *behavior*, and regression tests for fixed bugs are written to fail on the old code. Correctness anchors are numpy references (TBL-RAW serve is asserted `array_equal` to the TAR path; kernels have explicit tolerances). GPU-dependent tests are gated with `skipif`; where the GPU path has Python logic worth testing without hardware, it is stubbed (`tests/test_cuda_resident_setup.py`). Flaky-test policy: a racy test is a bug — e.g. asserting cross-worker sample order on a 4-worker queue was fixed by using one worker, not by retrying.

## Lint

CI runs exactly: `black --check --diff turboloader/ tests/` (pinned `black==25.11.0` — unpinned black drifts between versions) and `flake8 turboloader/ tests/ examples/ benchmarks/ --select=E9,F63,F7,F82` (syntax errors and undefined names — the gate that would have caught a shipped syntax error in `examples/quickstart_demo.py`; `examples/` and `benchmarks/` were added in v2.37). `ruff` with broader selects is useful locally but not enforced; note it can't see the re-exports in `turboloader/__init__.py`'s indented `__all__.extend` and reports them as unused — they aren't.

## CI workflows

| Workflow | Trigger | What it does |
|---|---|---|
| `test.yml` | push / PR | Python 3.10–3.14 matrix, C++ tests, black + flake8, codecov. `concurrency: cancel-in-progress` (rapid pushes used to starve the runner queue and look like 45-minute hangs), `timeout-minutes`, `pytest --timeout=300`. |
| `build-wheels.yml` | tag `v*`, or `workflow_dispatch` | cibuildwheel for Linux x86_64/aarch64 + macOS arm64, cp310–cp314, sdist; smoke-tests every wheel; the **publish job runs only on tag pushes** (PyPI Trusted Publishing / OIDC, environment `pypi`). A `workflow_dispatch` run is therefore a safe dry run of the build — used before every actions bump. macOS legs are `continue-on-error`. |
| `cuda-tests.yml` | `workflow_dispatch` **only** | Self-hosted RTX 3090 (WSL2) runner: builds in place with the CUDA env declared in the workflow (the runner shell is non-interactive — without it, setup.py silently built CPU-only), `fetch-depth: 0` for a truthful version, asserts `cuda_available()` + `gpu_transforms` + video kernels, runs the CUDA suites. Dispatch-only because a self-hosted runner must never execute fork-PR code. `gh workflow run cuda-tests.yml --ref <branch>` (the workflow file must exist on `main`). |

Actions are on current majors (checkout v7, setup-python v7, upload-artifact v7, download-artifact v8, cibuildwheel v4.2.1, codecov v5).

## Releasing

Versions come from git tags via `setuptools_scm` — never edit a version by hand.

1. Land the work through PRs (squash-merge; CI green).
2. Stamp the CHANGELOG: `## [Unreleased]` → `## [X.Y.Z] - date` in a small release PR.
3. `git tag -a vX.Y.Z main && git push origin vX.Y.Z` → `build-wheels.yml` builds and publishes to PyPI.
4. Verify: 16 files on PyPI (`https://pypi.org/pypi/turboloader/X.Y.Z/json`; the JSON API leads pip's simple index by ~2 minutes), `pip index versions turboloader`, then a fresh-venv install exercising real data on macOS and Linux.
5. CUDA-13 wheels (GitHub Release assets): on the 3090 box, `git checkout vX.Y.Z`, `SETUPTOOLS_SCM_PRETEND_VERSION=X.Y.Z+cu13` with the CUDA env, `build_ext --inplace` → verify → `bdist_wheel`, per interpreter (cp310 = the box venv; cp312 = a `uv`-managed CPython; each needs `nvidia-nvimgcodec-cu12` installed for the header), fresh-venv verify, then `gh release create vX.Y.Z ... *.whl`.
6. Write the release notes with the honest numbers, including anything deferred.

Trusted Publishing is configured once on PyPI (owner `ALJainProjects`, repo `TurboLoader`, workflow `build-wheels.yml`, environment `pypi`); no token lives in the repo.

## Contributing

Fork → branch → PR. Add tests for behavior (fail-on-old-code for bug fixes), keep benchmarks honest (real data, real consumption, strong baselines, publish corrections), update `CHANGELOG.md` under `[Unreleased]` (Keep a Changelog), run black/flake8 as CI does. Python: PEP 8, 100 columns, docstrings that state contracts (lifetime rules especially). C++: 100 columns, no new dependencies without discussion. MIT license.
