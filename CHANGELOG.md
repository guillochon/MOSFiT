# Changelog

All notable changes to MOSFiT are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## How to cut a release

1. Move everything under **Unreleased** into a new `## [X.Y.Z] - YYYY-MM-DD`
   section (use the UTC date of the tag).
2. Leave an empty **Unreleased** section at the top for the next cycle.
3. Set `__version__` in `mosfit/__init__.py` to `X.Y.Z` if it is not already.
4. Tag `vX.Y.Z` and push the tag. The `Publish` workflow builds the sdist and
   wheel and uploads them to PyPI via trusted publishing; check its run before
   announcing the release.
5. Open a version bump on
   [conda-forge/mosfit-feedstock](https://github.com/conda-forge/mosfit-feedstock)
   using `recipe/meta.yaml` as the starting point (see `recipe/README.md`).

## [Unreleased]

Several corrections below change model light curves and likelihoods, so fits
made with earlier versions may not be reproduced exactly
([#283](https://github.com/guillochon/MOSFiT/issues/283)).

### Fixed

- `bns`, `bns_generative`, `bns_magnetar`: the threshold mass for prompt
  collapse (Bauswein et al. 2013) used M/R in Msun/km as the compactness,
  without G/c^2, which put the threshold 0.6-0.9 Msun too high. Prompt collapse
  is also recognized when the threshold is below 1.2 Mtov.
- `bns*`, `nsbh*`: the projected area of the polar caps scaled with the sine of
  the opening angle instead of its square, and was up to 1.4 (45 degrees) or 2
  (30 degrees) times too large.
- `slsn`, `slsnni`, `fallback`: the penalty for a kinetic energy below the
  radiated or neutrino energy was measured from the upper energy limit, and so
  jumped at the threshold. It now grows continuously from zero.
- `bns_magnetar`: the magnetar never collapsed if any epoch, such as an upper
  limit, preceded the merger.
- `nsbh`, `nsbh_generative`: ejecta masses are no longer NaN or negative when
  there is no disk or a very massive one, and `errMdyn` and `errMdisk` are now
  applied. The factor of 1.68 on the dynamical ejecta mass is unchanged.
- Synthetic magnitudes integrate the filter curves at their native resolution.
  Interpolating them onto the 25-point SED grid shifted zero points by up to
  0.034 mag (UVOT UVW2).
- `diffusion`, `diffusion_aspherical`: luminosities were overestimated at times
  beyond about 300 diffusion times (by 1.4% there, and a factor of 3 at 3000).
- `dynesty` without `-R` passed `False` as the evidence threshold, so runs
  always hit `-i` and broke out of `sample_initial` before adding the live
  points; the final reported `logz` now also reflects the last batch.
- Loading weighted walkers via `-w` without replacement ignored the weights
  and took the lowest-weight samples from nested-sampling files.
- UltraNest output wrote light curves from the lowest-weight samples rather
  than resampling by posterior weight, and `UltraNester` leaked mutable
  default `sampler_kwargs`/`run_kwargs` across instances.
- `Ensembler` burn-in redraw failed to reflect proposals exceeding `1.0`,
  computed per-temperature MAD against all temperatures' medians, and omitted
  the temperature `beta` weight when comparing fracking candidates and updating
  `lnprob`.
- X-ray/EUV line-of-sight absorption (`LOSExtinction`): fix swapped
  `np.where` branches in `mm83`, convert optical depth to magnitudes
  (`2.5 / ln(10)`), fix `_min_wavelength` units, and evaluate host
  Lyman-limit masks in the host rest frame. Note: host absorption can now
  change UV fits below `z ~ 1` where a filter's blue edge crosses the
  Lyman limit (`z ~ 0.47` for GALEX FUV; `z ~ 0.75` for Swift
  UVW2/UVM2/UVW1).
- Prior modules: fix `PowerLaw.lnprior_pdf` to match its `prior_icdf` (for
  both linear and log parameters), fix `Arbitrary` to use the user's PDF
  directly with proper log-density and CDF bounds, and allow `mu=0` (and
  `mu=1` with `log=True`) in `Gaussian`. Note: `arbitrary` prior files
  written for the old formula (`Y` as a log10 rate density) will now give
  different results. Also fix the power-law prior sign in `docs/models.rst`
  (`x^{+alpha}`).
- Setting `min_value == max_value` (or omitting bounds) on `Parameter`,
  `PowerLaw`, or `Arbitrary` now keeps the fixed value instead of
  overwriting `_value` with the model default (or `None`) or failing in
  prior initialization.
- `--extra-mjds` subtracted `min(times)` twice, `--extra-dates` and
  `--extra-jds` appended strings causing a `TypeError`, and `--extra-phases`
  without `maxdate` raised a `TypeError` instead of a `ValueError`.
- `LynxSource` shifted phases when negative phases were requested and
  returned sorted rows when input phases were unsorted.
- ANDICAM `R_YALO` in `filterrules.json` mapped to `CTIO/ANDICAM.B_YALO`
  instead of `CTIO/ANDICAM.R_YALO`.
- `blackbody_cutoff` and `blackbody_supressed` took SED normalisation
  indices from the sorted-array position instead of the original array when
  photometry was not time-ordered (`slsn`, `slsnni`, `ia`).
- Bolometric luminosity fits for multi-component models (`kilonova`, `bns`,
  `bns_generative`, `bns_magnetar`, `nsbh`, `nsbh_generative`, `shockni`)
  used only one component instead of summing all emitting components.
- Radio flux densities and X-ray count rates: collect `"supports"` kinds
  before loading data (and convert `alltimes` output frequencies to Hz), fix
  the radio mask and missing `1/(1+z)` factor, guard `Likelihood` against
  zero variance instead of clamping small cgs variances to `1e-30`, and fix
  X-ray count-rate masks, effective-area units, `1/ANG_CGS` factor, and
  wavelength ordering.
- Flux-like observations (count rates, flux densities, luminosities): fix
  inverted upper-limit direction, swapped asymmetric error bars, zero error
  on violated flux-density upper limits, and magnitude-unit variance/default
  errors applied directly as erg/s on bolometric luminosities.
- `--variance-for-each band` failed to interpolate between anchor bands (both
  terms read the first anchor band and the weights were reversed), and radio/
  bolometric rows with negative band indices read from the end of the band
  table instead of using the general variance.
- Output model errors for radio flux densities and X-ray count rates treated
  `model_variances` (already in flux/count-rate units) as magnitudes and
  applied `flux_density_unit('µJy')` a second time. Output `e_luminosity`
  errors also change from raw magnitude values to erg/s through the `Kernel`
  scaling of bolometric variances above.

## [2.1.1] - 2026-10-28

Filter curves can be downloaded from the SVO Filter Profile Service again,
and the curves MOSFiT ships are included in the installed package.

### Fixed

- The SVO Filter Profile Service URL. Downloads used the retired path
  `/svo/theory/fps3/fps.php`, which no longer resolves, so any band that was
  not already cached failed. They now use
  `http://svo2.cab.inta-csic.es/theory/fps/fps.php`. The error text no longer
  says a cached filter will be used when none is on disk.

### Changed

- Palomar/ZTF g, r, and i curves are bundled with the package instead of
  fetched from SVO while the Docker image builds. Hatch lists the filter
  `.area`, `.dat`, and `.xml` files as build artifacts, so a wheel or sdist
  install includes them and does not have to download every band at runtime.

## [2.1.0] - 2026-09-23

A rest-frame SED interface for external light-curve simulators such as
LightCurveLynx, and lighter imports. Existing fits give the same results, but
MOSFiT no longer writes a `modules/` directory into the working directory.

### Added

- `--lynx`, which reports the model as a rest-frame SED rather than as observed
  photometry: flux density in nJy at 10 pc on a wavelength grid of the user's
  choosing (`--lynx-wavelengths MIN MAX N`), with no redshift, time dilation or
  extinction applied. This is the shape external light-curve simulators such as
  [LightCurveLynx](https://lightcurvelynx.readthedocs.io) expect from a source
  model. Redshift, luminosity distance, explosion time and extinction are pinned
  so that the caller owns them. Writes `products/lynx_seds.h5` (a flat
  `(realization, phase, wavelength)` block plus the grids and the unit-cube
  coordinates behind each realization) and `products/lynx_manifest.json`.
- `mosfit.lynx.LynxSource`, the in-process form of the same thing, for wrappers
  that call MOSFiT per sample rather than through the CLI. `compute_sed(times,
  wavelengths, parameters)` returns an `(n_phase, n_wave)` array in nJy.
- `Model.parameter_manifest()`, describing every parameter's prior range, units,
  log flag and position in the walker vector, so an external sampler can map its
  own draws onto MOSFiT's unit cube.
- `Model.minwave()` / `maxwave()` / `minphase()` / `maxphase()`, reporting where
  a model is actually defined so a caller can decide when to extrapolate.
- A `lynx` dependency group in `pyproject.toml` holding only what the
  rest-frame SED path needs, for installs that never fit or plot:
  `uv pip install --no-deps -e . && uv pip install --group lynx`. Drops
  `dynesty`, `numba` and `llvmlite`. A CI job installs exactly that set and
  runs `--lynx` against it, so an eager import of the fitting stack fails
  there rather than in a user's environment.

### Changed

- MOSFiT's submodules are now imported on first access rather than eagerly by
  `mosfit/__init__.py`, and `fitter` imports the samplers at the point it
  chooses one. `import mosfit.lynx` therefore costs neither the plotting nor
  the sampling stack. `mosfit.plotting` and friends still resolve as before.
- The `Viscous` transform's numba kernels moved to a private module imported
  when the transform runs, so `numba` is no longer imported by every MOSFiT
  session. Module package scans now skip `_`-prefixed files.
- `--lynx` defaults to the ensembler when no sampler is given: rest-frame SEDs
  are prior draws, with no likelihood to nest against, and the ensembler is the
  one sampler the lightweight `lynx` group installs. An explicit `-D` wins.
- MOSFiT no longer writes a `modules/` tree into the current working
  directory. Filter curves downloaded from SVO, and the `.dat` tables derived
  from them, are cached under `$MOSFIT_CACHE_DIR/filters` (default
  `~/.mosfit/filters`) instead of `./modules/observables/filters`, and the
  launch-time copy (`--no-copy-at-launch` to disable) now scaffolds only
  `models/` and `jupyter/`. Custom modules and a `filterrules.json` placed
  under `./modules/` by hand are still picked up as before; MOSFiT just no
  longer creates that directory itself.

## [2.0.1] - 2026-09-22

Bug fixes for two paths 2.0.0 left broken. No API or packaging changes.

### Fixed

- Generative runs (`mosfit -m <model>` with no event, i.e. `-i 0`) crashed
  under the default `dynesty` sampler with `AttributeError: 'Nester' object
  has no attribute '_results'`: with no likelihood to nest against,
  `Nester.run()` returned without leaving results behind. The nester now
  draws from the priors as the ensembler does, so generative mode works
  without `-D ensembler`. Those draws are equally weighted and are written
  one realization apiece rather than being resampled against their weights,
  which had been duplicating some and dropping others.
- The `--limiting-magnitude` mock-survey noise model mixed boolean-masked
  and full-length arrays, so it raised `ValueError` as soon as a model
  produced a bolometric luminosity or a radio flux density alongside
  magnitudes. Rows are now masked consistently. A draw at or below zero
  flux becomes an upper limit rather than a `NaN` that silently dropped the
  epoch from the mock light curve.

### Changed

- The PyPI version badge now comes from shields.io. The badge.fury
  endpoint it used had gone stale and was still advertising 1.3 after
  2.0.0 was published.
- Documentation: the built-in model table is a `list-table` rather than a
  hand-aligned grid table, whose column rules had drifted out of
  alignment and stopped parsing; `autosectionlabel_prefix_document` is
  on, so section labels no longer collide with explicit `.. _target:`
  names; and Read the Docs installs graphviz for the inheritance
  diagrams. The docs now build clean, and CI builds them with `-W`.

## [2.0.0] - 2026-09-21

First 2.x release: `uv`/`pyproject.toml` packaging, Python 3.11-3.14, a dynesty
default sampler, and a NumPy 2 / Astropy 7 runtime.

### Added

- `uv` / `pyproject.toml` packaging (hatchling). Python **3.11–3.14**.
- Optional extras: `mpi` (mpi4py), `sedona` (PyTorch, SESN SEDONA only), `docs`.
- `--max-cores N` local process pool for likelihoods (Windows spawn-safe).
- GitHub Actions test workflow (`uv run python mosfit/tests/run_all.py`) with
  line coverage fail-under 70%.
- Catalog fixtures `mosfit/tests/PS1-10jh.json` and `mosfit/tests/LSQ12dlf.json`,
  plus an SLSN likelihood test on LSQ12dlf.
- A simulated event per built-in model under `mosfit/tests/events`, generated by
  `mosfit/tests/make_event_fixtures.py`, and `_test_transient_types.py`, which
  loads and briefly fits every built-in transient type against them.
- `_test_csv_input.py`, covering the ASCII/CSV input path: it converts
  `mosfit/tests/events/sim_default.csv`, checks the conversion reproduces the
  matching JSON fixture, and fits the result.
- This changelog. Conda-forge feedstock notes and a 2.0 recipe template under
  `recipe/`.

### Changed

- **Default sampler is dynesty** (`-D dynesty`). Pass `-D ensembler` for the
  previous ensemble MCMC default. Requires **dynesty >= 3.1**.
- Runtime floor **astrocats >= 0.5.0** from PyPI (NumPy 2.3 / Astropy 7.1).
- `import mosfit` does not import torch. SED modules lazy-load.
- Photometry caches filter interpolations on `sample_wavelengths`.
- SEDs stay rectangular `(n_obs, n_wav)` float64 arrays through photometry.
- TDE `Fallback` engine is NumPy-ized; viscous delay uses a Numba piecewise-linear
  exponential recurrence (same integral as the old interpolant).
- Docker image: `python:3.14.7-slim`, `uv sync --frozen --extra mpi`, no torch.

### Removed

- `setup.py` / `setup.cfg` / `MANIFEST.in` as the source of truth.
- Vendored astrocats 0.3.37 wheel.
- Catalog-by-name download and fit upload. Event data is local files only.
- Obsolete CLI `test.sh` and the extra fixtures it needed (`SN2006le.json`,
  `PTF10hgi.txt`, `event_list.txt`). Conda-forge tests should use `test.py` and
  `mosfit/tests/run_all.py` (see `recipe/README.md`).

### Fixed

- Generative dummy times no longer pass an empty string into `linspace` (NumPy 2).
- Nested sampling no longer rebuilds `sampler.results` every dynesty step.

## [1.3]

Last 1.x release on PyPI and conda-forge (`1.3`). Python 2-era packaging,
ensemble MCMC default, NumPy 1.x, and a required PyTorch/mpi4py conda payload.

[Unreleased]: https://github.com/guillochon/MOSFiT/compare/v2.1.1...HEAD
[2.1.1]: https://github.com/guillochon/MOSFiT/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/guillochon/MOSFiT/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/guillochon/MOSFiT/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/guillochon/MOSFiT/compare/v1.3...v2.0.0
[1.3]: https://github.com/guillochon/MOSFiT/releases/tag/v1.3
