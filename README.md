# State Transition Kernels

MoveApps App using `kernelcma` to fit state-dependent movement kernels from an
already annotated `movingpandas.TrajectoryCollection`. The implementation follows
`kernelcma/examples/demo_kernels.py`, with selectable kernel types, a separate
time factor for heading-independent kernels, and reusable NumPy exports.
It implements the kernel artifacts from thesis Section 7.4 (printed page 115,
PDF page 135). Terrain-transition weights are outside this App's scope.

The input collection is returned unchanged for subsequent workflow Apps.

## Input and fitting

Each trajectory must contain the selected annotation column (`state` by default).
Numeric and text state labels are supported. Missing and numerically negative
labels, including the segmentation sentinel `-1`, are unmodelled. Their fixes
remain in the training sequence so removing a missing annotation cannot create
an artificial displacement across that fix.

Trajectory IDs and timestamps come from the collection. Existing `utm_x` and
`utm_y` coordinates are used when available; otherwise `kernelcma` projects
geographic geometry to an estimated UTM CRS. Coordinates must represent metres.
The backend infers a typical interval per trajectory in whole minutes and uses
the median of these intervals. Sub-minute sampling is not supported by this
adapter. Tracks with very different sampling intervals may require preparation
in an upstream App.

Displacements are pooled across trajectories separately for each state:

- **Heading-independent** kernels use map-coordinate displacements. They may be
  anisotropic and do not assume Brownian diffusion. The backend calls this path
  `brownian`; the App labels and filenames use `heading_independent`.
- **Correlated** kernels rotate displacements using the previous fix as a
  reference. In the current backend the positive x reference points from the
  source fix towards the previous fix. Two consecutive accepted sampling
  intervals are required, so correlated fitting needs at least three fixes.

A displacement is assigned to the state at its source fix. As in the demo, the
backend groups by trajectory ID and does not split at state or segment changes.
Supply separate trajectories upstream if training must respect those boundaries.
The fitted density is a regularized Gaussian mixture, rasterized over an
automatically selected square containing the configured probability mass.

## Settings

The defaults match the demo, with native model time for both types. Settings are
defined in `appspec.json`; `app-configuration.json` can override them for local
runs. Omitted settings receive these defaults.

| Setting | ID | Default | Meaning |
| --- | --- | --- | --- |
| State column | `state_col` | `state` | Existing annotation column in every trajectory. |
| Kernel types | `kernel_mode` | `both` | `heading_independent`, `correlated`, or `both`. |
| Heading-independent time factor | `time_factor` | `1.0` | Factor >= 1; model time = native interval / factor. Only heading-independent kernels are affected. |
| Sampling interval tolerance | `dt_tolerance` | `0.1` | Relative tolerance around the native interval; 0.1 means ±10%. |
| Kernel grid resolution | `resolution` | `201` | Odd number of cells per axis, >= 3. |
| Retained probability mass | `mass_percentile` | `0.99` | Fraction strictly between 0 and 1 used to determine spatial support. |
| Gaussian components | `n_components` | `3` | Positive integer; capped at the available sample count by the backend. |
| Gaussian covariance type | `covariance_type` | `tied` | `tied`, `full`, `diag`, or `spherical`. |
| Covariance regularization | `reg_covar` | `2.0` | Positive regularization in m². |
| Minimum accepted steps per state | `min_steps` | `3` | Integer >= 3, applied separately to each state and kernel type. |
| Random seed | `random_state` | `22` | Non-negative integer for Gaussian-mixture initialization. |

For native fixes every 15 minutes, `time_factor=3` gives a 300-second
heading-independent kernel while correlated kernels still represent 900 seconds.
The backend scales heading-independent displacements linearly with model time,
capped at the observed displacement; it does not apply square-root diffusion
scaling. The physical duration is stored as `dt_model_s` in each kernel export.

## Artifacts

All files are written through `MoveAppsIo.create_artifacts_file`, which resolves
`APP_ARTIFACTS_DIR` (locally `resources/output`).

- `correlated_overview.png` and/or `heading_independent_overview.png`: accepted
  displacement histograms and fitted densities for the selected types.
- `state_000_correlated.png`, `state_000_heading_independent.png`, etc.: one
  density plot for each successfully fitted state/type combination.
- `kernels_correlated.npz` and/or `kernels_heading_independent.npz`: one
  self-contained file per successfully fitted kernel type, ready to download
  and supply as an Auxiliary App File to a consuming App using the loader below.
  Each contains normalized `float64` matrices for all fitted states and a JSON
  `manifest` with typed state labels, skipped states, physical grid metadata,
  native/model times, fitting configuration, units and axis conventions. No
  pickle, ZIP extraction or additional metadata file is needed to load these.
- `state_000_<mode>_rw.npy`, etc.: the same normalized matrices as individual
  files. These can be passed to the RW native kernel factory; using them for
  physical walks also requires the range and time metadata from the bundle.
- `state_000_kernels.zip`, etc.: one archive per state with at least one fitted
  kernel. It contains `<mode>.npy` (density array), `<mode>.npz` (density plus
  all available kernel metadata), and `metadata.json` (state label, column,
  native/model times, fitting configuration, filenames and skipped fits).
- `kernels_summary.json`: maps numeric file indices to original state labels
  and records fitted/skipped types for every state. Its `bundles` mapping names
  the reusable per-mode NPZ files; each fitted entry links its `rw_matrix`,
  `rw_bundle` and `array_key`.

File indices follow the backend's sorted state order and are not state labels.
This also supports labels containing characters unsuitable for filenames.
NPZ metadata includes `Z`, `rnge` (half-width in metres), `reso`, `dx`,
`radius_cells`, `retained_mass`, `mass_percentile`, `state_value` (text), `mode`
and `dt_model_s`. The ZIP files keep the fitted densities for diagnostics.
Density values have units 1/m²; `Z.sum() * dx**2` is the retained probability,
not necessarily 1. The reusable `*_rw.npy` matrices and per-mode bundles instead
contain discrete probability masses with sum 1, matching
`StateDependentWalker.get_kernels()` in the sibling `RW-Python-gitlab` package.
Normalization preserves the fitted support and orientation: arrays use
`[y, x]`, with rows increasing towards positive y. Correlated matrices retain
the backend's source-to-previous-fix reference; the RW backend creates the
eight directional kernels at runtime.

## Reuse in randomwalks

`app/kernel_io.py` provides a portable loader requiring only NumPy. A consuming
MoveApp can include this module and use `load_kernel_bundle(auxiliary_path)`.
The current RW package has no general NPZ importer. This adapter installs the
same fields as `get_kernels()` and performs its usual trajectory/terrain
preparation if needed, without fitting or changing the supplied state labels.
Use the same state definitions and metric coordinate axes when reusing kernels;
numeric state IDs alone do not describe the meaning of a behavioral state.

From this repository, in an environment with `random_walk` installed:

```python
from app.kernel_io import load_kernel_bundle
from randomwalks import StateDependentWalker
from randomwalks.bindings.data_structures.Terrain import Animal
from randomwalks.core.MovementPolicy import AdaptiveKernelMovementPolicy

bundle = load_kernel_bundle("resources/output/kernels_heading_independent.npz")
# `data` is a TrajectoryCollection annotated with the original state meanings.
with StateDependentWalker(
    data=data,
    animal_type=Animal.TERRESTRIAL,
    resolution=201,
    out_directory="rw_output",
    movement_policy=AdaptiveKernelMovementPolicy(),
) as walker:
    bundle.apply_to(walker)
    walks = walker.generate_walks(amount=1, max_cell_size=10)
```

Choose `kernels_correlated.npz` for correlated walks. `apply_to()` selects the
RW mode (`is_brownian` is RW's legacy name for heading-independent), restores
the state column, and installs per-state range and `dt_model_s` metadata.
Call walk/UD generation without a `kernels=` override: the current RW external
array override does not forward per-state model time. With this adapter,
`AdaptiveKernelMovementPolicy` receives the exported timestep, including a
heading-independent time factor greater than one. States with insufficient
training data remain absent; RW's unmodelled-state policy handles those fixes.

The portable bundle format is `moveapps.transition-kernels`, version 1. NPZ keys
`state_000`, `state_001`, etc. hold the matrices; `manifest` is a scalar Unicode
JSON string. `manifest.states` maps each `array_key` to its original typed label
and metadata (`rnge`, `reso`, `dx`, `radius_cells`, `retained_mass`,
`mass_percentile`, `dt_model_s`). The loader uses `allow_pickle=False` and rejects
unsupported versions, invalid matrices, normalization errors and inconsistent
grid/time metadata. ZIP diagnostics from earlier versions are separate from
this reusable format.

## Errors and skipped states

Missing annotation columns, empty input and invalid settings produce descriptive
errors. A state/type with insufficient accepted steps is logged and marked
`insufficient_steps`; other fits are still exported. If no selected kernel can
be fitted, the App raises an error after writing the summary and overview plots.
Figures are closed after export, including when fitting fails.

The supplied RW test collection has 12 trajectories and 811 points with states
`0`, `1`, and two `-1` fixes. With the demo tolerance of 0.1, state `0` has no
accepted correlated displacements. Its heading-independent kernel and both
kernels for state `1` are exported. Adjust `dt_tolerance` to include a wider
range of sampling intervals when scientifically appropriate.

## Local execution and validation

For local development against the sibling source checkout:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ../kernelcma pluggy python-dotenv deprecated
.venv/bin/python -m unittest
.venv/bin/python sdk.py
```

`.env` selects the supplied annotated RW collection for the SDK run. The file
has a `.pickle` suffix but contains gzip data; `MoveAppsPickle` detects this
automatically. The SDK additionally saves the unchanged collection as
`resources/output/output.pickle.gz`. The tests exercise that supplied collection,
mode selection, time-factor scaling, custom labels, invalid settings and skipped
fits. `environment.yml` provides the MoveApps Conda environment and installs
`kernelcma` from its Git repository.
