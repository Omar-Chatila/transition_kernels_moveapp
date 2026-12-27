"""Export plots, diagnostic densities and reusable random-walk kernels."""

from io import BytesIO
import json
import logging
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np

from app.kernel_io import FORMAT, FORMAT_VERSION, KERNEL_METADATA, json_scalar, probability_matrix


def export_kernels(moveapps_io, state_values, kernels_by_mode, *, state_col, native_dt_s):
    summary = []
    bundles = {
        mode: {
            "format": FORMAT, "format_version": FORMAT_VERSION,
            "mode": mode, "state_col": state_col, "native_dt_s": native_dt_s,
            "config": config, "states": [],
            "matrix_semantics": "discrete_probability_mass",
            "axis_order": "yx", "row_direction": "positive_y",
            "coordinate_unit": "metre", "time_unit": "second",
            "reference": "source_to_previous_fix" if mode == "correlated" else "map_axes",
        }
        for mode, (_, _, config) in kernels_by_mode.items()
    }
    bundle_arrays = {mode: {} for mode in kernels_by_mode}
    fitted_count = 0
    for index, state_value in enumerate(state_values):
        stem = f"state_{index:03d}"
        entries = []
        buffers = {}
        for mode, (infos, dt_model_s, config) in kernels_by_mode.items():
            info = infos[index]
            fitted = info is not None and info.Z is not None
            entry = {
                "state_value": str(state_value), "mode": mode,
                "status": "fitted" if fitted else "insufficient_steps",
                "dt_model_s": dt_model_s, "config": config,
            }
            bundle_entry = {"state_value": json_scalar(state_value), "status": entry["status"]}
            if fitted:
                fitted_count += 1
                matrix = probability_matrix(info.Z)
                metadata = {key: value for key, value in vars(info).items() if value is not None}
                metadata.update(state_value=json_scalar(state_value), mode=mode, dt_model_s=dt_model_s)
                npy, npz = BytesIO(), BytesIO()
                np.save(npy, info.Z, allow_pickle=False)
                np.savez_compressed(npz, **metadata)
                buffers[f"{mode}.npy"] = npy.getvalue()
                buffers[f"{mode}.npz"] = npz.getvalue()
                plot_name = f"{stem}_{mode}.png"
                _plot_kernel(info, state_value, mode, dt_model_s, artifact_path(moveapps_io, plot_name))
                entry.update(
                    plot=plot_name, density=f"{mode}.npy", kernel=f"{mode}.npz",
                    resolution=info.reso, range_m=info.rnge, dx=info.dx,
                    retained_mass=info.retained_mass,
                )
                matrix_name = f"{stem}_{mode}_rw.npy"
                np.save(artifact_path(moveapps_io, matrix_name), matrix, allow_pickle=False)
                bundle_name = f"kernels_{mode}.npz"
                entry.update(rw_matrix=matrix_name, rw_bundle=bundle_name, array_key=stem)
                bundle_arrays[mode][stem] = matrix
                bundle_entry.update(
                    {key: json_scalar(metadata[key]) for key in KERNEL_METADATA},
                    array_key=stem, matrix=matrix_name,
                )
            else:
                logging.warning("Skipping %s, state %r: insufficient accepted steps.", mode, state_value)
            entries.append(entry)
            bundles[mode]["states"].append(bundle_entry)
        state_metadata = {
            "state_value": str(state_value), "state_col": state_col,
            "native_dt_s": native_dt_s, "kernels": entries,
        }
        if buffers:
            archive_name = f"{stem}_kernels.zip"
            with ZipFile(artifact_path(moveapps_io, archive_name), "w", compression=ZIP_DEFLATED) as archive:
                for name, content in buffers.items():
                    archive.writestr(name, content)
                archive.writestr("metadata.json", json.dumps(state_metadata, indent=2))
            state_metadata["archive"] = archive_name
            logging.info("Saved state %r kernels to %s", state_value, archive_name)
        summary.append(state_metadata)
    exported_bundles = {}
    for mode, arrays in bundle_arrays.items():
        if arrays:
            name = f"kernels_{mode}.npz"
            np.savez_compressed(
                artifact_path(moveapps_io, name),
                manifest=json.dumps(bundles[mode], allow_nan=False), **arrays,
            )
            exported_bundles[mode] = name
    artifact_path(moveapps_io, "kernels_summary.json").write_text(
        json.dumps({"format_version": FORMAT_VERSION, "bundles": exported_bundles, "states": summary}, indent=2),
        encoding="utf-8",
    )
    if not fitted_count:
        raise ValueError(
            "No kernels could be fitted: each state needs at least min_steps accepted displacements. "
            "Check state annotations, sampling tolerance, and min_steps."
        )


def artifact_path(moveapps_io, name):
    path = Path(moveapps_io.create_artifacts_file(name))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _plot_kernel(info, state, mode, dt_model_s, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        radius = info.rnge
        image = ax.imshow(
            info.Z, extent=(-radius, radius, -radius, radius),
            origin="lower", cmap="viridis", interpolation="nearest",
        )
        ax.set(
            title=f"{mode.replace('_', ' ')} | state {state} | dt={dt_model_s:g} s",
            xlabel="dx [m]", ylabel="dy [m]", aspect="equal",
        )
        fig.colorbar(image, ax=ax, label="Density [1/m²]")
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
