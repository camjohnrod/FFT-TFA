"""Saving a run (save_run) and drawing it from what was saved (draw_run), so replot needs no solve. A run's folder:

  config.py, run.json, results.npz   the settings, each entry's costs, its macroscopic curves and mid-layer maps,
                                     and the inclusion's exact cut there
  summary.txt                        costs, and the relative error |Σ − Σ_ref| / |Σ_ref| at the turning points
  stress_strain.png                  macroscopic stress against applied strain
  error_against_time.png             relative error against online time, one panel per turning point
  cross_section.png                  the exact section, then each entry's elements, clusters and partitions
  von_mises_stress.png, plastic_strain.png   maps at config.map_turning_point

code/output/latest points at the last run. plots.py draws every figure from plain arrays.
"""

import datetime
import json
import re
import shutil
from typing import Callable, NamedTuple

import numpy as np

import cell
import config
import plots
from material import get_von_mises_stress
from newton import stress_norm_weights

## ------- Saving a Run ------- ##

def get_mid_layer_clusters(clusters):
    """Every element's cluster on the mid-thickness layer, which the maps show."""
    shape = clusters.mesh.element_shape
    return clusters.element_cluster.reshape(shape)[shape[0] // 2]

def get_cluster_maps(label, clusters):
    """Each mid-layer element's cluster, partition and phase."""
    layer = get_mid_layer_clusters(clusters)
    return {f"{label}/element_cluster": layer, f"{label}/element_partition": clusters.cluster_partition[layer],
            f"{label}/element_phase": clusters.materials.phase[layer]}

def get_section_arrays():
    """The inclusion's exact cut at mid-thickness (cell.get_section_shapes), as a run saves it."""
    circles, bands = cell.get_section_shapes()
    return {"section/circles": circles, "section/bands": bands}

def save_run(load_path, results, entries, reference):
    """A new folder with config.py, run.json and results.npz (the reference's under "Reference"); latest points
    at it."""
    date = datetime.datetime.now()
    folder = config.output_folder / f"{date:%Y-%m-%d_%H%M%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', config.results_name)}"
    folder.mkdir(parents=True)
    shutil.copy(config.__file__, folder / "config.py")
    info = {"results_name": config.results_name, "date": date.isoformat(timespec="seconds"),
            "geometry": config.geometry, "materials": config.materials, "load_path": config.load_path,
            "unloaded_directions": config.unloaded_directions,
            "clustered_mesh": config.clustered_mesh, "element_kernel": config.element_kernel,
            "reference": reference, "entries": entries}
    (folder / "run.json").write_text(json.dumps(info, indent=1))

    arrays = {"applied_macro_strain": load_path.applied_macro_strain, "turning_steps": load_path.turning_steps,
              **get_section_arrays()}
    for label, result in results.items():
        if result is None:
            continue
        layer = get_mid_layer_clusters(result.clusters)
        arrays |= get_cluster_maps(label, result.clusters)
        # Single precision: the fields are only drawn.
        arrays |= {f"{label}/macro_stress": result.macro_stress, f"{label}/macro_strain": result.macro_strain,
                   f"{label}/stress": result.cluster_stress[:, layer].astype(np.float32),
                   f"{label}/accumulated_plastic_strain": result.accumulated_plastic_strain[:, layer].astype(np.float32)}
    np.savez_compressed(folder / "results.npz", **arrays)

    latest = config.output_folder / "latest"
    latest.unlink(missing_ok=True)
    latest.symlink_to(folder.name)
    return folder

def get_saved_run(folder):
    """run.json, and results.npz as a dict."""
    with np.load(folder / "results.npz") as saved:
        return json.loads((folder / "run.json").read_text()), {name: saved[name] for name in saved.files}

## ------- Tables ------- ##

def format_table(rows):
    """Aligned text lines, the first column left-aligned."""
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return ["   ".join(cell.ljust(width) if column == 0 else cell.rjust(width)
                       for column, (cell, width) in enumerate(zip(row, widths))) for row in rows]

def get_timing_table(info, step_count):
    """Each entry's clusters, offline and online time, iterations and peak memory, and why any stopped early."""
    rows = [("Entry", "Clusters", "Offline (s)", "Online (s)", "Newton its", "Krylov its", "Steps", "Offline peak (MB)",
             "Online peak (MB)")]
    for entry in info["entries"]:
        rows.append((entry["label"], str(entry["cluster_count"]), f"{entry['offline_seconds']:.2f}",
                     f"{entry['online_seconds']:.2f}", str(entry["newton_iterations"]), str(entry["krylov_iterations"]),
                     f"{entry['completed_step_count']}/{step_count}", f"{entry['peak_offline_MB']:.0f}",
                     f"{entry['peak_online_MB']:.0f}"))
    lines = format_table(rows)
    lines += [f"{entry['label']} stopped at step {entry['completed_step_count'] + 1}: {entry['failure_reason']}"
              for entry in info["entries"] if entry["completed_step_count"] < step_count]
    if info["reference"] is not None:
        lines.append(f"Reference: Spectral LS on {info['reference']['voxels']} voxels, built in "
                     f"{info['reference']['build_seconds']:.0f} s (not timed against the entries)")
    return "\n".join(lines)

def get_relative_stress_errors(info, arrays):
    """|Σ − Σ_ref| / |Σ_ref| (%, tensor norms) at every step: Schneider 2019's eq. 5.1 on the whole tensor."""
    reference_stress = arrays["Reference/macro_stress"]
    errors = {}
    for entry in info["entries"]:
        solved = entry["completed_step_count"]
        if solved > 0:
            difference = arrays[f"{entry['label']}/macro_stress"][:solved] - reference_stress[:solved]
            errors[entry["label"]] = 100 * np.sqrt(
                (stress_norm_weights * difference**2).sum(axis=1)
                / (stress_norm_weights * reference_stress[:solved]**2).sum(axis=1))
    return errors

def get_error_turning_points(arrays):
    """(index, step) of the turning points away from zero strain, where the relative error means something."""
    return [(index, step) for index, step in enumerate(arrays["turning_steps"])
            if np.any(arrays["applied_macro_strain"][step] != 0)]

def get_relative_error_table(info, relative_errors, error_turning_points, step_count):
    """The relative errors at the first step and the turning points."""
    columns = [("Step 1", 0), *((f"TP {index + 1} (step {step + 1})", step) for index, step in error_turning_points)]
    rows = [("Entry", *(name for name, _ in columns), "Steps")]
    for label, error in relative_errors.items():
        rows.append((label, *(f"{error[step]:.2f}" if step < len(error) else "–" for _, step in columns),
                     f"{len(error)}/{step_count}"))
    return "\n".join([f"Relative macroscopic stress error |Σ − Σ_ref| / |Σ_ref| (%, tensor norms; Schneider 2019, eq. "
                      f"5.1) against the reference (Spectral LS on {info['reference']['voxels']} voxels), at the first "
                      "step and the turning points (TP):", *format_table(rows)])

## ------- Figures ------- ##

class Field(NamedTuple):
    """A field mapped at config.map_turning_point."""
    name: str                   # its file name
    label: str                  # its colour bar's label
    get_values: Callable        # from the saved stress (Pa) and accumulated plastic strain
    range_setting: str          # config.py's colour range for it

# A field zero everywhere (an elastic run's plastic strain) is not drawn.
fields = [Field("von_mises_stress", "von Mises stress (MPa)", lambda stress, _: get_von_mises_stress(stress) / 1e6,
                "von_mises_range_MPa"),
          Field("plastic_strain", "Accumulated plastic strain (%)", lambda _, plastic_strain: 100 * plastic_strain,
                "plastic_strain_range_percent")]

def get_scheme_indices(info):
    """Each label's scheme index, which sets its colour."""
    return {"Reference": 0, **{entry["label"]: entry.get("scheme_index", 0) for entry in info["entries"]}}

def get_finest_entries(entries):
    """Each scheme's last entry that solved a step: the one line figures draw."""
    finest = {}
    for entry in entries:
        if entry["completed_step_count"] > 0:
            finest[entry["method"], entry.get("scheme", entry["label"])] = entry
    return list(finest.values())

def get_scheme_points(entries, relative_errors, error_turning_points):
    """One dict per scheme for the error-against-time plot, its points in the order listed."""
    schemes = {}
    for entry in entries:
        key = entry["method"], entry.get("scheme", entry["method"])
        scheme = schemes.setdefault(key, {"method": entry["method"], "index": entry.get("scheme_index", 0),
                                          "name": key[1], "points": []})
        scheme["points"].append((entry.get("point", entry["label"]), entry["online_seconds"],
                                 [relative_errors[entry["label"]][step] for _, step in error_turning_points]))
    return list(schemes.values())

def get_cell_map(entry, arrays):
    """An entry's discretization at mid-thickness, k-means clusters coloured in."""
    label, settings = entry["label"], entry["settings"]
    cluster_ids, element_phase = arrays[f"{label}/element_cluster"], arrays[f"{label}/element_phase"]
    is_k_means = max(settings.get("matrix_clusters", 1), settings.get("inclusion_clusters", 1)) > 1
    fill = cluster_ids if is_k_means else None
    clusters_line = f"{entry['cluster_count']} {'k-means' if is_k_means else 'partition phase'} clusters"
    if entry["method"] == "Spectral LS":
        return plots.CellMap(label, f"{settings['elements']} voxels per side, C0: {settings['C0']}",
                             {"voxel": cluster_ids}, element_phase)
    mesh = f"mesh {settings['elements']} per side, " if "elements" in settings else ""
    if entry["method"] == "SCA":
        return plots.CellMap(label, f"{mesh}over the whole cell, C0: {settings['C0']}\n{clusters_line}",
                             {"cluster": cluster_ids}, element_phase, fill)
    if entry["method"] == "TFA":
        return plots.CellMap(label, f"{mesh}{settings['partitions']} partitions per side\n{clusters_line}",
                             {"cluster": cluster_ids}, element_phase, fill)
    return plots.CellMap(label, f"{mesh}{settings['partitions']} partitions per side, degree {settings['degree']}\n"
                                f"{clusters_line}",
                         {"cluster": cluster_ids, "partition": arrays[f"{label}/element_partition"]},
                         element_phase, fill)

def draw_cross_section(entries, arrays, geometry, plot_path):
    """The exact section, then every entry's elements, clusters and partitions, side by side; runs saved without the
    section draw none."""
    section = None
    if "section/circles" in arrays:
        section = plots.Section("Geometry", geometry, arrays["section/circles"], arrays["section/bands"])
    plots.plot_cross_section([get_cell_map(entry, arrays) for entry in entries], plot_path, section)

def get_color_limits(field_maps, value_min, value_max):
    """Colour limits: those given, else the reference's (or the finest Spectral LS's) range, else every map's."""
    finest_side = max(len(field_map.values) for field_map in field_maps)
    scale_maps = ([field_map.values for field_map in field_maps if field_map.title == "Reference"]
                  or [field_map.values for field_map in field_maps
                      if field_map.title.startswith("Spectral LS") and len(field_map.values) == finest_side]
                  or [field_map.values for field_map in field_maps])
    return (min(map(np.nanmin, scale_maps)) if value_min is None else value_min,
            max(map(np.nanmax, scale_maps)) if value_max is None else value_max)

def get_field_maps(info, arrays, turning_point, field):
    """A field's map, and inclusion mask, for the reference and every entry that reached the turning point."""
    turning_step = arrays["turning_steps"][turning_point]
    labels = (["Reference"] if info["reference"] is not None else []) + [
        entry["label"] for entry in info["entries"] if entry["completed_step_count"] > turning_step]
    field_maps = [plots.FieldMap(label, field.get_values(arrays[f"{label}/stress"][turning_point],
                                                         arrays[f"{label}/accumulated_plastic_strain"][turning_point]))
                  for label in labels]
    return field_maps, {label: arrays[f"{label}/element_phase"] == 1 for label in labels}

def get_matrix_only(field_maps, inclusion_maps):
    """The maps with the inclusion hidden (NaN), if field_maps_matrix_only."""
    if not config.field_maps_matrix_only:
        return field_maps
    return [plots.FieldMap(field_map.title, np.where(inclusion_maps[field_map.title], np.nan, field_map.values))
            for field_map in field_maps]

def draw_load_path_figures(folder, info, arrays, drawn):
    """The stress-strain and error-against-time figures; returns the error table."""
    applied_macro_strain = arrays["applied_macro_strain"]
    step_count = len(applied_macro_strain)
    finest = get_finest_entries(drawn)
    scheme_indices = get_scheme_indices(info)
    stress_MPa = {entry["label"]: arrays[f"{entry['label']}/macro_stress"] / 1e6 for entry in finest}
    completed_step_counts = {entry["label"]: entry["completed_step_count"] for entry in finest}
    error_table = ""
    if info["reference"] is not None:
        reference_stress = arrays["Reference/macro_stress"]
        stress_MPa = {"Reference": reference_stress / 1e6, **stress_MPa}
        completed_step_counts["Reference"] = step_count
        relative_errors = get_relative_stress_errors(info, arrays)
        error_turning_points = get_error_turning_points(arrays)
        error_table = get_relative_error_table(info, relative_errors, error_turning_points, step_count)
        schemes = get_scheme_points([entry for entry in drawn if entry["completed_step_count"] == step_count],
                                    relative_errors, error_turning_points)
        if any(len(scheme["points"]) > 1 for scheme in schemes):
            plots.plot_error_against_time(schemes, [f"Turning point {index + 1} (step {step + 1})"
                                                    for index, step in error_turning_points],
                                          folder / "error_against_time.png")
    plots.plot_stress_strain(stress_MPa, completed_step_counts, applied_macro_strain, scheme_indices,
                             folder / "stress_strain.png")
    return error_table

def draw_field_figures(folder, info, arrays):
    """Every field's maps at config.map_turning_point."""
    turning_steps = arrays["turning_steps"]
    turning_point = (len(turning_steps) if config.map_turning_point == "last"
                     else min(config.map_turning_point, len(turning_steps))) - 1
    title = (f"Turning point {turning_point + 1} of {len(turning_steps)}: load step {turning_steps[turning_point] + 1} "
             f"of {len(arrays['applied_macro_strain'])}")
    for field in fields:
        field_maps, inclusion_maps = get_field_maps(info, arrays, turning_point, field)
        if not field_maps:
            print(f"No entry reached turning point {turning_point + 1}, so no maps: see config.map_turning_point.")
            return
        if all(np.nanmax(np.abs(field_map.values)) == 0 for field_map in field_maps):
            continue
        shown_maps = get_matrix_only(field_maps, inclusion_maps)
        plots.plot_field_maps(shown_maps, field.label, title,
                              *get_color_limits(shown_maps, *getattr(config, field.range_setting)),
                              folder / f"{field.name}.png")

def draw_run(folder):
    """Every table and figure of a saved run; the tables printed and written to summary.txt."""
    info, arrays = get_saved_run(folder)
    # Older runs lack these settings: strain-controlled, Moulinec–Suquet.
    problem = (f"{info['geometry']}, {info['materials']}, {info['load_path']} (unloaded directions "
               f"{info.get('unloaded_directions', 'fixed')}); element kernel "
               f"{info.get('element_kernel', 'Moulinec-Suquet')}")
    tables = [problem, get_timing_table(info, len(arrays["applied_macro_strain"]))]
    drawn = [entry for entry in info["entries"] if entry["completed_step_count"] > 0]
    if drawn:
        tables.append(draw_load_path_figures(folder, info, arrays, drawn))
        draw_cross_section(drawn, arrays, info["geometry"], folder / "cross_section.png")
        draw_field_figures(folder, info, arrays)
    summary = "\n\n".join(table for table in tables if table)
    print(f"\n{summary}\n")
    (folder / "summary.txt").write_text(summary + "\n")
