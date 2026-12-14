"""The entry point, every setting in code/config.py:

  python code/run.py                  solve every entry, save the run in code/output/ and draw it
  python code/run.py preview          what each entry would store, and the cross-section; solves nothing
  python code/run.py replot [folder]  redraw a saved run (default: latest)

A run: the load path, the reference (cached), then each entry built (get_solver) and solved in its own process
(solve_all); report.py saves and draws it.
"""

import json
import multiprocessing
import resource
import sys
import time
import traceback
from typing import NamedTuple

import config  # first: it sets the thread count before numpy loads
import numpy as np
import tqdm

import report
from cell import (Clusters, cluster_by_k_means, cluster_by_phase, get_cache_path, get_cached,
                  get_clusters, get_geometry, get_geometry_parameters, get_inclusion_L, get_matrix_L,
                  get_memory_MB, get_mesh, get_random_radius, is_shape_constant_along_z, random_shape_dimensions)
from cfft_model import CFFTSolver, get_polynomial_basis, resolve_degree
from ls_model import SpectralLSSolver, get_elastic_strain_concentration, get_element_clusters
from material import get_unloaded_plastic_state
from newton import SolverDidNotConverge, get_stress_free_components
from sca_model import SCASolver, get_stored_matrix_count
from tfa_model import TFASolver

## ------- Commands ------- ##

def run():
    """Solve, save and draw."""
    load_path = get_load_path()
    results, reference = {}, None
    if config.reference is not None:
        value, failure_reason = run_in_own_process(get_reference, load_path)
        if value is None:
            sys.exit(f"The reference failed: {failure_reason}")
        results["Reference"], reference = value
    entry_results, entries = solve_all(load_path)
    folder = report.save_run(load_path, results | entry_results, entries, reference)
    report.draw_run(folder)
    print(f"Saved to {folder}")

def replot(name):
    """Redraw a saved run with config.py's figure settings."""
    folder = config.output_folder / name
    if not (folder / "results.npz").exists():
        sys.exit(f"No saved run at {folder}")
    report.draw_run(folder.resolve())
    print(f"Redrawn in {folder.resolve()}")

def preview():
    """What config.py asks for and each entry would store, and the cross-section (k-means clusters drawn as their
    phase parts)."""
    load_path = get_load_path()
    if get_geometry()["shape"] in random_shape_dimensions:
        diameter = 2 * get_random_radius() * config.clustered_mesh / config.cell_side
        print(f"Geometry {config.geometry!r}: {diameter:.3g} elements per inclusion diameter")
    phases = config.all_materials[config.materials]
    print(f"Materials {config.materials!r}: contrast {phases['inclusion']['E'] / phases['matrix']['E']:.3g}")
    print(f"Load path {config.load_path!r}: {len(load_path.applied_macro_strain)} steps, turning points at steps "
          f"{', '.join(str(step + 1) for step in load_path.turning_steps)}")
    stress_free = [label for label, is_free in zip(("σ11", "σ22", "σ33", "σ12", "σ23", "σ13"),
                                                   get_stress_free_components()) if is_free]
    print(f"Unloaded directions {config.unloaded_directions}: "
          + (f"zero macroscopic stress {', '.join(stress_free)}" if stress_free else "every strain component imposed"))
    print(f"Element kernel of the LS methods: {config.element_kernel}")
    entries, arrays = [], report.get_section_arrays()
    for entry in get_entries():
        clusters, cluster_partition = get_preview_clusters(entry)
        is_k_means = len(cluster_partition) > clusters.cluster_count
        print(f"{entry.label}: {'at most ' if is_k_means else ''}{len(cluster_partition)} clusters, "
              f"{describe_storage(entry, clusters.mesh, cluster_partition)}")
        arrays |= report.get_cluster_maps(entry.label, clusters)
        entries.append({"label": entry.label, "method": entry.method, "settings": entry.settings,
                        "cluster_count": clusters.cluster_count})
    if config.reference is not None:
        is_cached = get_cache_path("reference", get_reference_parameters(load_path)).exists()
        print(f"Reference {config.reference['elements']} per side, {config.element_kernel} kernel: "
              f"{'cached' if is_cached else 'NOT cached, a run would solve it first'}")
    config.output_folder.mkdir(parents=True, exist_ok=True)
    path = config.output_folder / "preview_cross_section.png"
    report.draw_cross_section(entries, arrays, config.geometry, path)
    print(f"Cross-section drawn in {path}")

def get_preview_clusters(entry):
    """An entry's phase parts, and the partition of each cluster k-means could make (at most its count per part),
    without running k-means, which is slow on a fine mesh."""
    if entry.method == "Spectral LS":
        clusters = get_element_clusters(entry.settings["elements"])
        return clusters, clusters.cluster_partition
    partitions = 1 if entry.method == "SCA" else entry.settings["partitions"]
    mesh = get_mesh(config.get_clustered_elements(entry.settings), partitions)
    clusters = get_clusters(mesh, cluster_by_phase(mesh))
    per_part = np.array([entry.settings["matrix_clusters"], entry.settings["inclusion_clusters"]])
    counts = np.minimum(per_part[clusters.materials.phase], clusters.element_counts)
    return clusters, np.repeat(clusters.cluster_partition, counts)

def describe_storage(entry, mesh, cluster_partition):
    """What an entry stores online: cFFT's moment kernels and corrections, SCA's D (and parts), TFA's P, Spectral
    LS's kernel and LS-10's operator."""
    partition_shape = mesh.partition_shape
    frequencies = partition_shape[0] * partition_shape[1] * (partition_shape[2] // 2 + 1)     # rfftn's half
    kernel_MB = 36 * 16 * frequencies / 1024**2                     # one complex 6 × 6 block per frequency
    dense_MB = (6 * len(cluster_partition))**2 * 8 / 1024**2        # one dense (6 × clusters)² matrix
    if entry.method == "Spectral LS":
        return f"kernels {2 * kernel_MB:.0f} MB"
    if entry.method == "TFA":
        return f"P {dense_MB:.0f} MB"
    if entry.method == "SCA":
        count = get_stored_matrix_count(entry.settings["C0"])
        return f"D {dense_MB:.0f} MB" + (f", with its parts {count * dense_MB:.0f} MB" if count > 1 else "")
    polynomials = get_polynomial_basis(mesh.partition_size, resolve_degree(entry.settings["degree"], mesh)).shape[-1]
    counts = np.bincount(cluster_partition, minlength=mesh.partition_count)
    return (f"kernels {polynomials**2 * kernel_MB:.0f} MB ({polynomials} polynomials), corrections "
            f"{np.sum(counts**2) * 36 * 8 / 1024**2:.0f} MB")

def main():
    """The command line's command (none: run)."""
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command == "run":
        run()
    elif command == "preview":
        preview()
    elif command == "replot":
        replot(sys.argv[2] if len(sys.argv) > 2 else "latest")
    else:
        sys.exit(f"Unknown command {command!r}: use none, preview or replot [folder].")

## ------- Entries ------- ##

class Entry(NamedTuple):
    """One line of the comparison: a method, its label and settings, and its scheme (name, place, and what tells the
    entry apart within it)."""
    method: str
    label: str
    settings: dict
    scheme: str
    scheme_index: int
    point: str

def format_setting(method, name, value):
    """A setting as a label shows it: 8², mesh 8², m=, i=, degree, C0."""
    if name in ("partitions", "elements"):
        per_side = f"{value}{'²' if is_shape_constant_along_z() else '³'}"
        return f"mesh {per_side}" if name == "elements" and method != "Spectral LS" else per_side
    return {"matrix_clusters": f"m={value}", "inclusion_clusters": f"i={value}", "degree": f"degree {value}",
            "C0": f"C0 {value}"}[name]

def describe_settings(method, settings):
    """Settings as a label, for example "8² m=4 i=1"."""
    return " ".join(format_setting(method, name, value) for name, value in settings.items())

def get_shared_settings(scheme):
    """The settings a scheme's entries share."""
    return {name: value for name, value in scheme[0].items()
            if all(name in entry and entry[name] == value for entry in scheme)}

def get_scheme_names(method, shared_per_scheme):
    """Each scheme's name: the method and the shared settings that tell it from the others."""
    names = []
    for shared in shared_per_scheme:
        distinct = {name: value for name, value in shared.items()
                    if any(other.get(name) != value for other in shared_per_scheme)}
        names.append(" ".join([method, describe_settings(method, distinct)]) if distinct else method)
    if len(set(names)) < len(names):
        names = [f"{name} ({index + 1})" for index, name in enumerate(names)]
    return names

def get_entries():
    """Every entry config.py lists, scheme by scheme, labelled by its scheme and what tells it apart."""
    entries = []
    for method, listed in (("cFFT", config.cfft), ("SCA", config.sca), ("Spectral LS", config.spectral_ls),
                           ("TFA", config.tfa)):
        schemes = config.get_schemes(listed)
        shared_per_scheme = [get_shared_settings(scheme) for scheme in schemes]
        names = get_scheme_names(method, shared_per_scheme)
        for index, (scheme, shared, name) in enumerate(zip(schemes, shared_per_scheme, names)):
            for settings in scheme:
                point = describe_settings(method, {setting: value for setting, value in settings.items()
                                                   if setting not in shared})
                if not point:
                    label = name
                elif name == method:
                    label = f"{name} {point}"
                else:
                    label = f"{name}, {point}"
                entries.append(Entry(method, label, settings, name, index, point))
    return entries

def get_element_cluster(mesh, settings):
    """Every element's cluster: the phase parts, or k-means on the elastic strain concentration."""
    if settings["matrix_clusters"] == settings["inclusion_clusters"] == 1:
        return cluster_by_phase(mesh)
    features = get_elastic_strain_concentration(get_element_clusters(mesh.element_shape[2]),
                                                config.k_means_features_C0)
    return cluster_by_k_means(mesh, features.reshape(-1, 36), settings["matrix_clusters"],
                              settings["inclusion_clusters"])

def get_partition_clusters(settings):
    """An entry's clusters inside its partitions, on its mesh."""
    mesh = get_mesh(config.get_clustered_elements(settings), settings["partitions"])
    return get_clusters(mesh, get_element_cluster(mesh, settings))

def get_entry_clusters(entry):
    """One per element for Spectral LS, inside partitions for cFFT and TFA, over the cell (one partition) for
    SCA."""
    if entry.method == "Spectral LS":
        return get_element_clusters(entry.settings["elements"])
    if entry.method == "SCA":
        return get_partition_clusters({**entry.settings, "partitions": 1})
    return get_partition_clusters(entry.settings)

def get_solver(entry):
    """An entry's solver, from its clusters and settings."""
    clusters = get_entry_clusters(entry)
    if entry.method == "cFFT":
        return CFFTSolver(clusters, entry.settings["degree"])
    if entry.method == "SCA":
        return SCASolver(clusters, entry.settings["C0"])
    if entry.method == "Spectral LS":
        return SpectralLSSolver(clusters, entry.settings["C0"])
    return TFASolver(clusters)

## ------- Load Path ------- ##

class LoadPath(NamedTuple):
    """The load steps along config.load_path."""
    applied_macro_strain: np.ndarray   # one row per step; zero in the stress-free components, which the cell sets
    turning_steps: np.ndarray

def get_load_path():
    """Straight lines through the turning points, all at the first line's step length."""
    turning_points = np.array(config.all_load_paths[config.load_path], dtype=float)
    step_length = np.linalg.norm(turning_points[0]) / config.steps_to_first_turning_point
    lines, start = [], np.zeros(6)
    for point in turning_points:
        step_count = max(1, round(np.linalg.norm(point - start) / step_length))
        lines.append(start + np.outer(np.arange(1, step_count + 1) / step_count, point - start))
        start = point
    return LoadPath(np.vstack(lines), np.cumsum([len(line) for line in lines]) - 1)

class LoadPathResult(NamedTuple):
    """A solver's results: cell averages and costs at every step, cluster fields at field_steps only. Steps past
    completed_step_count hold zeros."""
    clusters: Clusters
    macro_stress: np.ndarray
    macro_strain: np.ndarray
    field_steps: np.ndarray
    cluster_stress: np.ndarray
    accumulated_plastic_strain: np.ndarray
    newton_iterations_per_step: np.ndarray
    krylov_iterations_per_step: np.ndarray
    solve_time_per_step: np.ndarray
    completed_step_count: int
    failure_reason: str

def run_load_path(label, solver, applied_macro_strain, field_steps):
    """Every load step in turn; a step the solver cannot solve ends the path."""
    clusters = solver.clusters
    plastic_history = get_unloaded_plastic_state(clusters.cluster_count)
    step_count = len(applied_macro_strain)
    macro_stress, reached_macro_strain = np.zeros((step_count, 6)), np.zeros((step_count, 6))
    cluster_stress = np.zeros((len(field_steps), clusters.cluster_count, 6))
    accumulated_plastic_strain = np.zeros((len(field_steps), clusters.cluster_count))
    newton_iterations_per_step = np.zeros(step_count, dtype=int)
    krylov_iterations_per_step = np.zeros(step_count, dtype=int)
    solve_time_per_step = np.zeros(step_count)
    completed_step_count, failure_reason = step_count, ""

    load_steps = tqdm.tqdm(applied_macro_strain, desc=f"{label:<12}", file=sys.stdout,
                           bar_format="{desc}: {percentage:3.0f}% |{bar:25}| {n_fmt}/{total_fmt} load steps "
                                      "[{elapsed} elapsed, {remaining} left]")
    for step, macro_strain in enumerate(load_steps):
        start_time = time.perf_counter()
        try:
            step_result = solver.solve_step(macro_strain, plastic_history)
        except SolverDidNotConverge as failure:
            completed_step_count, failure_reason = step, str(failure)
            break
        solve_time_per_step[step] = time.perf_counter() - start_time
        newton_iterations_per_step[step] = step_result.newton_iteration_count
        krylov_iterations_per_step[step] = step_result.krylov_iteration_count
        macro_stress[step] = clusters.average(step_result.stress)
        reached_macro_strain[step] = solver.get_mean_strain(step_result.strain, macro_strain)
        for position in np.flatnonzero(field_steps == step):
            cluster_stress[position] = step_result.stress
            accumulated_plastic_strain[position] = step_result.plastic_state.accumulated_plastic_strain
        plastic_history = step_result.plastic_state
    load_steps.close()
    return LoadPathResult(clusters, macro_stress, reached_macro_strain, field_steps, cluster_stress,
                          accumulated_plastic_strain, newton_iterations_per_step, krylov_iterations_per_step,
                          solve_time_per_step, completed_step_count, failure_reason)

## ------- One Entry at a Time, Each in its Own Process ------- ##

def reset_peak_memory():
    """Restart the count of this process's peak memory (VmHWM)."""
    with open("/proc/self/clear_refs", "w") as clear_refs:
        clear_refs.write("5")

def solve_entry(entry, load_path, field_steps):
    """An entry's LoadPathResult and costs: offline (building its solver, cached work counted as done), online, and
    each one's peak memory above the process's start."""
    start_memory, start_time = get_memory_MB("VmRSS"), time.perf_counter()
    reset_peak_memory()
    solver = get_solver(entry)
    cached_seconds, cached_peak_MB = solver.offline_from_cache
    costs = {"offline_seconds": time.perf_counter() - start_time + cached_seconds,
             "peak_offline_MB": max(get_memory_MB("VmHWM") - start_memory, cached_peak_MB)}
    reset_peak_memory()
    result = run_load_path(entry.label, solver, load_path.applied_macro_strain, field_steps)
    costs["peak_online_MB"] = get_memory_MB("VmHWM") - start_memory
    return result, costs

def run_in_own_process(function, *arguments):
    """function(*arguments) in its own process, so its peak memory is its own and memory_limit_GB stops only it.
    Returns (value, "") or (None, why)."""
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)

    def target():
        try:
            if config.memory_limit_GB is not None:
                limit = int(config.memory_limit_GB * 1024**3)
                _, hard_limit = resource.getrlimit(resource.RLIMIT_AS)
                resource.setrlimit(resource.RLIMIT_AS, (limit if hard_limit == resource.RLIM_INFINITY
                                                        else min(limit, hard_limit), hard_limit))
            sender.send((function(*arguments), ""))
        except MemoryError:
            sender.send((None, f"ran out of memory_limit_GB = {config.memory_limit_GB}"))
        except Exception:
            sender.send((None, traceback.format_exc()))

    process = context.Process(target=target)
    process.start()
    sender.close()
    try:
        value, failure_reason = receiver.recv()
    except EOFError:
        value, failure_reason = None, "its process stopped: probably out of memory, see memory_limit_GB"
    process.join()
    return value, failure_reason

def solve_all(load_path, field_steps=None):
    """Every entry's LoadPathResult by label (None if it failed) and its line of run.json; fields at the turning
    points."""
    field_steps = load_path.turning_steps if field_steps is None else field_steps
    results, entries, outcomes = {}, [], {}
    for entry in get_entries():
        # An entry listed in several schemes is solved once.
        key = (entry.method, json.dumps(entry.settings, sort_keys=True))
        if key not in outcomes:
            outcomes[key] = run_in_own_process(solve_entry, entry, load_path, field_steps)
        value, failure_reason = outcomes[key]
        if value is None:
            print(f"{entry.label} failed: {failure_reason}")
            result, costs = None, {"offline_seconds": 0.0, "peak_offline_MB": 0.0, "peak_online_MB": 0.0}
        else:
            result, costs = value
            failure_reason = result.failure_reason
        solved = result is not None
        results[entry.label] = result
        entries.append({"label": entry.label, "method": entry.method, "settings": entry.settings,
                        "scheme": entry.scheme, "scheme_index": entry.scheme_index, "point": entry.point,
                        "cluster_count": result.clusters.cluster_count if solved else 0,
                        "completed_step_count": result.completed_step_count if solved else 0,
                        "newton_iterations": int(result.newton_iterations_per_step.sum()) if solved else 0,
                        "krylov_iterations": int(result.krylov_iterations_per_step.sum()) if solved else 0,
                        "online_seconds": float(result.solve_time_per_step.sum()) if solved else 0.0,
                        **costs, "failure_reason": failure_reason})
    return results, entries

## ------- Reference ------- ##

# Bump when a change alters the reference.
reference_cache_version = 5

def get_lattice_label(lattice_shape):
    """"N×N", or "N×N×N_z" in 3D."""
    counts = [lattice_shape[2], lattice_shape[1]] + ([lattice_shape[0]] if lattice_shape[0] > 1 else [])
    return "×".join(map(str, counts))

def get_reference_parameters(load_path):
    """The reference's cache key: every input that changes its answer. Renaming a key orphans every cached
    reference ("discretization" holds element_kernel)."""
    elements = config.reference["elements"]
    stress_free = get_stress_free_components()
    return {**({"stress_free": stress_free} if stress_free.any() else {}),
            "cache_version": reference_cache_version, "discretization": config.element_kernel,
            **get_geometry_parameters(), "elements_per_side": elements, "constant_along_z": is_shape_constant_along_z(),
            "L_matrix": get_matrix_L(), "L_inclusion": get_inclusion_L(),
            "yield_stress": [phase["yield_stress"] for phase in config.all_materials[config.materials].values()],
            "hardening": [phase["hardening"] for phase in config.all_materials[config.materials].values()],
            "applied_macro_strain": load_path.applied_macro_strain, "turning_steps": load_path.turning_steps,
            # The solver inputs that change the answer to the last bit.
            "convergence_tolerance": config.convergence_tolerance,
            "residual_strain_scale_floor": config.residual_strain_scale_floor,
            "krylov_tolerance": config.krylov_tolerance,
            "line_search": [config.line_search_sufficient_decrease, config.line_search_step_reduction,
                            config.line_search_max_reductions],
            "reference_C0": config.reference["C0"]}

def get_reference(load_path):
    """Spectral LS on config.reference's mesh, cached: its LoadPathResult and its line of run.json."""
    clusters = get_element_clusters(config.reference["elements"])
    voxels = get_lattice_label(clusters.mesh.element_shape)
    step_count = len(load_path.applied_macro_strain)

    def compute():
        print(f"Solving the reference: Spectral LS on {voxels} voxels, {step_count} load steps")
        start_time = time.perf_counter()
        solver = SpectralLSSolver(clusters, config.reference["C0"])
        result = run_load_path("Reference", solver, load_path.applied_macro_strain, load_path.turning_steps)
        if result.completed_step_count < step_count:
            raise RuntimeError(f"The reference stopped at load step {result.completed_step_count + 1}: "
                               f"{result.failure_reason}")
        # The cache files' own names: "material_ids", "macroscopic_stress".
        return {"material_ids": clusters.materials.phase,
                "macroscopic_stress": result.macro_stress, "macro_strain": result.macro_strain,
                "stress": result.cluster_stress,
                "accumulated_plastic_strain": result.accumulated_plastic_strain,
                "build_seconds": time.perf_counter() - start_time}

    arrays = get_cached("reference", get_reference_parameters(load_path), compute)
    no_iterations = np.zeros(step_count, dtype=int)
    # Older, strain-controlled caches lack the reached strain.
    macro_strain = arrays.get("macro_strain", load_path.applied_macro_strain)
    result = LoadPathResult(clusters, arrays["macroscopic_stress"], macro_strain, load_path.turning_steps,
                            arrays["stress"],
                            arrays["accumulated_plastic_strain"], no_iterations, no_iterations, np.zeros(step_count),
                            step_count, "")
    return result, {"settings": config.reference, "voxels": voxels, "build_seconds": float(arrays["build_seconds"])}

if __name__ == "__main__":
    main()
