"""The periodic cell and its three grids, fine to coarse:

  elements    a regular mesh over the cell, each matrix or inclusion (its phase);
  partitions  blocks of k × k × k elements (k × k columns for shapes constant along z), the cells of cFFT's FFT;
  clusters    elements of one phase in one partition sharing one material state.

Also: the materials, k-means, peak memory and the cache (E and P, the reference).
"""

import hashlib
import re
import warnings
from typing import NamedTuple
import numpy as np
import scipy.cluster.vq
import scipy.spatial

import config

## ------- Shapes ------- ##

# Shapes constant along z get one element layer, which is exact, and columns of partitions.
shapes_constant_along_z = ("fiber", "laminate", "random fibers")

def get_geometry():
    """The geometry config.py names."""
    return config.all_geometries[config.geometry]

def is_shape_constant_along_z():
    """Whether one element layer resolves the geometry."""
    return get_geometry()["shape"] in shapes_constant_along_z

# Random shapes and the dimension their centres are placed in.
random_shape_dimensions = {"random fibers": 2, "random spheres": 3}

def get_random_radius():
    """The radius of equal fibers (or spheres) that fill volume_fraction of the cell."""
    geometry = get_geometry()
    share = geometry["volume_fraction"] / geometry["count"]
    if random_shape_dimensions[geometry["shape"]] == 2:
        return config.cell_side * np.sqrt(share / np.pi)
    return config.cell_side * np.cbrt(3 * share / (4 * np.pi))

def get_periodic_offsets(points, centre):
    """Each point's offset from centre's nearest periodic image."""
    offsets = points - centre
    return offsets - config.cell_side * np.round(offsets / config.cell_side)

def get_random_centres():
    """The inclusions' centres: random sequential addition, and if that jams, the rest at random, pushed apart."""
    geometry = get_geometry()
    dimension = random_shape_dimensions[geometry["shape"]]
    count = geometry["count"]
    minimum_distance = 2 * get_random_radius() + geometry["gap"] * config.cell_side
    random_generator = np.random.default_rng(geometry["seed"])
    centres = np.empty((0, dimension))
    for _ in range(config.placement_attempts):
        candidate = random_generator.uniform(0, config.cell_side, dimension)
        if np.all(np.sum(get_periodic_offsets(centres, candidate)**2, axis=1) >= minimum_distance**2):
            centres = np.vstack([centres, candidate])
            if len(centres) == count:
                return centres
    centres = np.vstack([centres, random_generator.uniform(0, config.cell_side, (count - len(centres), dimension))])
    # Each pass moves every overlapping pair apart by half its shortfall from (1 + push_margin) × minimum_distance.
    for _ in range(config.push_passes):
        offsets = get_periodic_offsets(centres[None, :, :], centres[:, None, :])
        distances = np.sqrt(np.sum(offsets**2, axis=2))
        np.fill_diagonal(distances, np.inf)
        if np.all(distances >= minimum_distance):
            return centres
        shortfalls = np.maximum((1 + config.push_margin) * minimum_distance - distances, 0)
        centres = (centres - np.sum((shortfalls / (2 * distances))[:, :, None] * offsets, axis=1)) % config.cell_side
    if dimension == 2:
        padded_fraction, densest = count * np.pi * (minimum_distance / 2)**2 / config.cell_side**2, 0.907
    else:
        padded_fraction, densest = count * 4 / 3 * np.pi * (minimum_distance / 2)**3 / config.cell_side**3, 0.740
    raise ValueError(f"Pushing the inclusions apart left some overlapping after {config.push_passes} passes. "
                     f"The inclusions with half the gap around each would fill {padded_fraction:.3g} of the cell (at "
                     f"most {densest}, the densest packing): lower volume_fraction or gap, or raise "
                     "push_passes.")

def is_inside_inclusion(centres):
    """Whether each (x, y, z) point lies in the inclusion. A new shape goes here, in config.check_geometry,
    get_geometry_parameters and get_section_shapes."""
    geometry = get_geometry()
    if geometry["shape"] in random_shape_dimensions:
        # Each point's distance to its nearest inclusion centre, across the periodic cell.
        tree = scipy.spatial.cKDTree(get_random_centres(), boxsize=config.cell_side)
        return tree.query(centres[:, :random_shape_dimensions[geometry["shape"]]])[0] < get_random_radius()
    offsets_from_centre = centres - config.cell_side / 2
    if geometry["shape"] == "laminate":
        return np.abs(offsets_from_centre[:, 0]) < geometry["thickness"] / 2
    if geometry["shape"] == "laminate_z":
        return np.abs(offsets_from_centre[:, 2]) < geometry["thickness"] / 2
    if geometry["shape"] == "sphere":
        return np.sum(offsets_from_centre**2, axis=1) < geometry["radius"]**2
    if geometry["shape"] == "fiber":
        return np.sum(offsets_from_centre[:, :2]**2, axis=1) < geometry["radius"]**2
    raise ValueError(f"Unknown shape {geometry['shape']!r}")

def get_section_shapes():
    """The inclusion's exact cut at mid-thickness, in fractions of the side: circles (x, y, radius) and bands across
    the section (x from, x to), with every periodic image that reaches into the cell."""
    geometry = get_geometry()
    circles, bands = np.empty((0, 3)), np.empty((0, 2))
    if geometry["shape"] == "laminate":
        bands = np.array([[0.5, 0.5]]) + np.array([-0.5, 0.5]) * geometry["thickness"] / config.cell_side
    elif geometry["shape"] == "laminate_z":
        bands = np.array([[0.0, 1.0]])        # the centred layer holds the whole mid-plane
    elif geometry["shape"] in ("fiber", "sphere"):
        circles = np.array([[0.5, 0.5, geometry["radius"] / config.cell_side]])
    else:
        centres = get_random_centres() / config.cell_side
        radius = get_random_radius() / config.cell_side
        if random_shape_dimensions[geometry["shape"]] == 2:
            radii = np.full(len(centres), radius)
        else:
            # A sphere cuts the mid-plane in a circle when its nearest periodic image lies less than its radius away.
            heights = get_periodic_offsets(centres[:, 2] * config.cell_side, config.cell_side / 2) / config.cell_side
            is_cut = np.abs(heights) < radius
            centres, radii = centres[is_cut], np.sqrt(radius**2 - heights[is_cut]**2)
        shifts = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
        images = centres[None, :, :2] + shifts[:, None, :]
        radii = np.broadcast_to(radii, images.shape[:2])
        reaches_cell = np.all((images > -radii[..., None]) & (images < 1 + radii[..., None]), axis=2)
        circles = np.column_stack([images[reaches_cell], radii[reaches_cell]])
    return circles, bands

## ------- Mesh ------- ##

class Mesh(NamedTuple):
    """The elements, each in one partition. Lattices are indexed [z, y, x], x fastest."""
    element_shape: tuple             # elements along [z, y, x]
    partition_shape: tuple           # partitions along [z, y, x]
    element_phase: np.ndarray        # 0 matrix, 1 inclusion
    element_partition: np.ndarray

    @property
    def partition_size(self):
        """A partition's elements along [z, y, x]."""
        return np.array(self.element_shape) // np.array(self.partition_shape)

    @property
    def element_count(self):
        return int(np.prod(self.element_shape))

    @property
    def partition_count(self):
        return int(np.prod(self.partition_shape))

    @property
    def elements_per_partition(self):
        return int(np.prod(self.partition_size))

    @property
    def element_size(self):
        """An element's sides along [z, y, x]."""
        return config.cell_side / np.array(self.element_shape)

    @property
    def element_volume(self):
        size_z, size_y, size_x = self.element_size
        return size_x * size_y * size_z

def get_mesh(elements, partitions):
    """`elements` per side in `partitions` per side, each element's phase from its centre."""
    layers = (1, 1) if is_shape_constant_along_z() else (elements, partitions)
    element_shape, partition_shape = (layers[0], elements, elements), (layers[1], partitions, partitions)
    z, y, x = np.indices(element_shape).reshape(3, -1)
    size = np.array(element_shape) // np.array(partition_shape)
    element_partition = np.ravel_multi_index((z // size[0], y // size[1], x // size[2]), partition_shape)
    side_z, side_y, side_x = config.cell_side / np.array(element_shape)
    centres = np.column_stack([(x + 0.5) * side_x, (y + 0.5) * side_y, (z + 0.5) * side_z])
    return Mesh(element_shape, partition_shape, is_inside_inclusion(centres).astype(int), element_partition)

## ------- Materials ------- ##

class Materials(NamedTuple):
    """Material properties, one row per cluster."""
    phase: np.ndarray                # 0 matrix, 1 inclusion
    L: np.ndarray                    # elastic stiffness, 6 × 6 engineering Voigt
    yield_stress: np.ndarray         # infinite for an elastic phase
    hardening_modulus: np.ndarray

def get_L(elastic_modulus, poisson_ratio):
    """Isotropic elastic stiffness in engineering Voigt notation."""
    lame_lambda   = elastic_modulus * poisson_ratio / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio))
    shear_modulus = elastic_modulus / (2 * (1 + poisson_ratio))
    L = np.zeros((6, 6))
    L[:3, :3] = lame_lambda * np.ones((3, 3)) + 2 * shear_modulus * np.eye(3)
    L[3:, 3:] = shear_modulus * np.eye(3)
    return L

def get_phase_properties(name):
    """"matrix" or "inclusion" in config.py's materials."""
    return config.all_materials[config.materials][name]

def get_matrix_L():
    """L_m, cFFT's reference medium."""
    return get_L(get_phase_properties("matrix")["E"], get_phase_properties("matrix")["poisson"])

def get_inclusion_L():
    return get_L(get_phase_properties("inclusion")["E"], get_phase_properties("inclusion")["poisson"])

def get_value_per_phase(matrix_value, inclusion_value, phase):
    """The matrix's or the inclusion's value for each entry of phase."""
    return np.array([matrix_value, inclusion_value])[phase]

def get_materials(phase):
    """Every cluster's material properties, from its phase."""
    matrix, inclusion = get_phase_properties("matrix"), get_phase_properties("inclusion")
    return Materials(
        phase=phase,
        L=get_value_per_phase(get_matrix_L(), get_inclusion_L(), phase),
        yield_stress=get_value_per_phase(matrix["yield_stress"], inclusion["yield_stress"], phase),
        hardening_modulus=get_value_per_phase(matrix["hardening"], inclusion["hardening"], phase))

## ------- Clusters ------- ##

class Clusters(NamedTuple):
    """A method's clusters, numbered partition by partition. Their volumes differ, so cell averages go through
    average."""
    mesh: Mesh
    materials: Materials               # one row per cluster
    share: np.ndarray                  # each cluster's share of its partition, v(a)
    element_cluster: np.ndarray
    cluster_partition: np.ndarray

    @property
    def cluster_count(self):
        return len(self.share)

    @property
    def partition_count(self):
        return self.cluster_partition[-1] + 1

    @property
    def element_counts(self):
        """Each cluster's elements."""
        return np.bincount(self.element_cluster, minlength=self.cluster_count)

    def average(self, values):
        """The cell average of one value per cluster."""
        weights = self.share.reshape(-1, *[1] * (np.ndim(values) - 1))
        return np.sum(weights * values, axis=0) / self.partition_count

def cluster_by_phase(mesh):
    """Each partition's part in each phase as one cluster, matrix first. Returns every element's cluster."""
    _, element_cluster = np.unique(2 * mesh.element_partition + mesh.element_phase, return_inverse=True)
    return element_cluster

def run_k_means(features, cluster_count, rng):
    """scipy's k-means: each row's label."""
    with warnings.catch_warnings():
        # Empty clusters are dropped by the caller.
        warnings.filterwarnings("ignore", "One of the clusters is empty")
        _, labels = scipy.cluster.vq.kmeans2(features, cluster_count, iter=config.k_means_iterations,
                                             minit=config.k_means_start, rng=rng)
    return labels

def cluster_by_k_means(mesh, element_features, matrix_clusters, inclusion_clusters):
    """Each partition's part in each phase split by k-means on its elements' elastic strain concentration
    (Liu–Bessa–Liu 2016, section 2.2.1), up to the given counts, empty clusters dropped. Returns every element's
    cluster; one cluster per part is cluster_by_phase."""
    rng = np.random.default_rng(config.k_means_seed)
    cluster_counts = (matrix_clusters, inclusion_clusters)
    part_keys = 2 * mesh.element_partition + mesh.element_phase
    part_order = np.argsort(part_keys, kind="stable")
    part_firsts = np.flatnonzero(np.diff(part_keys[part_order], prepend=-1))
    labels = np.zeros(len(element_features), dtype=int)
    for elements in np.split(part_order, part_firsts[1:]):
        features = element_features[elements]
        cluster_count = min(cluster_counts[mesh.element_phase[elements[0]]],
                            len(np.unique(features, axis=0)))
        if cluster_count == 1:
            continue
        labels[elements] = run_k_means(features, cluster_count, rng)
    _, element_cluster = np.unique(part_keys * max(cluster_counts) + labels, return_inverse=True)
    return element_cluster

def get_clusters(mesh, element_cluster):
    """The Clusters of every element's cluster."""
    if mesh.element_phase.min() == mesh.element_phase.max():
        raise ValueError("Every element is the same phase, so the cell is homogeneous: the inclusion is too small or "
                         "too large for this element grid.")
    cluster_count = element_cluster.max() + 1
    phase, cluster_partition = np.zeros(cluster_count, dtype=int), np.zeros(cluster_count, dtype=int)
    phase[element_cluster] = mesh.element_phase
    cluster_partition[element_cluster] = mesh.element_partition
    if np.any(phase[element_cluster] != mesh.element_phase):
        raise ValueError("A cluster holds both phases; every cluster must lie in one phase.")
    if np.any(cluster_partition[element_cluster] != mesh.element_partition):
        raise ValueError("A cluster spans partitions; every cluster must lie in one partition.")
    share = np.bincount(element_cluster) / mesh.elements_per_partition
    return Clusters(mesh, get_materials(phase), share, element_cluster, cluster_partition)

## ------- Memory ------- ##

def get_memory_MB(field):
    """VmRSS (now) or VmHWM (peak since run.reset_peak_memory) of this process."""
    with open("/proc/self/status") as status:
        return int(re.search(rf"{field}:\s+(\d+) kB", status.read()).group(1)) / 1024

## ------- Cache ------- ##

def get_cache_path(kind, parameters):
    """One file per parameter set, named by a hash of every parameter."""
    digest = hashlib.sha256()
    for name in sorted(parameters):
        value = np.asarray(parameters[name])
        digest.update(f"{name}:{value.dtype.str}:{value.shape}:".encode())
        digest.update(value.tobytes())
    return config.cache_folder / f"{kind}_{digest.hexdigest()[:12]}.npz"

def get_cached(kind, parameters, compute):
    """A dict of arrays from its cache file, or from compute() and saved there."""
    cache_path = get_cache_path(kind, parameters)
    if cache_path.exists():
        print(f"{cache_path.name}: loaded from cache.")
        with np.load(cache_path) as cached:
            return {name: cached[name] for name in cached.files}
    print(f"{cache_path.name}: no cache found, computing.")
    arrays = compute()
    config.cache_folder.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **arrays)
    return arrays

def get_geometry_parameters():
    """Every input that sets the geometry, for cache keys. Renaming a key orphans every cache file."""
    geometry = get_geometry()
    parameters = {"domain_side_length": config.cell_side, "inclusion_shape": geometry["shape"]}
    if geometry["shape"] in ("laminate", "laminate_z"):
        parameters["layer_thickness"] = geometry["thickness"]
    elif geometry["shape"] == "random fibers":
        # The centres stand for the count, volume fraction, gap and seed.
        parameters["fiber_radius"] = get_random_radius()
        parameters["fiber_centres"] = get_random_centres()
    elif geometry["shape"] == "random spheres":
        parameters["sphere_radius"] = get_random_radius()
        parameters["sphere_centres"] = get_random_centres()
    else:
        parameters["inclusion_radius"] = geometry["radius"]
    return parameters
