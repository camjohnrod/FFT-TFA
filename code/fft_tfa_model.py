"""FFT-TFA, the method under development (lecture, sections 4–8, equations FT-*).

TFA's material model (one eigenstrain per cluster) with the LS interaction of the matrix, C0 = L_m:
  far field   every partition summarized by its polynomial moments up to `degree`, all at once by one FFT (FT-4);
  near field  the clusters of one partition interact exactly (the corrections, FT-2).
Degree "full" is exact: the clustered LS equation SCA solves. With C0 = L_m a matrix cluster's polarization −L_m μ is
uniform, so the matrix is exact; the inclusion's is taken uniform per cluster.
"""

import itertools
from typing import NamedTuple
import numpy as np
import scipy.sparse

import config
from cell import Clusters, get_matrix_L
from ls_model import apply_on_lattice, get_element_Gamma_columns, to_fourier_blocks
from material import get_algorithmic_stiffness, radial_return
from newton import (Evaluation, Solver, apply_blocks, apply_sparse, assemble_blocks, get_block_indices,
                    get_free_compliance, get_free_strain, solve_by_gmres)

## ------- Polynomials on a Partition ------- ##

def resolve_degree(degree, mesh):
    """degree as a number; "full" spans every function on a partition's elements."""
    return int(np.sum(mesh.partition_size - 1)) if degree == "full" else degree

def get_axis_polynomials(size):
    """Orthonormal polynomials of degree 0 to size − 1 on `size` points, one column each, by the three-term recurrence
    (orthogonalizing monomials instead loses the high degrees to round-off)."""
    positions = (np.arange(size) - (size - 1) / 2) / size
    polynomials = [np.full(size, 1 / np.sqrt(size))]
    for _ in range(size - 1):
        values = positions * polynomials[-1]
        for _ in range(2):
            for polynomial in polynomials:
                values = values - (polynomial @ values) * polynomial
        polynomials.append(values / np.linalg.norm(values))
    return np.column_stack(polynomials)

def get_polynomial_basis(block_shape, degree):
    """Orthonormal polynomials of total degree ≤ degree on a partition's elements, constant first, shape (k_z, k, k, p):
    products of axis polynomials."""
    axes = [axis for axis in range(3) if block_shape[axis] > 1]
    axis_polynomials = [get_axis_polynomials(block_shape[axis]) for axis in axes]
    exponents = sorted((e for e in itertools.product(*[range(min(degree, block_shape[axis] - 1) + 1) for axis in axes])
                        if sum(e) <= degree), key=sum)
    columns = []
    for exponent in exponents:
        values = np.ones(tuple(block_shape))
        for axis, polynomials, power in zip(axes, axis_polynomials, exponent):
            shape = [1, 1, 1]
            shape[axis] = block_shape[axis]
            values = values * polynomials[:, power].reshape(shape)
        columns.append(values.ravel())
    return np.column_stack(columns).reshape(*block_shape, -1)

def get_cluster_moments(clusters, basis):
    """Each polynomial summed over each cluster, clusters × p."""
    block = clusters.mesh.partition_size
    z, y, x = np.unravel_index(np.arange(clusters.mesh.element_count), clusters.mesh.element_shape)
    moments = np.zeros((clusters.cluster_count, basis.shape[-1]))
    np.add.at(moments, clusters.element_cluster, basis[z % block[0], y % block[1], x % block[2]])
    return moments

## ------- Far Field: Moment Kernels (FT-4) ------- ##

def get_moment_kernels(Gamma_column, mesh, basis):
    """For one column of Γ, at every partition offset D, shape (partition lattice, p, p, 6):
      K_ji(D) = Σ_d w_ji(d) Γ(k D + d),   w_ji(d) = Σ_r ψ_j(r) ψ_i(r − d),
    element pairs grouped by their offset d inside their partitions."""
    block, element_shape, partition_shape = mesh.partition_size, mesh.element_shape, mesh.partition_shape
    p = basis.shape[-1]
    # The weights w_ji(d) by FFT, padded to twice the partition (index i is d = i below k, i − 2k above).
    padded_shape = tuple(2 * block)
    transformed = np.fft.rfftn(np.moveaxis(basis, -1, 0), s=padded_shape, axes=(1, 2, 3))
    weights = np.stack([np.fft.irfftn(receiving * np.conj(transformed), s=padded_shape, axes=(1, 2, 3))
                        for receiving in transformed])
    indices = [np.r_[0:size, size + 1:2 * size] for size in block]
    offsets = [np.where(index < size, index, index - 2 * size) for index, size in zip(indices, block)]
    weights = weights[np.ix_(range(p), range(p), *indices)].reshape(p * p, -1)
    kernels = np.zeros((*partition_shape, p, p, 6))
    for D in np.ndindex(*partition_shape):
        Gamma = Gamma_column[np.ix_(*[(block[axis] * D[axis] + offsets[axis]) % element_shape[axis]
                                      for axis in range(3)])]
        kernels[D] = (weights @ Gamma.reshape(-1, 6)).reshape(p, p, 6)
    return kernels

## ------- Near Field: Corrections inside each Partition (FT-2) ------- ##

def get_padded_offsets(size):
    """The offset each index of a window twice a partition across holds: i below size, i − 2 size from size on."""
    indices = np.arange(2 * size)
    return np.where(indices < size, indices, indices - 2 * size)

class PartitionSlots(NamedTuple):
    """Each partition's clusters in slots 0, 1, …, so every partition is handled at once."""
    first_cluster: np.ndarray    # partitions
    occupied: np.ndarray         # partitions × slots
    indicators: np.ndarray       # partitions × slots × [z, y, x]: 1 where the cluster lies
    element_count: np.ndarray    # partitions × slots (1 in an empty slot)
    cluster_slot: np.ndarray     # clusters

def get_partition_slots(clusters):
    """Every partition's clusters in its slots, with their indicators."""
    mesh = clusters.mesh
    block_shape = mesh.partition_size
    partition_count = clusters.partition_count
    clusters_per_partition = np.bincount(clusters.cluster_partition, minlength=partition_count)
    first_cluster = np.cumsum(clusters_per_partition) - clusters_per_partition
    cluster_slot = np.arange(clusters.cluster_count) - first_cluster[clusters.cluster_partition]
    slot_count = clusters_per_partition.max()
    occupied = np.zeros((partition_count, slot_count), dtype=bool)
    occupied[clusters.cluster_partition, cluster_slot] = True
    element_z, element_y, element_x = np.unravel_index(np.arange(mesh.element_count), mesh.element_shape)
    indicators = np.zeros((partition_count, slot_count, *block_shape))
    element_cluster = clusters.element_cluster
    indicators[clusters.cluster_partition[element_cluster], cluster_slot[element_cluster], element_z % block_shape[0],
               element_y % block_shape[1], element_x % block_shape[2]] = 1
    element_count = np.maximum(indicators.sum(axis=(2, 3, 4)), 1)
    return PartitionSlots(first_cluster, occupied, indicators, element_count, cluster_slot)

def get_correction_blocks(clusters, near_Gamma, moments, self_kernels):
    """FT-2: for every pair of clusters in one partition, the exact interaction less the far field's share,
      Γ(a←b) = (1 / n_a) Σ_δ n_ab(δ) Γ(δ)   less   Σ_ji (m_j(a) / n_a) K_ji(0) m_i(b),
    the pair counts n_ab(δ) by cross-correlating the clusters' indicators."""
    block_shape = clusters.mesh.partition_size
    partition_count = clusters.partition_count
    slots = get_partition_slots(clusters)
    slot_count = slots.occupied.shape[1]

    # A batch of partitions at a time, one source slot at a time, to bound memory (fft_tfa_pair_count_elements).
    padded_shape = tuple(2 * block_shape)
    padded_size = int(np.prod(padded_shape))
    batch_size = max(1, config.fft_tfa_pair_count_elements // (slot_count * padded_size))
    exact = np.empty((partition_count, slot_count, slot_count, 6, 6))
    for start in range(0, partition_count, batch_size):
        batch = slice(start, start + batch_size)
        transformed = np.fft.rfftn(slots.indicators[batch], s=padded_shape, axes=(2, 3, 4))
        for source in range(slot_count):
            pair_counts = np.rint(np.fft.irfftn(transformed * np.conj(transformed[:, source:source + 1]),
                                                s=padded_shape, axes=(2, 3, 4)))
            exact[batch, :, source] = (pair_counts.reshape(-1, padded_size) @ near_Gamma.reshape(-1, 36)).reshape(
                -1, slot_count, 6, 6)
    exact /= slots.element_count[:, :, None, None, None]
    slot_moments = np.zeros((partition_count, slot_count, moments.shape[1]))
    slot_moments[clusters.cluster_partition, slots.cluster_slot] = moments
    far = np.einsum('Aaj,Abi,jxiy->Aabxy', slot_moments / slots.element_count[:, :, None], slot_moments, self_kernels)
    pairs = slots.occupied[:, :, None] & slots.occupied[:, None, :]
    partition, receiving_slot, source_slot = np.nonzero(pairs)
    return assemble_blocks((exact - far)[pairs], get_block_indices(slots.first_cluster[partition] + receiving_slot),
                           get_block_indices(slots.first_cluster[partition] + source_slot),
                           (6 * clusters.cluster_count, 6 * clusters.cluster_count))

## ------- Interaction (FT-4, FT-3) ------- ##

class Interaction(NamedTuple):
    """FFT-TFA's operators on its clusters."""
    clusters: Clusters
    matrix_L: np.ndarray                         # C0
    to_moments: scipy.sparse.csr_matrix          # partitions' moments from the clusters' polarizations
    from_moments: scipy.sparse.csr_matrix        # each cluster's average of its partition's polynomial strain
    moment_kernels: np.ndarray                   # one 6p × 6p block per partition-lattice frequency
    correction_blocks: scipy.sparse.bsr_matrix   # FT-2, 6 × 6 blocks
    own_strain_change: np.ndarray                # FT-7's diagonal blocks

def get_own_strain_change(clusters, moments, self_kernels, correction_blocks):
    """FT-7's G_aa, each cluster's strain per unit polarization of itself: the far field's self-term, its own
    correction, less the cell mean (FT-3), less the share of ⟨τ⟩ the corrections remove."""
    own = np.einsum('aj,ai,jxiy->axy', moments / clusters.element_counts[:, None], moments, self_kernels)
    weights = clusters.share / clusters.partition_count
    block_rows = np.repeat(np.arange(clusters.cluster_count), np.diff(correction_blocks.indptr))
    block_columns = correction_blocks.indices
    on_diagonal = block_rows == block_columns
    np.add.at(own, block_rows[on_diagonal], correction_blocks.data[on_diagonal])
    column_mean = np.zeros((clusters.cluster_count, 6, 6))
    np.add.at(column_mean, block_columns, weights[block_rows][:, None, None] * correction_blocks.data)
    row_sums = np.zeros((clusters.cluster_count, 6, 6))
    np.add.at(row_sums, block_rows, correction_blocks.data)
    mean_row_sum = np.einsum('q,qij->ij', weights, row_sums)
    return own - column_mean - weights[:, None, None] * (row_sums - mean_row_sum)

def get_interaction(clusters, degree):
    """FFT-TFA's operators, each partition summarized up to `degree` (a number, or "full")."""
    mesh = clusters.mesh
    matrix_L = get_matrix_L()
    element_shape, block = mesh.element_shape, mesh.partition_size
    basis = get_polynomial_basis(block, resolve_degree(degree, mesh))
    p = basis.shape[-1]
    # Γ one column at a time (whole, it would be the largest array): all offsets for the kernels, the near ones for
    # the corrections.
    kernels = np.zeros((*mesh.partition_shape, p, p, 6, 6))
    near_Gamma = np.zeros((*(2 * block), 6, 6))
    near_offsets = np.ix_(*[get_padded_offsets(size) % count for size, count in zip(block, element_shape)])
    for column, Gamma_column in enumerate(get_element_Gamma_columns(element_shape, matrix_L)):
        Gamma_column = Gamma_column.reshape(*element_shape, 6)
        kernels[..., column] = get_moment_kernels(Gamma_column, mesh, basis)
        near_Gamma[..., column] = Gamma_column[near_offsets]
    # (partition lattice, p, 6, p, 6): receiving polynomial and strain, source polynomial and polarization.
    kernels = kernels.transpose(0, 1, 2, 3, 5, 4, 6)
    self_kernels = kernels[0, 0, 0]
    moment_kernels = to_fourier_blocks(kernels.reshape(-1, 6 * p), mesh.partition_shape)

    moments = get_cluster_moments(clusters, basis)
    element_counts = clusters.element_counts
    rows = (clusters.cluster_partition[:, None] * p + np.arange(p)).ravel()
    columns = np.repeat(np.arange(clusters.cluster_count), p)
    shape = (p * clusters.partition_count, clusters.cluster_count)
    to_moments = scipy.sparse.csr_matrix((moments.ravel(), (rows, columns)), shape=shape)
    from_moments = scipy.sparse.csr_matrix(((moments / element_counts[:, None]).ravel(), (columns, rows)),
                                           shape=shape[::-1])

    correction_blocks = get_correction_blocks(clusters, near_Gamma, moments, self_kernels).tobsr(blocksize=(6, 6))
    return Interaction(clusters, matrix_L, to_moments, from_moments, moment_kernels, correction_blocks,
                       get_own_strain_change(clusters, moments, self_kernels, correction_blocks))

def get_strain_change(interaction, polarization):
    """FT-4 with FT-3: the far field by FFT on the moments, plus the corrections on τ − ⟨τ⟩ (a uniform polarization
    causes no strain), less the cell mean."""
    clusters = interaction.clusters
    partition_moments = (interaction.to_moments @ polarization).reshape(clusters.partition_count, -1)
    far = interaction.from_moments @ apply_on_lattice(interaction.moment_kernels, partition_moments).reshape(-1, 6)
    near = apply_sparse(interaction.correction_blocks, polarization - clusters.average(polarization))
    change = far + near
    return change - clusters.average(change)

## ------- Solver (FT-5, FT-6) ------- ##

class FFTTFASolver(Solver):
    """FFT-TFA: Newton–GMRES on the cluster strains; its residual is already in matrix units (FT-5)."""
    def __init__(self, clusters, degree):
        super().__init__(clusters, clusters.cluster_count)
        self.interaction = get_interaction(clusters, degree)
        self.free_compliance = get_free_compliance(self.interaction.matrix_L, self.stress_free)

    def evaluate(self, strain, macro_strain, plastic_history):
        """FT-5: r = ε − ε̄ + Γ τ, with τ_a = (L_a − C0) ε_a − L_a μ_a (FT-1)."""
        materials, C0 = self.clusters.materials, self.interaction.matrix_L
        plastic_state, stress = radial_return(strain, materials, plastic_history)
        polarization = apply_blocks(materials.L - C0, strain) - apply_blocks(materials.L, plastic_state.plastic_strain)
        free_strain = get_free_strain(self.free_compliance, C0, self.clusters.average(polarization), macro_strain)
        residual = strain - macro_strain - free_strain + get_strain_change(self.interaction, polarization)
        return Evaluation(strain, plastic_state, stress, residual)

    def get_newton_correction(self, current, plastic_history):
        """FT-6: J v = v + Γ (T v), T = L_t − C0, by GMRES with block-Jacobi (FT-7)."""
        interaction, clusters, free_compliance = self.interaction, self.clusters, self.free_compliance
        T = get_algorithmic_stiffness(current.strain, clusters.materials, plastic_history) - interaction.matrix_L

        def apply_jacobian(vector):
            polarization_change = apply_blocks(T, vector)
            return (vector + free_compliance @ clusters.average(polarization_change)
                    + get_strain_change(interaction, polarization_change))

        # FT-7: J_aa = I + G_aa T_a, with the cluster's share of the free compliance (SF-2).
        cell_share = (clusters.share / clusters.partition_count)[:, None, None]
        inverse_blocks = np.linalg.inv(np.eye(6) + (interaction.own_strain_change + cell_share * free_compliance) @ T)
        return solve_by_gmres(apply_jacobian, current.residual,
                              apply_preconditioner=lambda vector: apply_blocks(inverse_blocks, vector))
