"""The material law: J2 plasticity with linear isotropic hardening, for every cluster at once (lecture, appendix A).

radial_return gives each cluster's stress and plastic strain μ, its eigenstrain: σ = L (ε − μ). Newton also needs
H_μ = ∂μ/∂ε, which gives the algorithmic stiffness L_t = L (I − H_μ). Rows of 6 Voigt components (11, 22, 33, 12, 23,
13), shears as engineering shear γ = 2ε, one row per cluster.
"""

from typing import NamedTuple
import numpy as np

## ------- Plastic History ------- ##

class PlasticState(NamedTuple):
    """Every cluster's plastic history: accepted at the last load step (z_n of ML-1), or a candidate."""
    plastic_strain: np.ndarray                # clusters × 6: the eigenstrain μ
    accumulated_plastic_strain: np.ndarray    # clusters: sets the hardening

def get_unloaded_plastic_state(cluster_count):
    """No plastic strain anywhere."""
    return PlasticState(np.zeros((cluster_count, 6)), np.zeros(cluster_count))

def get_yielding_clusters(plastic_state, plastic_history):
    """The clusters whose accumulated plastic strain grew beyond the accepted history."""
    return plastic_state.accumulated_plastic_strain > plastic_history.accumulated_plastic_strain

## ------- Stress Measures ------- ##

volumetric_direction = np.array([1, 1, 1, 0, 0, 0])

deviatoric_projector = np.zeros((6, 6))
deviatoric_projector[:3, :3] = np.eye(3) - np.ones((3, 3)) / 3
deviatoric_projector[3:, 3:] = np.eye(3)

def get_deviatoric_stress(stress):
    """Each stress less its mean."""
    return stress @ deviatoric_projector.T

def get_equivalent_stress(deviatoric_stress):
    """√(3/2 s:s), shears counted twice in s:s."""
    return np.sqrt(1.5 * np.sum(deviatoric_stress[..., :3]**2, axis=-1)
                   + 3 * np.sum(deviatoric_stress[..., 3:]**2, axis=-1))

def get_von_mises_stress(stress):
    """The von Mises stress of each stress."""
    return get_equivalent_stress(get_deviatoric_stress(stress))

def get_flow_stress(materials, accumulated_plastic_strain):
    """σ_y + H p."""
    return materials.yield_stress + materials.hardening_modulus * accumulated_plastic_strain

## ------- Radial Return ------- ##

class TrialState(NamedTuple):
    """The stress if the step were elastic, and how far beyond yield it lies."""
    stress: np.ndarray
    mean_stress: np.ndarray
    deviatoric_stress: np.ndarray
    equivalent_stress: np.ndarray
    yield_function: np.ndarray        # positive where the cluster yields
    plastic_multiplier: np.ndarray    # Δp, back to the yield surface

def get_trial_state(strain, materials, plastic_history):
    """The elastic trial stress L (ε − μ_n), and where it lies beyond yield, Δp = f / (3G + H)."""
    stress = np.einsum('pij,pj->pi', materials.L, strain - plastic_history.plastic_strain)
    mean_stress = np.sum(stress[:, :3], axis=1) / 3
    deviatoric_stress = stress - np.outer(mean_stress, volumetric_direction)
    equivalent_stress = get_equivalent_stress(deviatoric_stress)
    yield_function = equivalent_stress - get_flow_stress(materials,
                                                         plastic_history.accumulated_plastic_strain)
    shear_modulus = materials.L[:, 3, 3]
    plastic_multiplier = np.maximum(yield_function, 0) / (3 * shear_modulus + materials.hardening_modulus)
    return TrialState(stress, mean_stress, deviatoric_stress, equivalent_stress, yield_function, plastic_multiplier)

def get_flow_direction(deviatoric_stress, equivalent_stress):
    """n = 3/2 s / σ_eq, shears doubled (engineering Voigt)."""
    flow_direction = np.zeros_like(deviatoric_stress)
    flow_direction[:, :3] = 1.5 * deviatoric_stress[:, :3] / equivalent_stress[:, None]
    flow_direction[:, 3:] = 3 * deviatoric_stress[:, 3:] / equivalent_stress[:, None]
    return flow_direction

def radial_return(strain, materials, plastic_history):
    """ML-1: every cluster's plastic state and stress. Yielding clusters flow by Δp n, and their deviatoric stress
    shrinks radially back onto the yield surface."""
    trial = get_trial_state(strain, materials, plastic_history)

    plastic_strain = plastic_history.plastic_strain.copy()
    accumulated_plastic_strain = plastic_history.accumulated_plastic_strain.copy()
    stress = trial.stress.copy()

    yielding = trial.yield_function > 0
    yielding_deviatoric_stress = trial.deviatoric_stress[yielding]
    yielding_equivalent_stress = trial.equivalent_stress[yielding]
    shear_modulus = materials.L[yielding, 3, 3]
    plastic_multiplier = trial.plastic_multiplier[yielding]

    flow_direction = get_flow_direction(yielding_deviatoric_stress, yielding_equivalent_stress)
    plastic_strain[yielding] += plastic_multiplier[:, None] * flow_direction
    accumulated_plastic_strain[yielding] += plastic_multiplier

    deviatoric_scaling = 1 - 3 * shear_modulus * plastic_multiplier / yielding_equivalent_stress
    corrected_deviatoric_stress = deviatoric_scaling[:, None] * yielding_deviatoric_stress
    stress[yielding] = np.outer(trial.mean_stress[yielding], volumetric_direction) + corrected_deviatoric_stress

    return PlasticState(plastic_strain, accumulated_plastic_strain), stress

## ------- Derivatives for Newton ------- ##

def get_eigenstrain_sensitivity(strain, materials, plastic_history):
    """ML-2: H_μ = ∂μ/∂ε per cluster, zero where elastic. A radial part (along the flow) and a rotational one (across
    it, turning the flow direction)."""
    trial = get_trial_state(strain, materials, plastic_history)

    sensitivity = np.zeros((len(strain), 6, 6))

    yielding = trial.yield_function > 0
    yielding_deviatoric_stress = trial.deviatoric_stress[yielding]
    yielding_equivalent_stress = trial.equivalent_stress[yielding]
    shear_modulus = materials.L[yielding, 3, 3]
    hardening_modulus = materials.hardening_modulus[yielding]
    plastic_multiplier = trial.plastic_multiplier[yielding]

    flow_direction = get_flow_direction(yielding_deviatoric_stress, yielding_equivalent_stress)
    normalized_deviatoric_stress = yielding_deviatoric_stress / yielding_equivalent_stress[:, None]
    flow_projector = np.einsum('pi,pj->pij', flow_direction, normalized_deviatoric_stress)

    radial_sensitivity = 3 * shear_modulus / (3 * shear_modulus + hardening_modulus)
    rotational_sensitivity = 3 * shear_modulus * plastic_multiplier / yielding_equivalent_stress

    sensitivity[yielding] = (radial_sensitivity[:, None, None] * flow_projector
                             + rotational_sensitivity[:, None, None] * (deviatoric_projector - flow_projector))
    return sensitivity

def get_algorithmic_stiffness(strain, materials, plastic_history):
    """L_t = L (I − H_μ), consistent with the radial return."""
    return materials.L @ (np.eye(6) - get_eigenstrain_sensitivity(strain, materials, plastic_history))
