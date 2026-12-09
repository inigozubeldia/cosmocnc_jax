from cobaya.theories.classy import classy
from copy import deepcopy
from typing import NamedTuple, Sequence, Union, Optional
from cobaya.tools import load_module
import logging
import os
import numpy as np
from .utils import *

# Complete list of cnc_params this Cobaya theory passes to cnc.cnc_params.
# Every key here MUST be a declared class attribute of `cnc` below, and the
# Cobaya YAML is expected to pin every one of them explicitly (from the calling
# analysis' baseline configuration). Keeping this list complete is what
# guarantees no parameter is silently dropped: if a cnc_param is added to
# cosmocnc_jax/params.py, add it here (and declare it below) too.
_CNC_PARAM_KEYS = (
    # paths
    "survey_sr", "survey_cat",
    # cores / parallelism
    "number_cores_hmf", "number_cores_abundance", "number_cores_data",
    "number_cores_stacked", "parallelise_type",
    # precision
    "n_points", "n_obs_select", "n_z", "n_points_data_lik", "sigma_mass_prior",
    "downsample_hmf_bc", "bc_hmf_z_interp", "padding_fraction", "pad_abundance", "bc_chunk_size", "abundance_patch_threads", "bc_cluster_threads", "parallel_abundance_and_data", "bc_sparse_sets",
    "nd_convolution_mode",
    "obs_select_conv_direct", "obs_select_conv_chunk",   # [direct-conv 2026-08-27]
    "mass_dep_scatter",   # [mass-dep scatter 2026-08-29] gated sigma(M, z) layer-0 scatter
    "xdep_abundance_fast", "xdep_abundance_src_bin", "xdep_abundance_out_stride", "xdep_abundance_tol", "xdep_abundance_refine", "xdep_abundance_chunk", "bc_xdep_2obs_mass_stride",
    # observables / catalogue
    "load_catalogue", "precompute_cnc_quantities_catalogue", "likelihood_type",
    "obs_select", "observables", "observables_mass_estimation", "n_points_mass_estimation",
    "mass_estimation_full_range", "cluster_catalogue",
    "data_lik_from_abundance", "data_lik_type", "abundance_integral_type",
    "compute_abundance_matrix", "catalogue_params", "apply_obs_cutoff",
    "delta_m_with_ref",   # NB: get_masses handled separately (Cobaya reserves get_*)
    # ranges
    "obs_select_min", "obs_select_max", "z_min", "z_max",
    # cosmology / hmf
    "cosmology_tool", "camb_accuracy_boost", "camb_pk_var",   # camb_*: cosmology_tool="camb" only (2026-09-04)
    "emulator_primordial_rescaling", "emulator_primordial_lnAs_ref", "emulator_primordial_ns_ref",
    "M_min", "M_max", "M_min_extended", "M_min_cutoff",
    "hmf_calc", "hmf_type", "mass_definition", "hmf_type_deriv", "fft_mode",
    "hmf_calibration_modes_file",   # optional modes of a perturbation of the Tinker08 mass function; None = off
    "power_spectrum_type", "cosmo_amplitude_parameter", "cosmo_param_density",
    "scalrel_type_deriv", "sigma_scatter_min", "interp_tinker", "Hubble_parameter",
    "cosmo_model", "class_sz_ndim_masses", "class_sz_concentration_parameter",
    "class_sz_output", "class_sz_hmf", "class_sz_use_m500c_in_ym_relation",
    "class_sz_use_m200c_in_ym_relation", "refresh_mass_conversion_grid",
    # redshift errors
    "z_errors", "n_z_error_integral", "z_error_sigma_integral_range",
    "z_error_min", "z_bounds", "convolve_nz", "sigma_nz",
    # false detections
    "non_validated_clusters",
    # binned likelihood
    "binned_lik_type", "bins_edges_z", "bins_edges_obs_select",
    # stacked likelihood
    "stacked_likelihood", "stacked_data", "compute_stacked_cov", "stacked_full_cov",
    # alternative calibration likelihood
    "likelihood_cal_alt", "observables_cal_alt",
    # simulator
    "cov_constant", "observable_vectorised", "observable_vector",
    # SZ matched filter (also mirrored into scal_rel_params in calculate())
    "dof", "q_cutoff",
    "q_true_cutoff",   # [2026-08-28] alternative truncation variable (pre-dof q_true); None = legacy q_cutoff
    "q_mean_cutoff",   # [2026-08-28] PRE-INTRINSIC-SCATTER truncation on the mean q-bar; None = OFF
    # priors / verbose
    "priors", "theta_mc_prior", "cosmocnc_verbose",
)

# ---------------------------------------------------------------------------
# Every sampled/fixed parameter name that calculate() knows how to consume
# (the assign_parameter_value targets below, plus H0 which maps to h).
# These MUST be advertised via get_can_support_params(): cobaya's parameter
# assignment (model.py:_assign_params, branch 6) routes a parameter to EVERY
# component that supports it — but an agnostic component (this class, via the
# classy base) only receives parameters NO other component claims. On
# 2026-07-07 this silently starved the theory of the 10 b_wl_*/s_wl_* and 3
# *_beta_generic nuisances (claimed exclusively by the joint_gaussian_prior
# likelihoods via get_requirements): every chain ran the cluster likelihood
# with them FROZEN at library defaults while cobaya sampled them against
# their Gaussian priors alone. The same mechanism would freeze the ENTIRE
# COSMOLOGY if any so_cmb_prior_*/desi_prior_* likelihood (which claim
# cosmological parameters) were combined with this theory.
# KEEP IN SYNC with the assign_parameter_value calls in calculate(): any
# parameter assigned there must appear here, or a prior likelihood that
# claims it will silently freeze it again.
# ---------------------------------------------------------------------------
_COSMO_INPUT_PARAMS = (
    "H0", "h", "A_s", "sigma_8", "n_s", "m_nu",
    "Ob0", "Ob0h2", "Oc0h2", "Om0", "Onu0", "Onu0h2",
    "tau_reio", "w0",
)
_SR_INPUT_PARAMS = (
    # SZ matched-filter S/N scaling relation
    "A_szifi", "alpha_szifi", "sigma_lnq_szifi", "beta_szifi", "bias_sz",
    "corr_lnq_wl",   # [2026-08-12] SZ-lnq x WL-lnM layer-0 scatter correlation
    "alpha2_szifi",  # [2026-08-18] running of the SZ mass exponent
    "beta2_szifi",   # [2026-08-18] running of the SZ E(z) exponent
    "gamma_z_szifi", # [2026-08-18] z-running of sigma_lnq
    "sigma_lnq_m_szifi", # [2026-08-29] mass-running of sigma_lnq
    "dalpha_szifi",  # [2026-08-19] faint-end slope offset (broken power law)
    "dbeta_szifi",   # low-redshift E(z)-exponent offset (broken redshift evolution)
    # size-dependent amplitude of the observed S/N (response of the matched-filter finder),
    # defined by the survey file; absent from a run = not applied
    "resp_a0_szifi", "resp_a1_szifi", "resp_a2_szifi", "resp_as_szifi",
    "resp_dof1_szifi",  # size dependence of the dof term of the observed S/N, defined by the survey file
    "q_cutoff",      # [2026-08-27] selection cutoff as a sampled nuisance; when not
                     # sampled, calculate() falls back to the cnc_params mirror
    "dof",           # [2026-08-27] same, for optional dof-marginalization variants
    "q_true_cutoff", # [2026-08-28] pre-dof truncation variable as a sampled nuisance
    "q_mean_cutoff", # [2026-08-28] pre-intrinsic-scatter (mean) truncation as a sampled nuisance
    # weak-lensing 10-parameter calibration (mass slopes + per-z-bin bias/scatter amplitudes)
    "b_wl_m", "s_wl_m", "b_wl_0", "b_wl_1", "b_wl_2", "b_wl_3",
    "s_wl_0", "s_wl_1", "s_wl_2", "s_wl_3",
    # weak-lensing PCA-score calibration nuisances: the survey file's alternative WL
    # calibration model (scores on the calibration's principal modes, up to 5 per profile)
    "b_wl_pc1", "b_wl_pc2", "b_wl_pc3", "b_wl_pc4", "b_wl_pc5",
    "s_wl_pc1", "s_wl_pc2", "s_wl_pc3", "s_wl_pc4", "s_wl_pc5",
    # CMB-lensing bias nuisances
    "a_beta_generic", "alpha_beta_generic", "beta_beta_generic",
    "cmblensing_bias_simple",
    # amplitudes of the optional mass-function modes (cnc_params["hmf_calibration_modes_file"])
) + tuple(f"hmf_mode_amp_{_k}" for _k in range(1, 21)) + (
    # Planck MMF legacy
    "alpha", "log10_Y_star", "bias_cmblens", "sigma_lnq", "sigma_lnp",
    "corr_lnq_lnp", "a_lens",
    # SPT / ACT legacy
    "A_sz", "B_sz", "C_sz", "A_x", "B_x", "C_x", "dlnMg_dlnr",
    "sigma_lnYx", "corr_xi_Yx", "corr_xi_WL", "corr_Yx_WL",
    "WLbias", "WLscatter", "HSTbias", "HSTscatterLSS",
    "MegacamBias", "MegacamScatterLSS", "SZmPivot",
)


# ---------------------------------------------------------------------------
# Weak-lensing calibration model switch. A survey file may implement more than one
# WL calibration model, selected by cnc_params["catalogue_params"]["wl_calibration_model"]:
#   "zbin" (default): mass slopes + per-z-bin amplitudes (b_wl_0..3, s_wl_0..3)
#   "pca":            mass slopes + PCA scores (b_wl_pc*, s_wl_pc*)
# The amplitudes are inert under "pca" and the scores under "zbin": a run config whose
# WL parameter set does not match the model would sample inert parameters against
# their prior while the calibration stays frozen at its defaults, silently. Such
# configs are refused at model construction (initialize_with_params, i.e. once the
# input parameters have been assigned to this theory).
# ---------------------------------------------------------------------------
_WL_ZBIN_AMPLITUDES = ("b_wl_0", "b_wl_1", "b_wl_2", "b_wl_3",
                       "s_wl_0", "s_wl_1", "s_wl_2", "s_wl_3")
_WL_PCA_SCORES = ("b_wl_pc1", "b_wl_pc2", "b_wl_pc3", "b_wl_pc4", "b_wl_pc5",
                  "s_wl_pc1", "s_wl_pc2", "s_wl_pc3", "s_wl_pc4", "s_wl_pc5")


def check_hmf_mode_param_set(n_modes, input_params):
    """Raise if the run's mass-function mode amplitudes do not match the modes file: with a file of n modes, the n
    amplitudes hmf_mode_amp_1..n must all be in the run (an absent one would stay at 0, silently); amplitudes beyond n,
    or any amplitude without a file, would be sampled against their prior with no effect."""
    names = [p for p in input_params if p.startswith("hmf_mode_amp_")]
    need = {f"hmf_mode_amp_{k}" for k in range(1, n_modes + 1)}
    missing = sorted(need - set(names)); extra = sorted(set(names) - need)
    if missing or extra:
        raise ValueError(f"hmf_calibration_modes_file gives {n_modes} mass-function modes, but the run config's amplitudes do "
                         f"not match: missing {missing}, without effect {extra}.")


def check_wl_calibration_param_set(cnc_params, input_params):
    """Raise if the run's WL parameters include ones the selected WL calibration model ignores."""
    model = (cnc_params.get("catalogue_params") or {}).get("wl_calibration_model", "zbin")
    inert = _WL_ZBIN_AMPLITUDES if model == "pca" else _WL_PCA_SCORES
    bad = sorted(set(input_params) & set(inert))
    if bad:
        raise ValueError(
            f"wl_calibration_model = {model!r} but the run config defines the WL parameters "
            f"{bad}, which that model does not use (per-z-bin amplitudes belong to 'zbin', "
            "PCA scores to 'pca'): remove them and their prior from the run config, or "
            "switch the model.")


class cnc(classy):

    survey_sr : Optional[str] =  "none"
    survey_cat: Optional[str] =  "none"
    # Names of additional scaling-relation parameters, supplied by the run configuration,
    # to route from the sampler into scal_rel_params (for survey files whose parameters
    # are not in the built-in list). Each is passed through unchanged if present in the run.
    extra_scal_rel_params : Optional[list] = None
    # optional modes of a multiplicative perturbation of the Tinker08 mass function (see cosmocnc_jax.hmf); None = off
    hmf_calibration_modes_file : Optional[str] = None
    number_cores_hmf : Optional[str] = 8
    number_cores_abundance : Optional[str] = 8
    number_cores_data : Optional[str] = 8
    number_cores_stacked : Optional[str] = 8
    parallelise_type : Optional[str] = "patch" #"patch" or "redshift"

    #Precision parameters

    n_points : Optional[str] = 2048*2 #number of points in which the mass function at each redshift (and all the convolutions) is evaluated
    n_obs_select : Optional[str] =  2048*2 #Deprecated
    n_z : Optional[str] =  50
    downsample_hmf_bc: Optional[str] = 1
    bc_hmf_z_interp: Optional[str] = "linear"   # per-cluster redshift interpolation of the HMF matrix: "linear" | "log" (see cnc._build_jit_functions)

    n_points_data_lik : Optional[str] =  128 #number of points for the computation of the cluster data part of the likelihood
    sigma_mass_prior : Optional[str] =  5.



    #Observables and catalogue

    likelihood_type : Optional[str] =  "unbinned" #"unbinned", "binned", or "extreme_value"
    obs_select : Optional[str] =  "q_mmf3_mean" #"q_mmf3_mean",
    observables : Optional[str] =  [["q_mmf3_mean","p_zc19"]]
#    "observables": [["q_mmf3_mean"]],
    observables_mass_estimation : Optional[str] =  None   # None = the correlation sets of "observables"; see cnc.get_masses
    n_points_mass_estimation : Optional[int] = None
    mass_estimation_full_range : Optional[bool] = False
    cluster_catalogue :Optional[str] =  "zc19_simulated_12"
    #"cluster_catalogue":"zc19_simulated_12",#"Planck_MMF3_cosmo",
    #"cluster_catalogue":"q_mlens_simulated",
    data_lik_from_abundance :Optional[str] =  True #if True, and if the only observable is the selection observable,
    compute_abundance_matrix: Optional[str] = False
    apply_obs_cutoff: Optional[str] = False
    catalogue_params = {"downsample":True}
    data_lik_type: Optional[str] = "backward_convolutional"
    abundance_integral_type: Optional[str] = "fft" #fft or direct
    delta_m_with_ref: Optional[str] = False
    Hubble_parameter: Optional[str] = "h"
    sigma_scatter_min: Optional[str] = 1e-5

    cosmo_param_density: Optional[str] = "critical"
    #Range of abundance observables

    obs_select_min : Optional[str] =  6.
    obs_select_max : Optional[str] =  100.
    z_min : Optional[str] =  0.01
    z_max : Optional[str] =  1.01

    #hmf parameters

    cosmology_tool:  Optional[str] = "classy_sz_jax"
    camb_accuracy_boost: Optional[str] = 1.0        # cosmology_tool="camb" only
    camb_pk_var: Optional[str] = "delta_tot"        # cosmology_tool="camb" only
    emulator_primordial_rescaling: Optional[str] = False   # classy_sz_jax: emulators at a reference (A_s, n_s), P(k) rescaled analytically
    emulator_primordial_lnAs_ref: Optional[str] = 3.0
    emulator_primordial_ns_ref: Optional[str] = 0.96
    M_min : Optional[str] =  1e13
    M_max : Optional[str] =  1e16
    hmf_calc : Optional[str] =  "cnc" #"cnc", "hmf", or "MiraTitan"
    hmf_type : Optional[str] =  "Tinker08"
    mass_definition : Optional[str] =  "500c"
    hmf_type_deriv : Optional[str] =  "numerical" #"analytical" or "numerical"
    fft_mode : Optional[str] = "auto" #"exact"|"tpu"|"tpu_direct"|"auto"; tpu: FFT-free sigma + c64 conv; tpu_direct: + searchsorted-free abundance interps
    power_spectrum_type : Optional[str] =  "cosmopower"
    cosmo_amplitude_parameter : Optional[str] =  "sigma_8" #"sigma_8" or "A_s"
    scalrel_type_deriv : Optional[str] =  "analytical" #"analytical" or "numerical"
    # Whole evaluation as ONE compiled function (cluster_number_counts.build_compiled_log_lik). Off by default.
    # Built at the first evaluation of each process, after an ordinary evaluation of the same point, and
    # checked against it (see _calculate_compiled). Requires a survey file whose per-evaluation methods accept traced values.
    compiled_log_lik : Optional[bool] = False
    compiled_log_lik_check_tol : Optional[float] = 1e-6
    interp_tinker : Optional[str] =  "linear" #"analytical" or "numerical"
    padding_fraction : Optional[str] =  0.

    #Stacked parameters

    stacked_likelihood: Optional[str] = False,
    stacked_data: Optional[str] = ["p_zc19_stacked"]
    compute_stacked_cov: Optional[str] = True
    stacked_full_cov: Optional[str] = False    # full (off-diagonal) theory covariance of vector stacked observables; see cnc.get_log_lik_stacked

    likelihood_cal_alt: Optional[str] = False
    observables_cal_alt: Optional[str] = ["p_zc19"]

    #Redshift errors parameters

    z_errors: Optional[str] =  False
    n_z_error_integral: Optional[str] =  5
    z_error_sigma_integral_range: Optional[str] =  3
    z_error_min: Optional[str] =  1e-2 #minimum z std for which an integral over redshift in the cluster data term is performed (if "z_errors" = True)


    #Only if binned likelihood is computed

    binned_lik_type:Optional[str] =  "z_and_obs_select" #can be "obs_select", "z", or "z_and_obs_select"
    bins_edges_z: Optional[str] =  np.linspace(0.01,1.8,20)
    bins_edges_obs_select: Optional[str] =  np.exp(np.linspace(np.log(5.),np.log(60),12))

    #Priors

    priors: Optional[str] =  False
    theta_mc_prior: Optional[str] =  False

    # mass pivot for spt-style lkl:
    SZmPivot: Optional[str] = 3e14

    # scaling relation parameter:
    dof: Optional[str] = 0
    q_cutoff: Optional[str] = 0
    q_true_cutoff: Optional[float] = None   # [2026-08-28] pre-dof truncation; supersedes q_cutoff when set
    q_mean_cutoff: Optional[float] = None   # [2026-08-28] pre-intrinsic-scatter (mean) truncation; None = OFF

    # class_sz parameters
    cosmo_model: Optional[str] = "lcdm"
   # class_sz_ndim_redshifts: Optional[str] = 500
    class_sz_ndim_masses: Optional[str] = 100
    class_sz_concentration_parameter: Optional[str] = "B13"
    class_sz_hmf: Optional[str] = "T08M500c"
    class_sz_output: Optional[str] = "m500c_to_m200c"
    class_sz_use_m500c_in_ym_relation: Optional[int] = 1
    class_sz_use_m200c_in_ym_relation: Optional[int] = 0

    # Additional cnc_params (declared so they can be pinned from the YAML and
    # passed through to cnc.cnc_params; defaults below mirror the GENERIC
    # cosmocnc_jax/params.py -- this is a shared library file, so it must not
    # bake in analysis-specific values. The YAML is expected to set ALL cnc_params
    # explicitly from the calling analysis' baseline configuration.)
    # (n_z_error_integral / z_error_* / stacked_data / compute_stacked_cov are
    #  already declared above; not repeated here.)
    pad_abundance: Optional[bool] = False
    # [direct-conv 2026-08-27] gated final-layer direct-quadrature convolution (default OFF)
    obs_select_conv_direct: Optional[bool] = False
    obs_select_conv_chunk: Optional[int] = 128
    # [mass-dep scatter 2026-08-29] gated layer-0 sigma(M, z) via explicit quadrature (default OFF)
    mass_dep_scatter: Optional[bool] = False
    # reduced-cost abundance layer-0 integral for x-dependent scatter (default OFF)
    xdep_abundance_fast: Optional[bool] = False
    xdep_abundance_src_bin: Optional[int] = 8
    xdep_abundance_out_stride: Optional[int] = 1
    xdep_abundance_tol: Optional[float] = 1e-7
    xdep_abundance_refine: Optional[list] = None
    xdep_abundance_chunk: Optional[int] = 64
    bc_xdep_2obs_mass_stride: Optional[int] = 1
    bc_chunk_size: Optional[int] = 2000
    abundance_patch_threads: Optional[int] = 1
    bc_cluster_threads: Optional[int] = 1
    bc_sparse_sets: Optional[bool] = False
    parallel_abundance_and_data: Optional[bool] = False
    nd_convolution_mode: Optional[str] = "linear"
    load_catalogue: Optional[bool] = True
    precompute_cnc_quantities_catalogue: Optional[bool] = True
    # `compute_masses` is the Cobaya-facing name for cnc_params["get_masses"];
    # it is mapped in initialize(). Renamed because Cobaya reserves the get_*
    # prefix for provider methods, so a literal `get_masses` option breaks
    # component introspection (getfullargspec on a bool).
    compute_masses: Optional[bool] = False
    M_min_extended: Optional[float] = None
    M_min_cutoff: Optional[float] = None
    z_bounds: Optional[bool] = False
    convolve_nz: Optional[bool] = False
    sigma_nz: Optional[float] = 0.
    non_validated_clusters: Optional[bool] = False
    refresh_mass_conversion_grid: Optional[bool] = False
    cov_constant: Optional[dict] = None
    observable_vectorised: Optional[object] = True
    observable_vector: Optional[object] = False

    # verbose parameter
    cosmocnc_verbose: Optional[str] = "none"


    def initialize(self):

        """Importing cnc from the correct path, if given, and if not, globally."""
        # this line is just for wrapping into cobaya.
        # cnc is fully independent from classy.
        self.classy_module = self.is_installed()

        from cosmocnc_jax import cluster_number_counts

        self.cnc = cluster_number_counts()
        set_verbosity(self.cnc.cnc_params["cosmocnc_verbose"])
        self.logger = logging.getLogger(__name__)
        self.cnc.cnc_params["cosmology_tool"] = self.cosmology_tool
        self.cnc.cnc_params["number_cores_abundance"] = self.number_cores_abundance
        self.cnc.cnc_params["number_cores_hmf"] = self.number_cores_hmf
        self.cnc.cnc_params["number_cores_data"] = self.number_cores_data
        self.cnc.cnc_params["number_cores_stacked"] = self.number_cores_stacked
        self.cnc.cnc_params["parallelise_type"] = self.parallelise_type # "redshift", #"patch" or "redshift"
        self.cnc.cnc_params["survey_sr"] = self.survey_sr
        self.cnc.cnc_params["survey_cat"] = self.survey_cat

        #Precision parameters

        self.cnc.cnc_params["n_points"] = int(self.n_points) # 2**13, #number of points in which the mass function at each redshift (and all the convolutions) is evaluated
        self.cnc.cnc_params["n_obs_select"] = int(self.n_obs_select) # 2**13, #Deprecated
        self.cnc.cnc_params["n_z"] = int(self.n_z) # 100,
        self.cnc.cnc_params["downsample_hmf_bc"] = int(self.downsample_hmf_bc)

        self.cnc.cnc_params["n_points_data_lik"] = int(self.n_points_data_lik) # 128, #number of points for the computation of the cluster data part of the likelihood
        self.cnc.cnc_params["sigma_mass_prior"] = self.sigma_mass_prior # 5.,

        self.cnc.cnc_params["cosmo_model"] = self.cosmo_model
        self.cnc.cnc_params["cosmo_param_density"] = self.cosmo_param_density
        self.cnc.cnc_params["interp_tinker"] = self.interp_tinker
        self.cnc.cnc_params["fft_mode"] = self.fft_mode

        #Observables and catalogue

        self.cnc.cnc_params["likelihood_type"] = self.likelihood_type # "unbinned", #"unbinned", "binned", or "extreme_value"
        self.cnc.cnc_params["obs_select"] = self.obs_select # "q_mmf3_mean", #"q_mmf3_mean",
        self.cnc.cnc_params["observables"] = self.observables # [["q_mmf3_mean","p_zc19"]],
    #    "observables": [["q_mmf3_mean"]],
        self.cnc.cnc_params["cluster_catalogue"] = self.cluster_catalogue #"zc19_simulated_12",
        #"cluster_catalogue":"zc19_simulated_12",#"Planck_MMF3_cosmo",
        #"cluster_catalogue":"q_mlens_simulated",
        self.cnc.cnc_params["data_lik_from_abundance"] = self.data_lik_from_abundance #True, #if True, and if the only observable is the selection observable,
        self.cnc.cnc_params["apply_obs_cutoff"] = self.apply_obs_cutoff
        self.cnc.cnc_params["catalogue_params"] = self.catalogue_params # 6.,
        self.cnc.cnc_params["data_lik_type"] = self.data_lik_type
        self.cnc.cnc_params["abundance_integral_type"] = self.abundance_integral_type
        self.cnc.cnc_params["delta_m_with_ref"] = self.delta_m_with_ref
        self.cnc.cnc_params["padding_fraction"] = self.padding_fraction

        #Range of abundance observables

        self.cnc.cnc_params["obs_select_min"] = self.obs_select_min # 6.,
        self.cnc.cnc_params["obs_select_max"] = self.obs_select_max # 100.,

        self.cnc.cnc_params["z_min"] = self.z_min # 0.01,
        self.cnc.cnc_params["z_max"] = self.z_max # 1.01,

        #hmf parameters

        self.cnc.cnc_params["M_min"] = float(self.M_min) # 1e13,
        self.cnc.cnc_params["M_max"] = float(self.M_max) # 1e16,
        self.cnc.cnc_params["hmf_calc"] = self.hmf_calc # "cnc", #"cnc", "hmf", or "MiraTitan"
        self.cnc.cnc_params["hmf_type"] = self.hmf_type # "Tinker08",
        self.cnc.cnc_params["mass_definition"] = self.mass_definition # "500c",
        self.cnc.cnc_params["hmf_type_deriv"] = self.hmf_type_deriv # "numerical", #"analytical" or "numerical"
        self.cnc.cnc_params["power_spectrum_type"] = self.power_spectrum_type # "cosmopower",
        self.cnc.cnc_params["cosmo_amplitude_parameter"] = self.cosmo_amplitude_parameter # "sigma_8", #"sigma_8" or "A_s"
        self.cnc.cnc_params["scalrel_type_deriv"] = self.scalrel_type_deriv # "analytical", #"analytical" or "numerical"
        self.cnc.cnc_params["sigma_scatter_min"] = self.sigma_scatter_min

        #Redshift errors parameters

        self.cnc.cnc_params["z_errors"] = self.z_errors # False,
        self.cnc.cnc_params["n_z_error_integral"] = self.n_z_error_integral # 5,
        self.cnc.cnc_params["z_error_sigma_integral_range"] = self.z_error_sigma_integral_range # 3,
        self.cnc.cnc_params["z_error_min"] = self.z_error_min # 1e-2, #minimum z std for which an integral over redshift in the cluster data term is performed (if "z_errors" = True)

        #Only if binned likelihood is computed

        self.cnc.cnc_params["binned_lik_type"] = self.binned_lik_type #"z_and_obs_select", #can be "obs_select", "z", or "z_and_obs_select"
        self.cnc.cnc_params["bins_edges_z"] = self.bins_edges_z # np.linspace(0.01,1.01,11),
        self.cnc.cnc_params["bins_edges_obs_select"] = self.bins_edges_obs_select # np.exp(np.linspace(np.log(6.),np.log(60),6)),

        self.cnc.cnc_params["stacked_likelihood"] = self.stacked_likelihood
        self.cnc.cnc_params["stacked_data"] = self.stacked_data
        self.cnc.cnc_params["compute_stacked_cov"] = self.compute_stacked_cov
        self.cnc.cnc_params["stacked_full_cov"] = self.stacked_full_cov
        self.cnc.cnc_params["Hubble_parameter"] = self.Hubble_parameter

        self.cnc.cnc_params["likelihood_cal_alt"] = self.likelihood_cal_alt
        self.cnc.cnc_params["observables_cal_alt"] = self.observables_cal_alt

        #Priors

        # self.cnc.cnc_params["priors"] = self.priors # True,
        # self.cnc.cnc_params["theta_mc_prior"] = self.theta_mc_prior # True,

        # scaling relation param:
        # dealing with degrees of freedom and truncations
        self.cnc.cnc_params["dof"] = self.dof
        self.cnc.cnc_params["q_cutoff"] = self.q_cutoff


        # class_sz parameters
       # self.cnc.cnc_params["class_sz_ndim_redshifts"] = self.class_sz_ndim_redshifts
        self.cnc.cnc_params["class_sz_ndim_masses"] = self.class_sz_ndim_masses
        self.cnc.cnc_params["class_sz_concentration_parameter"] = self.class_sz_concentration_parameter
        self.cnc.cnc_params["class_sz_hmf"] = self.class_sz_hmf
    #    self.cnc.cnc_params["class_sz_cosmo_model"] = self.class_sz_cosmo_model

        self.cnc.cnc_params["class_sz_output"] = self.class_sz_output

        # verbose paramater
        self.cnc.cnc_params["cosmocnc_verbose"] = self.cosmocnc_verbose

        # --- Completeness sweep (2026-06-09) --------------------------------
        # The explicit assignments above are a SUBSET. This loop passes EVERY
        # declared cnc_param to cnc.cnc_params so none is silently dropped: it
        # also covers the JAX/sim params (pad_abundance, bc_chunk_size,
        # nd_convolution_mode, cov_constant, observable_vectorised/_vector,
        # load_catalogue, get_masses, M_min_extended/_cutoff, z_bounds,
        # convolve_nz/sigma_nz, non_validated_clusters,
        # class_sz_use_m{2,5}00c_in_ym_relation) AND priors/theta_mc_prior, which
        # the block above did not set. The YAML pins all of these from the
        # calling analysis' baseline configuration; see _CNC_PARAM_KEYS.
        for _key in _CNC_PARAM_KEYS:
            self.cnc.cnc_params[_key] = getattr(self, _key)
        # restore int/float types for the shape/size params
        for _key in ("n_points", "n_obs_select", "n_z", "downsample_hmf_bc",
                     "n_points_data_lik", "bc_chunk_size", "abundance_patch_threads", "bc_cluster_threads", "n_z_error_integral",
                     "obs_select_conv_chunk",
                     "xdep_abundance_src_bin", "xdep_abundance_out_stride", "xdep_abundance_chunk",
                     "bc_xdep_2obs_mass_stride"):
            self.cnc.cnc_params[_key] = int(self.cnc.cnc_params[_key])
        for _key in ("M_min", "M_max", "camb_accuracy_boost",
                     "emulator_primordial_lnAs_ref", "emulator_primordial_ns_ref"):
            self.cnc.cnc_params[_key] = float(self.cnc.cnc_params[_key])
        self.cnc.cnc_params["emulator_primordial_rescaling"] = bool(self.cnc.cnc_params["emulator_primordial_rescaling"])
        # get_masses: exposed in the YAML as `compute_masses` (Cobaya reserves
        # the get_* prefix for provider methods) and mapped here.
        self.cnc.cnc_params["get_masses"] = self.compute_masses
        # --------------------------------------------------------------------

        super(classy,self).initialize()
        self.extra_args["output"] = self.extra_args.get("output","")
        # print(self.extra_args)
        # exit(0)

        self.cnc.initialise()

        self.derived_extra = []
        self.log.info("Initialized")

    def initialize_with_params(self):
        super().initialize_with_params()
        # the run's WL parameter set must match the survey file's WL calibration model
        check_wl_calibration_param_set(self.cnc.cnc_params, list(self.input_params))
        # the run's mass-function mode amplitudes must match the modes file (none without a file)
        check_hmf_mode_param_set(len(getattr(self.cnc, "_hmf_mode_names", ())), list(self.input_params))

    def get_can_support_params(self):
        # THE ROUTING FIX (2026-07-08). Advertise every parameter calculate()
        # consumes so cobaya assigns it to this theory even when another
        # component (e.g. a joint_gaussian_prior likelihood) also claims it.
        # Cobaya only touches parameters actually defined in the run, so the
        # superset of legacy names here is harmless for any config. See the
        # _COSMO_INPUT_PARAMS/_SR_INPUT_PARAMS comment block for the bug this
        # prevents (13 lensing-bias nuisances silently frozen in the cluster
        # likelihood for entire MCMC campaigns).
        return list(dict.fromkeys(
            list(super().get_can_support_params())
            + list(_COSMO_INPUT_PARAMS) + list(_SR_INPUT_PARAMS)
            + list(self.extra_scal_rel_params or [])))

    def must_provide(self, **requirements):

        if "cluster_log_lik" in requirements:

            # make sure cobaya still runs as it does for standard classy

            requirements.pop("cluster_log_lik")

            # specify the method to collect the new observable

            self.collectors["cluster_log_lik"] = Collector(
                    method="get_log_lik", # name of the method in classy.pyx
                    args_names=[],
                    args=[])

    # get the required new observable

    def get_cluster_log_lik(self):

        # thats the function passed to soliket

        # print('passing to cobaya lkl')
        cls = deepcopy(self._current_state["cluster_log_lik"])
        # print('cls',cls)

        return cls

    def calculate(self, state, want_derived=True, **params_values_dict):

        params_values = params_values_dict.copy()

        cosmo_params = self.cnc.cosmo_params
        assign_parameter_value(cosmo_params,params_values,"Om0")
        assign_parameter_value(cosmo_params,params_values,"Ob0")
        assign_parameter_value(cosmo_params,params_values,"h")
        assign_parameter_value(cosmo_params,params_values,"sigma_8")
        assign_parameter_value(cosmo_params,params_values,"A_s")
        assign_parameter_value(cosmo_params,params_values,"n_s")
        assign_parameter_value(cosmo_params,params_values,"m_nu")
        assign_parameter_value(cosmo_params,params_values,"Onu0")
        assign_parameter_value(cosmo_params,params_values,"w0")
        assign_parameter_value(cosmo_params,params_values,"tau_reio")
        assign_parameter_value(cosmo_params,params_values,"Ob0h2")
        assign_parameter_value(cosmo_params,params_values,"Oc0h2")
        assign_parameter_value(cosmo_params,params_values,"Onu0h2")

        scal_rel_params = self.cnc.scal_rel_params

        assign_parameter_value(scal_rel_params,params_values,"alpha")
        assign_parameter_value(scal_rel_params,params_values,"log10_Y_star")
        assign_parameter_value(scal_rel_params,params_values,"bias_sz")
        assign_parameter_value(scal_rel_params,params_values,"bias_cmblens")
        assign_parameter_value(scal_rel_params,params_values,"sigma_lnq")
        assign_parameter_value(scal_rel_params,params_values,"sigma_lnp")
        assign_parameter_value(scal_rel_params,params_values,"corr_lnq_lnp")
        assign_parameter_value(scal_rel_params,params_values,"a_lens")
        assign_parameter_value(scal_rel_params,params_values,"alpha_szifi")
        assign_parameter_value(scal_rel_params,params_values,"A_szifi")
        assign_parameter_value(scal_rel_params,params_values,"sigma_lnq_szifi")
        assign_parameter_value(scal_rel_params,params_values,"beta_szifi")
        assign_parameter_value(scal_rel_params,params_values,"corr_lnq_wl")  # [2026-08-12]
        assign_parameter_value(scal_rel_params,params_values,"alpha2_szifi")   # [2026-08-18]
        assign_parameter_value(scal_rel_params,params_values,"beta2_szifi")    # [2026-08-18]
        assign_parameter_value(scal_rel_params,params_values,"gamma_z_szifi")  # [2026-08-18]
        assign_parameter_value(scal_rel_params,params_values,"sigma_lnq_m_szifi")  # [2026-08-29]
        assign_parameter_value(scal_rel_params,params_values,"dalpha_szifi")   # [2026-08-19]
        assign_parameter_value(scal_rel_params,params_values,"dbeta_szifi")    # broken redshift evolution
        for _name in ("resp_a0_szifi","resp_a1_szifi","resp_a2_szifi","resp_as_szifi","resp_dof1_szifi"):  # finder response
            assign_parameter_value(scal_rel_params,params_values,_name)

        # weak-lensing 10-parameter calibration (mass slopes + per-z-bin
        # bias/scatter amplitudes; joint Gaussian prior supplied by the analysis).
        assign_parameter_value(scal_rel_params,params_values,"b_wl_m")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_m")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_0")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_1")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_2")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_3")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_0")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_1")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_2")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_3")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_pc1")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_pc2")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_pc3")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_pc4")
        assign_parameter_value(scal_rel_params,params_values,"b_wl_pc5")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_pc1")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_pc2")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_pc3")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_pc4")
        assign_parameter_value(scal_rel_params,params_values,"s_wl_pc5")

        # CMB lensing — generic per-cluster bias nuisances (3-D joint Gaussian
        # prior supplied by the analysis) + overall amplitude.
        assign_parameter_value(scal_rel_params,params_values,"a_beta_generic")
        assign_parameter_value(scal_rel_params,params_values,"alpha_beta_generic")
        assign_parameter_value(scal_rel_params,params_values,"beta_beta_generic")
        assign_parameter_value(scal_rel_params,params_values,"cmblensing_bias_simple")

        # amplitudes of the optional mass-function modes
        for _k in range(1, 21):
            assign_parameter_value(scal_rel_params,params_values,f"hmf_mode_amp_{_k}")

        # additional scaling-relation parameters named by the run configuration
        for _extra in (self.extra_scal_rel_params or []):
            assign_parameter_value(scal_rel_params,params_values,_extra)

        # SPT-style parameters:

        assign_parameter_value(scal_rel_params,params_values,"A_sz")
        assign_parameter_value(scal_rel_params,params_values,"B_sz")
        assign_parameter_value(scal_rel_params,params_values,"C_sz")

        assign_parameter_value(scal_rel_params,params_values,"A_x")
        assign_parameter_value(scal_rel_params,params_values,"B_x")
        assign_parameter_value(scal_rel_params,params_values,"C_x")

        assign_parameter_value(scal_rel_params,params_values,"dlnMg_dlnr")

        assign_parameter_value(scal_rel_params,params_values,"sigma_lnYx")

        assign_parameter_value(scal_rel_params,params_values,"corr_xi_Yx")
        assign_parameter_value(scal_rel_params,params_values,"corr_xi_WL")
        assign_parameter_value(scal_rel_params,params_values,"corr_Yx_WL")

        assign_parameter_value(scal_rel_params,params_values,"WLbias")
        assign_parameter_value(scal_rel_params,params_values,"WLscatter")

        assign_parameter_value(scal_rel_params,params_values,"HSTbias")
        assign_parameter_value(scal_rel_params,params_values,"HSTscatterLSS")

        assign_parameter_value(scal_rel_params,params_values,'MegacamBias')
        assign_parameter_value(scal_rel_params,params_values,'MegacamScatterLSS')
        assign_parameter_value(scal_rel_params,params_values,'SZmPivot')
        # updating scaling relations params that are not varied in mcmc, but passed in input
        scal_rel_params['dof'] = self.cnc.cnc_params["dof"]
        scal_rel_params['q_cutoff'] = self.cnc.cnc_params["q_cutoff"]
        # [2026-08-27] q_cutoff (and dof) as SAMPLED nuisances: a sampled value
        # overrides the cnc_params mirror above; absent from the run's sampled
        # params, the mirror stands and behaviour is unchanged.
        assign_parameter_value(scal_rel_params,params_values,"q_cutoff")
        assign_parameter_value(scal_rel_params,params_values,"dof")
        # [2026-08-28] alternative truncation variable (pre-dof q_true); the
        # survey's effective_q_cutoff derives sqrt(c^2+dof) from it. None = OFF.
        scal_rel_params['q_true_cutoff'] = self.cnc.cnc_params.get("q_true_cutoff", None)
        assign_parameter_value(scal_rel_params,params_values,"q_true_cutoff")
        scal_rel_params['q_mean_cutoff'] = self.cnc.cnc_params.get("q_mean_cutoff", None)
        assign_parameter_value(scal_rel_params,params_values,"q_mean_cutoff")

        if self.compiled_log_lik and self._calculate_compiled(state, want_derived, params_values):
            return

        self.cnc.update_params(cosmo_params,scal_rel_params)

        # Gather products
        # print(self.collectors.items())
        # d, d_extra = self._cnc_get_derived_all(derived_requested=want_derived)
        # print('d',d)
        derived = {}
        for p in self.output_params:
            if p == 'theta_mc':
                cosmology = self.cnc.cosmology
                derived[p] = cosmology.get_theta_mc()
        # print('derived:',derived)
        # print('self.output_params', self.output_params)
        if want_derived:
            state["derived"] = {p: derived.get(p) for p in self.output_params}

        derived = {}

        for p in self.output_params:

            if p == 'theta_mc':

                cosmology = self.cnc.cosmology
                derived[p] = cosmology.get_theta_mc()

            if p == 'Onu0':

                derived[p] = self.cnc.cosmo_params["Onu0"]

            if p == "sigma_8":

                derived[p] = self.cnc.cosmo_params["sigma_8"]

            if p == "A_s":

                derived[p] = self.cnc.cosmo_params["A_s"]

            if p == "Om0":

                derived[p] = self.cnc.cosmo_params["Om0"]

            if p == "Ob0":

                derived[p] = self.cnc.cosmo_params["Ob0"]

            if p == "Om0h2":

                # omega_m (cdm+b, no nu) = Om0 * h^2.  cosmo_params has no "Om0h2"
                # key, so the old `cosmo_params["Om0h2"]` KeyError'd whenever Om0h2
                # was requested as a derived output. Om0 and h are set in every
                # density mode (physical/critical/mixed), so this is always valid.
                derived[p] = self.cnc.cosmo_params["Om0"] * self.cnc.cosmo_params["h"]**2

            if p == "Oc0h2":

                # omega_cdm; resolved into cosmo_params in every density mode
                # (sampled in "physical", derived in "critical"/"mixed").
                derived[p] = self.cnc.cosmo_params["Oc0h2"]

            if p == "Ob0h2":

                derived[p] = self.cnc.cosmo_params["Ob0h2"]

        if want_derived:

            state["derived"] = {p: derived.get(p) for p in self.output_params}

        self.logger.info(f"Derived parameters: {derived}")

        for product, collector in self.collectors.items():

            method = getattr(self.cnc, collector.method)
            state[product] = method()
            if collector.method == "get_log_lik":
                state[product] = self._guard_n_tot(state[product], getattr(self.cnc, "n_tot", None))

        self._ordinary_log_lik_done = True

    @staticmethod
    def _n_tot_bad(n_tot):
        """True if the expected number of objects is not a finite positive number."""
        if n_tot is None:
            return False
        try:
            n = float(np.asarray(n_tot))
        except Exception:
            return False
        return (not np.isfinite(n)) or n <= 0.

    def _guard_n_tot(self, log_lik, n_tot):
        """An unbinned likelihood evaluated with a zero or non-finite expected number of objects is a failed
        evaluation (its Poisson term is missing): reject the point instead of returning the remaining terms."""
        if self.cnc.cnc_params.get("likelihood_type", "unbinned") == "unbinned" and self._n_tot_bad(n_tot):
            self.logger.warning(f"expected number of objects is {n_tot}: evaluation rejected (log_lik = -inf)")
            return -np.inf
        return log_lik

    def _calculate_compiled(self, state, want_derived, params_values):
        """Evaluation through the single compiled function. Returns False when the function is not built yet
        (the caller then runs the ordinary path, after which it is built at the next call)."""
        cnc = self.cnc
        if getattr(self, "_compiled_fn", None) is None:
            if not getattr(self, "_ordinary_log_lik_done", False):
                return False            # first call of the process: ordinary evaluation (also builds the caches)
            cosmo_names = set(cnc._COMPILED_COSMO_NAMES) | {"H0"}
            names, unknown = [], []
            for k in params_values:
                if k in cosmo_names or k in cnc.scal_rel_params:
                    names.append(k)
                else:
                    unknown.append(k)
            if unknown:
                raise ValueError(f"compiled_log_lik: input parameters with no route into the compiled function: {unknown}")
            products = {c.method for c in self.collectors.values()}
            if products != {"get_log_lik"}:
                raise NotImplementedError(f"compiled_log_lik provides the log-likelihood only; requested: {sorted(products)}")
            supported = {"theta_mc", "sigma_8", "A_s", "Om0"}
            if not set(self.output_params) <= supported:
                raise NotImplementedError(f"compiled_log_lik: derived parameters not available: {sorted(set(self.output_params) - supported)}")
            self._compiled_names = names
            self._compiled_fn = cnc.build_compiled_log_lik(names)
            # check against the ordinary path at this point, in this process
            cnc.update_params(cnc.cosmo_params, cnc.scal_rel_params)
            ref = float(np.asarray(cnc.get_log_lik())); ref_n = float(np.asarray(cnc.n_tot))
            out = self._compiled_eval(params_values)
            if np.isfinite(ref):
                if not (abs(out["log_lik"] - ref) < self.compiled_log_lik_check_tol and abs(out["n_tot"] - ref_n) < self.compiled_log_lik_check_tol * max(1., abs(ref_n))):
                    raise RuntimeError(f"compiled_log_lik disagrees with the ordinary path: log_lik {out['log_lik']} against {ref}, n_tot {out['n_tot']} against {ref_n}")
                self.logger.info(f"compiled log-likelihood built for {len(names)} parameters; against the ordinary path: log_lik {out['log_lik'] - ref:+.2e}, n_tot {out['n_tot'] - ref_n:+.2e}")
            else:
                self.logger.warning("compiled log-likelihood built at a point where the ordinary path is not finite: not checked")
        else:
            out = self._compiled_eval(params_values)
        log_lik = self._guard_n_tot(out["log_lik"], out["n_tot"])
        if not np.isfinite(log_lik):
            log_lik = -np.inf
        self.compiled_last = out
        derived = {p: out[p] for p in self.output_params}
        if want_derived:
            state["derived"] = derived
        self.logger.info(f"Derived parameters: {derived}")
        self.logger.info(f"compiled: Total clusters: {out['n_tot']:.5f}; Time: {out['time']:.5f}; log_lik: {log_lik:.5f}")
        for product in self.collectors:
            state[product] = log_lik
        return True

    def _compiled_eval(self, params_values):
        import time as _time
        t0 = _time.perf_counter()
        theta = np.array([float(params_values[k]) for k in self._compiled_names], dtype=np.float64)
        out = {k: float(np.asarray(v)) for k, v in self._compiled_fn(theta).items()}
        out["time"] = _time.perf_counter() - t0
        return out

        # exit(0)

    def close(self):

        return 1
    #
    @classmethod

    def is_installed(cls, **kwargs):

        return load_module('cosmocnc_jax')

def assign_parameter_value(lik_dict,cobaya_dict,parameter):
    # print("cobaya_dict:",cobaya_dict)

    if parameter in cobaya_dict:

        lik_dict[parameter] = cobaya_dict[parameter]
    if parameter == 'h' and 'H0' in cobaya_dict.keys():
        # print('cobaya dict:',cobaya_dict.keys())
        lik_dict[parameter] = cobaya_dict['H0']/100.


    if parameter == 'h' and 'H0' in cobaya_dict.keys():
        # print('cobaya dict:',cobaya_dict.keys())
        lik_dict[parameter] = cobaya_dict['H0']/100.

# this just need to be there as it's used to fill-in self.collectors in must_provide:

class Collector(NamedTuple):

    method: str
    args: Sequence = []
    args_names: Sequence = []
    kwargs: dict = {}
    arg_array: Union[int, Sequence] = None
    post: Optional[callable] = None
