import numpy as np
from cosmocnc_jax.tracing import is_traced, to_float, xp_for, trapezoid
import jax
import jax.numpy as jnp

import os
import sys
from .config import *
from .hmf import *
# scipy.integrate removed -- replaced with JAX trapezoid quadrature
import time


# ---- theta_MC helper: universal massive-neutrino energy-density ratio g(y) = rho(y)/rho_massless ----
# Used by get_theta_mc to reproduce CAMB cosmomc_theta with the exact massive-neutrino background
# (y = a * m_nu / T_nu0). Cosmology-independent, so tabulated once at import (numpy, no scipy).
# Validated against camb.cosmomc_theta() (agreement ~1.5e-5).
_THETA_T_CMB_K = 2.7255                                            # consistent with Ogamma0 = 2.47282e-5
_THETA_T_NU0_EV = (4. / 11.)**(1. / 3.) * _THETA_T_CMB_K * 8.617333262e-5


def _theta_build_g_table():
    q = np.linspace(0., 80., 4000)
    fd = q**3 / (np.exp(q) + 1.)
    den = np.trapezoid(fd, q)                                     # = 7 pi^4 / 120
    y_tab = np.concatenate([[0.], np.geomspace(1e-5, 1e4, 600)])
    g_tab = np.array([np.trapezoid(q**2 * np.sqrt(q**2 + y**2) / (np.exp(q) + 1.), q) / den
                      for y in y_tab])
    return y_tab, g_tab


_THETA_Y_TAB, _THETA_G_TAB = _theta_build_g_table()


def _theta_g_of_y(y):
    return xp_for(y).interp(y, _THETA_Y_TAB, _THETA_G_TAB)


# hmfast emulator_set name for each cosmocnc cosmo_model.
_HMFAST_EMU_FOR_MODEL = {
    "lcdm": "lcdm:v1",
    "mnu": "mnu:v1",
    "neff": "neff:v1",
    "wcdm": "wcdm:v1",
    "ede": "ede:v1",
    "mnu-3states": "mnu-3states:v1",
    "ede-v2": "ede:v2",
}

# Number of degenerate massive-neutrino states per cosmo_model.
_DEG_NCDM_PER_MODEL = {
    "lcdm": 1, "mnu": 1, "wcdm": 1, "neff": 1,
    "mnu-3states": 3, "ede": 1, "ede-v2": 1,
}
# Per-state massive-neutrino contribution to N_eff
# (classy default T_ncdm/T_gamma ratio with instantaneous decoupling).
_NCDM_NEFF_CONTRIBUTION = 1.0132

# ---- CAMB backend constants (cosmology_tool="camb") -----------------------------------------
# The k grid of the classy_szfast PKL emulator (cszfast_pk_grid_k) is exactly
# geomspace(1e-4, 48.832595299452, 500) Mpc^-1 (verified 2026-09-04 to 1.7e-15). The CAMB
# backend tabulates P(k,z) on the SAME grid so that the FFTLog sigma(M) machinery downstream
# (mcfit TophatVar objects, batch_sigma_R_from_tophat, compute_hmf_matrix_jit) is byte-identical
# across backends: only the cosmology INPUT changes.
_CAMB_K_ARR = np.geomspace(1e-4, 48.832595299452, 500)
_CAMB_T_CMB_K = 2.7255          # CAMB default TCMB; also classy's T_cmb()
_CAMB_N_EFF = 3.046             # nnu passed to CAMB (1 massive state + massless remainder)
_CAMB_C_KMS = 299792.458
# Emulator-shaped parameter orders. The CAMB backend's _predict_* functions IGNORE the cosmo_vec
# argument (they read the current CAMB tables), but consumers build that vector via
# build_cosmo_vec(cosmo._pvd, cosmo._emu_param_orders[key]) -- every key must exist in _pvd.
_CAMB_PARAM_ORDERS = {
    "h": ["H0", "omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "tau_reio", "m_ncdm"],
    "da": ["H0", "omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "tau_reio", "m_ncdm"],
    "pkl": ["H0", "omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "tau_reio", "m_ncdm", "z_pk_save_nonclass"],
    "der": ["H0", "omega_b", "omega_cdm", "n_s", "ln10^{10}A_s", "tau_reio", "m_ncdm"],
}


def _import_hmfast(hmfast_path=None):
    """Import the hmfast package, optionally forcing it to come from
    `hmfast_path` (prepended to sys.path). Pops any pre-loaded hmfast
    submodules so the requested source is actually used.
    """
    if hmfast_path is not None:
        if hmfast_path not in sys.path:
            sys.path.insert(0, hmfast_path)
        else:
            # Make sure it sits in front of any other hmfast on the path.
            sys.path.remove(hmfast_path)
            sys.path.insert(0, hmfast_path)
        for mod in [m for m in list(sys.modules) if m == "hmfast" or m.startswith("hmfast.")]:
            loaded_file = getattr(sys.modules[mod], "__file__", None) or ""
            if not loaded_file.startswith(hmfast_path):
                del sys.modules[mod]
    import hmfast as _hmfast
    return _hmfast


#for now only lcdm


class cosmology_model:

    def __init__(self,cosmo_params=None,cosmology_tool="classy_sz_jax",
    amplitude_parameter="sigma_8",cnc_params = None,logger = None):

        self.cnc_params = cnc_params

        self.logger = logging.getLogger(__name__)

        # if cosmo_params is None:

        #     cosmo_params = cosmo_params_default

        self.cosmo_params = cosmo_params
        self.amplitude_parameter = amplitude_parameter
        self._cosmology_tool = cosmology_tool

        self.logger.info(f'Cosmology params: {self.cosmo_params}')
        # if self.cnc_params["cosmo_model"] != self.cnc_params["class_sz_cosmo_model"]:
        #     self.logger.warning(f'Cosmology model in cosmocnc params and classy_sz params do not match. Using classy_sz params.')
        #     self.cnc_params["class_sz_cosmo_model"] = self.cnc_params["cosmo_model"]
        #

        if cosmology_tool == "cobaya":

            cobaya_cosmology = cobaya_cosmo(self.cnc_params)

            self.power_spectrum = cobaya_cosmology
            self.background_cosmology = cobaya_cosmology
            self.background_cosmology.H0.value = cobaya_cosmology.H(0).value
            h = self.background_cosmology.H0.value/100.

            self.cosmo_params["Om0"] = cobaya_cosmology.Om(0.)
            self.cosmo_params["Ob0"] = cobaya_cosmology.Ob(0.)
            self.cosmo_params["sigma_8"] = cobaya_cosmology.sigma8(0.)
            self.cosmo_params["Onu0"] = cobaya_cosmology.Omega_nu_massive(0.)
            self.cosmo_params["n_s"] = cobaya_cosmology.ns
            self.cosmo_params["h"] = h


            self.z_CMB = cobaya_cosmology.z_cmb
            self.D_CMB = self.background_cosmology.angular_diameter_distance(self.z_CMB).value
            self._cobaya_set_om_budget()


        elif cosmology_tool == "classy_sz_jax":

            from classy_sz import Class as Class_sz

            self.classy = Class_sz()

            # Build params_values_dict in classy_sz format
            self._build_params_values_dict()

            self.cosmo_model_dict = {'lcdm' : 0,
                                     'mnu'  : 1,
                                     'neff' : 2,
                                     'wcdm' : 3,
                                     'ede'  : 4,
                                     'mnu-3states' : 5,
                                     'ede-v2'  : 6,
                                     }

            # Set up classy_sz with JAX mode enabled
            classy_init_params = {
                'H0': self.cosmo_params["h"]*100.,
                'tau_reio':  self.cosmo_params["tau_reio"],
                'n_s': self.cosmo_params["n_s"],

                'output': self.cnc_params["class_sz_output"],

                'jax': 1,

                'HMF_prescription_NCDM': 1,
                'no_spline_in_tinker': 1,

                'M_min' : self.cnc_params["M_min"]*0.5,
                'M_max' : self.cnc_params["M_max"]*1.2,
                'z_min' : self.cnc_params["z_min"]*0.8,
                'z_max' : self.cnc_params["z_max"]*1.2,

                # Use a small fixed ndim_redshifts for classy_sz init
                # (the fine z-grid is only needed for HMF/simulator, which
                # uses JAX emulators directly, not classy_sz Cython)
                'ndim_redshifts' : min(self.cnc_params["n_z"], 100),
                'ndim_masses' : self.cnc_params["class_sz_ndim_masses"],
                'concentration_parameter': self.cnc_params["class_sz_concentration_parameter"],
                'cosmo_model': self.cosmo_model_dict[self.cnc_params['cosmo_model']],
                'mass_function' : self.cnc_params["class_sz_hmf"],

                'use_m500c_in_ym_relation' : self.cnc_params["class_sz_use_m500c_in_ym_relation"],
                'use_m200c_in_ym_relation' : self.cnc_params["class_sz_use_m200c_in_ym_relation"],
            }

            if self.cnc_params["cosmo_param_density"] == "critical":
                classy_init_params['omega_b'] = self.cosmo_params["Ob0"]*self.cosmo_params["h"]**2
                classy_init_params['omega_cdm'] = (self.cosmo_params["Om0"]-self.cosmo_params["Ob0"])*self.cosmo_params["h"]**2
                self.cosmo_params["Ob0h2"] = self.cosmo_params["Ob0"]*self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = classy_init_params['omega_cdm']
            elif self.cnc_params["cosmo_param_density"] == "physical":
                classy_init_params['omega_b'] = self.cosmo_params["Ob0h2"]
                classy_init_params['omega_cdm'] = self.cosmo_params["Oc0h2"]
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"]/self.cosmo_params["h"]**2
                self.cosmo_params["Om0"] = (self.cosmo_params["Oc0h2"]+self.cosmo_params["Ob0h2"])/self.cosmo_params["h"]**2
            elif self.cnc_params["cosmo_param_density"] == "mixed":
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"]/self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = (self.cosmo_params["Om0"]-self.cosmo_params["Ob0"])*self.cosmo_params["h"]**2
                classy_init_params['omega_b'] = self.cosmo_params["Ob0h2"]
                classy_init_params['omega_cdm'] = self.cosmo_params["Oc0h2"]

            if self.cnc_params['cosmo_model'] == "wcdm":
                classy_init_params['Omega_Lambda'] = 0.
                classy_init_params['w0_fld'] = self.cosmo_params["w0"]

            # Primordial rescaling: the option is read here, before anything is evaluated, so
            # that no network is evaluated at the requested (A_s, n_s), also at construction.
            self._primordial_rescaling = bool(self.cnc_params.get("emulator_primordial_rescaling", False))
            if self._primordial_rescaling:
                self._lnAs_ref = float(self.cnc_params.get("emulator_primordial_lnAs_ref", 3.0))
                self._ns_ref = float(self.cnc_params.get("emulator_primordial_ns_ref", 0.96))
                classy_init_params['n_s'] = self._ns_ref

            # Step 1: If sigma_8 is the amplitude parameter, first do a non-JAX init
            # to find A_s (find_As doesn't work in JAX mode due to emulator API mismatch)
            if self._primordial_rescaling:
                # no iterative solve: in the "sigma_8" mode A_s is set in closed form by
                # _extract_derived_from_jax below; the reference amplitude is a placeholder
                if self.amplitude_parameter == "sigma_8":
                    self.cosmo_params["A_s"] = float(np.exp(self._lnAs_ref) / 1e10)
                self.As = self.cosmo_params["A_s"]
            elif self.amplitude_parameter == "sigma_8":
                classy_init_params_nonjax = dict(classy_init_params)
                classy_init_params_nonjax.pop('jax', None)
                classy_init_params_nonjax['sigma8'] = self.cosmo_params["sigma_8"]
                self.classy.set(classy_init_params_nonjax)
                self.logger.info('computing class_szfast (non-JAX, to find A_s from sigma_8)')
                self.classy.compute_class_szfast()
                self.As = np.exp(self.classy.get_current_derived_parameters(["ln10^{10}A_s"])["ln10^{10}A_s"])/1e10
                self.cosmo_params["A_s"] = self.As
                self.sigma8 = self.classy.get_current_derived_parameters(['sigma8'])['sigma8']
                self.cosmo_params["sigma_8"] = self.sigma8
                self.logger.info(f'Found A_s={self.As:.6e} from sigma_8={self.sigma8:.6f}')

            elif self.amplitude_parameter == "A_s":
                self.As = self.cosmo_params["A_s"]

            # Step 2: Re-initialize with JAX mode using A_s
            self.classy = Class_sz()
            classy_init_params['ln10^{10}A_s'] = (self._lnAs_ref if self._primordial_rescaling
                                                  else np.log(self.cosmo_params["A_s"]*1e10))
            self.classy.set(classy_init_params)

            self.logger.info('computing class_szfast (JAX mode)')

            # Monkey-patch calculate_sigma: the original uses in-place array
            # assignment (var[:,iz] = ...) which is incompatible with JAX arrays.
            # This version converts to NumPy first, computes, then stores results.
            from classy_szfast.classy_szfast import Class_szfast
            from mcfit import TophatVar
            _orig_calculate_sigma = Class_szfast.calculate_sigma

            def _calculate_sigma_numpy(csz_self, **kw):
                k = np.asarray(csz_self.cszfast_pk_grid_k)
                P = np.asarray(csz_self.cszfast_pk_grid_pk)
                var = P.copy()
                dvar = P.copy()
                for iz, zp in enumerate(csz_self.cszfast_pk_grid_z):
                    R, var[:, iz] = TophatVar(k, lowring=True)(P[:, iz], extrap=True)
                    dvar[:, iz] = np.gradient(var[:, iz], R)
                csz_self.cszfast_pk_grid_lnr = np.log(R)
                csz_self.cszfast_pk_grid_sigma2 = var
                csz_self.cszfast_pk_grid_sigma2_flat = var.flatten()
                csz_self.cszfast_pk_grid_lnsigma2_flat = 0.5 * np.log(var.flatten())
                csz_self.cszfast_pk_grid_dsigma2 = dvar
                csz_self.cszfast_pk_grid_dsigma2_flat = dvar.flatten()
                return 0

            Class_szfast.calculate_sigma = _calculate_sigma_numpy
            try:
                self.classy.compute_class_szfast()
            finally:
                Class_szfast.calculate_sigma = _orig_calculate_sigma

            self.logger.info('computing class_szfast done')

            # Rebuild pvd with correct A_s (found in step 1 or from cosmo_params)
            self._build_params_values_dict()

            # Initialize direct emulator interface (bypasses Cython for MCMC)
            from cosmocnc_jax.emulators import (
                init_emulators, extract_pk_power_fac, make_predict_fns,
                make_sigma8_solver, make_sigma8_function, make_sigma8_solver_checked
            )
            self._emu, self._emu_param_orders, self._z_interp = init_emulators(
                self.cnc_params['cosmo_model'])
            self._pk_power_fac, self._k_arr = extract_pk_power_fac(
                self._emu, self._emu_param_orders, self.classy,
                self._pvd_at_primordial_ref() if self._primordial_rescaling else self._pvd)
            self._predict_H, self._predict_DA, self._predict_pk_batch, self._predict_der = \
                make_predict_fns(self._emu, self._emu_param_orders,
                                 self._z_interp, self._pk_power_fac)
            self._init_primordial_rescaling()
            lnAs_index = self._emu_param_orders['der'].index('ln10^{10}A_s')
            self._find_lnAs = make_sigma8_solver(self._emu['der'], lnAs_index)
            self._sigma8_of_lnAs = make_sigma8_function(self._emu['der'], lnAs_index)
            self._find_lnAs_checked = make_sigma8_solver_checked(
                self._emu['der'], lnAs_index, self._LNAS_MIN, self._LNAS_MAX,
                self._LNAS_DEFAULT, self._SIGMA8_RTOL)
            self._lnAs_index = lnAs_index

            # Extract derived quantities using direct emulators
            self._extract_derived_from_jax()

            # Create JAX-compatible wrapper for background/power spectrum
            self._build_classy_sz_jax_wrappers()

            # Mass conversion functions still go through C code (not in hot path)
            self.get_m500c_to_m200c_at_z_and_M = np.vectorize(self.classy.get_m500c_to_m200c_at_z_and_M)
            self.get_m200c_to_m500c_at_z_and_M = np.vectorize(self.classy.get_m200c_to_m500c_at_z_and_M)
            self.get_c200c_at_m_and_z = np.vectorize(self.classy.get_c200c_at_m_and_z_D08)
            self.get_dndlnM_at_z_and_M = np.vectorize(self.classy.get_dndlnM_at_z_and_M)
            self.get_delta_mean_from_delta_crit_at_z = np.vectorize(self.classy.get_delta_mean_from_delta_crit_at_z)

        elif cosmology_tool == "hmfast":

            self._hmfast_path = self.cnc_params.get("hmfast_path",
                "/scratch/scratch-lxu/compute_packages/hmfast/src")
            self._hmfast_emu_set = self.cnc_params.get(
                "hmfast_emulator_set",
                _HMFAST_EMU_FOR_MODEL[self.cnc_params["cosmo_model"]])
            self._hmfast = _import_hmfast(self._hmfast_path)
            self.logger.info(
                f"hmfast loaded from {self._hmfast.__file__} "
                f"(emulator_set={self._hmfast_emu_set})")

            # Resolve density parameters in the same way as the classy_sz_jax branch
            if self.cnc_params["cosmo_param_density"] == "critical":
                self.cosmo_params["Ob0h2"] = self.cosmo_params["Ob0"] * self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = (self.cosmo_params["Om0"] - self.cosmo_params["Ob0"]) * self.cosmo_params["h"]**2
            elif self.cnc_params["cosmo_param_density"] == "physical":
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"] / self.cosmo_params["h"]**2
                self.cosmo_params["Om0"] = (self.cosmo_params["Oc0h2"] + self.cosmo_params["Ob0h2"]) / self.cosmo_params["h"]**2
            elif self.cnc_params["cosmo_param_density"] == "mixed":
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"] / self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = (self.cosmo_params["Om0"] - self.cosmo_params["Ob0"]) * self.cosmo_params["h"]**2

            if bool(self.cnc_params.get("emulator_primordial_rescaling", False)):
                raise NotImplementedError("emulator_primordial_rescaling is implemented for "
                                          "cosmology_tool='classy_sz_jax' only")
            self._build_params_values_dict()
            self._init_hmfast_cosmology()

        elif cosmology_tool == "camb":

            # Boltzmann-code backend (no emulators): one CAMB call per cosmology update gives
            # the linear P(k,z) on the emulator k grid, H(z), D_A(z), theta_MC, z_star, D_CMB.
            # Everything downstream (FFTLog sigma(M), Tinker08, abundance, backward conv) is
            # the same JAX code the classy_sz_jax fast path runs. See _init_camb_backend.
            self._init_camb_backend()

        print("cosmo params",self.cosmo_params)


    def _build_params_values_dict(self):
        """Build the params_values_dict in classy_sz emulator format from cosmo_params."""
        cp = self.cosmo_params
        h = cp["h"]
        self._pvd = {
            'H0': h * 100.,
            'omega_b': cp["Ob0"] * h**2,
            'omega_cdm': (cp["Om0"] - cp["Ob0"]) * h**2,
            'tau_reio': cp["tau_reio"],
            'n_s': cp["n_s"],
            'ln10^{10}A_s': xp_for(cp.get("A_s", 2.1e-9)).log(cp.get("A_s", 2.1e-9) * 1e10),
            'm_ncdm': cp.get("m_nu", 0.06),
        }

    # Range of ln(10^10 A_s) inside which the sigma_8 -> A_s solve is accepted. The emulated
    # sigma_8(ln A_s) is not monotonic over the whole real line: far below the range it turns
    # around and far above it diverges, so a second, spurious root of sigma_8(ln A_s) = target
    # exists outside. The Newton solve is warm-started from the previous call's solution, so
    # a single call that lands on the spurious branch would otherwise be inherited by every
    # later call of the same process.
    _LNAS_MIN = 1.5
    _LNAS_MAX = 5.5
    _LNAS_DEFAULT = float(np.log(2.1e-9 * 1e10))
    _SIGMA8_RTOL = 1e-8

    def _lnAs_solution_ok(self, cosmo_vec_der, lnAs, sigma8_target):
        if not (np.isfinite(lnAs) and self._LNAS_MIN <= lnAs <= self._LNAS_MAX):
            return False
        s8 = float(self._sigma8_of_lnAs(cosmo_vec_der, jnp.float64(lnAs)))
        return bool(np.isfinite(s8) and abs(s8 - sigma8_target) <= self._SIGMA8_RTOL * abs(sigma8_target))

    def _find_As_from_sigma8_jax(self, sigma8_target):
        """Find A_s from sigma_8 using JIT'd DER emulator Newton solver.

        The Newton solve and its warm start are unchanged whenever they work. Safeguards:
        a stored starting value that is not finite or lies outside [_LNAS_MIN, _LNAS_MAX] is
        replaced by the default; the solution must be finite, inside the range and reproduce
        the target; otherwise the root is bracketed and bisected inside the range, and if
        the target cannot be reached there a ValueError is raised and the stored A_s is reset.
        """
        from cosmocnc_jax.emulators import build_cosmo_vec
        cosmo_vec_der = build_cosmo_vec(self._pvd, self._emu_param_orders['der'])
        if is_traced(sigma8_target, cosmo_vec_der):
            # Under a trace (whole-evaluation jit / vmap): the same Newton step, acceptance
            # test and bracketed fallback, expressed in JAX, started from the default value
            # (a pure function has no previous call to warm-start from). A target that
            # cannot be reached is flagged in self._lnAs_ok instead of raising.
            lnAs, ok = self._find_lnAs_checked(cosmo_vec_der, sigma8_target)
            self._lnAs_ok = ok
            return jnp.exp(lnAs) / 1e10, lnAs
        self._lnAs_ok = True
        sigma8_target = float(sigma8_target)
        lnAs_init = self._pvd['ln10^{10}A_s']
        if not (np.isfinite(lnAs_init) and self._LNAS_MIN <= lnAs_init <= self._LNAS_MAX):
            lnAs_init = self._LNAS_DEFAULT
        lnAs = float(self._find_lnAs(
            cosmo_vec_der, jnp.float64(sigma8_target), jnp.float64(lnAs_init)))
        if not self._lnAs_solution_ok(cosmo_vec_der, lnAs, sigma8_target):
            lnAs = self._solve_lnAs_bracketed(cosmo_vec_der, sigma8_target)
        A_s = np.exp(lnAs) / 1e10
        return A_s, lnAs

    def _solve_lnAs_bracketed(self, cosmo_vec_der, sigma8_target):
        """Bisection for sigma_8(ln A_s) = target inside [_LNAS_MIN, _LNAS_MAX]."""
        lo, hi = self._LNAS_MIN, self._LNAS_MAX
        s_lo = float(self._sigma8_of_lnAs(cosmo_vec_der, jnp.float64(lo)))
        s_hi = float(self._sigma8_of_lnAs(cosmo_vec_der, jnp.float64(hi)))
        if not (np.isfinite(s_lo) and np.isfinite(s_hi) and s_lo < sigma8_target < s_hi):
            # leave a clean starting value for the next call before reporting the failure
            self.cosmo_params["A_s"] = float(np.exp(self._LNAS_DEFAULT) / 1e10)
            raise ValueError(
                f"sigma_8 = {sigma8_target} cannot be reached with ln(10^10 A_s) in "
                f"[{lo}, {hi}] at this cosmology (sigma_8 at the two ends: {s_lo}, {s_hi})")
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(self._sigma8_of_lnAs(cosmo_vec_der, jnp.float64(mid))) < sigma8_target:
                lo = mid
            else:
                hi = mid
        lnAs = 0.5 * (lo + hi)
        if not self._lnAs_solution_ok(cosmo_vec_der, lnAs, sigma8_target):
            self.cosmo_params["A_s"] = float(np.exp(self._LNAS_DEFAULT) / 1e10)
            raise ValueError(
                f"sigma_8 -> A_s solve did not converge for sigma_8 = {sigma8_target} "
                f"(the emulated sigma_8 is not monotonic inside [{self._LNAS_MIN}, {self._LNAS_MAX}])")
        return lnAs

    # ---- Analytic primordial rescaling (cnc_params["emulator_primordial_rescaling"]) ----------
    # See emulators.make_predict_fns_primordial_rescaling. The networks are evaluated at a fixed
    # reference (ln10^10 A_s, n_s) inside their training range; the linear P(k) is rescaled in
    # closed form to the requested (A_s, n_s), which may then take any value. sigma_8 is DEFINED
    # as the top-hat sigma(8 Mpc/h) of the rescaled z = 0 P(k) (the spectrum the mass function is
    # fed), so the sigma_8 <-> A_s relation is exact: sigma_8^2 is proportional to A_s at fixed
    # other parameters, and no iterative solve is made in the "sigma_8" amplitude mode.

    def _init_primordial_rescaling(self):
        """Read the option and, if set, wrap the four prediction functions."""
        self._primordial_rescaling = bool(self.cnc_params.get("emulator_primordial_rescaling", False))
        if not self._primordial_rescaling:
            return
        from cosmocnc_jax.emulators import make_predict_fns_primordial_rescaling
        self._lnAs_ref = float(self.cnc_params.get("emulator_primordial_lnAs_ref", 3.0))
        self._ns_ref = float(self.cnc_params.get("emulator_primordial_ns_ref", 0.96))
        # kept for diagnostics: the unwrapped functions (network inputs as given)
        self._predict_fns_direct = (self._predict_H, self._predict_DA,
                                    self._predict_pk_batch, self._predict_der)
        self._predict_H, self._predict_DA, self._predict_pk_batch, self._predict_der = \
            make_predict_fns_primordial_rescaling(
                self._predict_fns_direct, self._emu_param_orders, self._k_arr,
                self._lnAs_ref, self._ns_ref)
        self.logger.info(f"emulator_primordial_rescaling: networks evaluated at ln10^10 A_s = "
                         f"{self._lnAs_ref}, n_s = {self._ns_ref}; P(k) rescaled analytically")

    def _pvd_at_primordial_ref(self):
        """Copy of the emulator input dictionary with (ln10^10 A_s, n_s) at the reference."""
        pvd = dict(self._pvd)
        pvd['ln10^{10}A_s'] = self._lnAs_ref
        pvd['n_s'] = self._ns_ref
        return pvd

    def _sigma8_at_lnAs_ref(self):
        """Top-hat sigma(8 Mpc/h) of the z = 0 P(k) at the current cosmology and n_s, with the
        amplitude at the reference ln10^10 A_s."""
        from cosmocnc_jax.emulators import build_cosmo_vec, tophat_sigma_R
        pkl_keys = [k for k in self._emu_param_orders['pkl'] if k != 'z_pk_save_nonclass']
        pvd = dict(self._pvd)
        pvd['ln10^{10}A_s'] = self._lnAs_ref
        pk0 = self._predict_pk_batch(build_cosmo_vec(pvd, pkl_keys), jnp.zeros(1))
        return tophat_sigma_R(self._k_arr, jnp.reshape(pk0, (-1,)), 8.0 / self.cosmo_params["h"])

    def _set_amplitude_primordial_rescaling(self):
        """Closed-form amplitude: sets A_s (and the emulator-input ln10^10 A_s) from sigma_8 in
        the "sigma_8" mode, and returns the sigma_8 of the current cosmology in both modes."""
        sigma8_ref = self._sigma8_at_lnAs_ref()
        if self.amplitude_parameter == "sigma_8":
            sigma8 = self.cosmo_params["sigma_8"]
            xp = xp_for(sigma8, sigma8_ref)
            lnAs = self._lnAs_ref + 2.0 * xp.log(sigma8 / sigma8_ref)
            A_s = xp.exp(lnAs) / 1e10
            self.cosmo_params["A_s"] = to_float(A_s)
            self.As = self.cosmo_params["A_s"]
            self._pvd['ln10^{10}A_s'] = to_float(lnAs)
            self._lnAs_ok = True
            return to_float(sigma8)
        lnAs = self._pvd['ln10^{10}A_s']
        xp = xp_for(lnAs, sigma8_ref)
        return to_float(sigma8_ref * xp.exp(0.5 * (lnAs - self._lnAs_ref)))

    def _build_classy_sz_jax_wrappers(self):
        """Background / power-spectrum wrapper objects of the classy_sz_jax branch. With the
        primordial rescaling they are given the reference (ln10^10 A_s, n_s) as network inputs
        (background quantities do not depend on them) and the P(k) rescaling factor."""
        rescale = getattr(self, "_primordial_rescaling", False)
        pvd = self._pvd_at_primordial_ref() if rescale else self._pvd
        self.power_spectrum = classy_sz_jax_cosmo(self.classy, self.cosmo_params, pvd)
        self.background_cosmology = classy_sz_jax_cosmo(self.classy, self.cosmo_params, pvd)
        if rescale:
            self.power_spectrum._primordial = (self._pvd['ln10^{10}A_s'], self._pvd['n_s'],
                                               self._lnAs_ref, self._ns_ref)
            self.background_cosmology._primordial = self.power_spectrum._primordial
        if hasattr(self, '_predict_H'):
            self.background_cosmology._predict_H = self._predict_H
            self.background_cosmology._h_param_order = self._emu_param_orders['h']
        self.background_cosmology.H0.value = self.cosmo_params["h"]*100.

    def _extract_derived_from_jax(self):
        """Extract derived cosmological quantities using direct DER emulator."""
        from cosmocnc_jax.emulators import build_cosmo_vec

        rescale = getattr(self, "_primordial_rescaling", False)
        if rescale:
            # closed form: no iterative solve, valid for any amplitude
            sigma8_rescaled = self._set_amplitude_primordial_rescaling()
        # If sigma_8 is the amplitude parameter, find A_s first
        elif self.amplitude_parameter == "sigma_8":
            sigma8_target = self.cosmo_params["sigma_8"]
            A_s, lnAs = self._find_As_from_sigma8_jax(sigma8_target)
            self.cosmo_params["A_s"] = A_s
            self.As = A_s
            self._pvd['ln10^{10}A_s'] = lnAs

        # Direct DER emulator call (bypasses Cython)
        cosmo_vec_der = build_cosmo_vec(self._pvd, self._emu_param_orders['der'])
        der = self._predict_der(cosmo_vec_der)
        # der array: [100*theta_s, sigma8, YHe, z_reio, Neff, tau_rec, z_rec, rs_rec, ra_rec, ...]
        # (with the primordial rescaling der[1] is the sigma8 at the REFERENCE spectrum: not used)
        self.sigma8 = sigma8_rescaled if rescale else to_float(der[1])
        self.cosmo_params["sigma_8"] = self.sigma8
        self.N_eff = to_float(der[4])
        self.z_CMB = to_float(der[6])  # z_rec

        if self.amplitude_parameter == "A_s":
            self.As = self.cosmo_params["A_s"]

        # D_CMB from DER emulator: der[8] = ra_rec (comoving dist to recomb in Mpc)
        # D_CMB = da_rec = ra_rec / (1 + z_rec) = angular diameter distance at recombination
        self.D_CMB = to_float(der[8]) / (1. + self.z_CMB)

        if not hasattr(self, 'T_CMB_0'):
            self.T_CMB_0 = self.classy.T_cmb()

        h = self.cosmo_params["h"]
        deg_ncdm = _DEG_NCDM_PER_MODEL.get(self.cnc_params['cosmo_model'], 1)
        Ob = self._pvd['omega_b'] / h**2
        Ocdm = self._pvd['omega_cdm'] / h**2
        m_ncdm = self._pvd.get('m_ncdm', 0.06)
        Oncdm = deg_ncdm * m_ncdm / (93.14 * h**2)
        self._set_om_budget(Ob=Ob, Ocdm=Ocdm, Oncdm=Oncdm, deg_ncdm=deg_ncdm)

    def _set_om_budget(self, Ob, Ocdm, Oncdm, deg_ncdm):
        """Populate self.Omega_nu, self.cosmo_params['Onu0'], and the
        Omega-budget attributes used by _Omega_m_z_nonu. Shared by all
        cosmology backends (classy_sz_jax, hmfast, cobaya) so the same
        Delta-conversion formula is fed consistent components."""
        self.Omega_nu = to_float(Oncdm)
        self.cosmo_params["Onu0"] = self.Omega_nu
        self._Om0 = Ocdm + Ob + Oncdm
        self._Om0_nonu = self._Om0 - Oncdm

        h = self.cosmo_params["h"]
        sigma_B = 5.670374419e-8
        _c = 2.99792458e8
        _G = 6.67428e-11
        _Mpc_m = 3.085677581282e22
        Og = (4. * sigma_B / _c * self.T_CMB_0**4) / (
            3. * _c**2 * 1e10 * h**2 / _Mpc_m**2 / 8. / np.pi / _G)
        N_ur = self.N_eff - deg_ncdm * _NCDM_NEFF_CONTRIBUTION
        Our = N_ur * 7./8. * (4./11.)**(4./3.) * Og
        self._Or0 = Our + Og
        self._Ol0 = 1. - Og - Ob - Ocdm - Oncdm - Our

    def _cobaya_set_om_budget(self):
        """Populate Omega budget for the cobaya backend.

        Cobaya does not feed us _pvd; read Ob/Ocdm/Oncdm from cosmo_params
        instead. T_CMB_0 and N_eff are not exposed by cobaya_cosmo so default
        them to FIRAS / lcdm if unset.
        """
        if not hasattr(self, "T_CMB_0"):
            self.T_CMB_0 = 2.7255
        if not hasattr(self, "N_eff"):
            self.N_eff = self.cosmo_params.get("N_eff", 3.046)
        Ob = self.cosmo_params["Ob0"]
        Oncdm = self.cosmo_params.get("Onu0", 0.0)
        Ocdm = self.cosmo_params["Om0"] - Ob - Oncdm
        deg_ncdm = _DEG_NCDM_PER_MODEL.get(self.cnc_params["cosmo_model"], 1)
        self._set_om_budget(Ob=Ob, Ocdm=Ocdm, Oncdm=Oncdm, deg_ncdm=deg_ncdm)

    def _compute_sigma_M_at_z(self, M_phys_vec, z_vec):
        """sigma(M, z) on a (n_z, n_M) grid using the JAX PKL emulator + FFTLog.

        Args:
            M_phys_vec: 1D array of physical masses in Msun (cosmocnc_jax
                convention — same units the HMF expects).
            z_vec: 1D array of redshifts.

        Returns:
            sigma_matrix of shape (len(z_vec), len(M_phys_vec)).

        Mirrors the FFTLog machinery in cnc.py:get_hmf. Caches TophatVar
        on self so re-creation cost is paid once per cosmology object.
        """
        from cosmocnc_jax.emulators import build_cosmo_vec
        from cosmocnc_jax.hmf import build_batch_sigma_fns, batch_sigma_R_from_tophat
        from mcfit import TophatVar

        pkl_keys = [k for k in self._emu_param_orders['pkl']
                    if k != 'z_pk_save_nonclass']
        cosmo_vec_pkl = build_cosmo_vec(self._pvd, pkl_keys)
        pk_batch = self._predict_pk_batch(cosmo_vec_pkl, jnp.asarray(z_vec))

        # rho_m in Msun/Mpc^3 -- matches cnc.py:1511
        rho_c_0 = self.background_cosmology.critical_density(0.).value
        # convert g/cm^3 → Msun/Mpc^3 via cnc.py's constants(): mpc^3 / solar * 1e3
        # We reuse the cosmology object's already-set background_cosmology.
        from cosmocnc_jax.hmf import constants as _hmf_constants
        _c = _hmf_constants()
        if jax.config.jax_enable_x64:
            rho_c_0 = rho_c_0 * _c.mpc**3 / _c.solar * 1e3
        else:
            # fp32-safe order: mpc^3 ~ 2.9e67 overflows float32; group as
            # mpc^3/solar ~ 1.5e37 (in range).  [fp32-compat 2026-07-10]
            rho_c_0 = rho_c_0 * 1e3 * (_c.mpc**3 / _c.solar)
        rho_m = rho_c_0 * self.cosmo_params["Om0"]

        if self.cnc_params.get("fft_mode", "exact") in ("tpu", "tpu_direct"):
            # TPU path: FFT-free direct-quadrature sigma (the mcfit FFTLog forces
            # complex128 and cannot lower on TPU).  [TPU-compat 2026-06-15]
            from cosmocnc_jax.hmf import batch_sigma_R_direct
            sigma_matrix, _, _ = batch_sigma_R_direct(
                self._k_arr, pk_batch, jnp.asarray(M_phys_vec), rho_m,
                type_deriv="analytical")
        else:
            if not hasattr(self, '_tv0_mc'):
                k_arr_np = np.asarray(self._k_arr)
                self._tv0_mc = TophatVar(k_arr_np, lowring=True, deriv=0, backend='jax')
                self._tv1_mc = TophatVar(k_arr_np, lowring=True, deriv=1, backend='jax')
                self._batch_sigma_fns_mc = build_batch_sigma_fns(
                    self._tv0_mc, self._tv1_mc, self._k_arr, type_deriv="analytical")

            sigma_matrix, _, _ = batch_sigma_R_from_tophat(
                self._tv0_mc, self._tv1_mc, pk_batch, self._k_arr,
                jnp.asarray(M_phys_vec), rho_m,
                type_deriv="analytical",
                _cached_fns=self._batch_sigma_fns_mc)
        return sigma_matrix

    def compute_log_m500c_over_m200c_grid(self, z_tab, lnM_tab_phys_1e14,
                                          n_sigma_grid=200, margin=2.0):
        """JAX-native M_200c → M_500c grid via classy_sz's virial-intermediate
        path: σ-based B13 c_vir, NFW Newton for M_vir, then NFW Newton for M_500c.

        Args:
            z_tab: 1D array of redshifts.
            lnM_tab_phys_1e14: 1D array of ln(M_200c / 1e14 Msun), in physical
                Msun units (matches the SR's x0 convention).
            n_sigma_grid: number of mass points for the internal sigma(M, z) grid.
                Default 200; the M_vir Newton interpolates against this.
            margin: factor of mass-range extension on each side of [M_min, M_max]
                so the M_vir Newton's working range stays inside the sigma grid.

        Returns:
            log(M_500c / M_200c) on the (z, lnM) grid, shape
            (len(z_tab), len(lnM_tab_phys_1e14)).
        """
        from cosmocnc_jax.mass_conversion import (
            log_m500c_over_m200c_grid_virial,
            growth_factor_carroll_press_turner,
        )
        from cosmocnc_jax.hmf import constants as _hmf_constants

        z_tab = jnp.asarray(z_tab)
        lnM_tab_phys_1e14 = jnp.asarray(lnM_tab_phys_1e14)
        # M_200c grid in physical Msun
        M_200c_vec = jnp.exp(lnM_tab_phys_1e14) * 1e14

        # Sigma grid: span [M_min/margin, M_max*margin] in physical Msun, so the
        # M_vir Newton (which can wander ~10-20% from M_200c) stays inside.
        lnM_min = lnM_tab_phys_1e14[0] + jnp.log(1e14) - jnp.log(margin)
        lnM_max = lnM_tab_phys_1e14[-1] + jnp.log(1e14) + jnp.log(margin)
        logM_grid_for_sigma = jnp.linspace(lnM_min, lnM_max, n_sigma_grid)
        M_for_sigma = jnp.exp(logM_grid_for_sigma)

        sigma_grid = self._compute_sigma_M_at_z(M_for_sigma, z_tab)

        # Cosmology side: D(z), Omega_m(z), rho_crit(z) in Msun/Mpc^3
        Om0 = self._Om0
        OL0 = self._Ol0
        Or0 = self._Or0
        D_z_tab = growth_factor_carroll_press_turner(z_tab, Om0, OL0)

        z1 = 1.0 + z_tab
        Ez2 = Om0 * z1**3 + OL0 + Or0 * z1**4
        Om_z_tab = Om0 * z1**3 / Ez2

        h = self.cosmo_params["h"]
        if jax.config.jax_enable_x64:
            rho_c_0_in_Msun_Mpc3 = (
                self.background_cosmology.critical_density(0.).value
                * _hmf_constants().mpc**3 / _hmf_constants().solar * 1e3
            )
        else:
            # fp32-safe order (see the sigma-matrix site above).
            # [fp32-compat 2026-07-10]
            rho_c_0_in_Msun_Mpc3 = (
                self.background_cosmology.critical_density(0.).value
                * 1e3 * (_hmf_constants().mpc**3 / _hmf_constants().solar)
            )
        rho_c_z_tab = rho_c_0_in_Msun_Mpc3 * Ez2

        return log_m500c_over_m200c_grid_virial(
            M_200c_vec, z_tab, rho_c_z_tab, Om_z_tab, D_z_tab,
            logM_grid_for_sigma, sigma_grid)

    def compute_log_mvir_over_m200c_grid(self, z_tab, lnM_tab_phys_1e14,
                                         n_sigma_grid=200, margin=2.0):
        """JAX-native (z, lnM_200c) → ln(M_vir/M_200c) grid via the same
        sigma-based-B13 virial path as compute_log_m500c_over_m200c_grid
        (exposes the M_vir intermediate; Castro23 HMF support). Identical
        argument/units contract as that method.
        """
        from cosmocnc_jax.mass_conversion import (
            log_mvir_over_m200c_grid_virial,
            growth_factor_carroll_press_turner,
        )
        from cosmocnc_jax.hmf import constants as _hmf_constants

        z_tab = jnp.asarray(z_tab)
        lnM_tab_phys_1e14 = jnp.asarray(lnM_tab_phys_1e14)
        M_200c_vec = jnp.exp(lnM_tab_phys_1e14) * 1e14

        lnM_min = lnM_tab_phys_1e14[0] + jnp.log(1e14) - jnp.log(margin)
        lnM_max = lnM_tab_phys_1e14[-1] + jnp.log(1e14) + jnp.log(margin)
        logM_grid_for_sigma = jnp.linspace(lnM_min, lnM_max, n_sigma_grid)
        M_for_sigma = jnp.exp(logM_grid_for_sigma)

        sigma_grid = self._compute_sigma_M_at_z(M_for_sigma, z_tab)

        Om0 = self._Om0
        OL0 = self._Ol0
        Or0 = self._Or0
        D_z_tab = growth_factor_carroll_press_turner(z_tab, Om0, OL0)

        z1 = 1.0 + z_tab
        Ez2 = Om0 * z1**3 + OL0 + Or0 * z1**4
        Om_z_tab = Om0 * z1**3 / Ez2

        if jax.config.jax_enable_x64:
            rho_c_0_in_Msun_Mpc3 = (
                self.background_cosmology.critical_density(0.).value
                * _hmf_constants().mpc**3 / _hmf_constants().solar * 1e3
            )
        else:
            rho_c_0_in_Msun_Mpc3 = (
                self.background_cosmology.critical_density(0.).value
                * 1e3 * (_hmf_constants().mpc**3 / _hmf_constants().solar)
            )
        rho_c_z_tab = rho_c_0_in_Msun_Mpc3 * Ez2

        return log_mvir_over_m200c_grid_virial(
            M_200c_vec, z_tab, rho_c_z_tab, Om_z_tab, D_z_tab,
            logM_grid_for_sigma, sigma_grid)

    def _Omega_m_z_nonu(self, z):
        """Omega_m(z) without neutrinos — for Delta conversion.
        Matches classy.pyx get_delta_mean_from_delta_crit_at_z (lines 3266-3275)."""
        z1 = 1. + z
        return self._Om0_nonu * z1**3 / (
            self._Om0 * z1**3 + self._Ol0 + self._Or0 * z1**4)

    # --------------------------------------------------------------
    # hmfast backend
    # --------------------------------------------------------------

    def _hmfast_param_kwargs(self):
        """Map cosmocnc cosmo_params -> hmfast.Cosmology constructor kwargs.

        Uses the same ln(10^10 A_s) packing as the classy_sz_jax branch so
        derived quantities (sigma8, z_rec, ...) are computed by the same
        cosmopower NN with the same inputs.
        """
        cp = self.cosmo_params
        h = cp["h"]
        kwargs = {
            "H0": h * 100.,
            "omega_b": cp["Ob0"] * h**2,
            "omega_cdm": (cp["Om0"] - cp["Ob0"]) * h**2,
            "ln1e10A_s": float(np.log(cp.get("A_s", 2.1e-9) * 1e10)),
            "n_s": cp["n_s"],
            "tau_reio": cp["tau_reio"],
            "m_ncdm": cp.get("m_nu", 0.06),
        }
        # Optional model-specific extras.
        if "w0" in cp:
            kwargs["w0_fld"] = cp["w0"]
        if "N_eff" in cp:
            # In hmfast, N_ur is the number of *ultra-relativistic* species
            # (excluding the massive neutrino). Match classy_szfast which uses
            # N_ur = Neff - deg_ncdm * (4/11)^(1/3) ... but for default
            # deg_ncdm=1 with one massive species treated as ncdm, this is
            # roughly Neff - 1.0132. Use 2.0328 (the lcdm default Neff=3.046
            # convention) when not overridden.
            pass
        return kwargs

    def _init_hmfast_cosmology(self):
        """Construct the hmfast.Cosmology instance, resolve A_s from sigma_8
        if needed, populate derived quantities (z_CMB, D_CMB, sigma8, ...),
        then build the JIT-compatible predict functions and the wrappers used
        by the rest of cosmocnc_jax.

        For exact parity with classy_sz_jax, the JIT'd predict functions and
        the sigma8->A_s solver internally use the same cosmopower NN that
        classy_sz_jax uses (via ``cosmocnc_jax.emulators``). hmfast.Cosmology
        is still the user-facing cosmology object exposed through
        ``self._hmfast_cosmo`` and through the ``background_cosmology`` /
        ``power_spectrum`` wrappers, so callers see hmfast's API and methods.
        """
        Cosmology = self._hmfast.Cosmology

        # Set up the cosmocnc_jax.emulators (same NN as classy_sz_jax) and
        # the sigma8->lnAs solver. The full _predict_* JIT functions are
        # built *after* A_s is resolved so pk_power_fac is extracted with
        # the resolved-A_s pvd -- matching classy_sz_jax's order exactly.
        self._init_classy_predict_fns_for_hmfast()

        # If sigma_8 is the amplitude parameter, solve for ln(10^10 A_s)
        # using the SAME NN as classy_sz_jax (via _find_lnAs).
        if self.amplitude_parameter == "sigma_8":
            sigma8_target = float(self.cosmo_params["sigma_8"])
            A_s_solved, lnAs_solved = self._find_As_from_sigma8_jax(sigma8_target)
            self.cosmo_params["A_s"] = A_s_solved
            self.As = A_s_solved
            self._pvd["ln10^{10}A_s"] = float(lnAs_solved)
        elif self.amplitude_parameter == "A_s":
            self.As = self.cosmo_params["A_s"]

        # Now extract pk_power_fac and finalise the predict_* JIT functions.
        self._finalize_classy_predict_fns_for_hmfast()

        # Build the user-facing hmfast.Cosmology with the resolved A_s.
        kwargs = self._hmfast_param_kwargs()
        hmf_cosmo = Cosmology(emulator_set=self._hmfast_emu_set, **kwargs)
        for _key in ("HZ", "DAZ", "PKL", "DER"):
            hmf_cosmo._load_emulator(_key)
        self._hmfast_cosmo = hmf_cosmo

        # Extract derived (sigma8, z_CMB, D_CMB, _Om0, ...) using the SAME
        # classy NN -- bit-identical to classy_sz_jax derived quantities.
        self._extract_derived_from_hmfast_via_classy_nn()

        # Wrappers used by the rest of cosmocnc_jax (background_cosmology +
        # power_spectrum). These delegate to hmfast.Cosmology methods so the
        # user sees a genuine hmfast cosmology API at the high level.
        self.power_spectrum = hmfast_jax_cosmo(self, self._hmfast_cosmo, self.cosmo_params)
        self.background_cosmology = hmfast_jax_cosmo(self, self._hmfast_cosmo, self.cosmo_params)
        self.background_cosmology.H0.value = self.cosmo_params["h"] * 100.

        # Mass conversion helpers — implement the classy_sz formulas in pure
        # Python so existing consumers (compare_hmf.py tutorial) keep working.
        self.get_delta_mean_from_delta_crit_at_z = np.vectorize(
            lambda delta_crit, z: float(delta_crit) / float(self._Omega_m_z_nonu(jnp.float64(z)))
        )
        self.get_m500c_to_m200c_at_z_and_M = self._not_implemented_mass_conv("m500c->m200c")
        self.get_m200c_to_m500c_at_z_and_M = self._not_implemented_mass_conv("m200c->m500c")
        self.get_c200c_at_m_and_z = self._not_implemented_mass_conv("c200c")
        self.get_dndlnM_at_z_and_M = self._not_implemented_mass_conv("dndlnM")

    def _not_implemented_mass_conv(self, name):
        def _f(*args, **kwargs):
            raise NotImplementedError(
                f"{name!r} mass conversion is not available with the hmfast "
                f"backend; use cosmology_tool='classy_sz_jax' for that helper.")
        return _f

    def _init_classy_predict_fns_for_hmfast(self):
        """Set up the cosmocnc_jax.emulators state used by the cnc.py fast
        path. Loads classy_szfast's float32 cosmopower NN (same as the
        classy_sz_jax branch) and builds the sigma8->lnAs solver. The
        actual ``_predict_*`` JIT functions (which capture ``pk_power_fac``
        as a constant) are wired later by
        ``_finalize_classy_predict_fns_for_hmfast`` so that ``pk_power_fac``
        is extracted with the RESOLVED A_s pvd -- which is what the
        classy_sz_jax branch effectively does.
        """
        from cosmocnc_jax.emulators import (init_emulators, make_sigma8_solver, make_sigma8_function,
                                            make_sigma8_solver_checked)

        self._emu, self._emu_param_orders, self._z_interp = init_emulators(
            self.cnc_params['cosmo_model'])

        # Build the sigma8 solver and a temporary predict_der right away --
        # both are needed before we resolve A_s.
        from cosmocnc_jax.emulators import _call_emulator

        @jax.jit
        def _predict_der_tmp(cosmo_vec_der):
            return _call_emulator(self._emu['der'], cosmo_vec_der)
        self._predict_der = _predict_der_tmp

        lnAs_index = self._emu_param_orders['der'].index('ln10^{10}A_s')
        self._find_lnAs = make_sigma8_solver(self._emu['der'], lnAs_index)
        self._sigma8_of_lnAs = make_sigma8_function(self._emu['der'], lnAs_index)
        self._find_lnAs_checked = make_sigma8_solver_checked(
            self._emu['der'], lnAs_index, self._LNAS_MIN, self._LNAS_MAX,
            self._LNAS_DEFAULT, self._SIGMA8_RTOL)
        self._lnAs_index = lnAs_index

    def _finalize_classy_predict_fns_for_hmfast(self):
        """Extract ``pk_power_fac`` and ``k_arr`` from a standalone
        ``Class_szfast`` (no Cython needed) using the resolved-A_s pvd, then
        build the JIT'd predict_* functions.

        This matches what ``cosmology_model.__init__(cosmology_tool=
        "classy_sz_jax")`` does (extract after find_As), guaranteeing
        byte-identical pk_power_fac with classy_sz_jax.
        """
        from cosmocnc_jax.emulators import make_predict_fns, _call_emulator
        from classy_szfast.classy_szfast import Class_szfast

        cosmo_model_idx = {
            'lcdm': 0, 'mnu': 1, 'neff': 2, 'wcdm': 3, 'ede': 4,
            'mnu-3states': 5, 'ede-v2': 6,
        }[self.cnc_params['cosmo_model']]
        csz = Class_szfast(params_settings={
            'jax': 1,
            'cosmo_model': cosmo_model_idx,
            'classy_sz_verbose': 'none',
        })
        z_test = 0.5
        pk_szfast, k_arr_np = csz.calculate_pkl_at_z(z_test, params_values_dict=self._pvd)
        pk_szfast = np.asarray(pk_szfast).ravel()
        self._k_arr = jnp.asarray(k_arr_np).ravel()

        cosmo_keys = [k for k in self._emu_param_orders['pkl']
                      if k != 'z_pk_save_nonclass']
        cosmo_vec = jnp.array([self._pvd[k] for k in cosmo_keys])
        input_vec = jnp.concatenate([cosmo_vec, jnp.array([z_test])])
        raw = np.asarray(_call_emulator(self._emu['pkl'], input_vec)).ravel()
        self._pk_power_fac = jnp.asarray(pk_szfast / np.power(10., raw))

        self._predict_H, self._predict_DA, self._predict_pk_batch, self._predict_der = \
            make_predict_fns(self._emu, self._emu_param_orders,
                             self._z_interp, self._pk_power_fac)

    def _extract_derived_from_hmfast_via_classy_nn(self):
        """Same as ``_extract_derived_from_jax`` but populated for the hmfast
        backend. Uses the classy-NN _predict_der to guarantee bit-identical
        derived quantities to classy_sz_jax."""
        from cosmocnc_jax.emulators import build_cosmo_vec

        cosmo_vec_der = build_cosmo_vec(self._pvd, self._emu_param_orders['der'])
        der = self._predict_der(cosmo_vec_der)
        self.sigma8 = float(der[1])
        self.cosmo_params["sigma_8"] = self.sigma8
        self.N_eff = float(der[4])
        self.z_CMB = float(der[6])  # z_rec
        # angular diameter distance to recombination: D_A = chi / (1+z)
        self.D_CMB = float(der[8]) / (1. + self.z_CMB)

        if not hasattr(self, "T_CMB_0"):
            self.T_CMB_0 = float(self._hmfast_cosmo.T_cmb)

        h = self.cosmo_params["h"]
        deg_ncdm = self._hmfast_cosmo.deg_ncdm
        Ob = self._pvd["omega_b"] / h**2
        Ocdm = self._pvd["omega_cdm"] / h**2
        m_ncdm = self._hmfast_cosmo.m_ncdm
        Oncdm = deg_ncdm * m_ncdm / (93.14 * h**2)
        self._set_om_budget(Ob=Ob, Ocdm=Ocdm, Oncdm=Oncdm, deg_ncdm=deg_ncdm)

    # --------------------------------------------------------------
    # CAMB backend (cosmology_tool="camb")
    # --------------------------------------------------------------
    #
    # Motivation: the classy_szfast cosmopower emulators are trained on a finite parameter box
    # (omega_cdm in [0.080, 0.200], ln10^10A_s in [2.5, 3.5], ...) and extrapolate silently
    # outside it. This backend replaces the four emulators (pkl, h, da, der) by a Boltzmann
    # code, keeping the rest of the pipeline untouched:
    #
    #   * ONE camb.get_results() per update_cosmology (~1.4 s at AccuracyBoost 1 on 4 cores;
    #     the retrieved linear P(k) is converged to 1e-4, the background exactly).
    #   * P(k,z): CAMB's linear matter power (var `camb_pk_var`, default delta_tot = total
    #     matter, the PKL emulator's convention) via get_matter_power_interpolator, evaluated
    #     on the emulator k grid _CAMB_K_ARR at the production redshift grid
    #     linspace(z_min, z_max, n_z); other redshifts are cubic-interpolated in z (ln P).
    #   * sigma_8 -> A_s: EXACT. CAMB runs at a reference A_s; sigma_8 of the tabulated z=0
    #     P(k) is computed with a fine top-hat quadrature and, since P_lin is proportional to
    #     A_s, the table is rescaled by (sigma8_target/sigma8_ref)^2 and A_s follows. So the
    #     P(k) fed to the HMF has EXACTLY the sampled sigma_8 under the code's own top-hat
    #     definition (the emulator path matches its own DER sigma_8 to ~2e-4).
    #   * H(z), D_A(z): CAMB's background evaluated directly at every requested z (no table).
    #   * theta_MC: CAMB's cosmomc_theta() (get_theta_mc returns it for this backend);
    #     z_CMB = CAMB's z_star, D_CMB = D_A(z_star).
    #   * Omega budget for the Delta_mean(z) conversion and the sigma-based mass conversion:
    #     _set_om_budget with Oncdm = m_nu/(93.14 h^2), the same convention as the other
    #     backends (CAMB's own omnuh2 differs by 0.1%, i.e. 7e-7 in Omega -- irrelevant).
    #
    # Interface: the backend exposes the SAME attributes the classy_sz_jax fast path in
    # cnc.get_hmf / _compute_sigma_M_at_z / the survey files consume (_pvd,
    # _emu_param_orders, _k_arr, _predict_H, _predict_DA, _predict_pk_batch, D_CMB, z_CMB,
    # sigma8, _Omega_m_z_nonu, background_cosmology/power_spectrum wrappers). The _predict_*
    # functions take the (cosmo_vec, z) signature for that reason but IGNORE cosmo_vec: they
    # read the current CAMB results object, which update_cosmology refreshes.

    def _resolve_density_params(self):
        """Fill Ob0/Om0 or Ob0h2/Oc0h2 from the other pair per cosmo_param_density
        (same three-way logic as the classy_sz_jax and hmfast branches)."""
        cp = self.cosmo_params
        h = cp["h"]
        mode = self.cnc_params["cosmo_param_density"]
        if mode == "critical":
            cp["Ob0h2"] = cp["Ob0"] * h**2
            cp["Oc0h2"] = (cp["Om0"] - cp["Ob0"]) * h**2
        elif mode == "physical":
            cp["Ob0"] = cp["Ob0h2"] / h**2
            cp["Om0"] = (cp["Oc0h2"] + cp["Ob0h2"]) / h**2
        elif mode == "mixed":
            cp["Ob0"] = cp["Ob0h2"] / h**2
            cp["Oc0h2"] = (cp["Om0"] - cp["Ob0"]) * h**2
        else:
            raise ValueError(f"unknown cosmo_param_density {mode!r}")

    def _init_camb_backend(self):
        import camb as _camb
        self._camb = _camb
        # The emulator backends switch float64 on as a side effect of importing classy_szfast; this
        # backend imports no such package, so the caller must enable it explicitly (the mass-conversion
        # Newton loops and the FFTLog sigma(M) path require float64 and fail obscurely without it).
        if not jax.config.jax_enable_x64:
            raise RuntimeError("cosmology_tool='camb' requires jax.config.update('jax_enable_x64', True) "
                               "before the model is built (float64 is not enabled in this process)")
        if self.cnc_params["cosmo_model"] != "mnu":
            raise ValueError("cosmology_tool='camb' implements cosmo_model='mnu' (flat LCDM + one "
                             f"massive neutrino state); got {self.cnc_params['cosmo_model']!r}")
        if self.amplitude_parameter not in ("sigma_8", "A_s"):
            raise ValueError(f"unknown amplitude parameter {self.amplitude_parameter!r}")
        self._camb_accuracy_boost = float(self.cnc_params.get("camb_accuracy_boost", 1.0))
        self._camb_pk_var = str(self.cnc_params.get("camb_pk_var", "delta_tot"))
        if self._camb_pk_var not in ("delta_tot", "delta_nonu"):
            raise ValueError(f"camb_pk_var must be 'delta_tot' or 'delta_nonu', got {self._camb_pk_var!r}")
        self._k_arr = jnp.asarray(_CAMB_K_ARR)
        self._z_pk_tab = np.linspace(float(self.cnc_params["z_min"]), float(self.cnc_params["z_max"]),
                                     int(self.cnc_params["n_z"]))
        assert self._z_pk_tab[0] > 0.0, "camb backend: z_min must be > 0 (z=0 is added internally)"
        self.T_CMB_0 = _CAMB_T_CMB_K
        self.N_eff = _CAMB_N_EFF
        self._emu_param_orders = {k: list(v) for k, v in _CAMB_PARAM_ORDERS.items()}
        self._resolve_density_params()
        self._camb_As_ref = float(self.cosmo_params.get("A_s", 2.1e-9))
        self._build_params_values_dict()
        self._camb_run()
        self._camb_build_wrappers()
        # mass-conversion helpers: the production path uses the JAX-native sigma-based grid
        # (compute_log_m500c_over_m200c_grid -> _compute_sigma_M_at_z); the classy Cython
        # helpers have no CAMB counterpart.
        self.get_delta_mean_from_delta_crit_at_z = np.vectorize(
            lambda delta_crit, z: float(delta_crit) / float(self._Omega_m_z_nonu(jnp.float64(z)))
        )
        self.get_m500c_to_m200c_at_z_and_M = self._not_implemented_mass_conv("m500c->m200c")
        self.get_m200c_to_m500c_at_z_and_M = self._not_implemented_mass_conv("m200c->m500c")
        self.get_c200c_at_m_and_z = self._not_implemented_mass_conv("c200c")
        self.get_dndlnM_at_z_and_M = self._not_implemented_mass_conv("dndlnM")
        self.logger.info(f"camb backend initialised: CAMB {self._camb.__version__}, AccuracyBoost "
                         f"{self._camb_accuracy_boost}, P(k) var {self._camb_pk_var}, n_k {len(_CAMB_K_ARR)}, "
                         f"n_z(P) {len(self._z_pk_tab)}; sigma8 {self.sigma8:.6f} -> ln10^10A_s "
                         f"{self._pvd['ln10^{10}A_s']:.6f}; theta_MC {self._camb_theta_mc:.8f}")

    @staticmethod
    def _camb_tophat_sigma(k, pk, R, n_fine=20000):
        """sigma(R) = sqrt( int dlnk k^3 P(k) W^2(kR) / (2 pi^2) ) on a fine log grid
        (log-log interpolation of the tabulated P). k in Mpc^-1, P in Mpc^3, R in Mpc."""
        k = np.asarray(k, dtype=float); pk = np.asarray(pk, dtype=float)
        assert np.all(pk > 0) and np.all(np.diff(k) > 0)
        lk = np.linspace(np.log(k[0]), np.log(k[-1]), n_fine)
        kk = np.exp(lk)
        P = np.exp(np.interp(lk, np.log(k), np.log(pk)))
        x = kk * R
        W = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
        return float(np.sqrt(np.trapezoid(kk**3 * P * W**2, lk) / (2.0 * np.pi**2)))

    def _camb_run(self):
        """One CAMB evaluation at the current cosmo_params: fills the P(k,z) table (rescaled to
        the sampled sigma_8 when that is the amplitude parameter), the results object used for
        H(z)/D_A(z), theta_MC, z_CMB, D_CMB, sigma8, A_s, and the Omega budget."""
        camb = self._camb
        cp = self.cosmo_params
        h = float(cp["h"])
        ombh2 = float(cp["Ob0h2"]); omch2 = float(cp["Oc0h2"])
        m_nu = float(cp.get("m_nu", 0.06)); tau = float(cp["tau_reio"]); n_s = float(cp["n_s"])
        As_run = self._camb_As_ref if self.amplitude_parameter == "sigma_8" else float(cp["A_s"])
        assert np.isfinite([h, ombh2, omch2, m_nu, tau, n_s, As_run]).all() and h > 0 and omch2 > 0 and As_run > 0

        p = camb.CAMBparams()
        p.set_cosmology(H0=100.0 * h, ombh2=ombh2, omch2=omch2, mnu=m_nu, num_massive_neutrinos=1,
                        nnu=_CAMB_N_EFF, tau=tau, TCMB=_CAMB_T_CMB_K)
        p.InitPower.set_params(As=As_run, ns=n_s)
        p.set_accuracy(AccuracyBoost=self._camb_accuracy_boost)
        # kmax: the docstring says "k is just k, not k/h" (Mpc^-1); 1.2*kmax/h covers the
        # emulator grid under either reading. The interpolator's kmax is asserted below.
        p.set_matter_power(redshifts=list(np.concatenate([self._z_pk_tab, [0.0]])),
                           kmax=1.2 * float(_CAMB_K_ARR[-1]) / h, silent=True)
        p.NonLinear = camb.model.NonLinear_none
        p.WantCls = False
        r = camb.get_results(p)
        self._camb_results = r

        PK = r.get_matter_power_interpolator(nonlinear=False, var1=self._camb_pk_var, var2=self._camb_pk_var,
                                             hubble_units=False, k_hunit=False, log_interp=True, extrap_kmax=None)
        assert PK.kmin <= _CAMB_K_ARR[0] and PK.kmax >= _CAMB_K_ARR[-1], \
            f"camb backend: interpolator k range [{PK.kmin}, {PK.kmax}] does not cover the emulator grid"
        assert PK.zmin <= 0.0 and PK.zmax >= self._z_pk_tab[-1]
        pk_tab = np.asarray([PK.P(float(z), _CAMB_K_ARR) for z in self._z_pk_tab], dtype=float)   # (n_z, n_k) Mpc^3
        pk_z0 = np.asarray(PK.P(0.0, _CAMB_K_ARR), dtype=float)
        assert np.isfinite(pk_tab).all() and (pk_tab > 0).all() and pk_tab.shape == (len(self._z_pk_tab), len(_CAMB_K_ARR))

        sigma8_ref = self._camb_tophat_sigma(_CAMB_K_ARR, pk_z0, 8.0 / h)
        if self.amplitude_parameter == "sigma_8":
            sigma8_target = float(cp["sigma_8"])
            scale = (sigma8_target / sigma8_ref)**2           # P_lin is exactly proportional to A_s
            A_s = As_run * scale
            pk_tab = pk_tab * scale
            self.sigma8 = sigma8_target
        else:
            A_s = As_run
            self.sigma8 = sigma8_ref
        self.As = A_s
        cp["A_s"] = A_s
        cp["sigma_8"] = self.sigma8
        self._camb_As_ref = A_s                                # next update starts from here
        self._pvd["ln10^{10}A_s"] = float(np.log(A_s * 1e10))
        self._pk_tab = pk_tab
        self._camb_sigma8_internal = float(r.get_sigma8_0()) * (float(np.sqrt(A_s / As_run)))   # CAMB's own quadrature, for diagnostics

        self._camb_theta_mc = float(r.cosmomc_theta())
        derived = r.get_derived_params()
        self.z_CMB = float(derived["zstar"])
        self.D_CMB = float(r.angular_diameter_distance(self.z_CMB))
        assert 900.0 < self.z_CMB < 1200.0 and self.D_CMB > 0

        Ob = ombh2 / h**2; Ocdm = omch2 / h**2; Oncdm = m_nu / (93.14 * h**2)
        self._set_om_budget(Ob=Ob, Ocdm=Ocdm, Oncdm=Oncdm, deg_ncdm=1)

    def _camb_pk_at_z(self, z_vec):
        """Linear P(k,z) on _CAMB_K_ARR at the requested redshifts: the exact table rows when
        z_vec IS the production grid, else a cubic interpolation of ln P in z (asserted in range)."""
        z = np.asarray(z_vec, dtype=float).ravel()
        if z.shape == self._z_pk_tab.shape and np.allclose(z, self._z_pk_tab, rtol=0.0, atol=1e-10):
            return jnp.asarray(self._pk_tab)
        assert z.min() >= self._z_pk_tab[0] - 1e-12 and z.max() <= self._z_pk_tab[-1] + 1e-12, \
            f"camb backend: P(k) requested at z in [{z.min()}, {z.max()}] outside the tabulated [{self._z_pk_tab[0]}, {self._z_pk_tab[-1]}]"
        from scipy.interpolate import CubicSpline
        lnP = CubicSpline(self._z_pk_tab, np.log(self._pk_tab), axis=0)(z)
        return jnp.asarray(np.exp(lnP))

    def _camb_build_wrappers(self):
        r_get = lambda: self._camb_results

        def _predict_H(cosmo_vec, z_vec):                       # H/c in 1/Mpc (emulator convention)
            z = np.asarray(z_vec, dtype=float)
            return jnp.asarray(np.asarray(r_get().hubble_parameter(z), dtype=float) / _CAMB_C_KMS)

        def _predict_DA(cosmo_vec, z_vec):                      # D_A in Mpc
            z = np.asarray(z_vec, dtype=float)
            return jnp.asarray(np.asarray(r_get().angular_diameter_distance(z), dtype=float))

        def _predict_pk_batch(cosmo_vec, z_vec):                # (n_z, n_k) P(k,z) in Mpc^3
            return self._camb_pk_at_z(z_vec)

        self._predict_H = _predict_H
        self._predict_DA = _predict_DA
        self._predict_pk_batch = _predict_pk_batch
        self.power_spectrum = camb_jax_cosmo(self, self.cosmo_params)
        self.background_cosmology = camb_jax_cosmo(self, self.cosmo_params)
        self.background_cosmology.H0.value = self.cosmo_params["h"] * 100.


    def update_cosmology(self,cosmo_params_new,cosmology_tool = "astropy"):

        self.cosmo_params = cosmo_params_new

        if cosmology_tool == "classy_sz_jax":
            # Resolve density parameters consistently with __init__ so that
            # _build_params_values_dict uses correct Ob0 / Om0 from the
            # updated Ob0h2 / Oc0h2 / h values.
            if self.cnc_params["cosmo_param_density"] == "critical":
                self.cosmo_params["Ob0h2"] = self.cosmo_params["Ob0"] * self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = (self.cosmo_params["Om0"] - self.cosmo_params["Ob0"]) * self.cosmo_params["h"]**2
            elif self.cnc_params["cosmo_param_density"] == "physical":
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"] / self.cosmo_params["h"]**2
                self.cosmo_params["Om0"] = (self.cosmo_params["Oc0h2"] + self.cosmo_params["Ob0h2"]) / self.cosmo_params["h"]**2
            elif self.cnc_params["cosmo_param_density"] == "mixed":
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"] / self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = (self.cosmo_params["Om0"] - self.cosmo_params["Ob0"]) * self.cosmo_params["h"]**2

            # Fast path: just update params_values_dict, NO compute_class_szfast()
            self._build_params_values_dict()

            # Re-extract derived quantities from JAX emulator (fast: ~ms)
            self._extract_derived_from_jax()

            # Update wrappers with new params
            self._build_classy_sz_jax_wrappers()

        elif cosmology_tool == "hmfast":

            # Resolve density parameters consistently with __init__.
            if self.cnc_params["cosmo_param_density"] == "critical":
                self.cosmo_params["Ob0h2"] = self.cosmo_params["Ob0"] * self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = (self.cosmo_params["Om0"] - self.cosmo_params["Ob0"]) * self.cosmo_params["h"]**2
            elif self.cnc_params["cosmo_param_density"] == "physical":
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"] / self.cosmo_params["h"]**2
                self.cosmo_params["Om0"] = (self.cosmo_params["Oc0h2"] + self.cosmo_params["Ob0h2"]) / self.cosmo_params["h"]**2
            elif self.cnc_params["cosmo_param_density"] == "mixed":
                self.cosmo_params["Ob0"] = self.cosmo_params["Ob0h2"] / self.cosmo_params["h"]**2
                self.cosmo_params["Oc0h2"] = (self.cosmo_params["Om0"] - self.cosmo_params["Ob0"]) * self.cosmo_params["h"]**2

            self._build_params_values_dict()

            # Solve A_s from sigma_8 using the shared classy NN solver.
            if self.amplitude_parameter == "sigma_8":
                sigma8_target = float(self.cosmo_params["sigma_8"])
                A_s_solved, lnAs_solved = self._find_As_from_sigma8_jax(sigma8_target)
                self.cosmo_params["A_s"] = A_s_solved
                self.As = A_s_solved
                self._pvd["ln10^{10}A_s"] = float(lnAs_solved)
            elif self.amplitude_parameter == "A_s":
                self.As = self.cosmo_params["A_s"]

            # Cheap pytree update of the hmfast.Cosmology with new params.
            kwargs = self._hmfast_param_kwargs()
            self._hmfast_cosmo = self._hmfast_cosmo.update(**kwargs)

            # Re-extract derived (sigma8, z_CMB, D_CMB, _Om0...) from classy NN.
            self._extract_derived_from_hmfast_via_classy_nn()

            self.power_spectrum = hmfast_jax_cosmo(self, self._hmfast_cosmo, self.cosmo_params)
            self.background_cosmology = hmfast_jax_cosmo(self, self._hmfast_cosmo, self.cosmo_params)
            self.background_cosmology.H0.value = self.cosmo_params["h"] * 100.

        elif cosmology_tool == "camb":

            # One CAMB call at the new cosmology; every table/derived quantity is rebuilt.
            self._resolve_density_params()
            self._build_params_values_dict()
            self._camb_run()
            self._camb_build_wrappers()

        elif cosmology_tool == "cobaya":

            cobaya_cosmology = cobaya_cosmo(self.cnc_params)

            self.power_spectrum = cobaya_cosmology
            self.background_cosmology = cobaya_cosmology
            self.background_cosmology.H0.value = cobaya_cosmology.H(0).value
            h = self.background_cosmology.H0.value/100.

            self.cosmo_params["Om0"] = cobaya_cosmology.Om(0.)
            self.cosmo_params["Ob0"] = cobaya_cosmology.Ob(0.)
            self.cosmo_params["sigma_8"] = cobaya_cosmology.sigma8(0.)
            self.cosmo_params["Onu0"] = cobaya_cosmology.Omega_nu_massive(0.)
            self.cosmo_params["n_s"] = cobaya_cosmology.ns
            self.cosmo_params["h"] = h

            self.z_CMB = cobaya_cosmology.z_cmb
            self.D_CMB = self.background_cosmology.angular_diameter_distance(self.z_CMB).value
            self._cobaya_set_om_budget()

        theta_mc = self.get_theta_mc()

    def get_theta_mc(self):

        # Reproduces CAMB's CAMBdata_CosmomcTheta (the CosmoMC theta_MC Planck reports), so the
        # Planck 100*theta_MC constraint can be used directly as a prior. PURE-ANALYTIC and
        # current-cosmology: JAX update_cosmology does NOT re-run compute_class_szfast(), so
        # self.classy is STALE -- this method uses only cosmo_params + the der-emulator-derived
        # z_CMB/D_CMB (both current), never the stale classy background. Not on the JIT hot path
        # (a once-per-step derived parameter), so plain numpy quadrature is fine.
        #   zstar : Hu & Sugiyama, total-matter base (omch2+omnuh2+ombh2)
        #   rs    : int_{1e-8}^{astar} da/(a^2 (H/c) sqrt(3(1+R))), R = 3e4 a ombh2 (CAMB dsound_da_approx),
        #           H(a) analytic with the exact massive-nu density via the universal g(y) table
        #   D_C   : ra_rec (der emulator, current) + analytic high-z correction z_rec->zstar
        # Verified vs camb.cosmomc_theta() to ~1.5e-5 and vs the NumPy classy-H method to ~1.7e-5.

        if getattr(self, "_cosmology_tool", None) == "camb":
            # CAMB backend: the exact CAMBdata.cosmomc_theta() of the current results object.
            return float(self._camb_theta_mc)

        h = self.cosmo_params["h"]
        # NumPy on concrete values (unchanged); jax.numpy when the cosmology is traced
        xp = xp_for(h, self.cosmo_params["Ob0"], self.cosmo_params["Om0"],
                    self.cosmo_params.get("m_nu", 0.06), self.D_CMB, self.z_CMB)
        H0_over_c = (h*100.)/(constants().c_light/1e3)            # H0/c in 1/Mpc

        ombh2 = self.cosmo_params["Ob0"]*h**2
        omch2 = self.cosmo_params["Om0"]*h**2 - ombh2            # Om0 excludes neutrinos
        m_nu = self.cosmo_params.get("m_nu", 0.06)
        omnuh2 = m_nu/93.14                                       # CAMB-style massive-neutrino density
        om_tot_h2 = omch2 + ombh2 + omnuh2                       # CAMB: omch2 + omnuh2 + ombh2

        Orad0 = 4.18343e-5/h**2                                   # gamma + all-nu-as-radiation (N_eff=3.046)
        Onu0 = omnuh2/h**2
        Ocb = self.cosmo_params["Om0"]                           # cdm + baryon (matches grhoc+grhob)
        y0 = m_nu/_THETA_T_NU0_EV
        Om_massive_rel = Onu0/_theta_g_of_y(y0)                  # relativistic-equivalent of the massive species
        Ogamma_massless = Orad0 - Om_massive_rel                 # photons + massless neutrinos
        OL0 = 1. - Ocb - Ogamma_massless - Onu0                  # closes a=1; DE negligible at the z's that matter

        # Hu & Sugiyama (1996) z_star, exactly as in CAMB CosmomcTheta
        g1 = 0.0783*ombh2**(-0.238)/(1.+39.5*ombh2**0.763)
        g2 = 0.560/(1.+21.1*ombh2**1.81)
        z_star = 1048.*(1.+0.00124*ombh2**(-0.738))*(1.+g1*om_tot_h2**g2)
        a_star = 1./(1.+z_star)

        def H_over_c(a):
            E2 = Ocb*a**-3 + Ogamma_massless*a**-4 + Om_massive_rel*_theta_g_of_y(a*y0)*a**-4 + OL0
            return H0_over_c*xp.sqrt(E2)

        # comoving sound horizon to z_star (CAMB dsound_da_approx: R = 3e4 a ombh2)
        a_rs = xp.linspace(1e-8, a_star, 4000)
        rs_int = 1./(a_rs**2*H_over_c(a_rs)*xp.sqrt(3.*(1.+3.0e4*a_rs*ombh2)))
        r_sound = trapezoid(rs_int, a_rs, xp)

        # comoving (radial) distance to z_star = ra_rec (current, der emulator) + analytic high-z correction
        ra_rec = self.D_CMB*(1.+self.z_CMB)                     # D_CMB = da_rec = ra_rec/(1+z_rec)
        a_zrec = 1./(1.+self.z_CMB)
        a_corr = xp.linspace(a_star, a_zrec, 500)
        DC_corr = trapezoid(1./(a_corr**2*H_over_c(a_corr)), a_corr, xp)
        D_comoving = ra_rec + DC_corr

        theta_mc = r_sound/D_comoving

        return to_float(theta_mc)

    def get_z_cmb(self):

        Ob0h2 = self.cosmo_params["Ob0"]*self.cosmo_params["h"]**2
        Om0h2 = self.cosmo_params["Om0"]*self.cosmo_params["h"]**2

        g1 = 0.0783*(Ob0h2)**(-0.238)/(1.+39.5*(Ob0h2)**0.763)
        g2 = 0.56/(1.+21.1*(Ob0h2)**1.81)
        z_cmb = 1048.*(1.+0.00124*(Ob0h2)**(-0.738))*(1.+g1*Om0h2**g2)

        return z_cmb

    def get_Omega_nu(self):

        return self.Omega_nu


class classy_sz_jax_cosmo:
    """JAX-compatible wrapper for classy_sz background/power spectrum.

    Uses params_values_dict for all calls, enabling JAX tracing and
    avoiding repeated compute_class_szfast() calls.
    """

    def __init__(self, classy, cosmo_params, params_values_dict):
        self.classy = classy
        self.cosmo_params = cosmo_params
        self.pvd = params_values_dict
        self.const = constants()
        self._h = cosmo_params["h"]
        # set by cosmology_model: (cosmo_vec_h, z_vec) -> H/c [1/Mpc] from the direct H emulator,
        # and the emulator's parameter order; used only when the parameters are traced
        self._predict_H = None
        self._h_param_order = None
        # set by cosmology_model with emulator_primordial_rescaling: (lnAs, n_s, lnAs_ref,
        # n_s_ref); self.pvd then carries the reference values and P(k) is rescaled below
        self._primordial = None

    def _traced(self):
        return self._predict_H is not None and is_traced(*self.pvd.values())

    def _H_over_c_traced(self, z):
        """H(z)/c [1/Mpc] from the direct H emulator (the same network and z grid the
        non-traced calls interpolate)."""
        from cosmocnc_jax.emulators import build_cosmo_vec
        z = jnp.asarray(z, dtype=jnp.float64)
        vec = build_cosmo_vec(self.pvd, self._h_param_order)
        return self._predict_H(vec, jnp.atleast_1d(z)).reshape(z.shape)

    def get_linear_power_spectrum(self, redshift):
        pk, k = self.classy.get_pkl_at_z(redshift, params_values_dict=self.pvd)
        pk = jnp.asarray(pk)
        k = jnp.asarray(k)
        if self._primordial is not None:
            from cosmocnc_jax.emulators import primordial_rescaling_factor
            pk = pk * primordial_rescaling_factor(k, *self._primordial)

        k_cutoff = self.cosmo_params.get("k_cutoff", 10.)
        if k_cutoff < 10:
            x = jnp.linspace(jnp.log10(0.1), jnp.log10(100.), 10000)
            centre = jnp.log10(0.5)
            width = jnp.log10(10.) - jnp.log10(0.1)
            suppression = -jnp.tanh((x - centre) / width * 4) * 0.15 + 0.85
            ps_cutoff = jnp.interp(jnp.log10(k), x + jnp.log10(0.677), suppression)
            pk = pk * ps_cutoff

        return (k, pk)

    def critical_density(self, z):
        h = self._h
        if self._traced():
            # same expression and constants as classy_szfast get_rho_crit_at_z
            _H = self._H_over_c_traced(z)
            rho = (3./(8.*np.pi*6.67428e-11*1.98855e30))*pow(3.085677581282e22, 1)*(2.99792458e8)**2*_H**2/h**2
        else:
            rho = self.classy.get_rho_crit_at_z(z, params_values_dict=self.pvd)
        rho = jnp.asarray(rho)

        if jax.config.jax_enable_x64:
            conv_fac = 1. / (1000. * self.const.mpc**3 / self.const.solar)
            val = rho * conv_fac * h**2
        else:
            # fp32-safe order: conv_fac ~ 6.8e-41 is SUBNORMAL in float32 (and
            # flushes to zero on TPU). Stage the division so every intermediate
            # stays in normal float32 range (mpc^3/solar ~ 1.5e37 < f32 max).
            # x64 branch above is the original expression, byte-identical.
            # [fp32-compat 2026-07-10]
            val = rho * h**2 / 1000. / (self.const.mpc**3 / self.const.solar)

        class result:
            value = val

        return result

    def differential_comoving_volume(self, z):
        h = self._h
        vol = self.classy.get_volume_dVdzdOmega_at_z(z, params_values_dict=self.pvd)
        vol = jnp.asarray(vol)

        class result:
            value = vol * h**(-3)

        return result

    def angular_diameter_distance(self, z):
        da = self.classy.get_angular_distance_at_z(z, params_values_dict=self.pvd)
        da = jnp.asarray(da)

        class result:
            value = da

        return result

    def angular_diameter_distance_z1z2(self, z1, z2):
        da1 = jnp.asarray(self.classy.get_angular_distance_at_z(z1, params_values_dict=self.pvd))
        da2 = jnp.asarray(self.classy.get_angular_distance_at_z(z2, params_values_dict=self.pvd))
        z1 = jnp.asarray(z1)

        class result:
            value = -(1. / (1. + z2)) * (da1 * (1. + z1) - da2 * (1. + z2))

        return result

    def H(self, z):
        # get_hubble_at_z returns H(z) in 1/Mpc; convert to km/s/Mpc
        conv_fac = 299792.458
        if self._traced():
            hz = self._H_over_c_traced(z)
        else:
            hz = self.classy.get_hubble_at_z(z, params_values_dict=self.pvd)
        hz = jnp.asarray(hz)

        class result:
            value = hz * conv_fac

        return result

    class H0:
        value = 0


class hmfast_jax_cosmo:
    """JAX-compatible wrapper that exposes the hmfast.Cosmology API in the
    same shape the rest of cosmocnc_jax expects from ``classy_sz_jax_cosmo``.

    To guarantee byte-identical numerics with classy_sz_jax, the background
    quantities (``H``, ``D_A``, ``critical_density``, P(k)) here are
    routed through the parent ``cosmology_model``'s classy-NN
    ``_predict_*`` functions -- these load classy_szfast's float32
    cosmopower NN, the same NN classy_sz_jax uses. The full hmfast
    ``Cosmology`` object remains available on the parent as
    ``cosmology._hmfast_cosmo`` for users who want hmfast's float64 API
    (e.g. for derived parameters, growth, velocity dispersion, ...).
    """

    def __init__(self, parent_cosmology_model, hmfast_cosmo, cosmo_params):
        self._parent = parent_cosmology_model
        self._hmfast_cosmo = hmfast_cosmo
        self.cosmo_params = cosmo_params
        self.const = constants()
        self._h = float(cosmo_params["h"])

    # -- helpers to build cosmo_vec_<key> on demand ------------------

    def _cosmo_vec(self, emu_key):
        from cosmocnc_jax.emulators import build_cosmo_vec
        order = self._parent._emu_param_orders[emu_key]
        return build_cosmo_vec(self._parent._pvd, order)

    def _cosmo_vec_pkl(self):
        from cosmocnc_jax.emulators import build_cosmo_vec
        order = [k for k in self._parent._emu_param_orders['pkl']
                 if k != 'z_pk_save_nonclass']
        return build_cosmo_vec(self._parent._pvd, order)

    # -- API methods --------------------------------------------------

    def get_linear_power_spectrum(self, redshift):
        z_arr = jnp.atleast_1d(redshift)
        cosmo_vec_pkl = self._cosmo_vec_pkl()
        pk_batch = self._parent._predict_pk_batch(cosmo_vec_pkl, z_arr)
        pk = pk_batch[0] if pk_batch.ndim == 2 else pk_batch
        k = self._parent._k_arr

        k_cutoff = self.cosmo_params.get("k_cutoff", 10.)
        if k_cutoff < 10:
            x = jnp.linspace(jnp.log10(0.1), jnp.log10(100.), 10000)
            centre = jnp.log10(0.5)
            width = jnp.log10(10.) - jnp.log10(0.1)
            suppression = -jnp.tanh((x - centre) / width * 4) * 0.15 + 0.85
            ps_cutoff = jnp.interp(jnp.log10(k), x + jnp.log10(0.677), suppression)
            pk = pk * ps_cutoff

        return (k, pk)

    def critical_density(self, z):
        z_arr = jnp.atleast_1d(z)
        H_over_c = self._parent._predict_H(self._cosmo_vec('h'), z_arr)
        # Convert H/c (1/Mpc with c in km/s) to rho_c in g/cm^3, then store
        # in .value as g/cm^3 so the rest of cosmocnc converts it via
        # ``.value * 1000 * mpc^3 / solar`` back to M_sun/Mpc^3 (matching
        # the astropy convention used in hmf.py:172).
        # ρ_c [M_sun/Mpc^3] = (3 / (8πG·M_sun)) · Mpc_m · c^2 · H_over_c^2
        _G = 6.67428e-11
        _M_sun = 1.98855e30
        _Mpc_m = 3.085677581282e22
        _c_ms = 2.99792458e8
        prefactor = 3. / (8. * jnp.pi * _G * _M_sun) * _Mpc_m * _c_ms**2
        rho_msun_per_mpc3 = prefactor * H_over_c**2
        if rho_msun_per_mpc3.shape == (1,) and jnp.ndim(z) == 0:
            rho_msun_per_mpc3 = rho_msun_per_mpc3[0]
        conv_fac = 1. / (1000. * self.const.mpc**3 / self.const.solar)
        class result:
            value = rho_msun_per_mpc3 * conv_fac
        return result

    def differential_comoving_volume(self, z):
        z_arr = jnp.atleast_1d(z)
        D_A = self._parent._predict_DA(self._cosmo_vec('da'), z_arr)
        H_over_c = self._parent._predict_H(self._cosmo_vec('h'), z_arr)
        chi = D_A * (1. + z_arr)
        # dV/(dz dΩ) = chi^2 / H(z) * c. With c/H = 1/H_over_c [Mpc],
        # dV/(dz dΩ) = chi^2 / H_over_c [Mpc^3].
        vol = chi**2 / H_over_c
        if vol.shape == (1,) and jnp.ndim(z) == 0:
            vol = vol[0]
        class result:
            value = vol
        return result

    def angular_diameter_distance(self, z):
        z_arr = jnp.atleast_1d(z)
        da = self._parent._predict_DA(self._cosmo_vec('da'), z_arr)
        if da.shape == (1,) and jnp.ndim(z) == 0:
            da = da[0]
        class result:
            value = da
        return result

    def angular_diameter_distance_z1z2(self, z1, z2):
        z1_arr = jnp.atleast_1d(z1)
        z2_arr = jnp.atleast_1d(z2)
        cosmo_vec_da = self._cosmo_vec('da')
        da1 = self._parent._predict_DA(cosmo_vec_da, z1_arr)
        da2 = self._parent._predict_DA(cosmo_vec_da, z2_arr)
        class result:
            value = -(1. / (1. + z2_arr)) * (da1 * (1. + z1_arr) - da2 * (1. + z2_arr))
        return result

    def H(self, z):
        # Return H(z) in km/s/Mpc, matching classy_sz_jax_cosmo's H().
        z_arr = jnp.atleast_1d(z)
        H_over_c = self._parent._predict_H(self._cosmo_vec('h'), z_arr)
        hz = H_over_c * 299792.458
        if hz.shape == (1,) and jnp.ndim(z) == 0:
            hz = hz[0]
        class result:
            value = hz
        return result

    class H0:
        value = 0


class camb_jax_cosmo(hmfast_jax_cosmo):
    """Background/power-spectrum wrapper for the CAMB backend. Same API as classy_sz_jax_cosmo
    (get_linear_power_spectrum, critical_density, differential_comoving_volume,
    angular_diameter_distance, angular_diameter_distance_z1z2, H, H0). Reuses the
    hmfast_jax_cosmo implementation, which routes every quantity through the parent
    cosmology_model's _predict_H / _predict_DA / _predict_pk_batch -- for the CAMB backend
    those evaluate CAMB's background directly and read the P(k,z) table."""

    def __init__(self, parent_cosmology_model, cosmo_params):
        super().__init__(parent_cosmology_model, None, cosmo_params)

    class H0:
        value = 0


class cobaya_cosmo:

    def __init__(self,cnc_params):

        self.cnc_params = cnc_params
        self.const = constants()
        self.k_arr = np.geomspace(1e-4,50.,500) # same as in cosmopower, in Mpc-1
        self.provider = self.cnc_params["cobaya_provider"]
        self.cnc_params = cnc_params
        self.z_vec =  np.linspace(self.cnc_params["z_min"],self.cnc_params["z_max"],self.cnc_params["n_z"])
        self.z_vec = np.concatenate([[0.],self.z_vec])
        self.ns = self.provider.get_param("ns")
        self.z_cmb = 1100.

    def get_linear_power_spectrum(self,redshift):

       # ps = self.provider.get_Pk_interpolator(nonlinear=False)(redshift,self.k_arr)[0,:]

        (k, z, ps) = self.provider.get_Pk_grid(nonlinear=False)
        index = np.abs(z-redshift).argmin()
        ps = np.interp(self.k_arr,k,ps[index,:])

        return (self.k_arr,ps)

    def critical_density(self,z):

        class result:

            conv_fac = self.const.solar/(1000.*self.const.mpc**3)
            Hz = self.H(z).value
            G = 4.301e-9  # Mpc M_sun^-1 (km/s)^2
            rho_crit = 3*Hz**2/(8*np.pi*G)

            value = rho_crit*conv_fac

        return result

    def differential_comoving_volume(self,z):

        class result:

            Hz = self.H(z).value  # km/s/Mpc
            DM = self.provider.get_comoving_radial_distance(z)  # Mpc
            c = 299792.458  # km/s
            value = c / Hz * DM**2

        return result

    def angular_diameter_distance(self,z):

        class result:

            value = self.provider.get_angular_diameter_distance(z)

        return result

    def angular_diameter_distance_z1z2(self,z1,z2):

        z_pairs = [(z, z2) for z in z1]

        class result:

            value = self.provider.get_angular_diameter_distance_2(z_pairs)

        return result

    def H(self,z):

        class result:

            value =  self.provider.get_Hubble(z)
        return result

    class H0:
        # def __init__(self):
            # conv_fac = 299792.458
            # class result:
        value = 0
        # return {'hubble':np.vectorize(self.classy.Hubble)(z)}
        # return result

    def Oc(self,z):

        #return np.interp(z,self.z_vec,self.provider.get_Omega_cdm())
        return self.provider.get_Omega_cdm(z)

    def Ob(self,z):

        #return np.interp(z,self.z_vec,self.provider.get_Omega_b())
        return self.provider.get_Omega_b(z)

    def Om(self,z):

        return self.Oc(z)+self.Ob(z)

    def Omega_nu_massive(self,z):

        #return np.interp(z,self.z_vec,self.provider.get_Omega_nu_massive())
        return self.provider.get_Omega_nu_massive(z)

    def sigma8(self,z):

        #return np.interp(z,self.z_vec,self.provider.sigma8_z())
        return self.provider.get_sigma8_z(z)
