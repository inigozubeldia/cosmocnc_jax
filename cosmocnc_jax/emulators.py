"""Direct CosmoPowerJAX emulator interface for JIT-compatible calls.

Bypasses the Cython/Class_szfast/predict() overhead by calling
CosmoPowerJAX_custom._predict() directly with JAX arrays.

The key insight: CosmoPowerJAX_custom._predict() is pure JAX
(jnp.dot + activation functions + standardization). The NN weights
are captured in the closure as constants. This allows JIT compilation
of the full emulator call chain.

Usage:
    emulators, param_orders, z_interp = init_emulators('lcdm')
    predict_H, predict_DA, predict_pk, predict_der = make_predict_fns(...)
    find_lnAs = make_sigma8_solver(...)
"""
import jax
import jax.numpy as jnp
import numpy as np


def init_emulators(cosmo_model='lcdm'):
    """Load emulator objects and extract metadata. Call once at init time.

    Returns:
        emulators: dict of emulator objects {pkl, h, da, der}
        param_orders: dict of parameter name lists for each emulator
        z_interp: (5000,) z-grid for H/DA interpolation (0 to 20)
    """
    from classy_szfast.cosmopower_jax import (
        cp_pkl_nn_jax, cp_h_nn_jax, cp_da_nn_jax, cp_der_nn_jax
    )
    emulators = {
        'pkl': cp_pkl_nn_jax[cosmo_model],
        'h': cp_h_nn_jax[cosmo_model],
        'da': cp_da_nn_jax[cosmo_model],
        'der': cp_der_nn_jax[cosmo_model],
    }
    param_orders = {k: list(em.parameters) for k, em in emulators.items()}
    z_interp = jnp.linspace(0., 20., 5000)  # matches Class_szfast.cp_z_interp
    return emulators, param_orders, z_interp


def _call_emulator(emulator, input_vec):
    """Call emulator._predict() directly. Pure JAX, JIT-compatible.

    The emulator object is captured by closure. Its weights, biases,
    hyper_params, and standardization arrays become JAX constants in the
    compiled XLA graph. The ten_to_predictions check in _predict controls
    whether 10^x is applied.

    Args:
        emulator: CosmoPowerJAX_custom instance
        input_vec: shape (n_params,) or (n_samples, n_params) JAX array

    Returns:
        predictions: shape (n_samples, n_modes) or (n_modes,) if squeezed
    """
    if input_vec.ndim == 1:
        input_vec = input_vec[None, :]
    return emulator._predict(
        emulator.weights, emulator.hyper_params,
        emulator.param_train_mean, emulator.param_train_std,
        emulator.feature_train_mean, emulator.feature_train_std,
        input_vec)


def build_cosmo_vec(pvd, param_order):
    """Build ordered JAX array from params_values_dict matching emulator params.

    Args:
        pvd: dict with keys like 'omega_b', 'H0', etc.
        param_order: list of parameter names in emulator's expected order

    Returns:
        (n_params,) JAX array
    """
    return jnp.array([pvd[k] for k in param_order])


def extract_pk_power_fac(emulators, param_orders, classy, pvd):
    """Extract the PKL conversion factor by comparing direct vs Cython output.

    The PKL emulator outputs log10(D_l)-like values. The Cython path applies
    10^x * pk_power_fac to get P(k). We extract pk_power_fac by comparing.

    Also extracts the k-array from the Cython path.

    Args:
        emulators: dict from init_emulators
        param_orders: dict from init_emulators
        classy: Cython Class_sz object
        pvd: params_values_dict

    Returns:
        pk_power_fac: (n_k,) array, conversion from 10^(raw) to P(k)
        k_arr: (n_k,) array, wavenumber grid
    """
    z_test = 0.5

    # Get P(k) through Cython (ground truth)
    pk_cython, k_arr_np = classy.get_pkl_at_z(z_test, params_values_dict=pvd)
    pk_cython = np.asarray(pk_cython).ravel()
    k_arr = jnp.asarray(k_arr_np).ravel()

    # Get raw emulator output (same as predict() since ten_to_predictions=False)
    pkl_param_order = param_orders['pkl']
    # Build input: cosmo params + z
    cosmo_keys = [k for k in pkl_param_order if k != 'z_pk_save_nonclass']
    cosmo_vec = jnp.array([pvd[k] for k in cosmo_keys])
    input_vec = jnp.concatenate([cosmo_vec, jnp.array([z_test])])
    raw = np.asarray(_call_emulator(emulators['pkl'], input_vec)).ravel()

    # pk_cython = 10^raw * pk_power_fac  =>  pk_power_fac = pk_cython / 10^raw
    pk_from_raw = np.power(10., raw)
    pk_power_fac = pk_cython / pk_from_raw

    return jnp.asarray(pk_power_fac), k_arr


def make_predict_fns(emulators, param_orders, z_interp, pk_power_fac):
    """Create JIT-compiled prediction functions for each emulator.

    Args:
        emulators: dict from init_emulators
        param_orders: dict from init_emulators
        z_interp: (5000,) z-grid
        pk_power_fac: (n_k,) PKL conversion factor

    Returns:
        predict_H_at_z: (cosmo_vec_h, z_vec) -> H/c at z
        predict_DA_at_z: (cosmo_vec_da, z_vec) -> D_A at z
        predict_pk_batch: (cosmo_vec_pkl, z_vec) -> (n_z, n_k) P(k,z)
        predict_der: (cosmo_vec_der) -> derived params array
    """
    pkl_em = emulators['pkl']
    h_em = emulators['h']
    da_em = emulators['da']
    der_em = emulators['der']

    @jax.jit
    def predict_H_at_z(cosmo_vec_h, z_vec):
        """H/c at desired z. H emulator has ten_to_predictions=True.
        _predict().squeeze() returns (5000,) for single-sample input."""
        H_grid = _call_emulator(h_em, cosmo_vec_h)  # (5000,) — LINEAR H/c
        return jnp.interp(z_vec, z_interp, H_grid)

    @jax.jit
    def predict_DA_at_z(cosmo_vec_da, z_vec):
        """D_A at desired z. DA emulator has ten_to_predictions=False,
        returns LINEAR D_A. Convert to chi, interpolate, convert back."""
        DA_grid = _call_emulator(da_em, cosmo_vec_da)  # (5000,) — LINEAR D_A
        chi_grid = DA_grid * (1. + z_interp)  # chi = D_A * (1+z)
        chi_at_z = jnp.interp(z_vec, z_interp, chi_grid)
        return chi_at_z / (1. + z_vec)  # D_A = chi / (1+z)

    def _predict_pk_single_z(cosmo_vec_pkl, z):
        """P(k) at single z. PKL has ten_to_predictions=False,
        returns log10(D_l)-like values. Apply 10^x * pk_power_fac."""
        input_vec = jnp.concatenate([cosmo_vec_pkl, jnp.array([z])])
        raw = _call_emulator(pkl_em, input_vec)  # (n_k,) — log10 values
        return jnp.power(10., raw) * pk_power_fac  # -> P(k)

    predict_pk_batch = jax.jit(jax.vmap(_predict_pk_single_z, in_axes=(None, 0)))

    @jax.jit
    def predict_der(cosmo_vec_der):
        """Derived params. DER has ten_to_predictions=True (default),
        returns LINEAR derived quantities."""
        return _call_emulator(der_em, cosmo_vec_der)

    return predict_H_at_z, predict_DA_at_z, predict_pk_batch, predict_der


def make_sigma8_solver(der_emulator, lnAs_index):
    """Create JIT-compiled sigma8→lnAs Newton solver using jax.grad.

    Uses analytical derivatives through the DER NN forward pass,
    eliminating the need for finite-difference approximations.

    Args:
        der_emulator: CosmoPowerJAX_custom for derived params
        lnAs_index: index of 'ln10^{10}A_s' in the DER param order

    Returns:
        find_lnAs: JIT-compiled function (cosmo_vec_der, sigma8_target, lnAs_init) -> lnAs
    """
    def sigma8_from_lnAs(cosmo_vec_der, lnAs):
        """sigma8 as a pure function of lnAs (for jax.grad)."""
        vec = cosmo_vec_der.at[lnAs_index].set(lnAs)
        der = _call_emulator(der_emulator, vec)  # (n_der,) after squeeze
        return der[1]  # sigma8 is index 1

    grad_sigma8 = jax.grad(sigma8_from_lnAs, argnums=1)

    @jax.jit
    def find_lnAs(cosmo_vec_der, sigma8_target, lnAs_init):
        """Newton iteration: find lnAs such that sigma8(lnAs) = target.
        Uses fori_loop with fixed iterations (avoids while_loop dispatch overhead)."""
        def body(_, lnAs):
            s8 = sigma8_from_lnAs(cosmo_vec_der, lnAs)
            ds8 = grad_sigma8(cosmo_vec_der, lnAs)
            return lnAs - (s8 - sigma8_target) / ds8

        return jax.lax.fori_loop(0, 8, body, lnAs_init)

    return find_lnAs


def make_sigma8_function(der_emulator, lnAs_index):
    """JIT-compiled sigma8 as a function of lnAs at fixed other parameters.

    Companion of make_sigma8_solver: used to verify a solution of the Newton
    solve and to bracket the root when the Newton solve has to be replaced.

    Returns:
        sigma8_of_lnAs: JIT-compiled function (cosmo_vec_der, lnAs) -> sigma8
    """
    @jax.jit
    def sigma8_of_lnAs(cosmo_vec_der, lnAs):
        vec = cosmo_vec_der.at[lnAs_index].set(lnAs)
        return _call_emulator(der_emulator, vec)[1]

    return sigma8_of_lnAs


def make_sigma8_solver_checked(der_emulator, lnAs_index, lnAs_min, lnAs_max,
                               lnAs_default, sigma8_rtol, n_newton=8, n_bisect=60):
    """Traceable sigma8 -> lnAs solve with the same safeguards as the Python-level one.

    Newton iteration (the same step as make_sigma8_solver) from a fixed starting value; the
    solution is accepted if it is finite, inside [lnAs_min, lnAs_max] and reproduces the
    target to sigma8_rtol; otherwise the root is bracketed and bisected inside the range.

    Returns:
        solve: (cosmo_vec_der, sigma8_target) -> (lnAs, ok); ok is False when the target
            cannot be reached inside the range (lnAs is then not meaningful).
    """
    def sigma8_from_lnAs(cosmo_vec_der, lnAs):
        vec = cosmo_vec_der.at[lnAs_index].set(lnAs)
        return _call_emulator(der_emulator, vec)[1]

    grad_sigma8 = jax.grad(sigma8_from_lnAs, argnums=1)

    def solve(cosmo_vec_der, sigma8_target):
        sigma8_target = jnp.asarray(sigma8_target, dtype=jnp.float64)

        def accepted(lnAs):
            s8 = sigma8_from_lnAs(cosmo_vec_der, lnAs)
            return (jnp.isfinite(lnAs) & (lnAs >= lnAs_min) & (lnAs <= lnAs_max)
                    & jnp.isfinite(s8)
                    & (jnp.abs(s8 - sigma8_target) <= sigma8_rtol * jnp.abs(sigma8_target)))

        def newton_body(_, lnAs):
            s8 = sigma8_from_lnAs(cosmo_vec_der, lnAs)
            ds8 = grad_sigma8(cosmo_vec_der, lnAs)
            return lnAs - (s8 - sigma8_target) / ds8

        lnAs_newton = jax.lax.fori_loop(0, n_newton, newton_body,
                                        jnp.asarray(lnAs_default, dtype=jnp.float64))
        ok_newton = accepted(lnAs_newton)

        def bisect(_):
            lo0 = jnp.asarray(lnAs_min, dtype=jnp.float64)
            hi0 = jnp.asarray(lnAs_max, dtype=jnp.float64)
            s_lo = sigma8_from_lnAs(cosmo_vec_der, lo0)
            s_hi = sigma8_from_lnAs(cosmo_vec_der, hi0)
            reachable = (jnp.isfinite(s_lo) & jnp.isfinite(s_hi)
                         & (s_lo < sigma8_target) & (sigma8_target < s_hi))

            def body(_, lohi):
                lo, hi = lohi
                mid = 0.5 * (lo + hi)
                below = sigma8_from_lnAs(cosmo_vec_der, mid) < sigma8_target
                return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

            lo, hi = jax.lax.fori_loop(0, n_bisect, body, (lo0, hi0))
            lnAs_b = 0.5 * (lo + hi)
            return lnAs_b, reachable & accepted(lnAs_b)

        return jax.lax.cond(ok_newton,
                            lambda _: (lnAs_newton, jnp.asarray(True)),
                            bisect, None)

    return solve


# ---- Analytic primordial rescaling (emulator_primordial_rescaling) ----------------------------
# In linear theory the matter power spectrum depends on the primordial amplitude and tilt only
# through the primordial spectrum itself:
#     P(k, z; A_s, n_s) = (A_s / A_s') (k / k_pivot)^(n_s - n_s') P(k, z; A_s', n_s'),
# exactly (the transfer functions do not depend on A_s or n_s, massive neutrinos included), and
# the background and recombination quantities do not depend on them at all. The emulators take
# ln(10^10 A_s) and n_s as inputs and are only valid inside their training range in both. With
# the rescaling the networks are always evaluated at a fixed reference (A_s', n_s') inside that
# range and the dependence on (A_s, n_s) is applied in closed form, so it holds for any value.

PRIMORDIAL_K_PIVOT = 0.05   # Mpc^-1, the pivot scale at which A_s is defined (CLASS / CAMB default)


def primordial_rescaling_factor(k_arr, lnAs, n_s, lnAs_ref, n_s_ref, k_pivot=PRIMORDIAL_K_PIVOT):
    """P(k; A_s, n_s) / P(k; A_s', n_s') for the linear matter power spectrum. k in Mpc^-1;
    lnAs = ln(10^10 A_s)."""
    return jnp.exp(lnAs - lnAs_ref) * jnp.power(jnp.asarray(k_arr) / k_pivot, n_s - n_s_ref)


_TOPHAT_SIGMA_N_FINE = 20000


@jax.jit
def tophat_sigma_R(k_arr, pk, R):
    """sigma(R) = sqrt( int dlnk k^3 P(k) W^2(kR) / (2 pi^2) ), top-hat window, on a fine grid in
    ln k (log-log interpolation of the tabulated P). k in Mpc^-1, P in Mpc^3, R in Mpc."""
    lnk = jnp.log(jnp.asarray(k_arr))
    lk = jnp.linspace(lnk[0], lnk[-1], _TOPHAT_SIGMA_N_FINE)
    kk = jnp.exp(lk)
    P = jnp.exp(jnp.interp(lk, lnk, jnp.log(pk)))
    x = kk * R
    W = 3.0 * (jnp.sin(x) - x * jnp.cos(x)) / x**3
    y = kk**3 * P * W**2
    return jnp.sqrt(jnp.sum(0.5 * (y[1:] + y[:-1]) * (lk[1:] - lk[:-1])) / (2.0 * jnp.pi**2))


def make_predict_fns_primordial_rescaling(predict_fns, param_orders, k_arr, lnAs_ref, n_s_ref,
                                          k_pivot=PRIMORDIAL_K_PIVOT):
    """Wrap the four prediction functions of make_predict_fns so that the networks are evaluated
    at the reference primordial spectrum whatever (ln10^10 A_s, n_s) the input vector carries.

    Same signatures as the wrapped functions, so no consumer changes:
      * H, D_A: evaluated at the reference (they do not depend on A_s, n_s).
      * P(k, z): evaluated at the reference and multiplied by primordial_rescaling_factor at the
        (ln10^10 A_s, n_s) of the input vector.
      * derived parameters: evaluated at the reference. Every entry but sigma8 is independent of
        (A_s, n_s); the sigma8 entry is the emulator's value AT THE REFERENCE and must not be
        used as the sigma8 of the input cosmology (the caller computes it from the rescaled P(k)).

    Args:
        predict_fns: (predict_H, predict_DA, predict_pk_batch, predict_der) from make_predict_fns
        param_orders: dict from init_emulators
        k_arr: (n_k,) wavenumbers of the P(k) emulator, Mpc^-1
        lnAs_ref, n_s_ref: reference ln(10^10 A_s) and n_s, inside the training range
    """
    predict_H, predict_DA, predict_pk_batch, predict_der = predict_fns
    k_arr = jnp.asarray(k_arr)
    lnAs_ref = float(lnAs_ref)
    n_s_ref = float(n_s_ref)

    def _indices(key):
        order = [p for p in param_orders[key] if p != 'z_pk_save_nonclass']
        return order.index('ln10^{10}A_s'), order.index('n_s')

    iA_h, iN_h = _indices('h')
    iA_da, iN_da = _indices('da')
    iA_pk, iN_pk = _indices('pkl')
    iA_der, iN_der = _indices('der')

    def _at_ref(vec, iA, iN):
        return jnp.asarray(vec).at[iA].set(lnAs_ref).at[iN].set(n_s_ref)

    @jax.jit
    def predict_H_at_z(cosmo_vec_h, z_vec):
        return predict_H(_at_ref(cosmo_vec_h, iA_h, iN_h), z_vec)

    @jax.jit
    def predict_DA_at_z(cosmo_vec_da, z_vec):
        return predict_DA(_at_ref(cosmo_vec_da, iA_da, iN_da), z_vec)

    @jax.jit
    def predict_pk_batch_rescaled(cosmo_vec_pkl, z_vec):
        cosmo_vec_pkl = jnp.asarray(cosmo_vec_pkl)
        pk_ref = predict_pk_batch(_at_ref(cosmo_vec_pkl, iA_pk, iN_pk), z_vec)
        fac = primordial_rescaling_factor(k_arr, cosmo_vec_pkl[iA_pk], cosmo_vec_pkl[iN_pk],
                                          lnAs_ref, n_s_ref, k_pivot)
        return pk_ref * fac          # the factor broadcasts on the last (k) axis

    @jax.jit
    def predict_der_at_ref(cosmo_vec_der):
        return predict_der(_at_ref(cosmo_vec_der, iA_der, iN_der))

    return predict_H_at_z, predict_DA_at_z, predict_pk_batch_rescaled, predict_der_at_ref
