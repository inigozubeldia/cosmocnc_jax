import jax
import jax.numpy as jnp
import functools
import numpy as np
# scipy imports removed -- all replaced with JAX equivalents
from .cosmo import *
from .hmf import *
from .hmf import vmap_interp_sigma_perz   # explicit: documents the Castro23 dependency
from .sr import *
from .cat import *
from .params import *
from .utils import *
import jax.scipy.special
from .tracing import is_traced, to_float
from jax.scipy.special import erfc as jsp_erfc
import logging
import time
import importlib.util
import sys
from itertools import combinations


# =====================================================================
# Generic factory functions for building JIT-compiled kernels
# =====================================================================

# Number of points for coarse mass range estimation grid
_N_COARSE_MASS = 128


def _tile_to_patches(params_tuple, n_patches):
    """Add leading n_patches dim to each param via broadcast_to (zero-copy).

    Scalar () -> (n_patches,). Array (d,) -> (n_patches, d). Etc.
    After p[patch_idx] inside JIT, the original shape is recovered.

    If a param already has n_patches as its first dimension, it is kept as-is
    (supports per-patch data like sigma matrices).  The shape check is
    Python-level (trace-time only) so the JIT graph is unchanged.
    """
    def _tile_one(p):
        p = jnp.asarray(p)
        if p.ndim >= 1 and p.shape[0] == n_patches:
            return p  # already per-patch
        return jnp.broadcast_to(p[None], (n_patches,) + p.shape)
    return tuple(_tile_one(p) for p in params_tuple)


def _bilinear_interp_3d(xi0, xi1, patch_idx, tensor, x0_start, dx0, n0, x1_start, dx1, n1):
    """Vectorized bilinear interpolation on a 3D tensor indexed by patch.

    Gathers only the 4 corner values per query point (no full-slice expansion).

    Args:
        xi0: (N,) query points along axis 0 (e.g. redshift)
        xi1: (N,) query points along axis 1 (e.g. observable)
        patch_idx: (N,) int32 patch indices into tensor axis 0
        tensor: (n_patches, n0, n1) full abundance tensor
        x0_start, dx0, n0: regular grid spec for axis 0
        x1_start, dx1, n1: regular grid spec for axis 1

    Returns:
        (N,) interpolated values
    """
    fi0 = (xi0 - x0_start) / dx0
    fi1 = (xi1 - x1_start) / dx1
    fi0 = jnp.clip(fi0, 0., n0 - 1 - 1e-7)
    fi1 = jnp.clip(fi1, 0., n1 - 1 - 1e-7)
    i0 = jnp.floor(fi0).astype(jnp.int32)
    i1 = jnp.floor(fi1).astype(jnp.int32)
    i0 = jnp.clip(i0, 0, n0 - 2)
    i1 = jnp.clip(i1, 0, n1 - 2)
    t0 = fi0 - i0
    t1 = fi1 - i1
    # Gather only 4 corners per cluster from the 3D tensor
    v00 = tensor[patch_idx, i0, i1]
    v01 = tensor[patch_idx, i0, i1 + 1]
    v10 = tensor[patch_idx, i0 + 1, i1]
    v11 = tensor[patch_idx, i0 + 1, i1 + 1]
    return v00 * (1 - t0) * (1 - t1) + v01 * (1 - t0) * t1 + v10 * t0 * (1 - t1) + v11 * t0 * t1


def _bilinear_interp_2d(xi0, xi1, grid, x0_start, dx0, n0, x1_start, dx1, n1):
    """Vectorized bilinear interpolation on a single 2D regular grid.

    Args:
        xi0: (M,) query points along axis 0
        xi1: (M,) query points along axis 1
        grid: (n0, n1) 2D values grid
        x0_start, dx0, n0: regular grid spec for axis 0
        x1_start, dx1, n1: regular grid spec for axis 1

    Returns:
        (M,) interpolated values
    """
    fi0 = (xi0 - x0_start) / dx0
    fi1 = (xi1 - x1_start) / dx1
    fi0 = jnp.clip(fi0, 0., n0 - 1 - 1e-7)
    fi1 = jnp.clip(fi1, 0., n1 - 1 - 1e-7)
    i0 = jnp.floor(fi0).astype(jnp.int32)
    i1 = jnp.floor(fi1).astype(jnp.int32)
    i0 = jnp.clip(i0, 0, n0 - 2)
    i1 = jnp.clip(i1, 0, n1 - 2)
    t0 = fi0 - i0
    t1 = fi1 - i1
    v00 = grid[i0, i1]
    v01 = grid[i0, i1 + 1]
    v10 = grid[i0 + 1, i1]
    v11 = grid[i0 + 1, i1 + 1]
    return v00 * (1 - t0) * (1 - t1) + v01 * (1 - t0) * t1 + v10 * t0 * (1 - t1) + v11 * t0 * t1



def build_backward_conv_nd(layer0_fns, layer1_fns, layer0_returns_aux_list, n_obs,
                           nd_circular=True, xdep_scatter_layer0=False,
                           selection_probability=False, obs_range=None):
    """Factory: build an N-dimensional backward conv for a correlation set.

    Handles N correlated observables with full covariance structure across layers.
    For n_obs=1, this reduces to the same algorithm as build_backward_conv_1d.

    Args:
        layer0_fns: list of N pure JAX layer-0 functions
        layer1_fns: list of N pure JAX layer-1 functions
        layer0_returns_aux_list: list of N booleans
        n_obs: number of observables in the correlation set
        xdep_scatter_layer0: STATIC bool [mass-dep scatter 2026-08-29, GATED
            default OFF; n_obs == 1 ONLY]. When True, the layer-0 intrinsic
            scatter is a PER-MASS-POINT width sigma(lnM, z): the stationary
            [FFT convolution + interp] pair is replaced by one explicit
            row-quadrature, each output mass point i integrating the layer-1
            backward pdf against N(x_l0(lnM_i) - x; sigma_i), normalised by
            the FULL-WINDOW kernel sum S(sigma_i) (the stationary path's
            sum(kernel)) so constant sigma reproduces the certified
            zero-padded convention. sigma_i is interpolated inside the kernel
            from the (lnM_ref, sigma_x_row) table passed per cluster. NOTE:
            the per-cluster mass-range estimation keeps the scalar get_cov
            sigma for its grid bounds — a window-sizing approximation when
            sigma varies strongly across the grid (both twins share it).

        selection_probability: STATIC bool [mass-estimation pass only, default
            OFF; n_obs == 1 ONLY]. When True the last-layer Gaussian pdf at the
            observed value is replaced by its integral over the observed range
            obs_range = (obs_min, obs_max), i.e. the probability that the
            observable falls inside the selection range given the layer-1 mean.
            Everything after it (cutoff, layer-0 scatter, mean cut) is
            unchanged, so the returned function is the detection probability
            as a function of mass instead of the pdf of the observed value.
            The observed value passed in is ignored.

    Returns:
        backward_conv_nd(lnM, obs_vals, all_layer0_args, all_layer1_args,
                          cov_layer0, cov_layer1, n_points,
                          apply_cutoff, cutoff_val)
        → (n_points,) cpdf on the mass grid

        obs_vals: (n_obs,) observed values
        all_layer0_args: tuple of n_obs tuples (prefactors + sr_params per obs)
        all_layer1_args: tuple of n_obs tuples (sr_params per obs)
        cov_layer0: (n_obs, n_obs) covariance matrix for layer 0
        cov_layer1: (n_obs, n_obs) covariance matrix for layer 1
    """

    if xdep_scatter_layer0:
        assert n_obs == 1, "xdep_scatter_layer0 supports only 1-observable sets"
    if selection_probability:
        assert n_obs == 1, "selection_probability supports only 1-observable sets"
        assert obs_range is not None and len(obs_range) == 2
        _obs_lo = float(obs_range[0])
        _obs_hi = float(obs_range[1])

    def backward_conv_nd(lnM, obs_vals, all_layer0_args, all_layer1_args,
                          cov_layer0, cov_layer1, n_points,
                          apply_cutoff, cutoff_val,
                          mean_cut_val=-jnp.inf,
                          sigma_x_row=None, lnM_ref=None):
        # [q_mean_cutoff 2026-08-28] mean_cut_val = pre-intrinsic-scatter
        # truncation threshold in the SELECTION observable's layer-0 OUTPUT
        # space (ln q-bar); the mass-grid mask x_l0_list[0] < mean_cut_val is
        # applied to the final mass-space cpdf in every path. Default -inf =
        # never fires = bit-identical legacy behaviour.

        # ── Forward pass: layer 0 on lnM grid ──
        x_l0_list = []
        x_l0_linear_list = []
        for j in range(n_obs):
            if layer0_returns_aux_list[j]:
                x_l0_j, _ = layer0_fns[j](lnM, *all_layer0_args[j])
            else:
                x_l0_j = layer0_fns[j](lnM, *all_layer0_args[j])
            x_l0_list.append(x_l0_j)
            x_l0_linear_list.append(jnp.linspace(x_l0_j[0], x_l0_j[-1], n_points))

        # ── Backward pass: start from layer 1 (measurement layer) ──

        # Evaluate layer 1 on linear grids and compute residuals
        x_l1_residuals = []
        x_l1_raw = []
        for j in range(n_obs):
            if len(all_layer1_args[j]) > 0:
                x_l1_j = layer1_fns[j](x_l0_linear_list[j], *all_layer1_args[j])
            else:
                x_l1_j = layer1_fns[j](x_l0_linear_list[j])
            x_l1_raw.append(x_l1_j)
            x_l1_residuals.append(x_l1_j - obs_vals[j])

        if n_obs == 1:
            # ── 1D path (same as build_backward_conv_1d) ──
            if selection_probability:
                # P(obs_lo < observed < obs_hi | layer-1 mean), Gaussian of
                # variance cov_layer1; erfc keeps the far tail accurate
                _s1 = jnp.sqrt(2. * cov_layer1[0, 0])
                cpdf = 0.5 * (jsp_erfc((_obs_lo - x_l1_raw[0]) / _s1)
                              - jsp_erfc((_obs_hi - x_l1_raw[0]) / _s1))
            else:
                cpdf = eval_gaussian_nd(
                    jnp.array(x_l1_residuals),  # (1, n_points)
                    cov=cov_layer1)

            # Observable cutoff (on first/only observable)
            cpdf = jnp.where(apply_cutoff & (x_l1_raw[0] < cutoff_val), 0., cpdf)

            # Layer-0 convolution
            x_lin = x_l0_linear_list[0]
            if xdep_scatter_layer0:
                # [mass-dep scatter 2026-08-29, GATED] per-mass-point width:
                # row i (output mass point lnM_i, layer-0 mean x_l0_i)
                # integrates the layer-1 backward pdf against
                # N(x_l0_i - x; sigma(lnM_i)) — one contraction replaces
                # [FFT conv + interp]; normalisation below.
                sig_i = jnp.maximum(jnp.interp(lnM, lnM_ref, sigma_x_row), 1e-30)
                target = x_l0_list[0]
                K = jnp.exp(-0.5 * ((target[:, None] - x_lin[None, :])
                                    / sig_i[:, None])**2)
                # normalise each row by the FULL-WINDOW kernel sum S(sigma_i)
                # (the stationary path's sum(kernel), centred mid-grid) — NOT
                # the row sum: row-sum renormalisation inflates edge-truncated
                # windows, a sigma-dependent (hence parameter-dependent)
                # departure from the certified zero-padded convention (caught
                # by the tilt-stability check, test 34579952).
                dxl = x_lin[1] - x_lin[0]
                x_kern = x_lin - jnp.mean(x_lin) + 0.5 * dxl
                S_i = jnp.maximum(jnp.sum(
                    jnp.exp(-0.5 * (x_kern[None, :] / sig_i[:, None])**2),
                    axis=1), 1e-300)
                cpdf_q = (K @ cpdf) / S_i
                # tiny-sigma fallback (mirrors the stationary path's
                # cov <= 1e-20 no-scatter branch): plain interpolation
                cpdf_i = interp_uniform(target, target[0], target[-1],
                                        n_points, cpdf)
                cpdf = jnp.where(sig_i > 1e-10, cpdf_q, cpdf_i)
                cpdf = jnp.maximum(cpdf, 0.)
            else:
                dx = x_lin[1] - x_lin[0]
                x_kernel = x_lin - jnp.mean(x_lin) + 0.5 * dx

                cov_l0_scalar = cov_layer0[0, 0]
                kernel = gaussian_1d(x_kernel, jnp.maximum(jnp.sqrt(cov_l0_scalar), 1e-30))
                cpdf_conv = convolve_nd(cpdf, kernel, circular=nd_circular)
                cpdf = jnp.where(cov_l0_scalar > 1e-20, cpdf_conv, cpdf)

                cpdf = jnp.maximum(cpdf, 0.)

                # Interpolate back to original (SR-distorted) grid
                cpdf = interp_uniform(x_l0_list[0], x_l0_list[0][0], x_l0_list[0][-1],
                                       n_points, cpdf)
            # [q_mean_cutoff] pre-scatter mass-floor mask (ln q-bar space).
            # [anti-aliased 2026-08-28] fractional-cell edge weight instead of a
            # binary step: second-order accurate, continuous in parameters (no
            # grid-phase sawtooth for a SAMPLED cutoff). Exactly 1 when unset
            # (mean_cut_val = -inf -> clip(+inf) = 1 -> cpdf * 1.0 bit-identical).
            _dxs = jnp.maximum(jnp.abs(jnp.gradient(x_l0_list[0])), 1e-30)
            cpdf = cpdf * jnp.clip((x_l0_list[0] - mean_cut_val) / _dxs + 0.5, 0., 1.)
        elif n_obs == 2:
            # ── Optimized 2D path ──
            # Use meshgrid + eval_gaussian_nd (XLA-friendly kernel fusion)
            x1_stack = jnp.stack(x_l1_residuals)  # (2, n_points)
            x_mesh = get_mesh(x1_stack)  # (2, n_pts, n_pts)
            cpdf = eval_gaussian_nd(x_mesh, cov=cov_layer1)

            # Observable cutoff (selection obs = index 0)
            mask = x_mesh[0] + obs_vals[0] < cutoff_val
            cpdf = jnp.where(apply_cutoff & mask, 0., cpdf)

            # ── Layer-0 convolution kernel ──
            x_p_m_list = []
            for j in range(2):
                x_lin = x_l0_linear_list[j]
                dx = x_lin[1] - x_lin[0]
                x_p_m_list.append(x_lin - jnp.mean(x_lin) + 0.5 * dx)

            x_p_m_stack = jnp.stack(x_p_m_list)
            x_p_mesh = get_mesh(x_p_m_stack)
            has_scatter = ~jnp.all(cov_layer0 == 0.)
            kernel = eval_gaussian_nd(x_p_mesh, cov=cov_layer0)
            cpdf_conv = convolve_nd(cpdf, kernel, circular=nd_circular)
            cpdf = jnp.where(has_scatter, cpdf_conv, cpdf)

            cpdf = jnp.maximum(cpdf, 0.)

            # Bilinear interpolation at diagonal points only
            xi0 = x_l0_list[0]
            xi1 = x_l0_list[1]
            x0s = x_l0_linear_list[0][0]
            x1s = x_l0_linear_list[1][0]
            dx0 = x_l0_linear_list[0][1] - x0s
            dx1 = x_l0_linear_list[1][1] - x1s
            n_p = n_points

            fi0 = jnp.clip((xi0 - x0s) / dx0, 0., n_p - 1 - 1e-7)
            fi1 = jnp.clip((xi1 - x1s) / dx1, 0., n_p - 1 - 1e-7)
            i0 = jnp.clip(jnp.floor(fi0).astype(jnp.int32), 0, n_p - 2)
            i1 = jnp.clip(jnp.floor(fi1).astype(jnp.int32), 0, n_p - 2)
            t0 = fi0 - i0
            t1 = fi1 - i1
            cpdf = (cpdf[i0, i1] * (1 - t0) * (1 - t1) +
                    cpdf[i0, i1 + 1] * (1 - t0) * t1 +
                    cpdf[i0 + 1, i1] * t0 * (1 - t1) +
                    cpdf[i0 + 1, i1 + 1] * t0 * t1)
            # [q_mean_cutoff] pre-scatter mass-floor mask (ln q-bar space).
            # [anti-aliased 2026-08-28] fractional-cell edge weight instead of a
            # binary step: second-order accurate, continuous in parameters (no
            # grid-phase sawtooth for a SAMPLED cutoff). Exactly 1 when unset
            # (mean_cut_val = -inf -> clip(+inf) = 1 -> cpdf * 1.0 bit-identical).
            _dxs = jnp.maximum(jnp.abs(jnp.gradient(x_l0_list[0])), 1e-30)
            cpdf = cpdf * jnp.clip((x_l0_list[0] - mean_cut_val) / _dxs + 0.5, 0., 1.)
        else:
            # ── General N-D path (3+ observables) ──
            x1_stack = jnp.stack(x_l1_residuals)
            x_mesh = get_mesh(x1_stack)
            cpdf = eval_gaussian_nd(x_mesh, cov=cov_layer1)

            mask = x_mesh[0] + obs_vals[0] < cutoff_val
            cpdf = jnp.where(apply_cutoff & mask, 0., cpdf)

            x_p_m_list = []
            for j in range(n_obs):
                x_lin = x_l0_linear_list[j]
                dx = x_lin[1] - x_lin[0]
                x_p_m_list.append(x_lin - jnp.mean(x_lin) + 0.5 * dx)

            x_p_m_stack = jnp.stack(x_p_m_list)
            x_p_mesh = get_mesh(x_p_m_stack)
            has_scatter = ~jnp.all(cov_layer0 == 0.)
            kernel = eval_gaussian_nd(x_p_mesh, cov=cov_layer0)
            cpdf_conv = convolve_nd(cpdf, kernel, circular=nd_circular)
            cpdf = jnp.where(has_scatter, cpdf_conv, cpdf)
            cpdf = jnp.maximum(cpdf, 0.)

            diag_points = jnp.stack(x_l0_list, axis=-1)
            linear_grids = tuple(x_l0_linear_list[j] for j in range(n_obs))
            interp = RegularGridInterpolator(linear_grids, cpdf,
                                              fill_value=0., bounds_error=False)
            cpdf = interp(diag_points)
            # [q_mean_cutoff] pre-scatter mass-floor mask (ln q-bar space).
            # [anti-aliased 2026-08-28] fractional-cell edge weight instead of a
            # binary step: second-order accurate, continuous in parameters (no
            # grid-phase sawtooth for a SAMPLED cutoff). Exactly 1 when unset
            # (mean_cut_val = -inf -> clip(+inf) = 1 -> cpdf * 1.0 bit-identical).
            _dxs = jnp.maximum(jnp.abs(jnp.gradient(x_l0_list[0])), 1e-30)
            cpdf = cpdf * jnp.clip((x_l0_list[0] - mean_cut_val) / _dxs + 0.5, 0., 1.)

        return cpdf

    return backward_conv_nd


def build_2d_forward_fn(layer0_fns, layer1_fns, layer0_returns_aux_list,
                        pref_fns, n_psr_list, n_pts,
                        n_pc_l0_list=(0, 0), n_pc_l1_list=(0, 0)):
    """Factory: forward pass for 2D backward conv (separate JIT stage A).

    Computes per-cluster: lnM grid → prefactors → layer-0 → layer-1 → residuals.
    Returns arrays consumed by the 2D conv core (stage B).
    """

    def per_cluster(mn, mx, obs_vals,
                    E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                    H0, D_CMB, gamma, z_c,
                    all_pref_sr, all_layer0_sr, all_layer1_sr,
                    all_layer0_sr_pc, all_layer1_sr_pc,
                    patch_idx):
        lnM = jnp.linspace(mn, mx, n_pts)

        x_l0_list = []
        x_l0_lin_list = []
        x_l1_residuals = []

        for j in range(2):
            psr_j = tuple(p[patch_idx] for p in all_pref_sr[j])
            l0_j = tuple(p[patch_idx] for p in all_layer0_sr[j])
            l1_j = tuple(p[patch_idx] for p in all_layer1_sr[j])
            l0_pc_j = all_layer0_sr_pc[j]
            l1_pc_j = all_layer1_sr_pc[j]
            prefactors = pref_fns[j](E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                                     H0, D_CMB, gamma, z_c, *psr_j)
            layer0_args = prefactors + l0_j + l0_pc_j

            if layer0_returns_aux_list[j]:
                x_l0_j, _ = layer0_fns[j](lnM, *layer0_args)
            else:
                x_l0_j = layer0_fns[j](lnM, *layer0_args)

            x_l0_list.append(x_l0_j)
            x_l0_lin = jnp.linspace(x_l0_j[0], x_l0_j[-1], n_pts)
            x_l0_lin_list.append(x_l0_lin)

            layer1_args = prefactors + l1_j + l1_pc_j
            if len(layer1_args) > 0:
                x_l1_j = layer1_fns[j](x_l0_lin, *layer1_args)
            else:
                x_l1_j = layer1_fns[j](x_l0_lin)

            x_l1_residuals.append(x_l1_j - obs_vals[j])

        # Pack outputs: residuals, kernel coords, interp coords, grid info
        r0 = x_l1_residuals[0]
        r1 = x_l1_residuals[1]
        kc0 = x_l0_lin_list[0] - jnp.mean(x_l0_lin_list[0]) + 0.5 * (x_l0_lin_list[0][1] - x_l0_lin_list[0][0])
        kc1 = x_l0_lin_list[1] - jnp.mean(x_l0_lin_list[1]) + 0.5 * (x_l0_lin_list[1][1] - x_l0_lin_list[1][0])
        x_l0_0 = x_l0_list[0]
        x_l0_1 = x_l0_list[1]
        x_lin_0_start = x_l0_lin_list[0][0]
        x_lin_1_start = x_l0_lin_list[1][0]
        dx0 = x_l0_lin_list[0][1] - x_l0_lin_list[0][0]
        dx1 = x_l0_lin_list[1][1] - x_l0_lin_list[1][0]

        return r0, r1, kc0, kc1, x_l0_0, x_l0_1, x_lin_0_start, x_lin_1_start, dx0, dx1

    vmap_in = (
        0, 0,               # mn, mx
        0,                  # obs_vals (batch, 2)
        0, 0, 0, 0,        # cosmo per-cluster
        None, None, None, 0,  # cosmo scalars + z_c (per-cluster)
        tuple([tuple([None]*n) for n in n_psr_list]),  # all_pref_sr (n_patches, ...)
        tuple([None]*2),    # all_layer0_sr (n_patches, ...)
        tuple([None]*2),    # all_layer1_sr (n_patches, ...)
        tuple([tuple([0]*n) if n > 0 else () for n in n_pc_l0_list]),  # per-cluster L0
        tuple([tuple([0]*n) if n > 0 else () for n in n_pc_l1_list]),  # per-cluster L1
        0,                  # patch_idx (per-cluster)
    )

    return jax.jit(jax.vmap(per_cluster, in_axes=vmap_in))


def build_2d_conv_fn(n_pts, nd_circular=True):
    """Factory: pure-math 2D conv core (separate JIT stage B).

    Takes pre-computed arrays from the forward pass. No SR functions inside —
    prevents XLA from fusing with the forward pass, avoiding shared memory
    overflow on Blackwell GPUs (128×128×8 = 128KB > 101KB limit).
    """

    def per_cluster(r0, r1, kc0, kc1, x_l0_0, x_l0_1,
                    x_lin_0_start, x_lin_1_start, dx0, dx1,
                    obs_val_0, inv_cov1, norm1, inv_cov0, norm0,
                    has_scatter, apply_cutoff, cutoff_val, mean_cut_val):
        # Layer-1 Gaussian (outer product — no meshgrid)
        maha1 = (inv_cov1[0, 0] * r0[:, None]**2 +
                 inv_cov1[1, 1] * r1[None, :]**2 +
                 2. * inv_cov1[0, 1] * r0[:, None] * r1[None, :])
        cpdf = norm1 * jnp.exp(-0.5 * maha1)

        # Observable cutoff
        raw1 = r0 + obs_val_0
        cpdf = jnp.where(apply_cutoff & (raw1[:, None] < cutoff_val), 0., cpdf)

        # Layer-0 kernel (outer product)
        maha0 = (inv_cov0[0, 0] * kc0[:, None]**2 +
                 inv_cov0[1, 1] * kc1[None, :]**2 +
                 2. * inv_cov0[0, 1] * kc0[:, None] * kc1[None, :])
        kernel = norm0 * jnp.exp(-0.5 * maha0)

        cpdf_conv = convolve_nd(cpdf, kernel, circular=nd_circular)
        cpdf = jnp.where(has_scatter, cpdf_conv, cpdf)
        cpdf = jnp.maximum(cpdf, 0.)

        # Bilinear interpolation at diagonal points
        n_p = n_pts
        fi0 = jnp.clip((x_l0_0 - x_lin_0_start) / dx0, 0., n_p - 1 - 1e-7)
        fi1 = jnp.clip((x_l0_1 - x_lin_1_start) / dx1, 0., n_p - 1 - 1e-7)
        i0 = jnp.clip(jnp.floor(fi0).astype(jnp.int32), 0, n_p - 2)
        i1 = jnp.clip(jnp.floor(fi1).astype(jnp.int32), 0, n_p - 2)
        t0 = fi0 - i0; t1 = fi1 - i1
        cpdf = (cpdf[i0, i1] * (1 - t0) * (1 - t1) +
                cpdf[i0, i1 + 1] * (1 - t0) * t1 +
                cpdf[i0 + 1, i1] * t0 * (1 - t1) +
                cpdf[i0 + 1, i1 + 1] * t0 * t1)

        # [q_mean_cutoff 2026-08-28] pre-scatter mass-floor mask: x_l0_0 is the
        # selection observable's layer-0 forward output (ln q-bar) at each mass
        # point of the diagonal. [anti-aliased 2026-08-28] fractional-cell edge
        # weight (see backward_conv_nd); exactly 1 when unset (-inf).
        _dxs = jnp.maximum(jnp.abs(jnp.gradient(x_l0_0)), 1e-30)
        cpdf = cpdf * jnp.clip((x_l0_0 - mean_cut_val) / _dxs + 0.5, 0., 1.)

        return cpdf

    vmap_in = (
        0, 0, 0, 0, 0, 0,  # r0, r1, kc0, kc1, x_l0_0, x_l0_1
        0, 0, 0, 0,        # x_lin_0_start, x_lin_1_start, dx0, dx1
        0,                  # obs_val_0 (per-cluster for cutoff)
        0, 0,               # inv_cov1, norm1 (per-cluster)
        0, 0,               # inv_cov0, norm0 (per-cluster)
        0,                  # has_scatter (per-cluster)
        None, None, None,   # apply_cutoff, cutoff_val, mean_cut_val
    )

    return jax.jit(jax.vmap(per_cluster, in_axes=vmap_in))


def _lagrange6(t):
    """Weights of the 6-point Lagrange interpolation at offset t from the first of six
    equally spaced nodes (nodes at 0 ... 5). t: (...,) -> (..., 6)."""
    ws = []
    for k in range(6):
        w = 1.
        for j in range(6):
            if j != k:
                w = w * (t - j) / (k - j)
        ws.append(w)
    return jnp.stack(ws, axis=-1)


def build_2d_xdep_conv_fn(n_pts, a_xdep, b_xdep, n_nodes=16, i_batch=32, i_stride=1):
    """Factory: second stage of the backward convolution of a 2-observable correlation
    set whose layer-0 scatter depends on the mass point (x-dependent widths of one or
    both observables, with a correlation coefficient rho).

    Valid when the layer-1 covariance of the two observables is diagonal, so that the
    layer-1 pdf is a product p_a(x_a) p_b(x_b). The correlated layer-0 Gaussian then
    factorises: with D one observable and T the other,
        N2 = N(d_D; s_D) N(d_T - rho (s_T / s_D) d_D; s_T sqrt(1 - rho^2)),
    and the value at mass point i (layer-0 means X_D, X_T, widths s_D, s_T there) is

        I_i = sum_l p_D(x_l) N(X_D - x_l; s_D) F(X_T - rho (s_T / s_D) (X_D - x_l); s_T sqrt(1 - rho^2)),

    F(y; s) = the layer-1 pdf of T convolved with a Gaussian of width s, tabulated on
    the (zero-padded) grid of T by FFT. D ("direct") is an observable WITH x-dependent
    scatter: b if only b has it, a otherwise. T ("tabulated") is the other one:
      - T without x-dependent scatter: s is the same at every mass point, F is ONE
        convolution;
      - T with x-dependent scatter (both observables have it): F at n_nodes widths,
        log-spaced between the smallest and the largest needed, 6-point Lagrange in
        ln s.
    F is looked up by 6-point Lagrange. For T WITHOUT x-dependent scatter the result is
    obtained with T at the two grid points bracketing its mean and interpolated
    linearly: the scheme of the stationary 1-observable path (convolution on the grid,
    then linear interpolation to the mean), kept at every rho, so that the 2-observable
    set carries the same interpolation convention as the separate sets and as the
    stationary 2D path. Gaussian weights are normalised by the full-window kernel sum
    on the observable's own grid. rho = 0 then gives the product of the two
    1-observable backward convolutions as the separate sets evaluate them.
    Cost per cluster: n_pts^2 kernel evaluations and table look-ups (n_pts^3 for the
    direct double sum).

    i_stride > 1: the result is evaluated at every i_stride-th mass point (and at the
    points after the last of those) and interpolated (6-point Lagrange in the mass
    index, of the logarithm where the stencil values are positive); it trades accuracy
    for time; 1 (default) = every mass point.

    a_xdep, b_xdep: STATIC bools, whether observable a (index 0, the one carrying the
    observable cutoff) / b (index 1) has x-dependent layer-0 scatter (at least one).
    """
    assert a_xdep or b_xdep
    swap = bool(b_xdep and not a_xdep)        # D = b, T = a
    t_xdep = bool(a_xdep and b_xdep)          # T has x-dependent scatter only when both have
    n_pad = n_pts // 2
    n_big = n_pts + 2 * n_pad
    assert n_nodes >= 6
    # mass points evaluated: every i_stride-th one, plus the points after the last of those
    _idx_c = np.arange(0, n_pts, i_stride)
    _idx_tail = np.arange(_idx_c[-1] + 1, n_pts)
    assert i_stride == 1 or len(_idx_c) >= 6

    def per_cluster(mn, mx, r0, r1, kc0, kc1, x_l0_0, x_l0_1,
                    x_lin_0_start, x_lin_1_start, dx0, dx1,
                    obs_val_0, var1_a, var1_b, rho, sig_a_row, sig_b_row, lnM_ref,
                    apply_cutoff, cutoff_val, mean_cut_val):
        lnM = jnp.linspace(mn, mx, n_pts)
        sa = jnp.maximum(jnp.interp(lnM, lnM_ref, sig_a_row), 1e-30)
        sb = jnp.maximum(jnp.interp(lnM, lnM_ref, sig_b_row), 1e-30)

        # layer-1 pdfs on the two linear grids (product form); observable cutoff on a
        p_a = gaussian_1d(r0, jnp.sqrt(var1_a))
        p_a = jnp.where(apply_cutoff & (r0 + obs_val_0 < cutoff_val), 0., p_a)
        p_b = gaussian_1d(r1, jnp.sqrt(var1_b))

        if swap:
            p_D, p_T, X_D, X_T, s_D, s_T = p_b, p_a, x_l0_1, x_l0_0, sb, sa
            xD0, dxD, kcD, xT0, dxT, kcT = x_lin_1_start, dx1, kc1, x_lin_0_start, dx0, kc0
        else:
            p_D, p_T, X_D, X_T, s_D, s_T = p_a, p_b, x_l0_0, x_l0_1, sa, sb
            xD0, dxD, kcD, xT0, dxT, kcT = x_lin_0_start, dx0, kc0, x_lin_1_start, dx1, kc1
        x_lin_D = xD0 + dxD * jnp.arange(n_pts, dtype=jnp.float64)

        c = rho * s_T / s_D                                  # shift of T per unit of D
        s = jnp.maximum(s_T * jnp.sqrt(1. - rho**2), 1e-3 * jnp.abs(dxT))   # conditional width of T

        # F(y; s) on the padded grid of T
        p_T_pad = jnp.zeros(n_big, dtype=jnp.float64).at[n_pad:n_pad + n_pts].set(p_T)
        kc_pad = (jnp.arange(n_big, dtype=jnp.float64) - n_big / 2. + 1.) * dxT   # as kcT: x - mean(x) + dx / 2

        def _row(sn):
            kern = jnp.exp(-0.5 * (kc_pad / sn)**2)
            # convolve_nd divides by sum(kern); the convention is the kernel sum on T's own grid
            return (convolve_nd(p_T_pad, kern) * jnp.sum(kern)
                    / jnp.maximum(jnp.sum(jnp.exp(-0.5 * (kcT / sn)**2)), 1e-300))
        if t_xdep:
            ln_s0 = jnp.log(jnp.min(s))
            dln = jnp.maximum((jnp.log(jnp.max(s)) - ln_s0) / (n_nodes - 1), 1e-12)
            table = jax.vmap(_row)(jnp.exp(ln_s0 + dln * jnp.arange(n_nodes, dtype=jnp.float64)))   # (n_nodes, n_big)
        else:
            row0 = _row(s[0])                                # s is the same at every mass point
        y0 = xT0 - n_pad * dxT

        def _F(trow, y):
            v = (y - y0) / dxT
            inside = (v >= 0.) & (v <= n_big - 1.)
            l0 = jnp.clip(jnp.floor(v).astype(jnp.int32) - 2, 0, n_big - 6)
            w = _lagrange6(v - l0)
            f = jnp.sum(w * trow[l0[:, None] + jnp.arange(6)], axis=-1)
            return jnp.where(inside, f, 0.)

        def one_i(args):
            XD_i, XT_i, sD_i, c_i, s_i = args
            if t_xdep:
                u = (jnp.log(s_i) - ln_s0) / dln
                j0 = jnp.clip(jnp.floor(u).astype(jnp.int32) - 2, 0, n_nodes - 6)
                trow = _lagrange6(u - j0) @ table[j0 + jnp.arange(6)]
            else:
                trow = row0
            S_D = jnp.maximum(jnp.sum(jnp.exp(-0.5 * (kcD / sD_i)**2)), 1e-300)
            d = XD_i - x_lin_D
            wD = p_D * jnp.exp(-0.5 * (d / sD_i)**2)
            if t_xdep:
                return jnp.sum(wD * _F(trow, XT_i - c_i * d)) / S_D
            # T without x-dependent scatter: the stationary scheme of the 1-observable path
            # (value at the grid points of T, then linear interpolation to the mean X_T).
            # The two grid points g, g + 1 bracketing X_T are one cell apart: the linear
            # combination (1 - t) F(y) + t F(y + dxT) is ONE look-up in the table blended
            # with its copy shifted by one cell, (1 - t) T[m] + t T[m + 1]. Index in the
            # padded table of the point for g: g + n_pad - c d / dxT (an integer when
            # rho = 0, where the look-up returns the table value itself).
            fi = jnp.clip((XT_i - xT0) / dxT, 0., n_pts - 1 - 1e-7)
            g = jnp.clip(jnp.floor(fi).astype(jnp.int32), 0, n_pts - 2)
            t = fi - g
            tblend = (1. - t) * trow[:-1] + t * trow[1:]         # (n_big - 1,)
            v = g + n_pad - c_i * d / dxT
            inside = (v >= 0.) & (v <= n_big - 2.)
            l0 = jnp.clip(jnp.floor(v).astype(jnp.int32) - 2, 0, n_big - 7)
            f = jnp.sum(_lagrange6(v - l0) * tblend[l0[:, None] + jnp.arange(6)], axis=-1)
            return jnp.sum(wD * jnp.where(inside, f, 0.)) / S_D

        _all = (X_D, X_T, s_D, c, s)
        if i_stride == 1:
            cpdf = jax.lax.map(one_i, _all, batch_size=i_batch)
        else:
            coarse = jax.lax.map(one_i, tuple(a[_idx_c] for a in _all), batch_size=i_batch)
            pos = jnp.arange(n_pts, dtype=jnp.float64) / i_stride
            j0 = jnp.clip(jnp.floor(pos).astype(jnp.int32) - 2, 0, len(_idx_c) - 6)
            _w = _lagrange6(pos - j0)
            _st = coarse[j0[:, None] + jnp.arange(6)]
            _pos = jnp.min(_st, axis=-1) > 1e-250
            cpdf = jnp.where(_pos, jnp.exp(jnp.sum(_w * jnp.log(jnp.maximum(_st, 1e-300)), axis=-1)),
                             jnp.sum(_w * _st, axis=-1))
            if len(_idx_tail) > 0:
                tail = jax.lax.map(one_i, tuple(a[_idx_tail] for a in _all), batch_size=i_batch)
                cpdf = cpdf.at[_idx_tail].set(tail)
        cpdf = jnp.maximum(cpdf, 0.)

        # pre-scatter mass-floor mask on the selection observable (as the other paths)
        _dxs = jnp.maximum(jnp.abs(jnp.gradient(x_l0_0)), 1e-30)
        cpdf = cpdf * jnp.clip((x_l0_0 - mean_cut_val) / _dxs + 0.5, 0., 1.)
        return cpdf

    vmap_in = (
        0, 0,               # mn, mx
        0, 0, 0, 0, 0, 0,   # r0, r1, kc0, kc1, x_l0_0, x_l0_1
        0, 0, 0, 0,         # x_lin_0_start, x_lin_1_start, dx0, dx1
        0,                  # obs_val_0
        0, 0, 0,            # var1_a, var1_b, rho (per-cluster)
        0, 0, None,         # sig_a_row, sig_b_row (n_ref,) per cluster; lnM_ref shared
        None, None, None,   # apply_cutoff, cutoff_val, mean_cut_val
    )
    return jax.jit(jax.vmap(per_cluster, in_axes=vmap_in))


def build_sub_bc_jit(layer0_fns, layer1_fns, layer0_returns_aux_list,
                     pref_fns, n_psr_list, n_sub, n_pts, nd_circular=True,
                     xdep_scatter_layer0=False):
    """Factory: build vmapped JIT for backward conv of a sub-pattern.

    xdep_scatter_layer0 (n_sub == 1 only): the observable's layer-0 scatter is
    x-dependent; the compiled function then takes two more arguments, the per-cluster
    width table sigma_x_row (n_ref,) and its shared mass grid lnM_ref.


    For a subset of observables within a correlation set, wraps
    build_backward_conv_nd with prefactor computation and vmaps over clusters.

    Use for n_sub=1 or n_sub>=3.  For n_sub=2, use the split-JIT
    (build_2d_forward_fn + build_2d_conv_fn) to avoid XLA shared-memory
    overflow on Blackwell GPUs.

    Args:
        layer0_fns: list of n_sub pure JAX layer-0 functions
        layer1_fns: list of n_sub pure JAX layer-1 functions
        layer0_returns_aux_list: list of n_sub booleans
        pref_fns: list of n_sub prefactor_fn_unified functions
        n_psr_list: list of n_sub ints (n_prefactor_sr_params per obs)
        n_sub: number of observables in the sub-pattern
        n_pts: n_points_data_lik (mass grid resolution)
        nd_circular: whether to use circular convolution

    Returns:
        jit(vmap(per_cluster, ...))
        per_cluster(mn, mx, obs_vals,
                    E_z, D_A, D_l_CMB, rho_c,
                    H0, D_CMB, gamma,
                    all_pref_sr, all_layer0_sr, all_layer1_sr,
                    cov_l0, cov_l1, apply_cut, cut_val) → cpdf (n_pts,)
    """
    bc_fn = build_backward_conv_nd(
        layer0_fns, layer1_fns, layer0_returns_aux_list, n_sub, nd_circular,
        xdep_scatter_layer0=xdep_scatter_layer0)

    def per_cluster(mn, mx, obs_vals, E_z, D_A, D_l_CMB, rho_c,
                    H0, D_CMB, gamma, z_c,
                    all_pref_sr, all_layer0_sr, all_layer1_sr,
                    cov_l0, cov_l1, apply_cut, cut_val, mean_cut_val,
                    patch_idx, sigma_x_row=None, lnM_ref=None):
        lnM = jnp.linspace(mn, mx, n_pts)
        layer0_args = []
        layer1_args = []
        for k in range(n_sub):
            psr_k = tuple(p[patch_idx] for p in all_pref_sr[k])
            l0_k = tuple(p[patch_idx] for p in all_layer0_sr[k])
            l1_k = tuple(p[patch_idx] for p in all_layer1_sr[k])
            prefs = pref_fns[k](E_z, D_A, D_l_CMB, rho_c,
                                H0, D_CMB, gamma, z_c, *psr_k)
            layer0_args.append(prefs + l0_k)
            layer1_args.append(prefs + l1_k)
        if xdep_scatter_layer0:
            return bc_fn(lnM, obs_vals, tuple(layer0_args), tuple(layer1_args),
                         cov_l0, cov_l1, n_pts, apply_cut, cut_val, mean_cut_val,
                         sigma_x_row=sigma_x_row, lnM_ref=lnM_ref)
        return bc_fn(lnM, obs_vals, tuple(layer0_args), tuple(layer1_args),
                     cov_l0, cov_l1, n_pts, apply_cut, cut_val, mean_cut_val)

    vmap_in = (
        0, 0, 0,                                         # mn, mx, obs_vals
        0, 0, 0, 0,                                      # cosmo per-cluster
        None, None, None, 0,                              # H0, D_CMB, gamma, z_c
        tuple([tuple([None]*n) for n in n_psr_list]),     # all_pref_sr (n_patches, ...)
        tuple([None]*n_sub),                              # all_layer0_sr (n_patches, ...)
        tuple([None]*n_sub),                              # all_layer1_sr (n_patches, ...)
        0, 0,                                             # cov_l0, cov_l1 (per-cluster)
        None, None, None,                                 # apply_cut, cut_val, mean_cut_val
        0,                                                # patch_idx (per-cluster)
    )
    if xdep_scatter_layer0:
        vmap_in = vmap_in + (0, None)                     # sigma_x_row (per-cluster), lnM_ref (shared)
    return jax.jit(jax.vmap(per_cluster, in_axes=vmap_in))


# [removed 2026-06-02] build_backward_conv_1d was dead code: it was built into
# self._bc_fns at initialise() but never invoked. The live data-likelihood path
# is build_backward_conv_nd (n_obs==1 reduces to the same 1D algorithm there).
# Removed per the 2026-06-02 data-integration audit.


def build_mass_range_fn(layer0_fn, layer0_deriv_fn, layer1_fn, layer1_deriv_fn,
                         layer0_returns_aux=False, layer0_deriv_uses_aux=False):
    """Factory: build a mass range estimation function for the selection observable.

    Returns:
        mass_range_fn(lnM_coarse, obs_val, layer0_args, layer1_args,
                       layer0_deriv_args, layer1_deriv_args,
                       sigma_scatter_0, sigma_mass_prior, lnM0_min, lnM0_max)
        -> (lnM_min, lnM_max)
    """
    def mass_range_fn(lnM_coarse, obs_val,
                       layer0_args, layer1_args,
                       layer0_deriv_args, layer1_deriv_args,
                       sigma_scatter_0, sigma_mass_prior, lnM0_min, lnM0_max):
        # Forward through layers on coarse grid
        if layer0_returns_aux:
            x1, aux = layer0_fn(lnM_coarse, *layer0_args)
        else:
            x1 = layer0_fn(lnM_coarse, *layer0_args)
            aux = None

        if len(layer1_args) > 0:
            x2 = layer1_fn(x1, *layer1_args)
        else:
            x2 = layer1_fn(x1)

        i_min = jnp.argmin(jnp.abs(obs_val - x2))
        lnM_c = lnM_coarse[i_min]

        # Derivatives at centre
        if layer0_deriv_fn is not None:
            if layer0_deriv_uses_aux and aux is not None:
                d0 = layer0_deriv_fn(aux[i_min], *layer0_deriv_args)
            else:
                d0 = layer0_deriv_fn(lnM_coarse[i_min], *layer0_deriv_args)
        else:
            d0 = jnp.float64(1.0)

        if layer1_deriv_fn is not None:
            d1 = layer1_deriv_fn(x1[i_min], *layer1_deriv_args)
        else:
            d1 = jnp.float64(1.0)

        sd0 = jnp.maximum(jnp.abs(d0), 1e-30)
        sd1 = jnp.maximum(jnp.abs(d1), 1e-30)
        DlnM = jnp.sqrt((1.0 / sd1)**2 + (sigma_scatter_0 / sd0)**2)

        lnM_min = jnp.maximum(lnM_c - sigma_mass_prior * DlnM, lnM0_min)
        lnM_max = jnp.minimum(lnM_c + sigma_mass_prior * DlnM, lnM0_max)
        return lnM_min, lnM_max

    return mass_range_fn


def build_stacked_kernel(layer0_fn, mean_fn, layer0_returns_aux=False,
                         xdep_scatter_layer0=False, xdep_chunk=256, xdep_src_bin=1):
    """Factory: build a stacked observable kernel for one cluster.

    Args:
        xdep_scatter_layer0: STATIC bool (closure). When True (only for
            n_layers_stacked > 1) the layer-0 scatter applied to the cluster's
            mass pdf is x-dependent: every mass point carries its own Gaussian
            width, sigma(lnM), interpolated from (lnM_ref, sigma_x_row) onto
            the cluster's mass grid -- the same table the per-cluster backward
            convolution uses (scatter.get_std_x). The stationary FFT
            convolution is replaced by the direct sum
                pdf(y_j) = sum_i pdf(x_i) N(y_j - x_i; sigma_i)
            on the same uniform layer-0 grid; the result is normalised to unit
            integral as in the stationary path. With a constant sigma the two
            agree to rounding. When False the kernel is the stationary one and
            sigma_x_row / lnM_ref are ignored at trace time.
        xdep_chunk: STATIC int. Output points evaluated per step of the direct
            sum (bounds the size of the dense table: xdep_chunk x n_points).
        xdep_src_bin: STATIC int, must divide n_points_stacked. 1 = the direct
            sum over every point of the layer-0 grid. > 1: consecutive source
            points are merged in groups of xdep_src_bin into one Gaussian each,
            with the group's total weight, its weighted mean position and the
            weighted mean of sigma^2 plus the weighted variance of the positions
            within the group (moments matched to second order), which divides
            the cost of the sum by xdep_src_bin. The source pdf on the layer-0
            grid is a linear interpolation of the cluster's mass pdf, sampled
            more coarsely, so groups narrower than sigma lose nothing.

    Returns:
        stacked_kernel(cpdf_with_hmf, lnM, layer0_args,
                        mean_fn_pref_args, mean_fn_sr_args,
                        sigma_scatter_0, sigma_scatter_min,
                        n_points_stacked, compute_stacked_cov,
                        n_layers_stacked, compute_full_cov=False,
                        sigma_x_row=None, lnM_ref=None)
        -> (obs_mean, obs_var)
    """
    def stacked_kernel(cpdf_with_hmf, lnM,
                        layer0_args, mean_fn_pref_args, mean_fn_sr_args,
                        sigma_scatter_0, sigma_scatter_min,
                        n_points_stacked, compute_stacked_cov,
                        n_layers_stacked, compute_full_cov=False,
                        sigma_x_row=None, lnM_ref=None):
        # Normalise cpdf
        norm = simpson(cpdf_with_hmf, x=lnM)
        cpdf = cpdf_with_hmf / jnp.maximum(norm, 1e-300)
        x0 = lnM

        # Multi-layer propagation
        if n_layers_stacked > 1:
            if layer0_returns_aux:
                x1, _aux = layer0_fn(x0, *layer0_args)
            else:
                x1 = layer0_fn(x0, *layer0_args)

            dx1_dx0 = jnp.gradient(x1, x0)
            safe_deriv = jnp.where(jnp.abs(dx1_dx0) < 1e-30, 1e-30, jnp.abs(dx1_dx0))
            cpdf = cpdf / safe_deriv

            x1_interp = jnp.linspace(jnp.min(x1), jnp.max(x1), n_points_stacked)
            cpdf = jnp.interp(x1_interp, x1, cpdf, left=0., right=0.)

            if xdep_scatter_layer0:
                # x-dependent layer-0 scatter: sigma on the cluster's mass grid
                # (from the reference table), carried to the uniform layer-0
                # grid along the same mapping as the pdf; then the direct sum
                # over source points, each with its own normalised Gaussian
                # (the 1/sigma_i factor matters once sigma varies; constant
                # factors drop in the normalisation below).
                sig_m = jnp.interp(lnM, lnM_ref, sigma_x_row)
                sig_i = jnp.maximum(jnp.interp(x1_interp, x1, sig_m), 1e-30)
                if xdep_src_bin > 1:
                    assert n_points_stacked % xdep_src_bin == 0, (
                        f"xdep_src_bin={xdep_src_bin} must divide n_points={n_points_stacked}")
                    _ng = n_points_stacked // xdep_src_bin
                    wg = cpdf.reshape(_ng, xdep_src_bin)
                    xg = x1_interp.reshape(_ng, xdep_src_bin)
                    vg = (sig_i**2).reshape(_ng, xdep_src_bin)
                    w_g = jnp.sum(wg, axis=1)
                    # a group with negligible weight (far tail of the pdf, where the
                    # weighted sums underflow) contributes nothing; it keeps its
                    # central position and mean width so that no 0/0 is formed
                    w_ok = w_g > 1e-200 * jnp.max(w_g)
                    w_safe = jnp.where(w_ok, w_g, 1.)
                    x_g = jnp.where(w_ok, jnp.sum(wg * xg, axis=1) / w_safe, jnp.mean(xg, axis=1))
                    v_g = jnp.where(w_ok,
                                    jnp.sum(wg * (vg + (xg - x_g[:, None])**2), axis=1) / w_safe,
                                    jnp.mean(vg, axis=1))
                    x_src = x_g
                    sig_src = jnp.sqrt(v_g)
                    src = jnp.where(w_ok, w_g / sig_src, 0.)
                else:
                    x_src = x1_interp
                    sig_src = sig_i
                    src = cpdf / sig_i
                n_ch = -(-n_points_stacked // xdep_chunk)
                y_pad = jnp.concatenate([
                    x1_interp,
                    jnp.full((n_ch * xdep_chunk - n_points_stacked,), x1_interp[-1])])

                def _rows(y_c):
                    K = jnp.exp(-0.5 * ((y_c[:, None] - x_src[None, :])
                                        / sig_src[None, :])**2)
                    return K @ src

                cpdf_x = jax.lax.map(_rows, y_pad.reshape(n_ch, xdep_chunk)
                                     ).reshape(-1)[:n_points_stacked]
                # same convention as the stationary path: no scatter applied
                # when the width is not above sigma_scatter_min
                cpdf = jnp.where(jnp.min(sig_i) > sigma_scatter_min, cpdf_x, cpdf)
            else:
                cpdf = convolve_1d(x1_interp, cpdf, sigma=sigma_scatter_0,
                                    sigma_min=sigma_scatter_min)
            x0 = x1_interp

            norm2 = simpson(cpdf, x=x0)
            cpdf = cpdf / jnp.maximum(norm2, 1e-300)
            sigma_intrinsic = jnp.float64(0.)
        else:
            sigma_intrinsic = sigma_scatter_0

        # mean_fn signature: (x0, *pref_args, *sr_args, sigma_intrinsic, compute_var=...)
        # compute_var is forced on when the full covariance is requested, since
        # the per-component measurement-noise variance (var_vec) is the diagonal
        # part of the full Σ.
        mean_vec, var_vec = mean_fn(
            x0, *mean_fn_pref_args, *mean_fn_sr_args,
            sigma_intrinsic, compute_var=(compute_stacked_cov or compute_full_cov))

        # Support scalar (n_mass,) and vector (n_mass, K, ...) observables:
        # broadcast cpdf to mean_vec's rank, integrate along the mass axis (0).
        # Mirrors the numpy cosmocnc behaviour at get_log_lik_stacked
        # (cnc.py line ~1219: simpson(obs_mean_vec * cpdf[:, np.newaxis], axis=0)).
        cpdf_b = cpdf.reshape(cpdf.shape + (1,) * (mean_vec.ndim - 1))
        obs_mean = simpson(mean_vec * cpdf_b, x=x0, axis=0)
        obs_second_moment = simpson((var_vec + mean_vec**2) * cpdf_b, x=x0, axis=0)
        obs_var = obs_second_moment - obs_mean**2

        if compute_full_cov:
            # Full covariance ACROSS the vector components, including the
            # coherent WL-mass-scatter correlation that the per-component
            # `obs_var` (diagonal) drops. The per-cluster mass posterior `cpdf`
            # already carries the layer-0 (e.g. s_wl) scatter, and a single
            # scalar mass fluctuation moves all radial bins together through the
            # NFW M-dependence of g(r;M). Hence the mass part is the full
            # second-moment outer product:
            #     Σ_mass(i,j) = E_cpdf[g_i g_j] − E[g_i] E[g_j]      (off-diag ≠ 0)
            # The measurement noise (var_vec) is independent per component, so it
            # contributes ONLY to the diagonal:
            #     Σ(i,j) = Σ_mass(i,j) + δ_ij · E_cpdf[var_vec_i].
            # By construction diag(Σ) == obs_var to machine precision (the
            # regression invariant the verification test checks). Generic over
            # scalar (K=1 → 1×1) and vector (K>1) observables.
            mv = mean_vec.reshape(mean_vec.shape[0], -1)             # (n_mass, K)
            # var_vec may be a 0-d scalar (e.g. p_sim's measurement variance is a
            # scalar jnp.where, survey_sr_..._jax.py:379); broadcast to mean_vec's
            # shape first — exactly as the diagonal `var_vec + mean_vec**2` above —
            # so the (n_mass, K) reshape is valid for scalar and vector observables.
            vv = jnp.broadcast_to(var_vec, mean_vec.shape).reshape(mean_vec.shape[0], -1)
            cpdf_1 = cpdf.reshape(cpdf.shape[0], 1)                  # (n_mass, 1)
            E_gg = simpson(mv[:, :, None] * mv[:, None, :] * cpdf_1[:, :, None],
                           x=x0, axis=0)                            # (K, K)  E[g_i g_j]
            mean_flat = obs_mean.reshape(-1)                         # (K,)
            cov_mass = E_gg - mean_flat[:, None] * mean_flat[None, :]
            E_meas = simpson(vv * cpdf_1, x=x0, axis=0)              # (K,)  E[var_meas_i]
            obs_cov = cov_mass + jnp.diag(E_meas)                    # (K, K)
            return obs_mean, obs_var, obs_cov

        return obs_mean, obs_var

    return stacked_kernel


def build_abundance_kernel(layer_fns, layer_deriv_fns,
                            layer_returns_aux_list, layer_deriv_uses_aux_list,
                            n_layers, n_points,
                            direct_final_conv=False, direct_chunk=128,
                            xdep_scatter_layer0=False,
                            xdep_fast=False, xdep_src_bin=8, xdep_out_stride=1,
                            xdep_estimate_only=False, xdep_chunk=64):
    """Factory: build an N-layer abundance kernel for one redshift slice.

    Layer functions are captured in the closure (constant across MCMC).
    All dynamic parameters are explicit arguments.
    n_layers and n_points are captured in closure (constant, control trace structure).

    Args:
        layer_fns: list of N pure JAX layer functions
        layer_deriv_fns: list of N derivative functions (or None per layer)
        layer_returns_aux_list: list of N booleans
        layer_deriv_uses_aux_list: list of N booleans
        n_layers: int, number of layers (for trace-time loop unrolling)
        n_points: int, grid size (controls array shapes)
        direct_final_conv: STATIC bool (closure; trace-structure choice)
            [direct-conv 2026-08-27, GATED default OFF]. When True, the FINAL
            layer's scatter convolution is evaluated as an explicit quadrature
            in the layer's INPUT coordinate (the uniform grid of the previous
            layer — log-spaced for q-type observables):
                n(q_i) = int dn/dx0(x0) N(q_i - x1(x0); sigma) dx0
            directly on obs_select_vec — no derivative division, no
            linear-in-output re-tabulation, no FFT. This keeps a mass power
            law on its natively-resolved log grid, making the abundance
            convergent in M_min at fixed n_points by construction (the
            linear-in-q re-tabulation is what drives the first-order low-M_min
            artifact; jobs 34159557/34417919). VALIDITY: the final layer's
            scatter must be genuine and resolved by the observable window
            (e.g. the unit q noise); sigma is floored at sigma_scatter_min
            only as a numerical guard.
        direct_chunk: STATIC int, obs_select_vec chunk size of the lax.scan
            kernel-matrix contraction (bounds peak memory of the batched
            (chunk x n_points) Gaussian kernel inside the z/patch vmaps; must
            divide n_points).
        xdep_scatter_layer0: STATIC bool (closure; trace-structure choice)
            [mass-dep scatter 2026-08-29, GATED default OFF]. When True, the
            LAYER-0 scatter convolution is evaluated as an explicit quadrature
            in the layer's INPUT coordinate (the native log-M grid), with a
            PER-MASS-POINT kernel width sigma_j = sigma_x_l0[j]:
                dn/dy(y_i) = int dx0 dn/dx0(x0) N(y_i - x1(x0); sigma(x0))
            i.e. the intrinsic scatter may be ANY function of mass (and, via
            the per-z evaluation of sigma_x_l0, redshift). The Jacobian is
            absorbed by integrating in x0; the layer-0 anti-aliased cutoff
            weight is applied pointwise on the integrand; the output lands on
            the same padded uniform grid the FFT path would use (pad from
            max(sigma)). False (default) = the FFT path, byte-identical to the
            pre-2026-08-29 code. VALIDITY: sigma must be genuine scatter
            resolved by the grid (floored at sigma_scatter_min as a guard).
            Uses direct_chunk for the lax.scan chunking.
        xdep_fast: STATIC bool (closure). Only with xdep_scatter_layer0. The
            same layer-0 integral evaluated at reduced cost; the kernel then
            returns (abundance, err), err a scalar error estimate that the
            caller compares with a tolerance to decide which setting to use
            (see xdep_estimate_only). Two reductions:
            (1) sources: consecutive mass points are merged in groups of
                xdep_src_bin. A group is represented by the Gaussian with its
                total weight M, weighted mean position X and total variance V
                (weighted mean of sigma_j^2 plus the spread of the positions),
                times a polynomial: the exact expansion
                    sum_j m_j N(y - x_j; v_j) = sum_n C_n d^n/dy^n N(y - X; V)
                (shift = -d/dy, variance = half the second derivative), of
                which the orders n = 3 ... 8 are kept (C_1 = C_2 = 0 by the
                choice of X and V). With the group width and the variation of
                sigma across the group both of first order in the group size,
                order n is of order ceil(n / 2) in the group size.
            (2) outputs: with xdep_out_stride > 1 the sum is evaluated on
                every xdep_out_stride-th point of the output grid (plus 4
                coarse points on each side) and the other points are obtained
                by 8-point Lagrange interpolation between the coarse values
                (local; error about 0.11 (h_coarse / sigma)^8 for a Gaussian
                of width sigma). xdep_out_stride = 1: every point, no
                interpolation.
            err = weight-averaged size of the last orders kept (7 and 8),
            relative to the group's peak, plus (stride > 1) the
            weight-averaged interpolation term.
        xdep_src_bin, xdep_out_stride: STATIC ints, must divide n_points.
        xdep_chunk: STATIC int, number of output points per step of the
            lax.scan that evaluates the sum (the output count is padded up to
            a multiple of it; the extra points are discarded).
        xdep_estimate_only: STATIC bool. With xdep_fast: the kernel returns
            err alone, without evaluating the integral (the group sums only),
            so that the caller can choose among several (xdep_src_bin,
            xdep_out_stride) settings before computing anything.

    Returns:
        abundance_one_z(hmf_row, ln_M, obs_select_vec,
                        all_layer_args, all_deriv_args,
                        all_scatters, all_cutoff_vals, all_apply_cutoffs,
                        sigma_scatter_min, skyfrac, pad_abundance, sigma_x_l0)
        where:
            all_layer_args: tuple of N tuples (layer k args = prefactors + sr_params)
            all_deriv_args: tuple of N tuples
            all_scatters: tuple of N scalars (per (patch, z) after the two
                enclosing vmaps; [z-dep selection scatter 2026-08-18])
            all_cutoff_vals: tuple of N scalars
            all_apply_cutoffs: tuple of N booleans
            sigma_x_l0: (n_x,) per-mass-point layer-0 sigma (per (patch, z)
                after the two enclosing vmaps); a length-1 dummy when
                xdep_scatter_layer0 is False (ignored at trace time).
    """
    if direct_final_conv or xdep_scatter_layer0:
        assert n_points % direct_chunk == 0, (
            f"direct_chunk={direct_chunk} must divide n_points={n_points}")
    if xdep_fast:
        assert xdep_scatter_layer0, "xdep_fast requires xdep_scatter_layer0"
        assert n_points % xdep_src_bin == 0 and n_points % xdep_out_stride == 0, (
            f"xdep_src_bin={xdep_src_bin} and xdep_out_stride={xdep_out_stride} must divide n_points={n_points}")
        _n_src_b = n_points // xdep_src_bin
        _n_c = n_points // xdep_out_stride + 8
        _c_chunk = int(xdep_chunk)
        _n_c_pad = -(-_n_c // _c_chunk) * _c_chunk     # padded up to a multiple of the scan step
        # 8-point Lagrange weights at the offsets r / stride, r = 0 ... stride - 1, for nodes
        # at -3 ... 4 coarse cells from the coarse point just below
        _t = np.arange(xdep_out_stride, dtype=np.float64) / xdep_out_stride
        _nod = np.arange(-3, 5, dtype=np.float64)
        _lag_w = jnp.asarray(np.stack([
            np.prod([(_t - _nod[jj]) / (_nod[kk] - _nod[jj]) for jj in range(8) if jj != kk], axis=0)
            for kk in range(8)], axis=1))                                   # (stride, 8)

    def abundance_one_z(hmf_row, ln_M, obs_select_vec,
                        all_layer_args, all_deriv_args,
                        all_scatters, all_cutoff_vals, all_apply_cutoffs,
                        sigma_scatter_min, skyfrac, pad_abundance, sigma_x_l0):
        x0 = ln_M
        dn_dx0 = hmf_row
        xdep_err = jnp.zeros((), dtype=jnp.float64)

        for k in range(n_layers):
            layer_fn = layer_fns[k]
            layer_deriv_fn = layer_deriv_fns[k]
            returns_aux = layer_returns_aux_list[k]
            deriv_uses_aux = layer_deriv_uses_aux_list[k]

            layer_args = all_layer_args[k]
            deriv_args = all_deriv_args[k]
            scatter_k = all_scatters[k]
            cutoff_k = all_cutoff_vals[k]
            apply_cut_k = all_apply_cutoffs[k]

            # Forward through layer k
            if returns_aux:
                x1, aux = layer_fn(x0, *layer_args)
            else:
                x1 = layer_fn(x0, *layer_args)
                aux = x0

            # [direct-conv 2026-08-27, GATED] final layer as explicit quadrature
            # in the INPUT coordinate (see the factory docstring). The Jacobian
            # is absorbed by integrating in x0 (no derivative division, so the
            # deriv machinery below is skipped at trace time), the cutoff mask
            # is applied on x1(x0), and the trapezoid-weighted contraction with
            # the Gaussian kernel runs in lax.scan chunks over obs_select_vec
            # so the batched kernel matrix never exceeds (chunk x n_points) per
            # (z, patch) slice. The result lands exactly ON obs_select_vec, so
            # the standard final interpolation below reduces to the identity.
            if direct_final_conv and k == n_layers - 1:
                integrand = jnp.where(apply_cut_k & (x1 < cutoff_k), 0., dn_dx0)
                h0 = x0[1] - x0[0]
                w = jnp.full(x0.shape, h0, dtype=jnp.float64)
                w = w.at[0].set(0.5 * h0).at[-1].set(0.5 * h0)
                v = integrand * w
                sig = jnp.maximum(scatter_k, sigma_scatter_min)
                inv2s2 = 0.5 / sig**2
                norm = 1. / (jnp.sqrt(2. * jnp.pi) * sig)

                def _chunk(carry, q_chunk):
                    K = jnp.exp(-inv2s2 * (q_chunk[:, None] - x1[None, :])**2)
                    return carry, norm * (K @ v)

                _, out = jax.lax.scan(
                    _chunk, 0., obs_select_vec.reshape(-1, direct_chunk))
                x0 = obs_select_vec
                dn_dx0 = out.reshape(-1)
                continue

            # [mass-dep scatter 2026-08-29, GATED] layer 0 as explicit
            # quadrature in the INPUT (log-M) coordinate with a PER-MASS-POINT
            # kernel width sigma_x_l0 (any sigma(M, z); see factory docstring).
            # Integrates in x0 (Jacobian absorbed — the deriv machinery below
            # is skipped at trace time); the layer-0 anti-aliased cutoff weight
            # is applied pointwise on the integrand; the output lands on the
            # same padded uniform grid the FFT path would build, so all later
            # layers proceed unchanged.
            if xdep_scatter_layer0 and k == 0:
                _d0 = jnp.maximum(jnp.abs(jnp.gradient(x1)), 1e-30)
                _w0 = jnp.clip((x1 - cutoff_k) / _d0 + 0.5, 0., 1.)
                integrand = jnp.where(apply_cut_k, dn_dx0 * _w0, dn_dx0)
                h0 = x0[1] - x0[0]
                w = jnp.full(x0.shape, h0, dtype=jnp.float64)
                w = w.at[0].set(0.5 * h0).at[-1].set(0.5 * h0)
                sig = jnp.maximum(sigma_x_l0, sigma_scatter_min)
                # per-SOURCE normalisation: each mass point spreads its number
                # density with its own sigma_j (int N dy = 1 per source)
                v = integrand * w / (jnp.sqrt(2. * jnp.pi) * sig)
                inv2s2 = 0.5 / sig**2
                pad = jnp.where(pad_abundance & (jnp.max(sig) > sigma_scatter_min),
                                8. * jnp.max(sig), 0.)
                y_min = jnp.min(x1) - pad
                y_max = jnp.max(x1) + pad
                y_grid = jnp.linspace(y_min, y_max, n_points)

                if xdep_fast:
                    # (1) groups of consecutive sources -> one Gaussian each
                    # (same weight, mean and variance as the group)
                    mb = (integrand * w).reshape(_n_src_b, xdep_src_bin)
                    xb = x1.reshape(_n_src_b, xdep_src_bin)
                    vb = (sig**2).reshape(_n_src_b, xdep_src_bin)
                    M_b = jnp.sum(mb, axis=1)
                    has = M_b > 0.
                    M_safe = jnp.where(has, M_b, 1.)
                    X_b = jnp.where(has, jnp.sum(mb * xb, axis=1) / M_safe, jnp.mean(xb, axis=1))
                    d_b = xb - X_b[:, None]
                    V_b = jnp.where(has, jnp.sum(mb * (vb + d_b**2), axis=1) / M_safe, jnp.mean(vb, axis=1))
                    S_b = jnp.sqrt(V_b)
                    # exact expansion of the group about its merged Gaussian:
                    #   sum_j m_j N(y - x_j; v_j) = sum_n C_n d^n/dy^n N(y - X; V),
                    #   C_n = sum_j m_j sum_{p + 2q = n} (-d_j)^p / p! (e_j / 2)^q / q!,
                    # d_j = x_j - X, e_j = v_j - V (shift: -d/dy; variance: the heat
                    # equation dN/dv = N'' / 2). C_0 = M, C_1 = C_2 = 0 by the choice
                    # of X and V; orders 3 to 8 kept, in Hermite form:
                    #   N(u) / S * [M + sum_n t_n He_n(u)], t_n = (-1)^n C_n / S^n.
                    e_b = jnp.where(has[:, None], vb - V_b[:, None], 0.)
                    dd = jnp.where(has[:, None], d_b, 0.)
                    t3 = -jnp.sum(mb * (-dd**3 / 6. - dd * e_b / 2.), axis=1) / S_b**3
                    t4 = jnp.sum(mb * (dd**4 / 24. + dd**2 * e_b / 4. + e_b**2 / 8.), axis=1) / S_b**4
                    t5 = -jnp.sum(mb * (-dd**5 / 120. - dd**3 * e_b / 12. - dd * e_b**2 / 8.), axis=1) / S_b**5
                    t6 = jnp.sum(mb * (dd**6 / 720. + dd**4 * e_b / 48. + dd**2 * e_b**2 / 16. + e_b**3 / 48.), axis=1) / S_b**6
                    t7 = -jnp.sum(mb * (-dd**7 / 5040. - dd**5 * e_b / 240. - dd**3 * e_b**2 / 48. - dd * e_b**3 / 48.), axis=1) / S_b**7
                    t8 = jnp.sum(mb * (dd**8 / 40320. + dd**6 * e_b / 1440. + dd**4 * e_b**2 / 192.
                                       + dd**2 * e_b**3 / 96. + e_b**4 / 384.), axis=1) / S_b**8
                    # monomial coefficients in u of M + t3 He3 + ... + t8 He8,
                    # times 1 / (sqrt(2 pi) S)
                    _nrm = 1. / (jnp.sqrt(2. * jnp.pi) * S_b)
                    a0 = (M_b + 3. * t4 - 15. * t6 + 105. * t8) * _nrm
                    a1 = (-3. * t3 + 15. * t5 - 105. * t7) * _nrm
                    a2 = (-6. * t4 + 45. * t6 - 420. * t8) * _nrm
                    a3 = (t3 - 10. * t5 + 105. * t7) * _nrm
                    a4 = (t4 - 15. * t6 + 210. * t8) * _nrm
                    a5 = (t5 - 21. * t7) * _nrm
                    a6 = (t6 - 28. * t8) * _nrm
                    a7 = t7 * _nrm
                    a8 = t8 * _nrm
                    inv_s_b = 1. / S_b
                    # (2) coarse output grid: every xdep_out_stride-th point of
                    # y_grid, 4 more on each side (the stencil of the 8-point
                    # interpolation)
                    dy = (y_max - y_min) / (n_points - 1)
                    h_c = xdep_out_stride * dy
                    y_c = y_min + (jnp.arange(_n_c_pad, dtype=jnp.float64) - 4.) * h_c

                    # error estimate (see the factory docstring)
                    M_tot = jnp.maximum(jnp.sum(M_b), 1e-300)
                    e_trunc = jnp.sum(35.6 * jnp.abs(t7) + 105. * jnp.abs(t8)) / M_tot
                    e_interp = (0.112 * jnp.sum(M_b * (h_c * inv_s_b)**8) / M_tot) if xdep_out_stride > 1 else 0.
                    xdep_err = e_trunc + e_interp
                    if xdep_estimate_only:
                        return xdep_err

                    def _chunk_c(carry, y_chunk):
                        u = (y_chunk[:, None] - X_b[None, :]) * inv_s_b[None, :]
                        pol = a0 + u * (a1 + u * (a2 + u * (a3 + u * (a4 + u * (a5 + u * (a6 + u * (a7 + u * a8)))))))
                        return carry, jnp.sum(jnp.exp(-0.5 * u * u) * pol, axis=1)

                    _, out_c = jax.lax.scan(_chunk_c, 0., y_c.reshape(-1, _c_chunk))
                    out_c = out_c.reshape(-1)
                    # 8-point Lagrange interpolation to the points of y_grid:
                    # fine point m * stride + r sits r / stride of a coarse
                    # cell above coarse point m + 4; nodes m + 1 ... m + 8
                    _n_m = n_points // xdep_out_stride
                    nodes = jnp.stack([out_c[1 + kk:1 + kk + _n_m] for kk in range(8)], axis=1)   # (n_m, 8)
                    out = jnp.maximum((nodes @ _lag_w.T).reshape(-1), 0.)
                    x0 = y_grid
                    dn_dx0 = out
                    continue

                def _chunk_l0(carry, y_chunk):
                    K = jnp.exp(-inv2s2[None, :] * (y_chunk[:, None] - x1[None, :])**2)
                    return carry, K @ v

                _, out = jax.lax.scan(
                    _chunk_l0, 0., y_grid.reshape(-1, direct_chunk))
                x0 = y_grid
                dn_dx0 = out.reshape(-1)
                continue

            # Derivative
            if layer_deriv_fn is not None:
                if deriv_uses_aux:
                    dx1_dx0 = layer_deriv_fn(aux, *deriv_args)
                else:
                    dx1_dx0 = layer_deriv_fn(x0, *deriv_args)
            else:
                dx1_dx0 = jnp.gradient(x1, x0)

            safe_d = jnp.where(dx1_dx0 == 0, 1.0, dx1_dx0)
            dn_dx1 = jnp.where((dx1_dx0 == 0) | jnp.isnan(dx1_dx0), 0.0, dn_dx0 / safe_d)

            # Apply cutoff before interpolation.
            # [anti-aliased 2026-08-28] LAYER 0 ONLY (the pre-scatter
            # q_mean_cutoff, a hard step in mass): fractional-cell edge weight —
            # second-order accurate and continuous in a SAMPLED cutoff (no
            # grid-phase sawtooth). apply_cut_k False (or cutoff -inf) -> the
            # weight is exactly 1 -> unchanged. Layers >= 1 keep the exact
            # legacy binary mask (certified behaviour, byte-identical).
            if k == 0:
                _d0 = jnp.maximum(jnp.abs(jnp.gradient(x1)), 1e-30)
                _w0 = jnp.clip((x1 - cutoff_k) / _d0 + 0.5, 0., 1.)
                dn_dx1 = jnp.where(apply_cut_k, dn_dx1 * _w0, dn_dx1)
            else:
                dn_dx1 = jnp.where(apply_cut_k & (x1 < cutoff_k), 0., dn_dx1)

            # Pad + interpolate to fixed-size grid
            pad = jnp.where(pad_abundance & (scatter_k > sigma_scatter_min),
                            8. * scatter_k, 0.)
            x_min = jnp.min(x1) - pad
            x_max = jnp.max(x1) + pad
            x1_interp = jnp.linspace(x_min, x_max, n_points)
            # == jnp.interp on the default path; searchsorted-free
            # (histogram+cumsum, uniform target) on the tpu_direct path.
            dn_dx1 = interp_to_uniform_grid(
                x1_interp, x_min, (x_max - x_min) / (n_points - 1),
                x1, dn_dx1)

            # Convolve with scatter
            dn_dx1 = convolve_1d(x1_interp, dn_dx1, sigma=scatter_k,
                                  sigma_min=sigma_scatter_min)

            x0 = x1_interp
            dn_dx0 = dn_dx1

        # Final: interpolate to obs_select_vec (x0 is uniform here — the layer
        # loop's linspace grid, or the log-M grid when n_layers == 0)
        abundance = interp_from_uniform_grid(obs_select_vec, x0, dn_dx0, left=0.) * 4. * jnp.pi * skyfrac
        if xdep_fast:
            return abundance, xdep_err
        return abundance

    return abundance_one_z


class cluster_number_counts:

    def __init__(self,cnc_params=None):

        self.cnc_params = dict(cnc_params_default) if cnc_params is None else dict(cnc_params)
        self.cosmo_params = dict(cosmo_params_default)
        self.scal_rel_params = dict(scaling_relation_params_default)

        self.abundance_matrix = None
        self.n_obs_matrix = None
        self.hmf_matrix = None
        self.n_tot = None
        self.n_binned = None
        self.abundance_tensor = None
        self.n_obs_false = 0.

        self.hmf_extra_params = {}

        self.cnc_params["M_min_cutoff"] = None

        if self.cnc_params["M_min_extended"] is not None:

                self.cnc_params["M_min_cutoff"] = self.cnc_params["M_min"]
                self.cnc_params["M_min"] =  self.cnc_params["M_min_extended"]

    #Loads data (catalogue and scaling relation data)

    def initialise(self):

        #Verbosity

        set_verbosity(self.cnc_params["cosmocnc_verbose"])
        self.logger = logging.getLogger(__name__)

        # Optional modes of a multiplicative perturbation of the mass function (off unless a file is given).
        # Gated: only for the internal Tinker08 calculation, whose sigma(M, z) the modes are defined against.
        self._hmf_modes = None
        self._hmf_mode_names = ()
        _modes_path = self.cnc_params.get("hmf_calibration_modes_file", None)
        if _modes_path is not None:
            if self.cnc_params["hmf_calc"] != "cnc" or self.cnc_params["hmf_type"] != "Tinker08":
                raise ValueError("hmf_calibration_modes_file is only supported with hmf_calc = 'cnc' and hmf_type = 'Tinker08' "
                                 f"(got hmf_calc = {self.cnc_params['hmf_calc']!r}, hmf_type = {self.cnc_params['hmf_type']!r})")
            _x, _z, _m = load_hmf_calibration_modes(_modes_path)
            self._hmf_modes = (jnp.asarray(_x), jnp.asarray(_z), jnp.asarray(_m))
            self._hmf_mode_names = tuple(f"{HMF_MODE_AMP_PREFIX}{k + 1}" for k in range(_m.shape[2]))
            self.logger.info(f"mass-function modes: {_m.shape[2]} modes from {_modes_path} on x = log10(1/sigma) "
                             f"[{_x[0]:.3f}, {_x[-1]:.3f}], z [{_z[0]:.3f}, {_z[-1]:.3f}]; amplitudes {self._hmf_mode_names[0]} ...")

        # Resolve the FFT path once. "exact" (default) keeps the GPU/CPU f64 FFT
        # + mcfit FFTLog unchanged. "tpu" selects the TPU-compatible path
        # (complex64 convolutions + FFT-free direct-quadrature sigma(R)), since
        # TPU XLA cannot lower the f64->complex128 FFT. "tpu_direct" = "tpu"
        # plus searchsorted-free interps in the abundance kernel (the actual
        # TPU bottleneck per the Stage-1 micro-bench — the FFT itself is fast;
        # convolutions stay on the c64-FFT path). "auto" picks by backend.
        # [TPU-compat task 3 / Stage 1.5, 2026-07-10]
        _fft_mode = self.cnc_params.get("fft_mode", "exact")
        if _fft_mode == "auto":
            _fft_mode = "tpu" if jax.default_backend() == "tpu" else "exact"
        self.cnc_params["fft_mode"] = _fft_mode
        set_fft_c64(_fft_mode in ("tpu", "tpu_direct"))
        set_tpu_interp(_fft_mode == "tpu_direct")

        # Load the survey data

        path_to_survey = self.cnc_params["survey_sr"]
        spec = importlib.util.spec_from_file_location("scaling_relations_module",path_to_survey)
        self.survey_module = importlib.util.module_from_spec(spec)

        try:

            spec.loader.exec_module(self.survey_module)

        except Exception as e:

            print(f"Error loading survey module: {e}")
            print("Path to survey: ", path_to_survey)
            print("check file exists if you need that.")

        self.scaling_relations_survey = self.survey_module.scaling_relations
        self.scatter_survey = self.survey_module.scatter

        #Set cosmology

        self.cosmology = cosmology_model(cosmo_params=self.cosmo_params,
                                         cosmology_tool = self.cnc_params["cosmology_tool"],
                                         amplitude_parameter=self.cnc_params["cosmo_amplitude_parameter"],
                                         cnc_params = self.cnc_params,
                                         logger = self.logger
                                         )

        if self.cnc_params["load_catalogue"] == True:

            self.logger.debug("Loading catalogue")
            self.logger.debug(self.cnc_params["cluster_catalogue"])

            self.catalogue = cluster_catalogue(catalogue_name=self.cnc_params["cluster_catalogue"],
                                               precompute_cnc_quantities=self.cnc_params["precompute_cnc_quantities_catalogue"],
                                               bins_obs_select_edges=self.cnc_params["bins_edges_obs_select"],
                                               bins_z_edges=self.cnc_params["bins_edges_z"],
                                               observables=self.cnc_params["observables"],
                                               obs_select=self.cnc_params["obs_select"],
                                               cnc_params = self.cnc_params,
                                               scal_rel_params=self.scal_rel_params)

        elif self.cnc_params["load_catalogue"] == False:

            self.catalogue = None

        self.scaling_relations = {}

        for observable_set in self.cnc_params["observables"]:

            for observable in observable_set:

                self.scaling_relations[observable] = self.scaling_relations_survey(observable=observable,cnc_params=self.cnc_params,catalogue=self.catalogue)
                self.scaling_relations[observable].initialise_scaling_relation(cosmology=self.cosmology)

        if self.cnc_params["stacked_likelihood"] == True:

            self.stacked_data_labels = self.cnc_params["stacked_data"]

            for key in self.stacked_data_labels:

                observable = self.catalogue.stacked_data[key]["observable"]

                if observable not in self.cnc_params["observables"]:

                    self.scaling_relations[observable] = self.scaling_relations_survey(observable=observable,cnc_params=self.cnc_params,catalogue=self.catalogue)
                    self.scaling_relations[observable].initialise_scaling_relation(cosmology=self.cosmology)

        self.scatter = self.scatter_survey(params=self.scal_rel_params,catalogue=self.catalogue)
        self.scatter_ref = self.scatter_survey(params=self.scal_rel_params,catalogue=self.catalogue)

        if self.cnc_params["hmf_calc"] == "MiraTitan":

            import MiraTitanHMFemulator

            self.MT_emulator = MiraTitanHMFemulator.Emulator()
            self.hmf_extra_params["emulator"] = self.MT_emulator

        # Build generic JIT functions from scaling relation interface
        self._build_jit_functions()

    def _build_jit_functions(self):
        """Build all generic JIT functions at init time.

        Uses the scaling_relations factory interface to capture pure JAX functions
        in closures. Called once at init — the resulting JIT functions are reused
        across all MCMC iterations with SR params as explicit args.
        """
        obs_select_name = self.cnc_params["obs_select"]
        sr_sel = self.scaling_relations[obs_select_name]
        use_analytical = (self.cnc_params.get("scalrel_type_deriv", "analytical") == "analytical")
        self._use_analytical_deriv = use_analytical

        # [mass-dep scatter 2026-08-29; generalised 2026-09-08] GATE resolution
        # + fail-fast guards. When ON, the LAYER-0 intrinsic scatter of ANY
        # 2-layer observable that sits alone in its correlation set may be any
        # function sigma(M, z), supplied by the survey scatter class via
        # get_std_x for the (obs, obs, 0) pairs it declares in x_dep_scatter.
        # Supported paths: the 1D backward conv of each declaring set, and the
        # abundance layer 0 when the SELECTION observable declares. Everything
        # else is guarded off loudly.
        self._xdep_scatter_on = bool(self.cnc_params.get("mass_dep_scatter", False))
        self._xdep_abundance = False       # selection observable's layer 0 declared x-dependent
        if self._xdep_scatter_on:
            if not hasattr(self.scatter, "get_std_x") or not hasattr(self.scatter, "x_dep_scatter"):
                raise NotImplementedError(
                    "mass_dep_scatter=True but the survey scatter class has no "
                    "x_dep_scatter(observable1, observable2, layer) / "
                    "get_std_x(observable1, observable2, layer, lnM, other_params)")
            _n_declared = 0
            for _oset in self.cnc_params["observables"]:
                for _o in _oset:
                    _sr_o = self.scaling_relations[_o]
                    if _sr_o.get_n_layers() < 2 or not self.scatter.x_dep_scatter(_o, _o, 0):
                        continue
                    _n_declared += 1
                    if len(_oset) > 2:
                        raise NotImplementedError(
                            f"mass_dep_scatter=True: observable {_o} declares x-dependent "
                            "layer-0 scatter in a correlation set of more than two observables "
                            f"(supported: alone, or in a 2-observable set); got set {_oset}")
                    if len(_oset) == 2 and any(self.scaling_relations[_p].get_n_layers() != 2 for _p in _oset):
                        raise NotImplementedError(
                            "mass_dep_scatter=True: a 2-observable correlation set with x-dependent "
                            f"layer-0 scatter needs two 2-layer observables; got set {_oset}")
                    if _sr_o.get_n_layers() != 2:
                        raise NotImplementedError(
                            "mass_dep_scatter supports only 2-layer observables "
                            f"(got {_sr_o.get_n_layers()} for {_o})")
                    if self.cnc_params.get("stacked_likelihood", False):
                        for _key in self.cnc_params.get("stacked_data", []):
                            _nls = (int(_sr_o.get_n_layers_stacked())
                                    if hasattr(_sr_o, "get_n_layers_stacked") else 1)
                            if (self.catalogue.stacked_data[_key]["observable"] == _o
                                    and _nls != 2):
                                # the stacked path applies the layer-0 scatter to the
                                # mass pdf only when n_layers_stacked == 2
                                raise NotImplementedError(
                                    "mass_dep_scatter=True: the stacked-likelihood path "
                                    "supports x-dependent scatter only for observables with "
                                    f"n_layers_stacked == 2 (got {_nls} for {_o})")
            if _n_declared == 0:
                raise NotImplementedError(
                    "mass_dep_scatter=True but the survey scatter class declares "
                    "x-dependent layer-0 scatter for no 2-layer observable")
            self._xdep_abundance = bool(self.scatter.x_dep_scatter(obs_select_name, obs_select_name, 0))

        # [mass-estimation pass] settings of the internal instance built by get_masses
        # (flag "_mass_estimation_instance"); on an ordinary instance nothing is excluded
        # and the selection observable keeps its ordinary factor.
        self._me_instance = bool(self.cnc_params.get("_mass_estimation_instance", False))
        self._me_excluded = set()
        self._me_selection_probability = False
        if self._me_instance:
            _me_sets = self._mass_estimation_sets()
            _me_obs = set(o for _s in _me_sets for o in _s)
            for _oset in self.cnc_params["observables"]:
                for _o in _oset:
                    if _o not in _me_obs:
                        self._me_excluded.add(_o)
            if obs_select_name in self._me_excluded:
                # stays in the product, as the detection probability
                self._me_excluded.discard(obs_select_name)
                self._me_selection_probability = True
                if sr_sel.get_n_layers() != 2:
                    raise NotImplementedError(
                        "observables_mass_estimation without the selection observable needs a "
                        "2-layer selection observable")

        # ── 1. Backward conv functions per correlation set ──
        # _bc_set_fns: list of (bc_fn, obs_names_in_set) per correlation set
        # _bc_obs_list: flat list of all backward-conv observable names (for data gathering)
        self._bc_obs_list = []     # flat list of all bc observable names
        self._bc_set_fns = []      # list of (bc_fn, obs_names) per correlation set
        self._bc_set_obs = []      # list of obs_name lists per correlation set
        self._bc_set_xdep = []     # per correlation set: x-dependent layer-0 scatter kernel? [2026-09-08]
        self._bc_set_xdep2 = []    # per correlation set: (a declares, b declares) for a 2-observable x-dependent set, else None
        self._all_sets_are_1d = True  # fast-path flag
        self._1layer_obs_list = []   # 1-layer observables (direct PDF, no backward conv)

        for observable_set in self.cnc_params["observables"]:
            # Filter to observables with >= 2 layers (backward conv applicable)
            bc_obs_in_set = []
            for obs_name in observable_set:
                sr = self.scaling_relations[obs_name]
                if sr.get_n_layers() >= 2:
                    bc_obs_in_set.append(obs_name)
                    if obs_name not in self._bc_obs_list:
                        self._bc_obs_list.append(obs_name)
                elif sr.get_n_layers() == 1:
                    if obs_name not in self._1layer_obs_list:
                        self._1layer_obs_list.append(obs_name)

            if len(bc_obs_in_set) == 0 and len(self._1layer_obs_list) == 0:
                continue
            if len(bc_obs_in_set) == 0:
                continue

            n_obs_set = len(bc_obs_in_set)
            if n_obs_set > 1:
                self._all_sets_are_1d = False

            # Build layer functions for this set
            layer0_fns = []
            layer1_fns = []
            layer0_returns_aux_list = []
            for obs_name in bc_obs_in_set:
                sr = self.scaling_relations[obs_name]
                layer0_fns.append(sr.get_layer_fn(0))
                layer1_fns.append(sr.get_layer_fn(1))
                layer0_returns_aux_list.append(sr.get_layer_returns_aux(0))

            # Build N-D backward conv for this correlation set
            nd_circular = self.cnc_params.get("nd_convolution_mode", "linear") == "circular"
            # [mass-dep scatter 2026-08-29; generalised 2026-09-08] any 1-obs set
            # whose observable declares x-dependent layer-0 scatter gets the
            # row-quadrature kernel (guards above); every other set keeps the FFT
            _xdep_set = bool(self._xdep_scatter_on and n_obs_set == 1
                             and self.scatter.x_dep_scatter(bc_obs_in_set[0], bc_obs_in_set[0], 0))
            # [mass-estimation pass] the selection observable's factor becomes the
            # detection probability when the observable is left out of
            # observables_mass_estimation (only on the internal instance of get_masses)
            _selprob_set = bool(self._me_selection_probability and obs_select_name in bc_obs_in_set)
            if _selprob_set and n_obs_set != 1:
                raise NotImplementedError(
                    "observables_mass_estimation without the selection observable is supported "
                    "only when the selection observable is alone in its correlation set; got "
                    f"{observable_set}")
            bc_set_fn = build_backward_conv_nd(
                layer0_fns, layer1_fns, layer0_returns_aux_list, n_obs_set,
                nd_circular=nd_circular,
                xdep_scatter_layer0=_xdep_set,
                selection_probability=_selprob_set,
                obs_range=(self.cnc_params["obs_select_min"], self.cnc_params["obs_select_max"]))
            self._bc_set_fns.append(bc_set_fn)
            self._bc_set_obs.append(bc_obs_in_set)
            self._bc_set_xdep.append(_xdep_set)
            # 2-observable set with x-dependent layer-0 scatter of one or both observables:
            # which of the two declare it (None for every other set)
            _decl2 = ([bool(self.scatter.x_dep_scatter(_o, _o, 0)) for _o in bc_obs_in_set]
                      if (self._xdep_scatter_on and n_obs_set == 2) else [False, False])
            self._bc_set_xdep2.append(tuple(_decl2) if any(_decl2) else None)


        # ── 2. Mass range function for selection observable ──
        layer0_fn_sel = sr_sel.get_layer_fn(0)
        layer1_fn_sel = sr_sel.get_layer_fn(1)
        layer0_deriv_sel = sr_sel.get_layer_deriv_fn(0)
        layer1_deriv_sel = sr_sel.get_layer_deriv_fn(1)
        layer0_returns_aux_sel = sr_sel.get_layer_returns_aux(0)
        layer0_deriv_uses_aux_sel = sr_sel.get_layer_deriv_uses_aux(0)
        self._mass_range_fn = build_mass_range_fn(
            layer0_fn_sel, layer0_deriv_sel, layer1_fn_sel, layer1_deriv_sel,
            layer0_returns_aux=layer0_returns_aux_sel,
            layer0_deriv_uses_aux=layer0_deriv_uses_aux_sel)

        # ── 3. Vmapped prefactor functions for abundance computation ──
        self._pref_vmaps = {}
        for obs_name in self._bc_obs_list:
            sr = self.scaling_relations[obs_name]
            pref_fn = sr.get_prefactor_fn()
            vmap_axes = sr.get_prefactor_vmap_axes()
            self._pref_vmaps[obs_name] = jax.vmap(pref_fn, in_axes=vmap_axes)
        if obs_select_name not in self._pref_vmaps:
            pref_fn_sel = sr_sel.get_prefactor_fn()
            vmap_axes_sel = sr_sel.get_prefactor_vmap_axes()
            self._pref_vmaps[obs_select_name] = jax.vmap(pref_fn_sel, in_axes=vmap_axes_sel)

        # ── 4. All-in-one backward conv JIT: correlation sets + combine + integrate ──
        # Builds a single JIT function that processes all correlation sets per cluster,
        # computes prefactors, calls N-D backward conv per set, multiplies cpdf products
        # across sets, multiplies by HMF × 4π × skyfrac, and integrates.
        n_points_dl = int(self.cnc_params["n_points_data_lik"])
        self._n_pref_sr = {}
        for obs_name in self._bc_obs_list:
            sr = self.scaling_relations[obs_name]
            self._n_pref_sr[obs_name] = sr.get_n_prefactor_sr_params()

        # Build per-set metadata for the all-in-one JIT
        # Each set needs: bc_set_fn, list of pref_fns, list of n_psr, n_obs_in_set
        set_bc_fns = []          # N-D backward conv function per set
        set_pref_fns = []        # list of lists of pref_fn_unified per set
        set_n_psr = []           # list of lists of n_psr per set
        set_sizes = []           # n_obs per set
        set_obs_indices = []     # indices into flat _bc_obs_list per set

        for s_idx, (bc_set_fn, obs_names) in enumerate(
                zip(self._bc_set_fns, self._bc_set_obs)):
            set_bc_fns.append(bc_set_fn)
            pref_fns_set = []
            n_psr_set = []
            obs_idx_set = []
            for obs_name in obs_names:
                sr = self.scaling_relations[obs_name]
                pref_fns_set.append(sr.get_prefactor_fn_unified())
                n_psr_set.append(sr.get_n_prefactor_sr_params())
                obs_idx_set.append(self._bc_obs_list.index(obs_name))
            set_pref_fns.append(pref_fns_set)
            set_n_psr.append(n_psr_set)
            set_sizes.append(len(obs_names))
            set_obs_indices.append(obs_idx_set)

        # Also keep flat lists for the vmap interface (data is still stacked flat)
        flat_pref_fn_list = []
        flat_n_psr_list = []
        for obs_name in self._bc_obs_list:
            sr = self.scaling_relations[obs_name]
            flat_pref_fn_list.append(sr.get_prefactor_fn_unified())
            flat_n_psr_list.append(sr.get_n_prefactor_sr_params())

        # ── 4b. Split-JIT: build separate 2D core JITs for 2D+ correlation sets ──
        # This prevents XLA from over-fusing the 2D FFT conv with surrounding ops
        # (which causes shared memory overflow on Blackwell GPUs).
        padding_frac = self.cnc_params.get("padding_fraction", 0.)
        n_drop_int = int(padding_frac * n_points_dl) if padding_frac > 1e-5 else 0
        n_obs_bc = len(self._bc_obs_list)
        n_sets = len(set_bc_fns)

        # Determine which sets are N-D (2+) and build separate JITs for them.
        # Two-stage split: forward pass JIT (stage A) + conv core JIT (stage B).
        # Prevents XLA from fusing forward pass with 2D FFT conv, which causes
        # shared memory overflow (128×128×8 = 128KB > 101KB on Blackwell GPUs).
        s_is_nd = []
        self._2d_forward_jits = {}  # s_idx → jit(vmap(forward_pass))
        self._2d_conv_jits = {}    # s_idx → jit(vmap(conv_core))
        self._2d_core_obs_indices = {}  # s_idx → indices into _bc_obs_list

        for s_idx, obs_names in enumerate(self._bc_set_obs):
            if len(obs_names) >= 2:
                s_is_nd.append(True)
                l0_fns = [self.scaling_relations[o].get_layer_fn(0) for o in obs_names]
                l1_fns = [self.scaling_relations[o].get_layer_fn(1) for o in obs_names]
                l0_aux = [self.scaling_relations[o].get_layer_returns_aux(0) for o in obs_names]
                p_fns = [self.scaling_relations[o].get_prefactor_fn_unified() for o in obs_names]
                p_nsr = [self.scaling_relations[o].get_n_prefactor_sr_params() for o in obs_names]
                _pc_l0_counts = [len(self.scaling_relations[o].get_layer_sr_params_per_cluster(0, self.scal_rel_params))
                                 if hasattr(self.scaling_relations[o], 'get_layer_sr_params_per_cluster') else 0
                                 for o in obs_names]
                _pc_l1_counts = [len(self.scaling_relations[o].get_layer_sr_params_per_cluster(1, self.scal_rel_params))
                                 if hasattr(self.scaling_relations[o], 'get_layer_sr_params_per_cluster') else 0
                                 for o in obs_names]
                self._2d_forward_jits[s_idx] = build_2d_forward_fn(
                    l0_fns, l1_fns, l0_aux, p_fns, p_nsr, n_points_dl,
                    _pc_l0_counts, _pc_l1_counts)
                nd_circ = self.cnc_params.get("nd_convolution_mode", "linear") == "circular"
                self._2d_conv_jits[s_idx] = build_2d_conv_fn(n_points_dl, nd_circular=nd_circ)
                self._2d_core_obs_indices[s_idx] = [
                    self._bc_obs_list.index(o) for o in obs_names]
            else:
                s_is_nd.append(False)

        # ── 4b-bis. Sub-pattern JITs for partial observable availability ──
        # For each 2D+ correlation set, pre-build backward conv JITs for all
        # proper non-empty subsets.  When a cluster is missing some observables
        # in a set, we dispatch the appropriate sub-dimensional JIT.
        self._sub_bc_jits = {}          # (s_idx, sub_indices_tuple) → dict
        for s_idx, obs_names in enumerate(self._bc_set_obs):
            n_obs_s = len(obs_names)
            if n_obs_s < 2:
                continue
            full_pat = tuple(range(n_obs_s))
            _decl2 = self._bc_set_xdep2[s_idx]
            if _decl2 is not None:
                # 2-observable set with x-dependent layer-0 scatter: the same forward stage,
                # the factorised second stage (build_2d_xdep_conv_fn)
                self._sub_bc_jits[(s_idx, full_pat)] = {
                    'type': '2d_xdep',
                    'fwd_jit': self._2d_forward_jits[s_idx],
                    'conv_jit': build_2d_xdep_conv_fn(
                        n_points_dl, _decl2[0], _decl2[1],
                        i_stride=int(self.cnc_params.get("bc_xdep_2obs_mass_stride", 1))),
                }
            else:
                # Full pattern → reference to existing 2D split-JIT
                self._sub_bc_jits[(s_idx, full_pat)] = {
                    'type': '2d_split',
                    'fwd_jit': self._2d_forward_jits[s_idx],
                    'conv_jit': self._2d_conv_jits[s_idx],
                }
            # Enumerate all non-empty proper subsets
            for r in range(1, n_obs_s):
                for sub_indices in combinations(range(n_obs_s), r):
                    sub_obs = [obs_names[k] for k in sub_indices]
                    sub_l0 = [self.scaling_relations[o].get_layer_fn(0) for o in sub_obs]
                    sub_l1 = [self.scaling_relations[o].get_layer_fn(1) for o in sub_obs]
                    sub_aux = [self.scaling_relations[o].get_layer_returns_aux(0)
                               for o in sub_obs]
                    sub_pref = [self.scaling_relations[o].get_prefactor_fn_unified()
                                for o in sub_obs]
                    sub_npsr = [self.scaling_relations[o].get_n_prefactor_sr_params()
                                for o in sub_obs]
                    if r == 2:
                        sub_pc_l0 = [len(self.scaling_relations[o].get_layer_sr_params_per_cluster(0, self.scal_rel_params))
                                     if hasattr(self.scaling_relations[o], 'get_layer_sr_params_per_cluster') else 0
                                     for o in sub_obs]
                        sub_pc_l1 = [len(self.scaling_relations[o].get_layer_sr_params_per_cluster(1, self.scal_rel_params))
                                     if hasattr(self.scaling_relations[o], 'get_layer_sr_params_per_cluster') else 0
                                     for o in sub_obs]
                        fwd = build_2d_forward_fn(
                            sub_l0, sub_l1, sub_aux, sub_pref, sub_npsr,
                            n_points_dl, sub_pc_l0, sub_pc_l1)
                        conv = build_2d_conv_fn(n_points_dl, nd_circular=nd_circ)
                        self._sub_bc_jits[(s_idx, sub_indices)] = {
                            'type': '2d_split', 'fwd_jit': fwd, 'conv_jit': conv,
                        }
                    else:
                        # 1D or 3+D: generic wrapper
                        _sub_xdep = bool(r == 1 and _decl2 is not None and _decl2[sub_indices[0]])
                        jit_fn = build_sub_bc_jit(
                            sub_l0, sub_l1, sub_aux, sub_pref, sub_npsr,
                            r, n_points_dl, nd_circ,
                            xdep_scatter_layer0=_sub_xdep)
                        self._sub_bc_jits[(s_idx, sub_indices)] = {
                            'type': 'generic_xdep' if _sub_xdep else 'generic', 'jit_fn': jit_fn,
                        }

        # ── 4c. All-in-one backward conv + combine + integrate JIT ──
        # For 2D+ sets, uses pre-computed cpdf from split JIT (passed as input).
        # For 1D sets, computes backward conv inline.
        def _make_allinone_bc(s_bc_fns, s_pref_fns, s_n_psr, s_sizes, s_obs_idx,
                               f_pref_fns, f_n_psr, n_pts, n_o, n_s, n_drop,
                               s_is_nd_flags, n_pc_l0, n_pc_l1,
                               f_layer0_fns_1layer, f_pref_fns_1layer, n_1layer,
                               n_psr_1layer, n_pc_l0_1layer):
            def per_cluster(mn, mx, obs_vals, has_obs_vals, hz, skyfrac,
                            E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                            H0, D_CMB, gamma, z_c,
                            all_pref_sr, all_layer0_sr, all_layer1_sr,
                            all_layer0_sr_pc, all_layer1_sr_pc,
                            all_cov_layer0, all_cov_layer1,
                            all_apply_cut, all_cut_val, all_mean_cut_val,
                            lnM0_min, lnM0_max, n_lnM0,
                            patch_idx,
                            obs_vals_1layer, has_obs_1layer,
                            all_pref_sr_1layer, all_layer0_sr_1layer,
                            all_layer0_sr_pc_1layer, all_cov_1layer,
                            pre_nd_cpdfs,
                            all_sigma_x, lnM_ref_sx):
                # Shared: lnM grid and HMF interp (computed once)
                lnM = jnp.linspace(mn, mx, n_pts)
                hmf = interp_uniform(lnM, lnM0_min, lnM0_max, n_lnM0, hz,
                                     left=0., right=0.)
                cpdf_product = jnp.ones(n_pts)

                for s in range(n_s):
                    n_obs_s = s_sizes[s]
                    idx = s_obs_idx[s]  # indices into flat obs arrays

                    # Check if ANY observable in this set is present
                    any_has = False
                    for k in range(n_obs_s):
                        any_has = any_has | has_obs_vals[idx[k]]

                    if s_is_nd_flags[s]:
                        # 2D+ set: use pre-computed cpdf from split JIT
                        cpdf = pre_nd_cpdfs[s]
                    else:
                        # 1D set: compute prefactors + backward conv inline
                        set_layer0_args = []
                        set_layer1_args = []
                        set_obs = []
                        for k in range(n_obs_s):
                            i = idx[k]
                            psr_i = tuple(p[patch_idx] for p in all_pref_sr[i])
                            l0_i = tuple(p[patch_idx] for p in all_layer0_sr[i])
                            l1_i = tuple(p[patch_idx] for p in all_layer1_sr[i])
                            # Per-cluster params (already sliced by vmap)
                            l0_pc_i = all_layer0_sr_pc[i]
                            l1_pc_i = all_layer1_sr_pc[i]
                            prefactors = f_pref_fns[i](E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                                                        H0, D_CMB, gamma, z_c, *psr_i)
                            set_layer0_args.append(prefactors + l0_i + l0_pc_i)
                            set_layer1_args.append(prefactors + l1_i + l1_pc_i)
                            set_obs.append(obs_vals[idx[k]])

                        set_obs_arr = jnp.array(set_obs)

                        cpdf = s_bc_fns[s](
                            lnM, set_obs_arr,
                            tuple(set_layer0_args), tuple(set_layer1_args),
                            all_cov_layer0[s], all_cov_layer1[s],
                            n_pts, all_apply_cut[s], all_cut_val[s],
                            all_mean_cut_val[s],
                            # [mass-dep scatter 2026-08-29] ignored at trace
                            # time by sets built without the x-dep flag
                            sigma_x_row=all_sigma_x[s], lnM_ref=lnM_ref_sx)

                    cpdf_product = cpdf_product * jnp.where(any_has, cpdf, 1.)

                # 1-layer observables: direct Gaussian PDF (no backward conv)
                # Matches cosmocnc lines 771-781
                for ol_idx in range(n_1layer):
                    ol_obs_val = obs_vals_1layer[ol_idx]
                    ol_has = has_obs_1layer[ol_idx]
                    psr_ol = tuple(p[patch_idx] for p in all_pref_sr_1layer[ol_idx])
                    l0_ol = tuple(p[patch_idx] for p in all_layer0_sr_1layer[ol_idx])
                    l0_pc_ol = all_layer0_sr_pc_1layer[ol_idx]
                    prefactors_ol = f_pref_fns_1layer[ol_idx](
                        E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                        H0, D_CMB, gamma, z_c, *psr_ol)
                    layer0_args_ol = prefactors_ol + l0_ol + l0_pc_ol
                    predicted = f_layer0_fns_1layer[ol_idx](lnM, *layer0_args_ol)
                    residual = predicted - ol_obs_val
                    cov_ol = all_cov_1layer[ol_idx]
                    # Gaussian PDF: N(residual; 0, cov) = exp(-0.5*r^2/cov) / sqrt(2*pi*cov)
                    cpdf_1l = jnp.exp(-0.5 * residual**2 / cov_ol) / jnp.sqrt(2. * jnp.pi * cov_ol)
                    cpdf_product = cpdf_product * jnp.where(ol_has, cpdf_1l, 1.)

                cwh = cpdf_product * hmf * 4. * jnp.pi * skyfrac
                if n_drop > 0:
                    log_lik = jnp.log(jnp.maximum(
                        simpson(cwh[n_drop:-n_drop], x=lnM[n_drop:-n_drop]), 1e-300))
                else:
                    log_lik = jnp.log(jnp.maximum(simpson(cwh, x=lnM), 1e-300))
                return log_lik, cwh, lnM

            # Build vmap axes
            vmap_in = (
                0, 0,       # mn, mx
                1, 1,       # obs_vals (n_obs, n_bc), has_obs_vals (n_obs, n_bc)
                0, 0,       # hz, skyfrac
                0, 0, 0, 0, # cosmo per-cluster
                None, None, None, 0,  # H0, D_CMB, gamma, z_c
                tuple([tuple([None]*n) for n in f_n_psr]),  # all_pref_sr (n_patches, ...)
                tuple([None]*n_o),  # all_layer0_sr (n_patches, ...)
                tuple([None]*n_o),  # all_layer1_sr (n_patches, ...)
                tuple([tuple([0]*n) if n > 0 else () for n in n_pc_l0]),  # per-cluster L0
                tuple([tuple([0]*n) if n > 0 else () for n in n_pc_l1]),  # per-cluster L1
                tuple([0]*n_s),     # all_cov_layer0 (n_bc, n_obs, n_obs) per-set
                tuple([0]*n_s),     # all_cov_layer1 (n_bc, n_obs, n_obs) per-set
                tuple([None]*n_s),  # all_apply_cut (per-set)
                tuple([None]*n_s),  # all_cut_val (per-set)
                tuple([None]*n_s),  # all_mean_cut_val (per-set) [q_mean_cutoff 2026-08-28]
                None, None, None,   # lnM0_min, lnM0_max, n_lnM0
                0,                  # patch_idx (per-cluster)
                # 1-layer observables (obs_vals/has always (max(n_1layer,1), n_bc), axis 1)
                1, 1,  # obs_vals_1layer, has_obs_1layer
                tuple([tuple([None]*n) for n in n_psr_1layer]) if n_1layer > 0 else (),
                tuple([None]*n_1layer) if n_1layer > 0 else (),
                tuple([tuple([0]*n) if n > 0 else () for n in n_pc_l0_1layer]) if n_1layer > 0 else (),
                tuple([None]*n_1layer) if n_1layer > 0 else (),
                # end 1-layer
                tuple([0]*n_s),     # pre_nd_cpdfs: all vmapped on axis 0
                tuple([0]*n_s),     # all_sigma_x (n_bc, n_ref) per set [mass-dep scatter 2026-08-29]
                None,               # lnM_ref_sx (n_ref,) shared
            )
            return jax.jit(jax.vmap(per_cluster, in_axes=vmap_in)), per_cluster

        # Count per-cluster params per observable
        _n_pc_l0 = []
        _n_pc_l1 = []
        for o in self._bc_obs_list:
            sr = self.scaling_relations[o]
            if hasattr(sr, 'get_layer_sr_params_per_cluster'):
                _n_pc_l0.append(len(sr.get_layer_sr_params_per_cluster(0, self.scal_rel_params)))
                _n_pc_l1.append(len(sr.get_layer_sr_params_per_cluster(1, self.scal_rel_params)))
            else:
                _n_pc_l0.append(0)
                _n_pc_l1.append(0)

        # Build 1-layer observable data
        _1layer_l0_fns = []
        _1layer_pref_fns = []
        _1layer_n_psr = []
        _1layer_n_pc_l0 = []
        for o in self._1layer_obs_list:
            sr = self.scaling_relations[o]
            _1layer_l0_fns.append(sr.get_layer_fn(0))
            _1layer_pref_fns.append(sr.get_prefactor_fn_unified())
            _1layer_n_psr.append(sr.get_n_prefactor_sr_params())
            if hasattr(sr, 'get_layer_sr_params_per_cluster'):
                _1layer_n_pc_l0.append(len(sr.get_layer_sr_params_per_cluster(0, self.scal_rel_params)))
            else:
                _1layer_n_pc_l0.append(0)
        n_1layer = len(self._1layer_obs_list)

        # ── 4c-bis. Sparse 1-observable sets (bc_sparse_sets, default off) ──
        # A cluster without the observable of a 1-observable set never uses that set's
        # backward convolution (its factor is replaced by 1 in the all-in-one kernel). With
        # bc_sparse_sets the convolution of such a set is evaluated only for the clusters that
        # have the observable, by the function below (the same steps as the inline 1D branch
        # of the all-in-one kernel), and handed to the all-in-one kernel through the
        # pre-computed-cpdf input that the 2D+ sets already use.
        def _make_sparse_1d_set(bc_fn, pref_fn, n_pts):
            def per_cluster_set(mn, mx, obs_val,
                                E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                                H0, D_CMB, gamma, z_c,
                                pref_sr, layer0_sr, layer1_sr,
                                layer0_sr_pc, layer1_sr_pc,
                                cov_layer0, cov_layer1,
                                apply_cut, cut_val, mean_cut_val,
                                patch_idx, sigma_x_row, lnM_ref_sx):
                lnM = jnp.linspace(mn, mx, n_pts)
                psr = tuple(p[patch_idx] for p in pref_sr)
                l0 = tuple(p[patch_idx] for p in layer0_sr)
                l1 = tuple(p[patch_idx] for p in layer1_sr)
                prefactors = pref_fn(E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                                     H0, D_CMB, gamma, z_c, *psr)
                return bc_fn(
                    lnM, jnp.array([obs_val]),
                    (prefactors + l0 + layer0_sr_pc,), (prefactors + l1 + layer1_sr_pc,),
                    cov_layer0, cov_layer1,
                    n_pts, apply_cut, cut_val, mean_cut_val,
                    sigma_x_row=sigma_x_row, lnM_ref=lnM_ref_sx)
            vmap_in = (0, 0, 0,
                       0, 0, 0, 0,
                       None, None, None, 0,
                       None, None, None,
                       0, 0,
                       0, 0,
                       None, None, None,
                       0, 0, None)
            return jax.jit(jax.vmap(per_cluster_set, in_axes=vmap_in))

        self._sparse_1d_set_jits = {}   # s_idx -> (jit, index of the observable in _bc_obs_list)
        if bool(self.cnc_params.get("bc_sparse_sets", False)) and self.catalogue is not None:
            for s_idx, obs_names in enumerate(self._bc_set_obs):
                if len(obs_names) != 1 or obs_names[0] not in self.catalogue.catalogue:
                    continue
                _vals = np.asarray(self.catalogue.catalogue[obs_names[0]], dtype=np.float64)
                if not np.any(np.isnan(_vals)):
                    continue   # every cluster has it: nothing to skip
                _i_flat = self._bc_obs_list.index(obs_names[0])
                self._sparse_1d_set_jits[s_idx] = (
                    _make_sparse_1d_set(set_bc_fns[s_idx], flat_pref_fn_list[_i_flat], n_points_dl),
                    _i_flat)
                s_is_nd[s_idx] = True   # the all-in-one kernel then reads this set's cpdf from its input

        self._allinone_bc_jit, self._allinone_bc_per_cluster = _make_allinone_bc(
            set_bc_fns, set_pref_fns, set_n_psr, set_sizes, set_obs_indices,
            flat_pref_fn_list, flat_n_psr_list, n_points_dl,
            n_obs_bc, n_sets, n_drop_int, s_is_nd,
            _n_pc_l0, _n_pc_l1,
            _1layer_l0_fns, _1layer_pref_fns, n_1layer,
            _1layer_n_psr, _1layer_n_pc_l0)

        # ── 4c. Merged mass_range with prefactors JIT ──
        mass_range_fn_inner = self._mass_range_fn
        pref_fn_sel_u = sr_sel.get_prefactor_fn_unified()
        n_psr_sel = sr_sel.get_n_prefactor_sr_params()

        def _make_mass_range_with_pref(mr_fn, pref_fn_i, n_psr_i):
            def per_cluster(obs_val,
                            E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                            H0, D_CMB, gamma, z_c,
                            ref_pref_sr,
                            ref_layer0_sr, ref_layer1_sr,
                            ref_layer0_deriv_sr, ref_layer1_deriv_sr,
                            ref_scatter, sigma_mass_prior,
                            lnM0_min, lnM0_max, lnM_coarse,
                            patch_idx):
                psr = tuple(p[patch_idx] for p in ref_pref_sr)
                l0 = tuple(p[patch_idx] for p in ref_layer0_sr)
                l1 = tuple(p[patch_idx] for p in ref_layer1_sr)
                l0d = tuple(p[patch_idx] for p in ref_layer0_deriv_sr)
                l1d = tuple(p[patch_idx] for p in ref_layer1_deriv_sr)
                scat = ref_scatter[patch_idx]
                ref_prefactors = pref_fn_i(E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                                           H0, D_CMB, gamma, z_c, *psr)
                layer0_args = ref_prefactors + l0
                layer1_args = ref_prefactors + l1
                return mr_fn(lnM_coarse, obs_val,
                             layer0_args, layer1_args,
                             l0d, l1d,
                             scat, sigma_mass_prior,
                             lnM0_min, lnM0_max)
            vmap_in = (0,                         # obs_val
                       0, 0, 0, 0,                # cosmo per-cluster
                       None, None, None, 0,        # cosmo scalars + z_c (per-cluster)
                       tuple([None]*n_psr_i),      # ref_pref_sr (n_patches, ...)
                       None, None, None, None,     # layer sr + deriv (n_patches, ...)
                       None, None,                 # scatter (n_patches,), sigma_mp
                       None, None, None,           # lnM0 bounds, lnM_coarse
                       0)                          # patch_idx (per-cluster)
            return jax.jit(jax.vmap(per_cluster, in_axes=vmap_in))

        self._mass_range_with_pref_jit = _make_mass_range_with_pref(
            mass_range_fn_inner, pref_fn_sel_u, n_psr_sel)

        # ── 5. N-layer abundance kernel for selection observable ──
        n_layers_sel = sr_sel.get_n_layers()
        self._n_layers_sel = n_layers_sel
        self._n_pref_sel = sr_sel.get_n_prefactors()

        layer_fns_sel = []
        layer_deriv_fns_sel = []
        layer_returns_aux_sel = []
        layer_deriv_uses_aux_sel = []
        for k in range(n_layers_sel):
            layer_fns_sel.append(sr_sel.get_layer_fn(k))
            layer_deriv_fns_sel.append(sr_sel.get_layer_deriv_fn(k) if use_analytical else None)
            layer_returns_aux_sel.append(sr_sel.get_layer_returns_aux(k))
            layer_deriv_uses_aux_sel.append(sr_sel.get_layer_deriv_uses_aux(k))

        n_points_abund = int(self.cnc_params["n_points"])
        abundance_kernel_fn = build_abundance_kernel(
            layer_fns_sel, layer_deriv_fns_sel,
            layer_returns_aux_sel, layer_deriv_uses_aux_sel,
            n_layers_sel, n_points_abund,
            # [direct-conv 2026-08-27] STATIC gate (trace-structure choice)
            direct_final_conv=bool(self.cnc_params.get("obs_select_conv_direct", False)),
            direct_chunk=int(self.cnc_params.get("obs_select_conv_chunk", 128)),
            # [mass-dep scatter 2026-08-29] STATIC gate (trace-structure choice);
            # [2026-09-08] only when the SELECTION observable declares x-dependence
            xdep_scatter_layer0=self._xdep_abundance)

        # Build vmap axes for all_layer_args (nested tuple)
        # All layers: prefactors (per-z axis 0) + sr_params (shared None)
        dummy_sr = self.scal_rel_params
        z_layer_args_axes = []
        for k in range(n_layers_sel):
            sr_k = sr_sel.get_layer_sr_params(k, dummy_sr)
            n_sr_k = len(sr_k)
            z_layer_args_axes.append(tuple([0] * self._n_pref_sel + [None] * n_sr_k))
        z_layer_args_axes = tuple(z_layer_args_axes)

        z_deriv_axes = []
        for k in range(n_layers_sel):
            dfn = sr_sel.get_layer_deriv_fn(k) if use_analytical else None
            if dfn is not None:
                dp = sr_sel.get_layer_deriv_sr_params(k, dummy_sr)
                z_deriv_axes.append(tuple([None] * len(dp)) if len(dp) > 0 else ())
            else:
                z_deriv_axes.append(())
        z_deriv_axes = tuple(z_deriv_axes)

        z_vmap_in_axes = (
            0, None, None,             # hmf_row, ln_M, obs_select_vec
            z_layer_args_axes,          # all_layer_args
            z_deriv_axes,               # all_deriv_args
            tuple([0]*n_layers_sel),    # all_scatters — per-z (axis 0 of the
                                        # (n_z,) slice each patch contributes;
                                        # [z-dep selection scatter 2026-08-18])
            tuple([None]*n_layers_sel), # all_cutoff_vals
            tuple([None]*n_layers_sel), # all_apply_cutoffs
            None, None, None,           # sigma_scatter_min, skyfrac, pad_abundance
            0,                          # sigma_x_l0 (per-z axis) [mass-dep scatter 2026-08-29]
        )
        abundance_vmap_z = jax.vmap(abundance_kernel_fn, in_axes=z_vmap_in_axes)

        # Vmap over patches on top of z-vmap
        # All layer args (prefactors + SR params) are now per-patch (axis 0)
        p_layer_args_axes = []
        for k in range(n_layers_sel):
            sr_k = sr_sel.get_layer_sr_params(k, dummy_sr)
            n_sr_k = len(sr_k)
            p_layer_args_axes.append(tuple([0] * (self._n_pref_sel + n_sr_k)))
        p_layer_args_axes = tuple(p_layer_args_axes)

        # Deriv args: also per-patch (axis 0) in patch vmap
        p_deriv_axes = []
        for k in range(n_layers_sel):
            dfn = sr_sel.get_layer_deriv_fn(k) if use_analytical else None
            if dfn is not None:
                dp = sr_sel.get_layer_deriv_sr_params(k, dummy_sr)
                p_deriv_axes.append(tuple([0] * len(dp)) if len(dp) > 0 else ())
            else:
                p_deriv_axes.append(())
        p_deriv_axes = tuple(p_deriv_axes)

        p_vmap_in_axes = (
            None, None, None,           # hmf_matrix, ln_M, obs_select_vec
            p_layer_args_axes,           # all_layer_args (per-patch)
            p_deriv_axes,                # all_deriv_args (per-patch)
            tuple([0]*n_layers_sel),     # all_scatters (per-patch)
            tuple([None]*n_layers_sel),  # all_cutoff_vals
            tuple([None]*n_layers_sel),  # all_apply_cutoffs
            None, 0, None,              # sigma_scatter_min, skyfrac, pad_abundance
            0,                          # sigma_x_l0 (per-patch axis) [mass-dep scatter 2026-08-29]
        )
        abundance_vmap_pz = jax.vmap(abundance_vmap_z, in_axes=p_vmap_in_axes)

        # JIT wrapper for full abundance computation
        def _make_jit_abundance(vmap_pz):
            @jax.jit
            def compute(hmf_matrix, ln_M, obs_select_vec, redshift_vec,
                        all_layer_args, all_deriv_args,
                        all_scatters, all_cutoff_vals, all_apply_cutoffs,
                        sigma_scatter_min, skyfracs, pad_abundance, total_skyfrac,
                        sigma_x_l0):
                abundance_tensor = vmap_pz(
                    hmf_matrix, ln_M, obs_select_vec,
                    all_layer_args, all_deriv_args,
                    all_scatters, all_cutoff_vals, all_apply_cutoffs,
                    sigma_scatter_min, skyfracs, pad_abundance, sigma_x_l0)
                n_obs_matrix = simpson(abundance_tensor, x=redshift_vec, axis=1)
                n_tot_vec = simpson(n_obs_matrix, x=obs_select_vec, axis=-1)
                abundance_matrix = jnp.sum(abundance_tensor, axis=0)
                n_z_vec = simpson(abundance_matrix, x=obs_select_vec)
                n_tot = jnp.sum(n_tot_vec)
                dndz_hmf = simpson(hmf_matrix * 4. * jnp.pi * total_skyfrac, x=ln_M, axis=1)
                n_tot_hmf = simpson(dndz_hmf, x=redshift_vec)
                return (abundance_tensor, n_obs_matrix, n_tot_vec,
                        abundance_matrix, n_z_vec, n_tot, dndz_hmf, n_tot_hmf)
            return compute
        self._jit_compute_abundance = _make_jit_abundance(abundance_vmap_pz)

        # The same computation split in two compiled functions, used when the abundance is
        # evaluated over groups of patches on concurrent threads (abundance_patch_threads > 1):
        # the tensor for a group of patches (the same vmapped kernel), and the integrals of
        # the assembled tensor (the same expressions as in compute above).
        self._jit_abundance_tensor = jax.jit(abundance_vmap_pz)

        # Reduced-cost evaluation of the x-dependent layer-0 integral (xdep_abundance_fast,
        # default off; see build_abundance_kernel). Compiled next to the standard kernel,
        # which stays the reference: for each group of patches the estimates of the settings
        # are obtained first (no integral evaluated) and the first setting within
        # xdep_abundance_tol is used; the standard kernel only when none is.
        self._xdep_fast = bool(self._xdep_abundance and self.cnc_params.get("xdep_abundance_fast", False))
        self._xdep_level_counts = []
        self._xdep_fast_calls = 0
        self._xdep_fast_fallbacks = 0
        self._xdep_fast_max_err = 0.
        if self._xdep_fast:
            self._xdep_fast_tol = float(self.cnc_params.get("xdep_abundance_tol", 1e-7))
            # Settings in the order they are tried: the first, then those of xdep_abundance_refine
            # (pairs [src_bin, out_stride], finer and costlier). For each: the compiled kernel and
            # its estimate-only twin. Compiled on first use.
            _levels = [(int(self.cnc_params.get("xdep_abundance_src_bin", 8)),
                        int(self.cnc_params.get("xdep_abundance_out_stride", 1)))]
            for _lv in (self.cnc_params.get("xdep_abundance_refine", None) or []):
                _levels.append((int(_lv[0]), int(_lv[1])))
            self._xdep_levels = _levels
            self._xdep_level_counts = [0] * (len(_levels) + 1)   # last entry: standard kernel

            def _xdep_jit(_bin, _stride, _est_only):
                _k = build_abundance_kernel(
                    layer_fns_sel, layer_deriv_fns_sel,
                    layer_returns_aux_sel, layer_deriv_uses_aux_sel,
                    n_layers_sel, n_points_abund,
                    direct_final_conv=bool(self.cnc_params.get("obs_select_conv_direct", False)),
                    direct_chunk=int(self.cnc_params.get("obs_select_conv_chunk", 128)),
                    xdep_scatter_layer0=True, xdep_fast=True,
                    xdep_src_bin=_bin, xdep_out_stride=_stride, xdep_estimate_only=_est_only,
                    xdep_chunk=int(self.cnc_params.get("xdep_abundance_chunk", 64)))
                return jax.jit(jax.vmap(jax.vmap(_k, in_axes=z_vmap_in_axes), in_axes=p_vmap_in_axes))
            self._jit_xdep_tensor = [_xdep_jit(_b, _s, False) for _b, _s in _levels]
            self._jit_xdep_estimate = [_xdep_jit(_b, _s, True) for _b, _s in _levels]

        @jax.jit
        def _abundance_integrals(abundance_tensor, hmf_matrix, ln_M, obs_select_vec,
                                 redshift_vec, total_skyfrac):
            n_obs_matrix = simpson(abundance_tensor, x=redshift_vec, axis=1)
            n_tot_vec = simpson(n_obs_matrix, x=obs_select_vec, axis=-1)
            abundance_matrix = jnp.sum(abundance_tensor, axis=0)
            n_z_vec = simpson(abundance_matrix, x=obs_select_vec)
            n_tot = jnp.sum(n_tot_vec)
            dndz_hmf = simpson(hmf_matrix * 4. * jnp.pi * total_skyfrac, x=ln_M, axis=1)
            n_tot_hmf = simpson(dndz_hmf, x=redshift_vec)
            return (abundance_tensor, n_obs_matrix, n_tot_vec,
                    abundance_matrix, n_z_vec, n_tot, dndz_hmf, n_tot_hmf)
        self._jit_abundance_integrals = _abundance_integrals

        # ── 6. Cosmo interpolation JIT (all dynamic data as args) ──
        # bc_hmf_z_interp selects how the HMF matrix is interpolated in redshift to each
        # cluster's z for the per-cluster (backward-convolution) terms:
        #   "linear" : linear in z between grid points (the original behaviour).
        #   "log"    : the HMF matrix carries the comoving volume element dV/dz/dOmega
        #              (~ z^2 at low z), which dominates the linear-interpolation error on
        #              a coarse grid and makes it cosmology-dependent. Here ln(hmf * E/chi^2)
        #              -- the mass function proper, smooth in z -- is interpolated linearly
        #              and chi^2/E is rebuilt at the cluster's z from the interpolated D_A
        #              and E_z (chi = D_A (1+z), nearly linear in z). Same cost; on a
        #              50-point grid it reproduces a 400-point grid to ~0.1 in the summed
        #              log-likelihood where the linear scheme is off by several units.
        _hmf_z_interp = self.cnc_params.get("bc_hmf_z_interp", "linear")
        if _hmf_z_interp not in ("linear", "log"):
            raise ValueError(f"bc_hmf_z_interp must be 'linear' or 'log', got {_hmf_z_interp!r}")

        @jax.jit
        def _interp_cosmo_jit(z_obs, D_A, E_z, D_l_CMB, rho_c, hmf_ds,
                               z_min, z_max, n_z):
            D_A_c = jax.vmap(lambda z: interp_uniform(z, z_min, z_max, n_z, D_A))(z_obs)
            E_z_c = jax.vmap(lambda z: interp_uniform(z, z_min, z_max, n_z, E_z))(z_obs)
            D_l_CMB_c = jax.vmap(lambda z: interp_uniform(z, z_min, z_max, n_z, D_l_CMB))(z_obs)
            rho_c_c = jax.vmap(lambda z: interp_uniform(z, z_min, z_max, n_z, rho_c))(z_obs)
            if _hmf_z_interp == "log":
                n_grid = D_A.shape[0]                       # static shape (n_z is a traced scalar)
                z_grid = z_min + (z_max - z_min) * jnp.arange(n_grid) / (n_grid - 1)
                vol_grid = (D_A * (1. + z_grid))**2 / E_z   # chi^2/E on the grid (constant factors drop out)
                ln_f = jnp.log(jnp.maximum(hmf_ds / vol_grid[:, None], 1e-300))
                vol_c = (D_A_c * (1. + z_obs))**2 / E_z_c
                hmf_z_c = jnp.exp(jax.vmap(lambda z: interp_along_axis0_uniform(z, z_min, z_max, n_z, ln_f))(z_obs)) * vol_c[:, None]
            else:
                hmf_z_c = jax.vmap(lambda z: interp_along_axis0_uniform(z, z_min, z_max, n_z, hmf_ds))(z_obs)
            return D_A_c, E_z_c, D_l_CMB_c, rho_c_c, hmf_z_c
        self._interp_cosmo_jit = _interp_cosmo_jit

        # ── 7. Stacked kernel functions ──
        self._stacked_kernels = {}
        self._stacked_xdep = {}
        if self.cnc_params.get("stacked_likelihood", False):
            for key in self.cnc_params.get("stacked_data", []):
                stacked_obs = self.catalogue.stacked_data[key]["observable"]
                sr_st = self.scaling_relations.get(stacked_obs)
                if sr_st is not None:
                    mean_fn = sr_st.get_mean_fn()
                    if mean_fn is not None:
                        layer0_fn_st = sr_st.get_layer_fn(0)
                        layer0_aux_st = sr_st.get_layer_returns_aux(0)
                        # x-dependent layer-0 scatter in the stacked kernel: same gate
                        # as the per-cluster backward convolution
                        _xdep_st = bool(self._xdep_scatter_on
                                        and sr_st.get_n_layers() >= 2
                                        and self.scatter.x_dep_scatter(stacked_obs, stacked_obs, 0))
                        self._stacked_xdep[stacked_obs] = _xdep_st
                        self._stacked_kernels[stacked_obs] = build_stacked_kernel(
                            layer0_fn_st, mean_fn, layer0_returns_aux=layer0_aux_st,
                            xdep_scatter_layer0=_xdep_st,
                            xdep_chunk=int(self.cnc_params.get("stacked_xdep_chunk", 256)),
                            xdep_src_bin=int(self.cnc_params.get("stacked_xdep_src_bin", 1)))

    #Updates parameter values (cosmological and scaling relation)

    def reinitialise(self):

        self.abundance_matrix = None
        self.n_obs_matrix = None
        self.hmf_matrix = None
        self.n_tot = None
        self.abundance_tensor = None

    def update_params(self,cosmo_params,scal_rel_params):

        self.cosmo_params = cosmo_params
        self.cosmology.update_cosmology(cosmo_params,cosmology_tool=self.cnc_params["cosmology_tool"])

        # Optionally refresh cosmology-dependent precomputed SR grids (e.g. the q_szifi
        # M500c/M200c mass-conversion grid) at the NEW cosmology. Gated by
        # `refresh_mass_conversion_grid`: default False = legacy behaviour (grid built once
        # at initialise() and held frozen); True = rebuild each step to track the sampled
        # cosmology (correct; the NumPy reference computes this conversion live at eval).
        # Survey-agnostic: only refresh SRs that ACTUALLY built a grid at initialise()
        # (i.e. _log_m500_over_m200_grid is set) -- since all observables can share one SR
        # class, a plain hasattr would also rebuild grids on SRs that never use them.
        if self.cnc_params.get("refresh_mass_conversion_grid", False):
            for sr in getattr(self, "scaling_relations", {}).values():
                if (getattr(sr, "_log_m500_over_m200_grid", None) is not None
                        and hasattr(sr, "_precompute_mass_conversion")):
                    sr._precompute_mass_conversion()

        self.scal_rel_params = {}

        for key in scal_rel_params.keys():

            self.scal_rel_params[key] = scal_rel_params[key]

        self.scatter = self.scatter_survey(params=self.scal_rel_params,catalogue=self.catalogue)

        self.abundance_matrix = None
        self.n_obs_matrix = None
        self.hmf_matrix = None
        self.n_tot = None
        self.abundance_tensor = None
        self.n_obs_matrix_fd = None

    #Computes the hmf as a function of redshift

    def get_hmf(self,volume_element=True):

        self.const = constants()

        #Define redshift and observable ranges

        # Constant grids. They depend only on the configuration, so the arrays of the first
        # ordinary call are kept and reused: inside a whole-evaluation trace they are then the
        # same concrete arrays (created under a trace they would be traced values).
        _gk = (self.cnc_params["z_min"], self.cnc_params["z_max"], self.cnc_params["n_z"],
               self.cnc_params["obs_select_min"], self.cnc_params["obs_select_max"],
               self.cnc_params["n_points"], self.cnc_params["M_min"], self.cnc_params["M_max"])
        _gc = getattr(self, "_constant_grids", None)
        if _gc is not None and _gc["key"] == _gk:
            self.redshift_vec = _gc["redshift_vec"]
            self.obs_select_vec = _gc["obs_select_vec"]
        else:
            self.redshift_vec = jnp.linspace(self.cnc_params["z_min"],self.cnc_params["z_max"],self.cnc_params["n_z"])
            self.obs_select_vec = jnp.linspace(self.cnc_params["obs_select_min"],self.cnc_params["obs_select_max"],self.cnc_params["n_points"])
            _gc = None
            if not is_traced(self.redshift_vec, self.obs_select_vec):
                _gc = {"key": _gk, "redshift_vec": self.redshift_vec, "obs_select_vec": self.obs_select_vec}
                self._constant_grids = _gc

        #Evaluate some useful quantities (to be potentially passed to scaling relations)

        if self.cnc_params["cosmology_tool"] in ("classy_sz_jax", "camb"):
            # === Fast path: direct emulator calls (no Cython, no monkey-patching) ===
            # [2026-09-04] the "camb" backend exposes the same _pvd/_emu_param_orders/_predict_*
            # interface (cosmo.py: _init_camb_backend), evaluating CAMB instead of the emulators.
            from cosmocnc_jax.emulators import build_cosmo_vec
            _pvd = self.cosmology._pvd
            _h = self.cosmology.cosmo_params["h"]
            cosmo = self.cosmology

            # H/c at z=0 and at redshift_vec (direct H emulator, JIT'd)
            cosmo_vec_h = build_cosmo_vec(_pvd, cosmo._emu_param_orders['h'])
            z_with_0 = jnp.concatenate([jnp.array([0.]), self.redshift_vec])
            H_over_c_all = cosmo._predict_H(cosmo_vec_h, z_with_0)
            H_over_c_0 = H_over_c_all[0]
            H_over_c_z = H_over_c_all[1:]
            self.E_z = H_over_c_z / H_over_c_0

            # D_A at redshift_vec (direct DA emulator, JIT'd)
            cosmo_vec_da = build_cosmo_vec(_pvd, cosmo._emu_param_orders['da'])
            self.D_A = cosmo._predict_DA(cosmo_vec_da, self.redshift_vec)

            # D_l_CMB: emulator can't handle z_CMB~1089, use chi-based formula
            _chi_z = self.D_A * (1. + self.redshift_vec)
            _chi_CMB = cosmo.D_CMB * (1. + cosmo.z_CMB)
            self.D_l_CMB = (_chi_CMB - _chi_z) / (1. + cosmo.z_CMB)

            # rho_c in M_sun/Mpc³ (matches astropy critical_density conversion)
            # ρ_c = 3H²/(8πG) in kg/m³, then * Mpc_m³/M_sun to get M_sun/Mpc³
            # With H_over_c in 1/Mpc: H_SI = H_over_c * c / Mpc_m
            # => ρ_c = (3/(8πG·M_sun)) · Mpc_m · c² · H_over_c²
            _G = 6.67428e-11            # m³/(kg·s²)
            _M_sun = 1.98855e30         # kg
            _Mpc_m = 3.085677581282e22  # m
            _c_ms = 2.99792458e8        # m/s
            _rho_prefactor = 3. / (8. * jnp.pi * _G * _M_sun) * _Mpc_m * _c_ms**2
            self.rho_c = _rho_prefactor * H_over_c_z**2

        else:
            self.D_A = jnp.asarray(self.cosmology.background_cosmology.angular_diameter_distance(np.asarray(self.redshift_vec)).value)
            self.E_z = jnp.asarray(self.cosmology.background_cosmology.H(np.asarray(self.redshift_vec)).value/(self.cosmology.cosmo_params["h"]*100.))
            self.D_l_CMB = jnp.asarray(self.cosmology.background_cosmology.angular_diameter_distance_z1z2(np.asarray(self.redshift_vec),self.cosmology.z_CMB).value)
            self.rho_c = jnp.asarray(self.cosmology.background_cosmology.critical_density(np.asarray(self.redshift_vec)).value*1000.*self.const.mpc**3/self.const.solar)

        # Update cosmology-dependent per-cluster quantities (e.g., beta_avg for WL)
        for sr in self.scaling_relations.values():
            if hasattr(sr, 'update_beta_avg'):
                sr.update_beta_avg(D_A=self.D_A, redshift_vec=self.redshift_vec)

        #Evaluate the halo mass function

        self.halo_mass_function = halo_mass_function(cosmology=self.cosmology,hmf_type=self.cnc_params["hmf_type"],
        mass_definition=self.cnc_params["mass_definition"],M_min=self.cnc_params["M_min"],M_min_cutoff=self.cnc_params["M_min_cutoff"],
        M_max=self.cnc_params["M_max"],n_points=self.cnc_params["n_points"],type_deriv=self.cnc_params["hmf_type_deriv"],
        hmf_calc=self.cnc_params["hmf_calc"],extra_params=self.hmf_extra_params,logger = self.logger,interp_tinker=self.cnc_params["interp_tinker"])

        t0 = time.time()

        if self.cnc_params["hmf_calc"] == "cnc" or self.cnc_params["hmf_calc"] == "hmf":

            if self.cnc_params["hmf_calc"] == "cnc" and self.cnc_params["hmf_type"] in ("Tinker08", "Tinker10", "Castro23"):

                # Precompute sigma arrays for all redshifts using mcfit JAX backend
                # constant mass grid, kept with the other constant grids (see redshift_vec above)
                if _gc is not None and "M_vec" in _gc:
                    M_vec = _gc["M_vec"]
                else:
                    M_vec = jnp.exp(jnp.linspace(jnp.log(self.cnc_params["M_min"]),jnp.log(self.cnc_params["M_max"]),self.cnc_params["n_points"]))
                    if _gc is not None and not is_traced(M_vec):
                        _gc["M_vec"] = M_vec
                rho_m = self.halo_mass_function.rho_c_0 * self.cosmology.cosmo_params["Om0"]

                delta_num = float(self.cnc_params["mass_definition"][0:-1])

                # === Fast JAX path: direct emulator calls (or the CAMB P(k,z) table) ===
                if self.cnc_params["cosmology_tool"] in ("classy_sz_jax", "camb"):

                    # Batch P(k) from direct PKL emulator (JIT'd, vmapped)
                    pkl_keys = [k for k in cosmo._emu_param_orders['pkl']
                                if k != 'z_pk_save_nonclass']
                    cosmo_vec_pkl = build_cosmo_vec(_pvd, pkl_keys)
                    pk_batch = cosmo._predict_pk_batch(cosmo_vec_pkl,
                                                       self.redshift_vec)
                    k_arr = cosmo._k_arr

                    # Delta: pure JAX (same formula as classy.pyx lines 3266-3275)
                    if self.cnc_params["mass_definition"][-1] == "c":
                        Delta_vec = delta_num / cosmo._Omega_m_z_nonu(self.redshift_vec)
                    else:
                        Delta_vec = jnp.full(self.cnc_params["n_z"], delta_num)

                    # Volume: dV/(dz·dΩ) = (c/H₀) · chi²/E_z = chi²/H_over_c  [Mpc³]
                    if volume_element:
                        volume_element_vec = _chi_z**2 / H_over_c_z
                    else:
                        volume_element_vec = jnp.ones(self.cnc_params["n_z"])

                # === Original serial path for other cosmology tools ===
                else:
                    z_vals = np.asarray(self.redshift_vec)
                    pk_list = []
                    k_arr = None
                    Delta_list = []
                    vol_list = []

                    for i in range(self.cnc_params["n_z"]):
                        z_i = float(z_vals[i])

                        k, ps = self.cosmology.power_spectrum.get_linear_power_spectrum(z_i)
                        if k_arr is None:
                            k_arr = jnp.asarray(k)
                        pk_list.append(jnp.asarray(ps))

                        # Compute Delta (overdensity w.r.t. mean) for this redshift
                        if self.cnc_params["mass_definition"][-1] == "c":
                            if self.cosmology.cnc_params["cosmology_tool"] == "cobaya_cosmo":
                                rescale = self.cosmology.Om(z_i)/(self.cosmology.H(z_i)/100.)**2
                            else:
                                rescale = self.cosmology.cosmo_params["Om0"]*(1.+z_i)**3/(self.cosmology.background_cosmology.H(z_i).value/(self.cosmology.cosmo_params["h"]*100.))**2
                        else:
                            rescale = 1.0
                        Delta_list.append(delta_num/rescale)

                        # Volume element
                        if volume_element:
                            vol_list.append(float(self.cosmology.background_cosmology.differential_comoving_volume(z_i).value))
                        else:
                            vol_list.append(1.0)

                    pk_batch = jnp.stack(pk_list, axis=0)  # (n_z, n_k)
                    Delta_vec = jnp.array(Delta_list)
                    volume_element_vec = jnp.array(vol_list)

                if self.cnc_params.get("fft_mode", "exact") in ("tpu", "tpu_direct"):
                    # TPU path: FFT-free direct-quadrature sigma(R). The mcfit
                    # FFTLog forces complex128 and cannot lower on TPU.
                    sigma_matrix, dsigma_matrix, R_matrix = batch_sigma_R_direct(
                        k_arr, pk_batch, M_vec, rho_m,
                        type_deriv=self.cnc_params["hmf_type_deriv"])
                else:
                    # Default GPU/CPU path: exact mcfit FFTLog (unchanged).
                    # Create TophatVar objects and cached vmap functions once (reuse across MCMC iterations)
                    from mcfit import TophatVar
                    if not hasattr(self, '_tv0'):
                        self._tv0 = TophatVar(np.asarray(k_arr), lowring=True, deriv=0, backend='jax')
                        self._tv1 = TophatVar(np.asarray(k_arr), lowring=True, deriv=1, backend='jax')
                        self._batch_sigma_fns = build_batch_sigma_fns(
                            self._tv0, self._tv1, k_arr,
                            type_deriv=self.cnc_params["hmf_type_deriv"])

                    # Batch compute sigma(M) and dsigma/dR(M) via cached vmapped FFTLog
                    sigma_matrix, dsigma_matrix, R_matrix = batch_sigma_R_from_tophat(
                        self._tv0, self._tv1, pk_batch, k_arr, M_vec, rho_m,
                        type_deriv=self.cnc_params["hmf_type_deriv"],
                        _cached_fns=self._batch_sigma_fns)

                # Use interp_tinker setting to choose parameter grid
                interp_log = (self.cnc_params["interp_tinker"] == "log")
                if interp_log:
                    tinker_Delta = TINKER08_DELTA_LOG
                else:
                    tinker_Delta = TINKER08_DELTA_LIN

                M_min_cutoff = self.cnc_params["M_min_cutoff"] if self.cnc_params["M_min_cutoff"] is not None else -1.0

                if self.cnc_params["hmf_type"] == "Tinker08":

                    # JIT-compiled HMF computation
                    self.hmf_matrix = compute_hmf_matrix_jit(
                        sigma_matrix, dsigma_matrix, R_matrix,
                        M_vec, rho_m, self.redshift_vec, Delta_vec, volume_element_vec,
                        tinker_Delta, TINKER08_A, TINKER08_a, TINKER08_b, TINKER08_c,
                        M_min_cutoff, interp_log)

                    # Optional multiplicative perturbation by modes (cnc_params["hmf_calibration_modes_file"];
                    # off by default): n -> n * exp(Sum_k a_k mode_k(log10(1/sigma), z)). Applied here, to the matrix
                    # every later stage reads (abundance, backward convolutions, stacked term, mass estimates).
                    if getattr(self, "_hmf_modes", None) is not None:
                        _amps = jnp.stack([jnp.asarray(self.scal_rel_params.get(_n, 0.), dtype=jnp.float64)
                                           for _n in self._hmf_mode_names])
                        self.hmf_matrix = self.hmf_matrix * jnp.exp(hmf_calibration_ln_factor(
                            sigma_matrix, self.redshift_vec, *self._hmf_modes, _amps))

                elif self.cnc_params["hmf_type"] == "Tinker10":

                    # Same sigma machinery + Delta_mean(z) convention; Tinker10
                    # g(sigma)=nu f(nu) with analytic-normalisation alpha.
                    self.hmf_matrix = compute_hmf_matrix_tinker10_jit(
                        sigma_matrix, dsigma_matrix, R_matrix,
                        M_vec, rho_m, self.redshift_vec, Delta_vec, volume_element_vec,
                        tinker_Delta, TINKER10_BETA0, TINKER10_GAMMA0,
                        TINKER10_PHI0, TINKER10_ETA0,
                        0.0, M_min_cutoff, interp_log)

                elif self.cnc_params["hmf_type"] == "Castro23":

                    # Castro et al. 2023 virial-mass HMF on the M_200c grid.
                    # Needs the classy_sz_jax fast path (nu-free Omega_m(z),
                    # sigma grids, B13 virial conversion machinery).
                    if self.cnc_params["cosmology_tool"] != "classy_sz_jax":
                        raise ValueError("hmf_type='Castro23' requires cosmology_tool='classy_sz_jax'")
                    if self.cnc_params.get("fft_mode", "exact") in ("tpu", "tpu_direct"):
                        raise ValueError("hmf_type='Castro23' is not supported with fft_mode='tpu'")
                    if self.cnc_params["mass_definition"] != "200c":
                        # the 200c->vir conversion below assumes the internal
                        # mass grid is M_200c (the production convention)
                        raise ValueError("hmf_type='Castro23' requires mass_definition='200c' "
                                         f"(got {self.cnc_params['mass_definition']!r})")

                    # ln(M_vir/M_200c) grid + Jacobian dlnM_vir/dlnM_200c
                    lnM_grid = jnp.log(M_vec/1e14)
                    log_ratio = cosmo.compute_log_mvir_over_m200c_grid(
                        self.redshift_vec, lnM_grid)                     # (n_z, n_points)
                    dlnM = (lnM_grid[-1] - lnM_grid[0]) / (self.cnc_params["n_points"] - 1)
                    jac_vir_matrix = 1.0 + jnp.gradient(log_ratio, dlnM, axis=1)
                    M_vir_matrix = M_vec[None, :] * jnp.exp(log_ratio)   # Msun

                    # sigma and dsigma/dR at R(M_vir(M_200c, z)): interpolate the
                    # RAW per-z FFTLog rows at the per-z R_vir targets.
                    vmap_sigma_fn, _, R_vec_raw = self._batch_sigma_fns
                    sigma_raw_batch, dsigma_raw_batch = vmap_sigma_fn(pk_batch)
                    R_vir_matrix = (3.0*M_vir_matrix/(4.0*jnp.pi*rho_m))**(1.0/3.0)
                    sigma_vir_matrix, dsigma_vir_matrix = vmap_interp_sigma_perz(
                        sigma_raw_batch, dsigma_raw_batch, R_vir_matrix, R_vec_raw)
                    dlns_dlnR_vir_matrix = R_vir_matrix * dsigma_vir_matrix / sigma_vir_matrix

                    Om_z_nonu_vec = cosmo._Omega_m_z_nonu(self.redshift_vec)

                    self.hmf_matrix = compute_hmf_matrix_castro23_jit(
                        sigma_vir_matrix, dlns_dlnR_vir_matrix,
                        M_vir_matrix, jac_vir_matrix, rho_m,
                        Om_z_nonu_vec, volume_element_vec,
                        M_vec, M_min_cutoff)

                    # audit/debug attributes (external cross-checks: dn/dlnM_vir
                    # = hmf_matrix / (volume_element_vec[:,None] * jac_vir_matrix));
                    # castro_dlns_matrix also monitors the distance to the model's
                    # normalisable-domain boundary dln(sigma)/dlnR = -2.7317
                    self.castro_M_vir_matrix = M_vir_matrix
                    self.castro_jac_vir_matrix = jac_vir_matrix
                    self.castro_volume_element_vec = volume_element_vec
                    self.castro_dlns_matrix = dlns_dlnR_vir_matrix
                    self.castro_sigma_vir_matrix = sigma_vir_matrix
                    self.castro_Om_z_nonu_vec = Om_z_nonu_vec

                if _gc is not None and "ln_M" in _gc:
                    self.ln_M = _gc["ln_M"]
                else:
                    self.ln_M = jnp.log(M_vec/1e14)
                    if _gc is not None and not is_traced(self.ln_M):
                        _gc["ln_M"] = self.ln_M

            else:
                # Fallback for hmf_calc="hmf" — keep original loop
                hmf_list = []
                z_vals_fb = np.asarray(self.redshift_vec)
                for i in range(self.cnc_params["n_z"]):
                    ln_M, hmf_eval = self.halo_mass_function.eval_hmf(float(z_vals_fb[i]),log=True,volume_element=volume_element)
                    hmf_list.append(hmf_eval)
                self.ln_M = ln_M
                self.hmf_matrix = jnp.stack(hmf_list)

        elif self.cnc_params["hmf_calc"] == "MiraTitan":

            if volume_element and self.cnc_params["cosmology_tool"] in ("classy_sz_jax", "camb"):

                # Volume element dV/dz/dOmega = c chi^2 / H(z) [Mpc^3] in one vectorised step from the D_A and E_z
                # computed above (the quantity of the Tinker08 fast path, chi^2 / H_over_c), instead of one
                # background call per redshift inside eval_hmf.
                self.ln_M,self.hmf_matrix = self.halo_mass_function.eval_hmf(np.asarray(self.redshift_vec),log=True,volume_element=False)
                _chi = self.D_A*(1.+self.redshift_vec)
                _vol = _chi**2*(self.const.c_light/1e3)/(100.*self.cosmology.cosmo_params["h"]*self.E_z)
                self.hmf_matrix = self.hmf_matrix*_vol[:,None]

            else:

                self.ln_M,self.hmf_matrix = self.halo_mass_function.eval_hmf(np.asarray(self.redshift_vec),log=True,volume_element=volume_element)

        t1 = time.time()

        self.t_hmf = t1-t0

        self.time_back = 0.
        self.time_hmf2 = 0.
        self.time_select = 0.
        self.time_mass_range = 0.
        self.t_00 = 0.
        self.t_11 = 0.
        self.t_22 = 0.
        self.t_33 = 0.
        self.t_44 = 0.
        self.t_55 = 0.
        self.t_66 = 0.
        self.t_77 = 0.
        self.t_88 = 0.
        self.t_99 = 0.

    #Computes the cluster abundance across selection observable and redshift

    def get_cluster_abundance(self):

        if self.hmf_matrix is None:

            self.get_hmf()

        self.scal_rel_selection = self.scaling_relations[self.cnc_params["obs_select"]]

        skyfracs = self.scal_rel_selection.skyfracs
        self.n_patches = len(skyfracs)

        obs_select = self.cnc_params["obs_select"]
        sr_sel = self.scal_rel_selection
        sr_sel.params = self.scal_rel_params  # ensure get_cutoff can access params
        H0 = self.cosmology.cosmo_params["h"] * 100.
        gamma = constants().gamma

        # Build cosmo quantities dict for prefactor computation
        cosmo_q = {
            "E_z": self.E_z, "H0": jnp.float64(H0),
            "D_A": self.D_A, "D_CMB": jnp.float64(self.cosmology.D_CMB),
            "D_l_CMB": self.D_l_CMB, "rho_c": self.rho_c,
            "gamma": jnp.float64(gamma),
            "z": self.redshift_vec,
        }

        # Compute prefactors for all redshifts (vmapped)
        pref_args = sr_sel.get_prefactor_args(cosmo_q, self.scal_rel_params)
        prefactors = self._pref_vmaps[obs_select](*pref_args)  # tuple of (n_z,) arrays

        # Build all_layer_args: tuple of n_layers tuples
        # All layers receive: prefactors + sr_params (matching cosmocnc's other_params)
        all_layer_args_list = []
        for k in range(self._n_layers_sel):
            sr_params_k = sr_sel.get_layer_sr_params(k, self.scal_rel_params)
            all_layer_args_list.append(prefactors + sr_params_k)
        all_layer_args = tuple(all_layer_args_list)

        # Build all_deriv_args
        all_deriv_args_list = []
        for k in range(self._n_layers_sel):
            if self._use_analytical_deriv and sr_sel.get_layer_deriv_fn(k) is not None:
                all_deriv_args_list.append(sr_sel.get_layer_deriv_sr_params(k, self.scal_rel_params))
            else:
                all_deriv_args_list.append(())
        all_deriv_args = tuple(all_deriv_args_list)

        # Scatter per layer per patch per z: tuple of n_layers arrays each
        # (n_patches, n_z). [z-dep selection scatter 2026-08-18] get_cov is
        # called with the redshift grid via the established other_params['zc']
        # idiom (same interface as the per-cluster and stacked paths); scatter
        # classes whose sigma is z-independent ignore 'zc' and return a scalar,
        # which is broadcast across z — bit-identical to the previous
        # per-patch-scalar behaviour. z-dependent classes (e.g. sigma_lnq(z))
        # return an (n_z,) array and each z-slice is convolved with its own
        # kernel (the abundance kernel is per-z already; only the vmap axis
        # changed). Survey-agnostic: no observable-specific dispatch here.
        zc_grid_np = np.asarray(self.redshift_vec, dtype=np.float64)
        n_zv = len(zc_grid_np)
        all_scatters_list = []
        for k in range(self._n_layers_sel):
            rows = []
            for i in range(self.n_patches):
                cov_ki = self.scatter.get_cov(
                    observable1=obs_select, observable2=obs_select,
                    layer=k, patch1=i, patch2=i,
                    other_params={"zc": zc_grid_np})
                rows.append(jnp.broadcast_to(
                    jnp.sqrt(jnp.atleast_1d(jnp.asarray(cov_ki, dtype=jnp.float64))),
                    (n_zv,)))
            all_scatters_list.append(jnp.stack(rows))
        all_scatters = tuple(all_scatters_list)

        # Cutoff per layer
        apply_cutoff_cfg = self.cnc_params["apply_obs_cutoff"]
        do_cutoff = (apply_cutoff_cfg != False and
                     apply_cutoff_cfg.get(str([obs_select]), False) == True)
        all_cutoff_vals_list = []
        all_apply_cutoffs_list = []
        for k in range(self._n_layers_sel):
            if do_cutoff and hasattr(sr_sel, 'get_cutoff'):
                cv = sr_sel.get_cutoff(layer=k)
                all_cutoff_vals_list.append(jnp.float64(cv))
                all_apply_cutoffs_list.append(jnp.asarray(cv > -1e30) if is_traced(cv) else jnp.bool_(cv > -1e30))
            else:
                all_cutoff_vals_list.append(jnp.float64(-jnp.inf))
                all_apply_cutoffs_list.append(jnp.bool_(False))
        all_cutoff_vals = tuple(all_cutoff_vals_list)
        all_apply_cutoffs = tuple(all_apply_cutoffs_list)

        # For patches vmap: all layer args need (n_patches, ...) shape
        # Default: tile (zero-copy broadcast). Multi-patch surveys can
        # override get_layer_sr_params to return genuinely per-patch data.
        all_layer_args_patched_list = []
        patched_pref = _tile_to_patches(prefactors, self.n_patches)
        for k in range(self._n_layers_sel):
            sr_params_k_patched = _tile_to_patches(
                sr_sel.get_layer_sr_params(k, self.scal_rel_params), self.n_patches)
            all_layer_args_patched_list.append(patched_pref + sr_params_k_patched)
        all_layer_args_patched = tuple(all_layer_args_patched_list)

        # Deriv args: also per-patch
        all_deriv_args_patched_list = []
        for k in range(self._n_layers_sel):
            if self._use_analytical_deriv and sr_sel.get_layer_deriv_fn(k) is not None:
                all_deriv_args_patched_list.append(_tile_to_patches(
                    sr_sel.get_layer_deriv_sr_params(k, self.scal_rel_params), self.n_patches))
            else:
                all_deriv_args_patched_list.append(())
        all_deriv_args_patched = tuple(all_deriv_args_patched_list)

        sigma_scatter_min = jnp.float64(self.cnc_params["sigma_scatter_min"])
        skyfracs_arr = jnp.array(skyfracs)
        pad_abundance = jnp.bool_(self.cnc_params.get("pad_abundance", False))
        total_skyfrac = jnp.sum(skyfracs_arr)

        # [mass-dep scatter 2026-08-29] Layer-0 sigma(M, z) per (patch, z, lnM),
        # from the survey scatter class (get_std_x, the x-dependent counterpart
        # of the get_cov idiom above). When gated OFF: a (n_patches, n_z, 1)
        # dummy — the kernel ignores it at trace time (closure flag False).
        if self._xdep_abundance:
            ln_M_np = np.asarray(self.ln_M, dtype=np.float64)
            sx_rows = []
            for i in range(self.n_patches):
                sx_i = self.scatter.get_std_x(
                    observable1=obs_select, observable2=obs_select,
                    layer=0, lnM=ln_M_np, other_params={"zc": zc_grid_np,
                                                        "patch": i,
                                                        "h": to_float(self.cosmology.cosmo_params["h"])})
                sx_i = jnp.asarray(sx_i, dtype=jnp.float64)
                assert sx_i.shape == (n_zv, len(ln_M_np)), (
                    f"get_std_x must return (n_z, n_lnM); got {sx_i.shape}")
                sx_rows.append(sx_i)
            sigma_x_l0 = jnp.stack(sx_rows)
        else:
            sigma_x_l0 = jnp.zeros((self.n_patches, n_zv, 1), dtype=jnp.float64)

        n_groups = min(int(self.cnc_params.get("abundance_patch_threads", 1)), self.n_patches)
        if is_traced(self.hmf_matrix):
            n_groups = 1   # inside a whole-evaluation trace: one call (threads are a host-level construct)

        # reduced-cost x-dependent kernel: host-level check of its error estimate, so not
        # inside a whole-evaluation trace
        use_xdep_fast = self._xdep_fast and not is_traced(self.hmf_matrix)

        def _tensor_checked(la, da, sc, sf, sx):
            args = (self.hmf_matrix, self.ln_M, self.obs_select_vec,
                    la, da, sc, all_cutoff_vals, all_apply_cutoffs,
                    sigma_scatter_min, sf, pad_abundance, sx)
            self._xdep_fast_calls += 1
            out = None
            # the first setting whose estimate (group sums only, no integral) is within the
            # tolerance; a NaN estimate fails every comparison
            for i_lv in range(len(self._xdep_levels)):
                e = float(jnp.max(self._jit_xdep_estimate[i_lv](*args)))
                if e <= self._xdep_fast_tol:
                    out, _ = self._jit_xdep_tensor[i_lv](*args)
                    self._xdep_level_counts[i_lv] += 1
                    self._xdep_fast_max_err = max(self._xdep_fast_max_err, e)
                    break
            if out is None:
                self._xdep_fast_fallbacks += 1
                self._xdep_level_counts[-1] += 1
                out = self._jit_abundance_tensor(*args)
            out.block_until_ready()
            return out

        if n_groups <= 1 and self._xdep_fast and is_traced(self.hmf_matrix):

            # Inside a whole-evaluation trace: the same graded choice as _tensor_checked, made by
            # the compiled code (jax.lax.cond executes only the branch taken): the first setting
            # whose error estimate is within the tolerance, the standard kernel if none is. The
            # estimate is the largest over all patches (one call), so the choice is the same as,
            # or finer than, the per-group choice of the ordinary path. A NaN estimate fails the
            # comparison and moves on to the next setting, as there.
            _xargs = (self.hmf_matrix, self.ln_M, self.obs_select_vec,
                      all_layer_args_patched, all_deriv_args_patched,
                      all_scatters, all_cutoff_vals, all_apply_cutoffs,
                      sigma_scatter_min, skyfracs_arr, pad_abundance, sigma_x_l0)
            _xtol = self._xdep_fast_tol

            def _graded(i_lv):
                if i_lv == len(self._xdep_levels):
                    return self._jit_abundance_tensor(*_xargs)
                e = jnp.max(self._jit_xdep_estimate[i_lv](*_xargs))
                return jax.lax.cond(e <= _xtol,
                                    lambda: self._jit_xdep_tensor[i_lv](*_xargs)[0],
                                    lambda: _graded(i_lv + 1))

            tensor = _graded(0)
            (self.abundance_tensor, self.n_obs_matrix, self.n_tot_vec,
             abundance_matrix_out, n_z_vec_out, n_tot_out,
             self.dndz_hmf, self.n_tot_hmf) = self._jit_abundance_integrals(
                tensor, self.hmf_matrix, self.ln_M, self.obs_select_vec,
                self.redshift_vec, total_skyfrac)

        elif n_groups <= 1 and use_xdep_fast:

            tensor = _tensor_checked(all_layer_args_patched, all_deriv_args_patched,
                                     all_scatters, skyfracs_arr, sigma_x_l0)
            (self.abundance_tensor, self.n_obs_matrix, self.n_tot_vec,
             abundance_matrix_out, n_z_vec_out, n_tot_out,
             self.dndz_hmf, self.n_tot_hmf) = self._jit_abundance_integrals(
                tensor, self.hmf_matrix, self.ln_M, self.obs_select_vec,
                self.redshift_vec, total_skyfrac)

        elif n_groups <= 1:

            (self.abundance_tensor, self.n_obs_matrix, self.n_tot_vec,
             abundance_matrix_out, n_z_vec_out, n_tot_out,
             self.dndz_hmf, self.n_tot_hmf) = self._jit_compute_abundance(
                self.hmf_matrix, self.ln_M, self.obs_select_vec, self.redshift_vec,
                all_layer_args_patched, all_deriv_args_patched,
                all_scatters, all_cutoff_vals, all_apply_cutoffs,
                sigma_scatter_min, skyfracs_arr, pad_abundance, total_skyfrac,
                sigma_x_l0)

        else:

            # Groups of consecutive patches, each evaluated by the same compiled kernel on its
            # own thread (compiled code releases the interpreter lock, and on CPU most of the
            # kernel -- the FFTs -- runs on the calling thread). Every per-patch argument
            # carries the patch axis first, so a group is a slice of that axis.
            if getattr(self, "_abundance_pool_size", None) != n_groups:
                from concurrent.futures import ThreadPoolExecutor
                self._abundance_pool = ThreadPoolExecutor(max_workers=n_groups)
                self._abundance_pool_size = n_groups
                edges = np.linspace(0, self.n_patches, n_groups + 1).round().astype(int)
                self._abundance_groups = [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]

            per_patch = (all_layer_args_patched, all_deriv_args_patched,
                         all_scatters, skyfracs_arr, sigma_x_l0)

            def _one_group(sl):
                la, da, sc, sf, sx = jax.tree_util.tree_map(lambda a: a[sl], per_patch)
                if use_xdep_fast:
                    return _tensor_checked(la, da, sc, sf, sx)
                out = self._jit_abundance_tensor(
                    self.hmf_matrix, self.ln_M, self.obs_select_vec,
                    la, da, sc, all_cutoff_vals, all_apply_cutoffs,
                    sigma_scatter_min, sf, pad_abundance, sx)
                out.block_until_ready()
                return out

            tensor = jnp.concatenate(
                list(self._abundance_pool.map(_one_group, self._abundance_groups)), axis=0)

            (self.abundance_tensor, self.n_obs_matrix, self.n_tot_vec,
             abundance_matrix_out, n_z_vec_out, n_tot_out,
             self.dndz_hmf, self.n_tot_hmf) = self._jit_abundance_integrals(
                tensor, self.hmf_matrix, self.ln_M, self.obs_select_vec,
                self.redshift_vec, total_skyfrac)

        if self.cnc_params["compute_abundance_matrix"] == True:
            self.abundance_matrix = abundance_matrix_out
            self.n_z = n_z_vec_out
            if self.cnc_params["convolve_nz"] == True:
                self.n_z = convolve_1d(self.redshift_vec, self.n_z,
                                        sigma=self.cnc_params["sigma_nz"], type="fft")

    #Computes the data part of the unbinned likelihood

    def get_log_lik_data(self):

        indices_no_z = self.catalogue.indices_no_z #indices of clusters with no redshift
        indices_obs_select = self.catalogue.indices_obs_select #indices of clusters with redshift and only the selection observable
        indices_other_obs = self.catalogue.indices_other_obs #indices of clusters with redshift, the selection observable, and other observables

        #Computes log lik of data for clusters with no redshift measurement

        log_lik_data = 0.
        obs_key = self.cnc_params["obs_select"]

        if len(indices_no_z) > 0:

            ci_no_z = indices_no_z.astype(int)
            patches_no_z = jnp.asarray(self.catalogue.catalogue_patch[obs_key])[ci_no_z].astype(jnp.int32)
            obs_no_z = jnp.asarray(self.catalogue.catalogue[obs_key])[ci_no_z]

            if self.cnc_params["z_bounds"] == False:

                # Gather n_obs for each cluster's patch: (n_noz, n_points)
                n_obs_per_cluster = self.n_obs_matrix[patches_no_z]

                if self.cnc_params["non_validated_clusters"] == True:
                    validated = jnp.asarray(self.catalogue.catalogue["validated"])[ci_no_z]
                    is_not_validated = validated < 0.5
                    n_obs_fd_per_cluster = self.n_obs_matrix_fd[patches_no_z]
                    f_tv = self.cnc_params["f_true_validated"]
                    n_obs_per_cluster = jnp.where(
                        is_not_validated[:, None],
                        n_obs_per_cluster * (1. - f_tv) + n_obs_fd_per_cluster,
                        n_obs_per_cluster)

                # Vectorized interp: evaluate each cluster's n_obs at its obs_select value
                log_liks_no_z = jax.vmap(
                    lambda obs_val, n_obs_row: jnp.log(jnp.interp(obs_val, self.obs_select_vec, n_obs_row))
                )(obs_no_z, n_obs_per_cluster)
                log_lik_data = log_lik_data + jnp.sum(log_liks_no_z)

            elif self.cnc_params["z_bounds"] == True:

                # Split into bounded and unbounded clusters
                has_z_bounds = jnp.asarray(self.catalogue.catalogue["z_bounds"])[ci_no_z]
                idx_no_bounds = jnp.where(~has_z_bounds, size=len(ci_no_z))[0]
                idx_bounds = jnp.where(has_z_bounds, size=len(ci_no_z))[0]

                # Unbounded: same as z_bounds=False path (vectorized)
                if jnp.sum(~has_z_bounds) > 0:
                    n_obs_nb = self.n_obs_matrix[patches_no_z[idx_no_bounds]]
                    obs_nb = obs_no_z[idx_no_bounds]
                    if self.cnc_params["non_validated_clusters"] == True:
                        validated_nb = jnp.asarray(self.catalogue.catalogue["validated"])[ci_no_z[idx_no_bounds]]
                        is_not_val = validated_nb < 0.5
                        n_obs_fd_nb = self.n_obs_matrix_fd[patches_no_z[idx_no_bounds]]
                        f_tv = self.cnc_params["f_true_validated"]
                        n_obs_nb = jnp.where(is_not_val[:, None],
                                              n_obs_nb * (1. - f_tv) + n_obs_fd_nb, n_obs_nb)
                    log_liks_nb = jax.vmap(
                        lambda obs_val, n_obs_row: jnp.log(jnp.interp(obs_val, self.obs_select_vec, n_obs_row))
                    )(obs_nb, n_obs_nb)
                    log_lik_data = log_lik_data + jnp.sum(log_liks_nb)

                # Bounded: z-bounded integration (loop — different z ranges per cluster)
                for idx in idx_bounds:
                    ci = int(ci_no_z[idx])
                    cp = int(patches_no_z[idx])
                    lower_z = self.catalogue.catalogue["low_z"][ci]
                    upper_z = self.catalogue.catalogue["up_z"][ci]
                    z_bounded = jnp.linspace(lower_z, upper_z, self.cnc_params["n_z"])
                    abund_interp = RegularGridInterpolator(
                        (self.redshift_vec, self.obs_select_vec),
                        self.abundance_tensor[cp, :, :], fill_value=0., bounds_error=False)
                    Z_grid, O_grid = jnp.meshgrid(z_bounded, self.obs_select_vec, indexing='ij')
                    pts = jnp.column_stack([Z_grid.ravel(), O_grid.ravel()])
                    n_obs = simpson(abund_interp(pts).reshape(Z_grid.shape), x=z_bounded, axis=0)
                    if self.cnc_params["non_validated_clusters"] == True:
                        if self.catalogue.catalogue["validated"][ci] < 0.5:
                            n_obs = n_obs + self.n_obs_matrix_fd[cp]
                    obs_val = self.catalogue.catalogue[obs_key][ci]
                    log_lik_data = log_lik_data + jnp.log(jnp.interp(obs_val, self.obs_select_vec, n_obs))

        #Computes log lik of data for clusters with z if there is only the selection observable

        if self.cnc_params["data_lik_from_abundance"] == True:

            if len(indices_obs_select) > 0:

                # Gather all clusters in indices_obs_select (all patches at once)
                z_all = jnp.asarray(self.catalogue.catalogue["z"][indices_obs_select])
                obs_all = jnp.asarray(self.catalogue.catalogue[self.cnc_params["obs_select"]][indices_obs_select])
                z_std_all = jnp.asarray(self.catalogue.catalogue["z_std"][indices_obs_select])
                patch_all = jnp.asarray(
                    self.catalogue.catalogue_patch[self.cnc_params["obs_select"]][indices_obs_select]
                ).astype(jnp.int32)
                _pa_np = np.asarray(patch_all)
                if _pa_np.size and (_pa_np.min() < 0 or _pa_np.max() >= self.n_patches):
                    raise ValueError(
                        f"catalogue_patch['{self.cnc_params['obs_select']}'] holds patch indices "
                        f"outside [0, {self.n_patches}) for clusters with only the selection observable")

                # Grid metadata for bilinear interpolation (regular grids)
                z0 = self.redshift_vec[0]
                dz = self.redshift_vec[1] - self.redshift_vec[0]
                nz = self.redshift_vec.shape[0]
                o0 = self.obs_select_vec[0]
                do = self.obs_select_vec[1] - self.obs_select_vec[0]
                no = self.obs_select_vec.shape[0]

                if self.cnc_params["z_errors"] == False:

                    # Vectorized bilinear interp: gathers 4 corners per cluster from 3D tensor
                    log_lik_obs_sel = jnp.sum(jnp.log(jnp.maximum(
                        _bilinear_interp_3d(z_all, obs_all, patch_all,
                                            self.abundance_tensor,
                                            z0, dz, nz, o0, do, no),
                        1e-300)))
                    log_lik_data = log_lik_data + log_lik_obs_sel

                elif self.cnc_params["z_errors"] == True:

                    z_error_min = self.cnc_params["z_error_min"]
                    has_z_err = z_std_all >= z_error_min

                    # Clusters without significant z-errors: simple bilinear interp
                    lik_simple = _bilinear_interp_3d(
                        z_all, obs_all, patch_all, self.abundance_tensor,
                        z0, dz, nz, o0, do, no)

                    # Clusters with z-errors: integrate over z
                    z_min_bound = jnp.float64(self.cnc_params["z_min"])
                    z_max_bound = jnp.float64(self.cnc_params["z_max"])
                    sigma_range = jnp.float64(self.cnc_params["z_error_sigma_integral_range"])
                    n_z_err_int = int(self.cnc_params["n_z_error_integral"])
                    abund_tensor_local = self.abundance_tensor

                    def _z_err_cluster_lik(z_c, obs_c, z_std_c, p_idx):
                        z_lo = jnp.maximum(z_c - sigma_range * z_std_c, z_min_bound)
                        z_hi = jnp.minimum(z_c + sigma_range * z_std_c, z_max_bound)
                        z_eval = jnp.linspace(z_lo, z_hi, n_z_err_int)
                        z_err_lik = gaussian_1d(z_eval - z_c, z_std_c)
                        # Interpolate on this cluster's patch abundance at multiple z points
                        abund_mat = abund_tensor_local[p_idx]  # (n_z, n_points) — single slice
                        abund_z = _bilinear_interp_2d(
                            z_eval, jnp.full(n_z_err_int, obs_c), abund_mat,
                            z0, dz, nz, o0, do, no)
                        return simpson(abund_z * z_err_lik, x=z_eval)

                    lik_z_err = jax.vmap(_z_err_cluster_lik)(
                        z_all, obs_all, z_std_all, patch_all)

                    # Use z-error result where z_std >= threshold, simple otherwise
                    lik_final = jnp.where(has_z_err, lik_z_err, lik_simple)
                    log_lik_data = log_lik_data + jnp.sum(jnp.log(jnp.maximum(lik_final, 1e-300)))

        #Computes log lik of data if there are more observables than the selection observable

        elif self.cnc_params["data_lik_from_abundance"] == False:

            indices_other_obs = np.concatenate((indices_other_obs,indices_obs_select))
            self.indices_bc = indices_other_obs

        if len(indices_other_obs) > 0:

            # ── Cache per-cluster catalogue data (constant across MCMC iterations) ──
            if not hasattr(self, '_bc_cached'):
                idx_bc = np.asarray(indices_other_obs, dtype=int)
                n_bc = len(idx_bc)
                z_np = np.asarray(self.catalogue.catalogue["z"])[idx_bc]
                z_clusters = jnp.asarray(z_np)
                obs_data = {}
                for obs_name in self._bc_obs_list:
                    if obs_name in self.catalogue.catalogue:
                        vals = jnp.asarray(self.catalogue.catalogue[obs_name])[idx_bc]
                        has_mask = ~jnp.isnan(vals)
                        if obs_name in self._me_excluded:   # [mass-estimation pass]
                            has_mask = jnp.zeros_like(has_mask)
                        obs_data[obs_name] = (jnp.where(has_mask, vals, 0.), has_mask)
                    else:
                        n_bc = len(idx_bc)
                        obs_data[obs_name] = (jnp.zeros(n_bc), jnp.full(n_bc, False))
                obs_select_key = self.cnc_params["obs_select"]
                patch_clusters = jnp.asarray(
                    self.catalogue.catalogue_patch[obs_select_key])[idx_bc].astype(jnp.int32)
                _pc_np = np.asarray(patch_clusters)
                if _pc_np.size and (_pc_np.min() < 0 or _pc_np.max() >= self.n_patches):
                    raise ValueError(
                        f"catalogue_patch['{obs_select_key}'] holds patch indices outside "
                        f"[0, {self.n_patches}) for clusters in the backward-convolution set")
                skyfracs_arr = jnp.array(self.scal_rel_selection.skyfracs)
                skyfracs_clusters = skyfracs_arr[patch_clusters]
                # ── Pattern groups: cluster indices per availability pattern per 2D+ set ──
                pattern_groups = {}
                for s_idx, obs_names_s in enumerate(self._bc_set_obs):
                    n_obs_s = len(obs_names_s)
                    if n_obs_s < 2:
                        continue
                    groups = {}
                    for c in range(n_bc):
                        present = tuple(k for k in range(n_obs_s)
                                        if bool(np.asarray(obs_data[obs_names_s[k]][1][c])))
                        groups.setdefault(present, []).append(c)
                    pattern_groups[s_idx] = {
                        pat: np.array(idxs, dtype=int) for pat, idxs in groups.items()
                    }

                # Pre-stack obs arrays (immutable across MCMC steps)
                _all_obs_vals = jnp.stack([obs_data[o][0] for o in self._bc_obs_list])
                _all_has_obs = jnp.stack([obs_data[o][1] for o in self._bc_obs_list])

                # Pre-build 1-layer observable arrays (immutable)
                n_1l = len(self._1layer_obs_list)
                if n_1l > 0:
                    _obs_vals_1l = jnp.stack([
                        jnp.asarray(self.catalogue.catalogue[o])[idx_bc]
                        for o in self._1layer_obs_list])
                    _has_obs_1l = jnp.stack([
                        (~jnp.isnan(jnp.asarray(self.catalogue.catalogue[o])[idx_bc]))
                        & (o not in self._me_excluded)   # [mass-estimation pass]
                        for o in self._1layer_obs_list])
                else:
                    _obs_vals_1l = jnp.zeros((1, n_bc))
                    _has_obs_1l = jnp.zeros((1, n_bc), dtype=jnp.bool_)

                # Pre-build pattern-loop index mappings:
                # for each (s_idx, pattern), store the obs indices into _bc_obs_list
                _pattern_obs_indices = {}
                for s_idx, obs_names_s in enumerate(self._bc_set_obs):
                    for pattern in pattern_groups.get(s_idx, {}):
                        sub_obs = [obs_names_s[k] for k in pattern]
                        _pattern_obs_indices[(s_idx, pattern)] = [
                            self._bc_obs_list.index(o) for o in sub_obs]

                self._bc_cached = {
                    'idx_bc': idx_bc,
                    'z_clusters': z_clusters,
                    'z_np': z_np,
                    'obs_data': obs_data,
                    'skyfracs_clusters': skyfracs_clusters,
                    'patch_clusters': patch_clusters,
                    'pattern_groups': pattern_groups,
                    'all_obs_vals': _all_obs_vals,
                    'all_has_obs': _all_has_obs,
                    'obs_vals_1l': _obs_vals_1l,
                    'has_obs_1l': _has_obs_1l,
                    'pattern_obs_indices': _pattern_obs_indices,
                }
            else:
                idx_bc = self._bc_cached['idx_bc']
                z_clusters = self._bc_cached['z_clusters']
                obs_data = self._bc_cached['obs_data']
                skyfracs_clusters = self._bc_cached['skyfracs_clusters']
                patch_clusters = self._bc_cached['patch_clusters']
                obs_select_key = self.cnc_params["obs_select"]
                pattern_groups = self._bc_cached['pattern_groups']

            n_bc = len(idx_bc)
            sr_sel = self.scaling_relations[obs_select_key]
            H0 = self.cosmology.background_cosmology.H0.value
            gamma = constants().gamma
            H0_jnp = jnp.float64(H0)
            D_CMB_jnp = jnp.float64(self.cosmology.D_CMB)
            gamma_jnp = jnp.float64(gamma)
            sigma_mass_prior = jnp.float64(self.cnc_params["sigma_mass_prior"])

            # Cutoff (for selection observable). [2026-08-28] the survey's own
            # get_cutoff is now the AUTHORITY (it can derive the threshold from
            # alternative truncation params, e.g. q_true_cutoff); the raw
            # "q_cutoff" dict read is only the fallback for surveys without
            # get_cutoff. For surveys whose get_cutoff returns params["q_cutoff"]
            # this is value-identical to the previous preference order.
            apply_cutoff_cfg = self.cnc_params["apply_obs_cutoff"]
            if apply_cutoff_cfg != False and apply_cutoff_cfg.get(str([obs_select_key]), False) == True:
                apply_cutoff = True
                if hasattr(sr_sel, 'get_cutoff'):
                    sr_sel.params = self.scal_rel_params  # keep the survey's view fresh
                    cutoff_val = jnp.float64(sr_sel.get_cutoff(layer=sr_sel.get_n_layers()-1))
                    # [q_mean_cutoff 2026-08-28] pre-scatter mass-floor threshold
                    # (survey's layer-0 cutoff, ln q-bar space; -inf when unset)
                    mean_cutoff_val = jnp.float64(sr_sel.get_cutoff(layer=0))
                else:
                    cutoff_val = jnp.float64(self.scal_rel_params.get("q_cutoff", 0.0))
                    mean_cutoff_val = jnp.float64(-jnp.inf)
            else:
                apply_cutoff = False
                cutoff_val = jnp.float64(-jnp.inf)
                mean_cutoff_val = jnp.float64(-jnp.inf)

            # Downsampled HMF grid
            hmf_matrix_ds = self.hmf_matrix[:,::self.cnc_params["downsample_hmf_bc"]]
            lnM0 = self.ln_M[::self.cnc_params["downsample_hmf_bc"]]
            lnM0_min = lnM0[0]
            lnM0_max = lnM0[-1]
            n_lnM0 = lnM0.shape[0]

            # ── Stage 1: Cosmo interpolation at cluster redshifts ──
            z_min_grid = self.redshift_vec[0]
            z_max_grid = self.redshift_vec[-1]
            n_z_grid = self.redshift_vec.shape[0]
            D_A_c, E_z_c, D_l_CMB_c, rho_c_c, hmf_z_c = self._interp_cosmo_jit(
                z_clusters, self.D_A, self.E_z, self.D_l_CMB, self.rho_c,
                hmf_matrix_ds, z_min_grid, z_max_grid, n_z_grid)

            # ── Stage 2: Mass range (with prefactors computed inside JIT) ──
            ref_sr_params = self.scal_rel_params

            n_p = self.n_patches
            ref_pref_sr = _tile_to_patches(sr_sel.get_prefactor_sr_params(ref_sr_params), n_p)
            ref_layer0_sr = _tile_to_patches(sr_sel.get_layer_sr_params(0, ref_sr_params), n_p)
            ref_layer1_sr = _tile_to_patches(sr_sel.get_layer_sr_params(1, ref_sr_params), n_p)
            ref_layer0_deriv_sr = _tile_to_patches(sr_sel.get_layer_deriv_sr_params(0, ref_sr_params), n_p)
            ref_layer1_deriv_sr = _tile_to_patches(sr_sel.get_layer_deriv_sr_params(1, ref_sr_params), n_p)
            ref_scatter_sigma = jnp.broadcast_to(
                jnp.float64(sr_sel.get_scatter_sigma(ref_sr_params)),
                (n_p,))
            n_points_dl = int(self.cnc_params["n_points_data_lik"])
            lnM_coarse = jnp.linspace(lnM0_min, lnM0_max, n_points_dl)
            obs_sel_vals = obs_data[obs_select_key][0]

            lnM_min, lnM_max = self._mass_range_with_pref_jit(
                obs_sel_vals,
                E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                H0_jnp, D_CMB_jnp, gamma_jnp, z_clusters,
                ref_pref_sr,
                ref_layer0_sr, ref_layer1_sr,
                ref_layer0_deriv_sr, ref_layer1_deriv_sr,
                ref_scatter_sigma, sigma_mass_prior,
                lnM0_min, lnM0_max, lnM_coarse,
                patch_clusters)

            # [mass-estimation pass] every cluster on the full mass range of the
            # mass function instead of the window around its selection observable
            if self._me_instance and bool(self.cnc_params.get("mass_estimation_full_range", False)):
                lnM_min = jnp.full_like(lnM_min, lnM0_min)
                lnM_max = jnp.full_like(lnM_max, lnM0_max)

            # ── Stage 3: All-in-one backward conv + combine + integrate (single JIT) ──
            # Use pre-stacked obs arrays (immutable, cached)
            all_obs_vals = self._bc_cached['all_obs_vals']
            all_has_obs = self._bc_cached['all_has_obs']

            # Per-observable SR params tiled to (n_patches, ...) for patch indexing
            # Reuse mass-range results for the selection observable to avoid redundant SR calls
            _sel_idx = self._bc_obs_list.index(obs_select_key) if obs_select_key in self._bc_obs_list else -1
            all_pref_sr = tuple(
                ref_pref_sr if i == _sel_idx else
                _tile_to_patches(self.scaling_relations[o].get_prefactor_sr_params(self.scal_rel_params), n_p)
                for i, o in enumerate(self._bc_obs_list))
            all_layer0_sr = tuple(
                ref_layer0_sr if i == _sel_idx else
                _tile_to_patches(self.scaling_relations[o].get_layer_sr_params(0, self.scal_rel_params), n_p)
                for i, o in enumerate(self._bc_obs_list))
            all_layer1_sr = tuple(
                ref_layer1_sr if i == _sel_idx else
                _tile_to_patches(self.scaling_relations[o].get_layer_sr_params(1, self.scal_rel_params), n_p)
                for i, o in enumerate(self._bc_obs_list))

            # Per-cluster SR params (vmapped over cluster axis, NOT tiled to patches)
            # These are (n_cat, ...) arrays sliced to bc clusters via idx_bc.
            # Uses identity-based caching: only re-slices arrays whose object identity
            # changed (e.g. beta_avg after update_beta_avg). Static arrays (shear radii,
            # tomo weights, etc.) are sliced once and reused.
            def _get_pc(o, k):
                sr = self.scaling_relations[o]
                if hasattr(sr, 'get_layer_sr_params_per_cluster'):
                    return sr.get_layer_sr_params_per_cluster(k, self.scal_rel_params)
                return ()

            if not hasattr(self, '_pc_slice_cache'):
                self._pc_slice_cache = {}

            def _get_pc_sliced(o, k):
                raw = _get_pc(o, k)
                if len(raw) == 0:
                    return ()
                cache_key = (o, k)
                cached = self._pc_slice_cache.get(cache_key)
                if cached is not None and len(cached[0]) == len(raw) and all(
                        p is cp for p, cp in zip(raw, cached[0])):
                    return cached[1]
                sliced = tuple(jnp.asarray(p)[idx_bc] for p in raw)
                self._pc_slice_cache[cache_key] = (raw, sliced)
                return sliced

            all_layer0_sr_pc = tuple(_get_pc_sliced(o, 0) for o in self._bc_obs_list)
            all_layer1_sr_pc = tuple(_get_pc_sliced(o, 1) for o in self._bc_obs_list)

            # Per-correlation-set: covariance matrices, cutoff config
            # Build cov as (n_bc, n_obs, n_obs) so each cluster sees its own
            # covariance matrix. For observables whose scatter is z-independent
            # (e.g. q_szifi, p_obs), get_cov returns a scalar and broadcasts
            # across the cluster axis; for shear_des_y3 layer 0, get_cov(z_cluster=...)
            # returns an (n_bc,) array via a simulation-calibrated z-dependent scatter.
            all_cov_layer0 = []
            all_cov_layer1 = []
            all_apply_cut_sets = []
            all_cut_val_sets = []
            all_meancut_val_sets = []   # [q_mean_cutoff 2026-08-28]
            # Per-cluster z passed through the standard NumPy idiom
            # other_params['zc'] — vectorised: scatter classes that depend on
            # z (e.g. a z-binned weak-lensing calibration) consume this as an (n_bc,)
            # numpy array; classes that don't ignore it.
            cov_other_params = {"zc": self._bc_cached['z_np']}

            # traced scaling-relation parameters (whole-evaluation trace): the same entries
            # assembled with jax.numpy (a NumPy array cannot hold traced values)
            _cov_traced = is_traced(*self.scal_rel_params.values())

            for obs_names in self._bc_set_obs:
                n_obs_s = len(obs_names)
                if _cov_traced:
                    def _cov_entry(i, j, layer, _names=obs_names):
                        c = self.scatter.get_cov(
                            observable1=_names[i], observable2=_names[j],
                            layer=layer, patch1=0, patch2=0,
                            other_params=cov_other_params)
                        return jnp.broadcast_to(jnp.asarray(c, dtype=jnp.float64), (n_bc,))
                    all_cov_layer0.append(jnp.stack(
                        [jnp.stack([_cov_entry(i, j, 0) for j in range(n_obs_s)], axis=-1)
                         for i in range(n_obs_s)], axis=-2))
                    all_cov_layer1.append(jnp.stack(
                        [jnp.stack([_cov_entry(i, j, 1) for j in range(n_obs_s)], axis=-1)
                         for i in range(n_obs_s)], axis=-2))
                else:
                    cov_l0_np = np.zeros((n_bc, n_obs_s, n_obs_s), dtype=np.float64)
                    cov_l1_np = np.zeros((n_bc, n_obs_s, n_obs_s), dtype=np.float64)
                    for i in range(n_obs_s):
                        for j in range(n_obs_s):
                            cov_l0_np[:, i, j] = self.scatter.get_cov(
                                observable1=obs_names[i], observable2=obs_names[j],
                                layer=0, patch1=0, patch2=0,
                                other_params=cov_other_params)
                            cov_l1_np[:, i, j] = self.scatter.get_cov(
                                observable1=obs_names[i], observable2=obs_names[j],
                                layer=1, patch1=0, patch2=0,
                                other_params=cov_other_params)
                    all_cov_layer0.append(jnp.asarray(cov_l0_np))
                    all_cov_layer1.append(jnp.asarray(cov_l1_np))

                # Cutoff: applied if selection observable is in this set
                set_has_cutoff = obs_select_key in obs_names
                all_apply_cut_sets.append(apply_cutoff and set_has_cutoff)
                all_cut_val_sets.append(
                    cutoff_val if set_has_cutoff else jnp.float64(-jnp.inf))
                # [q_mean_cutoff 2026-08-28] pre-scatter mass-floor threshold
                # (ln q-bar space), same per-set gating as the layer-1 cutoff
                all_meancut_val_sets.append(
                    mean_cutoff_val if set_has_cutoff else jnp.float64(-jnp.inf))

            all_cov_layer0 = tuple(all_cov_layer0)
            all_cov_layer1 = tuple(all_cov_layer1)
            all_apply_cut_sets = tuple(all_apply_cut_sets)
            all_cut_val_sets = tuple(all_cut_val_sets)
            all_meancut_val_sets = tuple(all_meancut_val_sets)

            # [mass-dep scatter 2026-08-29; generalised 2026-09-08] Per-cluster
            # layer-0 sigma(M, z) tables for the x-dep 1D backward conv:
            # (n_bc, n_ref) per set, evaluated on the abundance log-M grid (the
            # reference table the kernel interpolates onto each cluster's own
            # mass grid). Every 1-obs set whose observable declares x-dependent
            # layer-0 scatter gets a real table; every other set gets a
            # (n_bc, 1) dummy (its kernel ignores it at trace time).
            lnM_ref_sx = jnp.asarray(self.ln_M, dtype=jnp.float64)
            all_sigma_x = []
            for obs_names, _xdep_set in zip(self._bc_set_obs, self._bc_set_xdep):
                if _xdep_set:
                    sx = self.scatter.get_std_x(
                        observable1=obs_names[0], observable2=obs_names[0],
                        layer=0, lnM=np.asarray(self.ln_M, dtype=np.float64),
                        other_params={"zc": self._bc_cached['z_np'],
                                      "h": to_float(self.cosmology.cosmo_params["h"])})
                    sx = jnp.asarray(sx, dtype=jnp.float64)
                    assert sx.shape == (n_bc, len(self.ln_M)), (
                        f"get_std_x must return (n_bc, n_lnM); got {sx.shape}")
                    all_sigma_x.append(sx)
                elif self._bc_set_xdep2[len(all_sigma_x)] is not None:
                    # 2-observable x-dependent set: (n_bc, 2, n_ref). An observable that declares
                    # x-dependent scatter gets its table; the other one the constant width of
                    # its layer-0 covariance. The correlation coefficient of the two is that of
                    # the layer-0 covariance matrix (get_cov), taken as independent of the mass.
                    _s = len(all_sigma_x); _decl2 = self._bc_set_xdep2[_s]
                    _cov0 = np.asarray(all_cov_layer0[_s], dtype=np.float64)
                    _cov1 = np.asarray(all_cov_layer1[_s], dtype=np.float64)
                    if np.any(_cov1[:, 0, 1] != 0.) or np.any(_cov1[:, 1, 0] != 0.):
                        raise NotImplementedError(
                            "mass_dep_scatter=True: a 2-observable correlation set with x-dependent "
                            "layer-0 scatter requires a diagonal layer-1 covariance "
                            f"(observables {obs_names})")
                    _rows = []
                    for _j, _o in enumerate(obs_names):
                        if _decl2[_j]:
                            _sx = np.asarray(self.scatter.get_std_x(
                                observable1=_o, observable2=_o,
                                layer=0, lnM=np.asarray(self.ln_M, dtype=np.float64),
                                other_params={"zc": self._bc_cached['z_np'],
                                              "h": to_float(self.cosmology.cosmo_params["h"])}), dtype=np.float64)
                            assert _sx.shape == (n_bc, len(self.ln_M)), (
                                f"get_std_x must return (n_bc, n_lnM); got {_sx.shape}")
                        else:
                            _sx = np.sqrt(_cov0[:, _j, _j])[:, None] * np.ones((1, len(self.ln_M)))
                        _rows.append(_sx)
                    all_sigma_x.append(jnp.asarray(np.stack(_rows, axis=1)))
                else:
                    all_sigma_x.append(jnp.zeros((n_bc, 1), dtype=jnp.float64))
            all_sigma_x = tuple(all_sigma_x)

            bc_chunk = int(self.cnc_params.get("bc_chunk_size", 0))
            n_points_dl = int(self.cnc_params["n_points_data_lik"])
            # bc_cluster_threads = K > 1: the clusters go through the chunked path below in K
            # (or more, if bc_chunk_size is smaller) chunks, and the chunks run on concurrent
            # threads instead of one after the other. Same kernel per cluster.
            bc_threads = int(self.cnc_params.get("bc_cluster_threads", 1))
            if is_traced(self.hmf_matrix):
                bc_threads = 1
            if bc_threads > 1 and n_bc > 1:
                _per_thread = -(-n_bc // bc_threads)
                bc_chunk = _per_thread if bc_chunk <= 0 else min(bc_chunk, _per_thread)

            # Shared (non-per-cluster) args for all-in-one
            shared_args = (all_pref_sr, all_layer0_sr, all_layer1_sr,
                           all_cov_layer0, all_cov_layer1,
                           all_apply_cut_sets, all_cut_val_sets,
                           all_meancut_val_sets,   # [q_mean_cutoff 2026-08-28]
                           lnM0_min, lnM0_max, n_lnM0)
            # Per-cluster args (vmapped on axis 0)
            pc_args = (all_layer0_sr_pc, all_layer1_sr_pc)

            # 1-layer observable data (obs/has arrays are cached, SR params rebuilt)
            n_1l = len(self._1layer_obs_list)
            obs_vals_1l = self._bc_cached['obs_vals_1l']
            has_obs_1l = self._bc_cached['has_obs_1l']
            if n_1l > 0:
                pref_sr_1l = tuple(
                    _tile_to_patches(self.scaling_relations[o].get_prefactor_sr_params(
                        self.scal_rel_params), n_p)
                    for o in self._1layer_obs_list)
                l0_sr_1l = tuple(
                    _tile_to_patches(self.scaling_relations[o].get_layer_sr_params(
                        0, self.scal_rel_params), n_p)
                    for o in self._1layer_obs_list)
                l0_pc_1l = tuple(_get_pc_sliced(o, 0) for o in self._1layer_obs_list)
                cov_1l = tuple(
                    jnp.float64(self.scatter.get_cov(
                        observable1=o, observable2=o, layer=0, patch1=0, patch2=0))
                    for o in self._1layer_obs_list)
            else:
                pref_sr_1l = ()
                l0_sr_1l = ()
                l0_pc_1l = ()
                cov_1l = ()

            # ── Pattern-aware split-JIT: compute cpdfs for 2D+ sets ──
            # For each 2D+ correlation set, groups clusters by which observables
            # are present and dispatches the appropriate sub-dimensional JIT.
            # 1D sets get dummy arrays (computed inline by the all-in-one JIT).

            def _dispatch_2d_split(fwd_jit, conv_jit, mn, mx, set_obs,
                                   ez, da, dl, rc, zc,
                                   sub_pref_sr, sub_layer0_sr, sub_layer1_sr,
                                   sub_l0_pc, sub_l1_pc,
                                   sub_cov_l0, sub_cov_l1,
                                   sub_apply_cut, sub_cut_val, sub_mean_cut_val,
                                   patch_sub):
                """Run 2D split-JIT (forward + conv) for a cluster group.

                sub_cov_l0, sub_cov_l1 are (n_group, 2, 2) — per-cluster
                covariances for this pattern group. The conv_jit vmaps over
                the leading cluster axis.
                """
                (r0, r1, kc0, kc1, x_l0_0, x_l0_1,
                 x_lin_0_start, x_lin_1_start,
                 dx0_arr, dx1_arr) = fwd_jit(
                    mn, mx, set_obs, ez, da, dl, rc,
                    H0_jnp, D_CMB_jnp, gamma_jnp, zc,
                    sub_pref_sr, sub_layer0_sr, sub_layer1_sr,
                    sub_l0_pc, sub_l1_pc,
                    patch_sub)

                # Per-cluster 2x2 inverse + normalisation (layer 1)
                a1, b1, c1, d1 = (sub_cov_l1[:, 0, 0], sub_cov_l1[:, 0, 1],
                                  sub_cov_l1[:, 1, 0], sub_cov_l1[:, 1, 1])
                det1 = a1 * d1 - b1**2
                inv_cov1 = jnp.stack([
                    jnp.stack([d1, -b1], axis=-1),
                    jnp.stack([-b1, a1], axis=-1),
                ], axis=-2) / det1[:, None, None]
                norm1 = 1.0 / jnp.sqrt((2. * jnp.pi)**2 * det1)

                # Per-cluster 2x2 inverse + normalisation (layer 0)
                a0, b0, c0, d0 = (sub_cov_l0[:, 0, 0], sub_cov_l0[:, 0, 1],
                                  sub_cov_l0[:, 1, 0], sub_cov_l0[:, 1, 1])
                det0 = a0 * d0 - b0**2
                inv_cov0 = jnp.stack([
                    jnp.stack([d0, -b0], axis=-1),
                    jnp.stack([-b0, a0], axis=-1),
                ], axis=-2) / det0[:, None, None]
                norm0 = 1.0 / jnp.sqrt((2. * jnp.pi)**2 * det0)
                has_scatter = jnp.any(sub_cov_l0 != 0., axis=(1, 2))

                obs_val_0 = set_obs[:, 0]
                return conv_jit(
                    r0, r1, kc0, kc1, x_l0_0, x_l0_1,
                    x_lin_0_start, x_lin_1_start, dx0_arr, dx1_arr,
                    obs_val_0, inv_cov1, norm1, inv_cov0, norm0,
                    has_scatter, sub_apply_cut, sub_cut_val, sub_mean_cut_val)

            def _dispatch_2d_xdep(fwd_jit, conv_jit, mn, mx, set_obs,
                                  ez, da, dl, rc, zc,
                                  sub_pref_sr, sub_layer0_sr, sub_layer1_sr,
                                  sub_l0_pc, sub_l1_pc,
                                  sub_cov_l0, sub_cov_l1, sub_sigma_x,
                                  sub_apply_cut, sub_cut_val, sub_mean_cut_val,
                                  patch_sub):
                """2-observable set with x-dependent layer-0 scatter: forward stage, then the
                factorised second stage. sub_sigma_x: (n_group, 2, n_ref) width tables; the
                correlation coefficient is that of sub_cov_l0."""
                (r0, r1, kc0, kc1, x_l0_0, x_l0_1,
                 x_lin_0_start, x_lin_1_start,
                 dx0_arr, dx1_arr) = fwd_jit(
                    mn, mx, set_obs, ez, da, dl, rc,
                    H0_jnp, D_CMB_jnp, gamma_jnp, zc,
                    sub_pref_sr, sub_layer0_sr, sub_layer1_sr,
                    sub_l0_pc, sub_l1_pc,
                    patch_sub)
                rho = sub_cov_l0[:, 0, 1] / jnp.sqrt(sub_cov_l0[:, 0, 0] * sub_cov_l0[:, 1, 1])
                return conv_jit(
                    mn, mx, r0, r1, kc0, kc1, x_l0_0, x_l0_1,
                    x_lin_0_start, x_lin_1_start, dx0_arr, dx1_arr,
                    set_obs[:, 0], sub_cov_l1[:, 0, 0], sub_cov_l1[:, 1, 1], rho,
                    sub_sigma_x[:, 0, :], sub_sigma_x[:, 1, :], lnM_ref_sx,
                    sub_apply_cut, sub_cut_val, sub_mean_cut_val)

            def _compute_all_set_cpdfs(sl=None):
                """Compute pre_nd_cpdfs for all sets with pattern-aware dispatch.

                For each 2D+ correlation set, groups clusters by observable
                availability pattern and dispatches the appropriate sub-JIT
                (full 2D, 1D marginal, etc.).  1D sets get dummy arrays.
                """
                pre_nd_list = []
                n_cl = n_bc if sl is None else sl.stop - sl.start

                for s_idx in range(len(self._bc_set_obs)):
                    obs_names_s = self._bc_set_obs[s_idx]
                    n_obs_s = len(obs_names_s)

                    if n_obs_s < 2:
                        _sp = self._sparse_1d_set_jits.get(s_idx)
                        if _sp is None:
                            # 1D set: dummy (computed inline by all-in-one JIT)
                            pre_nd_list.append(jnp.zeros((n_cl, n_points_dl)))
                            continue
                        # sparse 1-observable set: only the clusters that have the observable
                        _sp_jit, _i_flat = _sp
                        _key = ('sparse_idx', s_idx)
                        if _key not in self._bc_cached:
                            self._bc_cached[_key] = np.where(np.asarray(all_has_obs[_i_flat]))[0]
                        ci_global = self._bc_cached[_key]
                        if sl is not None:
                            ci_g = ci_global[(ci_global >= sl.start) & (ci_global < sl.stop)]
                            ci_l = ci_g - sl.start
                        else:
                            ci_g = ci_global
                            ci_l = ci_global
                        cpdf_set = jnp.zeros((n_cl, n_points_dl))
                        if len(ci_g) > 0:
                            ci = jnp.array(ci_g)
                            cpdf_sub = _sp_jit(
                                lnM_min[ci], lnM_max[ci], all_obs_vals[_i_flat][ci],
                                E_z_c[ci], D_A_c[ci], D_l_CMB_c[ci], rho_c_c[ci],
                                H0_jnp, D_CMB_jnp, gamma_jnp, z_clusters[ci],
                                all_pref_sr[_i_flat], all_layer0_sr[_i_flat], all_layer1_sr[_i_flat],
                                tuple(p[ci] for p in all_layer0_sr_pc[_i_flat]),
                                tuple(p[ci] for p in all_layer1_sr_pc[_i_flat]),
                                all_cov_layer0[s_idx][ci], all_cov_layer1[s_idx][ci],
                                all_apply_cut_sets[s_idx], all_cut_val_sets[s_idx],
                                all_meancut_val_sets[s_idx],
                                patch_clusters[ci], all_sigma_x[s_idx][ci], lnM_ref_sx)
                            cpdf_set = cpdf_set.at[jnp.array(ci_l)].set(cpdf_sub)
                        pre_nd_list.append(cpdf_set)
                        continue

                    # 2D+ set: pattern-aware dispatch
                    cpdf_set = jnp.zeros((n_cl, n_points_dl))
                    idx_flat = self._2d_core_obs_indices[s_idx]

                    for pattern, ci_global in pattern_groups.get(s_idx, {}).items():
                        n_sub = len(pattern)
                        if n_sub == 0:
                            continue

                        # Intersect with chunk slice
                        if sl is not None:
                            mask = (ci_global >= sl.start) & (ci_global < sl.stop)
                            ci_g = ci_global[mask]
                            if len(ci_g) == 0:
                                continue
                            ci_l = ci_g - sl.start
                        else:
                            ci_g = ci_global
                            ci_l = ci_global
                        ci_g_jnp = jnp.array(ci_g)
                        ci_l_jnp = jnp.array(ci_l)

                        # Gather per-cluster quantities
                        mn = lnM_min[ci_g_jnp]
                        mx = lnM_max[ci_g_jnp]
                        ez = E_z_c[ci_g_jnp]
                        da = D_A_c[ci_g_jnp]
                        dl = D_l_CMB_c[ci_g_jnp]
                        rc = rho_c_c[ci_g_jnp]

                        # Use cached obs-index mapping instead of rebuilding SR params
                        obs_idxs = self._bc_cached['pattern_obs_indices'][(s_idx, pattern)]
                        sub_obs = [self._bc_obs_list[i] for i in obs_idxs]

                        # Index into already-computed SR params (no redundant SR calls)
                        sub_pref_sr = tuple(all_pref_sr[i] for i in obs_idxs)
                        sub_layer0_sr = tuple(all_layer0_sr[i] for i in obs_idxs)
                        sub_layer1_sr = tuple(all_layer1_sr[i] for i in obs_idxs)

                        # Per-cluster patch indices for this group
                        patch_sub = patch_clusters[ci_g_jnp]

                        # Covariance submatrix, per-cluster:
                        # all_cov_layer{0,1}[s_idx] has shape (n_bc, n_obs_s, n_obs_s).
                        # Restrict to this group's clusters and to the sub-pattern's
                        # observables → (n_g, n_sub, n_sub).
                        si = jnp.array(list(pattern))
                        sub_cov_l0 = all_cov_layer0[s_idx][ci_g_jnp][:, si][:, :, si]
                        sub_cov_l1 = all_cov_layer1[s_idx][ci_g_jnp][:, si][:, :, si]

                        # Cutoff: apply only if selection obs is first in sub-pattern
                        sel_at_0 = (len(sub_obs) > 0
                                    and sub_obs[0] == obs_select_key)
                        sub_apply_cut = (apply_cutoff and sel_at_0)
                        sub_cut_val = (cutoff_val if sel_at_0
                                       else jnp.float64(-jnp.inf))
                        # [q_mean_cutoff 2026-08-28] same gating as sub_cut_val
                        sub_mean_cut = (mean_cutoff_val if sel_at_0
                                        else jnp.float64(-jnp.inf))

                        jit_info = self._sub_bc_jits.get((s_idx, pattern))
                        if jit_info is None:
                            continue

                        if jit_info['type'] == '2d_split':
                            set_obs = jnp.stack(
                                [obs_data[sub_obs[j]][0][ci_g_jnp]
                                 for j in range(2)], axis=1)
                            zc = z_clusters[ci_g_jnp]
                            # Per-cluster data: index into already-computed arrays
                            sub_l0_pc = tuple(
                                tuple(p[ci_g_jnp] for p in all_layer0_sr_pc[i])
                                for i in obs_idxs)
                            sub_l1_pc = tuple(
                                tuple(p[ci_g_jnp] for p in all_layer1_sr_pc[i])
                                for i in obs_idxs)
                            cpdf_sub = _dispatch_2d_split(
                                jit_info['fwd_jit'], jit_info['conv_jit'],
                                mn, mx, set_obs, ez, da, dl, rc, zc,
                                sub_pref_sr, sub_layer0_sr, sub_layer1_sr,
                                sub_l0_pc, sub_l1_pc,
                                sub_cov_l0, sub_cov_l1,
                                sub_apply_cut, sub_cut_val, sub_mean_cut,
                                patch_sub)
                        elif jit_info['type'] == '2d_xdep':
                            set_obs = jnp.stack(
                                [obs_data[sub_obs[j]][0][ci_g_jnp]
                                 for j in range(2)], axis=1)
                            zc = z_clusters[ci_g_jnp]
                            sub_l0_pc = tuple(
                                tuple(p[ci_g_jnp] for p in all_layer0_sr_pc[i])
                                for i in obs_idxs)
                            sub_l1_pc = tuple(
                                tuple(p[ci_g_jnp] for p in all_layer1_sr_pc[i])
                                for i in obs_idxs)
                            cpdf_sub = _dispatch_2d_xdep(
                                jit_info['fwd_jit'], jit_info['conv_jit'],
                                mn, mx, set_obs, ez, da, dl, rc, zc,
                                sub_pref_sr, sub_layer0_sr, sub_layer1_sr,
                                sub_l0_pc, sub_l1_pc,
                                sub_cov_l0, sub_cov_l1, all_sigma_x[s_idx][ci_g_jnp],
                                sub_apply_cut, sub_cut_val, sub_mean_cut,
                                patch_sub)
                        elif jit_info['type'] in ('generic', 'generic_xdep'):
                            set_obs = jnp.stack(
                                [obs_data[sub_obs[j]][0][ci_g_jnp]
                                 for j in range(n_sub)], axis=1)
                            zc = z_clusters[ci_g_jnp]
                            _extra = ((all_sigma_x[s_idx][ci_g_jnp][:, pattern[0], :], lnM_ref_sx)
                                      if jit_info['type'] == 'generic_xdep' else ())
                            cpdf_sub = jit_info['jit_fn'](
                                mn, mx, set_obs, ez, da, dl, rc,
                                H0_jnp, D_CMB_jnp, gamma_jnp, zc,
                                sub_pref_sr, sub_layer0_sr, sub_layer1_sr,
                                sub_cov_l0, sub_cov_l1,
                                sub_apply_cut, sub_cut_val, sub_mean_cut,
                                patch_sub, *_extra)
                        else:
                            continue

                        cpdf_set = cpdf_set.at[ci_l_jnp].set(cpdf_sub)

                    pre_nd_list.append(cpdf_set)

                return tuple(pre_nd_list)

            if bc_chunk <= 0 or n_bc <= bc_chunk:
                # Full vmap: all clusters at once
                pre_nd_cpdfs = _compute_all_set_cpdfs()
                log_liks, cpdf_with_hmf, lnM_grid = self._allinone_bc_jit(
                    lnM_min, lnM_max, all_obs_vals, all_has_obs,
                    hmf_z_c, skyfracs_clusters,
                    E_z_c, D_A_c, D_l_CMB_c, rho_c_c,
                    H0_jnp, D_CMB_jnp, gamma_jnp, z_clusters,
                    shared_args[0], shared_args[1], shared_args[2],  # pref_sr, l0_sr, l1_sr
                    *pc_args,  # per-cluster L0, L1
                    *shared_args[3:],  # cov, cutoff, lnM bounds
                    patch_clusters,
                    obs_vals_1l, has_obs_1l,
                    pref_sr_1l, l0_sr_1l, l0_pc_1l, cov_1l,
                    pre_nd_cpdfs,
                    all_sigma_x, lnM_ref_sx)
            else:
                # Chunked: process bc_chunk clusters at a time
                def _one_chunk(c_start):
                    c_end = min(c_start + bc_chunk, n_bc)
                    sl = slice(c_start, c_end)
                    pre_nd_chunk = _compute_all_set_cpdfs(sl)
                    # Slice per-cluster args. FIX (2026-06-26): use tree_map so EVERY per-cluster
                    # leaf is sliced regardless of nesting depth. The old `p[sl] for p in pc_tuple`
                    # sliced only one level, so the nested per-observable tuples in all_layer0_sr_pc
                    # had their per-cluster arrays left at full N -> vmap size mismatch (chunk vs N)
                    # whenever bc_chunk_size < N. Latent: never triggered when N <= bc_chunk_size.
                    pc_args_sl = jax.tree_util.tree_map(lambda a: a[sl], pc_args)
                    # Slice per-cluster cov (cov is per-set, each (n_bc, n_obs, n_obs))
                    cov_l0_sl = tuple(c[sl] for c in shared_args[3])
                    cov_l1_sl = tuple(c[sl] for c in shared_args[4])
                    # Slice 1-layer per-cluster data (always slice, even dummy arrays)
                    obs_1l_sl = obs_vals_1l[:, sl]
                    has_1l_sl = has_obs_1l[:, sl]
                    l0_pc_1l_sl = jax.tree_util.tree_map(lambda a: a[sl], l0_pc_1l)
                    ll, cw, lm = self._allinone_bc_jit(
                        lnM_min[sl], lnM_max[sl],
                        all_obs_vals[:, sl], all_has_obs[:, sl],
                        hmf_z_c[sl], skyfracs_clusters[sl],
                        E_z_c[sl], D_A_c[sl], D_l_CMB_c[sl], rho_c_c[sl],
                        H0_jnp, D_CMB_jnp, gamma_jnp, z_clusters[sl],
                        shared_args[0], shared_args[1], shared_args[2],
                        *pc_args_sl,
                        cov_l0_sl, cov_l1_sl,
                        *shared_args[5:],
                        patch_clusters[sl],
                        obs_1l_sl, has_1l_sl,
                        pref_sr_1l, l0_sr_1l, l0_pc_1l_sl, cov_1l,
                        pre_nd_chunk,
                        tuple(s[sl] for s in all_sigma_x), lnM_ref_sx)
                    if bc_threads > 1:
                        ll.block_until_ready()
                    return ll, cw, lm

                _starts = list(range(0, n_bc, bc_chunk))
                if bc_threads > 1 and len(_starts) > 1:
                    if getattr(self, "_bc_pool_size", None) != bc_threads:
                        from concurrent.futures import ThreadPoolExecutor
                        self._bc_pool = ThreadPoolExecutor(max_workers=bc_threads)
                        self._bc_pool_size = bc_threads
                    _chunks = list(self._bc_pool.map(_one_chunk, _starts))
                else:
                    _chunks = [_one_chunk(c) for c in _starts]
                log_liks = jnp.concatenate([c[0] for c in _chunks])
                cpdf_with_hmf = jnp.concatenate([c[1] for c in _chunks])
                lnM_grid = jnp.concatenate([c[2] for c in _chunks])

            log_lik_data_rank = jnp.sum(log_liks)

            # Per-cluster backward-conv log-likelihoods (one entry per cluster; sum == log_lik_data_rank).
            # Exposed for diagnostics and chunking-correctness checks (no cluster dropped across chunks).
            self.bc_log_lik_per_cluster = log_liks

            # Store cpdf and lnM arrays for stacked likelihood
            self.bc_cpdf_array = cpdf_with_hmf
            self.bc_lnM_array = lnM_grid
            self.bc_cluster_indices = idx_bc
            self.bc_z_clusters = z_clusters

            # Mass estimates if requested
            if self.cnc_params["get_masses"] == True:
                norms = jax.vmap(lambda c, m: simpson(c, x=m))(cpdf_with_hmf, lnM_grid)
                lnM_means = jax.vmap(lambda c, m, n: simpson(m * c, x=m) / n)(cpdf_with_hmf, lnM_grid, norms)
                lnM_stds = jax.vmap(lambda c, m, n, mu: jnp.sqrt(simpson(m**2 * c, x=m) / n - mu**2))(
                    cpdf_with_hmf, lnM_grid, norms, lnM_means)
                self.bc_lnM_means = lnM_means
                self.bc_lnM_stds = lnM_stds

            log_lik_data = log_lik_data + log_lik_data_rank

        return log_lik_data

    def _build_stacked_wrapper(self, stacked_observable, stacked_kernel,
                                n_mfn_pc, n_l0_pc, n_pref,
                                n_layers_stacked, n_points_stacked,
                                compute_stacked_cov, sigma_scatter_min,
                                compute_full_cov=False):
        """Build a jit(vmap(_stacked_one)) wrapper for one stacked observable.

        All per-MCMC-step values are passed as arguments (not closure) so
        JAX's compile cache hits across iterations. The wrapper is cached
        on self._stacked_wrappers keyed by observable + shape ints.

        Pytree args:
          - per_cluster_mfn (tuple of (n_st, ...))            in_axes=0
          - per_cluster_l0  (tuple of (n_st, ...))            in_axes=0
          - pref            (tuple of (n_st, ...))            in_axes=0
          - shared_layer0_patched, shared_mean_fn_patched
            (tuples of (n_patches, ...))                       in_axes=None
          - scatter_sigma_per_cluster ((n_st,))                in_axes=0
        Static-to-trace Python values (n_layers_stacked, n_points_stacked,
        compute_stacked_cov, sigma_scatter_min) are closure-captured -- they
        are part of the cache key, so a new wrapper is built whenever any
        of them changes.
        """
        def _stacked_one(cpdf_wh, lnM, patch_idx_c,
                          mfn_pc_tuple, l0_pc_tuple, pref_tuple,
                          layer0_sr_patched, mean_fn_sr_shared_patched,
                          scatter_sigma_c, sigma_x_c, lnM_ref):
            l0_shared = tuple(p[patch_idx_c] for p in layer0_sr_patched)
            mfn_shared = tuple(p[patch_idx_c]
                                for p in mean_fn_sr_shared_patched)

            layer0_args = pref_tuple + l0_shared + l0_pc_tuple
            mean_pref_args = pref_tuple
            mean_sr_args = mfn_pc_tuple + mfn_shared
            return stacked_kernel(cpdf_wh, lnM,
                                   layer0_args, mean_pref_args, mean_sr_args,
                                   scatter_sigma_c, sigma_scatter_min,
                                   n_points_stacked, compute_stacked_cov,
                                   n_layers_stacked, compute_full_cov,
                                   sigma_x_c, lnM_ref)

        # JAX vmap with in_axes=0 on a tuple pytree applies axis 0 to every
        # leaf; in_axes=None broadcasts the whole pytree. scatter_sigma_c is
        # now per-cluster (axis 0), enabling the stacked kernel to use the
        # full per-cluster scatter model. The orchestrator builds the per-
        # cluster σ via the established `self.scatter.get_cov(..., other_params=
        # {"zc": z_st})` interface — same pattern as cosmocnc's stacked loop.
        # For observables whose σ is z-independent, get_cov returns a scalar
        # which the orchestrator broadcasts to (n_st,); for z-dependent ones
        # (e.g. shear_des_y3), it returns the vector natively.
        # sigma_x_c: per-cluster row of the x-dependent scatter table
        # ((n_st, n_ref); a (n_st, 1) dummy when the kernel is stationary),
        # lnM_ref: its shared mass grid.
        in_axes = (0, 0, 0, 0, 0, 0, None, None, 0, 0, None)
        return jax.jit(jax.vmap(_stacked_one, in_axes=in_axes))

    #Computes the stacked likelihood. Must be called after the unbinned likelihood has been computed.

    def get_log_lik_stacked(self):

        log_lik = 0.

        H0 = self.cosmology.background_cosmology.H0.value
        gamma_const = constants().gamma
        compute_stacked_cov = bool(self.cnc_params["compute_stacked_cov"])
        # Gated full covariance (default off → hot MCMC path byte-identical).
        # When on, the stacked kernel additionally returns the FULL Σ across
        # vector components — i.e. the coherent WL-mass-scatter correlation that
        # the diagonal `stacked_variance` collapses away — which is exposed as
        # self.stacked_covariance and used (full-matrix inverse) in the stacked
        # χ². See build_stacked_kernel for the covariance construction.
        compute_full_cov = bool(self.cnc_params.get("stacked_full_cov", False))

        self.stacked_model = {}
        self.stacked_variance = {}
        self.stacked_covariance = {}

        sigma_scatter_min = jnp.float64(self.cnc_params["sigma_scatter_min"])
        n_points_stacked = int(self.cnc_params["n_points"])

        # Wrappers (jit(vmap(_stacked_one))) are cached per stacked observable.
        # Without caching, JAX retraces every MCMC step because the closure
        # captures arrays whose identity changes with scal_rel_params, which
        # blows the steady-state budget (measured ~1.7 s/step before this).
        if not hasattr(self, "_stacked_wrappers"):
            self._stacked_wrappers = {}

        # Build index map once (Python, outside JIT) using numpy to avoid GPU syncs
        bc_indices_np = np.asarray(self.bc_cluster_indices)
        bc_idx_map = {int(bc_indices_np[pos]): pos for pos in range(len(bc_indices_np))}

        for stacked_data_label in self.stacked_data_labels:

            stacked_observable = self.catalogue.stacked_data[stacked_data_label]["observable"]
            stacked_cluster_indices = self.catalogue.stacked_data[stacked_data_label]["cluster_index"]
            # Cache stacked data as JAX arrays (constant across iterations)
            _cache_key = "_stacked_jax_" + stacked_data_label
            if not hasattr(self, _cache_key):
                setattr(self, _cache_key, {
                    "data_vec": jnp.asarray(self.catalogue.stacked_data[stacked_data_label]["data_vec"]),
                    "inv_cov": jnp.asarray(self.catalogue.stacked_data[stacked_data_label]["inv_cov"]),
                })
            stacked_obs_vec = getattr(self, _cache_key)["data_vec"]
            stacked_inv_cov = getattr(self, _cache_key)["inv_cov"]
            n_clusters = len(stacked_cluster_indices)

            # Determine n_layers_stacked from scaling relation (static per observable)
            stacked_sr = self.scaling_relations.get(stacked_observable)
            if stacked_sr is not None and hasattr(stacked_sr, 'get_n_layers_stacked'):
                n_layers_stacked = int(stacked_sr.get_n_layers_stacked())
            else:
                n_layers_stacked = 1

            # Map stacked cluster indices to bc array positions (Python)
            st_indices_np = np.asarray(stacked_cluster_indices)
            st_positions = jnp.array([bc_idx_map[int(st_indices_np[k])] for k in range(len(st_indices_np))])

            # Gather cpdf/lnM/z for stacked clusters
            cpdf_st = self.bc_cpdf_array[st_positions]
            lnM_st = self.bc_lnM_array[st_positions]
            z_st = self.bc_z_clusters[st_positions]

            # ── Generic stacked likelihood using factory-built kernel ──
            stacked_kernel = self._stacked_kernels.get(stacked_observable)
            if stacked_kernel is None:
                self.logger.warning(f"No stacked kernel for {stacked_observable}, skipping")
                continue

            # Interpolate cosmology at stacked cluster redshifts. The "z" entry
            # is the per-cluster redshift itself (passed-through prefactor for
            # observables like shear_des_y3 whose layer 0 needs z_cluster).
            cosmo_at_st = {
                "E_z": jax.vmap(lambda z: jnp.interp(z, self.redshift_vec, self.E_z))(z_st),
                "H0": jnp.float64(H0),
                "D_A": jax.vmap(lambda z: jnp.interp(z, self.redshift_vec, self.D_A))(z_st),
                "D_CMB": jnp.float64(self.cosmology.D_CMB),
                "D_l_CMB": jax.vmap(lambda z: jnp.interp(z, self.redshift_vec, self.D_l_CMB))(z_st),
                "rho_c": jax.vmap(lambda z: jnp.interp(z, self.redshift_vec, self.rho_c))(z_st),
                "gamma": jnp.float64(gamma_const),
                "z": z_st,
            }

            # Compute prefactors for stacked observable
            pref_fn = stacked_sr.get_prefactor_fn()
            pref_vmap_axes = stacked_sr.get_prefactor_vmap_axes()
            pref_args = stacked_sr.get_prefactor_args(cosmo_at_st, self.scal_rel_params)
            pref_vmap = jax.vmap(pref_fn, in_axes=pref_vmap_axes)
            pref_st = pref_vmap(*pref_args)

            # Layer 0 SR params — tiled to (n_patches, ...) for patch indexing
            n_p = self.n_patches
            layer0_sr_patched = _tile_to_patches(
                stacked_sr.get_layer_sr_params(0, self.scal_rel_params), n_p)
            # Mean-fn SR args are split into a shared block (closure-captured,
            # tiled per patch) and a per-cluster block (sliced by
            # `stacked_cluster_indices` and passed via vmap in_axes=0).
            # The mean_fn signature concatenates them: (..., *per_cluster_args,
            # *shared_args, ...). See a survey file's stacked mean_fn for the
            # contract.
            mean_fn_sr_shared_patched = _tile_to_patches(
                stacked_sr.get_mean_fn_sr_params(self.scal_rel_params), n_p)

            st_idx_jax = jnp.asarray(stacked_cluster_indices)

            # Per-cluster scatter σ for the stacked kernel. Mirrors the cosmocnc
            # NumPy pattern: the SR's `scatter.get_cov(obs, obs, layer=0,
            # other_params={"zc": zc})` is the established generic interface and
            # already returns a vector when σ is z-dependent (e.g. shear_des_y3
            # via np.interp on s_wl_0..3) or a scalar otherwise (q_szifi,
            # p_obs). We broadcast the scalar case to (n_clusters,) so the
            # vmap'd kernel always sees a per-cluster scalar — no observable-
            # specific dispatch in the core.
            zc_st_np = np.asarray(z_st)
            cov_per_cluster_np = np.asarray(self.scatter.get_cov(
                observable1=stacked_observable,
                observable2=stacked_observable,
                layer=0,
                other_params={"zc": zc_st_np},
            ), dtype=np.float64)
            scatter_sigma_per_cluster = jnp.asarray(
                np.sqrt(np.broadcast_to(cov_per_cluster_np, (n_clusters,))),
                dtype=jnp.float64)

            # x-dependent layer-0 scatter: the (n_st, n_ref) table sigma(lnM, z_cluster)
            # on the abundance log-M grid, from the same scatter.get_std_x call as the
            # per-cluster backward convolution; a dummy otherwise (ignored at trace time).
            lnM_ref_st = jnp.asarray(self.ln_M, dtype=jnp.float64)
            if self._stacked_xdep.get(stacked_observable, False) and n_layers_stacked > 1:
                sigma_x_st = jnp.asarray(self.scatter.get_std_x(
                    observable1=stacked_observable, observable2=stacked_observable,
                    layer=0, lnM=np.asarray(self.ln_M, dtype=np.float64),
                    other_params={"zc": zc_st_np,
                                  "h": to_float(self.cosmology.cosmo_params["h"])}),
                    dtype=jnp.float64)
                assert sigma_x_st.shape == (n_clusters, len(self.ln_M)), (
                    f"get_std_x must return (n_stacked, n_lnM); got {sigma_x_st.shape}")
            else:
                sigma_x_st = jnp.zeros((n_clusters, 1), dtype=jnp.float64)

            if hasattr(stacked_sr, "get_mean_fn_sr_params_per_cluster"):
                _mfn_pc_full = stacked_sr.get_mean_fn_sr_params_per_cluster(
                    self.scal_rel_params)
                mean_fn_sr_per_cluster = tuple(
                    p[st_idx_jax] for p in _mfn_pc_full)
            else:
                mean_fn_sr_per_cluster = ()

            # Layer-0 per-cluster SR params (only used when n_layers_stacked > 1).
            # These were silently dropped before (fixed 2026-05-20).
            if (n_layers_stacked > 1
                    and hasattr(stacked_sr, "get_layer_sr_params_per_cluster")):
                _l0_pc_full = stacked_sr.get_layer_sr_params_per_cluster(
                    0, self.scal_rel_params)
                layer0_sr_per_cluster = tuple(
                    p[st_idx_jax] for p in _l0_pc_full)
            else:
                layer0_sr_per_cluster = ()

            n_mfn_pc = len(mean_fn_sr_per_cluster)
            n_l0_pc = len(layer0_sr_per_cluster)

            # Per-cluster patch indices for stacked observable
            if stacked_observable in self.catalogue.catalogue_patch:
                patch_st = jnp.asarray(
                    self.catalogue.catalogue_patch[stacked_observable]
                )[jnp.asarray(stacked_cluster_indices)].astype(jnp.int32)
            else:
                patch_st = jnp.zeros(n_clusters, dtype=jnp.int32)

            pref_st_flat = pref_st if isinstance(pref_st, tuple) else (pref_st,)
            n_pref = len(pref_st_flat)

            # Build the JIT'd vmap wrapper for this observable once and cache it.
            # Per-step values (per-cluster arrays AND closure-replaced shared
            # patched arrays) are passed as args, so the cache key is
            # the stable abstract signature (shapes + dtypes). Per-MCMC
            # parameter updates change array CONTENT but not signature, so the
            # compiled XLA program is reused.
            wrapper_key = (stacked_observable, n_mfn_pc, n_l0_pc, n_pref,
                           n_layers_stacked, n_points_stacked,
                           compute_stacked_cov, compute_full_cov,
                           bool(self._stacked_xdep.get(stacked_observable, False)),
                           int(self.cnc_params.get("stacked_xdep_src_bin", 1)))
            wrapper = self._stacked_wrappers.get(wrapper_key)
            if wrapper is None:
                wrapper = self._build_stacked_wrapper(
                    stacked_observable, stacked_kernel,
                    n_mfn_pc, n_l0_pc, n_pref,
                    n_layers_stacked, n_points_stacked, compute_stacked_cov,
                    sigma_scatter_min, compute_full_cov)
                self._stacked_wrappers[wrapper_key] = wrapper

            # Flag-gated return arity: 2-tuple (mean, var) by default; 3-tuple
            # (mean, var, cov) when the full covariance is requested.
            if compute_full_cov:
                obs_means, obs_vars, obs_covs = wrapper(
                    cpdf_st, lnM_st, patch_st,
                    mean_fn_sr_per_cluster, layer0_sr_per_cluster, pref_st_flat,
                    layer0_sr_patched, mean_fn_sr_shared_patched,
                    scatter_sigma_per_cluster, sigma_x_st, lnM_ref_st)
            else:
                obs_means, obs_vars = wrapper(
                    cpdf_st, lnM_st, patch_st,
                    mean_fn_sr_per_cluster, layer0_sr_per_cluster, pref_st_flat,
                    layer0_sr_patched, mean_fn_sr_shared_patched,
                    scatter_sigma_per_cluster, sigma_x_st, lnM_ref_st)

            # Per-cluster predictions (shape (n_stacked_clusters, *obs_shape))
            # are saved so external diagnostics can stratify the stacked
            # residual by cluster z / q / patch without re-deriving them.
            # Aggregated quantities (stacked_model, stacked_variance) are
            # already exposed below.
            if not hasattr(self, "stacked_per_cluster_model"):
                self.stacked_per_cluster_model = {}
                self.stacked_per_cluster_variance = {}
                self.stacked_cluster_indices = {}
                self.stacked_cluster_z = {}
            self.stacked_per_cluster_model[stacked_data_label] = obs_means
            self.stacked_per_cluster_variance[stacked_data_label] = obs_vars
            self.stacked_cluster_indices[stacked_data_label] = np.asarray(
                stacked_cluster_indices)
            self.stacked_cluster_z[stacked_data_label] = np.asarray(z_st)
            # Per-cluster full covariance across the observable's components, only when
            # the full covariance is requested (stacked_full_cov); lets diagnostics form
            # the covariance of the stack of any subset of the clusters.
            if not hasattr(self, "stacked_per_cluster_covariance"):
                self.stacked_per_cluster_covariance = {}
            if compute_full_cov:
                self.stacked_per_cluster_covariance[stacked_data_label] = obs_covs
            else:
                self.stacked_per_cluster_covariance.pop(stacked_data_label, None)

            # Aggregate
            stacked_model_vec = jnp.sum(obs_means, axis=0) / n_clusters
            stacked_var_vec = jnp.sum(obs_vars, axis=0) / n_clusters**2

            if compute_full_cov:
                # Full Σ of the stacked MEAN: per-cluster covariances add
                # (clusters independent) and the mean scales by 1/N². The
                # diagonal of this matrix equals stacked_var_vec by construction.
                stacked_cov_mat = jnp.atleast_2d(
                    jnp.sum(obs_covs, axis=0) / n_clusters**2)
                stacked_inv_cov = jnp.linalg.inv(stacked_cov_mat)
            elif compute_stacked_cov:
                if stacked_var_vec.ndim == 0 or stacked_var_vec.size == 1:
                    # 1x1 matrix so jnp.dot promotion gives a 0-D log-lik below.
                    stacked_inv_cov = (1. / stacked_var_vec.ravel()[0]
                                        ).reshape((1, 1))
                else:
                    stacked_inv_cov = jnp.linalg.inv(jnp.diag(stacked_var_vec))

            # Promote scalar observables to (1,) so dot(res, dot(inv_cov, res))
            # collapses to 0-D regardless of vector vs scalar observable.
            res = jnp.atleast_1d(stacked_obs_vec - stacked_model_vec)
            inv_cov_use = jnp.atleast_2d(stacked_inv_cov)

            self.stacked_model[stacked_data_label] = stacked_model_vec
            self.stacked_variance[stacked_data_label] = stacked_var_vec
            if compute_full_cov:
                self.stacked_covariance[stacked_data_label] = stacked_cov_mat

            log_lik = log_lik - 0.5 * jnp.dot(res, jnp.dot(inv_cov_use, res))

        return log_lik

    #Retrieve cluster mean log masses

    def _mass_estimation_sets(self):
        """Correlation sets used for the mass estimates: observables_mass_estimation,
        or the likelihood's own sets when it is None. Each set must be one of the
        correlation sets of "observables"."""
        obs = [list(s) for s in self.cnc_params["observables"]]
        me = self.cnc_params.get("observables_mass_estimation", None)
        if me is None:
            return obs
        if len(me) == 0 or not all(isinstance(s, (list, tuple)) for s in me):
            raise ValueError(
                "observables_mass_estimation must be None or a list of correlation sets "
                f"(a list of lists of observable names); got {me}")
        me = [list(s) for s in me]
        for s in me:
            if s not in obs:
                raise ValueError(
                    f"observables_mass_estimation: {s} is not one of the correlation sets of "
                    f"'observables' ({obs}); the mass estimates use a subset of those sets")
        return me

    def _mass_estimation_is_dedicated(self):
        """True if the mass estimates need their own pass, i.e. if any of the
        mass-estimation settings differs from the likelihood's."""
        obs = [list(s) for s in self.cnc_params["observables"]]
        me = self._mass_estimation_sets()
        same_sets = (len(me) == len(obs)) and all(s in me for s in obs)
        return ((not same_sets)
                or self.cnc_params.get("n_points_mass_estimation", None) is not None
                or bool(self.cnc_params.get("mass_estimation_full_range", False)))

    def get_masses(self):
        """Mass estimates of the clusters, from their mass posteriors.

        Default settings (observables_mass_estimation None or equal to observables,
        n_points_mass_estimation None, mass_estimation_full_range False): mean and
        standard deviation of ln M from the posteriors of the last likelihood
        evaluation (cluster_lnM, cluster_lnM_std, in the order of bc_cluster_indices).

        Otherwise a dedicated pass is run at the current parameters, on an internal
        instance built once, so that the likelihood evaluation itself is not changed:
          - the posterior of each cluster is the product of the factors of the
            correlation sets in observables_mass_estimation and the mass function;
          - if the selection observable is not in observables_mass_estimation, its
            factor is replaced by the detection probability, P(obs_select_min <
            observed < obs_select_max | M), with the same scatter and cutoffs as in
            the likelihood, and a cluster that has none of the other observables of
            observables_mass_estimation gets no estimate (NaN);
          - n_points_mass_estimation mass points (default n_points_data_lik);
          - mass_estimation_full_range True: the grid spans the full mass range of
            the mass function instead of the window around the selection observable.
        Results, all in CATALOGUE order, NaN where there is no estimate:
          mass_posterior_lnM  (n_clusters, n_points)  ln M grid of each cluster
          mass_posterior_pdf  (n_clusters, n_points)  posterior of ln M, unit integral
          cluster_lnM, cluster_lnM_std                mean and standard deviation of ln M
          mass_posterior_available (n_clusters,) bool
        """

        if self._mass_estimation_is_dedicated():
            self._get_masses_dedicated()
            return

        # Use vectorized mass estimates from backward conv (no loop needed)
        if hasattr(self, 'bc_lnM_means'):
            self.cluster_lnM = self.bc_lnM_means
            self.cluster_lnM_std = self.bc_lnM_stds
        else:
            # Compute from cpdf arrays if not already done
            norms = jax.vmap(lambda c, m: simpson(c, x=m))(self.bc_cpdf_array, self.bc_lnM_array)
            self.cluster_lnM = jax.vmap(lambda c, m, n: simpson(m * c, x=m) / n)(
                self.bc_cpdf_array, self.bc_lnM_array, norms)
            self.cluster_lnM_std = jax.vmap(
                lambda c, m, n, mu: jnp.sqrt(simpson(m**2 * c, x=m) / n - mu**2)
            )(self.bc_cpdf_array, self.bc_lnM_array, norms, self.cluster_lnM)

    def _get_masses_dedicated(self):

        # one internal instance per combination of mass-estimation settings, built once
        _key = (repr(self._mass_estimation_sets()),
                self.cnc_params.get("n_points_mass_estimation", None),
                bool(self.cnc_params.get("mass_estimation_full_range", False)))
        if not hasattr(self, "_mass_nc_cache"):
            self._mass_nc_cache = {}
        if _key not in self._mass_nc_cache:
            p = dict(self.cnc_params)
            # undo the M_min_extended bookkeeping of __init__, which is applied again
            if p.get("M_min_cutoff", None) is not None:
                p["M_min"] = p["M_min_cutoff"]
            n_me = p.get("n_points_mass_estimation", None)
            p.update({"_mass_estimation_instance": True,
                      "n_points_data_lik": int(p["n_points_data_lik"] if n_me is None else n_me),
                      "data_lik_from_abundance": False,   # every cluster with a redshift gets a posterior
                      "get_masses": False,
                      "stacked_likelihood": False,
                      "priors": False,
                      "parallel_abundance_and_data": False})
            h = cluster_number_counts(cnc_params=p)
            h.cosmo_params = dict(self.cosmo_params)
            h.scal_rel_params = dict(self.scal_rel_params)
            h.initialise()
            self._mass_nc_cache[_key] = h

        h = self._mass_nc_cache[_key]
        self._mass_nc = h
        h.update_params(dict(self.cosmo_params), dict(self.scal_rel_params))
        h.get_log_lik_unbinned()

        n_cat = len(np.asarray(self.catalogue.catalogue[self.cnc_params["obs_select"]]))
        idx = np.asarray(h.bc_cluster_indices, dtype=int)
        cpdf = np.asarray(h.bc_cpdf_array, dtype=float)
        lnM = np.asarray(h.bc_lnM_array, dtype=float)

        # clusters with an estimate: all those in the pass, or, when the selection
        # observable enters only through the detection probability, those with at
        # least one of the other observables of observables_mass_estimation
        available = np.ones(len(idx), dtype=bool)
        if h._me_selection_probability:
            available = np.zeros(len(idx), dtype=bool)
            has = np.asarray(h._bc_cached['all_has_obs'])
            for i, o in enumerate(h._bc_obs_list):
                if o != self.cnc_params["obs_select"]:
                    available |= has[i]
            if len(h._1layer_obs_list) > 0:
                has_1l = np.asarray(h._bc_cached['has_obs_1l'])
                for i, o in enumerate(h._1layer_obs_list):
                    if o != self.cnc_params["obs_select"]:
                        available |= has_1l[i]

        norm = np.asarray(jax.vmap(lambda c, m: simpson(c, x=m))(h.bc_cpdf_array, h.bc_lnM_array))
        with np.errstate(divide="ignore", invalid="ignore"):
            pdf = cpdf / norm[:, None]
        mean = np.asarray(jax.vmap(lambda c, m: simpson(m * c, x=m))(jnp.asarray(pdf), h.bc_lnM_array))
        var = np.asarray(jax.vmap(lambda c, m, mu: simpson((m - mu)**2 * c, x=m))(
            jnp.asarray(pdf), h.bc_lnM_array, jnp.asarray(mean)))
        std = np.sqrt(np.maximum(var, 0.))

        n_pts = cpdf.shape[1]
        self.mass_posterior_lnM = np.full((n_cat, n_pts), np.nan)
        self.mass_posterior_pdf = np.full((n_cat, n_pts), np.nan)
        self.cluster_lnM = np.full(n_cat, np.nan)
        self.cluster_lnM_std = np.full(n_cat, np.nan)
        self.mass_posterior_available = np.zeros(n_cat, dtype=bool)
        sel = idx[available]
        self.mass_posterior_lnM[sel] = lnM[available]
        self.mass_posterior_pdf[sel] = pdf[available]
        self.cluster_lnM[sel] = mean[available]
        self.cluster_lnM_std[sel] = std[available]
        self.mass_posterior_available[sel] = True

    def get_number_counts_false_detections(self):

        f_false_detection = self.scal_rel_params["f_false_detection"]

        [obs_select_fd,pdf_fd] = self.scaling_relations[self.cnc_params["obs_select"]].pdf_false_detection
        fd_interp = jnp.interp(self.obs_select_vec, jnp.asarray(obs_select_fd), jnp.asarray(pdf_fd))

        # Vectorized over patches: (n_patches,1) * (n_points,) -> (n_patches, n_points)
        self.n_obs_matrix_fd = fd_interp[None, :] * self.n_tot_vec[:, None] * f_false_detection / (1. - f_false_detection)

        self.n_tot_vec_fd = self.n_tot_vec * f_false_detection / (1. - f_false_detection)

    def get_number_counts(self):

        if self.abundance_tensor is None:

            self.get_cluster_abundance()

        self.n_obs = jnp.sum(self.n_obs_matrix,axis=0)
        self.n_tot = jnp.sum(self.n_tot_vec)

        self.logger.info("Total clusters: %.5f",self.n_tot)

        if self.cnc_params["non_validated_clusters"] == True:

            self.get_number_counts_false_detections()

            self.n_obs_fd = jnp.sum(self.n_obs_matrix_fd,axis=0)
            self.n_tot_fd = jnp.sum(self.n_tot_vec_fd,axis=0)

    def get_log_lik_extreme_value(self,obs_max=None):

        if self.n_tot is None:

            self.get_number_counts()

        n_obs = self.n_obs

        if obs_max is None:

            obs_max = self.catalogue.obs_select_max

        if self.cnc_params["non_validated_clusters"] == True:

            n_obs = n_obs + self.n_obs_fd

        obs_select_vec_interp = jnp.linspace(obs_max,self.cnc_params["obs_select_max"],100)
        n_interp = jnp.interp(obs_select_vec_interp,self.obs_select_vec,n_obs)
        n_theory = simpson(n_interp,x=obs_select_vec_interp)

        log_lik = -n_theory

        return log_lik

    def eval_extreme_value_quantities(self):

        n_obs = self.n_obs
        if self.cnc_params["non_validated_clusters"] == True:
            n_obs = n_obs + self.n_obs_fd

        obs_select_max_limit = self.cnc_params["obs_select_max"]
        obs_select_vec = self.obs_select_vec

        def _ev_at_obs(obs_max):
            obs_interp = jnp.linspace(obs_max, obs_select_max_limit, 100)
            n_interp = jnp.interp(obs_interp, obs_select_vec, n_obs)
            return -simpson(n_interp, x=obs_interp)

        self.log_lik_ev_eval = jax.vmap(_ev_at_obs)(self.obs_select_vec)

        self.lik_ev_eval = jnp.exp(self.log_lik_ev_eval)

        self.obs_select_max_pdf = jnp.gradient(self.lik_ev_eval,self.obs_select_vec)
        self.obs_select_max_mean = simpson(self.obs_select_max_pdf*self.obs_select_vec,x=self.obs_select_vec)
        self.obs_select_max_std = jnp.sqrt(simpson(self.obs_select_max_pdf*(self.obs_select_vec-self.obs_select_max_mean)**2,x=self.obs_select_vec))

    def get_log_lik(self):

        t0 = time.time()

        log_lik = 0.

        if self.cnc_params["priors"] == True:

            log_lik = log_lik + self.priors.eval_priors(self.cosmo_params,self.scal_rel_params)

        if self.cnc_params["likelihood_type"] == "unbinned":

            log_lik = log_lik + self.get_log_lik_unbinned()

        elif self.cnc_params["likelihood_type"] == "binned":

            log_lik = log_lik + self.get_log_lik_binned()

        elif self.cnc_params["likelihood_type"] == "extreme_value":

            log_lik = log_lik + self.get_log_lik_extreme_value()

        self.t_total = time.time()-t0

        self.logger.info("Time: %.5f",self.t_total)

        self.logger.info("log_lik: %.5f",log_lik)

        log_lik = jnp.where(jnp.isnan(log_lik), -jnp.inf, log_lik)

        self.log_lik = log_lik

        return log_lik

    # ------------------------------------------------------------------------------------
    # Whole-evaluation compiled function: parameter vector -> log-likelihood (+ derived).
    # The ordinary driver (update_params + get_log_lik) is run ONCE under a JAX trace with
    # the sampled parameters as traced values; every step it takes is recorded and compiled
    # into a single function, which is differentiable and can be vmapped over parameter
    # points. The driver mutates the state of this object, of the cosmology and of the
    # scaling relations while it runs, so that state is saved before the trace and put back
    # after it: the ordinary evaluation path is unaffected and stays usable alongside.
    # ------------------------------------------------------------------------------------

    _COMPILED_COSMO_NAMES = ("Om0", "Ob0", "h", "sigma_8", "A_s", "n_s", "m_nu", "Onu0", "w0",
                             "tau_reio", "Ob0h2", "Oc0h2", "Onu0h2")

    def _compiled_state_objects(self):
        return [self, self.cosmology] + list(self.scaling_relations.values())

    def _compiled_state_save(self):
        from . import cosmo as _cosmo_mod
        saved = []
        for o in self._compiled_state_objects():
            attrs = dict(vars(o))
            dicts = [(v, dict(v)) for v in attrs.values() if isinstance(v, dict)]
            saved.append((o, attrs, dicts))
        return {"objects": saved,
                "H0_class_value": _cosmo_mod.classy_sz_jax_cosmo.H0.value,
                "logging_disable": logging.root.manager.disable}

    def _compiled_state_restore(self, state):
        from . import cosmo as _cosmo_mod
        for o, attrs, dicts in state["objects"]:
            vars(o).clear()
            vars(o).update(attrs)
            for d, content in dicts:
                d.clear()
                d.update(content)
        _cosmo_mod.classy_sz_jax_cosmo.H0.value = state["H0_class_value"]
        logging.disable(state["logging_disable"])

    def build_compiled_log_lik(self, param_names, batched=False):
        """Return f(theta) -> dict(log_lik, theta_mc, Om0, sigma_8, A_s, n_tot), one compiled
        function for the whole evaluation.

        param_names: names of the entries of theta, in order; cosmological names as in
            cosmo_params ("H0" is accepted and sets h = H0/100), any other name is a
            scaling-relation parameter. Every parameter NOT named keeps the value it has in
            self.cosmo_params / self.scal_rel_params when this method is called.
        batched: if True the function takes theta of shape (n_points, n_params) and
            evaluates the points together (jax.vmap of the same trace).

        A sigma_8 that cannot be reached by the sigma_8 -> A_s solve gives log_lik = -inf.
        Only cosmology_tool = "classy_sz_jax" and the unbinned likelihood are supported.
        """
        if self.cnc_params["cosmology_tool"] != "classy_sz_jax":
            raise NotImplementedError("build_compiled_log_lik requires cosmology_tool = 'classy_sz_jax'")
        if self.cnc_params["likelihood_type"] != "unbinned":
            raise NotImplementedError("build_compiled_log_lik supports likelihood_type = 'unbinned' only")
        names = tuple(param_names)
        # catalogue-side caches and the FFTLog objects are built by the first ordinary
        # evaluation; make sure they exist as concrete arrays before tracing
        if ((not hasattr(self, "_bc_cached")) or (not hasattr(self, "_tv0"))
                or "ln_M" not in (getattr(self, "_constant_grids", None) or {})):
            self.update_params(self.cosmo_params, self.scal_rel_params)
            self.get_log_lik()
        base_cosmo = dict(self.cosmo_params)
        base_sr = dict(self.scal_rel_params)
        pending = []   # state saved by a trace in progress, restored by the caller below

        def pure(theta):
            pending.append(self._compiled_state_save())
            logging.disable(logging.CRITICAL)   # log calls format values; traced values cannot be formatted
            cp = dict(base_cosmo)
            sp = dict(base_sr)
            for i, name in enumerate(names):
                if name == "H0":
                    cp["h"] = theta[i] / 100.
                elif name in self._COMPILED_COSMO_NAMES:
                    cp[name] = theta[i]
                else:
                    sp[name] = theta[i]
            self.update_params(cp, sp)
            log_lik = self.get_log_lik()
            ok = getattr(self.cosmology, "_lnAs_ok", True)
            out = {"log_lik": jnp.where(ok, log_lik, -jnp.inf),
                   "theta_mc": self.cosmology.get_theta_mc(),
                   "Om0": cp["Om0"], "sigma_8": cp["sigma_8"], "A_s": cp["A_s"],
                   "n_tot": self.n_tot}
            return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in out.items()}

        compiled = jax.jit(jax.vmap(pure) if batched else pure)

        def f(theta):
            theta = jnp.asarray(theta, dtype=jnp.float64)
            try:
                return compiled(theta)
            finally:
                while pending:
                    self._compiled_state_restore(pending.pop())

        f.param_names = names
        return f

    #Computes the unbinned log likelihood

    def get_log_lik_unbinned(self):

        t0 = time.time()

        if self.hmf_matrix is None:

            self.get_hmf()

        t1 = time.time()

        self.time_hmf = t1-t0

        # parallel_abundance_and_data: the abundance and the cluster data term share only the
        # mass function, so the data term can run on its own thread while the abundance is
        # computed. Only when the data term does not read the abundance (no cluster without
        # redshift, data term not taken from the abundance), outside a trace, and after a
        # first ordinary evaluation has set the attributes the data term reads.
        _data_future = None
        if (self.n_tot is None and bool(self.cnc_params.get("parallel_abundance_and_data", False))
                and not is_traced(self.hmf_matrix)
                and self.cnc_params["data_lik_from_abundance"] == False
                and len(self.catalogue.indices_no_z) == 0
                and self.cnc_params["non_validated_clusters"] == False
                and hasattr(self, "_bc_cached") and hasattr(self, "n_patches")):
            if not hasattr(self, "_stage_pool"):
                from concurrent.futures import ThreadPoolExecutor
                self._stage_pool = ThreadPoolExecutor(max_workers=1)
            _data_future = self._stage_pool.submit(self.get_log_lik_data)

        if self.n_tot is None:

            self.get_number_counts()

        #Abundance term

        n_tot = self.n_tot

        if self.cnc_params["non_validated_clusters"] == True:

            n_tot = n_tot + self.n_tot_fd

        log_lik = -n_tot

        if self.cnc_params["non_validated_clusters"] == True:

            if self.catalogue.n_val > 0.5:

                log_lik = log_lik + self.catalogue.n_val*jnp.log(self.cnc_params["f_true_validated"])

        t2 = time.time()

        self.t_abundance = t2-t1

        #Cluster data term

        log_lik = log_lik + (_data_future.result() if _data_future is not None else self.get_log_lik_data())

        self.t_data = time.time()-t2

        #Stacked_term

        if self.cnc_params["stacked_likelihood"] == True:
            log_lik = log_lik + self.get_log_lik_stacked()

        return log_lik

    def get_abundance_matrix(self):

        self.abundance_matrix = jnp.sum(self.abundance_tensor,axis=0)
        self.n_z = simpson(self.abundance_matrix,x=self.obs_select_vec)

        if self.cnc_params["convolve_nz"] == True:

            self.n_z = convolve_1d(self.redshift_vec,self.n_z,sigma=self.cnc_params["sigma_nz"],type="fft")

    #Computes the binned log likelihood

    def get_log_lik_binned(self):

        if self.n_tot is None:

            self.get_number_counts()

        log_lik = 0.

        if self.cnc_params["binned_lik_type"] == "z_and_obs_select":

            if self.abundance_matrix is None:

                self.get_abundance_matrix()

            bins_edges_z = jnp.asarray(self.cnc_params["bins_edges_z"])
            bins_edges_obs = jnp.asarray(self.cnc_params["bins_edges_obs_select"])
            n_z_bins = len(bins_edges_z) - 1
            n_obs_bins = len(bins_edges_obs) - 1

            self.bins_centres_z = (bins_edges_z[1:] + bins_edges_z[:-1]) * 0.5
            self.bins_centres_obs = (bins_edges_obs[1:] + bins_edges_obs[:-1]) * 0.5

            # Prepare observed counts
            if self.cnc_params["load_catalogue"] is True:
                number_counts_obs = jnp.asarray(self.catalogue.number_counts)
            else:
                number_counts_obs = jnp.zeros((n_z_bins, n_obs_bins))

            # ---- 2D bin integral via cumulative-Simpson integration ----
            # Old method (sub-grid Simpson + linear-interp of abundance to a
            # 12-point z-subgrid per bin) misaligned the Simpson nodes against
            # the original 50-point z-grid breakpoints, undercounting the
            # binned total by 0.35% vs direct Simpson on the same domain.
            # Fix: scipy cumulative_simpson on the original grid (4th-order
            # accurate, vs 2nd-order trap), then linear-interp the cumulative
            # at bin edges. NumPy-side (no JIT) because get_log_lik_binned is
            # not on the per-MCMC-step hot path for binned likelihoods.
            import scipy.integrate as _scipy_integrate
            zv_np = np.asarray(self.redshift_vec)
            qv_np = np.asarray(self.obs_select_vec)
            am_np = np.asarray(self.abundance_matrix)  # (n_z, n_q)
            bz_np = np.asarray(bins_edges_z)
            bq_np = np.asarray(bins_edges_obs)

            cum_z_np = _scipy_integrate.cumulative_simpson(
                am_np, x=zv_np, axis=0, initial=0)  # (n_z, n_q)
            # Linear-interp cum_z_np[:, j] at each z-bin edge.
            cum_z_edges = np.stack([
                np.array([np.interp(z_val, zv_np, cum_z_np[:, j])
                            for j in range(cum_z_np.shape[1])])
                for z_val in bz_np], axis=0)  # (n_z_bins+1, n_q)
            int_z_per_bin = cum_z_edges[1:] - cum_z_edges[:-1]  # (n_z_bins, n_q)

            cum_q_np = _scipy_integrate.cumulative_simpson(
                int_z_per_bin, x=qv_np, axis=1, initial=0)  # (n_z_bins, n_q)
            cum_q_edges = np.stack([
                np.array([np.interp(q_val, qv_np, cum_q_np[i, :])
                            for i in range(cum_q_np.shape[0])])
                for q_val in bq_np], axis=0)  # (n_q_bins+1, n_z_bins)
            self.n_binned = jnp.asarray(
                (cum_q_edges[1:] - cum_q_edges[:-1]).T)  # (n_z_bins, n_q_bins)
            self.n_binned_obs = number_counts_obs

            log_lik = jnp.sum(-self.n_binned + self.n_binned_obs * jnp.log(self.n_binned))

        elif self.cnc_params["binned_lik_type"] == "obs_select":

            bins_edges_obs = jnp.asarray(self.cnc_params["bins_edges_obs_select"])
            n_obs_bins = len(bins_edges_obs) - 1
            self.bins_centres = (bins_edges_obs[1:] + bins_edges_obs[:-1]) * 0.5
            n_bins_obs_select = int(len(self.obs_select_vec) / max(n_obs_bins - 1, 1))

            n_obs_local = self.n_obs
            if self.cnc_params["non_validated_clusters"] == True:
                n_obs_local = n_obs_local + self.n_obs_fd

            # Vectorized bin integral
            def _bin_integral_obs(obs_lo, obs_hi):
                obs_interp = jnp.linspace(obs_lo, obs_hi, n_bins_obs_select)
                n_interp = jnp.interp(obs_interp, self.obs_select_vec, n_obs_local)
                return simpson(n_interp, x=obs_interp)

            self.n_binned = jax.vmap(_bin_integral_obs)(bins_edges_obs[:-1], bins_edges_obs[1:])

            if self.cnc_params["load_catalogue"] is True:
                self.n_binned_obs = jnp.asarray(self.catalogue.number_counts)
            else:
                self.n_binned_obs = jnp.zeros(n_obs_bins)

            log_lik = jnp.sum(-self.n_binned + self.n_binned_obs * jnp.log(self.n_binned))

        elif self.cnc_params["binned_lik_type"] == "z":

            if self.abundance_matrix is None:

                self.get_abundance_matrix()

            bins_edges_z = jnp.asarray(self.cnc_params["bins_edges_z"])
            n_z_bins = len(bins_edges_z) - 1
            self.bins_centres = (bins_edges_z[1:] + bins_edges_z[:-1]) * 0.5
            n_bins_redshift = int(len(self.redshift_vec) / max(n_z_bins - 1, 1))

            # Vectorized bin integral
            def _bin_integral_z(z_lo, z_hi):
                z_interp = jnp.linspace(z_lo, z_hi, n_bins_redshift)
                n_interp = jnp.interp(z_interp, self.redshift_vec, self.n_z)
                return simpson(n_interp, x=z_interp)

            self.n_binned = jax.vmap(_bin_integral_z)(bins_edges_z[:-1], bins_edges_z[1:])

            if self.cnc_params["load_catalogue"] is True:
                self.n_binned_obs = jnp.asarray(self.catalogue.number_counts)
            else:
                self.n_binned_obs = jnp.zeros(n_z_bins)

            log_lik = jnp.sum(-self.n_binned + self.n_binned_obs * jnp.log(self.n_binned))

        return log_lik

    def get_c_statistic(self):

        if self.n_binned is None:

            self.get_log_lik_binned()

        n_binned_mean = self.n_binned.flatten()
        n_binned_obs = self.n_binned_obs.flatten()

        self.C,self.C_mean,self.C_std = get_cash_statistic(n_binned_obs,n_binned_mean)

        return (self.C,self.C_mean,self.C_std)

    #Calculates derivative of log likelihood with respect to parameter param on param_vec

    def get_log_lik_derivative(self,param,param_vec=None,param_type=None):

        log_lik_vec = jnp.zeros(len(param_vec))

        if param_type == "cosmo":

            param_0 = self.cosmo_params[param]

        elif param_type == "scal_rel":

            param_0 = self.scal_rel_params[param]

        for i in range(0,len(param_vec)):

            if param_type == "cosmo":

                self.cosmo_params[param] = param_vec[i]

            elif param_type == "scal_rel":

                self.scal_rel_params[param] = param_vec[i]

            self.update_params(self.cosmo_params,self.scal_rel_params)
            log_lik_vec = log_lik_vec.at[i].set(self.get_log_lik())

        log_lik_derivative_vec = jnp.gradient(log_lik_vec,param_vec)
        log_lik_derivative = log_lik_derivative_vec[(len(param_vec)-1)//2]

        if param_type == "cosmo":

            self.cosmo_params[param] = param_0

        elif param_type == "scal_rel":

            self.scal_rel_params[param] = param_0

        self.update_params(self.cosmo_params,self.scal_rel_params)

        return log_lik_derivative
