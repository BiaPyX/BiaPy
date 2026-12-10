import numpy as np
from scipy.ndimage import maximum_filter1d, find_objects
from skimage.measure import label as cc_label
from skimage.segmentation import relabel_sequential
from typing import List, Optional
from numpy.typing import NDArray

from biapy.data.omnipose_core import compute_masks_omnipose


def normalize99(x, eps=1e-6):
    """
    Normalize using 1st and 99th percentiles, similar to Cellpose.
    """
    x = x.astype(np.float32)
    p1, p99 = np.percentile(x, (1, 99))

    if p99 - p1 < eps:
        return np.zeros_like(x, dtype=np.float32)

    return (x - p1) / (p99 - p1)


def flows_to_cellpose_rgb(dy, dx, dz=None, z_mode="brightness"):
    """
    Convert 2D or 3D flow fields to a Cellpose-like RGB visualization.

    Parameters
    ----------
    dy : ndarray
        Vertical / y flow, shape (..., H, W) or (H, W).

    dx : ndarray
        Horizontal / x flow, same shape as dy.

    dz : ndarray, optional
        Z flow, same shape as dy and dx.
        If None, standard 2D Cellpose-style visualization is used.

    z_mode : {"brightness", "saturation", "none"}
        How to include dz when provided.

        "brightness":
            3D magnitude controls brightness.
            XY direction controls color.
            Large dz makes vectors brighter even if XY is small.

        "saturation":
            XY direction controls color.
            Vectors pointing mostly in Z become whiter/desaturated.
            This makes out-of-plane flow visually distinct.

        "none":
            Ignore dz in the color mapping, equivalent to 2D visualization.

    Returns
    -------
    rgb : uint8 ndarray
        RGB visualization with shape dy.shape + (3,).
    """
    dy = np.asarray(dy, dtype=np.float32)
    dx = np.asarray(dx, dtype=np.float32)

    if dy.shape != dx.shape:
        raise ValueError(f"dy and dx must have the same shape, got {dy.shape} and {dx.shape}")

    if dz is not None:
        dz = np.asarray(dz, dtype=np.float32)
        if dz.shape != dy.shape:
            raise ValueError(f"dz must have the same shape as dy/dx, got {dz.shape} and {dy.shape}")

    # XY angle: Cellpose convention is arctan2(dx, dy), not arctan2(dy, dx)
    angles = np.arctan2(dx, dy) + np.pi

    mag_xy = np.sqrt(dx**2 + dy**2)

    if dz is None or z_mode == "none":
        mag = mag_xy
    else:
        mag_3d = np.sqrt(dx**2 + dy**2 + dz**2)

        if z_mode in {"brightness", "saturation"}:
            mag = mag_3d
        else:
            raise ValueError(
                f"Unknown z_mode={z_mode!r}. Use 'brightness', 'saturation', or 'none'."
            )

    mag = 255 * np.clip(normalize99(mag), 0, 1)
    mag = mag / 2

    rgb_float = np.zeros((*dy.shape, 3), dtype=np.float32)

    rgb_float[..., 0] = mag * (np.cos(angles) + 1)
    rgb_float[..., 1] = mag * (np.cos(angles + 2 * np.pi / 3) + 1)
    rgb_float[..., 2] = mag * (np.cos(angles + 4 * np.pi / 3) + 1)

    if dz is not None and z_mode == "saturation":
        # Fraction of the vector lying in the XY plane.
        # 1.0 = fully in-plane, standard Cellpose color.
        # 0.0 = mostly Z, shown closer to white/gray.
        mag_3d_raw = np.sqrt(dx**2 + dy**2 + dz**2)
        xy_fraction = mag_xy / (mag_3d_raw + 1e-6)

        # Convert toward grayscale/white as Z dominates.
        gray = np.mean(rgb_float, axis=-1, keepdims=True)
        white = np.full_like(rgb_float, 255.0)

        # Mostly-Z vectors become brighter and less hue-specific.
        desaturated = 0.5 * gray + 0.5 * white
        rgb_float = (
            xy_fraction[..., None] * rgb_float
            + (1 - xy_fraction[..., None]) * desaturated
        )

    rgb = np.clip(rgb_float, 0, 255).astype(np.uint8)
    return rgb


# ─────────────────────────────────────────────────────────────────────────────
# Cellpose / Omnipose post-processing: flow fields → instance labels
# ─────────────────────────────────────────────────────────────────────────────


def _euler_integrate(
    flow_components: List[NDArray],
    fg_coords: NDArray,
    n_steps: int,
    res_per_axis: NDArray,
) -> NDArray:
    """
    Euler-integrate the flow field from each foreground pixel, as Cellpose's ``dynamics.steps_interp``: positions
    and flows normalized to [-1, 1] with the image size minus 1 and the flow sampled with ``grid_sample``
    (``align_corners=False``, zeros outside the image). That samples the flow at ``p * L / (L - 1) - 0.5`` instead of
    ``p``; it is kept to get Cellpose's final positions.

    Parameters
    ----------
    flow_components : list of ndarray
        Spatial flow components (already divided by 5) in axis order: (Gv, Gh) for 2D or (Gz, Gv, Gh) for 3D.
        Each array has shape (Y, X) or (Z, Y, X).
    fg_coords : (N, ndim) int array
        Starting voxel coordinates of every foreground pixel.
    n_steps : int
        Number of integration steps.
    res_per_axis : (ndim,) float array
        Physical voxel size per axis ``[z, y, x]`` (or ``[y, x]`` for 2D): each step moves ``flow / res`` voxels.

    Returns
    -------
    pos : (N, ndim) float array
        Final positions in voxel index space after integration.
    """
    import torch

    ndim = len(flow_components)
    res = np.asarray(res_per_axis, dtype=np.float32)
    # grid_sample's axes are reversed: (x, y[, z])
    pt = torch.zeros((*[1] * ndim, len(fg_coords), ndim), dtype=torch.float32)
    im = torch.zeros((1, ndim, *flow_components[0].shape), dtype=torch.float32)
    for n in range(ndim):
        pt[..., ndim - n - 1] = torch.from_numpy(fg_coords[:, n].astype(np.float32))
        im[0, ndim - n - 1] = torch.from_numpy((flow_components[n] / res[n]).astype(np.float32))
    shape = np.array(flow_components[0].shape)[::-1].astype("float") - 1
    for k in range(ndim):
        im[:, k] *= 2.0 / shape[k]
        pt[..., k] /= shape[k]
    pt *= 2
    pt -= 1

    for _ in range(n_steps):
        dPt = torch.nn.functional.grid_sample(im, pt, align_corners=False)
        for k in range(ndim):
            pt[..., k] += dPt[:, k]
            torch.clamp_(pt[..., k], -1.0, 1.0)

    pt += 1
    pt *= 0.5
    for k in range(ndim):
        pt[..., k] *= shape[k]
    return pt.reshape(-1, ndim).flip(-1).numpy()


def _cluster_to_instances(
    final_pos: NDArray,
    fg_coords: NDArray,
    shape: tuple,
    max_size_fraction: float = 0.4,
) -> NDArray:
    """
    Build an instance label map using Cellpose's exact histogram-peak + expansion strategy.

    1. Truncate convergence positions to integers (Cellpose: ``.astype("int32")``).
    2. Build a padded 1-px convergence histogram.
    3. Find peaks: local maxima within a 5-bin window per axis with **h > 10**
       (Cellpose hardcoded threshold).
    4. Sort seeds ascending by convergence count so the strongest seed wins
       when two expanded regions overlap (mirrors the torch version).
    5. Expand each seed independently for exactly **5 iterations** of 3×3
       (2D) or 3×3×3 (3D) neighbourhood growth, keeping only bins where
       **h > 2** (Cellpose hardcoded expansion gate).
    6. Build the histogram label map M; look up each fg pixel's label via its
       truncated integer convergence position. One peak = one instance (matching
       Cellpose's ``get_masks``, which does not split pixels sharing a peak by
       connectivity).
    7. As ``get_masks``, remove the masks larger than ``max_size_fraction`` of the
       image and number the rest in order of first appearance.

    Parameters
    ----------
    final_pos : (N, ndim) float array
        Post-integration convergence positions.
    fg_coords : (N, ndim) int array
        Source foreground pixel voxel coordinates.
    shape : tuple of int
        Spatial shape of the volume.
    max_size_fraction : float, optional
        Masks larger than this fraction of the image are removed. Default 0.4, as Cellpose.

    Returns
    -------
    labels : (shape) int32 ndarray
        Instance label map. 0 = background.
    """
    ndim = final_pos.shape[1]
    rpad = 20

    # 1. Truncate convergence positions to integers (Cellpose: .astype("int32"))
    pflows = [final_pos[:, d].astype(np.int32) for d in range(ndim)]

    # 2. Build padded convergence histogram
    edges = [np.arange(-0.5 - rpad, shape[d] + 0.5 + rpad, 1.0) for d in range(ndim)]
    h, _ = np.histogramdd(tuple(pflows), bins=edges)

    # 3. Find peaks: local maxima with h > 10 (Cellpose hardcoded seed threshold)
    hmax = h.copy()
    for d in range(ndim):
        hmax = maximum_filter1d(hmax, 5, axis=d)
    seeds_idx = np.nonzero(np.logical_and(h - hmax > -1e-6, h > 10))

    out = np.zeros(shape, dtype=np.int32)
    if len(seeds_idx[0]) == 0:
        return out

    # 4. Sort seeds ascending by convergence count (strongest last → wins on overlap)
    Nmax = h[seeds_idx]
    isort = np.argsort(Nmax)  # ascending
    seeds_idx = tuple(s[isort] for s in seeds_idx)
    n_seeds = len(seeds_idx[0])

    # 5. Expand each seed for exactly 5 iterations of 3×3 (or 3×3×3) neighbourhood,
    #    keeping only bins where h > 2 (Cellpose hardcoded expansion gate).
    #    This mirrors get_masks_torch's iterative max-pool on local 11×11 patches.
    if ndim == 3:
        offsets = np.array(list(np.ndindex(3, 3, 3))) - 1   # (27, 3)
    else:
        offsets = np.array(list(np.ndindex(3, 3))) - 1      # (9, 2)
    hshape = np.array(h.shape)

    # Initialise each seed as a single-bin region (shape (1, ndim))
    pix = [np.array([[seeds_idx[d][k] for d in range(ndim)]]) for k in range(n_seeds)]

    for _ in range(5):
        for k in range(n_seeds):
            curr = pix[k]   # (N, ndim)
            if len(curr) == 0:
                continue
            # All 3×3 (or 3×3×3) neighbours of every current bin: (N·9, ndim)
            neighbours = (
                curr[:, np.newaxis, :] + offsets[np.newaxis, :, :]
            ).reshape(-1, ndim)
            # In-bounds filter (rpad=20 ensures we never truly leave h, but kept for safety)
            inbounds = np.all(
                (neighbours >= 0) & (neighbours < hshape), axis=1
            )
            neighbours = neighbours[inbounds]
            if len(neighbours) == 0:
                pix[k] = neighbours
                continue
            # Gate: only keep bins where h > 2
            valid = h[tuple(neighbours[:, d] for d in range(ndim))] > 2
            neighbours = neighbours[valid]
            if len(neighbours) > 0:
                pix[k] = np.unique(neighbours, axis=0)
            else:
                pix[k] = neighbours

    # 6. Build histogram label map and look up each fg pixel's label
    M = np.zeros(h.shape, dtype=np.int32)
    for k in range(n_seeds):
        if len(pix[k]) > 0:
            M[tuple(pix[k][:, d] for d in range(ndim))] = k + 1

    bin_idx = tuple(
        np.clip(pflows[d] + rpad, 0, h.shape[d] - 1) for d in range(ndim)
    )
    pk_labels = np.zeros(shape, dtype=np.int32)
    pk_labels[tuple(fg_coords[:, d] for d in range(ndim))] = M[bin_idx]

    # 7. Remove big masks and number the rest in order of first appearance.
    #    One peak = one instance: pixels sharing a peak are not split by connectivity, as Cellpose's get_masks.
    sizes = np.bincount(pk_labels.ravel())
    big = np.nonzero(sizes > pk_labels.size * max_size_fraction)[0]
    pk_labels[np.isin(pk_labels, big[big > 0])] = 0
    return renumber_by_first_appearance(pk_labels)


def renumber_by_first_appearance(labels: NDArray) -> NDArray:
    """
    Number the instances 1..N in order of first appearance (raster order), as Cellpose's ``fastremap.renumber``.

    Parameters
    ----------
    labels : int ndarray
        Instance label map (0 = background).

    Returns
    -------
    labels : int32 ndarray
        Renumbered label map.
    """
    ids, first = np.unique(labels.ravel(), return_index=True)
    ids, first = ids[ids > 0], first[ids > 0]
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    lut[ids[np.argsort(first)]] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return lut[labels]


def _masks_to_flows(labels: NDArray) -> NDArray:
    """
    Unit flows of 2D masks as Cellpose's ``dynamics.masks_to_flows_gpu``: heat injected at each mask's centre (its
    pixel closest to the rounded mean) and diffused over all the masks at once, each pixel averaging its 3x3
    neighbours of the same mask, for twice the largest bounding-box extent; the flow is the normalized central
    difference of that heat, whose neighbours may belong to another mask.

    Parameters
    ----------
    labels : (Y, X) int array
        Instance label map, labels 1..N (0 = background).

    Returns
    -------
    flows : (2, Y, X) float64 array
        Y and X unit flows (0 outside the masks).
    """
    import torch

    flows = np.zeros((2,) + labels.shape)
    if labels.max() == 0:
        return flows
    padded = torch.from_numpy(np.pad(labels.astype(np.int64), 1))
    y, x = torch.nonzero(padded, as_tuple=True)
    yxi = [[0, -1, 1, 0, 0, -1, -1, 1, 1], [0, 0, 0, -1, 1, -1, 1, -1, 1]]
    ny = torch.stack([y + d for d in yxi[0]])
    nx = torch.stack([x + d for d in yxi[1]])
    neighbor_labels = padded[ny, nx]
    isneighbor = neighbor_labels == neighbor_labels[0]

    centers, exts = [], []
    for i, slc in enumerate(find_objects(labels)):
        if slc is None:
            continue
        yi, xi = np.nonzero(labels[slc] == i + 1)
        ymean, xmean = int(np.round(yi.sum() / len(yi))), int(np.round(xi.sum() / len(xi)))
        if not ((yi == ymean) * (xi == xmean)).sum():
            imin = ((xi - xmean) ** 2 + (yi - ymean) ** 2).argmin()
            ymean, xmean = yi[imin], xi[imin]
        centers.append((ymean + slc[0].start + 1) * padded.shape[1] + xmean + slc[1].start + 1)
        exts.append((slc[0].stop - slc[0].start) + (slc[1].stop - slc[1].start) + 2)

    dtype = torch.float32 if padded.numel() > 4e7 else torch.float64
    heat = torch.zeros(padded.numel(), dtype=dtype)
    flat_neighbors = (ny * padded.shape[1] + nx).long()
    flat_centers = torch.tensor(centers, dtype=torch.long)
    for _ in range(2 * max(exts)):
        heat[flat_centers] += 1
        heat[flat_neighbors[0]] = (heat[flat_neighbors] * isneighbor).sum(dim=0) / flat_neighbors.shape[0]

    grads = heat[flat_neighbors[[2, 1, 4, 3]]]
    mu = np.stack(((grads[0] - grads[1]).numpy(), (grads[2] - grads[3]).numpy())).astype("float64")
    mu /= 1e-60 + (mu**2).sum(axis=0) ** 0.5
    flows[:, y.numpy() - 1, x.numpy() - 1] = mu
    return flows


def _flow_error(Gv: NDArray, Gh: NDArray, labels: NDArray) -> dict:
    """
    Per-instance flow error, as Cellpose's ``dynamics.flow_error``: mean squared difference between the flows
    regenerated from the masks (:func:`_masks_to_flows`) and the network ones. A fragment of an over-segmented cell
    gets a large error, as its regenerated flow points to its own centre.

    Parameters
    ----------
    Gv, Gh : (Y, X) float arrays
        Network y / x flows, already divided by 5.
    labels : (Y, X) int array
        Instance label map, labels 1..N (0 = background).

    Returns
    -------
    errors : dict {label_id (int): mean squared flow error (float)}
    """
    err = ((_masks_to_flows(labels) - np.stack([Gv, Gh])) ** 2).sum(axis=0)
    return {
        i + 1: float(err[slc][labels[slc] == i + 1].mean())
        for i, slc in enumerate(find_objects(labels))
        if slc is not None
    }


def _remove_bad_flow_masks(
    labels: NDArray,
    errors: dict,
    flow_threshold: float,
) -> NDArray:
    """
    Zero-out instances whose flow consistency error exceeds ``flow_threshold``.

    Parameters
    ----------
    labels : int32 ndarray
        Instance label map (not modified in place).
    errors : dict {label_id: float}
        Per-instance flow error from :func:`_flow_error`.
    flow_threshold : float
        Instances with ``error > flow_threshold`` are removed.

    Returns
    -------
    labels : int32 ndarray
        Filtered label map, relabelled sequentially.
    """
    bad = {lab for lab, err in errors.items() if err > flow_threshold}
    if not bad:
        return labels

    out = labels.copy()
    for lab in bad:
        out[out == lab] = 0

    out, _, _ = relabel_sequential(out)
    return out.astype(np.int32)


def _resize_spatial(arr: NDArray, out_shape: tuple, order: int) -> NDArray:
    """
    Resize a 2D/3D array to ``out_shape`` (Cellpose ``transforms.resize_image``).

    ``order=1`` (bilinear) is used for flow fields / probabilities and ``order=0``
    (nearest, ``cv2.INTER_NEAREST`` in Cellpose) for label maps so integer ids are
    preserved.  Anti-aliasing is disabled to match Cellpose's plain interpolation.
    """
    from skimage.transform import resize as _sk_resize

    if tuple(arr.shape) == tuple(out_shape):
        return arr
    return _sk_resize(
        arr, out_shape, order=order, preserve_range=True,
        anti_aliasing=False, mode="edge",
    )


def _estimate_cell_radius(
    fg_mask: NDArray,
    is_3d: bool,
    percentile: float = 50.0,
    min_components: int = 3,
) -> tuple:
    """
    Estimate a representative cell radius (pixels) from a binary foreground mask.

    Connected components of ``fg_mask`` are measured and the equivalent radius at
    ``percentile`` of the per-object size distribution is returned.  With the
    default ``percentile=50`` this is the *median* object radius, matching
    Cellpose's median-diameter convention (``utils.diameters``); the diameter
    (``2 * radius``) can be fed straight into the rescaling of
    :func:`cellpose_flows_to_instances`.  This lets a test set whose images have different
    cell scales be handled without a fixed value — Cellpose's ``diameter=0`` path.

    .. note::
        The estimate is taken from the *foreground* connected components, so cells
        that touch merge into one component and inflate the radius.  For heavily
        touching cells prefer an explicit ``diameter``, or measure it from an
        actual segmentation.

    Parameters
    ----------
    fg_mask : (Y, X) or (Z, Y, X) bool array
        Binary foreground mask.
    is_3d : bool
        Whether the data is 3-D (sphere-equivalent radius) or 2-D (disc).
    percentile : float, optional
        Percentile of the per-object size distribution used as the representative
        size.  50 = median (Cellpose convention).  Default 50.
    min_components : int, optional
        Minimum number of components required for a reliable estimate.  Below this
        the function returns ``(None, None)``.  Default 3.

    Returns
    -------
    radius : float or None
        Representative object radius in pixels, or None if unreliable.
    stats : dict or None
        Diagnostic fields (component count, size range), or None.
    """
    labeled, n_labels = cc_label(fg_mask, return_num=True)
    if n_labels < min_components:
        return None, None

    sizes = np.bincount(labeled.ravel())[1:]          # drop background (label 0)
    sizes = sizes[sizes > 0].astype(np.float64)
    if len(sizes) < min_components:
        return None, None

    # Per-object equivalent radius, then take the requested percentile (median by
    # default) — Cellpose measures the median of per-object equivalent sizes.
    if is_3d:
        radii = (3.0 * sizes / (4.0 * np.pi)) ** (1.0 / 3.0)
    else:
        radii = np.sqrt(sizes / np.pi)
    radius = float(np.percentile(radii, percentile))

    stats = {
        "n_components": int(len(sizes)),
        "min_area": int(sizes.min()),
        "max_area": int(sizes.max()),
        "median_area": float(np.median(sizes)),
        "percentile": percentile,
    }
    return radius, stats


def omnipose_flows_to_instances(
    pred: NDArray,
    channels: List[str],
    dist_channel: str = "Db",
    mask_threshold: float = 0.0,
    flow_threshold: float = 0.4,
    niter: Optional[int] = None,
) -> NDArray:
    """
    Reconstruct instances from Omnipose flow + distance predictions.

    Thin wrapper over :func:`biapy.data.omnipose_core.compute_masks_omnipose`, the faithful port of
    Omnipose's ``compute_masks`` cluster path: divergence-rescaled, suppressed Euler flow following
    with ``niter`` derived from the predicted distance field, then DBSCAN clustering of the convergence
    points. Omnipose reconstructs on the isotropic pixel grid, so no ``resolution`` is used here. The
    Cellpose reconstruction is handled separately by :func:`cellpose_flows_to_instances`.

    Parameters
    ----------
    pred : (Y, X, C) or (Z, Y, X, C) float ndarray
        Model prediction (spatial dims + channel dim last).
    channels : list of str
        Channel names matching the last axis of ``pred`` (e.g. ``["Db", "Gv", "Gh"]``).
    dist_channel : str, optional
        Name of the predicted distance-field channel (Omnipose ``Db``). Default ``"Db"``.
    mask_threshold : float, optional
        Foreground threshold on the distance field. Default 0.0.
    flow_threshold : float, optional
        Flow-error threshold to discard inconsistent masks; ``<= 0`` skips the check. Default 0.4.
    niter : int, optional
        Euler-integration steps; ``None`` derives it from the distance field (Omnipose's rule).

    Returns
    -------
    labels : int32 ndarray, shape (Y, X) or (Z, Y, X). 0 = background.
    """
    ch = list(channels)
    if "Gv" not in ch or "Gh" not in ch:
        raise ValueError("'pred' must contain at least 'Gv' and 'Gh' channels")
    if dist_channel not in ch:
        raise ValueError(
            f"Omnipose post-processing needs the distance channel '{dist_channel}' in DATA_CHANNELS; "
            f"got {ch}"
        )

    is_3d = pred.ndim == 4  # (Z, Y, X, C)
    Gv = pred[..., ch.index("Gv")].astype(np.float32)
    Gh = pred[..., ch.index("Gh")].astype(np.float32)
    # Flow axis order [.., y, x] ([z, y, x] in 3D), matching Omnipose's dP = [dz, dy, dx].
    if is_3d and "Gz" in ch:
        Gz = pred[..., ch.index("Gz")].astype(np.float32)
        dP = np.stack([Gz, Gv, Gh])
    else:
        dP = np.stack([Gv, Gh])

    dist = pred[..., ch.index(dist_channel)].astype(np.float32)

    labels = compute_masks_omnipose(
        dP,
        dist,
        mask_threshold=mask_threshold,
        flow_threshold=flow_threshold,
        niter=niter,
    )
    return labels.astype(np.int32)


def cellpose_flows_to_instances(
    pred: NDArray,
    channels: List[str],
    fg_channel: str = "",
    fg_thresh: float = 0.5,
    flow_threshold: float = 0.4,
    n_steps: int = 200,
    resolution: List[float] = [1.0, 1.0, 1.0],
    diameter: float = 30.0,
    diam_mean: float = 30.0,
    already_rescaled: bool = False,
) -> NDArray:
    """
    Convert predicted Cellpose flow fields into an instance label map.

    Flows are the gradient of a per-instance heat-diffusion potential. Euler-integrate each foreground
    pixel (≈1 px/step), detect histogram peaks and grow them with a 5-iteration 3x3 expansion; an
    optional flow-error check removes masks whose diffusion-regenerated flow disagrees with the network.

    Omnipose predictions use :func:`omnipose_flows_to_instances` instead.

    Parameters
    ----------
    pred : (Y, X, C) or (Z, Y, X, C) float ndarray
        Full model prediction (spatial dims + channel dim last).
    channels : list of str
        Channel names matching the last axis of ``pred``,
        e.g. ``["F", "Gv", "Gh"]``, ``["B", "Gv", "Gh", "Gz"]``.
    fg_channel : str, optional
        Channel thresholded for the foreground mask (``"B"`` inverts it). Empty derives the mask from
        the flow magnitude.
    fg_thresh : float, optional
        Sigmoid-space threshold applied to ``fg_channel``. Default 0.5.
    flow_threshold : float, optional
        Mean-squared flow error above which an instance is removed; ``<= 0`` skips the check. Only in 2D, as
        Cellpose. Default 0.4.
    n_steps : int, optional
        Ignored; the step count is derived from the diameter. Default 200.
    resolution : list of float, optional
        Physical voxel size ``[z, y, x]`` for converting flow steps to pixels. Default [1, 1, 1].
    diameter : float, optional
        Expected cell diameter (px); flows are rescaled by ``diam_mean / diameter`` so cells become
        ~``diam_mean``. ``diam_mean`` disables rescaling; ``<= 0`` auto-estimates it from the median
        object size. Default 30.0.
    diam_mean : float, optional
        Diameter the model was trained at (30 cyto, 17 nuclei). Default 30.0.
    already_rescaled : bool, optional
        ``True`` when the input was rescaled before the network and the flows resized back, so the flow
        field is not rescaled again here. Default ``False``.

    Returns
    -------
    labels : int32 ndarray, shape (Y, X) or (Z, Y, X)
        Instance label map.  0 = background.
    """
    is_3d = pred.ndim == 4  # (Z, Y, X, C)
    spatial_shape = pred.shape[:-1]
    ndim = len(spatial_shape)
    ch = list(channels)

    # ── 1. Extract flow channels ──────────────────────────────────────────
    if "Gv" not in ch or "Gh" not in ch:
        raise ValueError("'pred' must contain at least 'Gv' and 'Gh' channels")

    Gv = pred[..., ch.index("Gv")].astype(np.float32)
    Gh = pred[..., ch.index("Gh")].astype(np.float32)
    Gz: Optional[NDArray] = None
    if is_3d and "Gz" in ch:
        Gz = pred[..., ch.index("Gz")].astype(np.float32)

    # ── 2. Foreground mask ────────────────────────────────────────────────
    if fg_channel and fg_channel in ch:
        fg_raw = pred[..., ch.index(fg_channel)].astype(np.float32)
        # B=1 means background → invert
        fg_mask = (fg_raw < fg_thresh) if fg_channel == "B" else (fg_raw > fg_thresh)
    else:
        # Background flow is identically zero by construction (GT masking ensures
        # this); any pixel with non-zero magnitude is foreground.
        mag = np.sqrt(Gv ** 2 + Gh ** 2 + (Gz ** 2 if Gz is not None else 0.0))
        fg_mask = mag > 0.0

    fg_mask = fg_mask.astype(bool)
    if not fg_mask.any():
        return np.zeros(spatial_shape, dtype=np.int32)

    # ── 2b. Diameter: auto-estimate per image when not provided ───────────
    # BiaPy has no SizeModel, so it measures the median object size from the foreground mask. An
    # explicit positive diameter skips estimation.
    if diameter <= 0:
        radius, stats = _estimate_cell_radius(fg_mask, is_3d)
        if radius is not None and radius > 0:
            diameter = 2.0 * radius
            print(f"  Auto-estimated diameter: {diameter:.1f} px "
                  f"(median of {stats['n_components']} foreground components)")
        else:
            diameter = diam_mean
            print(f"  Diameter auto-estimate unreliable (too few objects); "
                  f"falling back to diam_mean={diam_mean}")

    # ── 2c. Diameter rescaling ────────────────────────────────────────────
    # Run the dynamics with cells at ~diam_mean. When the input was already rescaled before the network
    # (``already_rescaled``), skip it here to avoid resampling the flows twice; otherwise rescale the
    # flow field by diam_mean/diameter and resize the labels back afterwards. Rescale is uniform per axis
    # (approximate for anisotropic 3D).
    rescale = float(diam_mean) / float(diameter) if diameter > 0 else 1.0
    do_rescale = not already_rescaled and abs(rescale - 1.0) > 1e-3
    if do_rescale:
        work_shape = tuple(max(1, int(round(s * rescale))) for s in spatial_shape)
        Gv = _resize_spatial(Gv, work_shape, order=1).astype(np.float32)
        Gh = _resize_spatial(Gh, work_shape, order=1).astype(np.float32)
        if Gz is not None:
            Gz = _resize_spatial(Gz, work_shape, order=1).astype(np.float32)
        fg_mask = _resize_spatial(fg_mask.astype(np.float32), work_shape, order=1) > 0.5
        if not fg_mask.any():
            return np.zeros(spatial_shape, dtype=np.int32)
    else:
        work_shape = spatial_shape

    # ── 2d. Integration step count ────────────────────────────────────────
    # Depends on the dynamics resolution: 200 steps when integrating at ~diam_mean (do_rescale),
    # (1/rescale)*200 when integrating at native resolution (Cellpose's niter rule).
    n_steps = 200 if do_rescale else max(1, int(round((1.0 / rescale) * 200)))

    # ── 3. Scale and mask flows ───────────────────────────────────────────
    # Raw network output ≈ ±5 (5x targets); divide by 5 for ≈ ±1 px/step, then zero background.
    Gv = (Gv * fg_mask / 5.0).astype(np.float32)
    Gh = (Gh * fg_mask / 5.0).astype(np.float32)
    if Gz is not None:
        Gz = (Gz * fg_mask / 5.0).astype(np.float32)

    # ── 4. Foreground pixel coordinates ──────────────────────────────────
    fg_coords = np.stack(np.nonzero(fg_mask), axis=1)  # (N, ndim)

    # ── 5. Resolution slice matching ndim (stored as [z, y, x]) ───────────
    res = np.array(resolution[-ndim:], dtype=np.float32)

    # Ordered flow tuple: (Gz, Gv, Gh) for 3D, (Gv, Gh) for 2D
    flow_comps: List[NDArray] = ([Gz, Gv, Gh] if Gz is not None else [Gv, Gh])  # type: ignore[list-item]

    # ── 6. Euler integration ──────────────────────────────────────────────
    print(f"  Flow integration (cellpose): {len(fg_coords):,} foreground pixels, {n_steps} steps "
          f"(rescale={rescale:.3f}, work_shape={work_shape}) ...")
    final_pos = _euler_integrate(flow_comps, fg_coords, n_steps, res)

    # ── 7. Cluster convergence positions into instances ───────────────────
    # Cellpose: histogram peak detection + 5-step 3×3 expansion.
    print("  Clustering convergence positions ...")
    labels = _cluster_to_instances(final_pos, fg_coords, work_shape)

    # ── 8. Optional flow error check (2D only, as Cellpose) ───────────────
    # Regenerates each mask's flow by diffusion and removes masks whose flow disagrees with the network
    # (over-segmentation fragments).
    if flow_threshold > 0.0 and int(labels.max()) > 0 and not is_3d:
        print(f"  Flow error check (threshold={flow_threshold}) ...")
        errors = _flow_error(Gv, Gh, labels)
        n_before = int(labels.max())
        labels = _remove_bad_flow_masks(labels, errors, flow_threshold)
        n_removed = n_before - int(labels.max())
        if n_removed:
            print(f"    Removed {n_removed} instance(s) with inconsistent flow.")

    # ── 9. Resize labels back to native resolution (Cellpose: resize_image
    #      with nearest-neighbour interpolation) ───────────────────────────
    if do_rescale:
        labels = _resize_spatial(labels, spatial_shape, order=0).astype(np.int32)

    return labels