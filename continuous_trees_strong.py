"""
Continuous vessel-tree segmentation from network probability maps
(variant that also keeps strong, unconnected detections).

Same pipeline as continuous_trees.py, plus step 8:
  8. Strong isolated pieces: continuity of the trees has priority, but a detected piece
     that could not be connected to any tree is still included when the network is
     confident about it (mean centreline probability >= --strong-prob and centreline
     length >= --strong-min-len). Such pieces are written separately to
     <out>_<class>_isolated.tif and listed in the report; pieces mostly covered by the
     other class's output are left out. --strong-prob 1.1 disables this step.

Every output vessel tree is a single connected component rooted at the optic disc (OD).
Pipeline per class (artery / vein):
  1. Hysteresis threshold of the class probability (seeds > t_high, grown through > t_low).
  2. Root trees = components that touch the OD disc.
  3. Gap bridging: minimal-cost paths (Dijkstra / geodesic) from the trees to every
     detached fragment, over a cost that is ~0 inside detected vessels and 1 - q elsewhere,
     where q = max(class prob, vessel prob where this class wins). A fragment is attached
     only if its gap cost is below `max_gap_cost`; paths are drawn with the local vessel width.
  4. Keep only trees that start at the OD (touching it, or major trees whose trunk starts
     near it). A kept tree that does not reach the disc (typically cut off by a stretch the
     network labelled as the other class) is linked to the disc trees along the cheapest
     path through any vessel evidence, starting from its trunk end.
  5. Optional spur pruning (removes terminal branches shorter than `prune_len`
     without breaking connectivity).
  6. Optional tip extension (needs the CLAHE image, --clahe): every terminal branch at least
     `--ext-min-branch` px long is traced onward along a Frangi tubeness map of the CLAHE
     green channel, within +-30 deg of its heading, snapping to the ridge centre, until the
     evidence drops below `--ext-stop`. Extensions are drawn from the tip, so trees stay
     continuous.
  7. Border smoothing ("hose" regularisation, ported from VesselDiameterAnalyzer.java):
     every branch's diameter is smoothed over `--border-smoothing` x its median diameter
     and its centreline over half of that, then the vessel is redrawn with parallel,
     smooth borders. 0 disables it. The original skeleton is kept, so continuity holds.

Usage:
  python continuous_trees_strong.py art.tif vei.tif vessels_ch1.tif --od-mask disc_mask.tif --out out_prefix \
         [--clahe image_CLAHE.tif] [--border-smoothing 1.5]
  (instead of --od-mask you can give the disc centre by hand: --od Y X)
  (optionally --gt-art mask.tif --gt-vei mask.tif to print metrics)
"""
import argparse
import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import filters, morphology, graph

S8 = np.ones((3, 3), bool)


def disk_mask(shape, cy, cx, r):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def components_touching(b, region):
    lab, n = ndi.label(b, S8)
    ids = np.unique(lab[region & b])
    ids = ids[ids > 0]
    return np.isin(lab, ids), lab, n


def near_end_zone(f, dt, margin):
    """Pixels of fragment f that lie close to one of its skeleton end points."""
    fsk = morphology.skeletonize(f)
    nb = ndi.convolve(fsk.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant')
    ends = fsk & (nb == 2)
    if not ends.any():
        return f
    rad = float(np.median(dt[fsk])) if fsk.any() else 3.0
    return f & ndi.binary_dilation(ends, morphology.disk(int(2 * rad + margin)))


def prune_spurs(mask, prune_len):
    """Remove terminal skeleton branches shorter than prune_len, rebuild the mask."""
    if prune_len <= 0:
        return mask
    sk = morphology.skeletonize(mask)
    k = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]])
    cur = sk.copy()
    for _ in range(prune_len):                      # erode endpoints
        nb = ndi.convolve(cur.astype(np.uint8), k, mode='constant')
        cur &= ~(nb == 11)
    # regrow from surviving endpoints along the original skeleton
    nb = ndi.convolve(cur.astype(np.uint8), k, mode='constant')
    front = nb == 11
    grown = cur.copy()
    for _ in range(prune_len):
        front = ndi.binary_dilation(front, S8) & sk & ~grown
        if not front.any():
            break
        grown |= front
    # rebuild: keep mask pixels whose nearest skeleton pixel survived
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    return mask & grown[iy, ix]


def od_from_mask(path, margin=30, shape=None):
    """Optic disc from a binary mask image (TIF or PNG, white disc on black).

    Centre = centroid of the largest object, radius = equivalent-circle radius.
    Returns ((y, x), radius, region): region is the mask dilated by `margin` px (the
    network often fades just inside the disc edge, so vessels starting at the rim must
    still touch the region).
    Robust to: RGB / RGBA / palette images (the alpha channel is ignored), 0/1 or 0/255
    values, inverted masks (black disc on white) and a mask whose size differs from the
    probability maps (`shape`): it is resized to `shape` with nearest-neighbour sampling."""
    if path.lower().endswith(('.tif', '.tiff')):
        m = np.asarray(tifffile.imread(path))
        if m.ndim == 3 and m.shape[0] <= 4 and m.shape[-1] > 4:   # channels-first TIFF
            m = np.moveaxis(m, 0, -1)
        if m.ndim == 3 and m.shape[-1] == 4:                        # drop alpha
            m = m[..., :3]
    else:
        from PIL import Image
        im = Image.open(path)
        if im.mode in ('P', 'PA', 'LA', 'RGBA', 'CMYK', 'YCbCr', 'I;16'):
            im = im.convert('RGB') if im.mode != 'LA' else im.convert('L')
        m = np.asarray(im)
    if m.ndim == 3:
        m = m.max(axis=-1)
    return od_center(m, margin=margin, shape=shape, name=path)


def od_center(mask, margin=30, shape=None, name='array'):
    """Optic disc from a 2-D ndarray holding two values: the disc in white (the higher
    value, e.g. 1, 255 or True) and the background in black (0 / False).

    Same processing and return value as od_from_mask: ((y, x), radius, region), where the
    centre is the centroid of the largest object, radius the equivalent-circle radius and
    region the disc dilated by `margin` px. If `shape` is given and differs from the mask
    shape, the mask is resized to it with nearest-neighbour sampling."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f'optic disc mask must be a 2-D array, got shape {m.shape}')
    if m.dtype == bool:
        m = m.copy()
    else:
        m = m.astype(np.float64)
        lo, hi = float(m.min()), float(m.max())
        m = m > (lo + hi) / 2.0 if hi > lo else np.zeros(m.shape, bool)
    if m.mean() > 0.5:                   # black disc on white background
        m = ~m
    if shape is not None and m.shape != tuple(shape):
        print(f'note: disc mask is {m.shape[1]}x{m.shape[0]} px, probability maps are '
              f'{shape[1]}x{shape[0]} px; resizing the mask')
        zy, zx = shape[0] / m.shape[0], shape[1] / m.shape[1]
        iy = np.minimum((np.arange(shape[0]) / zy).astype(int), m.shape[0] - 1)
        ix = np.minimum((np.arange(shape[1]) / zx).astype(int), m.shape[1] - 1)
        m = m[iy[:, None], ix[None, :]]
    lab, n = ndi.label(m)
    if n == 0:
        raise RuntimeError(f'optic disc mask {name} is empty')
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    cy, cx = ndi.center_of_mass(m)
    radius = float(np.sqrt(m.sum() / np.pi))
    region = ndi.distance_transform_edt(~m) <= margin
    return (int(round(cy)), int(round(cx))), radius, region


def trunk_root(f, dt, win=51, od_local=None, wide_frac=0.6):
    """Root of a vessel tree: vessels start at the optic disc and are widest there, so the
    root is the skeleton end point closest to the disc among the 'wide' end points (width
    >= wide_frac x the widest end). Without an OD position the widest end is used.
    Returns (y, x, width) in the coordinates of f, or None."""
    sk = morphology.skeletonize(f)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant')
    ends = np.argwhere(sk & (nb == 2))
    if len(ends) == 0:
        return None
    wloc = ndi.maximum_filter(np.where(f, dt, 0), size=win)
    w = wloc[ends[:, 0], ends[:, 1]]
    if od_local is None:
        k = int(np.argmax(w))
    else:
        cand = np.flatnonzero(w >= wide_frac * w.max())
        dist = np.hypot(ends[cand, 0] - od_local[0], ends[cand, 1] - od_local[1])
        k = int(cand[np.argmin(dist)])
    return int(ends[k, 0]), int(ends[k, 1]), float(2 * w[k])


def find_roots(b, od, od_radius=180, root_radius=400, min_tree_frac=0.05, warn_frac=0.15,
               od_region=None):
    """Select every vessel tree that begins at the optic disc.

    A component of `b` is a root tree when
      (a) it touches the OD disc (radius od_radius), or
      (b) it is a major tree (>= min_tree_frac of the vessel area) whose trunk root (its
          widest end point) lies within root_radius of the OD point.
    (b) catches trees whose trunk fades inside the disc (the network is often weak there),
    so the upper and lower arcades are both kept even when the OD point is not centred.
    Returns (root_mask, trees, warnings); `trees` lists every major tree with its trunk root
    and whether it was kept; a warning is issued for large trees that were not kept."""
    shape = b.shape
    lab, n = ndi.label(b, S8)
    if n == 0:
        return np.zeros(shape, bool), [], ['no vessels detected']
    od_reg = od_region if od_region is not None else disk_mask(shape, od[0], od[1], od_radius)
    touching = set(np.unique(lab[od_reg & b]).tolist()) - {0}
    areas = ndi.sum(b, lab, range(1, n + 1))
    total = areas.sum()
    dt = ndi.distance_transform_edt(b)
    objs = ndi.find_objects(lab)
    keep, trees, warnings_ = set(touching), [], []
    for i in np.argsort(areas)[::-1] + 1:
        frac = areas[i - 1] / total
        if frac < min_tree_frac:
            break
        sl = objs[i - 1]
        tr = trunk_root(lab[sl] == i, dt[sl], od_local=(od[0] - sl[0].start, od[1] - sl[1].start))
        if tr is None:
            continue
        ry, rx, w = tr[0] + sl[0].start, tr[1] + sl[1].start, tr[2]
        dist = float(np.hypot(ry - od[0], rx - od[1]))
        kept = i in touching or dist <= root_radius
        if kept:
            keep.add(i)
        trees.append(dict(area_frac=round(float(frac), 3), trunk_root=(ry, rx),
                          trunk_width=round(w, 1), dist_to_od=round(dist), kept=bool(kept)))
        if not kept and frac >= warn_frac:
            warnings_.append(f'a large tree ({100 * frac:.0f}% of the vessel area, trunk at '
                             f'y={ry}, x={rx}) is {dist:.0f} px from the OD point and was NOT kept; '
                             f'check --od or increase --root-radius')
    root_mask = np.isin(lab, sorted(keep)) if keep else np.zeros(shape, bool)
    return root_mask, trees, warnings_


def link_detached_trees(out, p, p_other, ves, od_reg, trees, max_cost=60.0,
                        ves_weight=0.8, end_margin=10):
    """Connect every kept tree that does not reach the optic disc to the trees that do.

    Such a tree (kept because its trunk starts near the disc) is usually cut from the main
    tree by a stretch the network labelled as the OTHER class, so the link is searched on a
    class-agnostic cost  1 - max(p, p_other, ves_weight * ves)  (any vessel evidence is
    cheap), starting from the tree's trunk end. The path is drawn with ~the trunk width.
    Trees that cannot be linked within `max_cost` stay as separate trees with a warning."""
    lab, n = ndi.label(out, S8)
    disc_ids = np.setdiff1d(np.unique(lab[od_reg & out]), [0])
    other_ids = np.setdiff1d(np.arange(1, n + 1), disc_ids)
    if len(disc_ids) == 0 or len(other_ids) == 0:
        return out, 0, []
    main = np.isin(lab, disc_ids)
    q = np.maximum(np.maximum(p, p_other), ves_weight * ves)
    cost = np.clip(1.0 - q, 0.02, 1.0).astype(np.float64)
    cost[main] = 0.01
    mcp = graph.MCP_Geometric(cost)
    cum, _ = mcp.find_costs(np.argwhere(main))
    dt = ndi.distance_transform_edt(out)
    objs = ndi.find_objects(lab)
    roots_list = [t['trunk_root'] for t in trees if t.get('kept')]
    linked, warns = 0, []
    add = np.zeros(out.shape, bool)
    for i in other_ids:
        sl = objs[i - 1]
        f = lab[sl] == i
        # start from the trunk end (widest end) if known, otherwise from any end
        zone = None
        for (ry, rx) in roots_list:
            if sl[0].start <= ry < sl[0].stop and sl[1].start <= rx < sl[1].stop and f[ry - sl[0].start, rx - sl[1].start]:
                w = max(4.0, 2 * float(dt[ry, rx]))
                zone = f & disk_mask(f.shape, ry - sl[0].start, rx - sl[1].start, int(2 * w + end_margin + 20))
                break
        if zone is None or not zone.any():
            zone = near_end_zone(f, dt[sl], end_margin)
        c = np.where(zone, cum[sl], np.inf)
        k = np.unravel_index(np.argmin(c), c.shape)
        ys, xs = np.nonzero(f)
        where = f'y={int(ys.mean()) + sl[0].start}, x={int(xs.mean()) + sl[1].start}'
        if not np.isfinite(c[k]) or c[k] > max_cost:
            warns.append(f'a tree around {where} does not reach the optic disc and could not be '
                         f'linked to it (link cost {c[k]:.0f} > {max_cost:.0f}); kept as a separate tree')
            continue
        end = (k[0] + sl[0].start, k[1] + sl[1].start)
        tr = np.array(mcp.traceback(end))
        r = int(np.clip(round(np.median(dt[sl][morphology.skeletonize(f)]) * 1.1), 2, 8))
        m = np.zeros(out.shape, bool)
        m[tr[:, 0], tr[:, 1]] = True
        add |= ndi.binary_dilation(m, morphology.disk(r))
        linked += 1
    return out | add, linked, warns


def _gap_follows_fragment(fsk, k, tr, sl, max_angle=45.0, back=25, ahead=60):
    """True if the bridge leaving the fragment continues the fragment's direction.
    fsk: fragment skeleton (slice coords); k: attach pixel (slice coords); tr: bridge path
    in image coords running from the tree (tr[0]) to the fragment (tr[-1])."""
    ends = np.argwhere(fsk & (ndi.convolve(fsk.astype(np.uint8), np.ones((3, 3), np.uint8),
                                           mode='constant') == 2))
    if len(ends) == 0 or len(tr) < 3:
        return True
    e = ends[np.argmin(np.hypot(ends[:, 0] - k[0], ends[:, 1] - k[1]))]
    d, _ = _tip_direction(fsk, int(e[0]), int(e[1]), back=back)
    if d is None:
        return True
    e_img = np.array([e[0] + sl[0].start, e[1] + sl[1].start], float)
    # point on the bridge `ahead` px away from the fragment (or the tree end of the bridge)
    p = tr[max(0, len(tr) - 1 - ahead)].astype(float)
    v = p - e_img
    nv = np.hypot(*v)
    if nv < 5:
        return True
    return float(np.dot(d, v / nv)) >= np.cos(np.deg2rad(max_angle))


def segment_class(p, p_other, ves, od, od_radius=180, t_low=0.2, t_high=0.7,
                  min_frag=60, max_gap_cost=25.0, prune_len=0, ves_weight=0.8,
                  end_margin=10, root_radius=400, min_tree_frac=0.05, od_region=None,
                  link_max_cost=60.0, gap_ref_len=150, gap_max_scale=4.0, gap_max_angle=45.0,
                  extra=None):
    """extra: optional mask of candidate fragments taken from the OTHER class
    (fragments that could not be attached to their own tree)."""
    shape = p.shape
    b = filters.apply_hysteresis_threshold(p, t_low, t_high)
    b = morphology.remove_small_objects(b, min_frag, connectivity=2)
    # roots are chosen from this class's own detections only (never from foreign fragments)
    own_tree, trees, root_warn = find_roots(b, od, od_radius, root_radius, min_tree_frac,
                                            od_region=od_region)
    roots = own_tree
    if extra is not None:
        # keep a foreign fragment only if it touches this class's tree near one of its
        # ends (a branch) or not at all; touching in the middle means it CROSSES the tree.
        el, en = ndi.label(extra, S8)
        tz = ndi.binary_dilation(own_tree, iterations=3)
        edt = ndi.distance_transform_edt(extra)
        keep = np.zeros(shape, bool)
        for i, sl in enumerate(ndi.find_objects(el), 1):
            f = el[sl] == i
            ov = f & tz[sl]
            if ov.any() and (ov & ~near_end_zone(f, edt[sl], end_margin)).sum() > 0.25 * ov.sum():
                continue
            keep[sl] |= f
        b = b | keep
        foreign = keep
    else:
        foreign = np.zeros(shape, bool)

    tree, lab, n = components_touching(b, roots)
    if not tree.any():
        msg = (f'no vessel tree of this class starts at the optic disc (centre y={od[0]}, '
               f'x={od[1]}); output is empty - check --od / --od-mask / --root-radius')
        empty = np.zeros(shape, bool)
        return empty, empty.copy(), b.copy(), dict(major_trees=0, tree_list=trees,
                                                   warnings=root_warn + [msg])

    # cost map
    q = np.maximum(p, ves_weight * ves * (p >= p_other))
    cost = np.clip(1.0 - q, 0.02, 1.0).astype(np.float64)
    cost[b] = 0.01                       # travelling inside detected vessels is ~free
    mcp = graph.MCP_Geometric(cost)
    starts = np.argwhere(tree)
    cum, _ = mcp.find_costs(starts)

    dt = ndi.distance_transform_edt(b)
    paths = np.zeros(shape, bool)
    radii = {}
    frag_ids = np.setdiff1d(np.unique(lab[b & ~tree]), [0])
    objs = ndi.find_objects(lab)
    n_att, n_rej = 0, 0
    rejected = np.zeros(shape, bool)
    for fid in frag_ids:
        sl = objs[fid - 1]
        f = lab[sl] == fid
        # A branch joins its parent at one of its END points; a vessel that touches the
        # tree in its middle is a crossing, not a branch -> only allow bridges from ends.
        c = np.where(near_end_zone(f, dt[sl], end_margin), cum[sl], np.inf)
        k = np.unravel_index(np.argmin(c), c.shape)
        # Longer fragments are more certainly real vessels, so they may cross a longer weak
        # stretch: the budget grows with sqrt(skeleton length / gap_ref_len), up to
        # gap_max_scale x max_gap_cost. Gaps beyond the base budget must continue the
        # fragment's own direction (within gap_max_angle degrees).
        fsk = morphology.skeletonize(f)
        flen = int(fsk.sum())
        budget = max_gap_cost * min(gap_max_scale, max(1.0, np.sqrt(flen / gap_ref_len)))
        if (foreign[sl] & f).any():          # pieces taken from the other class: base budget
            budget = max_gap_cost
        if c[k] > budget:
            n_rej += 1
            rejected[sl] |= f & ~foreign[sl]
            continue
        end = (k[0] + sl[0].start, k[1] + sl[1].start)
        tr = np.array(mcp.traceback(end))
        if c[k] > max_gap_cost and not _gap_follows_fragment(fsk, k, tr, sl, gap_max_angle):
            n_rej += 1
            rejected[sl] |= f & ~foreign[sl]
            continue
        r = int(max(2, round(np.median(dt[sl][f & (dt[sl] > 0)]) if f.any() else 2)))
        radii.setdefault(r, []).append(tr)
        n_att += 1
    for r, trs in radii.items():
        m = np.zeros(shape, bool)
        for tr in trs:
            m[tr[:, 0], tr[:, 1]] = True
        paths |= ndi.binary_dilation(m, morphology.disk(r))

    out = b | paths
    out, _, _ = components_touching(out, roots)            # continuity by construction
    # trees kept for their trunk position but not reaching the disc -> link them to it
    od_reg = od_region if od_region is not None else disk_mask(shape, od[0], od[1], od_radius)
    out, n_linked, link_warn = link_detached_trees(out, p, p_other, ves, od_reg, trees,
                                                   max_cost=link_max_cost,
                                                   ves_weight=ves_weight, end_margin=end_margin)
    out = prune_spurs(out, prune_len)
    out, _, _ = components_touching(out, roots)
    info = dict(major_trees=sum(t['kept'] for t in trees), fragments=len(frag_ids),
                attached=n_att, rejected=n_rej, bridge_px=int((paths & ~b).sum()))
    info['linked_trees'] = n_linked
    info['tree_list'] = trees
    info['warnings'] = root_warn + link_warn
    if extra is not None:
        info['swapped_px'] = int((out & extra).sum())
    return out, paths & ~b, rejected, info


def segment_both(art, vei, ves, od, swap=True, **kw):
    """Pass 1: each class independently. Pass 2 (swap): fragments rejected by one class
    (not connectable to its own trees) are offered to the other class; if they connect
    cheaply there, they are re-labelled. Every tree stays continuous and rooted at the OD."""
    a1, ab, arej, ai = segment_class(art, vei, ves, od, **kw)
    v1, vb, vrej, vi = segment_class(vei, art, ves, od, **kw)
    if not swap:
        return (a1, ab, ai, arej), (v1, vb, vi, vrej)
    a2, ab, arej2, ai = segment_class(art, vei, ves, od, extra=vrej, **kw)
    v2, vb, vrej2, vi = segment_class(vei, art, ves, od, extra=arej, **kw)
    return (a2, ab, ai, arej2), (v2, vb, vi, vrej2)


# ----------------------------------------------------------------------------------------
# Tip extension: continue each branch from its end along the CLAHE tubeness response.
# ----------------------------------------------------------------------------------------
def strong_isolated_pieces(rejected, p, tree, other_out, min_prob=0.6, min_len=100,
                           max_other_overlap=0.2):
    """Pieces that could not be connected to any tree but are confidently detected.

    A piece of `rejected` (this class's own unconnected detections) is kept when the mean
    probability along its centreline is >= min_prob and the centreline is >= min_len px
    long, unless more than max_other_overlap of it is covered by the other class's output
    (then the class of the piece is doubtful). Returns (mask, list of piece descriptions)."""
    cand = rejected & ~tree
    lab, n = ndi.label(cand, S8)
    keep = np.zeros(cand.shape, bool)
    pieces = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        f = lab[sl] == i
        sk = morphology.skeletonize(f)
        L = int(sk.sum())
        if L < min_len:
            continue
        pm = float(p[sl][sk].mean())
        if pm < min_prob:
            continue
        if (f & other_out[sl]).sum() > max_other_overlap * f.sum():
            continue
        keep[sl] |= f
        ys, xs = np.nonzero(f)
        pieces.append(dict(length=L, mean_prob=round(pm, 2), px=int(f.sum()),
                           at=(int(ys.mean()) + sl[0].start, int(xs.mean()) + sl[1].start)))
    return keep, pieces


def compute_tubeness(clahe, sigmas=(1.5, 2.5, 3.5), fov_erode=60):
    """Frangi vesselness of the CLAHE green channel (dark ridges), computed at half
    resolution and normalised so that 1.0 = 99.5th percentile inside the field of view."""
    g = clahe[..., 1] if clahe.ndim == 3 else clahe
    g = g.astype(np.float32)
    g2 = ndi.zoom(g, 0.5, order=1) / max(g.max(), 1)
    fr = filters.frangi(g2, sigmas=list(sigmas), black_ridges=True, beta=0.5, gamma=None)
    fr = ndi.zoom(fr, 2, order=1)
    full = np.zeros(g.shape, np.float32)
    h, w = min(fr.shape[0], g.shape[0]), min(fr.shape[1], g.shape[1])
    full[:h, :w] = fr[:h, :w]
    fov = ndi.binary_erosion(g > 15, iterations=fov_erode)
    full[~fov] = 0
    return np.clip(full / (np.percentile(full[fov], 99.5) + 1e-9), 0, 2), fov


def _tip_direction(sk, y, x, back=20, measure=0):
    """Walk `back` pixels along the skeleton from end point (y, x); return unit direction
    pointing outwards (from the walked point to the tip)."""
    prev, cur = None, (y, x)
    walked, dir_pt = 0, None
    for _ in range(max(back, measure)):
        nxt = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (cur[0] + dy, cur[1] + dx)
                if (dy or dx) and q != prev and 0 <= q[0] < sk.shape[0] and 0 <= q[1] < sk.shape[1] and sk[q]:
                    if nxt is not None:      # reached a junction
                        nxt = None
                        break
                    nxt = q
            else:
                continue
            break
        if nxt is None:
            break
        prev, cur = cur, nxt
        walked += 1
        if walked == back:
            dir_pt = cur
    if dir_pt is None:
        dir_pt = cur
    d = np.array([y - dir_pt[0], x - dir_pt[1]], float)
    n = np.hypot(*d)
    return (d / n if n >= 5 else None), walked


def extend_tips(tree, p, p_other, tube, fov, od_reg, step=8, max_turn=30, stop=0.3,
                max_weak=1, max_len=800, w_tube=1.0, other_thr=0.5, max_other_steps=6,
                min_branch=60, max_radius=4, raw_stop=0.2):
    """Extend every terminal branch of `tree` by step-wise tracing.

    At each step the candidate directions within +-max_turn degrees of the current heading
    are scored by the mean evidence E = max(p, w_tube * tube) along the step; the best one
    is taken (small penalty for turning). Tracing stops when E < stop for more than
    `max_weak` consecutive steps, when it leaves the field of view, re-enters the tree,
    runs along the other class for more than `max_other_steps` steps (i.e. it is following
    the other vessel rather than crossing it), or after max_len pixels.
    The traced path is drawn with the vessel radius measured at the tip, so the extension
    is always attached to the tree -> continuity is preserved."""
    H, W = tree.shape
    ev_raw = np.maximum(p, w_tube * tube)
    ev = ndi.maximum_filter(ev_raw, size=5)   # tolerate a 2-px offset from the thin ridge
    sk = morphology.skeletonize(tree)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant')
    ends = np.argwhere(sk & (nb == 2) & ~od_reg)
    dt = ndi.distance_transform_edt(tree)
    near_tree = ndi.binary_dilation(tree, iterations=3)
    angles_std = np.deg2rad(np.arange(-max_turn, max_turn + 1, 7.5))
    angles_first = np.deg2rad(np.arange(-1.5 * max_turn, 1.5 * max_turn + 1, 7.5))
    offs = np.arange(-3, 4)
    t = np.linspace(0, 1, step + 1)[1:]
    ext = np.zeros(tree.shape, bool)
    n_ext, lengths = 0, []
    for (y, x) in ends:
        d, branch_len = _tip_direction(sk, y, x, measure=min_branch)
        if d is None or branch_len < min_branch:     # short stub -> do not extend
            continue
        r = int(np.clip(round(dt[max(0, y - 3):y + 4, max(0, x - 3):x + 4].max() * 0.9), 2, max_radius))
        pos = np.array([y, x], float)
        path, weak, other_run, length = [], 0, 0, 0
        while length < max_len:
            best, best_s, best_pts = None, -1, None
            for a in (angles_first if length == 0 else angles_std):
                ca, sa = np.cos(a), np.sin(a)
                nd = np.array([ca * d[0] - sa * d[1], sa * d[0] + ca * d[1]])
                pts = pos[None] + t[:, None] * step * nd[None]
                iy, ix = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
                if iy.min() < 0 or ix.min() < 0 or iy.max() >= H or ix.max() >= W:
                    continue
                s = ev[iy, ix].mean() - 0.002 * abs(np.rad2deg(a))
                if s > best_s:
                    best, best_s, best_pts = nd, s, (iy, ix)
            if best is None or not fov[best_pts[0][-1], best_pts[1][-1]]:
                break
            weak = weak + 1 if best_s < stop else 0
            if weak > max_weak:
                break
            other_run = other_run + 1 if (p_other[best_pts].mean() > other_thr and
                                          p[best_pts].mean() < other_thr) else 0
            if other_run > max_other_steps:
                break
            pos = pos + step * best
            # snap onto the ridge centre: best raw evidence across +-3 px perpendicular
            perp = np.array([-best[1], best[0]])
            cand = pos[None] + offs[:, None] * perp[None]
            cy = np.clip(np.round(cand[:, 0]).astype(int), 0, H - 1)
            cx = np.clip(np.round(cand[:, 1]).astype(int), 0, W - 1)
            k = int(np.argmax(ev_raw[cy, cx]))
            newpos = cand[k]
            seg = np.linspace(pos - step * best, newpos, step + 1)[1:]
            best_pts = (np.clip(np.round(seg[:, 0]).astype(int), 0, H - 1),
                        np.clip(np.round(seg[:, 1]).astype(int), 0, W - 1))
            if raw_stop is not None and ev_raw[best_pts].mean() < raw_stop:
                weak += 1
                if weak > max_weak:
                    break
            mv = newpos - (pos - step * best)
            pos = newpos
            d = 0.6 * d + 0.4 * mv / np.hypot(*mv)
            d /= np.hypot(*d)
            path.append(best_pts)
            length += step
            if length > 3 * step and near_tree[best_pts[0][-1], best_pts[1][-1]]:
                break                                  # reached the tree again
        # drop trailing weak steps
        path = path[:len(path) - weak] if weak else path
        if len(path) < 2:
            continue
        m = np.zeros(tree.shape, bool)
        for iy, ix in path:
            m[iy, ix] = True
        sl = ndi.find_objects(m.astype(np.uint8))[0]
        pad = r + 2
        sl = (slice(max(0, sl[0].start - pad), sl[0].stop + pad),
              slice(max(0, sl[1].start - pad), sl[1].stop + pad))
        ext[sl] |= ndi.binary_dilation(m[sl], morphology.disk(r))
        n_ext += 1
        lengths.append(len(path) * step)
    new = ext & ~tree
    info = dict(tips=len(ends), extended=n_ext, ext_px=int(new.sum()),
                median_ext_len=float(np.median(lengths)) if lengths else 0.0)
    return tree | ext, new, info


# ----------------------------------------------------------------------------------------
# Border smoothing ("hose" regularisation), ported from VesselDiameterAnalyzer.java
# (regularizeBranch + gaussianArc + helpers, same semantics as the Java code).
# ----------------------------------------------------------------------------------------
def _median_filter_nearest(x, size):
    """VesselDiameterAnalyzer.medianFilter: scipy median_filter, mode 'nearest';
    even sizes take the upper median."""
    n = len(x)
    lo = size // 2
    idx = np.clip(np.arange(n)[:, None] - lo + np.arange(size)[None, :], 0, n - 1)
    return np.sort(x[idx], axis=1)[:, size // 2]


def _fill_nan(x):
    """VesselDiameterAnalyzer.fillNaN: linear interpolation of NaN gaps,
    constant extrapolation at the ends (numpy.interp)."""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if not ok.any() or ok.all():
        return x.copy()
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok])


def gaussian_arc(v, s, sigma):
    """VesselDiameterAnalyzer.gaussianArc: Gaussian smoothing of samples placed at
    (non-uniform) arc lengths s, truncated at 3 sigma; at the ends the signal is
    odd-reflected around the end point (preserves linear trends, so tapering vessels
    are not flattened at their ends)."""
    v = np.asarray(v, float)
    s = np.asarray(s, float)
    n = len(v)
    out = np.empty(n)
    L = s[-1]
    lim = 3 * sigma
    inv2 = 0.5 / (sigma * sigma)
    lo_idx = np.searchsorted(s, s - lim, side='left')
    hi_idx = np.searchsorted(s, s + lim, side='right') - 1
    for k in range(n):
        sl = slice(lo_idx[k], hi_idx[k] + 1)
        d = s[sl] - s[k]
        w = np.exp(-d * d * inv2)
        acc = (w * v[sl]).sum()
        wsum = w.sum()
        if s[k] < lim:                                   # reflection at the start
            j = np.arange(1, n)
            j = j[s[j] <= lim - s[k] + 1e-9]
            d = -s[j] - s[k]
            w = np.exp(-d * d * inv2)
            acc += (w * (2 * v[0] - v[j])).sum()
            wsum += w.sum()
        if L - s[k] < lim:                               # reflection at the end
            j = np.arange(n - 2, -1, -1)
            j = j[L - s[j] <= lim - (L - s[k]) + 1e-9]
            d = (2 * L - s[j]) - s[k]
            w = np.exp(-d * d * inv2)
            acc += (w * (2 * v[-1] - v[j])).sum()
            wsum += w.sum()
        out[k] = acc / wsum
    return out


def regularize_branch(cr, cc, dS, strength):
    """VesselDiameterAnalyzer.regularizeBranch ("hose" regularisation).

    A real vessel changes calibre only gradually (over several diameters), so the
    diameter is smoothed with a Gaussian whose width is proportional to the branch's
    own median diameter (sigma_D = strength * median), and the centreline with half that
    width. A running median over ~2 sigma_D first removes residual bulges. Smoothing is
    done along arc length; the centreline end points stay anchored (weights ramp from 0 at
    the ends to 1 at 2 sigma_C), so branches stay attached at junctions.
    Returns new (cr, cc, dS)."""
    cr, cc, dS = (np.asarray(a, float).copy() for a in (cr, cc, dS))
    n = len(cr)
    if n < 3:
        return cr, cc, dS
    med = np.nanmedian(dS) if np.isfinite(dS).any() else np.nan
    if np.isnan(med) or med <= 0:
        return cr, cc, dS
    sigD = max(2.0, strength * med)
    sigC = max(2.0, 0.5 * strength * med)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(cr), np.diff(cc)))])
    d = _fill_nan(dS)
    mean_step = s[-1] / max(1, n - 1)
    win = int(round(2 * sigD / max(mean_step, 1e-6))) | 1
    if win >= 3:
        d = _median_filter_nearest(d, min(win, n if n % 2 == 1 else n - 1))
    dS = gaussian_arc(d, s, sigD)
    r = gaussian_arc(cr, s, sigC)
    c = gaussian_arc(cc, s, sigC)
    dEnd = np.minimum(s, s[-1] - s)
    w = np.minimum(1.0, dEnd / (2 * sigC))
    return (1 - w) * cr + w * r, (1 - w) * cc + w * c, dS


def _trace_branches(sk):
    """Split a 1-px skeleton into ordered branches (junction = >=3 neighbours), each
    extended at both ends with the adjacent junction pixel (as traceBranches in Java)."""
    H, W = sk.shape
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - 1
    junction = sk & (nb >= 3)
    body = sk & ~junction
    lab, n = ndi.label(body, S8)
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    branches = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        pts = np.argwhere(lab[sl] == i) + [sl[0].start, sl[1].start]
        pset = {(int(y), int(x)) for y, x in pts}

        def nbrs(p):
            return [(p[0] + dy, p[1] + dx) for dy, dx in offs if (p[0] + dy, p[1] + dx) in pset]
        start = next((p for p in sorted(pset) if len(nbrs(p)) <= 1), min(pset))
        path, seen, cur = [start], {start}, start
        while True:
            nxt = next((q for q in nbrs(cur) if q not in seen), None)
            if nxt is None:
                break
            path.append(nxt); seen.add(nxt); cur = nxt
        for side in (0, 1):
            y, x = path[0] if side == 0 else path[-1]
            for dy, dx in offs:
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and junction[yy, xx]:
                    if side == 0:
                        path.insert(0, (yy, xx))
                    else:
                        path.append((yy, xx))
                    break
        branches.append(np.array(path, float))
    return branches, junction


def _densify(r, c, v, step=0.5):
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(r), np.diff(c)))])
    if s[-1] == 0:
        return r, c, v
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.interp(t, s, r), np.interp(t, s, c), np.interp(t, s, v)


def smooth_borders(mask, strength=1.5, junction_margin=0.75):
    """Apply the hose regularisation to a binary vessel tree and redraw it.

    Glue around the Java step: the mask is skeletonised and split into branches; the
    diameter at every centreline point is read from the mask (2 * distance - 1); points
    closer than junction_margin * typical width to a junction are not trusted (junction
    blobs inflate the distance) and are re-interpolated, as in the Java pipeline. Each
    branch is then regularised and redrawn as disks of the smoothed diameter along the
    smoothed centreline. The original skeleton (1-px dilated) is always kept, so the
    tree stays exactly as connected as before."""
    if strength <= 0 or not mask.any():
        return mask
    from scipy.spatial import cKDTree
    H, W = mask.shape
    sk = morphology.skeletonize(mask)
    dt = ndi.distance_transform_edt(mask)
    branches, junction = _trace_branches(sk)
    jpts = np.argwhere(junction)
    jtree = cKDTree(jpts) if len(jpts) else None
    out = ndi.binary_dilation(sk, S8)
    for path in branches:
        iy, ix = path[:, 0].astype(int), path[:, 1].astype(int)
        d = np.maximum(2 * dt[iy, ix] - 1, 1.0)
        if jtree is not None and len(path) > 2:
            typ = np.median(d)
            near = jtree.query(path)[0] < max(junction_margin * typ, 3.0)
            if (~near).sum() >= 3:
                d = np.where(near, np.nan, d)
        cr, cc, dS = regularize_branch(path[:, 0], path[:, 1], d, strength)
        r, c, v = _densify(cr, cc, dS, 0.5)
        rmax = np.nanmax(v) / 2 + 1
        y0, y1 = max(int(np.floor(r.min() - rmax)), 0), min(int(np.ceil(r.max() + rmax)) + 1, H)
        x0, x1 = max(int(np.floor(c.min() - rmax)), 0), min(int(np.ceil(c.max() + rmax)) + 1, W)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist, k = cKDTree(np.c_[r, c]).query(np.c_[yy.ravel(), xx.ravel()],
                                              distance_upper_bound=rmax)
        inside = np.zeros(dist.shape, bool)
        ok = np.isfinite(dist)
        inside[ok] = dist[ok] <= v[k[ok]] / 2
        out[y0:y1, x0:x1] |= inside.reshape(yy.shape)
    return out


def metrics(pred, gt, od, od_radius):
    tp = (pred & gt).sum()
    lab, n = ndi.label(pred, S8)
    od_reg = disk_mask(pred.shape, od[0], od[1], od_radius)
    touching = len(np.setdiff1d(np.unique(lab[od_reg & pred]), [0]))
    gsk = morphology.skeletonize(gt)
    cl_rec = (gsk & ndi.binary_dilation(pred, iterations=2)).sum() / gsk.sum()
    return dict(dice=2 * tp / (pred.sum() + gt.sum()), prec=tp / pred.sum(), rec=tp / gt.sum(),
                centerline_recall=cl_rec, components=n, components_at_OD=touching)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('art'); ap.add_argument('vei'); ap.add_argument('ves')
    ap.add_argument('--od', nargs=2, type=int, help='optic disc centre: y x (row, column)')
    ap.add_argument('--od-mask', help='binary optic disc mask; replaces --od (centre and '
                                       'outline are taken from the mask)')
    ap.add_argument('--od-margin', type=int, default=30,
                    help='with --od-mask: vessels within this distance of the disc outline '
                         'count as starting at the disc')
    ap.add_argument('--od-radius', type=int, default=180,
                    help='vessels touching this disc around the OD point are roots')
    ap.add_argument('--root-radius', type=int, default=400,
                    help='major trees whose trunk (widest end) is within this distance of the '
                         'OD point are roots too')
    ap.add_argument('--gap-max-scale', type=float, default=4.0,
                    help='long fragments may bridge gaps up to this many times --max-gap-cost '
                         '(budget grows with sqrt(fragment length / 150 px)); 1 = off')
    ap.add_argument('--link-max-cost', type=float, default=60.0,
                    help='max cost of the path that links a tree to the disc trees when it does '
                         'not reach the disc itself (the path may run through either class)')
    ap.add_argument('--min-tree-frac', type=float, default=0.05,
                    help='a major tree holds at least this fraction of the vessel area')
    ap.add_argument('--t-low', type=float, default=0.2)
    ap.add_argument('--t-high', type=float, default=0.7)
    ap.add_argument('--max-gap-cost', type=float, default=25.0)
    ap.add_argument('--prune-len', type=int, default=0)
    ap.add_argument('--no-swap', action='store_true',
                    help='disable artery/vein re-labelling of unattachable fragments')
    ap.add_argument('--clahe', help='CLAHE-enhanced RGB image; enables tip extension')
    ap.add_argument('--ext-stop', type=float, default=0.3,
                    help='tip extension stops when evidence falls below this')
    ap.add_argument('--ext-min-branch', type=int, default=60,
                    help='only extend terminal branches at least this long (px)')
    ap.add_argument('--ext-max-len', type=int, default=800)
    ap.add_argument('--border-smoothing', type=float, default=1.5,
                    help='hose regularisation strength in multiples of the branch diameter '
                         '(as in VesselDiameterAnalyzer); 0 = off')
    ap.add_argument('--strong-prob', type=float, default=0.6,
                    help='unconnected pieces with mean centreline probability >= this are '
                         'included anyway (1.1 = never)')
    ap.add_argument('--strong-min-len', type=int, default=100,
                    help='minimum centreline length (px) of an included unconnected piece')
    ap.add_argument('--gt-art'); 
    ap.add_argument('--gt-vei')
    ap.add_argument('--out', default='seg')
    a = ap.parse_args()
    art = tifffile.imread(a.art).astype(np.float32)
    vei = tifffile.imread(a.vei).astype(np.float32)
    ves = tifffile.imread(a.ves).astype(np.float32)
    od_region = None
    if a.od_mask:
        a.od, rad, od_region = od_from_mask(a.od_mask, a.od_margin, shape=art.shape)
        a.od_radius = int(round(rad))
        # trunks start at the rim: search for them up to ~1.5 disc radii from the outline
        if a.root_radius == ap.get_default('root_radius'):
            a.root_radius = max(a.root_radius, int(round(rad + max(1.5 * rad, 150))))
        print(f'optic disc from mask: centre y={a.od[0]} x={a.od[1]}, radius {rad:.0f} px, '
              f'root radius {a.root_radius} px')
    elif a.od is None:
        ap.error('give either --od Y X or --od-mask MASK')
    kw = dict(od=a.od, od_radius=a.od_radius, t_low=a.t_low, t_high=a.t_high,
              max_gap_cost=a.max_gap_cost, prune_len=a.prune_len,
              root_radius=a.root_radius, min_tree_frac=a.min_tree_frac, od_region=od_region,
              link_max_cost=a.link_max_cost, gap_max_scale=a.gap_max_scale)
    res = segment_both(art, vei, ves, swap=not a.no_swap, **kw)
    if a.clahe:
        tube, fov = compute_tubeness(tifffile.imread(a.clahe))
        od_reg = od_region if od_region is not None else disk_mask(art.shape, a.od[0], a.od[1], a.od_radius)
        ext_kw = dict(stop=a.ext_stop, min_branch=a.ext_min_branch, max_len=a.ext_max_len)
        new_res = []
        for (out, bridges, info, rej), p, po in [(res[0], art, vei), (res[1], vei, art)]:
            # do not extend trunk ends at the disc (they would grow into the OD)
            no_ext = od_reg.copy()
            for t in info.get('tree_list', []):
                if t['kept']:
                    no_ext |= disk_mask(art.shape, *t['trunk_root'], 60)
            out, ext, einfo = extend_tips(out, p, po, tube, fov, no_ext, **ext_kw)
            info = dict(info, **{'ext_' + k: v for k, v in einfo.items()})
            new_res.append((out, bridges | ext, info, rej))
        res = new_res
    # strong unconnected pieces (added after the trees of both classes are final)
    isolated = []
    final = []
    for idx, (out, added, info, rej) in enumerate(res):
        p = art if idx == 0 else vei
        other_out = res[1 - idx][0]
        iso, pieces = strong_isolated_pieces(rej, p, out, other_out, a.strong_prob,
                                             a.strong_min_len)
        info = dict(info, isolated_pieces=len(pieces), isolated_px=int(iso.sum()))
        info['isolated_list'] = pieces
        isolated.append(iso)
        final.append((out, added, info))
    res = final
    if a.border_smoothing > 0:
        sm = []
        for (out, added, info), iso in zip(res, isolated):
            trees = smooth_borders(out, a.border_smoothing)
            iso_s = smooth_borders(iso, a.border_smoothing) & ~trees if iso.any() else iso
            sm.append((trees | iso_s, added, info))
            isolated[len(sm) - 1] = iso_s
        res = sm
    else:
        res = [(out | iso, added, info) for (out, added, info), iso in zip(res, isolated)]
    for name, iso in zip(('art', 'vei'), isolated):
        tifffile.imwrite(f'{a.out}_{name}_isolated.tif', (iso * 255).astype(np.uint8))
    for name, (out, bridges, info), gtf in [('art', res[0], a.gt_art), ('vei', res[1], a.gt_vei)]:
        tifffile.imwrite(f'{a.out}_{name}.tif', (out * 255).astype(np.uint8))
        tifffile.imwrite(f'{a.out}_{name}_added.tif', (bridges * 255).astype(np.uint8))  # bridges + extensions
        info = dict(info)
        tree_list, warns = info.pop('tree_list', []), info.pop('warnings', [])
        iso_list = info.pop('isolated_list', [])
        msg = f'{name}: {info}'
        if gtf:
            g = tifffile.imread(gtf) > 0
            msg += '  ' + ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}'
                                    for k, v in metrics(out, g, a.od, a.od_radius).items())
        print(msg)
        for t in tree_list:
            print(f"    tree: {100 * t['area_frac']:.0f}% of area, trunk at y={t['trunk_root'][0]} "
                  f"x={t['trunk_root'][1]} (width {t['trunk_width']:.0f} px), "
                  f"{t['dist_to_od']} px from OD -> {'kept' if t['kept'] else 'not kept'}")
        for q in iso_list:
            print(f"    unconnected strong piece kept: {q['length']} px long, mean probability "
                  f"{q['mean_prob']:.2f}, at y={q['at'][0]} x={q['at'][1]}")
        for w in warns:
            print(f'    WARNING ({name}): {w}')


if __name__ == '__main__':
    main()
