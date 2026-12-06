"""Tracing a dendrite inside a painted region: a skeleton graph, short gaps bridged, sub-pixel centring.

`path1d.fit_path_network`'s default tracer (`PathSettings.tracer == "skeleton"`). Within one painted region:

1. The thresholded dendrite (`path1d.enhance_path_image`) loses its one-pixel hairs to an opening, its small
   holes are filled and specks dropped, and it is thinned to a one-pixel skeleton.
2. The skeleton becomes a graph: junctions (pixels with three or more neighbours, clustered) and free ends are
   its nodes, the runs of pixels between them its edges. Spurs -- end branches shorter than
   `PathSettings.spur_px` -- are pruned, and isolated pieces shorter than `min_piece_px` dropped, until nothing
   changes; edges meeting at a node left with two are joined.
3. Short gaps are bridged (`bridge_gaps`). From each free end, the least-cost route to every other piece
   through the painted region, cost 1 / the dendrite's ridge response (Sato, at the scale of a faint, blurred
   dendrite). A route is a bridge only if it is short (`max_bridge_px`), nearly straight
   (`max_bridge_tortuosity`), continues the piece it leaves and the free end it reaches within
   `max_bridge_angle_deg` -- or, reaching the side of a piece (a branch whose base is faint), leaves its own
   piece within `max_side_join_angle_deg` -- and is brighter than the background beside it
   (`bridge_min_snr`). The acceptable ones join pieces cheapest first, at most once per pair (Kruskal). These
   rules were set on the painted masks of the WT day-1 analysis: they keep short breaks in the threshold along
   one dendrite and refuse jumps to cell-body blobs, to a neighbouring dendrite, and long stretches of faint
   signal.
4. Edges are chained through a junction where two of them continue nearly straight, so a primary stays one
   strand through its branch points and each branch is a strand of its own.
5. Each strand is smoothed, then centred to sub-pixel accuracy (`refine`): at every point a Gaussian plus
   background is fitted across the dendrite, the profiles averaged along the strand over 7 px where it is bright
   and up to 61 px where it is faint, and the point moved to the Gaussian's centre (offsets smoothed along the
   strand). Points within 8 px of a junction are left alone, the other branch spoiling their profile. The fits'
   widths give the dendrite's width along the strand.

Each strand comes back with which of its points lie on a bridge (`Strand.bridged`), so a bridged stretch can be
shown for checking, and the junctions it meets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

# Fixed parts of the method (the settings worth changing are `path1d.PathSettings`').
_K8 = np.ones((3, 3), dtype=int)
_HOLE_PX = 40            # holes in the threshold smaller than this are filled (no skeleton loops)
_SPECK_PX = 30           # threshold specks smaller than this (px) are dropped before thinning
_TANGENT_PX = 10.0       # how far from a node a branch's direction is measured
_STRAIGHT_THROUGH = -0.5  # two branches continue through a junction when their directions' dot product is below this
_RIDGE_SIGMAS = (3, 4, 5, 6)  # Sato scales for the bridging cost: a faint dendrite is broad and blurred
_PROFILE_AVG = (3, 12, 30)    # profiles averaged over +/- this many points, tried in turn until a fit holds
_JUNCTION_SKIP_PX = 8.0
_REFINE_ITERS = 2
_MIN_FIT_SNR = 4.0       # a cross-profile fit holds when its peak is this many times its residual SD
_TIP_PX = 10.0           # a free end's last px are unreliable (thinning hooks a blunt end sideways)
_BRIDGED_PX = 2.0        # a strand point is on a bridge when nearer one than this and farther from the skeleton


@dataclass
class Strand:
    """One traced dendrite strand: (n, 2) points as (y, x), sub-pixel."""

    path: np.ndarray
    raw: np.ndarray                       # the skeleton (and bridge) pixels it was traced through
    bridged: np.ndarray                   # (n,) bool: the point lies on a bridged gap
    width_px: np.ndarray                  # (n,) the dendrite's FWHM there (nan where no fit held)
    from_mask: bool = False               # traced on the painted pixels, the threshold having found nothing


@dataclass
class RegionTrace:
    strands: list[Strand] = field(default_factory=list)
    junctions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (k, 2) y, x
    n_bridges: int = 0


# --- geometry ---------------------------------------------------------------------------------


def _length(path: np.ndarray) -> float:
    return float(np.sqrt((np.diff(path, axis=0) ** 2).sum(axis=1)).sum()) if len(path) > 1 else 0.0


def densify(path: np.ndarray, spacing: float = 1.0) -> np.ndarray:
    """`path` resampled at even `spacing` (px) along its length (linear interpolation)."""
    path = np.asarray(path, dtype=float)
    if len(path) < 2:
        return path
    s = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(path, axis=0) ** 2).sum(axis=1)))])
    n = max(int(round(s[-1] / spacing)) + 1, 2)
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])])


def smooth_spline(path: np.ndarray, rms_px: float, spacing: float = 1.0) -> np.ndarray:
    """A cubic smoothing spline through `path` allowed `rms_px` of scatter, resampled every `spacing` px."""
    from scipy.interpolate import splev, splprep

    p = densify(path, 1.0)
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if len(p) < 5:
        return densify(p, spacing)
    try:
        tck, _ = splprep([p[:, 0], p[:, 1]], s=len(p) * rms_px**2, k=3)
    except Exception:
        return densify(p, spacing)
    y, x = splev(np.linspace(0.0, 1.0, max(int(_length(p) / spacing) + 1, 2)), tck)
    return densify(np.column_stack([y, x]), spacing)


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0))))


def _point_along(path: np.ndarray, px: float) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(path, axis=0) ** 2).sum(axis=1)))])
    return path[min(int(np.searchsorted(d, px)), len(path) - 1)]


def _end_heading(path: np.ndarray, at_start: bool) -> np.ndarray:
    """The unit direction a path is heading in as it reaches one end, measured between 30 and 10 px back from
    it -- clear of the hook thinning leaves at a blunt end."""
    p = path if at_start else path[::-1]
    if _length(p) < 2 * _TIP_PX:
        t = p[0] - p[-1]
    else:
        t = _point_along(p, _TIP_PX) - _point_along(p, 3 * _TIP_PX)
    n = np.linalg.norm(t)
    return t / n if n else t


def _out_tangent(path: np.ndarray, at_start: bool, px: float) -> np.ndarray:
    """Unit direction from one end of `path` into it, measured over `px`."""
    p = path if at_start else path[::-1]
    t = _point_along(p, px) - p[0]
    n = np.linalg.norm(t)
    return t / n if n else t


# --- skeleton -> graph ------------------------------------------------------------------------------


@dataclass
class Graph:
    nodes: dict = field(default_factory=dict)   # id -> (y, x)
    edges: dict = field(default_factory=dict)   # id -> (u, v, (n, 2) path from u to v)

    def incident(self, n: int) -> list[int]:
        return [k for k, (u, v, _p) in self.edges.items() if n in (u, v)]

    def degree(self, n: int) -> int:
        return sum((u == n) + (v == n) for u, v, _p in self.edges.values())

    def add_edge(self, u: int, v: int, path: np.ndarray) -> None:
        self.edges[max(self.edges, default=-1) + 1] = (u, v, path)


def _order_piece(pix: np.ndarray) -> np.ndarray:
    """A skeleton piece's pixels in order along its longest path (which drops the corner pixels thinning
    leaves at bends)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(pix)
    if n == 1:
        return pix.astype(float)
    index = {(int(y), int(x)): i for i, (y, x) in enumerate(pix)}
    rows, cols, weights = [], [], []
    for i, (y, x) in enumerate(pix):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                j = index.get((int(y) + dy, int(x) + dx))
                if j is not None and j != i:
                    rows.append(i)
                    cols.append(j)
                    weights.append(np.hypot(dy, dx))
    graph = coo_matrix((weights, (rows, cols)), shape=(n, n)).tocsr()

    def farthest(d):
        return int(np.argmax(np.where(np.isfinite(d), d, -1.0)))

    a = farthest(dijkstra(graph, directed=False, indices=0))
    dist, pred = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
    order = [farthest(dist)]
    while order[-1] != a:
        order.append(int(pred[order[-1]]))
    return pix[order[::-1]].astype(float)


def skeleton_graph(skel: np.ndarray) -> Graph:
    skel = np.asarray(skel, dtype=bool)
    neighbours = ndi.convolve(skel.astype(int), _K8, mode="constant") - 1
    junction = skel & (neighbours >= 3)
    jlab, nj = ndi.label(junction, structure=_K8)
    g = Graph()
    if nj:
        for j, c in enumerate(ndi.center_of_mass(junction, jlab, range(1, nj + 1)), start=1):
            g.nodes[j] = np.array(c, dtype=float)
    next_node = nj + 1
    plab, npieces = ndi.label(skel & ~junction, structure=_K8)
    for p, sl in enumerate(ndi.find_objects(plab), start=1):
        if sl is None:
            continue
        pix = np.argwhere(plab[sl] == p) + [sl[0].start, sl[1].start]
        path = _order_piece(pix)
        ends = []
        for end in (path[0], path[-1]):
            y, x = int(end[0]), int(end[1])
            window = jlab[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2]
            touching = np.unique(window[window > 0])
            if touching.size:
                ends.append(int(touching[0]))
            else:
                g.nodes[next_node] = end.copy()
                ends.append(next_node)
                next_node += 1
        u, v = ends
        if len(path) == 1 and u == v:
            continue
        g.add_edge(u, v, np.vstack([g.nodes[u], path, g.nodes[v]]))
    return g


def _join_degree_two(g: Graph) -> None:
    changed = True
    while changed:
        changed = False
        for n in list(g.nodes):
            inc = g.incident(n)
            if len(inc) != 2:
                continue
            (u1, v1, p1), (u2, v2, p2) = g.edges[inc[0]], g.edges[inc[1]]
            if v1 != n:
                u1, v1, p1 = v1, u1, p1[::-1]
            if u2 != n:
                u2, v2, p2 = v2, u2, p2[::-1]
            if u1 == n:  # a loop through n alone
                continue
            del g.edges[inc[0]], g.edges[inc[1]]
            g.add_edge(u1, v2, np.vstack([p1, p2[1:]]))
            del g.nodes[n]
            changed = True
            break


def prune(g: Graph, spur_px: float, min_piece_px: float) -> Graph:
    """Drop spurs (end branches off a junction shorter than `spur_px`), isolated pieces shorter than
    `min_piece_px` and small loops; join edges through nodes left with two; repeat until nothing changes."""
    while True:
        removed = False
        degree = {n: g.degree(n) for n in g.nodes}
        for k, (u, v, p) in list(g.edges.items()):
            length = _length(p)
            du, dv = degree[u], degree[v]
            if u == v and length < 4 * spur_px:
                drop = True
            elif (du == 1 and dv >= 3) or (dv == 1 and du >= 3):
                drop = length < spur_px
            else:
                drop = du == 1 and dv == 1 and length < min_piece_px
            if drop:
                del g.edges[k]
                removed = True
        for n in list(g.nodes):
            if g.degree(n) == 0:
                del g.nodes[n]
        _join_degree_two(g)
        if not removed:
            return g


def _cut(path: np.ndarray, px: float) -> np.ndarray:
    """`path` without its first `px` of length."""
    d = np.concatenate([[0.0], np.cumsum(np.sqrt((np.diff(path, axis=0) ** 2).sum(axis=1)))])
    return path[min(int(np.searchsorted(d, px)), len(path) - 2):]


def trim_tips(g: Graph, px: float = _TIP_PX) -> Graph:
    """Cut `px` off every free end (of an edge at least three times that long): thinning bends a blunt end
    sideways, which would misstate the direction the dendrite ends in."""
    for n in [n for n in g.nodes if g.degree(n) == 1]:
        (k,) = g.incident(n)
        u, v, path = g.edges[k]
        if _length(path) < 3 * px:
            continue
        path = _cut(path, px) if u == n else _cut(path[::-1], px)[::-1]
        g.edges[k] = (u, v, path)
        g.nodes[n] = (path[0] if u == n else path[-1]).copy()
    return g


def grow_tips(g: Graph, foreground: np.ndarray, px: float = 2 * _TIP_PX) -> Graph:
    """Extend every free end straight on, along the direction it ends in, while it stays on `foreground` --
    at most `px` (`trim_tips` undone without its hook)."""
    hi = np.array(foreground.shape) - 1
    for n in [n for n in g.nodes if g.degree(n) == 1]:
        (k,) = g.incident(n)
        u, v, path = g.edges[k]
        at_start = u == n
        out = _end_heading(path, at_start)
        if not np.any(out):
            continue
        end = path[0] if at_start else path[-1]
        grown = []
        for step in range(1, int(px) + 1):
            q = end + step * out
            r = np.round(q).astype(int)
            if (r < 0).any() or (r > hi).any() or not foreground[r[0], r[1]]:
                break
            grown.append(q)
        if not grown:
            continue
        grown = np.array(grown)
        path = np.vstack([grown[::-1], path]) if at_start else np.vstack([path, grown])
        g.edges[k] = (u, v, path)
        g.nodes[n] = grown[-1].copy()
    return g


def _components(g: Graph) -> dict:
    parent = {n: n for n in g.nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v, _p in g.edges.values():
        parent[find(u)] = find(v)
    return {n: find(n) for n in g.nodes}


def _raster(paths, shape) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    hi = np.array(shape) - 1
    for p in paths:
        r = np.clip(np.round(densify(p, 0.5)).astype(int), 0, hi)
        out[r[:, 0], r[:, 1]] = True
    return out


# --- bridging --------------------------------------------------------------------------------------


def bridging_ridge(image: np.ndarray) -> np.ndarray:
    """The ridge response bridges follow: Sato's, bright ridges, at the scale of a faint blurred dendrite."""
    from skimage.filters import sato

    return sato(np.asarray(image, dtype=float), sigmas=_RIDGE_SIGMAS, black_ridges=False)


def side_contrast(path: np.ndarray, smooth: np.ndarray, background_sd: float, rms_px: float = 2.0,
                  offsets=(6.0, 9.0)) -> float:
    """Brightness along a smoothed copy of `path` minus that along parallel curves either side, over the
    difference's standard error (samples every 2 px). The smoothing matters: a least-cost path picks noise
    peaks, so its own pixels read bright even across empty background."""
    p = smooth_spline(path, rms_px, 2.0) if len(path) > 8 else densify(path, 2.0)
    if len(p) < 2:
        return 0.0
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-t[:, 1], t[:, 0]])

    def at(q):
        return ndi.map_coordinates(smooth, [q[:, 0], q[:, 1]], order=1, mode="nearest")

    sides = np.mean([at(p + o * sign * normal) for o in offsets for sign in (1, -1)], axis=0)
    diff = at(p) - sides
    se = max(background_sd, 1e-9) * np.sqrt(1 + 1 / (2 * len(offsets))) / np.sqrt(len(diff))
    return float(diff.mean() / se)


def bridge_candidates(g: Graph, cost: np.ndarray, region: np.ndarray, settings, contrast) -> list[dict]:
    """From each free end, the least-cost route through `region` to each other piece, with what judging it
    takes: its length, tortuosity, the angle between its chord and the direction the piece it leaves was heading
    in (`start_angle`) and the same at the free end it reaches (`end_angle`, None when it reaches the side of a
    piece), and its contrast."""
    from skimage.graph import MCP_Geometric

    comp = _components(g)
    shape = np.array(region.shape)
    pixels: dict = {}
    for u, _v, p in g.edges.values():
        pixels.setdefault(comp[u], []).append(np.round(densify(p, 0.5)).astype(int))
    pixels = {r: np.unique(np.clip(np.vstack(v), 0, shape - 1), axis=0) for r, v in pixels.items()}
    if len(pixels) < 2:
        return []
    ends = []
    for n in g.nodes:
        if comp.get(n) not in pixels or g.degree(n) != 1:
            continue
        (k,) = g.incident(n)
        u, _v, path = g.edges[k]
        ends.append((comp[n], g.nodes[n], _end_heading(path, u == n)))
    ys, xs = np.nonzero(region)
    y0, y1 = max(int(ys.min()) - 2, 0), min(int(ys.max()) + 3, int(shape[0]))
    x0, x1 = max(int(xs.min()) - 2, 0), min(int(xs.max()) + 3, int(shape[1]))
    local = np.where(region, cost, np.inf)[y0:y1, x0:x1]
    off = np.array([y0, x0])
    out = []
    for a, pos, heading in ends:
        start = tuple(np.clip(np.round(pos).astype(int) - off, 0, np.array(local.shape) - 1))
        if not np.isfinite(local[start]):
            continue
        mcp = MCP_Geometric(local)
        cum, _ = mcp.find_costs([start])
        for b, pix in pixels.items():
            if b == a:
                continue
            pix = pix - off
            pix = pix[(pix >= 0).all(axis=1) & (pix < local.shape).all(axis=1)]
            if not len(pix):
                continue
            c = cum[pix[:, 0], pix[:, 1]]
            i = int(np.argmin(c))
            if not np.isfinite(c[i]):
                continue
            route = np.array(mcp.traceback(tuple(pix[i])), dtype=float) + off
            length = _length(route)
            if length > settings.max_bridge_px:  # cheap rejection before the contrast
                continue
            span = route[-1] - route[0]
            chord = float(np.linalg.norm(span))
            end_angle = None
            for rb, mpos, mheading in ends:
                if rb == b and np.linalg.norm(mpos - route[-1]) <= 3:
                    end_angle = _angle(mheading, -span)
            out.append(dict(a=a, b=b, cost=float(c[i]), path=route, length=length, tortuosity=length / max(chord, 1.0),
                            start_angle=_angle(heading, span), end_angle=end_angle, snr=contrast(route)))
    return out


def bridge_ok(c: dict, settings) -> bool:
    if c["length"] > settings.max_bridge_px or c["tortuosity"] > settings.max_bridge_tortuosity:
        return False
    if c["end_angle"] is None:
        if c["start_angle"] > settings.max_side_join_angle_deg:
            return False
    elif max(c["start_angle"], c["end_angle"]) > settings.max_bridge_angle_deg:
        return False
    return c["snr"] >= settings.bridge_min_snr


def bridge_gaps(g: Graph, cost: np.ndarray, region: np.ndarray, settings, contrast,
                record: Optional[list] = None) -> list[np.ndarray]:
    """The bridges joining the graph's pieces: acceptable candidates (`bridge_ok`), cheapest first, each pair of
    pieces joined at most once. `record` collects every candidate, judged."""
    if settings.max_bridge_px <= 0:
        return []
    candidates = bridge_candidates(g, cost, region, settings, contrast)
    for c in candidates:
        c["ok"] = bridge_ok(c, settings)
    if record is not None:
        record.extend(candidates)
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    bridges = []
    for c in sorted((c for c in candidates if c["ok"]), key=lambda c: c["cost"]):
        ra, rb = find(c["a"]), find(c["b"])
        if ra != rb:
            parent[ra] = rb
            c["used"] = True
            bridges.append(c["path"])
    return bridges


# --- strands ---------------------------------------------------------------------------------------


def strands(g: Graph) -> list[list[tuple[int, bool]]]:
    """Chains of edges, as (edge id, reversed), joined through each junction where two of its edges continue
    nearly straight -- longest edges first."""
    partner = {}  # (node, edge) -> the edge it continues into
    for n in g.nodes:
        inc = g.incident(n)
        if len(inc) < 3:
            continue
        tangent = {k: _out_tangent(g.edges[k][2], g.edges[k][0] == n, _TANGENT_PX) for k in inc}
        free = set(inc)
        pairs = sorted((float(tangent[a] @ tangent[b]), a, b) for i, a in enumerate(inc) for b in inc[i + 1:])
        for dot, a, b in pairs:
            if dot > _STRAIGHT_THROUGH:
                break
            if a in free and b in free:
                partner[(n, a)], partner[(n, b)] = b, a
                free -= {a, b}
    used, chains = set(), []
    for k in sorted(g.edges, key=lambda k: -_length(g.edges[k][2])):
        if k in used:
            continue
        used.add(k)
        chain = [(k, False)]
        for forward in (True, False):
            cur, rev = k, False
            while True:
                u, v, _p = g.edges[cur]
                start, end = (v, u) if rev else (u, v)
                node = end if forward else start
                nxt = partner.get((node, cur))
                if nxt is None or nxt in used:
                    break
                nu, nv, _p = g.edges[nxt]
                nrev = (nv == node) if forward else (nu == node)
                used.add(nxt)
                if forward:
                    chain.append((nxt, nrev))
                else:
                    chain.insert(0, (nxt, nrev))
                cur, rev = nxt, nrev
        chains.append(chain)
    return chains


def _chain_path(g: Graph, chain) -> np.ndarray:
    parts = [g.edges[k][2][::-1] if rev else g.edges[k][2] for k, rev in chain]
    return np.vstack([parts[0]] + [p[1:] for p in parts[1:]])


# --- sub-pixel centring --------------------------------------------------------------------------------


def fit_gaussians(u: np.ndarray, profiles: np.ndarray, half: float, iters: int = 40):
    """Least-squares fits of a * exp(-(u - c)^2 / 2 s^2) + b to every row of `profiles` at once
    (Levenberg-Marquardt, batched). Returns (c, s, snr), nan where a fit fails; snr is the peak over the
    residual SD."""
    y = np.asarray(profiles, dtype=float)
    n = len(y)
    b = np.percentile(y, 10, axis=1)
    a = np.maximum(y.max(axis=1) - b, 1e-6)
    c = u[np.argmax(y, axis=1)].astype(float)
    s = np.full(n, 1.5)
    lam = np.full(n, 1e-2)
    lo = np.array([0.0, -half + 1, 0.4, -np.inf])
    hi = np.array([np.inf, half - 1, 5.0, np.inf])

    def model(a, c, s, b):
        e = np.exp(-0.5 * ((u[None] - c[:, None]) / s[:, None]) ** 2)
        return a[:, None] * e + b[:, None], e

    f, e = model(a, c, s, b)
    cost = ((y - f) ** 2).sum(axis=1)
    for _ in range(iters):
        z = (u[None] - c[:, None]) / s[:, None]
        jac = np.stack([e, a[:, None] * e * z / s[:, None], a[:, None] * e * z**2 / s[:, None], np.ones_like(e)], axis=2)
        jtj = np.einsum("nmi,nmj->nij", jac, jac)
        jtr = np.einsum("nmi,nm->ni", jac, y - f)
        damp = jtj + lam[:, None, None] * (jtj * np.eye(4)[None] + 1e-9 * np.eye(4)[None])
        try:
            step = np.linalg.solve(damp, jtr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        trial = np.clip(np.column_stack([a, c, s, b]) + step, lo, hi)
        f2, e2 = model(*trial.T)
        cost2 = ((y - f2) ** 2).sum(axis=1)
        better = cost2 < cost
        a, c, s, b = (np.where(better, trial[:, i], v) for i, v in enumerate((a, c, s, b)))
        f = np.where(better[:, None], f2, f)
        e = np.where(better[:, None], e2, e)
        cost = np.where(better, cost2, cost)
        lam = np.where(better, lam / 3, lam * 3)
    resid_sd = np.sqrt(cost / max(y.shape[1] - 4, 1))
    snr = a / np.maximum(resid_sd, 1e-9)
    bad = ~np.isfinite(c) | (np.abs(c) > half - 1.5)
    c, s = np.where(bad, np.nan, c), np.where(bad, np.nan, s)
    return c, s, np.where(bad, 0.0, snr)


def refine(path: np.ndarray, image: np.ndarray, half_px: float, skip: Optional[np.ndarray] = None):
    """Each point of `path` (about 1 px apart) moved across the dendrite to the centre of a Gaussian fitted
    to its cross-profile, the profiles averaged along the path -- over a few points where the dendrite is
    bright, more where it is faint. Returns (moved path, Gaussian sigma per point, whether a fit held)."""
    p = np.asarray(path, dtype=float)
    n = len(p)
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack([-t[:, 1], t[:, 0]])
    u = np.arange(-half_px, half_px + 1e-9, 0.5)
    coords = p[:, None, :] + u[None, :, None] * normal[:, None, :]
    raw = ndi.map_coordinates(image, [coords[..., 0].ravel(), coords[..., 1].ravel()], order=1, mode="nearest")
    raw = raw.reshape(n, len(u))
    c = np.full(n, np.nan)
    sig = np.full(n, np.nan)
    window = np.zeros(n)
    for k in _PROFILE_AVG:
        todo = ~np.isfinite(c) if skip is None else ~np.isfinite(c) & ~skip
        if not todo.any():
            break
        prof = ndi.uniform_filter1d(raw, 2 * k + 1, axis=0, mode="nearest")[todo]
        cc, ss, snr = fit_gaussians(u, prof, half_px)
        good = np.isfinite(cc) & (snr >= _MIN_FIT_SNR)
        idx = np.flatnonzero(todo)[good]
        c[idx], sig[idx], window[idx] = cc[good], ss[good], k
    ok = np.isfinite(c)
    if ok.sum() < 2:
        return p, sig, ok
    idx = np.arange(n)
    offset = ndi.median_filter(np.interp(idx, idx[ok], c[ok]), 7, mode="nearest")
    # smooth each offset over about the stretch its profile was averaged over
    scale = np.interp(idx, idx[ok], np.maximum(window[ok], 2.0))
    out = np.empty(n)
    for sc in np.unique(scale.round()):
        sel = scale.round() == sc
        out[sel] = ndi.gaussian_filter1d(offset, max(sc / 2, 2.0), mode="nearest")[sel]
    return p + out[:, None] * normal, sig, ok


# --- one region --------------------------------------------------------------------------------------


_DISK1 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _drop_small(mask: np.ndarray, below_px: int) -> np.ndarray:
    """`mask` without its 8-connected pieces smaller than `below_px` pixels (on `~mask`: holes filled)."""
    lab, n = ndi.label(mask, structure=_K8)
    if n == 0:
        return mask
    keep = np.bincount(lab.ravel()) >= below_px
    keep[0] = False
    return keep[lab]


def _foreground_graph(foreground: np.ndarray, settings) -> Graph:
    from skimage.morphology import skeletonize

    return prune(skeleton_graph(skeletonize(foreground)), settings.spur_px, settings.min_piece_px)


def trace_region(binary: np.ndarray, region: np.ndarray, image: np.ndarray, settings,
                 ridge: Optional[np.ndarray] = None, record: Optional[list] = None,
                 from_mask: bool = False) -> RegionTrace:
    """The dendrite strands inside `region` (bool) of the thresholded `binary`, centred on `image` (the path
    image as loaded). `ridge` is `bridging_ridge(image)`, or a callable giving it (only called when there is a
    gap to bridge; computed when None); `record`
    collects every bridge candidate, judged. With `from_mask`, `binary` is the painted region itself (the
    threshold found nothing there): no bridging, and the strands are marked so."""
    region = np.asarray(region, dtype=bool)
    foreground = np.asarray(binary, dtype=bool) & region
    if not from_mask:
        foreground = ndi.binary_opening(foreground, structure=_DISK1)
        foreground = _drop_small(~_drop_small(~foreground, _HOLE_PX), _SPECK_PX)
    if not foreground.any():
        return RegionTrace()
    g = trim_tips(_foreground_graph(foreground, settings))
    skeleton_paths = [p for _u, _v, p in g.edges.values()]
    bridges: list[np.ndarray] = []
    if not from_mask and settings.max_bridge_px > 0 and len(set(_components(g).values())) > 1:
        ridge = ridge() if callable(ridge) else (ridge if ridge is not None else bridging_ridge(image))
        scale = np.percentile(ridge[region], 99) if region.any() else 1.0
        cost = 1.0 / (np.clip(ridge / (scale if scale > 0 else 1.0), 0.0, 1.0) + 0.03)
        smooth = ndi.gaussian_filter(np.asarray(image, dtype=float), 1.5)
        background = smooth[region & ~ndi.binary_dilation(binary, iterations=3)]
        if background.size < 10:
            background = smooth[region]
        background_sd = 1.4826 * float(np.median(np.abs(background - np.median(background))))
        bridges = bridge_gaps(g, cost, region, settings, lambda p: side_contrast(p, smooth, background_sd), record)
        if bridges:
            from skimage.morphology import skeletonize

            joined = _raster(skeleton_paths + bridges, region.shape)
            g = prune(skeleton_graph(skeletonize(ndi.binary_dilation(joined, _K8.astype(bool)))),
                      settings.spur_px, settings.min_piece_px)
    g = grow_tips(g, foreground)
    junctions = np.array([g.nodes[n] for n in g.nodes if g.degree(n) >= 3], dtype=float).reshape(-1, 2)
    skeleton_far = ndi.distance_transform_edt(~_raster(skeleton_paths, region.shape)) if bridges else None
    bridge_near = ndi.distance_transform_edt(~_raster(bridges, region.shape)) if bridges else None
    centring_image = ndi.gaussian_filter(np.asarray(image, dtype=float), 0.7)
    hi = np.array(region.shape) - 1.0
    out = RegionTrace(junctions=junctions, n_bridges=len(bridges))
    for chain in strands(g):
        raw = _chain_path(g, chain)
        path = smooth_spline(raw, 1.5)
        if _length(path) < settings.min_piece_px:
            continue
        sigma, ok = np.full(len(path), np.nan), np.zeros(len(path), bool)
        if settings.refine:
            for _ in range(_REFINE_ITERS):
                dense = densify(path, 1.0)
                skip = None
                if len(junctions):
                    near = np.min(np.linalg.norm(dense[:, None, :] - junctions[None], axis=2), axis=1)
                    skip = near < _JUNCTION_SKIP_PX
                moved, sigma, ok = refine(dense, centring_image, settings.profile_half_px, skip)
                path = smooth_spline(moved, 0.3)
            fwhm_dense = np.where(ok, 2.3548 * sigma, np.nan)
            width = _resample_by_fraction(fwhm_dense, len(path))
        else:
            width = np.full(len(path), np.nan)
        path = np.clip(path, 0.0, hi)
        if bridges:
            r = np.clip(np.round(path).astype(int), 0, hi.astype(int))
            bridged = (bridge_near[r[:, 0], r[:, 1]] < _BRIDGED_PX + 1) & (skeleton_far[r[:, 0], r[:, 1]] > _BRIDGED_PX)
        else:
            bridged = np.zeros(len(path), dtype=bool)
        out.strands.append(Strand(path, raw, bridged, width, from_mask))
    return out


def _resample_by_fraction(values: np.ndarray, n: int) -> np.ndarray:
    """`values` (along one path) onto `n` points evenly spaced along the same path; nan where none held."""
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values)
    if ok.sum() == 0:
        return np.full(n, np.nan)
    src = np.linspace(0.0, 1.0, len(values))
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src[ok], values[ok])
