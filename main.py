"""
Improved, fast and robust European-organic road generator.
Hierarchy visible through thickness, traffic shown via animated colors.
Safe intersection-based splitting; gentle density limiter for locals.
"""

import random
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap, Normalize

from shapely.geometry import LineString, Point, box
from shapely.strtree import STRtree
from shapely.ops import unary_union, linemerge, snap

# ---------------- Config ----------------
MAP_SIZE = 25.0
SEED = 20
random.seed(SEED)
np.random.seed(SEED)

NUM_ARTERIALS = 6        # fewer arterials but still visible
NUM_COLLECTORS = 120     # restored collectors
NUM_LOCALS = 350         # restored locals (not too many)

# base step (keep original scale-ish)
STEP = 0.18
MIN_ROAD_LENGTH = 0.12

# lengths scaled reasonably to map size
MAX_ARTERIAL_LEN = MAP_SIZE * 0.5   # ~12.5
MAX_COLLECTOR_LEN = MAP_SIZE * 0.22 # ~5.5
MAX_LOCAL_LEN = MAP_SIZE * 0.1      # ~2.5

# Angle control (radians) — lower turn for arterials
ARTERIAL_TURN_SIGMA = 0.04
COLLECTOR_TURN_SIGMA = 0.09
LOCAL_TURN_SIGMA = 0.18
MIN_INTERSECTION_ANGLE = math.radians(4)

# Spatial thresholds (scale with map)
SNAP_DISTANCE = MAP_SIZE * 0.005
OVERLAP_REJECT_DIST = MAP_SIZE * 0.0012
CONNECTOR_MAX_DIST = MAP_SIZE * 0.18
EXTEND_EPS = 1e-6

MAX_STEPCAP = 60
TREE_REBUILD_BATCH = 4
VERBOSE = False

# widths for hierarchy (adjustable)
ARTERIAL_WIDTH = 7.0
COLLECTOR_WIDTH = 3.5
LOCAL_WIDTH = 1.4

colors = ["#2c7bb6", "#fdae61", "#f46d43", "#d73027"]
cmap = LinearSegmentedColormap.from_list("traffic_cmap", colors)
norm = Normalize(vmin=0, vmax=100)

# ---------------- Utilities ----------------

def clamp_point(p):
    return (min(max(p[0], 0.0), MAP_SIZE), min(max(p[1], 0.0), MAP_SIZE))

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def angle_of(a, b):
    return math.atan2(b[1]-a[1], b[0]-a[0])

def angle_diff(a, b):
    return abs((a - b + math.pi) % (2*math.pi) - math.pi)

def build_strtree(geoms):
    try:
        return STRtree(list(geoms))
    except Exception:
        try:
            return STRtree([])
        except Exception:
            return None

def query_geoms(tree, geom):
    if tree is None:
        return []
    try:
        raw = tree.query(geom)
    except Exception:
        return []
    geoms = getattr(tree, "_geoms", None) or getattr(tree, "geometries", None)
    out = []
    if geoms is not None:
        for item in raw:
            try:
                out.append(geoms[int(item)])
            except Exception:
                if hasattr(item, "geom_type"):
                    out.append(item)
    else:
        for item in raw:
            if hasattr(item, "geom_type"):
                out.append(item)
    return out

def nearest_point_on_roads(pt, roads_tree):
    if roads_tree is None:
        return None, float("inf")
    p = Point(pt)
    candidates = query_geoms(roads_tree, p.buffer(SNAP_DISTANCE))

    if not candidates:
        geoms = getattr(roads_tree, "_geoms", None) or getattr(roads_tree, "geometries", None)
        if geoms is None:
            candidates = []
        else:
            try:
                candidates = list(geoms)
            except Exception:
                candidates = [g for g in geoms if hasattr(g, "geom_type")]

    best = None
    bestd = float("inf")
    for r in candidates:
        try:
            proj = r.interpolate(r.project(p))
            d = proj.distance(p)
            if d < bestd:
                bestd = d
                best = proj
        except Exception:
            continue
    return best, bestd


def is_near_parallel_overlap(candidate: LineString, tree: STRtree, reject_dist=OVERLAP_REJECT_DIST):
    if tree is None:
        return False
    cand_dir = angle_of(candidate.coords[0], candidate.coords[-1])
    buf = candidate.buffer(reject_dist * 1.0)
    neighbors = query_geoms(tree, buf)
    for nb in neighbors:
        if nb is candidate:
            continue
        if nb.length == 0:
            continue
        try:
            d = candidate.distance(nb)
        except Exception:
            continue
        if d < reject_dist:
            try:
                ndir = angle_of(nb.coords[0], nb.coords[-1])
            except Exception:
                continue
            if angle_diff(cand_dir, ndir) < math.radians(18):
                try:
                    if candidate.crosses(nb) or candidate.touches(nb):
                        continue
                except Exception:
                    continue
                return True
    return False

# gentle local density check (keeps collectors mostly unaffected)
def local_density_ok(pt, roads_tree, radius_fraction=0.04, max_neighbors=18):
    """
    Gentle density test: returns True if branch may be grown at pt.
    radius_fraction is fraction of MAP_SIZE.
    max_neighbors is the allowed nearby-road count before rejecting.
    """
    if roads_tree is None:
        return True
    r = MAP_SIZE * float(radius_fraction)
    neighbors = query_geoms(roads_tree, Point(pt).buffer(r))
    count = 0
    for nb in neighbors:
        try:
            if nb.length > 1e-6:
                count += 1
        except Exception:
            continue
    return count < max_neighbors

# ---------------- Road creation ----------------

def grow_segment_stepwise(start_pt, init_angle, max_length, turn_sigma, roads_tree,
                          center_attract=0.0, connect_chance=0.0):
    pts = [start_pt]
    angle = init_angle
    total_len = 0.0
    raw_steps = max(2, int(max_length / max(STEP * 0.8, 1e-9)))
    max_steps = min(raw_steps, MAX_STEPCAP)
    center = (MAP_SIZE/2, MAP_SIZE/2)

    for step_i in range(max_steps):
        angle += random.gauss(0.0, turn_sigma)

        if center_attract > 0.0:
            to_center = angle_of(pts[-1], center)
            ang_diff = ((to_center - angle + math.pi) % (2*math.pi)) - math.pi
            angle += ang_diff * (center_attract * 0.02)

        dx = math.cos(angle) * STEP
        dy = math.sin(angle) * STEP
        new_pt = clamp_point((pts[-1][0] + dx, pts[-1][1] + dy))

        if dist(new_pt, pts[-1]) < 1e-9:
            break

        seg = LineString([pts[-1], new_pt])

        if roads_tree is not None:
            nearby = query_geoms(roads_tree, seg.buffer(max(0.002, STEP*0.5)))
            collision = False
            for nb in nearby:
                try:
                    if seg.crosses(nb):
                        collision = True
                        break
                    if seg.distance(nb) < (OVERLAP_REJECT_DIST * 0.5):
                        ndir = angle_of(nb.coords[0], nb.coords[-1])
                        if angle_diff(angle, ndir) < math.radians(15):
                            collision = True
                            break
                except Exception:
                    continue
            if collision:
                break

        pts.append(new_pt)
        total_len += STEP

        if roads_tree is not None:
            proj, pd = nearest_point_on_roads(pts[-1], roads_tree)
            if proj is not None and pd < SNAP_DISTANCE:
                if dist(pts[-1], (proj.x, proj.y)) > STEP * 0.25:
                    pts[-1] = (proj.x, proj.y)
                    total_len += pd
                break

        if connect_chance > 0.0 and random.random() < connect_chance and roads_tree is not None:
            candidates = query_geoms(roads_tree, Point(pts[-1]).buffer(SNAP_DISTANCE * 1.5))
            best_target = None
            bestd = float('inf')
            for nb in candidates:
                try:
                    a = nb.coords[0]
                    b = nb.coords[-1]
                except Exception:
                    continue
                for pt_target in (a, b):
                    d = dist(pts[-1], pt_target)
                    if d < bestd and d < CONNECTOR_MAX_DIST:
                        bestd = d
                        best_target = pt_target
            if best_target is not None and bestd < SNAP_DISTANCE * 2.2:
                pts[-1] = best_target
                break

        if total_len >= max_length:
            break

    if len(pts) < 2:
        return None

    candidate = LineString(pts)
    if candidate.length < MIN_ROAD_LENGTH - 1e-9:
        return None
    return candidate

# ---------------- Build hierarchical network ----------------

def build_hierarchical_network():
    roads = []
    arterials = []
    collectors = []
    locals_ = []
    additions_since_rebuild = 0

    # --- bookkeeping for fixes ---
    parent_branch_counter = {}      # FIX 1: limit branches per parent
    parent_branch_angles = {}       # FIX 2: angular separation per parent
    MIN_BRANCH_ANGLE_SEP = math.radians(25)

    # ----- Arterials (map-crossing) -----
    for i in range(NUM_ARTERIALS):
        mode = random.choice(["horizontal", "vertical", "diag"])
        if mode == "horizontal":
            y = random.uniform(0.1 * MAP_SIZE, 0.9 * MAP_SIZE)
            start = (0, y)
            end_target = (MAP_SIZE, y + random.uniform(-1.5, 1.5))
        elif mode == "vertical":
            x = random.uniform(0.1 * MAP_SIZE, 0.9 * MAP_SIZE)
            start = (x, 0)
            end_target = (x + random.uniform(-1.5, 1.5), MAP_SIZE)
        else:
            corner = random.choice([(0,0), (0,MAP_SIZE), (MAP_SIZE,0), (MAP_SIZE,MAP_SIZE)])
            start = corner
            end_target = (MAP_SIZE - corner[0], MAP_SIZE - corner[1])
        init_angle = angle_of(start, end_target)

        tree = build_strtree(roads)

        # Grow forward
        fwd = grow_segment_stepwise(
            start,
            init_angle,
            MAP_SIZE * 1.5,
            ARTERIAL_TURN_SIGMA * 0.25,
            tree,
            center_attract=0.05,
            connect_chance=0.01
        )

        # Grow backward
        tree = build_strtree(roads)
        back = grow_segment_stepwise(
            start,
            (init_angle + math.pi) % (2 * math.pi),
            MAP_SIZE * 1.5,
            ARTERIAL_TURN_SIGMA * 0.25,
            tree,
            center_attract=0.05,
            connect_chance=0.01
        )

        if fwd is None and back is None:
            continue
        merged = fwd if back is None else back if fwd is None else LineString(list(back.coords[::-1]) + list(fwd.coords))

        tree = build_strtree(roads)
        if not is_near_parallel_overlap(merged, tree, OVERLAP_REJECT_DIST * 0.6):
            roads.append(merged)
            arterials.append(merged)
            additions_since_rebuild += 1

    tree = build_strtree(roads)

    # ----- Collectors -----
    for i in range(NUM_COLLECTORS):
        if not roads:
            break
        parent = random.choice(roads)
        pid = id(parent)
        # FIX 1: skip if parent has too many branches
        if parent_branch_counter.get(pid, 0) >= 4:
            continue
        tdist = random.random() * parent.length
        pt = parent.interpolate(tdist)
        branch_point = (pt.x, pt.y)
        base_ang = angle_of(parent.coords[0], parent.coords[-1])
        side = random.choice([-1, 1])
        init_angle = base_ang + side * (math.pi/2) + random.uniform(-0.6, 0.6)

        # FIX 2: check angular separation
        angles_existing = parent_branch_angles.setdefault(pid, [])
        if any(angle_diff(init_angle, a) < MIN_BRANCH_ANGLE_SEP for a in angles_existing):
            continue

        candidate = grow_segment_stepwise(
            branch_point, init_angle, MAX_COLLECTOR_LEN,
            COLLECTOR_TURN_SIGMA, tree,
            center_attract=0.06, connect_chance=0.06
        )
        if candidate is None:
            continue
        if is_near_parallel_overlap(candidate, tree, OVERLAP_REJECT_DIST * 1.1):
            continue
        new_dir = angle_of(candidate.coords[0], candidate.coords[-1])
        if angle_diff(new_dir, base_ang) < MIN_INTERSECTION_ANGLE:
            continue

        roads.append(candidate)
        collectors.append(candidate)
        additions_since_rebuild += 1
        # update bookkeeping
        parent_branch_counter[pid] = parent_branch_counter.get(pid, 0) + 1
        parent_branch_angles[pid].append(new_dir)

        if additions_since_rebuild >= TREE_REBUILD_BATCH:
            tree = build_strtree(roads)
            additions_since_rebuild = 0

    tree = build_strtree(roads)

    # ----- Locals -----
    parent_pool = collectors + roads
    for i in range(NUM_LOCALS):
        if not parent_pool:
            break
        parent = random.choice(parent_pool)
        pid = id(parent)
        if parent_branch_counter.get(pid, 0) >= 4:
            continue
        tdist = random.random() * parent.length
        pt = parent.interpolate(tdist)
        branch_point = (pt.x, pt.y)
        base_ang = angle_of(parent.coords[0], parent.coords[-1])

        if random.random() < 0.6:
            init_angle = base_ang + random.uniform(-math.pi/3, math.pi/3)
        else:
            init_angle = base_ang + random.choice([-1, 1]) * (math.pi/2 + random.uniform(-0.6, 0.6))

        # rebuild tree to get fresh density info
        tree = build_strtree(roads)
        # FIX 3: increase radius for locals
        if not local_density_ok(branch_point, tree, radius_fraction=0.07, max_neighbors=12):
            continue

        # angular separation check
        angles_existing = parent_branch_angles.setdefault(pid, [])
        if any(angle_diff(init_angle, a) < MIN_BRANCH_ANGLE_SEP for a in angles_existing):
            continue

        candidate = grow_segment_stepwise(
            branch_point, init_angle, MAX_LOCAL_LEN,
            LOCAL_TURN_SIGMA, tree,
            center_attract=0.0, connect_chance=0.12
        )
        if candidate is None or is_near_parallel_overlap(candidate, tree, OVERLAP_REJECT_DIST):
            continue
        new_dir = angle_of(candidate.coords[0], candidate.coords[-1])
        if angle_diff(new_dir, base_ang) < MIN_INTERSECTION_ANGLE:
            continue

        roads.append(candidate)
        locals_.append(candidate)
        additions_since_rebuild += 1
        # update bookkeeping
        parent_branch_counter[pid] = parent_branch_counter.get(pid, 0) + 1
        parent_branch_angles[pid].append(new_dir)

        if additions_since_rebuild >= TREE_REBUILD_BATCH:
            tree = build_strtree(roads)
            additions_since_rebuild = 0

    return roads, arterials, collectors, locals_

# ---------------- Repairs & connectivity ----------------
def split_all_at_intersections(roads):
    """Attempt to split segments at intersection points (fast pass)."""
    if not roads:
        return []
    tree = build_strtree(roads)
    out_segments = []

    for s in roads:
        bbox = box(*s.bounds).buffer(0.0001)
        candidates = query_geoms(tree, bbox)
        splits = [s]
        for other in candidates:
            if s is other:
                continue
            new_splits = []
            for piece in splits:
                try:
                    if piece.crosses(other):
                        inter = piece.intersection(other)
                        if inter.is_empty:
                            new_splits.append(piece)
                            continue
                        if inter.geom_type == 'Point':
                            inter_pt = (inter.x, inter.y)
                            coords = list(piece.coords)
                            found = False
                            for k in range(len(coords)-1):
                                seg = LineString([coords[k], coords[k+1]])
                                if seg.distance(Point(inter_pt)) < 1e-8:
                                    seg1 = LineString(coords[:k+1] + [inter_pt])
                                    seg2 = LineString([inter_pt] + coords[k+1:])
                                    new_splits.extend([seg1, seg2])
                                    found = True
                                    break
                            if not found:
                                new_splits.append(piece)
                        else:
                            new_splits.append(piece)
                    else:
                        new_splits.append(piece)
                except Exception:
                    new_splits.append(piece)
            splits = new_splits
        out_segments.extend(splits)
    return out_segments

def split_by_intersections(roads, tol=1e-7):
    """
    Fast intersection-aware splitter.
    Splits each LineString at all real intersection points with ANY other segment.
    Uses spatial index to avoid O(N^2) explosion.
    """
    if not roads:
        return []

    tree = build_strtree(roads)
    out = []

    for r in roads:
        try:
            # collect all intersection points
            pts = []
            bbox = box(*r.bounds).buffer(0.001)
            neighbors = query_geoms(tree, bbox)

            for nb in neighbors:
                if nb is r:
                    continue
                try:
                    inter = r.intersection(nb)
                except Exception:
                    continue

                if inter.is_empty:
                    continue

                if inter.geom_type == "Point":
                    pts.append((inter.x, inter.y))

                elif inter.geom_type == "MultiPoint":
                    for p in inter.geoms:
                        pts.append((p.x, p.y))

                # line overlap is ignored (parallel)
                else:
                    continue

            if not pts:
                out.append(r)
                continue

            # sort intersection points along the line
            dists = []
            for p in pts:
                try:
                    d = r.project(Point(p))
                    dists.append(d)
                except Exception:
                    continue

            dists = sorted(set([round(x, 6) for x in dists]))
            if not dists:
                out.append(r)
                continue

            # create pieces
            pieces = []
            last_d = 0.0
            L = r.length
            for d in dists:
                if d > last_d + tol:
                    seg = LineString([r.interpolate(last_d), r.interpolate(d)])
                    if seg.length > tol:
                        pieces.append(seg)
                last_d = d

            # final piece
            if L > last_d + tol:
                seg = LineString([r.interpolate(last_d), r.interpolate(L)])
                if seg.length > tol:
                    pieces.append(seg)

            out.extend(pieces)

        except Exception:
            out.append(r)

    return out


def build_endpoint_index(segments):
    def key(p): return (round(p[0],6), round(p[1],6))
    idx = {}
    for i, s in enumerate(segments):
        a = key(s.coords[0])
        b = key(s.coords[-1])
        idx.setdefault(a, []).append(i)
        idx.setdefault(b, []).append(i)
    return idx

def connected_components_by_segments(segments):
    ep_index = build_endpoint_index(segments)
    visited = set()
    comps = []
    for i in range(len(segments)):
        if i in visited:
            continue
        stack = [i]
        comp = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            s = segments[cur]
            a = (round(s.coords[0][0],6), round(s.coords[0][1],6))
            b = (round(s.coords[-1][0],6), round(s.coords[-1][1],6))
            for n in ep_index.get(a, []) + ep_index.get(b, []):
                if n not in visited:
                    stack.append(n)
        comps.append(comp)
    return comps

def connect_components_smart(segments):
    comps = connected_components_by_segments(segments)
    if len(comps) <= 1:
        return segments
    comps_sorted = sorted(comps, key=lambda c: len(c), reverse=True)
    main_comp = comps_sorted[0]
    other_comps = comps_sorted[1:]

    comp_endpoints = []
    for comp in [main_comp] + other_comps:
        eps = []
        for si in comp:
            s = segments[si]
            eps.append(s.coords[0])
            eps.append(s.coords[-1])
        comp_endpoints.append(eps)

    main_eps = comp_endpoints[0]
    new_segments = list(segments)
    tree = build_strtree(new_segments)

    for i, comp in enumerate(other_comps, start=1):
        best_pair = None
        best_d = float("inf")
        for p in comp_endpoints[i]:
            for q in main_eps:
                d = dist(p, q)
                if d < best_d:
                    best_d = d
                    best_pair = (p, q)
        if best_pair and best_d < CONNECTOR_MAX_DIST:
            p, q = best_pair
            connector = LineString([p, q])
            if not is_near_parallel_overlap(connector, tree, OVERLAP_REJECT_DIST):
                new_segments.append(connector)
                tree = build_strtree(new_segments)
    return new_segments

# ---------------- Main ----------------

def matches_any(seg: LineString, group):
    """Return True if seg is a piece of (or overlaps) any parent in group.
       We check intersection and also ensure the piece is not longer than the parent (robust check)."""
    for g in group:
        try:
            if seg.intersects(g) and seg.length <= g.length + 1e-8:
                return True
        except Exception:
            continue
    return False

def resample_segments(geoms, max_len=0.4):
    """
    Turn each LineString in geoms into many short LineString pieces with length <= max_len.
    Returns a flat list of LineString pieces.
    This is kept as a utility (unused by default).
    """
    out = []
    for g in geoms:
        try:
            if not isinstance(g, LineString):
                continue
            L = g.length
            if L <= max_len:
                out.append(g)
                continue
            # number of pieces (ceil)
            n = max(1, int(math.ceil(L / max_len)))
            # sample points at t = 0..1
            for i in range(n):
                t0 = i / n
                t1 = (i + 1) / n
                p0 = g.interpolate(t0 * L)
                p1 = g.interpolate(t1 * L)
                seg = LineString([(p0.x, p0.y), (p1.x, p1.y)])
                if seg.length > 1e-8:
                    out.append(seg)
        except Exception:
            try:
                out.append(g)
            except Exception:
                continue
    return out

if __name__ == "__main__":
    t0 = time.time()
    roads, arterials, collectors, locals_ = build_hierarchical_network()
    print(f"Generated {len(roads)} raw roads in {time.time()-t0:.2f}s")

    t1 = time.time()
    # initial fast split (cheap)
    segments = split_all_at_intersections(roads)
    print(f"Split into {len(segments)} segments (fast pass) in {time.time()-t1:.2f}s")

    t2 = time.time()
    # connect isolated components (cheap)
    segments = connect_components_smart(segments)
    print(f"After connecting: {len(segments)} segments ({time.time()-t2:.2f}s)")

    # After connecting, do a clean and realistic intersection-only split
    t3 = time.time()
    segments = split_by_intersections(segments)   # <-- this is the ONLY splitter now
    print(f"Intersection-based split -> {len(segments)} segments ({time.time() - t3:.2f}s)")

    # Filter tiny + duplicates
    final_segments = []
    seen_keys = set()
    for s in segments:
        if s.length < 0.06:
            continue
        k = (round(s.coords[0][0],6), round(s.coords[0][1],6),
             round(s.coords[-1][0],6), round(s.coords[-1][1],6))
        k_rev = (k[2], k[3], k[0], k[1])
        if k in seen_keys or k_rev in seen_keys:
            continue
        seen_keys.add(k)
        final_segments.append(s)

    print(f"Kept {len(final_segments)} final segments")

    # ------------ Categorize final segments by hierarchy (correct spatial matching) ------------
    arterial_segments = []
    collector_segments = []
    local_segments = []

    arterial_idx = []
    collector_idx = []
    local_idx = []

    for idx, s in enumerate(final_segments):
        if matches_any(s, arterials):
            arterial_segments.append(s)
            arterial_idx.append(idx)
        elif matches_any(s, collectors):
            collector_segments.append(s)
            collector_idx.append(idx)
        else:
            local_segments.append(s)
            local_idx.append(idx)

    print(f"Segment counts -> arterials: {len(arterial_segments)}, collectors: {len(collector_segments)}, locals: {len(local_segments)}")

    # ------------ Plot setup: one LineCollection per segment ------------
    fig, ax = plt.subplots(figsize=(9,9))
    ax.set_xlim(0, MAP_SIZE)
    ax.set_ylim(0, MAP_SIZE)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("European-Organic Road Network (Hierarchy + Traffic)")

    segment_lcs = []   # list of (LineCollection, index)
    for idx, s in enumerate(final_segments):
        if idx in arterial_idx:
            lw = ARTERIAL_WIDTH
        elif idx in collector_idx:
            lw = COLLECTOR_WIDTH
        else:
            lw = LOCAL_WIDTH

        lc = LineCollection([list(s.coords)],
                            linewidths=lw,
                            cmap=cmap,
                            norm=norm,
                            capstyle='round')
        ax.add_collection(lc)
        segment_lcs.append((lc, idx))

    print(f"Created {len(segment_lcs)} LineCollections (one per final segment)")

    # ------------ Traffic Animation ------------
    def simulate_congestion():
        # produce one value per final segment (consistent indexing)
        return [random.randint(0,100) for _ in final_segments]

    def update(frame):
        vals = simulate_congestion()
        # set per-segment color arrays
        for lc, seg_index in segment_lcs:
            # Matplotlib expects an array per collection; each collection here has exactly 1 line
            lc.set_array(np.array([vals[seg_index]]))
        # Return all artists
        return [lc for lc, _ in segment_lcs]

    anim = FuncAnimation(fig, update, interval=600, blit=True, cache_frame_data=False)
    plt.show()
