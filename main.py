import os
import sys

# Exact graph coloring (Python 3.13, stdlib only).
#
# Strategy per graph:
#   1. Lower bound: maximum clique (Tomita MCQ, bitsets).
#   2. Upper bound + coloring: DSATUR greedy.
#   3. If the bounds meet, done. Otherwise test k = LB, LB+1, ... with
#      a DSATUR decision search (saturation-ordered branching, forward
#      checking, and peeling of vertices of degree < k, which are
#      always colorable last).
# Output per graph: the chromatic number K, then a proper coloring
# with colors 0..K-1.

sys.setrecursionlimit(10000)


def _max_clique_size(adj, n):
    """Tomita MCQ on bitset adjacency `adj` (adj[i] excludes i)."""
    # Peel vertices of degree < 2: they cannot join a clique of size > 2,
    # so stripping them (iteratively) never changes the max clique size
    # for cliques of size >= 3; a <=2-clique is handled below.
    alive = (1 << n) - 1
    changed = True
    while changed:
        changed = False
        m = alive
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            if (adj[v] & alive).bit_count() < 2:
                alive &= ~bit
                changed = True
            m ^= bit
    if not alive:
        return 0
    if alive.bit_count() <= 2:
        if alive.bit_count() == 2:
            lo = (alive & -alive).bit_length() - 1
            return 2 if (adj[lo] & alive) else 1
        return 1
    if alive.bit_count() == n:
        pass
    else:
        remap = []
        m = alive
        while m:
            bit = m & -m
            remap.append(bit.bit_length() - 1)
            m ^= bit
        pos = {v: i for i, v in enumerate(remap)}
        new_adj = [0] * len(remap)
        for i, v in enumerate(remap):
            mask = 0
            mm = adj[v] & alive
            while mm:
                bit = mm & -mm
                mask |= 1 << pos[bit.bit_length() - 1]
                mm ^= bit
            new_adj[i] = mask
        return _max_clique_size(new_adj, len(remap))

    def colour_sort(p):
        order = []; colours = []
        _oa = order.append; _ca = colours.append; _adj = adj
        uncoloured = p; colour = 0
        while uncoloured:
            colour += 1
            available = uncoloured
            while available:
                bit = available & -available
                v = bit.bit_length() - 1
                _oa(v); _ca(colour)
                uncoloured &= ~bit
                available &= ~(bit | _adj[v])
        return order, colours

    best = 0

    def expand(size, p):
        nonlocal best
        _adj = adj
        order, colours = colour_sort(p)
        for idx in range(len(order) - 1, -1, -1):
            if size + colours[idx] <= best:
                return
            v = order[idx]
            new_p = p & _adj[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best:
                best = size + 1
            p &= ~(1 << v)

    expand(0, (1 << n) - 1)
    return best


def _dsatur_greedy(nbr, n):
    """Greedy DSATUR coloring; returns (num_colors, color array)."""
    color = [-1] * n
    # forbidden[v]: bitmask of colors already used by colored neighbors.
    forbidden = [0] * n
    sat = [0] * n  # incremental forbidden[v].bit_count()
    deg = [nbr[v].bit_count() for v in range(n)]  # uncolored neighbors
    uncolored = (1 << n) - 1
    used = 0
    while uncolored:
        best_v = -1
        best_sat = -1
        best_deg = -1
        m = uncolored
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            if sat[v] > best_sat or (sat[v] == best_sat and deg[v] > best_deg):
                best_sat = sat[v]
                best_deg = deg[v]
                best_v = v
            m ^= bit
        v = best_v
        _free = ~forbidden[v] & -~forbidden[v]
        c = _free.bit_length() - 1
        color[v] = c
        if c + 1 > used:
            used = c + 1
        uncolored &= ~(1 << v)
        bit_c = 1 << c
        m = nbr[v] & uncolored
        while m:
            bit = m & -m
            u = bit.bit_length() - 1
            if not (forbidden[u] & bit_c):
                sat[u] += 1
            forbidden[u] |= bit_c
            deg[u] -= 1
            m ^= bit
    return used, color


def _k_colorable(nbr, n, k):
    """DSATUR decision search for a proper k-coloring.

    Returns a color array, or None if k colors do not suffice.
    Vertices of degree < k are peeled off first and colored last.
    The core search keeps, per uncolored vertex, the bitmask of still
    available colors; vertices forced to a single color are propagated
    immediately (unit propagation), and the next branch vertex is the
    uncolored one with highest saturation, then highest degree into
    the uncolored core. All changes are undone through a trail.
    """
    if k <= 0:
        return [] if n == 0 else None
    if k == 1:
        return [0] * n if not any(nbr) else None

    # Peel vertices with degree < k in the remaining graph, queue-based:
    # only neighbours of a peeled vertex can drop below k.
    alive = (1 << n) - 1
    peeled = []  # in removal order; color in reverse order
    queue = []
    m = alive
    while m:
        bit = m & -m
        v = bit.bit_length() - 1
        if (nbr[v] & alive).bit_count() < k:
            queue.append(v)
        m ^= bit
    in_queue = bytearray(n)
    for _v in queue:
        in_queue[_v] = 1
    while queue:
        v = queue.pop()
        if not (alive >> v) & 1:
            continue
        if (nbr[v] & alive).bit_count() >= k:
            continue
        peeled.append(v)
        alive &= ~(1 << v)
        nm = nbr[v] & alive
        while nm:
            bit = nm & -nm
            u = bit.bit_length() - 1
            if not in_queue[u] and (nbr[u] & alive).bit_count() < k:
                queue.append(u)
                in_queue[u] = 1
            nm ^= bit

    core = []
    m = alive
    while m:
        bit = m & -m
        core.append(bit.bit_length() - 1)
        m ^= bit

    nbr_list = []
    for _v in range(n):
        _lst = []
        _m = nbr[_v]
        while _m:
            _bit = _m & -_m
            _lst.append(_bit.bit_length() - 1)
            _m ^= _bit
        nbr_list.append(_lst)
    full = (1 << k) - 1
    color = [-1] * n
    avail = [full] * n
    trail = []  # (0, v) assignment, (1, v, old_avail), (2, old_used)
    used_mask = [0]  # colors used by at least one colored core vertex
    _ccnt = [0]  # number of colored core vertices

    _unc = [(1 << n) - 1]  # uncolored vertices (core + peeled)
    _fq = []  # forced-vertex queue for unit propagation
    def assign(v, c, _col=color, _av=avail, _tr=trail, _nl=nbr_list, _fq=_fq, _um=used_mask, _uc=_unc, _cc=_ccnt):
        _col[v] = c
        _uc[0] &= ~(1 << v)
        _cc[0] += 1
        _tr.append((0, v))
        if not (_um[0] >> c) & 1:
            _tr.append((2, _um[0]))
            _um[0] |= 1 << c
        bit = 1 << c
        for u in _nl[v]:
            if _col[u] < 0 and _av[u] & bit:
                _tr.append((1, u, _av[u]))
                _av[u] &= ~bit
                if _av[u] & (_av[u] - 1) == 0:
                    _fq.append(u)

    def undo(mark, fq_mark):
        del _fq[fq_mark:]
        _t = trail
        _L = len(_t)
        while _L > mark:
            entry = _t.pop()
            _L -= 1
            if entry[0] == 0:
                color[entry[1]] = -1
                _unc[0] |= 1 << entry[1]
                _ccnt[0] -= 1
            elif entry[0] == 1:
                avail[entry[1]] = entry[2]
            else:
                used_mask[0] = entry[1]

    def search():
        mark = len(trail)
        fq_mark = len(_fq)
        _col = color; _av = avail
        # Unit propagation: drain the forced-vertex queue (assign()
        # appends neighbours whose available set shrinks to <= 1 color).
        while _fq:
            forced = _fq.pop()
            if _col[forced] >= 0:
                continue
            if avail[forced] == 0:
                undo(mark, fq_mark)
                return False
            assign(forced, avail[forced].bit_length() - 1)
        if _ccnt[0] == len(core):
            return True
        # Branch on the most saturated uncolored vertex.
        best_v = -1
        best_sat = -1
        best_deg = -1
        _nbr = nbr
        _unc0 = _unc[0]
        for v in core:
            if color[v] >= 0:
                continue
            sat = k - avail[v].bit_count()
            if sat < best_sat:
                continue
            deg = (_nbr[v] & _unc0).bit_count()
            if sat > best_sat or deg > best_deg:
                best_v = v
                best_sat = sat
                best_deg = deg
        v = best_v
        cbits = avail[v]
        while cbits:
            bit = cbits & -cbits
            c = bit.bit_length() - 1
            mark2 = len(trail)
            fq2 = len(_fq)
            assign(v, c)
            if search():
                return True
            undo(mark2, fq2)
            cbits ^= bit
            if not (used_mask[0] >> c) & 1:
                # Colors never used yet are interchangeable: trying
                # one fresh color covers all of them.
                break
        undo(mark, fq_mark)
        return False

    if not search():
        return None
    # Color peeled vertices in reverse removal order: each had fewer
    # than k neighbors still alive at removal time, and all of those
    # are colored by now, so a free color exists.
    for v in reversed(peeled):
        used = 0
        m = nbr[v]
        while m:
            bit = m & -m
            cu = color[bit.bit_length() - 1]
            if cu >= 0:
                used |= 1 << cu
            m ^= bit
        for c in range(k):
            if not (used >> c) & 1:
                color[v] = c
                break
    return color


def _solve_instance(n, edges):
    if n == 0:
        return 0, []
    nbr = [0] * n
    for u, v in edges:
        if u == v:
            continue
        nbr[u] |= 1 << v
        nbr[v] |= 1 << u
    if not any(nbr):
        return 1, [0] * n
    lb = _max_clique_size(nbr, n)
    ub, greedy = _dsatur_greedy(nbr, n)
    if lb == ub:
        return ub, greedy
    # k-colorability is monotone in k: binary search [lb, ub-1].
    # Dense graphs usually have ub == chi or ub-1, so testing ub-1
    # first avoids many hopeless small-k searches.
    cache = {}
    def test(k):
        if k not in cache:
            cache[k] = _k_colorable(nbr, n, k)
        return cache[k]
    hi = ub - 2
    if ub - 1 >= lb and test(ub - 1) is not None:
        hi = ub - 1  # ub-1 colorable: binary search [lb, ub-1] for min
    lo = lb
    while lo < hi:
        mid = (lo + hi) // 2
        if test(mid) is not None:
            hi = mid
        else:
            lo = mid + 1
    if cache.get(lo) is not None:
        return lo, cache[lo]
    coloring = test(lo)
    if coloring is not None:
        return lo, coloring
    return ub, greedy


def _parse_and_solve(data):
    tokens = data.split()
    pos = 0
    t = int(tokens[pos])
    pos += 1
    out = []
    for _ in range(t):
        n = int(tokens[pos])
        m = int(tokens[pos + 1])
        pos += 2
        edges = []
        for _ in range(m):
            edges.append((int(tokens[pos]), int(tokens[pos + 1])))
            pos += 2
        k, coloring = _solve_instance(n, edges)
        out.append(str(k))
        out.append(" ".join(str(c) for c in coloring))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
    if len(names) != 1:
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write(_parse_and_solve(data))


if __name__ == "__main__":
    main()
