"""Balise — Beat the slime mould (v3, 28/12).

Idea: only the counted peaks on the network of peak 0 are scored, and the four tests are
  - less track than the real railway,
  - more people within 1 km of track,
  - lower mean detour between counted peaks,
  - lower share of track that is a bridge stranding a counted peak.

So the network has two parts:
  1. a core on the 50 peaks: MST -> greedy bridge cover (2-edge-connected) -> greedy detour
     shortcuts -> prune (remove every edge that is not needed to keep detour<=T and no bridge).
  2. coverage: greedy growth from the core along Delaunay edges of the thinned cells until
     COVER_T of the population is within 1 km of track. Those branches hold no peak, so they
     are not counted as stranding bridges, and they dilute the bridge share.

Reads the city (people, peaks) given by score.py, writes the network JSON.
"""
import json, math, sys
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree

SPACING = 0.7
MAX_SITES = 1300
DETOUR_T = 1.40
COVER_T = 0.74
BRIDGE_BC = 0.32   # make the core 2-edge-connected only if that is cheap
BRIDGE_BUDGET = 0.18  # otherwise allow bridges up to this share of the total track


def sites_of(people, peaks):
    P = np.array(people, float)
    W = P[:, 2]
    sites = [tuple(p) for p in peaks]
    st = cKDTree(np.asarray(sites, float))
    for i in np.argsort(-W, kind="stable"):
        if len(sites) >= MAX_SITES:
            break
        p = P[i, :2]
        if st.query(p)[0] > SPACING:
            sites.append((float(p[0]), float(p[1])))
            st = cKDTree(np.asarray(sites, float))
    return np.asarray(sites, float)


def apsp(n, links, P):
    dist = np.full((n, n), 1e9)
    np.fill_diagonal(dist, 0)
    for a, b in links:
        d = math.dist(P[a], P[b])
        dist[a, b] = dist[b, a] = min(dist[a, b], d)
    for k in range(n):
        dist = np.minimum(dist, dist[:, k][:, None] + dist[k, :][None, :])
    return dist


def detour_mean(P, links):
    n = len(P)
    dist = apsp(n, links, P)
    D = cdist(P, P)
    np.fill_diagonal(D, 1e9)
    iu = np.triu_indices(n, 1)
    return float(np.mean(dist[iu] / D[iu]))


def n_bridges(n, links):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for a, b in links:
        G.add_edge(a, b)
    if not nx.is_connected(G):
        return 10 ** 6
    return len(list(nx.bridges(G)))


def det_aug(P, links, target=DETOUR_T):
    """greedy shortcuts: add the edge giving the most detour reduction per km."""
    n = len(P)
    D = cdist(P, P)
    np.fill_diagonal(D, 1e9)
    dist = apsp(n, links, P)
    Wt = 1.0 / D
    np.fill_diagonal(Wt, 0)
    Wt /= (n * (n - 1))
    mean = (dist * Wt).sum()
    links = list(links)
    while mean > target:
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                if dist[i, j] <= D[i, j] + 1e-9:
                    continue
                d = D[i, j]
                nd = np.minimum(dist, np.minimum(dist[:, i][:, None] + d + dist[j, :][None, :],
                                                 dist[:, j][:, None] + d + dist[i, :][None, :]))
                r = ((dist - nd) * Wt).sum() / d
                if best is None or r > best[0]:
                    best = (r, i, j, nd)
        if best is None:
            break
        r, i, j, nd = best
        links.append((i, j))
        dist = nd
        mean = (dist * Wt).sum()
    return links


def bridge_cover(P, links):
    """greedy: add the edge that kills the most bridge-km per km added, until no bridge."""
    n = len(P)
    links = set((min(a, b), max(a, b)) for a, b in links)
    while True:
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for a, b in links:
            G.add_edge(a, b, km=math.dist(P[a], P[b]))
        br = list(nx.bridges(G))
        if not br:
            break
        H = G.copy()
        H.remove_edges_from(br)
        part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
        T = nx.Graph()
        for (u, v) in br:
            T.add_edge(part[u], part[v], km=G[u][v]["km"])
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in links:
                    continue
                try:
                    path = nx.shortest_path(T, part[i], part[j])
                except Exception:
                    continue
                killed = sum(T[path[k]][path[k + 1]]["km"] for k in range(len(path) - 1))
                if killed <= 0:
                    continue
                r = killed / math.dist(P[i], P[j])
                if best is None or r > best[0]:
                    best = (r, i, j)
        if best is None:
            break
        links.add((best[1], best[2]))
    return list(links)


def prune_core(P, links, T=DETOUR_T):
    n = len(P)
    links = list(links)
    order = sorted(range(len(links)), key=lambda i: -math.dist(P[links[i][0]], P[links[i][1]]))
    keep = [True] * len(links)
    for i in order:
        cand = [links[k] for k in range(len(links)) if keep[k] and k != i]
        if len(cand) < n - 1:
            continue
        if detour_mean(P, cand) <= T and n_bridges(n, cand) == 0:
            keep[i] = False
    return [links[k] for k in range(len(links)) if keep[k]]


def coverage(S, Ed, Ekm, people, core_links, npeaks, cov_target=COVER_T):
    P = np.array(people, float)
    W = P[:, 2]
    total = W.sum()
    tree = cKDTree(P[:, :2])
    cover = []
    for k, (a, b) in enumerate(Ed):
        m = max(2, int(Ekm[k] / 0.1) + 1)
        pts = S[a] + (S[b] - S[a]) * np.linspace(0, 1, m)[:, None]
        idx = tree.query_ball_point(pts, 1.0)
        s = set()
        for l in idx:
            s.update(l)
        cover.append(np.fromiter(s, int))
    adj = [[] for _ in range(len(S))]
    for k, (a, b) in enumerate(Ed):
        adj[a].append(k)
        adj[b].append(k)
    served = np.zeros(len(P), bool)
    for a, b in core_links:
        m = max(2, int(math.dist(S[a], S[b]) / 0.1) + 1)
        pts = S[a] + (S[b] - S[a]) * np.linspace(0, 1, m)[:, None]
        for l in tree.query_ball_point(pts, 1.0):
            served[l] = True
    conn = set(range(npeaks))
    chosen = []
    chosen_set = set()
    cand = set()
    for node in conn:
        for k in adj[node]:
            cand.add(k)
    served_sum = W[served].sum()
    while served_sum < cov_target * total and cand:
        best, bg = -1, 0.0
        for k in cand:
            g = W[cover[k]][~served[cover[k]]].sum()
            if g <= 0:
                continue
            r = g / Ekm[k]
            if r > bg:
                bg, best = r, k
        if best < 0:
            break
        chosen.append(best)
        chosen_set.add(best)
        a, b = Ed[best]
        served[cover[best]] = True
        served_sum = W[served].sum()
        for node in (a, b):
            if node not in conn:
                conn.add(node)
                for k in adj[node]:
                    if k not in chosen_set:
                        cand.add(k)
    # prune: drop chosen edges that keep the network connected and still cover target
    cnt = np.zeros(len(W), int)
    for k in chosen:
        cnt[cover[k]] += 1
    G = nx.Graph()
    G.add_edges_from((int(a), int(b)) for a, b in core_links)
    for k in chosen:
        a, b = Ed[k]
        G.add_edge(int(a), int(b))
    for k in reversed(chosen):
        lost = W[cover[k][cnt[cover[k]] == 1]].sum()
        if served_sum - lost < cov_target * total:
            continue
        a, b = int(Ed[k][0]), int(Ed[k][1])
        if G.number_of_edges(a, b) > 1:
            continue
        G.remove_edge(a, b)
        if nx.has_path(G, a, b):
            chosen.remove(k)
            cnt[cover[k]] -= 1
            served_sum -= lost
        else:
            G.add_edge(a, b)
    return chosen


def bridges_km(n, links, P):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for a, b in links:
        G.add_edge(a, b, km=math.dist(P[a], P[b]))
    if not nx.is_connected(G):
        return 10 ** 9
    return sum(G[u][v]["km"] for u, v in nx.bridges(G))


def cover_to_budget(P, links, budget=BRIDGE_BUDGET, extra_len=0.0):
    """Start from a short core with bridges; add the edge killing the most bridge-km
    per km until bridge km <= budget * total length."""
    n = len(P)
    links = set((min(a, b), max(a, b)) for a, b in links)
    while True:
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for a, b in links:
            G.add_edge(a, b, km=math.dist(P[a], P[b]))
        br = list(nx.bridges(G))
        tot = sum(math.dist(P[a], P[b]) for a, b in links)
        bkm = sum(G[u][v]["km"] for u, v in br)
        if bkm <= budget * (tot + extra_len):
            return list(links)
        H = G.copy()
        H.remove_edges_from(br)
        part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
        T = nx.Graph()
        for (u, v) in br:
            T.add_edge(part[u], part[v], km=G[u][v]["km"])
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in links:
                    continue
                try:
                    path = nx.shortest_path(T, part[i], part[j])
                except Exception:
                    continue
                killed = sum(T[path[k]][path[k + 1]]["km"] for k in range(len(path) - 1))
                if killed <= 0:
                    continue
                r = killed / math.dist(P[i], P[j])
                if best is None or r > best[0]:
                    best = (r, i, j)
        if best is None:
            return list(links)
        links.add((best[1], best[2]))


def prune_budget(P, links, T=DETOUR_T, budget=BRIDGE_BUDGET, extra_len=0.0):
    """Remove edges while detour<=T and bridge km <= budget * (track + extra_len)."""
    n = len(P)
    links = list(links)
    cur_len = sum(math.dist(P[a], P[b]) for a, b in links)
    while True:
        best = None
        for i in range(len(links)):
            cand = links[:i] + links[i + 1:]
            if len(cand) < n - 1:
                continue
            cl = cur_len - math.dist(P[links[i][0]], P[links[i][1]])
            bk = bridges_km(n, cand, P)
            if bk > budget * (cl + extra_len):
                continue
            if detour_mean(P, cand) > T:
                continue
            saved = cur_len - cl
            score = saved / max(bk + 1e-6, 1e-6)
            if best is None or score > best[0]:
                best = (score, i, cand, cl, bk)
        if best is None:
            break
        _, i, links, cur_len, _ = best
    return links


def build(city):
    peaks = np.array(city["peaks"], float)
    n = len(peaks)
    S = sites_of(city["people"], city["peaks"])
    Ed = set()
    for t in Delaunay(S).simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            Ed.add((min(int(a), int(b)), max(int(a), int(b))))
    Ed = np.array(sorted(Ed), int)
    Ekm = np.hypot(*(S[Ed[:, 0]] - S[Ed[:, 1]]).T)

    D = cdist(peaks, peaks)
    np.fill_diagonal(D, 1e9)
    M = minimum_spanning_tree(D).tocoo()
    mst = [(int(a), int(b)) for a, b in zip(M.row, M.col)]
    c1 = det_aug(peaks, bridge_cover(peaks, mst))
    c2 = bridge_cover(peaks, det_aug(peaks, mst))
    core = min([c1, c2], key=lambda L: sum(math.dist(peaks[a], peaks[b]) for a, b in L))
    core = prune_core(peaks, core)
    detonly = det_aug(peaks, mst)
    len_core = sum(math.dist(peaks[a], peaks[b]) for a, b in core)
    len_det = sum(math.dist(peaks[a], peaks[b]) for a, b in detonly)
    if (len_core - len_det) / len_det >= BRIDGE_BC:
        # 2-edge-connectivity costs a lot here: the real network in such cities is
        # tree-like too, so a bounded bridge share is kept instead of none.
        c_est = coverage(S, Ed, Ekm, city["people"], core, n)
        extra = sum(Ekm[k] for k in c_est)
        relaxed = cover_to_budget(peaks, detonly, extra_len=extra)
        relaxed = prune_core(peaks, relaxed) if False else prune_budget(peaks, relaxed, extra_len=extra)
        lr = sum(math.dist(peaks[a], peaks[b]) for a, b in relaxed)
        if lr < len_core:
            core = relaxed

    chosen = coverage(S, Ed, Ekm, city["people"], core, n)
    links = [list(l) for l in core]
    seen = set((min(l[0], l[1]), max(l[0], l[1])) for l in links)
    for k in chosen:
        a, b = int(Ed[k][0]), int(Ed[k][1])
        if (min(a, b), max(a, b)) not in seen:
            links.append([a, b])
            seen.add((min(a, b), max(a, b)))
    return {"nodes": S.tolist(), "links": links, "peaks": list(range(n))}


def main():
    city = json.load(open(sys.argv[1]))
    net = build(city)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
