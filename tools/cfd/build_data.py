"""Données compactes de la page cfd/ : voiture (DrivAer) et avion (NASA CRM), calculs OpenFOAM déjà faits.

Lit l'export du profil (dépôt Wilsunrise, `live-assets/cfd/` : méta JSON, surface, lignes ; voir
generator/cfd/export.py là-bas) et refait hors ligne le tri des lignes du rendu WebP
(generator/cfd3d/scene.js et render_cfd.py) : la page n'a plus qu'à afficher.

- Voiture : lignes qui passent à moins de 18 cm de la carrosserie ; fenêtre de 5 m devant à 9 m derrière,
  fondu sur 2 m aux deux bouts (la page laisse tourner autour, on ne doit pas voir les lignes s'arrêter net).
- Avion : moitiés recollées, lignes du bout d'aile qui ne font pas un demi-tour écartées, avion mis à plat
  (incidence annulée), fenêtre de 12 m devant le nez (8 m devant le bout d'aile pour les lignes du
  tourbillon) à 24 m derrière, fondu sur 12 m. Mêmes réglages que le WebP.
- Par point : temps de transit cumulé (∫ ds/|U|, × U∞, en mètres) : les comètes filent à la vitesse locale.
- Couleur : niveau de vitesse 0 à 1, étalé sur les percentiles 2, 15, 40, 65, 88, 99 des vitesses affichées.
- Allègement : Douglas-Peucker sur la position, la vitesse et le fondu (erreur bornée), segments plafonnés.
- Quantification : positions en uint16 (différences successives), temps de transit en pas de 1 mm,
  niveau et fondu en uint8 ; surface en uint16, Cp en uint8. Le tout compressé en gzip.

Usage : python tools/cfd/build_data.py --src CHEMIN/live-assets/cfd --out cfd/data
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

PKNOTS = [0.02, 0.15, 0.4, 0.65, 0.88, 0.99]
CP_LO, CP_HI = -3.3, 1.05


def read(src: Path, meta_name: str, body_name: str, lines_name: str):
    meta = json.loads((src / meta_name).read_text())
    b = meta.get("body") or meta["car"]
    nv, nf = b["vertices"], b["faces"]
    raw = (src / body_name).read_bytes()
    v = np.frombuffer(raw, np.float32, nv * 3).reshape(-1, 3).astype(np.float64)
    f = np.frombuffer(raw, np.uint32, nf * 3, nv * 12).reshape(-1, 3)
    cp = np.frombuffer(raw, np.float16, nv, nv * 12 + nf * 12).astype(np.float64)
    n = meta["lines"]["points"]
    raw = (src / lines_name).read_bytes()
    P = np.frombuffer(raw, np.float32, n * 3).reshape(-1, 3).astype(np.float64)
    S = np.frombuffer(raw, np.float16, n, n * 12).astype(np.float64)
    offs = list(meta["lines"]["offsets"])
    return meta, v, f, cp, P, S, offs


# ---------------------------------------------------------------- voiture

def near_body(body: np.ndarray, r: float, h: float):
    """Grille d'occupation de la carrosserie (pas h), dilatée de r (même test que scene.js)."""
    lo = body.min(0) - r
    n = np.ceil((body.max(0) + r - lo) / h).astype(int) + 1
    k = int(np.ceil(r / h))
    g = np.zeros(n, bool)
    idx = np.unique(np.round((body - lo) / h).astype(int), axis=0)
    for a in range(-k, k + 1):
        for b in range(-k, k + 1):
            for c in range(-k, k + 1):
                if a * a + b * b + c * c > k * k:
                    continue
                j = idx + [a, b, c]
                ok = np.all((j >= 0) & (j < n), axis=1)
                g[j[ok, 0], j[ok, 1], j[ok, 2]] = True

    def test(p: np.ndarray) -> bool:
        j = np.round((p - lo) / h).astype(int)
        ok = np.all((j >= 0) & (j < n), axis=1)
        return bool(g[j[ok, 0], j[ok, 1], j[ok, 2]].any())
    return test


def car_lines(meta, v, P, S, offs):
    test = near_body(v, 0.18, 0.05)
    x0, x1 = v[:, 0].min() - 5.0, v[:, 0].max() + 9.0
    out = []
    for l in range(len(offs) - 1):
        a, b = offs[l], offs[l + 1]
        if not test(P[a:b:2]):
            continue
        p, s = P[a:b], S[a:b]
        m = (p[:, 0] >= x0) & (p[:, 0] <= x1)
        if m.sum() < 4:
            continue
        i0, i1 = np.argmax(m), len(m) - np.argmax(m[::-1])
        out.append((p[i0:i1], s[i0:i1], 0, fade_ends(p[i0:i1], 2.0)))
    return out


# ---------------------------------------------------------------- avion

def vortex_hidden(meta, P, offs, min_turns=0.5):
    """Lignes du sillage du bout d'aile qui font moins de min_turns tours autour du cœur (render_cfd.py)."""
    lm = meta["case"]["landmarks"]
    Q = P.copy()
    Q[:, 1] = np.abs(Q[:, 1])
    b, xt = lm["semispan"], lm["tip_te"][0]
    lines = [Q[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
    in_wake = lambda p: (p[:, 0] > xt) & (p[:, 1] > b - 4) & (p[:, 1] < b + 2)
    tip = [i for i, p in enumerate(lines) if in_wake(p).sum() > 50]
    xs = np.arange(xt + 1, xt + 36, 2.0)
    pts = np.concatenate([lines[i] for i in tip])
    core = np.array([np.median(pts[np.abs(pts[:, 0] - x) < 0.5][:, 1:], axis=0) for x in xs])
    hidden = set()
    for i in tip:
        q = lines[i][(lines[i][:, 0] > xs[0]) & (lines[i][:, 0] < xs[-1])]
        t = 0.0
        if len(q) >= 10:
            cy, cz = np.interp(q[:, 0], xs, core[:, 0]), np.interp(q[:, 0], xs, core[:, 1])
            a = np.unwrap(np.arctan2(q[:, 2] - cz, q[:, 1] - cy))
            t = abs(a[-1] - a[0]) / (2 * np.pi)
        if t < min_turns:
            hidden.add(i)
    return hidden, len(tip)


def join_halves(meta, P, S, offs, hidden0, tol=0.2):
    """Recolle les deux moitiés de chaque ligne (fin de l'une à moins de tol du début de l'autre, même famille)."""
    fam0 = meta["lines"]["family"]
    n0 = len(offs) - 1
    firsts = {}
    key = lambda p: tuple(np.round(p / tol).astype(int))
    for l in range(n0):
        p = P[offs[l]]
        for dx in (-tol, 0, tol):
            for dy in (-tol, 0, tol):
                for dz in (-tol, 0, tol):
                    firsts.setdefault(key(p + [dx, dy, dz]), []).append(l)
    nxt, prev = [-1] * n0, [False] * n0
    for l in range(n0):
        e = P[offs[l + 1] - 1]
        for m in firsts.get(key(e), []):
            if m == l or prev[m] or fam0[m] != fam0[l]:
                continue
            if np.linalg.norm(e - P[offs[m]]) > tol:
                continue
            nxt[l], prev[m] = m, True
            break
    out = []
    for l in range(n0):
        if prev[l]:
            continue
        chain, m = [], l
        while m >= 0:
            chain.append(m)
            m = nxt[m]
        if any(c in hidden0 for c in chain):
            continue
        out.append((np.concatenate([P[offs[c]:offs[c + 1]] for c in chain]),
                    np.concatenate([S[offs[c]:offs[c + 1]] for c in chain]), fam0[l]))
    return out


def plane_lines(meta, P, S, offs):
    hidden, ntip = vortex_hidden(meta, P, offs)
    joined = join_halves(meta, P, S, offs, hidden)
    names = meta["lines"]["families"]
    tipfam = {names.index("streamLinesTip"), names.index("streamLinesCore")}
    bbox, lm = meta["case"]["bbox"], meta["case"]["landmarks"]
    x_nose, x_tip, x_to = bbox[0][0] - 12, lm["tip_le"][0] - 8, bbox[1][0] + 24
    out = []
    for p, s, fam in joined:
        x_from = x_tip if fam in tipfam else x_nose
        i = 0
        while i < len(p) - 2 and p[i, 0] < x_from:
            i += 1
        e = len(p)
        while e > i + 2 and p[e - 1, 0] > x_to:
            e -= 1
        q = p[i:e]
        out.append((q, s[i:e], 1 if fam in tipfam else 0, fade_ends(q, 12.0)))
    print(f"  avion : {ntip} lignes dans le sillage du bout d'aile, {len(hidden)} écartées (< 0,5 tour) ; "
          f"{len(out)} lignes recollées gardées")
    return out


def fade_ends(p: np.ndarray, fade: float) -> np.ndarray:
    ds = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    s = np.cumsum(ds)
    a = np.minimum(s / fade, 1) ** 1.5
    b = np.minimum((s[-1] - s) / fade, 1) ** 1.5
    return np.minimum(a, b)


def level_xz(p: np.ndarray, meta) -> np.ndarray:
    """Avion à plat : rotation (x, z) de +alpha autour du point de référence des moments (scene.js)."""
    a = np.radians(meta["case"]["alpha_deg"])
    cx, cz = meta["case"]["mrc"][0], meta["case"]["mrc"][2]
    c, s = np.cos(a), np.sin(a)
    q = p.copy()
    rx, rz = p[:, 0] - cx, p[:, 2] - cz
    q[:, 0], q[:, 2] = cx + rx * c - rz * s, cz + rx * s + rz * c
    return q


def to_three(p: np.ndarray) -> np.ndarray:
    """Repère du calcul (x vers l'arrière, z vers le haut) → three.js (Y vers le haut) : (x, z, −y)."""
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)


# ---------------------------------------------------------------- allègement

def simplify(p, s, w, tol, s_tol, w_tol, max_len):
    """Douglas-Peucker sur la position, la vitesse et le fondu ; segments plus courts que max_len."""
    keep = np.zeros(len(p), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        t = np.linspace(0, 1, b - a + 1)[1:-1, None]
        err = np.linalg.norm(p[a + 1:b] - (p[a] + (p[b] - p[a]) * t), axis=1) / tol
        err = np.maximum(err, np.abs(s[a + 1:b] - (s[a] + (s[b] - s[a]) * t[:, 0])) / s_tol)
        err = np.maximum(err, np.abs(w[a + 1:b] - (w[a] + (w[b] - w[a]) * t[:, 0])) / w_tol)
        k = int(np.argmax(err))
        if err[k] > 1 or np.linalg.norm(p[b] - p[a]) > max_len:
            m = a + 1 + k
            keep[m] = True
            stack += [(a, m), (m, b)]
    return keep


def reorder(v, f, cp):
    """Faces triées le long d'une courbe de Morton, sommets numérotés à leur première apparition :
    indices et positions varient peu d'un élément au suivant, gzip les compresse bien mieux."""
    c = v[f].mean(1)
    g = np.clip(((c - c.min(0)) / (np.ptp(c, 0).max() + 1e-9) * 1023).astype(np.int64), 0, 1023)
    code = np.zeros(len(f), np.int64)
    for bit in range(10):
        for ax in range(3):
            code |= ((g[:, ax] >> bit) & 1) << (3 * bit + ax)
    f = f[np.argsort(code, kind="stable")]
    flat = f.ravel()
    _, first = np.unique(flat, return_index=True)
    old = np.unique(flat)[np.argsort(first)]           # anciens indices, dans l'ordre de première apparition
    new = np.empty(len(v), np.int64)
    new[old] = np.arange(len(old))
    return v[old], new[f], cp[old]


def build(kind: str, meta, v, f, cp, lines, tol, max_len, seed=7):
    lvl = (lambda p: level_xz(p, meta)) if kind == "plane" else (lambda p: p)
    body = to_three(lvl(v))

    # temps de transit sur la ligne pleine résolution, puis allègement
    rows = []
    n_in = 0
    for p, s, fam, w in lines:
        ds = np.linalg.norm(np.diff(p, axis=0), axis=1)
        tau = np.r_[0, np.cumsum(ds / np.maximum(0.5 * (s[1:] + s[:-1]), 0.05))]
        n_in += len(p)
        k = simplify(p, s, w, tol, 0.025, 0.04, max_len)
        rows.append((to_three(lvl(p[k])), s[k], tau[k], w[k], fam, s, w))

    # échelle de couleur : percentiles des vitesses affichées (poids : points pleine résolution visibles)
    all_s = np.concatenate([r[5][r[6] > 0.02] for r in rows])
    q = np.quantile(all_s, PKNOTS)

    def level(sv):
        return np.interp(sv, q, np.linspace(0, 1, len(q)))

    order = np.random.default_rng(seed).permutation(len(rows))   # le curseur « nombre de lignes » prend les N premières
    rows = [rows[i] for i in order]

    P = np.concatenate([r[0] for r in rows])
    offs = np.r_[0, np.cumsum([len(r[0]) for r in rows])].astype(np.uint32)
    lo = np.minimum(P.min(0), body.min(0)) - 0.01
    hi = np.maximum(P.max(0), body.max(0)) + 0.01
    sc = (hi - lo) / 65535

    def q16(x, lo_, sc_):
        return np.clip(np.round((x - lo_) / sc_), 0, 65535).astype(np.int64)

    def delta16(qv):
        d = np.diff(np.r_[np.zeros((1, qv.shape[1]), np.int64), qv], axis=0)
        return (d % 65536).astype(np.uint16)

    tau_step = 1e-3
    dtau = []
    for r in rows:
        qt = np.round(r[2] / tau_step).astype(np.int64)
        dtau.append(np.diff(np.r_[qt[:1], qt]))
    dtau = np.concatenate(dtau)
    assert dtau.max() < 65536 and dtau.min() >= 0, dtau.max()

    body, f, cp = reorder(body, f, cp)
    blo, bhi = body.min(0), body.max(0)
    bsc = (bhi - blo) / 65535
    fi = f.astype(np.int64).ravel()
    assert len(v) < 65536
    sections = {
        "lpos": delta16(q16(P, lo, sc)).tobytes(),
        "ltau": dtau.astype(np.uint16).tobytes(),
        "llev": np.round(np.concatenate([level(r[1]) for r in rows]) * 255).astype(np.uint8).tobytes(),
        "lvis": np.round(np.concatenate([r[3] for r in rows]) * 255).astype(np.uint8).tobytes(),
        "loff": offs.tobytes(),
        "lfam": np.array([r[4] for r in rows], np.uint8).tobytes(),
        "bpos": delta16(q16(body, blo, bsc)).tobytes(),
        "bidx": (np.diff(np.r_[0, fi]) % 65536).astype(np.uint16).tobytes(),
        "bcp": np.round((np.clip(cp, CP_LO, CP_HI) - CP_LO) / (CP_HI - CP_LO) * 255).astype(np.uint8).tobytes(),
    }
    header = {
        "kind": kind, "points": int(len(P)), "lines": len(rows), "verts": int(len(v)), "faces": int(len(f)),
        "lineLo": lo.tolist(), "lineScale": sc.tolist(), "bodyLo": blo.tolist(), "bodyScale": bsc.tolist(),
        "tauStep": tau_step, "cpRange": [CP_LO, CP_HI], "speedKnots": q.round(4).tolist(),
        "sections": [],
    }
    for name in ("lpos", "ltau", "bpos", "bidx"):          # uint16 en deux plans d'octets (bas puis haut) : gzip y gagne
        a16 = np.frombuffer(sections[name], np.uint16)
        sections[name] = (a16 & 255).astype(np.uint8).tobytes() + (a16 >> 8).astype(np.uint8).tobytes()
    blob = b""
    for name, data in sections.items():
        blob += b"\0" * (-len(blob) % 4)
        header["sections"].append([name, len(blob), len(data)])
        blob += data
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 4)
    raw = b"CFD1" + np.uint32(len(hj)).tobytes() + hj + blob
    print(f"  {kind} : {len(rows)} lignes, {n_in} → {len(P)} points ; surface {len(v)} sommets, {len(f)} faces ; "
          f"vitesses aux percentiles {PKNOTS} = {q.round(3).tolist()} ; brut {len(raw) / 1e6:.2f} Mo")
    return raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="export du calcul (branche live-assets, dossier cfd/)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    meta, v, f, cp, P, S, offs = read(a.src, "cfd.json", "cfd-car.bin", "cfd-lines.bin")
    car = build("car", meta, v, f, cp, car_lines(meta, v, P, S, offs), tol=0.004, max_len=0.25)
    meta, v, f, cp, P, S, offs = read(a.src / "plane", "plane.json", "plane-body.bin", "plane-lines.bin")
    plane = build("plane", meta, v, f, cp, plane_lines(meta, P, S, offs), tol=0.03, max_len=2.5)

    for name, raw in (("car", car), ("plane", plane)):
        gz = gzip.compress(raw, 9, mtime=0)
        (a.out / f"{name}.bin.gz").write_bytes(gz)
        print(f"  {name}.bin.gz : {len(gz) / 1e6:.2f} Mo")


if __name__ == "__main__":
    main()
