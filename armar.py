"""Armador de mapas de rutas de Soleil.

De uno o varios .osm.pbf saca un archivo .ldm que lee RoadGraph.kt (formato LDM0, el mismo que LiteDash) y le agrega al
final una sección EXT1 con lo que el formato de LiteDash no traía:
  - qué tramos son glorieta
  - el número de carretera (ref: "MEX 57")
  - el letrero de las rampas (destination / destination:ref: "Querétaro", "Camelinas")
  - el número de las salidas de autopista (highway=motorway_junction + ref en el cruce)

Uso: python3 armar.py salida.ldm a.osm.pbf [b.osm.pbf ...]
"""
import math
import struct
import sys
import time
from collections import defaultdict

import numpy as np

import pbf

CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
           "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "road", "service"]
CLASS_OF = {c: i for i, c in enumerate(CLASSES)}
NO_ACCESS = {"no", "private"}
CELL = 0.01
M_PER_DEG = 111_195.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def oneway_of(tags, cls):
    ow = tags.get("oneway", "")
    jn = tags.get("junction", "")
    if ow in ("yes", "1", "true"):
        return 1
    if ow in ("-1", "reverse"):
        return -1
    if ow == "no":
        return 0
    if jn in ("roundabout", "circular") or cls == "motorway":
        return 1
    if cls == "motorway_link":
        return 1
    return 0


def maxspeed_of(tags):
    v = tags.get("maxspeed", "")
    try:
        if "mph" in v:
            return min(255, int(float(v.split()[0]) * 1.609))
        return min(255, int(float(v.split()[0])))
    except Exception:
        return 0


def drivable(tags):
    hw = tags.get("highway")
    if hw not in CLASS_OF:
        return None
    if tags.get("area") == "yes":
        return None
    acc = tags.get("motor_vehicle", tags.get("motorcar", tags.get("vehicle", tags.get("access", ""))))
    if acc in NO_ACCESS:
        return None
    # Los pasillos de estacionamiento SÍ entran (dic 2026: para llegar hasta adentro), pero muy lentos (6 km/h, ver
    # maxspeed_of en main): la ruta solo los usa para llegar o salir de un lugar, nunca para atajar.
    if hw == "service" and tags.get("service") in ("drive-through", "emergency_access"):
        return None
    return hw


def clean_list(s):
    return " / ".join(x.strip() for x in s.split(";") if x.strip())


def ref_label(ref):
    """'57' → 'MEX 57' (las federales de México vienen solo con el número)."""
    r = clean_list(ref)
    if r and all(ch.isdigit() or ch in "D " for ch in r.split(" / ")[0]):
        return "MEX " + r
    return r


def main(out, paths):
    # ---------- pasada 1: caminos y restricciones ----------
    ways = {}
    rels = []
    for path in paths:
        log("caminos de", path)
        for raw in pbf.blocks(path):
            _, ws, rs = pbf.parse_block(raw, want_ways=True, want_rels=True)
            for wid, tags, refs in ws:
                hw = drivable(tags)
                if hw is None or len(refs) < 2 or wid in ways:
                    continue
                ways[wid] = (hw, tags, refs)
            for rid, tags, mem in rs:
                if tags.get("type") == "restriction" and tags.get("restriction", "").startswith(("no_", "only_")):
                    rels.append((tags["restriction"], mem))
    log("caminos:", len(ways), "restricciones:", len(rels))

    use = defaultdict(int)
    for hw, tags, refs in ways.values():
        for i, n in enumerate(refs):
            use[n] += 2 if i == 0 or i == len(refs) - 1 else 1
    need = np.array(sorted(use.keys()), dtype=np.int64)
    log("nodos necesarios:", len(need))

    # ---------- pasada 2: coordenadas + salidas de autopista ----------
    lat = np.full(len(need), np.iinfo(np.int32).min, dtype=np.int32)
    lon = np.zeros(len(need), dtype=np.int32)
    exits = {}   # node id → texto de la salida
    blocked = set()   # plumas/rejas privadas y postes: por ahí no pasa un auto
    for path in paths:
        log("nodos de", path)
        for raw in pbf.blocks(path):
            ns, _, _ = pbf.parse_block(raw, want_nodes=True)
            for ids, la, lo, tags in ns:
                idx = np.searchsorted(need, ids)
                idx[idx >= len(need)] = 0
                ok = need[idx] == ids
                lat[idx[ok]] = la[ok]
                lon[idx[ok]] = lo[ok]
                if tags:
                    for k in np.nonzero(ok)[0]:
                        t = tags[k]
                        bar = t.get("barrier", "")
                        acc = t.get("motor_vehicle", t.get("access", ""))
                        if (bar in ("gate", "lift_gate", "swing_gate", "sliding_gate") and acc in ("private", "no", "delivery")) or \
                                (bar in ("bollard", "block", "jersey_barrier", "chain") and acc not in ("yes", "permissive", "customers", "destination")):
                            blocked.add(int(ids[k]))
                        if t.get("highway") == "motorway_junction":
                            # hacia dónde lleva la salida (en México casi siempre viene en exit_to, rara vez con número)
                            txt = clean_list(t.get("exit_to", "") or t.get("name", "") or t.get("destination", ""))
                            if txt:
                                exits[int(ids[k])] = txt
    missing = int((lat == np.iinfo(np.int32).min).sum())
    log("sin coordenadas:", missing, "salidas numeradas:", len(exits), "accesos cerrados:", len(blocked))

    def coord(n):
        i = int(np.searchsorted(need, n))
        return int(lat[i]), int(lon[i])

    def has(n):
        i = int(np.searchsorted(need, n))
        return i < len(need) and need[i] == n and lat[i] != np.iinfo(np.int32).min

    # ---------- cruces y tramos ----------
    names = {"": -1}
    name_list = []

    def nid(s):
        if not s:
            return -1
        if s not in names:
            names[s] = len(name_list)
            name_list.append(s)
        return names[s]

    vert_of = {}      # osm node → índice provisional
    vlist = []

    def vtx(n):
        v = vert_of.get(n)
        if v is None:
            v = len(vlist)
            vert_of[n] = v
            vlist.append(n)
        return v

    edges = []        # (a, b, inner[(lat,lon)], lenM, cls, kmh, name, oneway, flags, ref, dest)
    way_edges = defaultdict(list)   # wid → [(edge, a_node, b_node)]
    for wid, (hw, tags, refs) in ways.items():
        refs = [n for n in refs if has(n)]
        if len(refs) < 2:
            continue
        cls = CLASS_OF[hw]
        kmh = maxspeed_of(tags)
        if hw == "service" and tags.get("service") == "parking_aisle" and kmh == 0:
            kmh = 6
        ow = oneway_of(tags, hw)
        if ow == -1:
            refs = refs[::-1]
            ow = 1
        rb = 1 if tags.get("junction") in ("roundabout", "circular") else 0
        name = tags.get("name", "")
        # nombre más completo si el alterno lo incluye ("Libramiento" → "Boulevard Libramiento Poniente", como lo dice Maps)
        alt = tags.get("alt_name", "").split(";")[0].strip()
        if alt and name and name.lower() in alt.lower() and len(alt) > len(name):
            name = alt
        ref = ref_label(tags.get("ref", "")) if cls in (0, 1, 2, 3) else ""
        dest = clean_list(tags.get("destination", "")) or clean_list(tags.get("destination:ref", ""))
        if dest and tags.get("destination:ref") and tags.get("destination"):
            dest = clean_list(tags["destination:ref"]) + " · " + dest
        start = 0
        for i in range(1, len(refs)):
            n = refs[i]
            if i == len(refs) - 1 or use[n] > 1:
                seg = refs[start:i + 1]
                if any(x in blocked for x in seg):      # pasa por una pluma privada: ese tramo no se usa
                    start = i
                    continue
                if seg[0] == seg[-1] and len(seg) <= 2:
                    start = i
                    continue
                pts = [coord(x) for x in seg]
                L = 0.0
                for (la1, lo1), (la2, lo2) in zip(pts, pts[1:]):
                    dy = (la2 - la1) / 1e6 * M_PER_DEG
                    dx = (lo2 - lo1) / 1e6 * M_PER_DEG * math.cos(math.radians(la1 / 1e6))
                    L += math.hypot(dx, dy)
                e = len(edges)
                edges.append((vtx(seg[0]), vtx(seg[-1]), pts[1:-1], L, cls, kmh, nid(name), ow, rb, nid(ref), nid(dest)))
                way_edges[wid].append((e, seg[0], seg[-1]))
                start = i
    log("cruces:", len(vlist), "tramos:", len(edges))

    # ---------- orden por celda ----------
    def cell(n):
        la, lo = coord(n)
        return int((la / 1e6 + 90) / CELL) * 65536 + int((lo / 1e6 + 180) / CELL)

    order = sorted(range(len(vlist)), key=lambda v: (cell(vlist[v]), vlist[v]))
    newv = [0] * len(vlist)
    for i, v in enumerate(order):
        newv[v] = i

    # mitades: cada tramo tiene dos (una que sale de cada punta)
    halves = defaultdict(list)   # vértice nuevo → [(target, edge, reversed, canLeave)]
    for e, (a, b, inner, L, cls, kmh, nm, ow, rb, rf, ds) in enumerate(edges):
        A, B = newv[a], newv[b]
        halves[A].append((B, e, False, True))
        halves[B].append((A, e, True, ow == 0))

    # restricciones de vuelta (de camino a camino por un cruce)
    turns = []
    for kind, mem in rels:
        frm = [m for t, m, r in mem if t == 1 and r == "from"]
        to = [m for t, m, r in mem if t == 1 and r == "to"]
        via = [m for t, m, r in mem if t == 0 and r == "via"]
        if len(frm) != 1 or len(to) != 1 or len(via) != 1 or via[0] not in vert_of:
            continue
        vn = via[0]
        ie = [e for e, a, b in way_edges.get(frm[0], []) if a == vn or b == vn]
        oe = [e for e, a, b in way_edges.get(to[0], []) if a == vn or b == vn]
        if not ie or not oe:
            continue
        for x in ie:
            for y in oe:
                turns.append((newv[vert_of[vn]], x, y, 0 if kind.startswith("no_") else 1))
    turns.sort()
    log("vueltas:", len(turns))

    # ---------- escribir ----------
    nV = len(vlist)
    nE = len(edges)
    cells = []
    vbytes = bytearray()
    hbytes = bytearray()
    hcount = 0
    last_cell = None
    for i, v in enumerate(order):
        n = vlist[v]
        c = cell(n)
        if c != last_cell:
            cells.append((c, i))
            last_cell = c
        la, lo = coord(n)
        vbytes += struct.pack("<iii", la, lo, hcount)
        for tgt, e, rev, can in halves[i]:
            hbytes += struct.pack("<iIB", tgt, e | (0x80000000 if rev else 0), 1 if can else 0)
            hcount += 1
    # forma: puntos interiores como deltas desde el cruce de origen del tramo
    sbytes = bytearray()
    ebytes = bytearray()

    def varint(x):
        o = bytearray()
        while True:
            b = x & 0x7F
            x >>= 7
            if x:
                o.append(b | 0x80)
            else:
                o.append(b)
                return o

    def zz(x):
        return (x << 1) ^ (x >> 63)

    for e, (a, b, inner, L, cls, kmh, nm, ow, rb, rf, ds) in enumerate(edges):
        off = len(sbytes)
        sbytes += varint(len(inner))
        pla, plo = coord(vlist[a])
        for la, lo in inner:
            sbytes += varint(zz(la - pla) & 0xFFFFFFFFFFFFFFFF)
            sbytes += varint(zz(lo - plo) & 0xFFFFFFFFFFFFFFFF)
            pla, plo = la, lo
        ebytes += struct.pack("<IBBii", min(int(round(L * 10)), 0xFFFFFFFF), cls, kmh, nm, off)
    nbody = bytearray()
    noffs = []
    for s in name_list:
        noffs.append(len(nbody))
        nbody += s.encode("utf-8")
    nbytes = struct.pack("<i", len(name_list)) + b"".join(struct.pack("<i", o) for o in noffs) + nbody
    tbytes = b"".join(struct.pack("<iiiB", v, i, o, k) for v, i, o, k in turns)
    cbytes = b"".join(struct.pack("<ii", c, f) for c, f in cells)

    # extra de Soleil
    ext = bytearray(b"EXT1") + struct.pack("<i", nE)
    for e, (a, b, inner, L, cls, kmh, nm, ow, rb, rf, ds) in enumerate(edges):
        ext += struct.pack("<Bii", rb, rf, ds)
    ex = sorted((newv[vert_of[n]], nid(t)) for n, t in exits.items() if n in vert_of)
    ext += struct.pack("<i", len(ex)) + b"".join(struct.pack("<ii", v, t) for v, t in ex)
    # las cadenas nuevas (ref/destino/salidas) ya quedaron en name_list: reescribir nombres
    nbody = bytearray()
    noffs = []
    for s in name_list:
        noffs.append(len(nbody))
        nbody += s.encode("utf-8")
    nbytes = struct.pack("<i", len(name_list)) + b"".join(struct.pack("<i", o) for o in noffs) + nbody

    head = 64
    oC = head
    oV = oC + len(cbytes)
    oH = oV + len(vbytes)
    oE = oH + len(hbytes)
    oS = oE + len(ebytes)
    oN = oS + len(sbytes)
    oT = oN + len(nbytes)
    oX = oT + len(tbytes)
    hdr = b"LDM0" + struct.pack("<i", 1) + struct.pack("<6i", len(cells), nV, hcount, nE, len(name_list), len(turns)) + \
        struct.pack("<8i", oC, oV, oH, oE, oS, oN, oT, oX)
    assert len(hdr) == 64
    with open(out, "wb") as f:
        f.write(hdr); f.write(cbytes); f.write(vbytes); f.write(hbytes); f.write(ebytes); f.write(sbytes)
        f.write(nbytes); f.write(tbytes); f.write(ext)
    los = [coord(n)[1] for n in vlist]; las = [coord(n)[0] for n in vlist]
    log("listo:", out, "%.1f MB" % ((oX + len(ext)) / 1e6), "bbox", min(los) / 1e6, min(las) / 1e6, max(los) / 1e6, max(las) / 1e6)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
