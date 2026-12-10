"""Lector mínimo de OpenStreetMap .osm.pbf (sin dependencias: zlib + numpy).

Lee en dos pasadas:
  1) caminos (ways) con highway=* para autos + relaciones de vueltas prohibidas/obligatorias
  2) solo las coordenadas de los nodos que usan esos caminos (+ nodos de salida de autopista: highway=motorway_junction)
"""
import struct
import zlib
import numpy as np


def _varint(b, p):
    r = 0
    s = 0
    while True:
        c = b[p]
        p += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, p
        s += 7


def _fields(b):
    """(número de campo, tipo, valor) de un mensaje protobuf. Valor = int (varint) o memoryview (bytes)."""
    p = 0
    n = len(b)
    while p < n:
        key, p = _varint(b, p)
        f, t = key >> 3, key & 7
        if t == 0:
            v, p = _varint(b, p)
        elif t == 2:
            ln, p = _varint(b, p)
            v = b[p:p + ln]
            p += ln
        elif t == 5:
            v = b[p:p + 4]
            p += 4
        elif t == 1:
            v = b[p:p + 8]
            p += 8
        else:
            raise ValueError("tipo protobuf %d" % t)
        yield f, t, v


def _packed(b):
    out = []
    p = 0
    n = len(b)
    ap = out.append
    while p < n:
        r = 0
        s = 0
        while True:
            c = b[p]
            p += 1
            r |= (c & 0x7F) << s
            if c < 0x80:
                break
            s += 7
        ap(r)
    return out


def _zz(v):
    return (v >> 1) ^ -(v & 1)


def _packed_sint_delta(b):
    acc = 0
    out = []
    for v in _packed(b):
        acc += _zz(v)
        out.append(acc)
    return out


def blocks(path):
    """Cada PrimitiveBlock (ya descomprimido) del archivo."""
    with open(path, 'rb') as f:
        while True:
            h = f.read(4)
            if len(h) < 4:
                return
            (hl,) = struct.unpack('>I', h)
            hdr = f.read(hl)
            typ = None
            size = 0
            for fn, t, v in _fields(hdr):
                if fn == 1:
                    typ = bytes(v).decode()
                elif fn == 3:
                    size = v
            blob = f.read(size)
            if typ != 'OSMData':
                continue
            raw = None
            for fn, t, v in _fields(blob):
                if fn == 1:
                    raw = bytes(v)
                elif fn == 3:
                    raw = zlib.decompress(bytes(v))
            if raw is not None:
                yield raw


def parse_block(raw, want_nodes=False, want_ways=False, want_rels=False):
    st = []
    groups = []
    gran = 100
    lat_off = 0
    lon_off = 0
    for fn, t, v in _fields(raw):
        if fn == 1:
            st = [bytes(s).decode('utf-8', 'replace') for f2, t2, s in _fields(v) if f2 == 1]
        elif fn == 2:
            groups.append(v)
        elif fn == 17:
            gran = v
        elif fn == 19:
            lat_off = v
        elif fn == 20:
            lon_off = v
    nodes = []   # (ids, lat, lon, tags_por_nodo o None)
    ways = []    # (id, tags dict, refs list)
    rels = []    # (id, tags, [(type, ref, role)])
    for g in groups:
        for fn, t, v in _fields(g):
            if fn == 2 and want_nodes:
                ids = lats = lons = kv = None
                for f2, t2, v2 in _fields(v):
                    if f2 == 1:
                        ids = _packed_sint_delta(v2)
                    elif f2 == 8:
                        lats = _packed_sint_delta(v2)
                    elif f2 == 9:
                        lons = _packed_sint_delta(v2)
                    elif f2 == 10:
                        kv = _packed(v2)
                if ids:
                    la = (np.array(lats, dtype=np.int64) * gran + lat_off) // 1000   # micro grados (1e-6)
                    lo = (np.array(lons, dtype=np.int64) * gran + lon_off) // 1000
                    tags = None
                    if kv:
                        tags = []
                        cur = {}
                        i = 0
                        while i < len(kv):
                            k = kv[i]
                            if k == 0:
                                tags.append(cur)
                                cur = {}
                                i += 1
                            else:
                                cur[st[k]] = st[kv[i + 1]]
                                i += 2
                    nodes.append((np.array(ids, dtype=np.int64), la.astype(np.int32), lo.astype(np.int32), tags))
            elif fn == 1 and want_nodes:
                # nodos sueltos (no densos): raros en extractos modernos
                nid = 0; la = lo = 0; keys = vals = []
                for f2, t2, v2 in _fields(v):
                    if f2 == 1: nid = _zz(v2)
                    elif f2 == 2: keys = _packed(v2)
                    elif f2 == 3: vals = _packed(v2)
                    elif f2 == 8: la = _zz(v2)
                    elif f2 == 9: lo = _zz(v2)
                tg = {st[k]: st[x] for k, x in zip(keys, vals)}
                nodes.append((np.array([nid], dtype=np.int64), np.array([(la * gran + lat_off) // 1000], dtype=np.int32),
                              np.array([(lo * gran + lon_off) // 1000], dtype=np.int32), [tg]))
            elif fn == 3 and want_ways:
                wid = 0; keys = vals = refs = []
                for f2, t2, v2 in _fields(v):
                    if f2 == 1: wid = v2
                    elif f2 == 2: keys = _packed(v2)
                    elif f2 == 3: vals = _packed(v2)
                    elif f2 == 8: refs = _packed_sint_delta(v2)
                ways.append((wid, {st[k]: st[x] for k, x in zip(keys, vals)}, refs))
            elif fn == 4 and want_rels:
                rid = 0; keys = vals = roles = memids = types = []
                for f2, t2, v2 in _fields(v):
                    if f2 == 1: rid = v2
                    elif f2 == 2: keys = _packed(v2)
                    elif f2 == 3: vals = _packed(v2)
                    elif f2 == 8: roles = _packed(v2)
                    elif f2 == 9: memids = _packed_sint_delta(v2)
                    elif f2 == 10: types = _packed(v2)
                rels.append((rid, {st[k]: st[x] for k, x in zip(keys, vals)},
                             [(ty, m, st[r]) for ty, m, r in zip(types, memids, roles)]))
    return nodes, ways, rels
