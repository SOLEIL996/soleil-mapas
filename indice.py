"""Índice de mapas de Soleil (regions.json).

Toma el índice de litedash-maps (mapas para ver y búsqueda de cada estado) y le pone las CALLES PARA RUTAS de Soleil
(armadas con armar.py: glorietas, letreros, salidas y pasillos de estacionamiento) que se publican en el Release "mapas".

  python3 indice.py plan              -> lista JSON de ids de México
  python3 indice.py poly ID           -> contorno del estado (GeoJSON) para recortar el mapa de México
  python3 indice.py index OWNER/REPO  -> regions.json final (con lo armado en meta/*.json)
"""
import json
import os
import sys
import urllib.request

UPSTREAM = "https://raw.githubusercontent.com/IrvingGuerra/litedash-maps/main/regions.json"


def upstream():
    with urllib.request.urlopen(urllib.request.Request(UPSTREAM, headers={"User-Agent": "soleil-mapas"}), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def is_mx(r):
    return str(r.get("country", "")).upper() in ("MX", "MEX", "MEXICO", "MÉXICO")


def main():
    cmd = sys.argv[1]
    up = upstream()
    regs = up["regions"]
    if cmd == "plan":
        print(json.dumps([r["id"] for r in regs if is_mx(r)]))
        return
    if cmd == "poly":
        r = next(x for x in regs if x["id"] == sys.argv[2])
        rings = r.get("shape") or []
        if not rings:
            w, s, e, n = r["bbox"]
            rings = [[[w, s], [e, s], [e, n], [w, n], [w, s]]]
        polys = []
        for ring in rings:
            ring = [list(p) for p in ring]
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            polys.append([ring])
        print(json.dumps({"type": "Feature", "properties": {}, "geometry": {"type": "MultiPolygon", "coordinates": polys}}))
        return
    if cmd == "index":
        repo = sys.argv[2]
        base_up = up["base"]
        rel = f"https://github.com/{repo}/releases/download/mapas/"
        out = []
        for r in regs:
            r = json.loads(json.dumps(r))
            fs = r.get("files", {})
            # los nombres quedan como dirección completa: Soleil pega base ("") + nombre
            for k in ("map", "search", "routes"):
                if k in fs and not fs[k]["name"].startswith("http"):
                    fs[k]["name"] = base_up + fs[k]["name"]
            mp = os.path.join("meta", r["id"] + ".json")
            if os.path.isfile(mp):
                m = json.load(open(mp))
                fs["routes"] = {"name": rel + m["file"], "size": m["size"], "sha256": m["sha256"]}
            r["files"] = fs
            out.append(r)
        print(json.dumps({"version": 1, "base": "", "regions": out}, ensure_ascii=False, separators=(",", ":")))
        return
    raise SystemExit("comando desconocido")


if __name__ == "__main__":
    main()
