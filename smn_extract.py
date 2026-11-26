#!/usr/bin/env python3
"""Extrahiert die SMN-WRF-Vorhersage (4 km, Servicio Meteorológico Nacional Argentinien)
für eine feste Punktliste und schreibt eine kleine JSON-Datei für die Patagonien-App.
Quelle: s3://smn-ar-wrf (AWS Open Data, Lizenz CC BY 2.5 AR). Liest nur die benötigten Datenblöcke (HTTP-Range)."""
import json, sys, time, datetime as dt, concurrent.futures as cf
import numpy as np, h5py, fsspec, requests
B = "https://smn-ar-wrf.s3.us-west-2.amazonaws.com/"
VARS = ["T2", "PP", "magViento10", "dirViento10"]
def exists(key):
    return requests.head(B + key, timeout=30).status_code == 200
def latest_run():
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for back in range(0, 48, 6):
        t = now - dt.timedelta(hours=back); h = (t.hour // 6) * 6; r = t.replace(hour=h, minute=0, second=0, microsecond=0)
        p = f"DATA/WRF/DET/{r:%Y/%m/%d/%H}/WRFDETAR_01H_{r:%Y%m%d_%H}_"
        if exists(p + "072.nc"): return r, p
    raise SystemExit("kein vollständiger Lauf gefunden")
def open_nc(key):
    f = fsspec.open(B + key, mode="rb", block_size=4 * 2**20, cache_type="readahead").open()
    return h5py.File(f, "r")
def main(points_file, out_file, hours=72):
    pts = json.load(open(points_file))
    run, pre = latest_run(); print("Lauf", run, file=sys.stderr)
    with open_nc(pre + "000.nc") as f:
        lat = f["lat"][:]; lon = f["lon"][:]
    idx = []
    for p in pts:
        d = (lat - p["la"]) ** 2 + ((lon - p["lo"]) * np.cos(np.radians(p["la"]))) ** 2
        i = np.unravel_index(int(d.argmin()), d.shape); idx.append((int(i[0]), int(i[1]), round(float(np.sqrt(d[i])) * 111, 1)))
    yy = np.array([i[0] for i in idx]); xx = np.array([i[1] for i in idx])
    def hour(h):
        for a in range(4):
            try:
                with open_nc(f"{pre}{h:03d}.nc") as f:
                    return h, {v: f[v][0][yy, xx].astype(float) for v in VARS}
            except Exception as e:
                err = e; time.sleep(3)
        raise err
    res = {}
    with cf.ThreadPoolExecutor(6) as ex:
        for h, r in ex.map(hour, range(0, hours + 1)): res[h] = r
    t0 = run - dt.timedelta(hours=3)  # UTC -> Ortszeit (UTC-3)
    out = {"src": "SMN Argentina, WRF 4 km (AWS Open Data, CC BY 2.5 AR)", "run": run.strftime("%Y-%m-%dT%H:00Z"),
           "t0": t0.strftime("%Y-%m-%dT%H:00"), "made": dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).strftime("%Y-%m-%dT%H:%MZ"), "pts": []}
    H = range(0, hours + 1)
    for k, p in enumerate(pts):
        r = lambda v, f: [None if not np.isfinite(res[h][v][k]) else f(res[h][v][k]) for h in H]
        out["pts"].append({"la": p["la"], "lo": p["lo"], "d": idx[k][2],
                           "T": r("T2", lambda z: round(z)), "W": r("magViento10", lambda z: round(z * 3.6)),
                           "Dg": r("dirViento10", lambda z: round(z)), "R": r("PP", lambda z: round(max(z, 0), 1))})
    json.dump(out, open(out_file, "w"), separators=(",", ":"))
    print("ok", len(out["pts"]), "Punkte", file=sys.stderr)
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 72)
