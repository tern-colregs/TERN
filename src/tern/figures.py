"""
Stage figures (tern figures): what the figures of the paper and the six cases of its appendix are drawn from. The drawing
scripts themselves are not part of this repository; docs/provenance.md lists the files each figure reads.

Steps
    data         figdata.json: dataset counts, checks on the crews, the tables of TERN, traffic density, side of the crews'
                 turns, settings of the run
    candidates   rank the scenes of the test that can be shown                     -> showcase/candidates_<kind>.csv
    cases        replay the six scenes of the appendix                            -> showcase/package/data/<case>/
"""
import base64
import io
import json

import numpy as np
from PIL import Image
from pyproj import Transformer

from tern import config
from tern.config import BAND, FIT_END, LABEL, LEVEL, NM, OUT
from tern.stages import cases as CS
from tern.util import clean, log, read, read_json

def density():
    """Traffic density as a picture (white to dark blue, log scale) with its extent in km and the corners in degrees."""
    P, cell = read("density"), 250.0
    x0, y0 = P["ix"].min(), P["iy"].min()
    G = np.zeros((P["iy"].max() - y0 + 1, P["ix"].max() - x0 + 1))
    G[P["iy"] - y0, P["ix"] - x0] = P["n"]
    v = np.clip(np.log10(np.maximum(G, 1)) / np.log10(np.quantile(G[G > 0], 0.995)), 0, 1)[::-1]            # north up
    lo, hi = np.array([255, 255, 255.0]), np.array([0, 60, 110.0])
    img = Image.fromarray((lo + (hi - lo) * v[..., None] ** 0.8).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    to_deg = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True).transform
    sw, ne = to_deg(x0 * cell, y0 * cell), to_deg((P["ix"].max() + 1) * cell, (P["iy"].max() + 1) * cell)
    return dict(png="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), x0=x0 * cell, y0=y0 * cell,
                w=G.shape[1] * cell, h=G.shape[0] * cell, sw=sw, ne=ne, points=int(P["n"].sum()))


def side_bins():
    """Share of starboard turns of the crews by the difference of the turns needed, split by which side is compliant."""
    T = read("turns")
    T = T[T["opens"]]
    d = np.clip(T[f"P{LEVEL}"].fillna(90) - T[f"S{LEVEL}"].fillna(90), -30, 30)
    ok = T["okS"].fillna(False).astype(int) - T["okP"].fillna(False).astype(int)
    b = np.clip(np.round(d / 10) * 10, -30, 30)
    g = T.assign(b=b, ok=ok).groupby(["ok", "b"])["stbd"].agg(["size", "mean"]).reset_index()
    return [dict(ok=int(r["ok"]), diff=float(r["b"]), n=int(r["size"]), stbd=float(r["mean"])) for _, r in g.iterrows()]


def figdata(workers):
    E = read("episodes")
    data = dict(collect=read_json("collect"), analysis=read_json("analysis"), tables=read_json("tables"), components=read_json("components"),
                density=density(), side_bins=side_bins(), labels=LABEL,
                config=dict(band=BAND, level=LEVEL, fit_end=FIT_END, main=config.MAIN, kinds=config.KINDS, baselines=config.BASELINES,
                            versions=config.VERSIONS, t_head=config.T_HEAD, k_rate=config.K_RATE, t_speed=config.T_SPEED, delay=config.DELAY,
                            nm=NM, n_draws=config.N_DRAWS, shrink=config.SHRINK, days=config.days(), episodes_all=len(E)))
    (OUT / "figdata.json").write_text(json.dumps(clean(data), separators=(",", ":")), encoding="utf-8")
    log.info(f"   saved figdata.json: {(OUT / 'figdata.json').stat().st_size / 1e6:.1f} MB")


STEPS = [("data", figdata, ["figdata.json"], "what the figures read beside the result files"),
         *CS.STEPS]
