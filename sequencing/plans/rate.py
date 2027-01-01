"""PLV for every pitch at all 12 counts, and the timing of every swing.

    python rate.py <part> <parts>     one process per part; about 6 minutes in all on 4 cores

Parts are separate processes because the tree library deadlocks in forked workers.
"""

from common import *

import abs_2026
import hitter_response as hr
import score_pitches as sp

RAW = ["game_pk", "game_date", "season", "at_bat_index", "pitch_number", "batter", "pitcher", "stand", "p_throws", "pitch_type", "balls",
       "strikes", "plate_x", "plate_z", "sz_top", "sz_bot", "release_speed", "release_extension", "release_spin_rate", "spin_axis", "vx0",
       "vy0", "vz0", "ax", "ay", "az", "release_pos_x", "release_pos_z", "hb", "ivb", "home_team", "call_code", "events", "launch_speed",
       "launch_angle", "spray_angle"]  # fmt: skip
HIS = ["pitcher", "pitcher_name", "season", *KEY, "game_date", "stand", "p_throws", "pitch_type", "group", "balls", "strikes", "plate_x",
       "plate_z", "sz_top", "sz_bot", "z_n", "plv", "miss", "y", "scored", "outcome", "swing", "fld_team"]  # fmt: skip


class Plv:
    """PLV and its parts, for pitches at any count or spot."""

    def __init__(self):
        self.models, (_, _, self.by) = sp.load_models(REPO / "models"), sp.load_constants(REPO / "constants")
        self.env = abs_2026.load(REPO / "constants" / abs_2026.FILE)

    def __call__(self, d):
        e = hr.expected(d[[c for c in RAW if c in d]].copy(), self.models, self.env, "pre")
        rv = pd.DataFrame(self.by.to_numpy()[:, sp._count(e)].T, columns=list(sp.OUTCOMES))
        p = e[[f"p_{o}" for o in sp.OUTCOMES]].set_axis(list(sp.OUTCOMES), axis=1)
        e["plv"] = -(p.to_numpy() * rv.to_numpy()).sum(1)

        def given(names):
            t = p[list(names)].sum(axis=1)
            return t, (p[list(names)] * rv[list(names)]).sum(axis=1) / t

        e["x_swing"], e["v_swing"] = given(hr.SWING)
        x, e["v_inplay"] = given(sp.BATTED)
        e["x_inplay"] = x / e.x_swing
        _, e["v_take"] = given(("ball", "called_strike"))
        return e


def timing():
    """Late, on time or early: how far in front the bat met the ball, for a pitch of that speed and spot. The outer quarters count."""
    d = pd.read_parquet(DATA / f"{SEASON}.parquet", columns=[*KEY, "stand", "swing", "intercept_y", "x_b", "z_n", "release_speed", "group"])
    q = d[d.swing.eq(1) & d.intercept_y.notna() & d.x_b.notna() & d.z_n.notna()]
    X = np.column_stack([np.ones(len(q)), q.release_speed, q.x_b, q.z_n, q.x_b**2, q.z_n**2, q.x_b * q.z_n, q.group.eq("Breaking"),
                         q.group.eq("Offspeed"), q.stand.eq("L")]).astype(float)  # fmt: skip
    y = q.intercept_y.to_numpy(float)
    off = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    lo, hi = np.quantile(off, [0.25, 0.75])
    q[KEY].assign(timing=np.where(off < lo, "late", np.where(off > hi, "early", "on"))).to_parquet(WORK / "timing.parquet", index=False)


def main():
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    d = pd.read_parquet(DATA / f"{SEASON}.parquet")
    n = d[d.scored].groupby("pitcher").size()
    d = d[d.pitcher.isin(n[n >= 500].index)].sort_values(["pitcher", *KEY]).reset_index(drop=True)
    if part == 0:
        d[HIS].to_parquet(WORK / "his.parquet", index=False)
        timing()
    plv = Plv()
    for b, k in [(b, k) for b in range(4) for k in range(3)][part::parts]:
        e = d[KEY].merge(plv(d.assign(balls=b, strikes=k))[KEY + PARTS], on=KEY, how="left")
        np.save(WORK / f"count_{b}_{k}.npy", e[PARTS].to_numpy(np.float32))
        print(f"rated at {b}-{k}", flush=True)


if __name__ == "__main__":
    main()
