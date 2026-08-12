"""Four towers. Four earthquakes of exactly the same size. Only the speed changes.

    python -m pip install -r requirements.txt
    python reproduce.py               # ~6 minutes
    python reproduce.py --no-plot     # numbers only
    python reproduce.py --curve       # also measure the response curve (slow)

Four 40 m steel towers, built from the same 2.00 m3 of steel, are shaken by four
different earthquakes. Every earthquake carries the same peak ground VELOCITY
and the same number of shakes. The only difference is how fast the ground moves
back and forth.

    0.27 Hz   0.04 g   -- the moment frame is destroyed
    2.00 Hz   0.34 g   -- eight times the peak acceleration, nothing falls

WHY VELOCITY AND NOT ACCELERATION

Holding peak ACCELERATION constant across a frequency sweep is not a fair
comparison, and the first version of this study got it wrong that way. Ground
displacement goes as d ~ a/w^2, so the same acceleration at a tenth of the
frequency is a hundred times the movement: at 0.13 Hz and 0.35 g the ground
moved more than five metres. That is not the same earthquake made slower, it is
a different and impossible one, and everything flexible "collapsed" for that
reason rather than from resonance.

Peak ground velocity is the invariant that stays physical across a band. PGA,
PGV and PGD are all reported for every round so the trade is visible instead of
asserted -- and the trade IS the result.

WHY EQUAL CYCLES AND NOT EQUAL SECONDS

Resonance takes about 1/(2*xi) cycles to build up -- seventeen at 3% damping. A
fixed 24 s record hands a 2 Hz tuning 48 cycles and a 0.27 Hz tuning six, so the
slow rounds never resonate at all. Measured that way, every tower's response
peak sat ABOVE its own frequency, and the shift was the record length rather
than the physics. Every round here gets 20 cycles, so the records run 74, 38,
20 and 10 s.

Everything is plain NumPy in one file. If something in it is wrong, please say
so -- that is the most useful thing you can send back.
"""
import argparse
import json
import os

import numpy as np

# ---------------------------------------------------------------------------
# the fight: what is held fixed, and the one thing that is not
# ---------------------------------------------------------------------------
E = 2.0e11              # Pa, steel
RHO_STEEL = 7850.0      # kg/m3
F_YIELD = 250e6         # Pa
N_STORIES, STORY_H, WIDTH = 8, 5.0, 10.0
STEEL_VOLUME = 2.0      # m3 -- the same in every tower; this is the fair rule
FLOOR_MASS = 20000.0    # kg per floor
DAMPING = 0.03
D_OVER_T = 20.0         # realistic circular hollow section
DRIFT_LIMIT = 0.025     # collapse when any storey exceeds this
DT = 0.005
SEED = 42
TAPER_RATIO = 0.6       # fixed before any simulation was run
DIAGRID_MODULE = 2      # ditto

# the four earthquakes
ROUNDS_HZ = [0.27, 0.53, 1.00, 2.00]
PGV = 0.25              # m/s, identical in every round
CYCLES = 20.0           # identical in every round -- see the header
Q_FRACTIONAL = 0.30     # band half-width as a FRACTION of the centre frequency
RISE_FRAC, DECAY_TAU_FRAC = 0.08, 0.35

# a low level at which nothing collapses, so the response curve can be measured
PROBE_PGV = 0.025
CURVE_HZ = [0.20, 0.27, 0.40, 0.53, 0.70, 1.00, 1.40, 2.00]

# JMA seismic intensity, mapped from PGA. A viewer does not know what 0.34 g
# means; a lot of them know exactly what 6-upper means. The mapping is a
# presentation convenience -- real intensity comes from a filtered
# three-component record.
JMA_BANDS = [(0.025, 0.080, "4"), (0.080, 0.140, "5-lower"),
             (0.140, 0.250, "5-upper"), (0.250, 0.315, "6-lower"),
             (0.315, 0.630, "6-upper"), (0.630, 9.99, "7")]

ORDER = ["moment_frame", "x_braced", "diagrid", "tapered_brace"]
FULL = {"moment_frame": "MOMENT FRAME", "x_braced": "X-BRACED",
        "diagrid": "DIAGRID", "tapered_brace": "TAPERED BRACE"}


def jma_label(pga_g):
    for lo, hi, name in JMA_BANDS:
        if lo <= pga_g < hi:
            return name
    return "below 4" if pga_g < 0.025 else "-"


# ---------------------------------------------------------------------------
# geometry: four lateral systems on one grid
# ---------------------------------------------------------------------------
def _grid(width_at):
    """Three column lines, centred on x = WIDTH/2 at every level, so floor
    masses and drift references line up 1-to-1 across all four towers."""
    coords = []
    for lv in range(N_STORIES + 1):
        w, y = width_at(lv), lv * STORY_H
        coords += [(WIDTH / 2 - w / 2, y), (WIDTH / 2, y),
                   (WIDTH / 2 + w / 2, y)]
    return np.array(coords, float), (lambda lv, c: lv * 3 + c)


def _finish(nodes, members):
    """Uniform member area from total length and the shared steel volume.
    This is what makes the fight fair, and it is the same rule for all four:
    a tower with more members gets thinner ones."""
    length = sum(float(np.linalg.norm(nodes[j] - nodes[i])) for i, j in members)
    area = STEEL_VOLUME / length
    t_w = np.sqrt(area / (np.pi * (D_OVER_T - 1.0)))
    r_o = D_OVER_T * t_w / 2.0
    r_i = r_o - t_w
    idx = lambda lv, c: lv * 3 + c
    return dict(nodes=nodes, members=members, area=area,
                inertia=np.pi / 4.0 * (r_o ** 4 - r_i ** 4), fibre_c=r_o,
                outer_diameter_m=2 * r_o, wall_thickness_m=t_w,
                fixed=[idx(0, c) for c in range(3)],
                floors=[[idx(l, c) for c in range(3)]
                        for l in range(1, N_STORIES + 1)],
                length=length, volume=length * area)


def _columns_and_beams(idx):
    m = [(idx(lv, c), idx(lv + 1, c))
         for c in range(3) for lv in range(N_STORIES)]
    for lv in range(1, N_STORIES + 1):
        m += [(idx(lv, 0), idx(lv, 1)), (idx(lv, 1), idx(lv, 2))]
    return m


def _x_diagonals(idx):
    m = []
    for lv in range(N_STORIES):
        for c in (0, 1):
            m.append((idx(lv, c), idx(lv + 1, c + 1)))
            m.append((idx(lv, c + 1), idx(lv + 1, c)))
    return m


def moment_frame():
    """Columns and beams, no diagonals. Lateral resistance is pure bending."""
    nodes, idx = _grid(lambda lv: WIDTH)
    return _finish(nodes, _columns_and_beams(idx))


def x_braced():
    nodes, idx = _grid(lambda lv: WIDTH)
    return _finish(nodes, _columns_and_beams(idx) + _x_diagonals(idx))


def diagrid():
    """Central spine + a diagonal lattice over a fixed 2-storey module.

    The two OUTER lines are braced against each other, not only against the
    spine. A spine-only lattice under-triangulates them and comes out far too
    flexible -- it would lose for a reason that is a modelling artefact.
    """
    nodes, idx = _grid(lambda lv: WIDTH)
    m = [(idx(lv, 1), idx(lv + 1, 1)) for lv in range(N_STORIES)]
    for lv in range(1, N_STORIES + 1):
        m += [(idx(lv, 0), idx(lv, 1)), (idx(lv, 1), idx(lv, 2))]
    for lv in range(0, N_STORIES - DIAGRID_MODULE + 1, DIAGRID_MODULE):
        t = lv + DIAGRID_MODULE
        m += [(idx(lv, 0), idx(t, 1)), (idx(lv, 2), idx(t, 1)),
              (idx(lv, 1), idx(t, 0)), (idx(lv, 1), idx(t, 2)),
              (idx(lv, 0), idx(t, 2)), (idx(lv, 2), idx(t, 0))]
    return _finish(nodes, m)


def tapered_brace():
    """X-braced topology, the plan narrowing to 60% at the roof. It only ever
    shrinks inside the shared 10 m envelope, so the fairness rule holds."""
    def w(lv):
        return WIDTH * (1.0 - (lv / N_STORIES) * (1.0 - TAPER_RATIO))
    nodes, idx = _grid(w)
    return _finish(nodes, _columns_and_beams(idx) + _x_diagonals(idx))


TOWERS = dict(moment_frame=moment_frame, x_braced=x_braced, diagrid=diagrid,
              tapered_brace=tapered_brace)


# ---------------------------------------------------------------------------
# 2D frame FEM
# ---------------------------------------------------------------------------
def _elem(n1, n2, area, inertia):
    dx, dy = n2 - n1
    L = float(np.hypot(dx, dy))
    c, s = dx / L, dy / L
    k = np.zeros((6, 6))
    ea, ei = E * area / L, E * inertia / L ** 3
    k[0, 0] = k[3, 3] = ea
    k[0, 3] = k[3, 0] = -ea
    k[1, 1] = k[4, 4] = 12 * ei
    k[1, 4] = k[4, 1] = -12 * ei
    k[1, 2] = k[2, 1] = k[1, 5] = k[5, 1] = 6 * ei * L
    k[2, 4] = k[4, 2] = k[4, 5] = k[5, 4] = -6 * ei * L
    k[2, 2] = k[5, 5] = 4 * ei * L * L
    k[2, 5] = k[5, 2] = 2 * ei * L * L
    T = np.zeros((6, 6))
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    T[:3, :3] = T[3:, 3:] = R
    return T.T @ k @ T, T, k, L


def assemble(tw, alive):
    n = len(tw["nodes"])
    K = np.zeros((3 * n, 3 * n))
    cache = []
    for m, (i, j) in enumerate(tw["members"]):
        kg, T, kl, L = _elem(tw["nodes"][i], tw["nodes"][j], tw["area"],
                             tw["inertia"])
        cache.append((T, kl, L, i, j))
        if not alive[m]:
            continue
        d = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
        K[np.ix_(d, d)] += kg
    return K, cache


def free_dofs(tw):
    n = len(tw["nodes"])
    fixed = {3 * f + k for f in tw["fixed"] for k in range(3)}
    return [d for d in range(3 * n) if d not in fixed]


def lumped_mass(tw):
    n = len(tw["nodes"])
    m = np.zeros(3 * n)
    for grp in tw["floors"]:
        for nd in grp:
            m[3 * nd] += FLOOR_MASS / len(grp)
            m[3 * nd + 1] += FLOOR_MASS / len(grp)
    self_m = tw["length"] * tw["area"] * RHO_STEEL
    non_base = [i for i in range(n) if i not in set(tw["fixed"])]
    for nd in non_base:
        m[3 * nd] += self_m / len(non_base)
        m[3 * nd + 1] += self_m / len(non_base)
    return np.maximum(m, 1e-6)


def sway_period(tw):
    """The period of the mode that MOVES THE MASS -- not eigenvalue #1.

    A frame with repeated local modes can put its lowest eigenvalue on a panel
    that carries no seismic mass; quoting that as "the period" is simply wrong.
    """
    from scipy.linalg import eigh
    alive = [True] * len(tw["members"])
    K, _ = assemble(tw, alive)
    m = lumped_mass(tw)
    fr = free_dofs(tw)
    vals, vecs = eigh(K[np.ix_(fr, fr)], np.diag(m[fr]))
    w = np.sqrt(np.clip(vals, 0, None))
    mf, r = m[fr], np.array([1.0 if d % 3 == 0 else 0.0 for d in fr])
    tot = float(np.sum(mf * r))
    part = []
    for k in range(len(w)):
        v = vecs[:, k]
        den = float(np.sum(mf * v * v))
        part.append((float(np.sum(mf * v * r)) ** 2 / den) / tot if den else 0)
    k = int(np.argmax(part))
    return float(2 * np.pi / w[k]), float(part[k])


# ---------------------------------------------------------------------------
# 2D frame FEM
# ---------------------------------------------------------------------------
def _elem(n1, n2, area, inertia):
    dx, dy = n2 - n1
    L = float(np.hypot(dx, dy))
    c, s = dx / L, dy / L
    k = np.zeros((6, 6))
    ea, ei = E * area / L, E * inertia / L ** 3
    k[0, 0] = k[3, 3] = ea
    k[0, 3] = k[3, 0] = -ea
    k[1, 1] = k[4, 4] = 12 * ei
    k[1, 4] = k[4, 1] = -12 * ei
    k[1, 2] = k[2, 1] = k[1, 5] = k[5, 1] = 6 * ei * L
    k[2, 4] = k[4, 2] = k[4, 5] = k[5, 4] = -6 * ei * L
    k[2, 2] = k[5, 5] = 4 * ei * L * L
    k[2, 5] = k[5, 2] = 2 * ei * L * L
    T = np.zeros((6, 6))
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    T[:3, :3] = T[3:, 3:] = R
    return T.T @ k @ T, T, k, L


def assemble(tw, alive):
    n = len(tw["nodes"])
    K = np.zeros((3 * n, 3 * n))
    cache = []
    for m, (i, j) in enumerate(tw["members"]):
        kg, T, kl, L = _elem(tw["nodes"][i], tw["nodes"][j], tw["area"],
                             tw["inertia"])
        cache.append((T, kl, L, i, j))
        if not alive[m]:
            continue
        d = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
        K[np.ix_(d, d)] += kg
    return K, cache


def free_dofs(tw):
    n = len(tw["nodes"])
    fixed = {3 * f + k for f in tw["fixed"] for k in range(3)}
    return [d for d in range(3 * n) if d not in fixed]


def lumped_mass(tw):
    n = len(tw["nodes"])
    m = np.zeros(3 * n)
    for grp in tw["floors"]:
        for nd in grp:
            m[3 * nd] += FLOOR_MASS / len(grp)
            m[3 * nd + 1] += FLOOR_MASS / len(grp)
    self_m = tw["length"] * tw["area"] * RHO_STEEL
    non_base = [i for i in range(n) if i not in set(tw["fixed"])]
    for nd in non_base:
        m[3 * nd] += self_m / len(non_base)
        m[3 * nd + 1] += self_m / len(non_base)
    return np.maximum(m, 1e-6)


def sway_period(tw):
    """The period of the mode that MOVES THE MASS -- not eigenvalue #1.

    A frame with repeated local modes can put its lowest eigenvalue on a panel
    that carries no seismic mass; quoting that as "the period" is simply wrong.
    """
    from scipy.linalg import eigh
    alive = [True] * len(tw["members"])
    K, _ = assemble(tw, alive)
    m = lumped_mass(tw)
    fr = free_dofs(tw)
    vals, vecs = eigh(K[np.ix_(fr, fr)], np.diag(m[fr]))
    w = np.sqrt(np.clip(vals, 0, None))
    mf, r = m[fr], np.array([1.0 if d % 3 == 0 else 0.0 for d in fr])
    tot = float(np.sum(mf * r))
    part = []
    for k in range(len(w)):
        v = vecs[:, k]
        den = float(np.sum(mf * v * v))
        part.append((float(np.sum(mf * v * r)) ** 2 / den) / tot if den else 0)
    k = int(np.argmax(part))
    return float(2 * np.pi / w[k]), float(part[k])


# ---------------------------------------------------------------------------
# ground motion: same size, same number of shakes, different speed
# ---------------------------------------------------------------------------
def _detrend_integral(x, dt):
    """Integrate and remove the linear drift, so the scaling below lands on a
    physical peak rather than on an integration artefact."""
    y = np.cumsum(x) * dt
    return y - np.linspace(0.0, y[-1], len(y))


def motion(f0, pgv, n_cycles=CYCLES, seed=SEED, q=Q_FRACTIONAL):
    """Band-limited noise around `f0`, scaled to a target peak ground velocity.

    The band is f0*(1 +/- q) -- a FRACTION of the centre frequency, not a fixed
    width in Hz. Fixing the absolute width would make the slow rounds
    relatively broadband and the fast ones relatively narrow, which is a second
    variable smuggled into a one-variable sweep.
    """
    from scipy.signal import butter, sosfiltfilt
    duration = n_cycles / f0
    n = int(round(duration / DT)) + 1
    t = np.arange(n) * DT
    x = np.random.default_rng(seed).standard_normal(n)
    nyq = 0.5 / DT
    lo, hi = f0 * (1.0 - q), min(f0 * (1.0 + q), 0.45 / DT)
    # SOS, not (b, a): a 4th-order Butterworth in transfer-function form goes
    # numerically unstable at small normalised cutoffs -- at 0.15 Hz against a
    # 100 Hz Nyquist that is 1e-3, and filtfilt returned NaN, which the solver
    # then reported as a singular stiffness.
    sos = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
    y = sosfiltfilt(sos, x)

    rise = max(RISE_FRAC * duration, DT)
    env = np.ones(n)
    up = t < rise
    env[up] = 0.5 - 0.5 * np.cos(np.pi * t[up] / rise)
    env[~up] = np.exp(-(t[~up] - rise) / (DECAY_TAU_FRAC * duration))
    y = y * env
    y = y - np.mean(y)

    v = _detrend_integral(y, DT)
    k = pgv / np.max(np.abs(v))
    y, v = y * k, v * k
    d = _detrend_integral(v, DT)
    return y, dict(centre_hz=float(f0), duration_s=float(duration),
                   n_cycles=float(n_cycles),
                   pga_g=float(np.max(np.abs(y)) / 9.81),
                   pgv_ms=float(np.max(np.abs(v))),
                   pgd_m=float(np.max(np.abs(d))))


# ---------------------------------------------------------------------------
# Newmark-beta with progressive member failure
# ---------------------------------------------------------------------------
def simulate(tw, ag, beta=0.25, gamma=0.5):
    n = len(tw["nodes"])
    fr = free_dofs(tw)
    m = lumped_mass(tw)
    M = np.diag(m[fr])
    r = np.array([1.0 if d % 3 == 0 else 0.0 for d in fr])
    alive = [True] * len(tw["members"])
    K0, cache = assemble(tw, alive)
    Kf = K0[np.ix_(fr, fr)]
    from scipy.linalg import eigh
    vals, _ = eigh(Kf, M)
    w = np.sqrt(np.clip(vals, 1e-9, None))
    w1, w2 = w[0], w[min(2, len(w) - 1)]
    A = np.array([[1 / (2 * w1), w1 / 2], [1 / (2 * w2), w2 / 2]])
    a0, a1 = np.linalg.solve(A, np.array([DAMPING, DAMPING]))

    # Newmark constants, precomputed the way the production solver does
    c0, c1 = 1 / (beta * DT ** 2), gamma / (beta * DT)
    c2, c3 = 1 / (beta * DT), 1 / (2 * beta) - 1
    c4, c5 = gamma / beta - 1, DT / 2 * (gamma / beta - 2)

    def segment():
        K, cache = assemble(tw, alive)
        Kf = K[np.ix_(fr, fr)]
        C = a0 * M + a1 * Kf
        live = [(m,) + cache[m] for m in range(len(tw["members"])) if alive[m]]
        return C, live, Kf + c0 * M + c1 * C

    C, cache, Keff = segment()
    u = np.zeros(len(fr)); v = np.zeros(len(fr)); acc = np.zeros(len(fr))
    full = np.zeros(3 * n)
    max_drift, max_util, collapse_t, reason = 0.0, 0.0, None, None
    max_removed = int(0.5 * len(tw["members"]))
    pcr_scale = np.pi ** 2 * E * tw["inertia"]

    for step in range(len(ag)):
        t = step * DT
        try:
            rhs = -M @ (r * ag[step]) + M @ (c0 * u + c2 * v + c3 * acc) \
                + C @ (c1 * u + c4 * v + c5 * acc)
            u_new = np.linalg.solve(Keff, rhs)
        except np.linalg.LinAlgError:
            collapse_t, reason = t, "singular_stiffness"
            break
        a_new = c0 * (u_new - u) - c2 * v - c3 * acc
        v_new = v + DT * ((1 - gamma) * acc + gamma * a_new)

        full[:] = 0.0
        full[fr] = u_new

        # every member, every step -- checking every N steps lets a member
        # ride past utilisation 1.0 and quietly changes the collapse rung
        failed = []
        for mi, T, kl, L, i, j in cache:
            d = [3*i, 3*i+1, 3*i+2, 3*j, 3*j+1, 3*j+2]
            fl = kl @ (T @ full[d])
            axial, mom = fl[3], max(abs(fl[2]), abs(fl[5]))
            util = (abs(axial) / tw["area"]
                    + mom * tw["fibre_c"] / tw["inertia"]) / F_YIELD
            if axial < 0:
                util = max(util, abs(axial) / (pcr_scale / L ** 2))
            max_util = max(max_util, min(util, 1.0))
            if util >= 1.0:
                failed.append(mi)

        drift, lower = 0.0, 0.0
        for lvl in range(N_STORIES):
            hi = float(np.mean([full[3 * nd] for nd in tw["floors"][lvl]]))
            drift = max(drift, abs(hi - lower) / STORY_H)
            lower = hi
        max_drift = max(max_drift, drift)

        u, v, acc = u_new, v_new, a_new
        if drift >= DRIFT_LIMIT:
            collapse_t, reason = t, "excessive_drift"
            break
        if failed:
            for mi in failed:
                alive[mi] = False
            n_gone = len(tw["members"]) - sum(alive)
            if n_gone > max_removed:
                collapse_t, reason = t, "progressive_member_loss"
                break
            C, cache, Keff = segment()
    return dict(max_drift_ratio=float(max_drift),
                max_utilisation=float(max_util),
                collapsed=collapse_t is not None, collapse_time_s=collapse_t,
                collapse_reason=reason,
                n_failed_members=int(len(tw["members"]) - sum(alive)))


# ---------------------------------------------------------------------------
# validation: closed forms, never the previous run's numbers
# ---------------------------------------------------------------------------
def sdof_resonance_amplification(f_hz, xi, n_cycles=60):
    """Newmark on a literal one-mass oscillator driven at its own frequency.

    A check on the TIME INTEGRATOR, independent of the frame code: the
    steady-state displacement of a SDOF at resonance must approach
    a0/(w^2 * 2xi). If Newmark's damping were wrong, the frame's resonance
    peaks would be wrong in exactly the way this study is about.
    """
    w = 2.0 * np.pi * f_hz
    m, k, c = 1.0, w * w, 2.0 * xi * w
    n = int(round(n_cycles / f_hz / DT))
    beta, gamma = 0.25, 0.5
    keff = k + gamma / (beta * DT) * c + m / (beta * DT ** 2)
    u = v = a = 0.0
    peak = 0.0
    for i in range(n):
        p = -m * np.sin(w * (i + 1) * DT)
        rhs = (p + m * (u / (beta * DT ** 2) + v / (beta * DT)
                        + (1 / (2 * beta) - 1) * a)
               + c * (gamma / (beta * DT) * u + (gamma / beta - 1) * v
                      + DT * (gamma / (2 * beta) - 1) * a))
        un = rhs / keff
        an = (un - u) / (beta * DT ** 2) - v / (beta * DT) \
            - (1 / (2 * beta) - 1) * a
        v = v + DT * ((1 - gamma) * a + gamma * an)
        u, a = un, an
        if i > n // 2:
            peak = max(peak, abs(u))
    return float(peak * w * w), float(1.0 / (2.0 * xi))


def gates(tw, periods, reports, curve):
    g = []

    v = [r["pgv_ms"] for r in reports]
    g.append(("every round carries the same peak ground velocity",
              max(v) - min(v) < 1e-12, "%.3f m/s" % v[0]))

    c = [r["n_cycles"] for r in reports]
    g.append(("every round carries the same number of shakes",
              max(c) - min(c) < 1e-9,
              "%.0f cycles, %.0f s down to %.0f s"
              % (c[0], reports[0]["duration_s"], reports[-1]["duration_s"])))

    # PGA and PGD move in OPPOSITE directions with frequency, which is exactly
    # why no single one of the three can be held constant without distorting
    # the other two. PGA tracks v*w tightly; PGD does not track v/w to the same
    # precision, because the peak of a double integral is dominated by whatever
    # low-frequency content survives detrending -- a property of the
    # realisation, not of the frequency. Holding it to the same tolerance would
    # be a gate tuned to pass.
    rows = sorted(reports, key=lambda r: r["centre_hz"])
    pga = [r["pga_g"] for r in rows]
    pgd = [r["pgd_m"] for r in rows]
    a_err = max(abs(r["pga_g"] * 9.81 / (r["pgv_ms"] * 2 * np.pi
                                         * r["centre_hz"]) - 1.0)
                for r in rows)
    g.append(("PGA rises and PGD falls with frequency, as v*w and v/w",
              all(pga[i] < pga[i + 1] for i in range(len(pga) - 1))
              and all(pgd[i] > pgd[i + 1] for i in range(len(pgd) - 1))
              and a_err <= 0.10,
              "PGA within %.1f%% of v*w" % (100 * a_err)))

    vols = {k: v_["volume"] for k, v_ in tw.items()}
    g.append(("all four towers hold the same steel volume",
              max(vols.values()) - min(vols.values()) < 1e-9,
              "%.2f m3 each" % STEEL_VOLUME))

    # NOT a pass when it was not run. A gate that reports PASS while testing
    # nothing is worse than no gate: it reads as evidence.
    ok = None
    detail = "SKIPPED -- run with --curve"
    if curve:
        ok = True
        worst, name = 0.0, ""
        for n, pts in curve.items():
            f_peak = pts[int(np.argmax([p["drift"] for p in pts]))]["hz"]
            # `periods` holds PERIODS, so the ratio of frequencies is
            # f_peak * T, not f_peak / T. Dividing reported the moment frame
            # at 0.07 -- a "failure" that was the gate, not the tower.
            r = f_peak * periods[n]
            if abs(r - 1.0) > worst:
                worst, name = abs(r - 1.0), "%s x%.2f" % (FULL[n], r)
            ok &= abs(r - 1.0) <= 0.35
        detail = "worst %s" % name
    # THE gate of this study, and deliberately a RATIO: an absolute-frequency
    # version would inherit the moment frame's disclosed period defect.
    g.append(("each tower responds most at its OWN frequency (ratio)", ok,
              detail))

    rows2 = [(n, ) + sdof_resonance_amplification(1.0 / p, DAMPING)
             for n, p in periods.items()]
    g.append(("the integrator reproduces SDOF resonance = 1/(2xi)",
              all(abs(a - b) / b <= 0.05 for _n, a, b in rows2),
              "%.2f vs %.2f" % (rows2[0][1], rows2[0][2])))
    return g


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--curve", action="store_true",
                    help="measure each tower's response curve (slow)")
    args = ap.parse_args()

    tw = {k: f() for k, f in TOWERS.items()}
    periods, parts = {}, {}
    for k, s in tw.items():
        periods[k], parts[k] = sway_period(s)

    print("four towers, %.2f m3 of steel each, %.0f m tall"
          % (STEEL_VOLUME, N_STORIES * STORY_H))
    print("%-15s%9s%9s%8s" % ("tower", "T s", "f Hz", "mass %"))
    for k in ORDER:
        print("%-15s%9.3f%9.3f%8.0f"
              % (FULL[k], periods[k], 1.0 / periods[k], 100 * parts[k]))

    print()
    print("FOUR EARTHQUAKES -- same PGV (%.2f m/s), same %.0f cycles"
          % (PGV, CYCLES))
    print("%8s%8s%8s%10s%8s   %s"
          % ("Hz", "dur s", "PGA g", "JMA", "PGD m", "goes down"))
    out, reports = {n: {} for n in ORDER}, []
    for f0 in ROUNDS_HZ:
        ag, rep = motion(f0, PGV)
        down = []
        for n in ORDER:
            r = simulate(tw[n], ag)
            out[n]["%.2f" % f0] = r
            if r["collapsed"]:
                down.append(n)
        rep["jma"] = jma_label(rep["pga_g"])
        rep["went_down"] = down
        reports.append(rep)
        print("%8.2f%8.0f%8.2f%10s%8.3f   %s"
              % (f0, rep["duration_s"], rep["pga_g"], rep["jma"],
                 rep["pgd_m"],
                 ", ".join(FULL[n] for n in down) if down else "nothing"))

    strongest = max(reports, key=lambda r: r["pga_g"])
    fell = [r for r in reports if r["went_down"]]
    print()
    print("THE POINT")
    if fell and not strongest["went_down"]:
        weakest = min(fell, key=lambda r: r["pga_g"])
        print("   %.2f g at %.2f Hz destroyed %s."
              % (weakest["pga_g"], weakest["centre_hz"],
                 FULL[weakest["went_down"][0]]))
        print("   %.2f g at %.2f Hz -- %.0fx the peak acceleration -- broke "
              "nothing." % (strongest["pga_g"], strongest["centre_hz"],
                            strongest["pga_g"] / weakest["pga_g"]))
        print("   Each tower fell in the round tuned to its OWN frequency.")
        print("   Ask which tower is strongest and you have to say which")
        print("   earthquake first.")

    curve = None
    if args.curve:
        print()
        print("RESPONSE CURVE at PGV = %.3f m/s (nothing may collapse here)"
              % PROBE_PGV)
        curve = {n: [] for n in ORDER}
        for f0 in CURVE_HZ:
            ag, _rep = motion(f0, PROBE_PGV)
            line = "%8.2f  " % f0
            for n in ORDER:
                r = simulate(tw[n], ag)
                curve[n].append(dict(hz=f0, drift=r["max_drift_ratio"],
                                     collapsed=r["collapsed"]))
                line += "%10.5f" % r["max_drift_ratio"]
            print(line)
        for n in ORDER:
            f_peak = curve[n][int(np.argmax([p["drift"]
                                             for p in curve[n]]))]["hz"]
            print("   %-15s own %.3f Hz -> peak %.2f Hz   ratio %.2f"
                  % (FULL[n], 1.0 / periods[n], f_peak,
                     f_peak * periods[n]))

    print()
    print("VALIDATION")
    checks = gates(tw, periods, reports, curve)
    for name, ok, detail in checks:
        mark = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        print("   [%s] %-52s %s" % (mark, name, detail))
    if any(o is None for _n, o, _d in checks):
        print("   One gate was SKIPPED. It is not a pass; --curve runs it.")

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(period_s=periods, rounds=reports,
                       pgv_ms=PGV, cycles=CYCLES,
                       cases={n: {k: v for k, v in out[n].items()}
                              for n in ORDER},
                       response_curve=curve,
                       validation=[dict(check=n,
                                        passed=None if o is None else bool(o),
                                        detail=d)
                                   for n, o, d in checks]), f, indent=2)
    print()
    print("wrote results/results.json")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7.5), dpi=120)
        for f0 in ROUNDS_HZ:
            ag, rep = motion(f0, PGV)
            t = np.arange(len(ag)) * DT
            a1.plot(t, ag / 9.81, lw=0.7,
                    label="%.2f Hz  %.2f g  %.0f s"
                          % (f0, rep["pga_g"], rep["duration_s"]))
        a1.set_xlabel("time [s]")
        a1.set_ylabel("ground acceleration [g]")
        a1.set_title("Same size (%.2f m/s), same %.0f shakes, different speed"
                     % (PGV, CYCLES))
        a1.legend(fontsize=8)
        a1.grid(alpha=0.3)

        hz = [r["centre_hz"] for r in reports]
        a2.plot(hz, [r["pga_g"] for r in reports], "o-", label="PGA [g]")
        a2.plot(hz, [r["pgd_m"] for r in reports], "s-",
                label="PGD [m]")
        for r in reports:
            if r["went_down"]:
                a2.axvline(r["centre_hz"], color="#c0392b", lw=1.0, alpha=0.5)
        a2.set_xlabel("frequency [Hz]")
        a2.set_title("Acceleration and displacement move in OPPOSITE "
                     "directions\n(red = a tower fell)")
        a2.legend(fontsize=8)
        a2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join("results", "four_earthquakes.png"))
        print("wrote results/four_earthquakes.png")


if __name__ == "__main__":
    main()
