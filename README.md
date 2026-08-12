# The Strongest Earthquake Broke Nothing

Four steel towers. Four earthquakes of **exactly the same size**. The only
difference between them is how fast the ground moves back and forth.

```
0.27 Hz   0.04 g   JMA 4         →  the moment frame is destroyed
2.00 Hz   0.34 g   JMA 6-upper   →  eight times the peak acceleration, nothing falls
```

```
python -m pip install -r requirements.txt
python reproduce.py              # ~2 minutes
python reproduce.py --curve      # + each tower's response curve (~6 minutes)
python reproduce.py --no-plot    # numbers only
```

## What "the same earthquake" has to mean

This is the part that decides the result, and the first version of this study
got it wrong.

**Holding peak ACCELERATION constant across a frequency sweep is not fair.**
Ground displacement goes as `d ~ a/ω²`, so the same acceleration at a tenth of
the frequency is a hundred times the movement. At 0.13 Hz and 0.35 g the ground
in that first version moved **more than five metres**. That is not the same
earthquake made slower; it is a different and impossible one, and everything
flexible "collapsed" for that reason rather than from resonance.

Peak ground **velocity** is the invariant that stays physical across a band. It
is held at 0.25 m/s in every round here, and PGA, PGV and PGD are all reported
so the trade is visible instead of asserted.

**Holding SECONDS constant is not fair either.** Resonance takes about `1/(2ξ)`
cycles to build up — seventeen at 3% damping. A fixed 24 s record hands a 2 Hz
tuning 48 cycles and a 0.27 Hz tuning six, so the slow rounds never resonate at
all. Measured that way, every tower's response peak sat *above* its own
frequency, and the shift was the record length, not the physics.

Every round here gets **20 cycles**, so the records run 74, 38, 20 and 10 s.

## What is held fixed

| | |
|---|---|
| steel | **2.00 m³ per tower, exactly** — a tower with more members gets thinner ones |
| geometry | 8 × 5 m, 10 m wide, three column lines, identical grid |
| mass | 20 t per floor + self weight |
| damping | 3% Rayleigh, two-point calibrated |
| sections | thin-walled circular tube, D/t = 20 |
| earthquake | **0.25 m/s peak ground velocity and 20 cycles, every round** |
| bandwidth | `f₀ × (1 ± 0.30)` — a *fraction* of the centre frequency, so no round is relatively broader than another |

## The result

| round | ground | PGA | JMA | PGD | what fell |
|---|---|---|---|---|---|
| 1 | 0.27 Hz | **0.04 g** | **4** | 0.19 m | **MOMENT FRAME** |
| 2 | 0.53 Hz | 0.09 g | 5-lower | 0.16 m | DIAGRID |
| 3 | 1.00 Hz | 0.16 g | 5-upper | 0.09 m | DIAGRID |
| 4 | 2.00 Hz | **0.34 g** | **6-upper** | 0.02 m | **nothing** |

**An earthquake you would barely notice destroyed a 40 m tower. One with eight
times the peak acceleration left all four standing.**

Each tower falls **first** in the round tuned to its own sway rate — the moment
frame at 0.27 Hz against its own 0.266 Hz, the diagrid at 0.53 Hz against its
own 0.527 Hz.

### The second axis: how many speeds are dangerous

The diagrid falls **twice** — at 0.53 Hz and again at 1.00 Hz, which is 1.9× its
own rate. The moment frame falls in one round only. So the useful question is
not just *which* speed is dangerous to a structure but *how many*:

| tower | own rate | rounds that took it down | worst utilisation elsewhere |
|---|---|---|---|
| MOMENT FRAME | 0.266 Hz | 1 (0.27 Hz) | 0.993 at 1.00 Hz — a hair from failing |
| DIAGRID | 0.527 Hz | **2** (0.53 and 1.00 Hz) | 0.829 at 0.27 Hz |
| X-BRACED | 1.006 Hz | none | **1.000 at 1.00 Hz — five members lost** |
| TAPERED BRACE | 0.993 Hz | none | **1.000 at 1.00 Hz — five members lost** |

**Surviving is not the same as undamaged.** Both braced towers reach utilisation 1.0 at
1.00 Hz and shed five members each; they avoid the collapse criterion, nothing
more. Round 3 damages all four.

## Which tower is strongest?

That question has no answer until you name the earthquake. At 0.27 Hz the
moment frame is the worst of the four; at 2.00 Hz — the hardest shaking here —
it is standing along with everyone else. Change the frequency and the ranking
changes with it.

This is a fair objection to any study like this one: *you can choose conditions
that give the answer you want.* Correct. So this file prints the map instead of
a winner.

## Validation

| check | how |
|---|---|
| same size | peak ground velocity identical across rounds to 1e-12 |
| same shakes | cycle count identical; the seconds are what differ |
| the trade is real | PGA must rise and PGD must fall with frequency, and PGA must track `v·ω` to within 10% |
| same towers | steel volume identical across all four |
| **resonance** | each tower's measured response must peak at its **own** frequency — checked as a **ratio**, `f_peak · T ≈ 1` |
| the integrator | a literal one-mass oscillator driven at resonance must settle at `1/(2ξ) = 16.67` |

The resonance gate is a ratio on purpose — see the limitation below. It is also
**skipped, not passed**, unless you run `--curve`: a gate that reports PASS
while testing nothing is worse than no gate, because it reads as evidence.

```
MOMENT FRAME    own 0.266 Hz -> peak 0.27 Hz   ratio 1.02
X-BRACED        own 1.006 Hz -> peak 1.00 Hz   ratio 0.99
DIAGRID         own 0.527 Hz -> peak 0.70 Hz   ratio 1.33
TAPERED BRACE   own 0.993 Hz -> peak 1.00 Hz   ratio 1.01
```

PGD is deliberately held to a looser tolerance than PGA. A narrowband process
differentiates cleanly, so PGA tracks `v·ω` to a few percent; the peak of a
*double* integral is dominated by whatever low-frequency content survives
detrending, which is a property of the realisation rather than of the frequency.
Holding both to the same tolerance would be a gate tuned to pass.

**The reported period is the sway mode, not eigenvalue #1.** A braced frame has
repeated local panel modes that can sit below the sway mode while carrying
almost no mass; quoting one of those as "the building's period" is a real and
easy mistake. The mode is chosen by modal mass participation, and the
participation is printed so you can see it was chosen on evidence.

## Limitations

- **The bare moment frame's period is 3.76 s, which is 2.72× the ASCE 7
  estimate for a 40 m building.** It really is that flexible in this model —
  three columns per floor, no slabs, no cladding, no gravity frame — but that
  is outside what this study is willing to call plausible. **Every claim here is
  therefore written as a ratio** (`f_peak/f_tower`, "eight times weaker"), which
  survives that defect; no claim depends on 0.27 Hz being the right absolute
  number for a real moment frame.
- **PGV-constant is one choice among several.** Equal PGA, equal Arias intensity
  or equal spectral intensity would each reorder something. That the definition
  of "the same earthquake" changes the answer is itself part of the answer.
- One band-limited synthetic record per round, one seed. Real practice uses a
  suite, and the thresholds would come out as distributions.
- 2D frames. Linear-elastic members removed at first yield or Euler buckling —
  no plastic hinging, no strain hardening, no P-Δ.
- Collapse is a criterion (2.5% storey drift, or loss of half the members), not
  a simulation of collapse itself.
- Higher modes contribute to storey drift and are not separated out here. The
  diagrid's second collapse at 1.9× its sway rate is where that shows.
- JMA seismic intensity is mapped from PGA through a band table; real 震度 comes
  from a filtered three-component record.

## Files

```
reproduce.py        everything, one file, no classes
requirements.txt
results/            written on run: results.json, four_earthquakes.png
```

If something in here is wrong, please open an issue — that is the most useful
thing you can send back.
