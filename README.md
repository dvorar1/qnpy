# qnpy – Q-vector flow analysis of AnalysisTree files in Python

`qnpy` reads [AnalysisTree](https://github.com/HeavyIonAnalysis/AnalysisTree) files and measures
anisotropic flow with the Q-vector (scalar product and event plane) method. It covers the main part of
[QnAnalysis](https://github.com/HeavyIonAnalysis/QnAnalysis) / [QnTools](https://github.com/HeavyIonAnalysis/QnTools)
(Q-vector filling, recentering, twist and rescaling, correlations with bootstrap errors) and the
subsequent analysis (resolution, v1, v2). It needs neither ROOT nor the AnalysisTree / QnTools libraries:
the files are read with [uproot](https://github.com/scikit-hep/uproot5).

```
config:     AnalysisTree files ─▶ per-event Q-vectors ─▶ correlations.parquet   (DataFrame of correlations)
analysis:   correlations.parquet ─▶ results.parquet / results.csv              (DataFrame of R, v1, v2, ...)
```

Main features:

- **Expressions everywhere.** Cuts, angles, weights and binning variables are Python expressions such as
  `0 < r < 20 and SimParticles/mother_id == -1` or `atan2(y - 3, x - 40)`.
- **Cuts across branches.** A Q-vector built from hits can be cut on the matched simulated particle
  (`SimParticles/pid` for `FsdHits`, through the matching branch `FsdHits2SimParticles`).
- **Corrections at analysis time.** Q-vectors are stored per event and uncorrected. Recentering, twist and
  rescaling, correction binning and the event binning of the results can be changed without reading the
  input again. One pass over the data replaces the three passes of QnAnalysis.
- **DataFrames.** Correlations and results are pandas DataFrames (parquet + csv), easy to plot and inspect.
- **SP and EP, any harmonic, any number of Q-vectors.** v1, v2 from mixed harmonics, 3- and 4-subevent
  resolution.
- **Validated** against QnAnalysis (identical correlations to float32 precision, see
  [Validation](#validation)) and on a toy Monte Carlo with known flow.

## Installation

```bash
git clone <this repository> qnpy
pip install -e qnpy          # numpy, awkward, uproot, pandas, pyarrow, pyyaml, matplotlib
```

Python ≥ 3.9. Without installing, `export PYTHONPATH=/path/to/qnpy:$PYTHONPATH` and `python -m qnpy` work too.
On a cluster with CVMFS an LCG view provides all dependencies, e.g.

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/setup.sh
```

## Quick start

A toy Monte Carlo with the structure of a CBM AnalysisTree file (`SimEventHeader`, `SimParticles`,
`FsdHits`, `FsdHits2SimParticles`) and known v1 and v2 is built in:

```bash
qnpy run examples/qn_toy.yaml                                          # Q-vectors + correlations
qnpy analyze examples/analysis.yaml -i out/toy -o out/toy/v1           # R, v1, ratios
python examples/plot_v1.py out/toy
```

With real data:

```bash
qnpy inspect /path/to/file.analysistree.root     # branches, fields and their types
qnpy check examples/qn_fsd_mc.yaml               # check the config against the input, read nothing
qnpy run examples/qn_fsd_mc.yaml -n 10000        # first 10000 events
```

## Command line

| command | what it does |
|---|---|
| `qnpy run CONFIG [-o OUT] [-n N] [--files F ...]` | read the input, store Q-vectors, compute correlations |
| `qnpy fill CONFIG [-o OUT] [-n N] [--files F ...]` | only read the input and store Q-vectors |
| `qnpy correlate CONFIG [-o OUT] [--data DIR ...]` | correlations from stored Q-vectors (several directories are merged) |
| `qnpy analyze ANALYSIS [-i CORR] [-o OUT]` | results from the correlations |
| `qnpy check CONFIG` | parse the config against the input file |
| `qnpy inspect FILE [--tree NAME]` | list branches and fields of an AnalysisTree file |

Batch processing: every job stores the Q-vectors of its files, the correlations are computed from all of them:

```bash
qnpy fill config.yaml --files files_017.list -o out/job017      # one batch job
qnpy correlate config.yaml --data out/job* -o out/all           # after all jobs
```

## 1. Q-vector config

Complete example: [examples/qn_fsd_mc.yaml](examples/qn_fsd_mc.yaml).

```yaml
input: /path/to/AT/*.analysistree.root      # glob, list of files, *.list file -- or "toy"
tree: rTree
output: out/fsd_mc

event:                                      # event variables, stored for every event
  b: SimEventHeader/b
  psi_rp: SimEventHeader/psi_RP
event-cut: SimEventHeader/b < 16

corrections: [recentering, twist-and-rescale]
correction-bins: {b: [0, 2, 4, 6, 8, 10, 12, 16]}

qvectors:
  u_pion:                                   # observed particles, differential in pT x rapidity
    branch: SimParticles
    cut: abs(pid) == 211 and mother_id == -1
    corrections: []
    harmonics: [1, 2]
    axes:
      pT: [0, 0.2, 0.4, 0.8, 1.6]
      rapidity: {lo: 0.4, hi: 3.0, nb: 13}
  fsd_in:                                   # FSD hits of primary particles
    branch: FsdHits
    weight: signal
    cut: r < 20 and SimParticles/mother_id == -1
  psi_rp:
    psi: SimEventHeader/psi_RP              # (cos psi, sin psi)

correlations:
  bins: {b: [2, 3, 4, 5, 6, 7, 8, 9]}
  samples: 50
```

| top-level key | meaning |
|---|---|
| `input`, `tree` | input files and tree name; `input: toy` uses the toy MC (`events:`, `seed:`) |
| `events` | maximum number of events |
| `output` | output directory (`qvectors/`, `correlations.parquet`) |
| `event` | `{name: expression}` event variables, used for binning and corrections |
| `event-cut` | expression, events failing it are not stored |
| `corrections`, `correction-bins` | default correction steps and their event classes |
| `qvectors` | `{name: definition}`, see below |
| `correlations` | see [section 2](#2-correlations) |
| `field-ids` | manual field positions if the AnalysisTree `Configuration` cannot be read: `{Branch/field: [int, 3]}` |
| `step-size` | size of the read blocks (default `200 MB`; smaller values need less memory) |

Q-vector keys:

| key | meaning |
|---|---|
| `branch` | channel branch (particles, tracks, hits, modules) |
| `phi` | angle, default `phi` |
| `weight` | weight of a channel, default 1 |
| `cut` | expression or list of expressions (all must pass) |
| `axes` | differential axes: `{name: edges}`, `{name: {lo, hi, nb}}`, `{name: {var: expression, edges: [...]}}` |
| `corrections` | overrides the global list |
| `harmonics` | harmonics to store, default `[1]` (twist and rescale add the doubled harmonics automatically) |
| `psi` | instead of `branch`: Q-vector of an event angle, `(cos n psi, sin n psi)` |

Q_n = Σ w (cos nφ, sin nφ) is stored per event and per bin; at analysis time it is divided by Σw.
Repeated blocks can be written with YAML anchors (`_common: &common {...}` and `<<: *common`).

### Expressions

A variable is `Branch/field` or just `field` (a field of the Q-vector's branch). Everything else is Python,
evaluated element-wise on all channels:

```yaml
cut: 0 < r < 20 and SimParticles/mother_id == -1
cut: abs(SimParticles/pid) in [211, 2212] and not SimParticles/pT > 1
cut: (x < 40 or x > 50) and signal > 0.1
cut: ["sqrt(x**2 + y**2) > 5", "signal > 0.1"]          # a list means "and"
phi: atan2(y - 0, x - 40)                                # angle around a custom centre
weight: signal * (r < 50)
event: {mult: num(FsdHits/x)}                            # number of hits in the event
```

`and`, `or`, `not`, `in [...]` and chained comparisons work element-wise. Functions:
`sqrt abs exp log log10 sin cos tan atan2 hypot sinh cosh tanh atanh where isnan floor min max pi`,
and for event variables `num sum mean` (aggregates over the channels of an event).

Fields besides those stored in the file (built-in members and user fields from the `Configuration`):

| branch type | derived fields |
|---|---|
| Particle | `pT`, `phi`, `p`, `eta`, `rapidity`, `energy` |
| Track | `pT`, `phi`, `p`, `eta` |
| Hit | `phi` = atan2(y, x), `r` = hypot(x, y) |
| EventHeader | `vtx_x`, `vtx_y`, `vtx_z` |

**Variables of another branch.** For a Q-vector of `FsdHits`, `SimParticles/...` is the value of the
particle matched to the hit (matching branch `FsdHits2SimParticles`, or `SimParticles2FsdHits` in the
inverse direction). A channel without a match never passes a cut on the other branch, not even `!=`.
Event variables (`SimEventHeader/b`) are available for every channel.

**Corrections** are computed from all stored events, separately in every correction class and every
differential bin: recentering subtracts the mean, twist and rescaling use the double-harmonic method of
QnTools (Selyuzhenkov & Voloshin, PRC 77 (2008) 034904).

## 2. Correlations

`qnpy run` / `qnpy correlate` write `correlations.parquet`, one row per bin:

| q1 | q2 | comp | step | b | b_lo | b_hi | pT | pT_lo | pT_hi | … | value | error | sumw | samples | sumw_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| u_pion | fsd_in | xx | default | 2.5 | 2 | 3 | 0.1 | 0 | 0.2 | … | 0.0039 | 0.0010 | 15613 | [50 values] | [50] |

```python
import qnpy
corr = qnpy.read_correlations("out/fsd_mc")            # pandas DataFrame
corr.query("q1 == 'fsd_in' and q2 == 'psi_rp' and comp == 'xx'")[["b", "value", "error"]]
```

| key in `correlations:` | meaning |
|---|---|
| `bins` | event classes of the results (event variables) |
| `samples`, `seed` | number of Poisson bootstrap samples (default 50) |
| `pairs` | which pairs: `[[u_*, [R_psi, "Q_*_MC"]], ["Q_*", "Q_*"]]` (names, globs, lists); default all pairs |
| `methods` | `[sp]` (default) and/or `ep` |
| `comps` | explicit components of the pairs instead of `methods` |
| `combos` | any number of Q-vectors with explicit components, e.g. `{q: [u, a, b], comps: [x2x1x1, x2y1y1]}` |
| `steps` | correction steps, e.g. `[plain, default]` (`default` = last step of each Q-vector) |
| `weights` | event weights, see below |
| `observables` | Q-vectors weighted by their multiplicity, default = those with differential axes |

**Components** are one token per Q-vector: a letter and the harmonic (default 1).
`x`, `y` = Q/Σw (scalar product, SP); `c`, `s` = Q/|Q| (event plane, EP). `xx` = x1x1;
`x2x1x1` = ⟨u_x(2) Q_x(1) Q_x(1)⟩. Method `sp` gives `xx yy xy yx`; `ep` gives `cc ss cs sc`, or
`xc ys xs yc` when the first Q-vector is an observable (u keeps Q/Σw).

**Errors.** Every event gets a weight k ~ Poisson(1) in every bootstrap sample, the same weights for
all correlations. Results combined from several correlations (ratios, products) are computed sample by
sample, so their errors include the correlations between them.

**Event weights** (`weights:`):

| value | ⟨u Q⟩ | reference correlations ⟨Q_A Q_B⟩ |
|---|---|---|
| `multiplicity` (default) | Σw of u in the bin (number of particles) | 1 per event |
| `ones` | 1 per event | 1 per event |
| `sumw` | Σw_u · Σw_Q | Σw_A · Σw_B |

`sumw` reproduces QnAnalysis when the task arguments have `weight: sumw`: in QnTools the event weight of a
correlation is the product of the weight functions of all its arguments, and `weights-type: reference`
does not switch it off (it only sets a flag used when merging statistics). To get the `multiplicity`
scheme in QnAnalysis, keep `weight: sumw` only for the observable and use `weight: ones` for all
reference Q-vectors. The choice matters at the per-cent level: in a CBM FSD simulation the `sumw`
scheme changed the ratio v1{subevent}/v1{RP} by up to 4 % in peripheral collisions, while the ratio of
estimated and true resolution was unaffected.

## 3. Analysis

Complete examples: [analysis.yaml](examples/analysis.yaml), [analysis_subevents.yaml](examples/analysis_subevents.yaml),
[analysis_v2.yaml](examples/analysis_v2.yaml).

```yaml
correlations: out/fsd_mc
output: out/fsd_mc/v1                  # -> v1.parquet + v1.csv
method: sp                             # sp (default) or ep
comps: [x, y, xy]                      # xy = (x + y) / 2
keep: [b]                              # axes of the results, the others are integrated
select: {pT: [0, 1.6], rapidity: [1.4, 2.4]}

results:
  R_in_4sub: res_4sub(fsd_in, t_proton, fsd_mid, fsd_out)
  R_out_4sub: res_4sub(fsd_out, t_proton, fsd_in, fsd_mid)
  v1_true:   v1(u_pion, psi_rp)
  v1_4sub:   v1(u_pion, fsd_in, R_in_4sub)
  ratio:     v1_4sub / v1_true
  v2_4sub:   v2(u_pion, fsd_in, fsd_out, R_in_4sub, R_out_4sub)
  v1_y:      {expr: "v1(u_pion, psi_rp)", keep: [rapidity], select: {pT: [0, 1.6]}, method: ep}
```

Results are expressions of the functions below, earlier results, `+ - * / **`, `sqrt()` and `abs()`.
`keep`, `select`, `method` and `step` can be set globally or per result.

| function | definition (first-harmonic planes, per component c = x or y) |
|---|---|
| `corr(a, b, ...)` | ⟨Q_a Q_b ...⟩; `comp="x2x1x1"` for explicit components |
| `res_mc(a, psi)` | R_a = 2⟨Q_a Q_ψ⟩ |
| `res_3sub(a, b, c)` | R_a = √(2⟨Q_a Q_b⟩⟨Q_a Q_c⟩/⟨Q_b Q_c⟩) – magnitude only |
| `res_4sub(a, t, b, c)` | R_a = 2⟨Q_a Q_t⟩ / R_t{3sub(t, b, c)} |
| `v1(u, a, R)` | 2⟨u Q_a⟩ / R; without R, `a` is the reaction plane |
| `v2(u, a, b, Ra, Rb)` | v2 from two first-harmonic planes (mixed harmonics):<br>x: [4⟨x₂X_aX_b⟩/(R_a^x R_b^x) − 4⟨x₂Y_aY_b⟩/(R_a^y R_b^y)] / 2<br>y: [4⟨y₂X_aY_b⟩/(R_a^x R_b^y) + 4⟨y₂Y_aX_b⟩/(R_a^y R_b^x)] / 2 |
| `v2_part(u, a, b, Ra, Rb, "xyy")` | one of the four terms `xxx`, `xyy`, `yxy`, `yyx` |
| `v2_rp(u, psi)` | 2⟨u₂ Q₂,ψ⟩ |

With `method: ep` the reference planes are Q/|Q|. The formulas are the same; for the event plane the
3-subevent formula is the usual approximation (no χ correction).

The output is a long DataFrame `result, comp, <axis>, <axis>_lo, <axis>_hi, ..., value, error`
(the parquet file also has the bootstrap `samples`):

```python
import pandas as pd, qnpy
v1 = pd.read_csv("out/fsd_mc/v1.csv")
v1[v1.comp == "x"].pivot_table(index="b", columns="result", values="value")
qnpy.plot(v1.query("result == 'ratio' and comp == 'xy'"), x="b")
```

### Python API

```python
import qnpy
flow = qnpy.Flow("out/fsd_mc")                       # correlations as Stat objects
df = flow.evaluate({"v1": "v1(u_pion, psi_rp)"}, comps=["x"], keep=["pT"], select={"rapidity": (1.4, 2.4)})

c = flow.corr("u_pion", "psi_rp", comp="xx")         # Stat: b x pT x rapidity
c.select(pT=(0, 1.6)).project("rapidity")            # selection and integration (raw correlations only)
c.rebin("pT", [0, 0.4, 1.0, 2.0])
c.value, c.error, c.samples                          # numpy arrays

qnpy.to_stat(df, "v1", "x")                          # a result back as a Stat (with bootstrap samples)
```

A `Stat` holds the value from all events and the values of every bootstrap sample. Arithmetic is done
sample by sample; axes are matched by name, so v1(b, pT) / R(b) broadcasts over pT.
`select`, `project` and `rebin` work on raw correlations (they need the sums Σw, Σw·x): integrate the
correlations first, then divide. This is why `keep` and `select` are given to `v1(...)` and not applied to v1 afterwards.

## Validation

- **Toy Monte Carlo** (`input: toy`): v1 and v2 of pions are reconstructed for SP and EP, e.g.
  v1{4sub}/v1{true} = 1.009 ± 0.010 (SP), 1.004 ± 0.012 (EP) and v2{FSD in, out}/v2{RP} = 1.02 ± 0.02 (SP),
  0.99 ± 0.02 (EP); hit-to-particle matching is checked hit by hit.
- **QnAnalysis.** A QnAnalysis setup ([qn_from_qnanalysis.yaml](examples/qn_from_qnanalysis.yaml),
  CBM FSD simulation, 10k events) was run with QnAnalysis (3× QnAnalysisCorrect + QnAnalysisCorrelate) and with
  qnpy (`weights: sumw`). All 383 000 common bins (SP and EP, PLAIN and RESCALED, integrated and
  differential in η × y × pT) agree to float32 precision (relative difference ~10⁻⁶), with identical sums
  of weights. The only exceptions are 0.03 % of the RESCALED bins with 2–23 entries, where the twist
  correction divides by almost zero in both programs. qnpy took 255 s, QnAnalysis 1293 s on one core.

To compare with your own QnAnalysis output use [tools/dump_qnanalysis.C](tools/dump_qnanalysis.C) and
[tools/compare_qnanalysis.py](tools/compare_qnanalysis.py).

## Translating a QnAnalysis config

| QnAnalysis | qnpy |
|---|---|
| `type: track`, `phi:`, `weight:`, `norm: m` | `branch:`, `phi:`, `weight:` (always normalized by Σw) |
| `type: psi` | `psi: expression` |
| `cuts: {Branch/var: {equals: 2212}}` | `cut: var == 2212` |
| `cuts: {Branch/var: {range: [a, b]}}` | `cut: a <= var <= b` (QnAnalysis includes both limits) |
| `axes:` of a Q-vector | `axes:` |
| `corrections: [recentering, twist-and-rescale]` | the same |
| event axes of the correction | `correction-bins` (events outside are dropped by QnAnalysis: add an `event-cut`) |
| `_tasks` with queries and tags | `correlations: pairs / combos` |
| components `x1,y1` / `cos1,sin1` | `methods: [sp, ep]` |
| `weight: sumw` in the task arguments | `weights: sumw` (see [event weights](#2-correlations)) |
| `--n-samples 50` | `samples: 50` |

A complete translated config is [examples/qn_from_qnanalysis.yaml](examples/qn_from_qnanalysis.yaml).

## Limitations

- Module branches (e.g. PSD) are read, but the module angle from the `DataHeader` is not used;
  give the angle as an expression.
- No QA histograms; Q-vectors and correlations are DataFrames that can be histogrammed directly.
- Gain equalization, alignment and minimum-entry thresholds of QnTools are not implemented.
- Q-vectors of all events are kept in memory for the correlations: about 4·(2·harmonics+1)·bins bytes
  per event and Q-vector (e.g. ~1 GB per million events for 8 × 13 pT × y bins). For large samples,
  integrate the observables over the bins you need (a cut instead of `axes`) and mark them in
  `observables:`. Read blocks are set by `step-size`.

## Code

| file | content |
|---|---|
| `reader.py` | AnalysisTree reading with uproot: branches, fields from `Configuration`, matching |
| `expr.py` | expressions `Branch/field`, element-wise `and/or/not/in`, cuts across branches |
| `qvectors.py` | Q-vector definitions and filling |
| `store.py` | per-event storage, normalization, recentering, twist and rescaling |
| `correlate.py` | correlations → DataFrame |
| `analysis.py` | results (R, v1, v2, ...) from the correlation DataFrame |
| `stat.py` | binned value with bootstrap samples (arithmetic, integration, DataFrame conversion) |
| `toy.py` | toy Monte Carlo with the AnalysisTree structure |

## License

qnpy is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, either version 3
of the License, or (at your option) any later version. See [LICENSE](LICENSE).
