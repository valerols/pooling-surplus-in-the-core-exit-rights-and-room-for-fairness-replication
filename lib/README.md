# The shared library of the Paper 1 family, version 0.5

Created by 
(a working note, Section 8.3). Code that several papers run lives here, at the repository root,
and each paper cites it as software. A paper's own analysis scripts stay in that paper's folder.

## Modules

| Module | What it does | Used by |
|---|---|---|
| `nbcore.py` | the game of a two-sided venture without batteries (`Game`), the exact separation oracle (`ExactOracle`, a mixed-integer program solved by HiGHS), local search, the budget by constraint generation with its certificate (`needs_budget`) and by brute force over all groups (`needs_budget_bruteforce`), and the least asset Δ* by Dinkelbach's method (`delta_star`, `delta_star_bruteforce`) | 1A, and through 1A's code the companion papers |
| `nbfast.py` | exact separation by full enumeration of the 2^n group values, for n up to 25 | 1A |
| `nbbb.py` | exact separation by branch and bound on the linear relaxation (`LPBBOracle`), for n above 25 | 1A, a companion paper |
| `nbbb_par.py` | the same oracle in parallel processes | 1A, a companion paper |
| `static_budget.py` | the budget of a game given by the values of all its groups, by one linear program (`static_F`), and the program behind it for several games at once (`budget_lp`). Version 0.2 | a companion paper, and through `common_apps` the companion papers |
| `common_apps.py` | the helpers of the worked applications: the exact budget of a two-sided venture (`budget_two_sided`, brute force up to 12 members, else `needs_budget` with the exact oracle), the budget of a game given by a value function (`budget_general`, through `static_F`), the master seed of the applications (`MASTER = 20261020`) and `coords` for figure data. Version 0.2 | the companion papers, and 1A's recheck `checks/check_highs_cuts.py` |
| `scen.py` | the community builder of the calibration: `load` reads a folder of prepared data (hourly demand of the homes and the solar profile per kWp), `draw` draws the homes of one community, `positions` gives their hourly net positions. Nothing is read at import. Version 0.3 | 1A (through its thin `scen.py`), the companion papers |
| `game_small.py` | exact tools for small energy-community games (n up to about 10), by enumeration of all 2^n groups: values with and without batteries, the budget, core tests, the core coordinate range, convexity, separable rules and the Nash rule's KKT certificate, minimal balanced collections and the duality budget. NumPy and SciPy only. Version 0.3; in version 0.5 `values_battery` takes `alone_with_battery`, so that an owner can go alone with its battery as in the definition of a group's value with storage (a companion paper, Definition `def:storage`); the default keeps the earlier values | 1A (`small_communities.py`, `verify_new_proofs.py`), a companion paper (the checks of M14 and M16) |
| `smooth_venture.py` | synthetic ventures of the smooth model (`venture_Z`), the values of all their groups (`values`), the market split (`market_split`) and the index of each group's complement (`complement_index`). Version 0.4 | the companion papers |
| `test_core.py` | tests of `nbcore` on random small games | all |
| `test_static_budget.py` | tests of version 0.2: `static_F` against `nbcore`'s brute force, and `budget_general` against `budget_two_sided`, on random small games (seed 2) | all |
| `test_scen.py` | tests of `scen` on a small synthetic data folder, so no IDEAL file is needed: the draw against NumPy's choice, the positions by orientation, demand kind and prosumer mask, a separate solar folder, and the error for a missing file | all |
| `test_game_small.py` | tests of `game_small` against `nbcore`, written independently: the values of every group and the budget on random small games (seed 4) | all |

The modules of version 0.1 moved here from `paper1a/code/` with `git mv`, so `git log --follow lib/<module>.py` shows
their history. Their code is unchanged, except that `nbbb_par.py` imports `nbbb` relatively inside the package.

Version 0.2: `common_apps.py` moved from `paper1a/code/apps/` with `git mv`.
It now imports the library's own modules and no longer changes `sys.path`. Its `ROOT` keeps its old meaning, the
folder `paper1a`, and `REPO` is the repository root. `static_budget.py` is new: it holds `static_F` and `budget_lp`,
taken unchanged from `paper1a/code/effects/explore_dynamic_altruism.py` and `effects/common.py`, which moved to
`the companion's folder-exit-over-time/code/effects/` (row M23) and import both from here, with no copy.

Version 0.3: 1A and a companion paper both run
the community builder and the small-game tools after the split, so both are shared software. `game_small.py` moved
whole from `paper1a/code/` with `git mv`, unchanged. `scen.py` is new: `draw` and `positions` are the code of 1A's
`paper1a/code/scen.py`, unchanged, except that the data are passed in, and `load` reads them from a folder the caller
names, instead of a fixed path read at import.

### What stays in 1A, and why

1A's `paper1a/code/scen.py` keeps 1A's data locations (`DATA_DIR`, `PV_DIR`), its calibration constants (`RETAIL =
1.31225`, `FEEDIN = 0.55`, `SPREAD = RETAIL - FEEDIN`, `ARRAY_KWP = 1.5`) and every module-level name other scripts use
(`IDS`, `WEIGHTS`, `DEMAND`, `DEMAND_MH`, `PV`, `LOCAL`, `_PV`). It loads 1A's data through `lib.scen.load` when
imported, as before, and its `draw(n, rng)` and `positions(...)` call the library. The folders, the scenarios
(`run_calib.build` and the like) and the prices are 1A's calibration, so they stay with 1A. Only the builder is
shared. `draw` and `positions` use no price, so the constants are not arguments of the library: a paper that needs
them takes them from 1A's calibration and cites it (decision 6).

### The functions a companion paper will call

From `lib.scen`:

    load(folder, pv_folder=None, demand_file="demand_2025.npz", pv_file="pv_2025_hourly.csv",
         timezone="Europe/Bucharest") -> CommunityData
        # CommunityData(ids, weights, demand, demand_mh, pv, local, pv_table): ids and weights (homes),
        # demand and demand_mh (homes x 8,760, kWh), pv {"tilt30", "horizontal"} (8,760, kW per kWp),
        # local (local times of the hours), pv_table (the solar csv). FileNotFoundError names a missing file.
    draw(n, rng, n_homes) -> numpy array of n sorted home indices
    positions(data, ix, kwp=3.0, pv="tilt30", demand="hourly", prosumer=None) -> numpy array (n x 8,760)
        # kwp * pv - demand, kWh. demand="mh" uses demand_mh. prosumer: boolean mask of homes with panels.

The communities of 1A's calibration: `rng = numpy.random.default_rng([20261006, n, k])` and
`ix = draw(n, rng, len(data.ids))` give the homes of draw `k` at size `n`, the same as `run_calib.draw`,
`run_battery.draw` and `run_shapley.draw`. For the mixed scenario `run_calib.draw` then draws the prosumers from the
same `rng`: `pros = zeros(n, bool)` and `pros[rng.choice(n, size=n // 2, replace=False)] = True`.

From `lib.game_small` (used by `small_communities.py` and `verify_new_proofs.py`):

    Setup(n)                                     # bitmask bookkeeping: member[S, i], full, proper
    values_no_battery(st, Z, g=None)             # v(S) for every bitmask S, Z: n x T net positions
    values_battery(st, Z, Kvec, eta=1.0)         # v(S) with storage capacities Kvec
    cost_with_battery(z, K, eta=1.0)
    needs_budget(st, v, p)                       # F, or None if the program is infeasible
    in_core(st, v, x, tol=1e-7) -> bool
    max_shortfall(st, v, x)
    core_coordinate_range(st, v)
    is_convex(st, v, tol=1e-9) -> bool
    separable_rule_cvx(st, v, w, kind="nash")
    nash_kkt_certificate(st, v, w, x, tol_bind=1e-7)
    minimal_balanced_collections(n)
    duality_budget(st, v, p, mbc)

## The reference copy, and the copies in other papers


copies of the files it shares, so that no paper's work breaks another's. `lib/` is the **reference copy** of the shared
code, kept by the 1A thread, and 1A uses it directly. Every other paper copies the modules it runs into
`<paper>/code/vendor/` and imports only from there. Its `VENDORED.md` gives, in a Markdown table with the columns
Copy, Source, Commit and Change, the library version and the commit copied from, the date, and any deliberate local
change with its reason. A change to `lib/` therefore reaches another paper only when that paper's thread copies it again.
`python tools/check_independence.py` compares every copy with its source at the named commit and at the head, and
reports a source changed since the copy, so each thread sees what it has not taken over.

## The compatibility layer

`paper1a/code/nbcore.py`, `nbfast.py`, `nbbb.py`, `nbbb_par.py`, `game_small.py` and `apps/common_apps.py` are thin
modules that put the repository root on the path and replace themselves by `lib.nbcore` and the others.
`paper1a/code/scen.py` is thin too, but keeps 1A's data and constants (above). a companion paper's `code/effects/common.py`
and `code/effects/explore_dynamic_altruism.py` keep their own code and import `budget_lp` and `static_F` from the
library. Every existing import, in 1A's code and in the code of
the other papers that puts `paper1a/code` on its path, keeps working, and both names give the same module object. New
code imports the library directly:

    import sys; sys.path.append("<repository root>")
    from lib.nbcore import Game, needs_budget

`paths.py` stays in 1A's code, because it encodes 1A's folders. The helpers of
`effects/common.py` other than `budget_lp` (`MASTER = 20261019`, `venture_Z`, `values`, `market_split`,
`complement_index`) moved with a companion paper's code (row M23) and stay with a companion paper.

Version 0.4: `venture_Z`, `values`,
`market_split` and `complement_index` of a companion paper's `code/effects/common.py` are model code that both papers run, so they
moved into the new module `smooth_venture.py`, unchanged. `MASTER = 20261019` and the results folder stay in each
paper's own `code/effects/common.py`, and the record writers of the checks (`recheck_common.py`, `rwork_common.py`,
`recheck2_common.py`) stay in each paper's `code/checks/`. No other module changed. The paragraph above that says these
helpers stay with a companion paper describes version 0.3.

## Tests

From the repository root:

    python lib/test_core.py
    python lib/test_static_budget.py
    python lib/test_scen.py
    python lib/test_game_small.py

## How a paper cites the library

One bibliography entry, and one sentence in the paper's computational record:

> The exact budgets are computed with the shared library of the Paper 1 family, version 0.4 (Šuteu 2026), which
> solves the separation problem by a mixed-integer program in HiGHS and checks small games against brute force.

Each paper's replication package holds a copy of the library at the version it cites, and nothing of another paper's
code.
