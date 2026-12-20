# QUBO/QAOA benchmarking for single-UAV routing under budget constraints

Code accompanying the manuscript *Quantum-Enhanced Multi-Objective Route Planning for UAV Swarms under SORA Airspace Risk and Environmental Constraints* (Tarun Sharma, Keshav Singh Rawat; submitted to Quantum Machine Intelligence).

The code is an offline benchmark of QUBO encodings and QAOA variants on small single-UAV routing instances (at most 5 nodes). All quantum results come from exact noiseless statevector simulation on classical hardware. Nothing here runs on quantum hardware or controls a UAV.

## What is implemented

- QUBO for a time-window-constrained tour with a composite arc cost (travel, time, risk, energy) and a single penalty weight.
- Budget-augmented QUBOs: binary slack registers for an energy budget, a risk budget, or both.
- QAOA variants at depth p = 2: Standard, CVaR (alpha = 0.25), and Warm-Start with epsilon in {1e-4, 0.1, 0.25}. Optimizer: COBYLA.
- Classical baselines: greedy, simulated annealing, budget-matched random-restart local search (RRLS), relaxation rounding, uniform sampling.
- Instance families S (synthetic), D (derived from public Dumas et al. instances), H (harder, small cost gap), R (risk-binding twins of S07-S10) and J (joint energy and risk).
- Instance and arc-map figures for the J and R families.

## Requirements and recorded environment

```
pip install -r requirements.txt
```

The uploaded working notebook records Python 3.13.15, a CPU-only accelerator setting (GPU disabled), and an execution session with internet access disabled. It does **not** record the versions of NumPy, SciPy, NetworkX or Matplotlib, the host operating system, the CPU model, or the available RAM used for the reported runs. Record or pin those versions when reproducing the numbers: SciPy's COBYLA in particular can change optimization outcomes across versions.

`requirements.txt` lists NumPy (>=1.24), SciPy (>=1.10), NetworkX (>=3.0), and Matplotlib (figure scripts only). The lower bounds are the declared dependency constraints carried over from the original repository; they are not a claim about the versions used for the reported runs.

Run all scripts from this folder: they import each other by bare module name (for example, `import gusrn_v2`).

## Files

| File | Role |
|---|---|
| `gusrn_qaoa_patched.py` | Base module: statevector engine, Standard/CVaR/Warm-Start QAOA classes, decoder, classical baselines. Also contains earlier instance templates and older helper routines not used for the reported results. |
| `gusrn_v2.py` | Main pipeline: families S and D, QUBO builder, corrected-gradient warm-start relaxation, sampling, baselines, reports. |
| `sweep_highp.py` | Extended-depth sweep (Standard, CVaR, Warm-Start). |
| `harder_instances.py` | Family H generator and runner. |
| `csweep_and_transfer.py` | Cost-weight sweep and penalty-scale transfer check. |
| `budget_qubo.py` | Budget-augmented QUBO (energy or risk), slack calibration sweep, QAOA on S07-S10. |
| `budget_qubo_v3.py` | Budget-augmented QUBO stage with built-in calibrated K values for S07-S10 (the script called by the working notebook). Shares output path and cache keys with `budget_qubo.py`. |
| `risk_binding.py` | Path-dependent risk model, family R twins, slack-projected exactness check and self-check. |
| `risk_qaoa.py` | QAOA on family R. |
| `combined_binding.py` | Two-register slack helpers, imported by `joint_family.py`; also builds the combined-binding diagnostic twins. |
| `joint_family.py` | Family J generation, strict calibration, robustness tiers, hierarchy check. |
| `joint_qaoa.py` | QAOA on family J (raw Hamiltonian). |
| `joint_qaoa_normalized.py` | Secondary, post hoc analysis with the joint Hamiltonian divided by its standard deviation. |
| `s_registry.py`, `make_instance_figures.py`, `make_map_figures_v2.py` | Instance diagrams and arc-map figures. |
| `make_figures.py` | Result-summary figures from tabulated numbers; requires `gen_tables.py`, which is not included in this repository (see Known gaps). |
| `joint_results__1_.pkl` | Figure cache for the 30-candidate family J pool (`rows`, `store`, `code_sha = e38a81d8f977`). |
| `risk_results__1_.pkl` | Figure cache for the calibrated risk twins R07, R09, and R10. |

The two `.pkl` files at the repository root are the caches required by the figure scripts under exactly these names. They are result extracts, not the full run archives; the simulation drivers regenerate the other result pickles listed below.

## Presets

`gusrn_v2.py` (and the budget, risk, and joint drivers that import it) define:

| Preset | Seeds | COBYLA restarts | Shots | Depth | Shallow depth stage |
|---|---|---|---|---|---|
| `quick` | 1 | 2 | 1000 | p = 2 | no |
| `standard` | 3 | 3 | 2000 | p = 2 | yes |
| `full` | 5 | 3 | 2000 | p = 2 | yes |

The main baseline table in the paper uses five seeds, three restarts, and 2000 shots, so the matching command is `--preset full`, **not** `--preset standard`.

## Reproducing the results

The commands below are the reference invocations and match Supplementary Note 1 of the paper. Run them from this folder. Each driver writes into its own `*_results/` folder (except `budget_qubo*.py`, which writes to `./budget_qubo_v3_results/`).

### Main baselines, depth sweeps, family H, weight sweep

```
python gusrn_v2.py --selftest
python gusrn_v2.py --preset full --stage all --families S,D
python sweep_highp.py --depths 1,2,4,6,8,12,16,20 --n-seeds 3 --n-restarts 3 --max-qubits 19
python harder_instances.py --n-instances 10 --min-feasible 6 --max-gap 0.10 --preset standard
python csweep_and_transfer.py --stage all --max-qubits 19
```

- `gusrn_v2.py --preset full --stage all` writes `gusrn_v2_results/instances_v2.json`, `main_results.pkl`, `depth_results.pkl`, and report tables. The shallow depth stage covers instances with at most 16 qubits (13 instances), three variants, p = 1..5, two seeds per depth.
- `sweep_highp.py` defaults to `--max-qubits 17`; the working notebook passes 19, as shown. Output: `highp_results/highp.pkl`.
- `harder_instances.py` defaults to `--max-gap 0.08`; the working notebook passes 0.10, as shown. Output: `harder_results/hard_results.pkl`.
- `csweep_and_transfer.py` writes `csweep_transfer_results/csweep.pkl` and `transfer.pkl`.

### Budget-augmented energy experiments (S07-S10)

```
python budget_qubo_v3.py --mode full --preset quick --which energy --only S07
python budget_qubo_v3.py --mode full --preset quick --which energy --only S08
python budget_qubo_v3.py --mode full --preset quick --which energy --only S09
python budget_qubo_v3.py --mode full --preset quick --which energy --only S10
```

Each call uses one seed, two restarts, and 1000 shots. Both `budget_qubo.py` and `budget_qubo_v3.py` accept these options and write `./budget_qubo_v3_results/budget_results.pkl` with compatible cache keys. The energy instances use the completed calibration K = (8, 8, 10, 8) for S07-S10 with budget-penalty scale 1.0. `budget_qubo.py` can repeat the calibration sweep (`calibrate_budget_for`: K = 2,3,4,6,8,10,12,14,16 ascending, scales 1,2,5,10,25,50 ascending, stopping if the probe exceeds 35 qubits).

### Risk-binding experiments

```
python risk_binding.py --stage all
python risk_qaoa.py --mode full --preset quick
```

- `risk_binding.py --stage all` writes `risk_binding_results/selfcheck.pkl`, `risk_results.pkl`, and tables. R07, R09, R10 are calibrated to (K, scale) = (4, 10), (4, 5), (1, 2); R08 is skipped when no density seed within 5000 meets the declared gap criterion.
- `risk_qaoa.py` writes `risk_binding_results/risk_qaoa_results.pkl`.

### Combined-binding diagnostic

```
python combined_binding.py --stage twins
```

Writes `combined_results/combined_results.pkl` and its table. This is not a QAOA experiment.

### Joint-family (J) experiments

```
python joint_family.py --stage generate --n-instances 30 --seed-span 100000 \
    --widths 100,200,300,400,500,600
python joint_family.py --stage select
python joint_family.py --stage robustness
python joint_family.py --stage hierarchy

python joint_qaoa.py --mode exact --preset quick \
    --only J01,J02,J07,J11,J12,J16,J18,J29
python joint_qaoa.py --mode full --preset quick \
    --only J01,J02,J07,J11,J12,J16,J18,J29

python joint_qaoa_normalized.py --mode full --preset quick
```

- The four `joint_family.py` stages write to `./joint_family_results/` by default: `joint_results.pkl`, `qaoa_eligible.csv`, `robustness.csv`, `hierarchy.csv`, and `tables/`.
- The working notebook passed `--outdir ./joint_family_pool` to those stages and later copied `joint_results.pkl` into `./joint_family_results/` for `joint_qaoa*.py`. Either layout works if the QAOA scripts receive the matching `--pool-dir`.
- The raw-H QAOA experiment covers the eight instances J01, J02, J07, J11, J12, J16, J18, J29. J19, J25, and J26 were evaluated only with the normalized Hamiltonian. `joint_qaoa_normalized.py` covers all eleven K_E = K_R = 1 instances.
- The reported joint QAOA runs use one seed, two restarts, and 1000 shots. Parallel batches in the notebook used `--results-name norm_A.pkl`, `norm_B.pkl`, `norm_C.pkl`; the default is `joint_qaoa_results_normalized.pkl`.
- Any `--only` list for the joint QAOA scripts must name instances present in the pool; unknown names are reported and skipped.

### Figures

With `joint_results__1_.pkl` and `risk_results__1_.pkl` at the repository root:

```
python make_instance_figures.py --pool-dir . --out-dir .
python make_map_figures_v2.py
```

- `make_instance_figures.py` writes `fig_instances_risk.png/.pdf`, `fig_instances_joint.png/.pdf`, and `instance_plot_data.json` to `--out-dir`.
- `make_map_figures_v2.py` reads the two pickles from `POOL_DIR = '.'` (a literal in the script, not an environment variable) and writes `fig_map_energy`, `fig_map_risk`, and `fig_map_joint` (PNG at 300 dpi and PDF) to the current directory.

## Known gaps, discrepancies, and cautions

- **Three-seed footnote entries.** Table `tab:qaoa_config` of the paper footnotes three seeds for Standard, CVaR, and WS_0.1 on S07 and on R07/R09/R10. The released command-line interface exposes the seed count only through the presets above and has no per-variant override; no released preset gives three seeds with two restarts and 1000 shots. Those entries cannot be regenerated from the released CLI alone and need the authors' run configuration or a documented option.
- **Not-a-command mismatches in the working notebook.** (i) The energy cell calls `budget_qubo_v3.py` with `--max-qubits` / `--max-qubits-full`, which the released parser does not accept; omit them. (ii) The notebook's risk cell leaves `--mode exact` active and `--mode full` commented; `--mode exact` computes only the exactness analysis. (iii) A commented cell names `budget_qubo_risk.py`, which does not exist in the release; use `budget_qubo.py --which risk`. (iv) A commented `joint_qaoa.py` cell lists J19, J25, J26 with a note to substitute the notebook's own instance list; this conflicts with the paper's eight-instance raw-H list (J01, J02, J07, J11, J12, J16, J18, J29), which is the list used in the command above.
- **Exact recorded versions and hardware are missing.** See Requirements above; fill these in the paper/supplement from the authors' run record.
- **`make_figures.py` cannot run from this repository** because it imports `gen_tables.py`, which is not included. Its `figs/` output is therefore not regenerated by the scripts here.
- **Legacy warm-start class.** `gusrn_qaoa_patched.WarmStartQAOA` uses the gradient `2*Q@x + g` of the upper-triangular form, clips to `[1e-4, 1-1e-4]` regardless of epsilon, and (when the clipped relaxation maximum is below 0.05 and a greedy vector is supplied) falls back to `greedy_x + U(-0.1, 0.1)` after `np.random.seed(0)`. Older helper/demo routines inside `gusrn_qaoa_patched.py` still use it. The reported v2, budget, risk, joint, and normalized runs use `gusrn_v2.WarmStartEps` (corrected gradient `(Q + Q.T) @ x + g`, selected epsilon, five fixed relaxation starts). Do not treat the legacy class as the reported optimizer without checking the caller.
- **Resumption differs by driver.** `gusrn_v2.py` saves per instance and reuses a main-stage entry only when its stored configuration matches exactly; its depth stage skips names already present. `sweep_highp.py` saves per completed seed, `harder_instances.py` per instance (rebuilding its deterministic candidate list each run), `budget_qubo*.py` incrementally within a stage, `joint_qaoa.py` per variant, and `joint_qaoa_normalized.py` per (variant, seed). `risk_binding.py` writes once at the end of its risk stage; `joint_family.py --stage generate` removes any existing `candidate_pool.csv` and writes `joint_results.pkl` once after calibration; its `robustness` and `hierarchy` stages write their CSVs at the end.
- **Source hashes.** `joint_family.py`, `joint_qaoa.py`, and `joint_qaoa_normalized.py` store a 12-hex-character SHA-256 prefix of their own source bytes (comments and whitespace included). The files here are extracted verbatim from the working notebook; for example, `joint_family.py` hashes to `e38a81d8f977`, matching the `code_sha` stored in the included `joint_results__1_.pkl`. Reformatting a file changes its hash even if the numerics are unchanged.
- **Pickle files and `.gitignore`.** The original `.gitignore` ignores `*.pkl` and `*_results/`. Two negation rules (`!joint_results__1_.pkl`, `!risk_results__1_.pkl`) are included so the figure caches at the root can be committed normally; otherwise use `git add -f` for those two files.
- **Memory for statevector simulation.** A statevector of n qubits needs 2^n complex amplitudes (about 16 MB per million amplitudes at 16 bytes each): 26 qubits is about 1 GiB, 28 about 4 GiB, and 30 about 16 GiB, before working arrays. Wall-clock runtimes stored in the result pickles are host-specific and are not hardware execution times.

## Citation

See `CITATION.cff`. Please cite the paper and the Zenodo archive.

Archived on Zenodo: https://doi.org/10.5281/zenodo.23281112

## License

MIT, see `LICENSE`.
