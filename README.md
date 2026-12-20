# QUBO/QAOA benchmarking for single-UAV routing under budget constraints

Code accompanying the manuscript *Quantum-Enhanced Multi-Objective Route Planning for UAV under SORA-inspired Airspace Risk and Environmental Constraints* (Tarun Sharma, Keshav Singh Rawat; submitted to Quantum Machine Intelligence).

The code is an offline benchmark of QUBO encodings and QAOA variants on small single-UAV routing instances (at most 5 nodes). All quantum results come from exact noiseless statevector simulation on classical hardware. Nothing here runs on quantum hardware or controls a UAV.

## What is implemented

- QUBO for a time-window-constrained tour with a composite arc cost (travel, time, risk, energy) and a single penalty weight.
- Budget-augmented QUBOs: binary slack registers for an energy budget, a risk budget, or both.
- QAOA variants at depth p = 2: Standard, CVaR (alpha = 0.25), and Warm-Start with epsilon in {1e-4, 0.1, 0.25}. Optimizer: COBYLA.
- Classical baselines: greedy, simulated annealing, budget-matched random-restart local search (RRLS), relaxation rounding, uniform sampling.
- Instance families S (synthetic), D (derived from public Dumas et al. instances), H (harder, small cost gap), R (risk-binding twins of S07-S10) and J (joint energy and risk).
- Instance and arc-map figures for the J and R families.

## Requirements

Python 3.13 (3.10 or newer should work). Install the dependencies with:

```
pip install -r requirements.txt
```

Compatible versions: NumPy >= 1.24, SciPy >= 1.10, NetworkX >= 3.0, Matplotlib (figure scripts only). The simulations are CPU-only and need no internet access.

Run all scripts from the repository root: they import each other by module name (for example, `import gusrn_v2`).

## Files

| File | Role |
|---|---|
| `gusrn_qaoa_patched.py` | Base module: statevector engine, Standard/CVaR/Warm-Start QAOA classes, decoder, classical baselines. |
| `gusrn_v2.py` | Main pipeline: families S and D, QUBO builder, warm-start relaxation, sampling, baselines, reports. |
| `sweep_highp.py` | Extended-depth sweep (Standard, CVaR, Warm-Start). |
| `harder_instances.py` | Family H generator and runner. |
| `csweep_and_transfer.py` | Cost-weight sweep and penalty-scale transfer check. |
| `budget_qubo.py` | Budget-augmented QUBO (energy or risk), slack calibration sweep, QAOA on S07-S10. |
| `budget_qubo_v3.py` | Budget-augmented QUBO stage with the calibrated K values for S07-S10 built in. Shares output path and cache keys with `budget_qubo.py`. |
| `risk_binding.py` | Path-dependent risk model, family R twins, slack-projected exactness check and self-check. |
| `risk_qaoa.py` | QAOA on family R. |
| `combined_binding.py` | Two-register slack helpers used by `joint_family.py`; also builds the combined-binding diagnostic twins. |
| `joint_family.py` | Family J generation, strict calibration, robustness tiers, hierarchy check. |
| `joint_qaoa.py` | QAOA on family J (raw Hamiltonian). |
| `joint_qaoa_normalized.py` | Secondary analysis with the joint Hamiltonian divided by its standard deviation. |
| `s_registry.py`, `make_instance_figures.py`, `make_map_figures_v2.py` | Instance diagrams and arc-map figures. |
| `joint_results__1_.pkl` | Figure cache for the 30-candidate family J pool. |
| `risk_results__1_.pkl` | Figure cache for the calibrated risk twins R07, R09, and R10. |

The two `.pkl` files at the repository root are required by the figure scripts under exactly these names. The simulation drivers write their own result files into `*_results/` folders.

## Presets

| Preset | Seeds | COBYLA restarts | Shots | Depth | Shallow depth stage |
|---|---|---|---|---|---|
| `quick` | 1 | 2 | 1000 | p = 2 | no |
| `standard` | 3 | 3 | 2000 | p = 2 | yes |
| `full` | 5 | 3 | 2000 | p = 2 | yes |

The main baseline table in the paper uses `--preset full`.

## Reproducing the results

The commands below match Supplementary Note 1 of the paper. Run them from the repository root.

### Main baselines, depth sweeps, family H, weight sweep

```
python gusrn_v2.py --selftest
python gusrn_v2.py --preset full --stage all --families S,D
python sweep_highp.py --depths 1,2,4,6,8,12,16,20 --n-seeds 3 --n-restarts 3 --max-qubits 19
python harder_instances.py --n-instances 10 --min-feasible 6 --max-gap 0.10 --preset standard
python csweep_and_transfer.py --stage all --max-qubits 19
```

Outputs: `gusrn_v2_results/` (`main_results.pkl`, `depth_results.pkl`, report tables), `highp_results/highp.pkl`, `harder_results/hard_results.pkl`, `csweep_transfer_results/`.

### Budget-augmented energy experiments (S07-S10)

```
python budget_qubo_v3.py --mode full --preset quick --which energy --only S07
python budget_qubo_v3.py --mode full --preset quick --which energy --only S08
python budget_qubo_v3.py --mode full --preset quick --which energy --only S09
python budget_qubo_v3.py --mode full --preset quick --which energy --only S10
```

One seed, two restarts, 1000 shots per call. Output: `budget_qubo_v3_results/budget_results.pkl`. The slack sizes K = 8, 8, 10, 8 (budget-penalty scale 1) are built in; `budget_qubo.py` can repeat the calibration sweep.

### Risk-binding experiments

```
python risk_binding.py --stage all
python risk_qaoa.py --mode full --preset quick
```

Outputs are written to `risk_binding_results/`. R07, R09 and R10 are calibrated to (K, scale) = (4, 10), (4, 5), (1, 2).

### Combined-binding diagnostic

```
python combined_binding.py --stage twins
```

Writes `combined_results/`. This is not a QAOA experiment.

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

- The `joint_family.py` stages write to `./joint_family_results/` (`joint_results.pkl`, `qaoa_eligible.csv`, `robustness.csv`, `hierarchy.csv`).
- The raw-Hamiltonian QAOA experiment covers eight instances (J01, J02, J07, J11, J12, J16, J18, J29). `joint_qaoa_normalized.py` covers all eleven eligible instances (K_E = K_R = 1).
- All joint QAOA runs use one seed, two restarts, and 1000 shots.

### Figures

With `joint_results__1_.pkl` and `risk_results__1_.pkl` in the repository root:

```
python make_instance_figures.py --pool-dir . --out-dir .
python make_map_figures_v2.py
```

Outputs: `fig_instances_risk`, `fig_instances_joint`, `fig_map_energy`, `fig_map_risk`, `fig_map_joint` (PNG and PDF).

## Notes

- `joint_family.py`, `joint_qaoa.py` and `joint_qaoa_normalized.py` store a short hash of their own source file in their results (for example `joint_family.py` has `e38a81d8f977`, matching the included `joint_results__1_.pkl`). Reformatting these files changes the hash.
- Statevector simulation needs 2^n complex amplitudes: about 1 GiB of memory at 26 qubits and 4 GiB at 28.

## Citation

See `CITATION.cff`. Please cite the paper and the Zenodo archive: https://doi.org/10.5281/zenodo.23281111

## License

MIT, see `LICENSE`.
