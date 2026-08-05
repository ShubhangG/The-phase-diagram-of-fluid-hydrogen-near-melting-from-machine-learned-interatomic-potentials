# Clausius–Clapeyron solid / atomic-liquid NPT (576 atoms)

## Layout
```
clausius_clapeyron/576atoms/
  p{P}/data_solid.txt          # HCP solid starter
  p{P}/data_liquid.txt         # atomic liquid starter
  p{P}/{solid,liquid}/NPT_mliap/{T}/   # created by submit
  melting_line_plan.txt
  analyse_cc_latent_heat.py
  submit_cc_npt.sh
  slurm_cc_npt.sh
  in.mace.mlip.init.{solid,liquid}.txt
```

## Melting line (T window for scans)
- Triple point: 185 GPa, 1796 K
- Slope: dP/dT = -0.217 GPa/K
- Pressures: 200, 220, 240 GPa
- Temps: Tm ± 50 K, step 20 K; 5 ps NPT each

## Run
```bash
cd clausius_clapeyron/576atoms
bash submit_cc_npt.sh
python analyse_cc_latent_heat.py
```

## Outputs of analysis
- `576atoms_CC_input_P{P}.txt`
- `p{P}/P{P}_U_V_vs_T.png`
- `clausius_clapeyron_latent_heat.txt`
- `CC_ANALYSIS_REPORT.tex`

For DeepMD: see repo-root `DEEPMD_SWAP.md`.
