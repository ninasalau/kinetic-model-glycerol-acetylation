# Glycerol acetylation over NbOPO4: kinetic, ML and ANN models

Data and Python code of the article:

> C. S. Fronza, T. A. Bresciani, N. P. G. Salau. *Machine Learning-Assisted Optimization of Glycerol Acetylation over NbOPO4: Insights into Reaction Parameters and Product Selectivity.*

## Files

| File | Content |
|---|---|
| `glycerol_acetylation_data.xlsx` | Experimental data of all runs |
| `run_all.py` | Runs the four codes below and gathers the figures in the folder `figures` |
| `data_analysis.py` | Histograms, boxplots and correlations (Figures 7-9) |
| `kinetic_model.py` | Kinetic model: parameter estimation and validation (Figures S6 and S7) |
| `ml_ann_R1.py` | Machine learning (ML) and neural network (ANN) models, optimization and SHAP (Figures 10-14 and S2-S5) |
| `loro_ml.py` | Leave-one-run-out validation of the ML models |
| `ann_search.py`, `arch_*.json` | ANN architecture search and selected architectures |
| `ml_search_original.py` | Original hyperparameter search of the ML models |
| `install_packages.py`, `requirements.txt` | Python packages |

## How to run

Keep all the files in the same folder.

**In Spyder:** open `run_all.py` and press F5. Missing packages are installed first; if so, restart the console and press F5 again. It takes about 40 min. Each code can also be run on its own with F5.

**In a terminal:**

    pip install -r requirements.txt
    python run_all.py

## Notes

- The results of the article were obtained in Windows with Python 3.14.6 and the versions in `requirements.txt`. With the same versions in Linux, the R² of XGBoost and of the ANN models changes by up to 0.03 in the tables and 0.05 in Figure 11, and the DAG selectivity results of single runs in the leave-one-run-out validation (`loro_per_run.csv`) change more; with other versions, Gradient Boosting and AdaBoost (Table S3) can change more. The kinetic model gives the same results.
- The ANN architecture search was run in Linux with Python 3.12; its result is in `arch_*.json`.
- In the runs without catalyst and with 4 g of catalyst at 120 °C (`Blank` and `4 g`), the concentrations at t = 0 are nominal; the measured values are in the cell comments.
- `ml_search_original.py` is not needed to obtain the results. It has no fixed seed, so a new run does not repeat the values of Table S4. The CatBoost search is not included.

## Contact

Nina P. G. Salau, ninasalau@ufsm.br
