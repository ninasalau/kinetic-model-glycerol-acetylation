"""Runs all the codes, one after the other, in the same console, and gathers the figures in the folder figures.

In Spyder: open this file and press F5. If packages are missing, they are installed first; in that case, restart
the console when asked and press F5 again. To skip a code, put a # at the start of its line in CODES.
"""
import os
import runpy
import shutil
import sys
import time

CODES = [
    'data_analysis.py',    # Figures 7-9, a few seconds
    'kinetic_model.py',    # Figures S6 and S7, about 25 min
    'ml_ann_R1.py',        # Figures 10-14 and S2-S5, Tables 3-5 and S3, about 20 min
    'loro_ml.py',          # leave-one-run-out validation of the ML models (no figures), about 5 min
]
FIGURES = {
    'Figure7': 'data_analysis/fig7_histograms.png', 'Figure8': 'data_analysis/fig8_boxplots.png',
    'Figure9': 'data_analysis/fig9_heatmap.png', 'Figure10': 'fig10_ml_parity.png', 'Figure11': 'fig11_ann_parity.png',
    'Figure12': 'fig12_ml_shap.png', 'Figure13': 'fig13_ann_shap.png', 'Figure14': 'fig14_profiles.png',
    'FigureS2': 'figS2_ann_conv.png', 'FigureS3': 'figS3_ann_MAG.png', 'FigureS4': 'figS4_ann_DAG.png',
    'FigureS5': 'figS5_ann_TAG.png', 'FigureS6': 'profiles_120C_blank_and_4g.png',
    'FigureS7': 'profiles_experimental_design.png',
}


def main():
    folder = os.path.dirname(os.path.abspath(__file__))
    os.chdir(folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import install_packages
    if install_packages.main():
        print('\nPackages installed. Restart the console (Consoles > Restart kernel) and run this file again.')
        return
    os.makedirs('figures', exist_ok=True)
    for code in CODES:
        print(f'\n===== {code} (started at {time.strftime("%H:%M")}) =====', flush=True)
        t0 = time.time()
        runpy.run_path(os.path.join(folder, code), run_name='__main__')
        print(f'===== {code} finished in {(time.time() - t0) / 60:.1f} min =====', flush=True)
        for name, path in FIGURES.items():
            if os.path.exists(path) and os.path.getmtime(path) >= t0 - 2:
                shutil.copy(path, f'figures/{name}.png')
    print('\nFigures in the folder', os.path.join(folder, 'figures'))
    for name in FIGURES:
        print(f'  {name:<9s}', 'ok' if os.path.exists(f'figures/{name}.png') else 'not produced yet')


if __name__ == '__main__':
    main()
