<<<<<<< HEAD
# Frequency Control and Spectral Bias in Wavelet-Based Kolmogorov–Arnold Networks

**Research code and numerical experiments** accompanying the manuscript:

> **On Frequency Control and Spectral Bias in Wavelet-Based Kolmogorov–Arnold Networks**  
> J. Daniel Meshir, E. Alejandro Guerrero, Abel Palafox, and Miguel A. Moreles

This repository studies how the mother-wavelet frequency parameter, wavelet scales, and translations affect the spectral properties and learning behavior of **Wavelet Kolmogorov–Arnold Networks (Wav-KANs)**. The analysis uses the **Neural Tangent Kernel (NTK)** and numerical experiments on oscillatory function approximation.

**Manuscript status:** research manuscript; journal acceptance/publication is not claimed here. An earlier version is available as [arXiv:2502.00280](https://arxiv.org/abs/2502.00280).

## Overview

Many neural networks exhibit *spectral bias*: under common architectures and training conditions, low-frequency components are learned more readily than high-frequency components. Wav-KANs use localized wavelet features, whose oscillation frequency and spatial extent can be controlled through their parameters.

For the real Morlet feature family considered here,

$$
\psi_i(x)=\exp\!\left(-\frac{(x-T_i)^2}{2S_i^2}\right)
\cos\!\left(\frac{b(x-T_i)}{S_i}\right),
$$

where $S_i>0$ is the scale, $T_i$ is the translation, and $b>0$ controls the mother-wavelet frequency. Its characteristic carrier frequency is approximately $b/S_i$.

The study distinguishes **theoretical guarantees for fixed-feature, amplitude-trained Wav-KANs** from **empirical observations for trainable-feature and deeper models**.

## Main contributions

- **Finite-width fixed-feature NTK:** Relate the nonzero spectrum of the wavelet kernel operator to the eigenvalues of its feature Gram matrix.
- **Morlet spectral analysis:** Examine how wavelet frequency, differences in scales, and separation of centers influence feature correlations and yield spectral bounds under explicit assumptions.
- **Shannon-wavelet analysis:** Characterize an orthogonal feature setting when the wavelets have pairwise disjoint *Fourier supports*.
- **Structured initialization:** Compare fixed versus trainable wavelet parameters under random and frequency-informed initializations.
- **Frequency selection:** Evaluate different values of $b$ with repeated random seeds, held-out validation data, and checkpoint selection.
- **Numerical diagnostics:** Study empirical NTK eigenvalue spectra, frequency-resolved recovery, scale–frequency coupling, and a controlled numerical check of the Morlet bounds.

## Numerical benchmark

A principal experiment approximates

$$
f(x)=\sin(2\pi x)+0.1\sin(50\pi x),\qquad x\in[0,1],
$$

which combines a low-frequency component and a smaller high-frequency component.

The frequency-selection experiment uses:

| Setting | Configuration |
|---|---|
| Training points | 120 |
| Validation points | 600 (separate offset grid) |
| Test points | 4,096 (independent dense grid in the accompanying notebook) |
| Morlet features | 35 |
| Frequency candidates | $b=1,\ldots,29$ |
| Random seeds | 42, 101, 202, 303, 404 |
| Optimizer | AdamW, learning rate $10^{-3}$, zero weight decay |
| Training budget | Up to 10,000 parameter updates per run |
| Checkpoint rule | Minimum validation MSE, evaluated every 100 updates |

For **frequency-matched initialization**, the characteristic scales are selected as

$$
S_{\mathrm{low}}^{(0)}=\frac{b}{2\pi},\qquad
S_{\mathrm{high}}^{(0)}=\frac{b}{50\pi}.
$$

**Interpretation note:** This protocol approximately preserves the *initial carrier frequencies* $b/S_i$ as $b$ varies. Consequently, the sweep also changes initial Gaussian-envelope widths. The scale–frequency ablations assess this coupling; the experiment should not be interpreted as varying only $b$ with every other feature parameter held fixed.

### Reported results

| Result | Reported value |
|---|---:|
| Selected Morlet frequency by median validation MSE | $b^*=8$ |
| Median validation MSE at $b=1$ | $5.9842\times10^{-3}$ |
| Median validation MSE at $b=8$ | $7.4299\times10^{-7}$ |

These results are **specific to the reported benchmark and initialization protocol**. Larger values of $b$ do not universally improve accuracy, and large NTK eigenvalues do not by themselves establish improved learning of particular Fourier modes.

A separate structured-initialization experiment reports the following final **training** MSEs:

| Morlet initialization | Final training MSE |
|---|---:|
| Fixed-Random | $4.824\times10^{-1}$ |
| Trainable-Random | $3.391\times10^{-1}$ |
| Fixed-Structured | $1.219\times10^{-3}$ |
| Trainable-Structured | $2.000\times10^{-6}$ |

## Getting started

### Requirements

- Python 3 and Jupyter Notebook or JupyterLab
- PyTorch
- NumPy
- pandas
- Matplotlib

Install the packages needed for the accompanying Morlet frequency-selection notebook:

```bash
python -m pip install torch numpy pandas matplotlib jupyter
```

A CUDA-compatible GPU can accelerate experiments, but the notebook selects CPU when CUDA is not available. Exact package versions and hardware used to produce the manuscript results should be recorded separately for a fully reproducible release.

### Run the Morlet frequency-selection notebook

If the notebook is included at the repository root:

```bash
jupyter lab Morlet_Frequency_Selection_Publication.ipynb
```

In its configuration cell, use **quick mode** for a basic functional check:

```python
QUICK_MODE = True
```

For the full reported frequency sweep, set:

```python
QUICK_MODE = False
```

The full setting uses 29 candidate frequencies, five seeds, and up to 10,000 optimizer updates per run (**1.45 million optimizer updates** for the primary sweep). Optional ablations and NTK diagnostics require additional computation.

The notebook includes switches for the primary sweep and related diagnostics:

```python
RUN_MAIN_SWEEP = True
RUN_ABLATION = True
RUN_THEOREM_CHECK = True
RUN_NTK = True
```

Generated figures, result tables, and checkpoints are saved under `morlet_publication_results/`. The notebook can reuse saved checkpoints on subsequent runs.

## Experiment workflow

1. Generate the oscillatory target and independent training, validation, and test grids.
2. Initialize Morlet features with frequency-matched scales and spatially distributed centers.
3. Train the wavelet amplitudes, scales, and translations for each candidate $b$ and random seed.
4. Select the best checkpoint using **validation data only**.
5. Choose $b$ using the median best-checkpoint validation MSE across the paired seeds.
6. Evaluate the selected configuration on the independent test grid.
7. Examine Fourier-component recovery, empirical NTK spectra, scale–frequency ablations, and fixed-feature Gram-matrix bounds.

## Reproducibility notes

- The theoretical Morlet and Shannon kernel results apply to the **specified fixed-feature setting**, not automatically to arbitrary-depth networks with trainable scales and translations.
- The analytical Morlet bounds require assumptions including **fixed pairwise distinct scales** and **sufficiently separated translations**.
- The main experimental sweep trains scales and translations; it is not a direct numerical instance of all fixed-feature theoretical hypotheses.
- The reported NTK eigenvalue plots are diagnostic. Kernel eigendirections need not coincide with Fourier frequency modes.
- Set random seeds, keep the validation and test grids separate, and report runtime/device information when reproducing results.
- Do not select $b$ using the final test-set MSE.

## Repository organization

The research notebook accompanying this README is:

```text
Morlet_Frequency_Selection_Publication.ipynb
```

It writes its outputs to:

```text
morlet_publication_results/
    checkpoints/
    *.csv
    *.png
    *.svg
    *.pdf
```

**Note:** This documents the accompanying Morlet experiment, not an audited inventory of the full GitHub repository. If other experiments or modules are uploaded (e.g., Shannon, wider/deeper Wav-KANs), add their actual filenames and instructions here.

## Citation

If you use this work, please cite the manuscript/preprint:

```bibtex
@misc{meshir2025frequencycontrol,
  title  = {On Frequency Control and Spectral Bias in Wavelet-Based Kolmogorov--Arnold Networks},
  author = {Meshir, J. Daniel and Guerrero, E. Alejandro and Palafox, Abel and Moreles, Miguel A.},
  year   = {2025},
  eprint = {2502.00280},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2502.00280}
}
```

The BibTeX entry is a **provisional preprint citation**; update its metadata to match the arXiv record and replace it with the journal citation if the manuscript is published.

## Acknowledgments

The authors gratefully acknowledge the Data Analysis and Supercomputing Center (CADS, by its Spanish acronym) for providing computational resources and technical support through the *Leo Atrox* supercomputer.

## Contact

**J. Daniel Meshir**  
Corresponding author  
Email: [juan.meshir2900@alumnos.udg.mx](mailto:juan.meshir2900@alumnos.udg.mx)

## License

No license is specified in this README. Add a `LICENSE` file if you intend to define permissions for reuse, modification, and distribution of the code.
=======
# Reproducing the Wav-KAN revision

The section, figure and table numbers refer to the marked manuscript. Use a clean working copy so regenerated outputs do not overwrite archived measurements. No network training is required for the first group of checks.

## Spectral and statistical checks

Use Python 3.11 or 3.12 and install NumPy, SciPy, pandas and Matplotlib. From the directory containing this file, run

    python check_geometry.py
    python domain/compare.py
    python sweep/sweep.py
    python sweep/plot.py
    python check.py
    python control.py
    python audit.py

- Section 4.1 and Table 2 use check.py and sweep/features.csv. The script also reports Section 4.2 numerical ranks, effective ranks and thresholded condition numbers. Flow time is normalized by the largest eigenvalue. Zero denotes deterministic Morlet geometry in the seed column.
- Section 4.2 and Figure 11 use check_geometry.py and control.py. The latter compares Lemma 2 with trapezoidal integration stored by the Morlet notebook. The quadrature point at b=30 is preserved in the CSV but excluded from the plot because its error exceeds the overlap being measured.
- Appendix F and Figure 15 use domain/compare.py. Figure 16 uses sweep/sweep.py and sweep/plot.py. The feature files contain reference scales and centers. Each optional init_features.py regenerates the local CSV using PyTorch. The matched Morlet sweep rescales the nominal reference scales before adding the numerical offset.
- audit.py checks the selected deep-network errors against the five prediction arrays and analytic target, and reports the Morlet paired comparison, block traces and maximum grid errors. The archived CSV files in morlet_publication_results are input data. The deep directory holds the 15 validation runs, histories, selected results, protocol, test grid and predictions.

## Training and figures

Install Jupyter, PyTorch, NumPy, pandas, SciPy, Matplotlib and IPython. Start each notebook with a fresh kernel from the same notebooks directory. Use Run All. The copies here use the full budgets. Smaller smoke tests are unsuitable for publication. Local checkpoints from a different configuration must not be reused. CPU and CUDA paths can differ. The deep run used PyTorch 2.5.1 with CUDA 12.4, as recorded in deep/protocol.json.

| Results | Notebook or input |
| --- | --- |
| Section 4.2, Table 3, Figures 2 to 10 and the integration data for Figure 11 | Morlet_sweep.ipynb. Use the diagnostics in its Section 13 for the full NTK with the raw-scale chain rule. Use control.py for the final Figure 11. |
| Section 4.3, Tables 4 and 5 | Step4_Fair_Baselines_NonOracle.ipynb and Step4_1D_Shannon_only.ipynb |
| Section 4.4, Table 6 | Step4_2D_Fair_Benchmark_Neurocomputing.ipynb and Step4_2D_Shannon_only.ipynb |
| Figures 12 and 13 | After the four compact benchmark runs, use WavKAN_benchmark_plots.ipynb and the median_validation outputs. The displayed run ranks third by validation, independently of test performance. |
| Appendix E, Figure 14 | Shannon notebooks, validation curves over updates |
| Section 4.5 | Deep_WavKAN_2D.ipynb, independent of compact model training |

Table 1 is a literature comparison. Figure 1 is a schematic from the manuscript source. The original compact checkpoints are not bundled. The CSV files in benchmarks include the selected reconstruction rows and aggregate Shannon scores. The full compact tables in the paper use supplied aggregate summaries. Individual records for every compact model were not preserved here. The comparison rows embedded in the Shannon notebooks are rounded reference summaries, not extra replications. To regenerate all compact scores, run all four training notebooks and combine their unrounded selected test summaries by model. Use the 1D Shannon grid 1, 2, 3, 5, 8 recorded in Shannon_validation.csv. The two-dimensional matched-budget comparison excludes the deep network.
>>>>>>> 6609557 (docs: Revised version)
