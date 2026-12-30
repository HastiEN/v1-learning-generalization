# Generalization of V1 Signals Between Supervised and Unsupervised Learning

**Neuromatch Academy – Computational Neuroscience**

An exploratory analysis of visual-cortical neural recordings from supervised and unsupervised visual-learning paradigms in mice. The project compares stimulus selectivity before and after learning, examines familiar and novel visual stimuli, and investigates whether a simple generalized linear model (GLM) trained on a fixed population-level representation transfers between recording sessions.

## Research questions

- How does visual stimulus selectivity in primary visual cortex (V1) change before and after supervised or unsupervised learning?
- How does selectivity for a familiar stimulus compare with selectivity for a novel stimulus in the test sessions?
- How well do population-level V1 features support within-session stimulus decoding and exploratory transfer across sessions or learning paradigms?

## Data and methods

The original course notebook uses [Zhong et al. (2025)](https://www.nature.com/articles/s41586-025-09180-y) and the associated [Figshare dataset](https://figshare.com/articles/dataset/Zhong_et_al_2025/28811129). Recordings are from a virtual-reality visual-discrimination experiment and contain neural activity and behavioral measurements.

| Stage | Implementation |
|---|---|
| Data | Six example sessions: supervised and unsupervised, before and after learning, plus novel-stimulus test sessions |
| Reconstruction | Neural activity reconstructed from the supplied SVD factors, in manageable batches |
| V1 selection | Retinotopic area label `iarea == 8`, following the final anatomical mapping in the source notebook |
| Stimulus selection | Moving frames within the original notebook's position limit; circle1 vs leaf1 (familiar), or circle1 vs leaf2 (novel) |
| Selectivity | Original notebook index: d′ = 2(mean1−mean0)/(std1+std0); threshold 0.6; regional fraction among finite values |
| Decoder | Balanced logistic regression on fixed V1 population summaries (mean, standard deviation, and five quantiles) |
| Validation | Within-session trial-grouped folds; transfer training on a source recording only, without target-specific fitting |
| Outcomes | Accuracy, balanced accuracy, F1-score, trial counts, and descriptive selectivity summaries |

The default decoding target is **stimulus identity**. An optional licking-behavior analysis uses actual recorded lick events, never stimulus-derived pseudo-labels.

## Repository layout

```text
notebooks/
  v1_learning_generalization.ipynb  # guided analysis
v1_generalization/
  data.py         # session manifest, download, shape and alignment checks
  selectivity.py  # memory-bounded d-prime computation
  decoding.py     # grouped GLM evaluation and cross-session transfer
  plots.py        # distributions, regional fractions and transfer plots
  __main__.py     # command-line workflow
tests/
  test_analysis.py
docs/
  methodology.md  # original workflow and cleanup decisions
data/
  README.md       # data access instructions
requirements.txt
```

## Getting started

Python 3.10+ is recommended. Run these commands from the repository root:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

When you are ready to download the dataset (potentially large):

```bash
python -m v1_generalization download
python -m v1_generalization analyze --output-dir outputs/stimulus
```

Alternatively, open [the analysis notebook](notebooks/v1_learning_generalization.ipynb) in Jupyter. For an optional observed-lick decoder:

```bash
python -m v1_generalization analyze --task lick --output-dir outputs/lick
```

Use `--components 40` for a reduced-rank sensitivity analysis. The primary selectivity analysis uses all supplied SVD components. `--stride 10` is the default decoding subsampling; `--stride 1` uses every eligible frame and may be slower. The `--position-limit` and `--threshold` options expose the original frame and selectivity choices.

Outputs include CSV tables of per-neuron selectivity, regional summaries, within-session and transfer metrics, skipped decoders (with reasons), plus plots. The repository excludes raw data and generated outputs.

## Interpretation and limitations

This is an exploratory course project, not a validated across-animal generalization claim. V1 neuron identities need not correspond across recordings, so the cleaned decoder deliberately uses order-invariant population summaries rather than truncating, padding or aligning unidentified neuron columns. This changes the original experimental transfer implementation, while retaining its scientific question. SVD factors were precomputed by the source dataset; the classification pipeline therefore does not establish a strictly end-to-end held-out neural preprocessing benchmark.

Only example sessions from the source notebook are included, and session-level observations are not independent animal-level replication. Regional comparisons and novel-stimulus selectivity are descriptive. No observed performance or biological effect is claimed in this README: the full scientific dataset has not been rerun during the cleanup. Synthetic tests validate shapes, numerical selectivity, label handling, grouped decoding and the local analysis workflow.

## Acknowledgments

Developed in the context of Neuromatch Academy computational neuroscience coursework and collaborative analysis. Based on the supplied project notebook and the data and methods referenced above. Credit the original Zhong et al. study and Neuromatch teaching and project contributors when using the code. Dataset, course materials and third-party material retain their respective rights; no redistribution of raw data or original teaching images is included.
