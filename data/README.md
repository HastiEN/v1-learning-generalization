# Dataset

The source is the [Zhong et al. (2025) Figshare dataset](https://figshare.com/articles/dataset/Zhong_et_al_2025/28811129) referenced in the Neuromatch Academy notebook. Data are **not included** in this repository.

From the repository root, run `python -m v1_generalization download` to obtain the neural SVD files, behavioral records, and retinotopic transforms for the six example sessions. The optional flag `--include-example` also downloads the small raw-neuron example used for visualization. The dataset files are stored under `data/raw/` and are excluded from Git.

The original dataset's NumPy object arrays require pickle-enabled loading. Only use the project with files downloaded from the original dataset source and verified as trusted. Follow the source's data access terms and cite the original study.
