CSR-HG

Code for "Recoverability-informed relation-view calibration for self-supervised heterogeneous graph neural networks".

Requirements

pip install -r requirements.txt

Tested with Python TODO, PyTorch TODO, CUDA TODO on an NVIDIA RTX 4090.

Datasets

Put DBLP, ACM, IMDB, YELP, and AMiner under `data/`. 
AMiner can be downloaded from https://github.com/liun-online/HeCo.

Run CSR-HG

python main.py --dataset aminer    # dblp / acm / imdb / yelp / aminer
## Compared methods

The source code, scripts, and configurations of the rerun methods are in `baselines/`:

bash baselines/<method>/run.sh <dataset>

For results taken from the original papers, please refer to the official implementations.

Citation

bibtex
@article{zhang2026csrhg,
  title   = {Recoverability-informed relation-view calibration for self-supervised heterogeneous graph neural networks},
  author  = {Zhang, Yuxiu and Liu, Jinglei},
  journal = {Neural Networks},
  year    = {2026}
}
