<h1 align="center">BayesPath: Reliability-Aware Bayesian Reasoning for Whole-Slide Pathology Agents</h1>

<p align="center">
  <a href="https://github.com/bryanwong17/BayesPath">
    <img src="https://img.shields.io/badge/Project-Page-green.svg" alt="Project Page">
  </a>
  <a href="https://arxiv.org/abs/2611.33935">
    <img src="https://img.shields.io/badge/arXiv-2611.33935-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://arxiv.org/pdf/2611.33935">
    <img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF">
  </a>
</p>

## 📣 Updates

* **2026.12.23** — Released the code.
* **2026.11.25** — Released the paper on [arXiv](https://arxiv.org/abs/2611.33935).

## 🔍 Overview

We propose **BayesPath**, a **training-free** whole-slide image (WSI) agent that casts the pathologist's **Scan–Look–Weigh–Decide** process as **reliability-aware Bayesian reasoning**. An explicit belief over the candidate answers is updated with each observation through a reliability-aware likelihood, and this belief decides both where to look next and when the evidence is sufficient to stop.

<p align="center">
  <img src="figures/BayesPath_Figure1.png" width="800">
</p>

## 🛠️ Installation

```bash
git clone https://github.com/bryanwong17/BayesPath.git
cd BayesPath

conda create -n bayespath python=3.12 -y
conda activate bayespath
pip install -r requirements.txt
```

BayesPath uses three frozen models, downloaded from Hugging Face on first use:

| Role | Model |
|---|---|
| Encoder | [CONCH](https://huggingface.co/MahmoodLab/conch) |
| Observer | [Patho-R1-7B](https://huggingface.co/WenchuanZhang/Patho-R1-7B) |
| Verifier | [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) |

CONCH requires access: request it on the model page, then log in with `hf auth login`.

## 📁 Data Preparation

**1. Download the slides** of MultiPathQA by following [GIANT](https://github.com/KianWeihrauch/GIANT#-downloading-multipathqa-slides). Place the slides of each task in their own folder, `/path/to/slides/<task>/`. The questions are provided in `MultiPathQA.csv`.

**2. Extract the patches and features** with [CLAM](https://github.com/mahmoodlab/CLAM) and CONCH:

```bash
git clone https://github.com/mahmoodlab/CLAM.git
bash scripts/prepare_data.sh /path/to/slides CLAM
```

The processed data is organized as follows:

```text
data/
├── tcga/
│   ├── thumbnails/<slide>.jpg
│   ├── patches/<slide>/<x>_<y>.jpg
│   └── features/<slide>.npz
├── gtex/
├── panda/
├── tcga_expert_vqa/
└── tcga_slidebench/
```

## 🚀 Running BayesPath

Run BayesPath on one task (`tcga`, `gtex`, `panda`, `tcga_expert_vqa` or `tcga_slidebench`) and evaluate it:

```bash
python run.py --task tcga --seed 0 --output_dir results/seed0
python evaluate.py results/seed0 --tasks tcga
```

Run all five tasks with three seeds:

```bash
bash scripts/run_all.sh
```

The Observer and the Verifier run on GPUs 0 and 1 by default (`--gpus 0 1`). For each question, the prediction, the final belief and the full evidence trail are saved as a JSON file in `--output_dir`.

## 📝 Citation

If you find our work useful in your research, please consider starring 🌟 this repo and citing our [paper](https://arxiv.org/abs/2611.33935) at:

```
@article{wong2026bayespath,
  title={BayesPath: Reliability-Aware Bayesian Reasoning for Whole-Slide Pathology Agents},
  author={Wong, Bryan and Xu, Xun and Kim, Jongwoo and Fu, Huazhu and Chen, Nancy F. and Yi, Mun Yong},
  journal={arXiv preprint arXiv:2611.33935},
  year={2026}
}
```

## 🙏 Acknowledgements

This project is based on [PathAgent](https://github.com/G14nTDo4/PathAgent), [GIANT](https://github.com/KianWeihrauch/GIANT), [CLAM](https://github.com/mahmoodlab/CLAM), [CONCH](https://github.com/mahmoodlab/CONCH), [Patho-R1](https://github.com/wenchuan-zhang/patho-r1), [Qwen3-Reranker](https://github.com/QwenLM/Qwen3-Embedding), and [vLLM](https://github.com/vllm-project/vllm). We sincerely thank the authors of these excellent works.

## 📧 Contact

If you have any questions, feedback, or issues regarding this project, please reach out via email at [bryan.wong@kaist.ac.kr](mailto:bryan.wong@kaist.ac.kr) or open an issue on GitHub.
