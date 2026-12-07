# DEAL

Official PyTorch implementation of **DEAL: Deep Evidential Audio-Visual Learning for Weakly Supervised Video Anomaly Detection**, published at the 34th ACM International Conference on Multimedia (ACM MM 2026).

[Read the paper on ACM Digital Library](https://doi.org/10.1145/3767308.3836181).

DEAL learns to localize anomalous events in video from video-level labels. It uses a state-space model to align audio and visual features, estimates uncertainty in each modality to weight their contributions, and trains the two branches jointly. This release contains the model, loss functions, and training and evaluation scripts for XD-Violence.

![DEAL architecture showing feature alignment, evidential fusion, and joint-modal learning](imgs/model.png)

## Environment

The original environment used Python 3.9.13, PyTorch 1.13.1, torchvision 0.14.1, and CUDA 11.7. Training and evaluation require an NVIDIA GPU. On a Linux machine with the CUDA 11.7 toolkit and a compatible C++ compiler, create the environment and install the Python dependencies:

```bash
conda create -n deal python=3.9.13 -y
conda activate deal
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install "numpy<2" scikit-learn einops "timm==0.6.13" fvcore tqdm wandb prettytable pandas matplotlib seaborn ipdb packaging ninja wheel
```

Build the selective-scan extension against the installed PyTorch and CUDA versions. The model imports both the Python interface and the compiled CUDA module. [Selective-scan extension source](https://github.com/zifuwan/Sigma/tree/main/models/encoders/selective_scan).

```bash
python -m pip install --no-build-isolation "git+https://github.com/zifuwan/Sigma.git#subdirectory=models/encoders/selective_scan"
python -c "import torch, selective_scan_cuda_core; from selective_scan import selective_scan_fn; print(torch.cuda.is_available())"
```

## Prepare XD-Violence features

Download the five-crop I3D RGB features and VGGish audio features from the [XD-Violence project](https://roc-ng.github.io/XD-Violence/). Point `--root_dir` at the directory containing these folders:

```text
XD-Violence/
├── i3d-features/
│   ├── RGB/        # training crops, 1024 features per segment
│   └── RGBTest/    # test crops
└── vggish-features/
    ├── train/      # training audio, 128 features per segment
    └── test/       # test audio
```

Prepare four newline-delimited path lists under `list/`: `XD_Train.list` and `XD_Test.list` for RGB, and `XD_Ad_Train.list` and `XD_Ad_Test.list` for audio. Use paths relative to the feature root. List the five crops of each video consecutively, in crop order 0–4. Put the 1,905 abnormal training videos first, followed by the normal training videos. Supply frame-level binary test labels in test-video order as `list/gt.npy`. The loader pairs each group of five consecutive visual crops with one audio sequence. Evaluation uses 4,000 visual sequences from 800 test videos and reads the corresponding frame labels from `list/gt.npy`.

## Evaluate the released checkpoint

Run this command from the repository root after preparing the features, manifests, and labels. Replace `/path/to/XD-Violence` with your feature directory. [Download the trained checkpoint](https://raw.githubusercontent.com/ibliever/DEAL-WVAD/main/ckpts/xd_best_8569.pkl).

```bash
python infer.py --root_dir /path/to/XD-Violence --model_path ckpts/xd_best_8569.pkl
```

The script averages scores across five crops and assigns each segment score to 16 frames. It prints frame-level ROC AUC and AP as percentages. The implementation computes AP as the trapezoidal area under the precision–recall curve.

## Train

The training script logs to Weights & Biases. Sign in once, then pass an output **directory** to `--model_path`:

```bash
wandb login
python main.py --version train --root_dir /path/to/XD-Violence --model_path runs/checkpoints --log_path runs/logs
```

Training evaluates every five steps by default. It saves the checkpoint with the highest AP on the XD-Violence test split under `runs/checkpoints/<date>/xd/train/` and the corresponding score record under `runs/logs/<date>/xd/train/`. See `options.py` for the batch size, segment count, loss weights, and learning-rate schedule.

## Citation

```bibtex
@inproceedings{10.1145/3767308.3836181,
  author = {Zhou, Hao and Zhou, Fan and Han, Linxuan and Zhong, Junheng and Lin, Ge},
  title = {DEAL: Deep Evidential Audio-Visual Learning for Weakly Supervised Video Anomaly Detection},
  year = {2026},
  isbn = {9798400722134},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  url = {https://doi.org/10.1145/3767308.3836181},
  doi = {10.1145/3767308.3836181},
  abstract = {Weakly Supervised Video Anomaly Detection (WS-VAD) increasingly relies on audio-visual integration to resolve visual ambiguities. However, real-world surveillance suffers from inherent temporal asynchrony and noise-induced modality corruption. Existing methods often fail to explicitly measure modality reliability, leading to a blind fusion of compromised data that inevitably degrades detection performance. To address these intertwined challenges, we propose the Deep Evidential Audio-Visual Learning (DEAL) framework. First, a State Space Model-based Feature Extraction and Alignment (FEA) module employs a novel cross-modal parameter exchange strategy to dynamically resolve temporal misalignment. Second, a Bi-Branch Deep-Evidential Fuser (BDF) utilizes Evidential Neural Networks to quantify epistemic uncertainty, enabling adaptive feature re-weighting. Finally, a Joint-Modal Mutual Learning (JML) strategy is integrated to optimize feature manifolds and calibrate model overconfidence. Extensive experiments on the challenging XD-Violence dataset demonstrate that DEAL effectively suppresses misleading noise and achieves robust semantic alignment without explicit timestamp supervision. By systematically eradicating blind fusion through explicit uncertainty modeling, DEAL significantly outperforms state-of-the-art methods, providing a highly robust and unified paradigm for real-world multimodal anomaly detection.},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  pages = {15861–15870},
  numpages = {10},
  keywords = {video anomaly detection, audio-visual learning, evidential deep learning, uncertainty estimation},
  location = {Rio de Janeiro, Brazil},
  series = {MM '26}
}
```

## Acknowledgments

We thank the authors of [UR-DMU](https://github.com/henrryzh1/UR-DMU) and [BN-WVAD](https://github.com/cool-xuan/BN-WVAD) for their implementations and the XD-Violence authors for releasing the dataset and features.
