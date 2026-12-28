# Labor Pain Detection

Code for automatic labor pain intensity assessment from facial images and videos, using ResNet-34 (image-based) and R(2+1)D-18 (video-based) models with a weighted ordinal regression objective.

## Method

Both models are initialized from standard pretrained backbones, with the final fully-connected layer replaced by a 4-class classifier corresponding to pain intensity levels 0-3.

The training objective combines two terms:

```
Loss = CrossEntropyLoss + WeightedOrdinalRegressionLoss
```

- **CrossEntropyLoss** with inverse-frequency class weights computed from the training split.
- **WeightedOrdinalRegressionLoss**: computes the expected pain score from the softmax probabilities and penalizes its L2 distance to the true ordinal label, weighted by the same class weights. This exploits the ordered nature of pain intensity levels.

Evaluation follows a **subject-independent k-fold cross-validation** protocol: folds are split at the subject level, so no subject appears in both the training and test set of the same fold. The split can be repeated with different random seeds.

## Installation

Requires Python 3.8+ and a CUDA-capable GPU (recommended).

```bash
pip install -r requirements.txt
```

For GPU training, install PyTorch with CUDA support following the instructions at [pytorch.org](https://pytorch.org/).

## Data Format

The code reads plain-text label files with one sample per line:

```
/path/to/image_or_video.ext label
```

where `label` is an integer pain intensity level (0-3). Samples belonging to the same subject are stored in a directory named by the subject identifier; the directory name is used to group samples for the subject-independent split.

The dataset itself is not included in this repository.

## Usage

### 1. Subject-independent fold split

```bash
python preprocess/split_by_subject.py \
    --labels /path/to/labels.txt \
    --out_dir /path/to/splits \
    --folds 6 \
    --seed <seed>
```

This writes `train_{i}.txt` and `test_{i}.txt` for each fold under `--out_dir`.

### 2. Train ResNet-34 (image-based)

```bash
python train/ResNet_34_train.py \
    --label_file /path/to/splits/train_0.txt \
    --root_dir /path/to/images \
    --save_dir /path/to/checkpoints
```

### 3. Train R(2+1)D-18 (video-based)

```bash
python "train/R(2+1)D-18_train.py" \
    --label_file /path/to/splits/train_0.txt \
    --root_dir /path/to/videos \
    --save_dir /path/to/checkpoints
```

Run once per fold (and per seed, if repeating the split). All hyperparameters (batch size, epochs, learning rate, number of frames, etc.) are exposed as command-line arguments; see `--help` for the full list. Checkpoints and a training log are written to `--save_dir`.

### Preprocessing

Images and video frames are resized to 128x171, center-cropped to 112x112, and normalized with mean 0.45 and std 0.225 per channel. Videos are represented by 16 uniformly sampled frames.

## Repository Structure

```
├── preprocess/
│   └── split_by_subject.py     # Subject-independent k-fold split
├── train/
│   ├── ResNet_34_train.py      # Image-based training
│   └── R(2+1)D-18_train.py     # Video-based training
├── requirements.txt
└── README.md
```

## References

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.
- Tran, D., Wang, H., Torresani, L., Ray, J., LeCun, Y., & Paluri, M. (2018). A closer look at spatiotemporal convolutions for action recognition. CVPR.

## License

This project is for research purposes. Please contact the authors for licensing information.
