import os

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['PYTHONHASHSEED'] = '42'

import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import spectral
import torch
from scipy.io import loadmat

from utils.utility import rsshow, build_run_output_dir

torch.use_deterministic_algorithms(True, warn_only=True)
warnings.filterwarnings('ignore')


def seed_everywhere(seed=42):

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def load_aerorit(patch_size=512, patch_stride=512):

    label_list = [
        'Background',
        'Buildings',
        'River or Lake',
        'Cars',
        'Grass or Trees',
        'Soil or Road',
    ]
    data_name = 'AeroRIT'
    data = spectral.open_image(
        'data/AeroRIT/Reflectance/'
        '2017-08-01_14-28-56_000011__061158-066258_radiance_fwd_proj_EmpLine.hdr'
    )
    wavelength = np.array(data.metadata['wavelength'], dtype=np.float32)
    wavelength_352 = wavelength[10:-10]
    img_ori_ = np.array(data[:, :, :])
    img_ori = img_ori_[..., 10:-10]
    label_gt = loadmat('data/AeroRIT/label_mat.mat')['data']
    mapping = np.array([0, 1, 4, 5, 2, 3])
    label_gt = mapping[label_gt]
    img_rgb = loadmat('data/AeroRIT/data_mat_rgb.mat')['data']
    img_ori = img_ori[500:500 + 1024, 100:100 + 1024 * 3]
    label_gt = label_gt[500:500 + 1024, 100:100 + 1024 * 3]
    img_rgb = img_rgb[500:500 + 1024, 100:100 + 1024 * 3]
    positions = build_patch_positions(
        *label_gt.shape, patch_size=patch_size, stride=patch_stride
    )
    label_copy = label_gt.copy()
    label_list = [label_list[int(t)] for t in np.unique(label_gt)]
    for t, tt in enumerate(np.unique(label_gt)):
        if label_gt.min() > 0:
            label_copy[label_gt == tt] = t + 1
        else:
            label_copy[label_gt == tt] = t
    if label_gt.min() == 0:
        label_list.pop(0)
    label_gt = label_copy
    return (
        data_name, img_ori, label_gt, label_list, positions, img_rgb, wavelength_352
    )


def build_patch_positions(height, width, patch_size=512, stride=512):

    if height <= 0 or width <= 0 or patch_size <= 0 or (stride <= 0):
        raise ValueError('height, width, patch_size and stride must be positive')
    if stride != patch_size:
        raise ValueError('Non-overlapping Mamba requires stride == patch_size')

    def axis_starts(length):
        return list(range(0, length, patch_size))

    return [
        (
            upper,
            min(upper + patch_size, height),
            left,
            min(left + patch_size, width),
        )
        for upper in axis_starts(height)
        for left in axis_starts(width)
    ]


def build_settings():
    project_root = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser('')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
    parser.add_argument('--eta_min', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0, help='weight_decay')
    parser.add_argument('--iterations', type=int, default=20, help='learning iterations')
    parser.add_argument('--warmup_epoches', type=int, default=10)
    parser.add_argument('--epoches', type=int, default=20, help='epoch number')
    parser.add_argument('--samples', type=int, default=500)
    parser.add_argument('--data_name', type=str, default='AeroRIT', choices=['AeroRIT'])
    parser.add_argument('--mamba_patch_size', type=int, default=512, help='Mamba training/inference patch size.')
    parser.add_argument('--mamba_stride', type=int, default=512, help='Mamba patch stride; must equal patch size (non-overlapping).')
    parser.add_argument('--mamba_inference_stride', type=int, default=None, help='Stride used only for overlapping Mamba inference. Defaults to --mamba_patch_size (non-overlapping inference).')
    parser.add_argument('--consensus_dsnet_beta', type=float, default=0.5, help='Balance between DSNet confidence and the class-normalized SegEarth top1-top2 margin when sampling consensus pixels: q=DSNet^beta*SegEarth^(1-beta). Defaults to 0.5.')
    parser.add_argument('--consensus_uniform_ratio', type=float, default=0.5, help='Uniform component used inside each consensus pseudo-label class: p(i|c)=r/N_c+(1-r)q_i/sum(q_c). Defaults to 0.5.')
    parser.add_argument('--consensus_temperature', type=float, default=1.5, help='Temperature for soft consensus targets; values above 1 expose more secondary-class uncertainty. Defaults to 1.5.')
    parser.add_argument('--dsnet_output_dir', type=str, default=os.path.join('outputs', 'AeroRIT', 'train_dsnet_segearth', 'dsnet_segearth'), help='Directory containing dsnet_probabilities.npy.')
    parser.add_argument('--output_root', type=str, default='outputs', help='Root directory for generated results. Defaults to outputs/<data_name>/<test>/<hyperseg>.')
    parser.add_argument('--mln_root', type=str, default=os.path.join(project_root, 'mln'), help='MLN rule directory; defaults to the mln directory in the repository root.')
    parser.add_argument('--mln_weight', type=float, default=100.0, help='Positive MLN loss weight; AeroRIT defaults to 100.')
    parser.add_argument('--mln_max_samples_per_patch', type=int, default=0, help='Maximum number of grounded MLN pixels per patch. 0 keeps every grounding (legacy behavior). Values such as 64 or 32 substantially reduce rule-training FLOPs.')
    parser.add_argument('--mln_update_interval', type=int, default=1, help='Evaluate the MLN loss once every N patch updates after warm-up. 1 is the legacy behavior; 2 approximately halves rule-loss calls.')
    parser.add_argument('--output_dir', type=str, default=None, help='Full output directory. Overrides output_root/<data_name>/<test>/<hyperseg> when set.')
    args = parser.parse_args()
    args.mln_root = os.path.abspath(os.path.expanduser(args.mln_root))
    if args.epoches <= 0:
        parser.error('--epoches must be positive')
    if args.iterations <= 0:
        parser.error('--iterations must be positive')
    if not 0 <= args.warmup_epoches <= args.epoches:
        parser.error('--warmup_epoches must be between 0 and --epoches')
    if args.mln_weight <= 0:
        parser.error('--mln_weight must be positive')
    if args.mln_max_samples_per_patch < 0:
        parser.error('--mln_max_samples_per_patch must be nonnegative')
    if args.mln_update_interval <= 0:
        parser.error('--mln_update_interval must be positive')
    if args.mamba_patch_size <= 0 or args.mamba_stride <= 0:
        parser.error('--mamba_patch_size and --mamba_stride must be positive')
    if args.mamba_stride != args.mamba_patch_size:
        parser.error('Non-overlapping Mamba requires --mamba_stride == --mamba_patch_size')
    if args.mamba_inference_stride is None:
        args.mamba_inference_stride = args.mamba_patch_size
    if not 0 < args.mamba_inference_stride <= args.mamba_patch_size:
        parser.error('--mamba_inference_stride must be positive and no larger than --mamba_patch_size')
    if not 0.0 <= args.consensus_dsnet_beta <= 1.0:
        parser.error('--consensus_dsnet_beta must be between 0 and 1')
    if not 0.0 <= args.consensus_uniform_ratio <= 1.0:
        parser.error('--consensus_uniform_ratio must be between 0 and 1')
    if args.consensus_temperature <= 0.0:
        parser.error('--consensus_temperature must be positive')
    args.test_name = os.path.splitext(os.path.basename(__file__))[0]
    args.hyperseg_name = 'HyperSeg'
    return args


if __name__ == '__main__':
    args = build_settings()
    if not (Path(__file__).parent / 'hyperseg/mln.py').is_file():
        raise ModuleNotFoundError(
            'The MLN implementation (hyperseg/mln.py) has not been released. '
            'Full LRPE training is unavailable until that module is provided.'
        )

    from hyperseg.HyperSeg import hyperseg_classification
    seed_everywhere(42)

    data_name, image_hsi, label_gt, label_list, positions, image, wavelengths = load_aerorit(
        args.mamba_patch_size, args.mamba_stride
    )
    args.data_name = data_name
    print(
        f'Mamba sliding windows: patch_size={args.mamba_patch_size}, '
        f'stride={args.mamba_stride}, patches={len(positions)}'
    )
    output_dir = build_run_output_dir(args)
    print(f'Output dir: {output_dir}')
    image_hsi = rsshow(image_hsi, 0.0001)
    image = rsshow(image, 0.001)
    hyperseg_classification(
        image, image_hsi, label_list, label_gt, positions, args, wavelengths=wavelengths
    )
    print('ok')
