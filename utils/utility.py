import os
import re
import numpy as np
from scipy.ndimage import label

def safe_path_part(value, default='unknown'):
    if value is None:
        value = default
    value = str(value).strip()
    if not value:
        value = default
    return value.replace(os.sep, '_').replace('/', '_').replace('\\', '_')

def build_run_output_dir(args, hyperseg_name=None, test_name=None, create=True):
    output_dir = getattr(args, 'output_dir', None)
    if output_dir:
        if create:
            os.makedirs(output_dir, exist_ok=True)
        return output_dir

    output_root = getattr(args, 'output_root', 'outputs')
    data_name = safe_path_part(getattr(args, 'data_name', None), 'unknown_dataset')
    test_name = safe_path_part(test_name or getattr(args, 'test_name', None), 'manual')
    hyperseg_name = safe_path_part(hyperseg_name or getattr(args, 'hyperseg_name', None), 'hyperseg')
    output_dir = os.path.join(output_root, data_name, test_name, hyperseg_name)
    args.output_dir = output_dir
    if create:
        os.makedirs(output_dir, exist_ok=True)
    return output_dir

def rsshow(I, scale=0.005):
    low, high = np.quantile(I, [scale, 1 - scale])
    I[I > high] = high
    I[I < low] = low
    I = (I - low) / (high - low)
    return I


def keep_largest_region(mask):


    labeled_mask, num_features = label(mask)

    if num_features == 0:
        return np.zeros_like(mask, dtype=np.uint8)


    region_sizes = np.bincount(labeled_mask.ravel())
    region_sizes[0] = 0


    largest_region_label = region_sizes.argmax()


    largest_region_mask = (labeled_mask == largest_region_label).astype(np.uint8)

    return largest_region_mask
