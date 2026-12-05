import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
from .MambaHSI import MambaHSI
from .Utils import (
    build_segov, perform_segearth, RandomTransformWithRestoreTensor,
    output_metric,
)
from scipy.ndimage import zoom
from utils.utility import build_run_output_dir


def to_scalar(x):
    return float(np.asarray(x).item())

def _normalize_class_probabilities(scores):

    scores = np.asarray(scores, dtype=np.float32)
    scores = np.maximum(scores, 0.0)
    score_sums = scores.sum(axis=-1, keepdims=True)
    return scores / score_sums


def segov_classification(image, tar_image, label_list, args):
    segov = build_segov(label_list)

    logits_seg = np.zeros((image.shape[0], image.shape[1], len(np.unique(tar_image)) - 1))
    scale_list = [1, 2]
    slide_crop_list = [448, 448]
    slide_stride_list = [224, 224]


    for scale, slide_crop, slide_stride in zip(scale_list, slide_crop_list, slide_stride_list):
        image_resized = zoom(image, (scale, scale, 1), order=3)
        segov.slide_crop = slide_crop
        segov.slide_stride = slide_stride
        _, logits_seg_ = perform_segearth(segov, image_resized)
        logits_seg_ = zoom(logits_seg_.astype(np.float32), (1/scale, 1/scale, 1), order=3)
        logits_seg += logits_seg_ / len(scale_list)
    pre_seg = logits_seg.argmax(-1) + 1


    return pre_seg, logits_seg


def load_dsnet_pseudo_labels(
    image_shape,
    label_list,
    args,
    output_dir,
):


    dsnet_output_dir = args.dsnet_output_dir
    probabilities_path = os.path.join(dsnet_output_dir, "dsnet_probabilities.npy")
    probabilities = np.asarray(np.load(probabilities_path), dtype=np.float32)
    probability_sums = probabilities.sum(axis=-1, keepdims=True)
    probabilities /= probability_sums


    pseudo_labels = probabilities.argmax(axis=-1).astype(np.uint16) + 1


    confidence = probabilities.max(axis=-1).astype(np.float32)


    np.save(os.path.join(output_dir, "dsnet_pseudo_labels.npy"), pseudo_labels)
    np.save(os.path.join(output_dir, "dsnet_confidence.npy"), confidence)


    print(
        f"[HyperSeg31] loaded DSNet probabilities from {probabilities_path}; "
        f"confidence min/mean/max={confidence.min():.4f}/"
        f"{confidence.mean():.4f}/{confidence.max():.4f}"
    )
    return pseudo_labels, confidence, probabilities


def build_soft_consensus_targets(
    segov_probabilities,
    dsnet_probabilities,
    agreement_mask,
    dsnet_beta=0.5,
    temperature=1.5,
):

    segov_probabilities = np.asarray(segov_probabilities, dtype=np.float32)
    dsnet_probabilities = np.asarray(dsnet_probabilities, dtype=np.float32)
    agreement_mask = np.asarray(agreement_mask, dtype=bool)

    eps = np.float32(1e-8)
    segov_probabilities = np.maximum(segov_probabilities, 0.0)
    dsnet_probabilities = np.maximum(dsnet_probabilities, 0.0)
    segov_sums = segov_probabilities.sum(axis=-1, keepdims=True)
    dsnet_sums = dsnet_probabilities.sum(axis=-1, keepdims=True)
    segov_probabilities = segov_probabilities / segov_sums
    dsnet_probabilities = dsnet_probabilities / dsnet_sums

    fused_log_probabilities = (
        (1.0 - dsnet_beta) * np.log(np.maximum(segov_probabilities, eps))
        + dsnet_beta * np.log(np.maximum(dsnet_probabilities, eps))
    ) / temperature
    fused_log_probabilities -= fused_log_probabilities.max(
        axis=-1, keepdims=True
    )
    fused_probabilities = np.exp(fused_log_probabilities)
    fused_probabilities /= fused_probabilities.sum(axis=-1, keepdims=True)

    targets = np.zeros_like(fused_probabilities, dtype=np.float32)
    targets[agreement_mask] = fused_probabilities[agreement_mask]
    return targets


def build_overlap_inference_positions(height, width, patch_size, stride):

    def axis_starts(length):
        if length <= patch_size:
            return [0]

        last_start = length - patch_size
        starts = list(range(0, last_start + 1, stride))
        if starts[-1] != last_start:
            starts.append(last_start)
        return starts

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


def build_models(band, class_num, args, extra_params, patches_per_iteration):
    model_main = MambaHSI(in_channels=band, num_classes=class_num, hidden_dim=16)
    model_main.cuda()


    trainable_params = list(model_main.parameters())
    trainable_params += list(extra_params)

    optimizer_main = optim.Adam(trainable_params, lr=args.learning_rate,
                                betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)


    total_iters = args.epoches * args.iterations * patches_per_iteration
    scheduler_main = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_main, T_max=total_iters, eta_min=args.eta_min
    )

    return model_main, optimizer_main, scheduler_main

def sampling_random_samples(pesudo_label, pesudo_logits, sample_weight, sample_num):
    y_random_samples = np.zeros_like(pesudo_logits)
    lw_random_samples = np.zeros_like(pesudo_label).astype(np.float32)

    random_samples_positions = []
    p = 1

    for t in np.unique(pesudo_label[pesudo_label > 0]):
        positions = np.vstack(np.where(pesudo_label == t)).T
        sample_weight_ = sample_weight[positions[:, 0], positions[:, 1]].astype(np.float64) ** p
        if sample_weight_.max() == 0:
            sample_weight_ = np.ones(len(sample_weight_)) / len(sample_weight_)
        else:
            sample_weight_ = sample_weight_ / sample_weight_.sum()

        ind = np.random.choice(range(len(positions)), sample_num, p=sample_weight_)
        sample_positions = positions[ind]
        random_samples_positions.append(sample_positions)
    random_samples_positions = np.concatenate(random_samples_positions, axis=0)


    y_random_samples[random_samples_positions[:, 0], random_samples_positions[:, 1]] = \
        pesudo_logits[random_samples_positions[:, 0], random_samples_positions[:, 1]]
    lw_random_samples[random_samples_positions[:, 0], random_samples_positions[:, 1]] = 1


    y_random_samples = torch.from_numpy(y_random_samples)
    lw_random_samples = torch.from_numpy(lw_random_samples)


    return y_random_samples, lw_random_samples


def hyperseg_classification(image, image_hsi, label_list, tar_image, patch_positions, args, wavelengths=None):

    output_dir = build_run_output_dir(args, __name__.split('.')[-1])
    pre_seg, logits_seg = segov_classification(image, tar_image, label_list, args)
    logits_seg = _normalize_class_probabilities(logits_seg)
    from .mln import initialize_mln, compute_mln_loss

    posterior, mln_context = initialize_mln(
        image_hsi, label_list, wavelengths, args
    )


    (
        dsnet_pseudo_label,
        dsnet_confidence,
        dsnet_probabilities,
    ) = load_dsnet_pseudo_labels(
        image_hsi.shape,
        label_list,
        args,
        output_dir,
    )

    logits_sorted = np.sort(logits_seg, axis=-1)
    BvSB_seg = logits_sorted[..., -1] - logits_sorted[..., -2]

    agreement_mask = pre_seg == dsnet_pseudo_label
    pseudo_label_source = np.where(agreement_mask, pre_seg, 0)
    consensus_temperature = args.consensus_temperature
    dsnet_beta = args.consensus_dsnet_beta
    pseudo_logits_source = build_soft_consensus_targets(
        logits_seg, dsnet_probabilities, agreement_mask,
        dsnet_beta=dsnet_beta, temperature=consensus_temperature,
    )
    segov_margin = np.maximum(BvSB_seg.astype(np.float64), 0.0)
    segov_confidence = np.zeros_like(segov_margin, dtype=np.float64)
    for class_id in np.unique(pseudo_label_source[pseudo_label_source > 0]):
        class_mask = agreement_mask & (pseudo_label_source == class_id)
        class_margin = segov_margin[class_mask]
        scale = max(float(np.percentile(class_margin, 95)), 1e-12)
        segov_confidence[class_mask] = np.clip(class_margin / scale, 0.0, 1.0)
    joint_confidence = (
        np.power(np.clip(dsnet_confidence, 0.0, 1.0), dsnet_beta)
        * np.power(segov_confidence, 1.0 - dsnet_beta)
    )
    pseudo_sample_weight = np.zeros_like(joint_confidence, dtype=np.float64)
    uniform_ratio = args.consensus_uniform_ratio
    for class_id in np.unique(pseudo_label_source[pseudo_label_source > 0]):
        class_mask = agreement_mask & (pseudo_label_source == class_id)
        class_size = int(class_mask.sum())
        class_joint = joint_confidence[class_mask]
        joint_sum = float(class_joint.sum())
        uniform_prob = np.full(class_size, 1.0 / class_size, dtype=np.float64)
        conf_prob = (class_joint / joint_sum) if joint_sum > 0 else uniform_prob
        pseudo_sample_weight[class_mask] = (
            uniform_ratio * uniform_prob + (1.0 - uniform_ratio) * conf_prob
        )
    print(
        f'[Consensus] kept {int(agreement_mask.sum())}/{agreement_mask.size} '
        'agreement pixels; target=soft.'
    )
    dsnet_highconf_threshold = 0.95
    dsnet_highconf_mask = (dsnet_confidence > dsnet_highconf_threshold) & (~agreement_mask)
    dsnet_highconf_pseudo_label = np.where(dsnet_highconf_mask, dsnet_pseudo_label, 0)
    dsnet_highconf_pseudo_logits = np.zeros_like(logits_seg, dtype=np.float32)
    highconf_rows, highconf_cols = np.where(dsnet_highconf_mask)
    dsnet_highconf_pseudo_logits[highconf_rows, highconf_cols] = \
        dsnet_probabilities[highconf_rows, highconf_cols]
    dsnet_highconf_sample_weight = dsnet_confidence * dsnet_highconf_mask.astype(np.float64)
    del dsnet_probabilities


    x_main = torch.from_numpy(image_hsi).permute(2, 0, 1).unsqueeze(0).float().cuda()
    class_num, sample_num, warmup_epochs = len(label_list), args.samples, args.warmup_epoches


    posterior_parameters = posterior.parameters()
    model_main, optimizer_main, scheduler_main = \
        build_models(
            image_hsi.shape[-1], class_num, args,
            extra_params=posterior_parameters,
            patches_per_iteration=len(patch_positions),
        )
    criterion_ce = nn.CrossEntropyLoss(reduction='none')


    augmentor_weak = RandomTransformWithRestoreTensor(add_noise_ratio=0.1, mask_pixel_ratio=0.0)

    OA_main_epoches, AA_main_epoches, Kappa_main_epoches = [], [], []
    pbar = tqdm(range(args.epoches))


    mln_start_epoch = int(warmup_epochs)
    if mln_start_epoch >= int(args.epoches):
        print(
            f"[MLN schedule] warmup={mln_start_epoch}: MLN is disabled "
            f"for all {args.epoches} epochs."
        )
    else:
        print(
            f"[MLN schedule] warmup={mln_start_epoch}: MLN starts at "
            f"epoch {mln_start_epoch + 1}."
        )
    for epoch in pbar:
        model_main.train()
        posterior.train()


        pesudo_label = pseudo_label_source
        pesudo_logits = pseudo_logits_source
        sample_weight = pseudo_sample_weight


        for iter in range(args.iterations):
            y_random_samples_weak, lw_random_samples_weak = \
                sampling_random_samples(pesudo_label, pesudo_logits, sample_weight, sample_num)

            if dsnet_highconf_mask.any():
                sampling_random_samples(
                    dsnet_highconf_pseudo_label,
                    dsnet_highconf_pseudo_logits,
                    dsnet_highconf_sample_weight,
                    sample_num,
                )


            patch_positions_iter = np.copy(patch_positions)
            for idx, (upper, bottom, left, right) in enumerate(patch_positions_iter):
                y_random_samples_ = y_random_samples_weak[upper:bottom, left:right].cuda()
                lw_random_samples_ = lw_random_samples_weak[upper:bottom, left:right].cuda()


                mask_random = lw_random_samples_ > 0

                x_main_ = x_main[..., upper:bottom, left:right].cuda()
                x_main_aug = augmentor_weak(x_main_)
                logits_model_main_aug, _ = model_main(x_main_aug)
                logits_model_main = augmentor_weak.restore(logits_model_main_aug)


                if mask_random.max() > 0:
                    logits_model_main_ = logits_model_main[..., mask_random][0].T

                    loss_random = criterion_ce(logits_model_main_, y_random_samples_[mask_random])

                    loss_random = (loss_random * lw_random_samples_[mask_random]).mean()
                else:
                    loss_random = 0


                mln_loss = logits_model_main.sum() * 0.0


                patch_update_index = (
                    epoch + iter * len(patch_positions_iter) + idx
                )
                mln_update_interval = args.mln_update_interval
                run_mln_update = (
                    patch_update_index % mln_update_interval == 0
                )
                if epoch >= mln_start_epoch and run_mln_update:

                    mln_loss, _, _ = compute_mln_loss(
                        mln_context, posterior, logits_model_main,
                        mask_random.bool(), upper, left, tar_image.shape[1], args,
                    )


                loss = (
                     loss_random
                     + args.mln_weight * mln_loss
                )


                optimizer_main.zero_grad()
                loss.backward()
                optimizer_main.step()
                scheduler_main.step()

        torch.cuda.empty_cache()
        model_main.eval()

        mamba_inference_stride = args.mamba_inference_stride
        if mamba_inference_stride == args.mamba_patch_size:
            inference_positions = patch_positions
        else:
            inference_positions = build_overlap_inference_positions(
                logits_seg.shape[0],
                logits_seg.shape[1],
                args.mamba_patch_size,
                mamba_inference_stride,
            )
        probability_sum = np.zeros(logits_seg.shape, dtype=np.float32)
        coverage_count = np.zeros(logits_seg.shape[:2], dtype=np.uint16)
        for upper, bottom, left, right in inference_positions:
            with torch.no_grad():
                patch_logits = model_main(x_main[..., upper:bottom, left:right])
                patch_probabilities = nn.functional.softmax(patch_logits, dim=1)
                patch_probabilities = (
                    patch_probabilities[0].permute(1, 2, 0).cpu().numpy()
                )
            probability_sum[upper:bottom, left:right] += patch_probabilities
            coverage_count[upper:bottom, left:right] += 1

        logits_model_main = (
            probability_sum
            / coverage_count[..., None].astype(np.float32)
        )
        pre_model_main = logits_model_main.argmax(-1) + 1


        torch.cuda.empty_cache()

        tar_test, pre_test = tar_image[tar_image > 0], pre_model_main[tar_image > 0]

        OA_test, AA_mean_test, Kappa_test, AA_test = output_metric(tar_test, pre_test)
        print('\nAA_test',AA_test)
        OA_main_epoches.append(OA_test)
        AA_main_epoches.append(AA_mean_test)
        Kappa_main_epoches.append(Kappa_test)


    best_epoch = np.argmax(AA_main_epoches)
    print(f'Best epoch: {best_epoch + 1}, '
        f'Best epoch: OA: {OA_main_epoches[best_epoch]}, '
          f'AA: {AA_main_epoches[best_epoch]}, '
          f'Kappa: {Kappa_main_epoches[best_epoch]}')

    results = pd.DataFrame([{
        'Best_Epoch': best_epoch + 1,
    'OA': float(to_scalar(OA_main_epoches[best_epoch])),
    'AA': float(to_scalar(AA_main_epoches[best_epoch])),
    'Kappa': float(to_scalar(Kappa_main_epoches[best_epoch])),
}])


    return results
