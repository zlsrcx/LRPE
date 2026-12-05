# Towards Explainable Zero-shot Hyperspectral Image Classification via Multi-Evidence Reasoning

**Riting Xia, Shaochuan Zhai, Hongyu Zhao, Yanqing Yao\*, Ronghao Fu, and Zhenwei Shi**

\* Corresponding author.

**Learning to Reason with Physical Evidence (LRPE)**

## Abstract

Zero-shot hyperspectral image (HSI) classification recognizes unseen land-cover categories without additional pixel-level annotations by transferring semantic knowledge from vision-language models (VLMs). However, existing methods largely rely on semantic matching and often treat VLM predictions as direct supervision, even when they are inconsistent with the measured hyperspectral response. In this article, we propose Learning to Reason with Physical Evidence (LRPE), a progressive evidence-consistency framework that verifies and regularizes semantic supervision using information intrinsic to HSI. LRPE first introduces a Physical Evidence Generator (PEG), which transfers VLM semantics to the hyperspectral domain under a spectral reconstruction objective. Predictions agreed upon by the VLM and PEG are retained as semantic-physical consensus labels. An Ecological Prior Encoder (EPE) then maps vegetation- and water-sensitive spectral indices into continuous ecological attributes. Finally, Multi-Evidence Consistency Learning (MECL) regularizes the HSI classifier with these attributes through weighted probabilistic-logic constraints. LRPE therefore progressively verifies semantic predictions using hyperspectral evidence and ecological knowledge, while requiring only the trained HSI classifier during inference. Experiments on three benchmark datasets demonstrate consistent improvements over state-of-the-art zero-shot HSI classification methods and provide more interpretable predictions.

## Framework

![Figure 2. Overview of our method](framework.jpeg)

**Figure 2.** Overview of our method. Semantic predictions are verified by Physical Evidence Generator to construct consensus supervision, while the Ecological Prior Encoder regularize the HSI classifier through Multi-Evidence Consistency Learning.

## Main Contributions

- We propose a reconstruction-constrained PEG that verifies VLM predictions in the hyperspectral domain and constructs semantic-physical consensus supervision, reducing direct reliance on noisy semantic pseudo labels.
- We develop an EPE that maps vegetation- and water-sensitive spectral indices into continuous ecological priors, enabling domain knowledge to participate in optimization without rigid label correction.
- We introduce MECL to regularize HSI-classifier probabilities with ecological priors through probabilistic logic. Experiments on three benchmark datasets demonstrate improved zero-shot classification performance and more interpretable predictions.

## Results

LRPE results reported in Tables II-IV of the paper. All values are percentages.

| Dataset | OA (%) | AA (%) | Kappa (%) |
| --- | ---: | ---: | ---: |
| Pavia Center | 91.28 | 69.58 | 87.52 |
| AeroRIT | 86.47 | 82.43 | 79.69 |
| Chikusei | 88.60 | 87.26 | 85.41 |
