import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from segearth_segmentor import SegEarthSegmentation
from scipy.io import *

def rsshow(I, scale=0.005):
    low, high = np.quantile(I, [scale, 1-scale])
    I[I > high] = high
    I[I < low] = low
    I = (I-low)/(high-low)
    return I

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
def generate_classification_report(predicted_labels, true_labels):
    overall_accuracy = accuracy_score(true_labels, predicted_labels)
    overall_precision = precision_score(true_labels, predicted_labels, average='weighted')
    overall_recall = recall_score(true_labels, predicted_labels, average='weighted')
    overall_f1 = f1_score(true_labels, predicted_labels, average='weighted')

    class_report = classification_report(true_labels, predicted_labels, output_dict=True)

    report_df = pd.DataFrame(class_report).transpose()


    summary_data = {
        'overall_accuracy': overall_accuracy,
        'overall_precision': overall_precision,
        'overall_recall': overall_recall,
        'overall_f1': overall_f1
    }
    summary_df = pd.DataFrame([summary_data], index=['Summary'])


    overall_df = pd.concat([report_df, summary_df])

    cm = confusion_matrix(true_labels, predicted_labels)

    return overall_df


img = Image.open('/home/pl/HSITask/UnsupervisedHSIClassification/Baselines/SegEarth-OV/demo/oem_koeln_50.tif')

img = np.array(img)


name_list = ["farmland", "soil", "road", "buildings", "water,river,lake", "vegetation"]


img_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),

])(img)

img_tensor = img_tensor.unsqueeze(0).to('cuda')

model = SegEarthSegmentation(
    clip_type='CLIP',
    vit_type='ViT-B/16',
    model_type='SegEarth',
    ignore_residual=True,
    feature_up=True,
    feature_up_cfg=dict(
        model_name='jbu_one',
        model_path='simfeatup_dev/weights/xclip_jbu_one_million_aid.ckpt'),
    cls_token_lambda=-0.3,
    name_path=name_list,
    prob_thd=0.1,
)

seg_pred = model.predict(img_tensor, data_samples=None)
seg_pred = seg_pred.data.cpu().numpy().squeeze(0)


fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(img)
ax[0].axis('off')
ax[1].imshow(seg_pred, cmap='viridis')
ax[1].axis('off')


plt.savefig('seg_pred.png', bbox_inches='tight')
