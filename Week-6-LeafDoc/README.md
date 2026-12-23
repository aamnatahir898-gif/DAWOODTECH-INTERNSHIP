# LeafDoc: Plant Disease Detection from Leaf Images

LeafDoc takes a photo of a single leaf and suggests the likely crop disease, with a confidence score and a Grad-CAM heatmap showing where the model looked. When the model is not confident enough, the app shows a warning and lists the most likely possibilities for an expert to verify.

**Status: research prototype.** The model is strong on lab photos (PlantVillage, about 99%). On field-style photos (PlantDoc) it reaches about 68%, which is a large improvement over the original model, but it did not reach the 90% answered-accuracy target needed for reliable use. The app is therefore labelled as a prototype and shows a field warning on every result.

---

## Problem

Farmers often recognise crop diseases only after a large part of the crop is already damaged. A quick, free check on a phone could help them act earlier. LeafDoc gives a likely diagnosis and simple treatment and prevention advice, and it is designed to be honest when it is not sure.

## Datasets

### PlantVillage (training and lab evaluation)

Color images: **54,305 leaf images across 38 classes** from 14 crops, including healthy and diseased leaves.

- **Class imbalance:** the largest class has about 36 times more images than the smallest.
- **Near-duplicates:** many photos are close copies of the same leaf, so the split is made by group (see below).

**Split.** Near-duplicates were grouped with a perceptual hash (pHash, Hamming distance of 4 or less), computed on each image and its horizontal flip. Each group was assigned to one split as a whole.

| Split | Images |
|---|---|
| Train | 38,013 (70%) |
| Validation | 8,154 (15%) |
| Test | 8,138 (15%) |

Leakage check: 52,329 groups, **0 groups appear in more than one split.**

**Not covered by this split:** near-duplicates across different classes, and rotated copies.

### PlantDoc (external, field-style evaluation)

PlantDoc contains photos taken in real conditions: mixed backgrounds, varied lighting, whole plants, and some stock-style images. We used it as an external test of field generalisation.

- **16 folders** were mapped to PlantVillage classes. Only folders with a clear disease name were used. Generic folders such as "Tomato leaf" were not used, because their disease is unknown.
- **Manual review:** 10 images were excluded after review. These were infographics, text slides and watermarked stock photos, which are not valid leaf inputs. The excluded list is saved in `reports/removed_images.csv`.
- **Near-duplicate grouping:** PlantDoc images were grouped with the same pHash method and split by group, so the same leaf does not appear in two splits.
- Final split: fit [910] / validation [305] / test [303] images, stratified by class.

## Approach

**1. Baseline: small CNN from scratch.** Four convolution blocks, global average pooling and a linear classifier (about 0.4M parameters).

**2. Transfer learning on lab data.** EfficientNet-B0 (ImageNet pretrained, via timm) in two stages: the classifier head first, then the full network at a lower learning rate, with early stopping.

**3. Field adaptation.** The lab-trained EfficientNet-B0 was fine-tuned on the PlantDoc fit split. Each epoch mixed PlantDoc images with an equal number of PlantVillage images, to limit forgetting. The best epoch was chosen on validation data.

**4. Field model comparison.** Models were trained from ImageNet weights on the same mixed data, with class-balanced sampling and stronger augmentation (crop, flips, rotation, colour jitter, grayscale, blur). Selection used PlantDoc **validation** accuracy, with a penalty if PlantVillage validation accuracy fell below 95%. The test sets were used only for reporting.

- Runs compared: EfficientNet-B0 and ConvNeXt-Tiny, with no extra preprocessing.
- The selected model is **ConvNeXt-Tiny** (validation-selected, 15 epochs, backbone learning rate 1e-4).

**5. Confidence and "Not sure".** Probabilities are calibrated with temperature scaling (T = 1.034), fitted on PlantDoc validation data. The app shows "Not sure" below the confidence threshold. The threshold is chosen on validation data, as the lowest value that reaches the 90% answered-accuracy target. For the selected model, **no threshold reached this target on validation**, so the app uses a fallback threshold of 0.99 and shows the field warning.

**6. Explainability.** Grad-CAM heatmaps (on the last ConvNeXt stage) show which regions influenced the prediction.

**7. Reliability gate.** A model is marked *reliable* only if all of these hold: the threshold meets the 90% target on validation, at least 100 validation images are answered at that threshold, PlantVillage validation accuracy stays above 95%, and the PlantDoc test accuracy on answered images also meets the target. The selected model **does not pass** this gate.

## Results

### 1. Lab evaluation (PlantVillage)

| Model | Test accuracy | Test macro F1 | Notes |
|---|---|---|---|
| Scratch CNN | 0.9902 | 0.9877 | full test split (8,138 images) |
| EfficientNet-B0 (original lab model) | 0.9973 | 0.9950 | full test split (8,138 images) |
| ConvNeXt-Tiny (deployed, v3) | 0.990 | – | 1,000-image test sample |

### 2. Field evaluation (PlantDoc test, 303 images)

| Model | PlantDoc test accuracy | PlantDoc macro F1 | PlantVillage test (sample) |
|---|---|---|---|
| **ConvNeXt-Tiny, v3 (deployed)** | **0.6800** | **0.5677** | **0.990** |

Field accuracy improved from 18.8% (original) to 45.4% (v2 adaptation) to **68.0%** (ConvNeXt-Tiny, v3). PlantVillage accuracy stayed at about 99%.

### 3. Confidence on field photos (deployed model)

| Metric | Value |
|---|---|
| Threshold chosen on validation (90% target) | not reached (fallback 0.99 used) |
| Photos answered on field test | 0.0% |
| Reliability gate | **not passed** |

Because no threshold met the target, the deployed app does not give confident answers on field photos. For most images it shows "Not sure" and lists the most likely possibilities with a warning. This is the intended safe behaviour until more field data is available.

### 4. Earlier threshold result (v2 adapted EfficientNet-B0)

At threshold 0.89, 10.5% of field photos were answered with 71.9% accuracy, which is below the 90% target. Accuracy by confidence bucket was also not monotonic, so high confidence did not reliably mean a correct answer on field photos.

## Limitations

- **Not validated for field use.** The reliability gate was not passed, so the app is a research prototype.
- **Small, noisy field test.** PlantDoc has 303 test images. The 95% confidence interval on the overall field accuracy is about ±5 points, and per-class numbers rest on as few as 9 to 20 images.
- **Threshold is unstable on field data.** The validation set is small, so there are few answered samples at high thresholds. This is why the 90% target could not be confirmed.
- **Dataset quality.** Some PlantDoc images are infographics, text slides or watermarked photos. Only 10 were excluded, and some remaining images may still be of poor quality. Some test errors may be label or data problems.
- **No "not a leaf" check.** A non-leaf photo can still get an answer. A CLIP-based gate is planned.
- **Leaf focus is not measured numerically.** Grad-CAM heatmaps were checked visually, and some focus on glare, soil or the background.
- **Duplicate checks are partial.** Rotated copies and near-duplicates across classes are not covered.
- **Advice is not expert-reviewed.** Treatment and prevention text must be checked by an agronomist before real use, and dose must follow the product label.
- **Not a substitute for an expert.** For serious or spreading disease, consult a local agriculture extension officer.
- **Free hosting.** The Hugging Face Space may take time to wake up after inactivity.

## Future work

- Collect 200 to 300 real phone photos from nurseries or fields as a separate test set, and calibrate the threshold on that data. This is the most important next step.
- Add a not-a-leaf gate (CLIP zero-shot or an out-of-distribution negative set) and report its false-accept rate.
- Test whether colour and contrast preprocessing (CLAHE, stain normalisation) improves field accuracy, and report the result either way.
- Measure Grad-CAM leaf focus with a leaf-mask score.
- Extend duplicate checks to rotated copies and across classes.
- Get treatment advice reviewed by an agronomist, and add Urdu text for all classes.

## Project structure

```
leafdoc/
├── app.py                          
├── requirements.txt
├── artifacts/
│   ├── leafdoc_v3_best.pt          
│   ├── class_names.json            
│   └── confidence_config.json      
├── data/
│   └── advice.json                
├── reports/                      
│── LeafDoc_v3.ipynb             
└── README.md
```

## How to run

**Run the app locally**

```bash
git clone [GitHub link]
cd leafdoc
pip install -r requirements.txt
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

**Reproduce the results**

1. `notebooks/LeafDoc_Training.ipynb`: lab model and lab evaluation (Colab, T4 GPU). Place the PlantVillage zip in `MyDrive/LeafDoc/raw/`.
2. `notebooks/LeafDoc_v2.ipynb`: field adaptation of the EfficientNet-B0 model.
3. `notebooks/LeafDoc_v3.ipynb`: PlantDoc cleaning, near-duplicate split, preprocessing options and the three-model comparison. The deployed model comes from this notebook.

Each step caches its outputs on Google Drive, so a re-run is fast. A new Colab session re-extracts the PlantVillage images to local disk automatically.

## Requirements

- Python 3.10 or newer
- PyTorch, torchvision, timm
- grad-cam (imported as `pytorch_grad_cam`)
- Streamlit, Pillow, NumPy, pandas

See `requirements.txt` for versions.

## Acknowledgements

- PlantVillage dataset (color images), used under its original license.
- PlantDoc dataset, used for external field evaluation under its original license.
- timm (PyTorch Image Models) for the model architectures and pretrained weights.
- grad-cam for the Grad-CAM implementation.