# Does a wider decoder segment better when the encoder stays the same?

Ashok Yarra. Five-class semantic segmentation of background, person, car, chair and clock.

## What the notebook investigates

`Ashok-decoder-capacity.ipynb` trains a U-Net with an EfficientNet-B0 encoder (ImageNet weights from torchvision) in three versions that differ in one number only, the decoder width. The narrow, medium and wide arms share the split, the three seeds, the order and crops of the training pictures for each seed, the loss (cross-entropy plus soft Dice), the optimiser (AdamW with a polynomial learning-rate decay), the number of updates and the scoring. The question is how much held-out IoU the extra decoder capacity buys and for which classes. A pretrained torchvision DeepLabV3 with a ResNet-50 backbone is scored on the same test images as a reference.

Result of the saved run: test four-class mean IoU 53.2 (SD 1.9) for narrow, 53.5 (SD 1.7) for medium and 54.9 (SD 1.1) for wide, over three seeds. Validation chose the narrow arm by 0.04 points. Wide minus narrow is +1.70 points with a bootstrap interval of -1.20 to +4.81, so the gain is not resolved.

## Files in this folder

`Ashok-decoder-capacity.ipynb` is the whole study. `capdata.py`, `capeval.py` and `capmodel.py` are the three modules the notebook writes with `%%writefile` and then imports. They are included so the inference function can be read and used without opening the notebook, and the notebook overwrites them with identical content when it runs. `gemini/` holds the generated test pictures and `gemini/prompts.txt` the prompts I used for them. `Gemini-images.zip` is the same set in one file for uploading to Colab. `requirements.txt` lists the packages the code imports.

## Where the data goes

The notebook looks for the course archive `RMDS_segmentation_dataset_semA_2026.zip` in the working folder, which is `/content` on Colab. An already extracted copy with `annotations.json` and the images also works. If neither is found on Colab, an upload dialog opens. Outside Colab the notebook stops with a message that says what is missing. The generated pictures are found the same way, as a `gemini` folder or as `Gemini-images.zip`.

## Running on Colab

1. Open the notebook in Colab and choose a T4 GPU under Runtime, Change runtime type.
2. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to the file panel, or wait for the upload dialogs.
3. Choose Runtime, Run all.
4. When the last cell finishes, the browser downloads `decoder_width_evidence.zip`.

The first code cell holds one switch, `START_CLEAN`. It is `True` by default, which deletes the `evidence` and `weights` folders and the evidence zip of an earlier session so that every output comes from the current run. After a disconnect it can be set to `False`. Finished training runs are then reused, but only when the settings digest stored with them equals the current one, and their saved epoch logs are printed again in full.

## Run order

The cells are meant to run from top to bottom: the switch and the three module cells, settings and environment, reading the annotations, the near-copy screen and the split, the look at the training split, the three arms with their parameter counts, the timing pilot, training, curves, selection on validation, test scoring, the bootstrap and the facts for the discussion, the reference model, the generated pictures, and packaging.

## Runtime

The expected runtime is printed by the timing cell. It trains each arm for a few updates, times one validation pass and projects the minutes for all runs against the budget in the settings. If the projection is over the budget, lower `epochs` or `steps_per_epoch` in `StudyConfig` (top of the first module cell) before continuing.

The saved run used a Tesla T4 on Colab: the timing cell projected 87.7 minutes, the training cell took 91.6 minutes and the whole session took 93.1 minutes.

## What the run writes

All outputs go to `evidence/`, and the last cell zips that folder.

`config.json` holds every setting and its digest. `environment.json` holds the Python and package versions and the GPU name. `timing_pilot.json` holds the measured seconds per update and the projected minutes.

`manifests/split_image_ids.json` lists the image IDs of the training, validation and test splits.

`runs/<arm>_seed<seed>/history.json` is the epoch log of one run with its settings digest. `val_confusion.npy` and `test_confusion.npy` in the same folder are the per-image 5x5 pixel confusion matrices at the original image sizes, for the best validation epoch. `runs/reference_test_confusion.npy` is the same for the reference model.

`selection.json` records the selection rule, the chosen arm and seed, the validation means and the validation clock support. `selected_model.pt` is the checkpoint of the selected model.

`tables/` holds every table shown in the notebook as CSV: the category audit, the closest picture pairs, the per-split class table, the class balance and object footprint of the training split, the crop check, the arm parameters, the timing pilot, validation and test scores by run and by arm, the bootstrap contrasts, the per-image gains, the reference model scores and the predicted class shares of the generated pictures.

`figures/` holds every figure as PNG.

`generated_images/` holds, for each generated picture, a label map (`<name>_labels.png`, values 0 to 4) and an overlay with a class legend (`<name>_overlay.png`).

## Segmenting a new image

After a run, or after unpacking `decoder_width_evidence.zip` next to the three module files, any picture can be segmented like this:

```python
import torch
import capdata, capeval, capmodel

cfg = capdata.StudyConfig()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, info = capmodel.load_weights("evidence/selected_model.pt", device)
labels = capeval.segment_image("my_photo.jpg", model, cfg, device, "my_predictions")
```

`segment_image` applies the evaluation transform, returns a label map with the height and width of the original picture, and saves `my_photo_labels.png` and `my_photo_overlay.png` in the output folder. The labels are 0 background, 1 person, 2 car, 3 chair and 4 clock.
