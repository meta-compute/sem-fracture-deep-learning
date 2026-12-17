# SEM images and manifests

Alessandro Campari (2025), [SEM Image dataset](https://zenodo.org/records/15510590), DOI 10.5281/zenodo.15510590. The inherited [notice](Licence.txt) identifies CC BY 4.0. Retain attribution and identify changes when redistributing. The 609 generated images are derivatives.

Each row resolves as `data/<label>/<filename>`. Preserve case. The checkout includes the three image folders. To restore from the source distribution, extract the originals into these class folders and retain the repository manifests. Labels.csv includes one desktop.ini metadata entry excluded by the PNG filter. Use dataset_split.csv as the analysis population.

The original ResNet-18 notebook used StratifiedGroupKFold with seven folds, shuffle enabled and random_state 42 on PNG rows in label-file order. Remove the last underscore and image number to obtain the group. Use validation fold 0, test fold 1 and the rest for training. The working notebook reads the frozen split directly.

The augmented manifest preserves every original row and adds only Mixed training views in Mixed/augmented. The generator distributes 609 views over 102 images, rotates by 90, 180 or 270 degrees, flips each axis independently and adjusts contrast and brightness by factors in [0.9, 1.1]. To regenerate in a separate copy containing only original images and the original split, use `python augmentation.py --data-dir /path/to/copy --seed 42`. Existing outputs are protected. Use the stored views for the comparison.
