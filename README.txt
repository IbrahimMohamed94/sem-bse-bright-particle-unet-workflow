Bright-particle SEM/BSE U-Net workflow
======================================

This repository contains a minimal demonstration package for a reproducible workflow to segment and quantify bright particle regions in SEM/BSE micrographs using reference-mask-guided U-Net segmentation and connected-component analysis.

The package demonstrates the workflow structure, example input data, processing scripts, and expected output organisation. It is not intended to reproduce the full training dataset or the complete validation results reported in the related research publications..

Recommended repository structure
--------------------------------

project_root/
  README.txt
  requirements.txt

  scripts/
    bright_particle_ml_step_1_preprocess_make_masks.py
    bright_particle_ml_step_2b_create_multibatch_dataset_index.py
    bright_particle_ml_step_3_create_patches.py
    bright_particle_ml_step_4_train_unet.py
    bright_particle_ml_step_5_predict_quantify_full_images.py
    bright_particle_ml_step_6_evaluate_ml_outputs.py
    bright_particle_ml_step_6b_evaluate_by_split_and_condition.py

  data_example/
    raw_images/
      2205_3h_850C__28.tif
      2205_17h_850C__28.tif

    reference_masks/
      2205_3h_850C__28_bright_mask.png
      2205_17h_850C__28_bright_mask.png

  outputs_expected/
    probability_maps/
    predicted_masks/
    overlays/
    summary_tables/
      manual_vs_ml_summary_example.csv
      predicted_image_summary_example.csv

  models/
    demo_best_model.pth   

Purpose of the demo
-------------------

The demo files show how raw SEM/BSE images, reference masks, U-Net prediction outputs, boundary overlays, and descriptor CSV files are organised. The two example images are sufficient to demonstrate the processing and output structure, but they are not sufficient to retrain the full U-Net model used in the companion research article.

Main workflow
-------------

Step 1: Preprocess raw SEM/BSE images and generate reference bright-particle masks.

Example command:

python scripts/bright_particle_ml_step_1_preprocess_make_masks.py ^
  --input_dir data_example/raw_images ^
  --output_dir data_example/processed ^
  --scale_um_per_pixel 0.1083 ^
  --bottom_crop 75 ^
  --threshold_method manual ^
  --bright_threshold 180 ^
  --threshold_operator gt ^
  --min_area_um2 0.10 ^
  --min_hole_area_um2 0.02

Step 2: Create a multi-condition dataset index from a batch configuration CSV.

The batch configuration CSV is created manually by the user. The script reads this file and creates the dataset index.

Input created manually:
  batch_config_2205_demo.csv

Output created by the script:
  ml_dataset_index_2205_demo.csv

Example command:

python scripts/bright_particle_ml_step_2b_create_multibatch_dataset_index.py ^
  --batch_config_csv data_example/batch_config_2205_demo.csv ^
  --output_csv data_example/ml_dataset_index_2205_demo.csv

Step 3: Create image and mask patches.

python scripts/bright_particle_ml_step_3_create_patches.py ^
  --dataset_index_csv data_example/ml_dataset_index_2205_demo.csv ^
  --output_dir data_example/patches ^
  --patch_size 256 ^
  --stride 128 ^
  --keep_empty_fraction 1.0 ^
  --min_bright_fraction 0.0001 ^
  --seed 42

Step 4: Train the U-Net model.

Note: the minimal two-image demo is not intended for full model training. This command is provided to document the workflow.

python scripts/bright_particle_ml_step_4_train_unet.py ^
  --patch_index_csv data_example/patches/patch_index.csv ^
  --output_dir models/demo_unet ^
  --epochs 40 ^
  --batch_size 4 ^
  --base_channels 16 ^
  --learning_rate 0.001 ^
  --num_workers 0 ^
  --device auto

Step 5: Predict full-image masks and extract descriptors.

python scripts/bright_particle_ml_step_5_predict_quantify_full_images.py ^
  --dataset_index_csv data_example/ml_dataset_index_2205_demo.csv ^
  --model_path models/demo_best_model.pth ^
  --output_dir outputs_demo/predictions ^
  --threshold 0.5 ^
  --patch_size 256 ^
  --stride 128 ^
  --scale_um_per_pixel 0.1083 ^
  --min_area_um2 0.10 ^
  --min_hole_area_um2 0.02 ^
  --closing_radius_px 1 ^
  --device auto

Step 6: Evaluate predicted masks against reference masks.

python scripts/bright_particle_ml_step_6_evaluate_ml_outputs.py ^
  --manual_vs_ml_csv outputs_demo/predictions/summary_tables/manual_vs_ml_summary.csv ^
  --output_dir outputs_demo/evaluation

Step 6B: Summarise performance by split and ageing condition.

python scripts/bright_particle_ml_step_6b_evaluate_by_split_and_condition.py ^
  --dataset_index_csv data_example/ml_dataset_index_2205_demo.csv ^
  --manual_vs_ml_csv outputs_demo/predictions/summary_tables/manual_vs_ml_summary.csv ^
  --output_dir outputs_demo/evaluation_by_split_condition

Important notes
---------------

1. The U-Net model segments bright SEM/BSE regions according to the reference masks used during training.
2. The workflow should not be interpreted as independent crystallographic phase identification.
3. Phase-level interpretation requires supporting evidence such as EDS, EBSD, XRD, or other correlative characterisation.
4. The full research dataset is not included in this minimal demo package.
5. The demo package is intended to show the reproducible method structure, file organisation, and example outputs.

Batch configuration file
------------------------

The batch configuration file is created manually. It tells the workflow where each batch is stored and which processing parameters should be used.

Minimum columns:

batch_name
raw_dir
processed_dir
material
temperature_C
aging_time_label
aging_time_h
scale_um_per_pixel
bottom_crop
bright_threshold
threshold_operator
min_area_um2
gaussian_sigma
closing_radius_px
min_hole_area_um2

Example rows:

batch_name,raw_dir,processed_dir,material,temperature_C,aging_time_label,aging_time_h,scale_um_per_pixel,bottom_crop,bright_threshold,threshold_operator,min_area_um2,gaussian_sigma,closing_radius_px,min_hole_area_um2
2205_3h_850C,data_example/raw_images/2205_3h_850C,data_example/processed/2205_3h_850C,2205 DSS,850,3 h,3,0.1083,75,180,gt,0.10,0.6,1,0.02
2205_17h_850C,data_example/raw_images/2205_17h_850C,data_example/processed/2205_17h_850C,2205 DSS,850,17 h,17,0.1083,75,190,gt,0.10,0.6,1,0.02

Expected outputs
----------------

The workflow generates:

- cropped SEM/BSE images
- CLAHE-enhanced images
- reference bright-particle masks
- U-Net probability maps
- final binary predicted masks
- boundary-overlay images
- particle-level descriptor CSV files
- image-level descriptor CSV files
- model evaluation metrics

Citation
--------

If this workflow is used, please cite the related method article and companion research article once available.
