# README file for code associated with the manuscript "Multi-scale neural networks enhance species distribution modelling across predictors and taxonomic groups"

This repository contains code and scripts for training and evaluating multi-scale and multimodal models for species distribution modeling, as well as for visualizing the data and results. Below is an overview of the key files and their purposes.

This readme file contains information on:
- Scripts
- How to run the scripts
- Requirements 

## Scripts

### Main Scripts 

- **train_model.py**: Main script to train a model
    - Command line arguments:
        - -r or --run_name: The name of the run corresponding to the directory in which the associated configuration json file is stored
        - -d or --modeldir: Path to the directory in which the model run directories are stored
    - Outputs:
        - Logs of training, validation loss and validation median AUC and run time are saved at each epoch saved in ``[modeldir]/[run_name]/logs.csv``
        - Model checkpoints are saved for the last epoch and the one obtaining the best validation median AUC saved in ``[modeldir]/[run_name]/last.pth`` and ``[modeldir]/[run_name]/best_val_auc.pth``,respectively
        - List of validation AUC for all species for the last epoch and the one obtaining the best validation median AUC saved in ``[modeldir]/[run_name]/auc_list_last.npy`` and ``[modeldir]/[run_name]/auc_list_best_val_auc.npy``, respectively
  
- **calculate_test_auc.py**: Script to calculate the Area Under the Curve (AUC) for test datasets
    - Command line arguments:
        - -r or --run_name: The name of the run corresponding to the directory in which the associated configuration json file is stored
        - -d or --modeldir: Path to the directory in which the model run directories are stored
       - -e or --epoch: Epoch of model checkpoint to calculate AUC for (options: "best" or "last", default: "best")
    - Output:
        - List of test AUC for all species for the desired epoch (best or last) saved in ``[modeldir]/[run_name]/test_auc_list_[epoch].npy``

- **calculate_gradients_features_preds.py**: Script to compute gradients, features and predictions for a set of samples for model interpretation.
    - Command line arguments:
        - -r or --run_name: The name of the run corresponding to the directory in which the associated configuration json file is stored
        - -d or --modeldir: Path to the directory in which the model run directories are stored
        - -p or --path_to_data: Path to sample data to apply script to 
        - -e or --epoch: Epoch of model checkpoint to calculate AUC for (options: "best" or "last", default: "best")
        - -l or --len_vectors: Length of vectors for each scale/modality in feature space (default: 64)
        - -n or --n_modalities_scales: Number of scales/modalities in the feature space (default: 6)
     - Outputs:
        - Features before the last classification layer (tensor of size n_samples x n_features) saved in ``[modeldir]/[run_name]/features_[epoch]_epoch.npy``
        - Predictions (tensor of size n_samples x n_species) saved in ``[modeldir]/[run_name]/pred_[epoch]_epoch.npy``
        - Gradients of the features w.r.t. the predictions (tensor of size n_samples x n_features x n_species) saved in ``[modeldir]/[run_name]/gradients_[epoch]_epoch.npy``
        - Absolute gradients times features (tensor of size n_samples x n_features x n_species) saved in ``[modeldir]/[run_name]/abs_gradients_times_feat_[epoch]_epoch.npy``
        - Absolute gradients times features aggregated by modality/scale (tensor of size n_samples x n_modalities_scales x n_species) saved in ``[modeldir]/[run_name]/agg_gradients_times_feat_[epoch]_epoch.npy``

### Data Preparation

- **data/preprocess_rasters.py**: Script to preprocess rasters for modelling (i.e., normalise and replace 0s with NaNs).
     - Command line arguments:
        - -r or --raster_dir: Path to directory containing rasters to preprocess 
        - -o or --output_dir: Path to the directory in which to save normalised rasters
        - -s or --select: Raster to select whithin directory (default: "all")
        - -n or --nan_value: Value to replace by nan in rasters (default: 0)
    - Outputs:
        - Preprocessed rasters saved in ``output_dir``


- **data/prep_infospecies_data.py**: Script for preparing species data for modeling. Hard-coded, no command line arguments.
    - Outputs:
        - CSV file with taxon_id and corresponding taxon name saved in ``data/infospecies_data/infospecies_data_prepped/taxa_names.csv``
        - CSV files with location in raster indices (x and y) and list of observed taxa (taxon_id) for training, validation and test data saved in ``data/infospecies_data/infospecies_data_prepped/data_aggregated_[train/val/test].csv``
        - CSV file with location in raster indices (x and y) and list of observed taxa (taxon_id) of 5000 location sampled on a grid (for model interpretation) saved in ``infospecies_data/infospecies_data_prepped/data_aggregated_5k_sample.csv``

- **data/prep_infospecies_taxa_info.ipynb**: Jupyter notebook for preparing taxonomic information for species.
    - Output:
        - CSV file with taxonomic information for species saved in ``infospecies_data/infospecies_data_prepped/taxa_info.csv``

### Utilities

- **utils.py**: Contains helper functions used across various scripts, such as data manipulation and file handling. 

- **Dataset.py**: Contains utilities for loading and preprocessing datasets. 

- **models.py**: Defines the neural network architectures used for species distribution modeling.

- **losses.py**: Implements custom loss functions for training the models.

### Visualization
- **plot_data.ipynb**: Jupyter notebook for visualizing input data.

- **plot_results.ipynb**: Jupyter notebook for visualizing model results and performance metrics.

## How to Run

1. Prepare the data:
    - Pre-process enivronmental raster files using ``preprocess_rasters.py``. Each group of predictors is in a separate directory, so the script should be run of each of the directories. 
        - Example: ``preprocess_rasters.py -r [path_to_bioclim/soil/rs_dir] -o normalized_rasters/sweco25/[bioclim/soil/rs]``
    - Run ``prep_infospecies_data.py`` and ``prep_infospecies_taxa_info.ipynb`` to preprocess the species data.

2. Train the model:
    - Run train_model.py with the appropriate arguments. 
        - Example: ``python train_model.py -r bioclim_15 -d models/`` will run the script to train the model defined in the configuration file ``models/bioclim_15/config.json``

3. Evaluate the model:
    - Use calculate_test_auc.py to compute AUC metrics. 
        - Example: ``python calculate_test_auc.py -r bioclim_15 -d models/ -e best`` will run the script for the model defined in the configuration file ``models/bioclim_15/config.json`` saved at the epoch with maximum validation median AUC
    - Use calculate_gradients_features_preds.py for interpretability analysis.
        - Example: ``python calculate_gradients_features_preds.py -r bioclimsoilrs_15 -d models/ -p data/data_aggregated_5k_sample.csv -e best`` will run the script for the model defined in the configuration file ``models/bioclim_15/config.json`` saved at the epoch with maximum validation median AUC and the samples in the file ``data/data_aggregated_5k_sample.csv``

4. Visualize results:
    - Use ``plot_data.ipynb`` to generate plot of the data
    - Use ``plot_results.ipynb`` to generate plots of model performance.

## Requirements
- Python 3.8 or higher
- Required Python libraries:
    - argparse
    - os
    - pandas
    - numpy
    - matplotlib
    - geopandas
    - torch
    - torcheval
    - gc
    - csv 
    - time
    - tqdm

