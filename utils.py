import random
import os
import numpy as np
import pandas as pd
import torch 
import schedulefree
import json

from Dataset import InfospeciesDatasetRaster, InfospeciesDataset
from models import MultiResolutionModel, MultiResolutionPyramidModel, MultimodalModel
from losses import weighted_loss

def read_config(path_to_config):
    """
    Reads the configuration file and returns the parameters needed for model setup.

    :param path_to_config: Path to configuration file.
    :return: Various parameters from the configuration file, including paths to data files, model settings, and training hyperparameters.
    """
    
    with open(path_to_config, "r") as f:
        config = json.load(f)
    config = {k: v if v != "" else None for k,v in config.items()}

    train_data_file = config['train_data']
    val_data_file = config['val_data']
    test_data_file = config['test_data']
    species_file = config['species_file']
    item_cols = config['item_cols']
    species_col = config['species_col']
    epsg_samples = config['epsg_samples']
    covariates = config['covariates']
    patch_size = config['patch_size']
    model_dict = config['model']
    n_epochs = config['n_epochs']
    batch_size = config['batch_size']
    optimizer = config['optimizer']
    learning_rate = config['learning_rate']
    weight_decay = config['weight_decay']
    seed = config['seed']
    return train_data_file, val_data_file, test_data_file, species_file, item_cols, species_col, epsg_samples, covariates, patch_size, model_dict, n_epochs, batch_size, optimizer, learning_rate, weight_decay, seed 

def seed_everything(seed=42):
    """
    Sets the seed for reproducibility.

    :param seed: Seed value to use (default: 42).
    :return: None
    """
        
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed) # Numpy seed also used by Scikit Learn
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def data_loader_setup(data_file, raster_paths, raster_sizes, species, species_col, item_cols, epsg_samples, batch_size, shuffle, num_workers):
    """
    Sets up the data loader for the dataset.

    :param data_file: Path to the species data file.
    :param raster_paths: List of paths to raster file directories.
    :param raster_sizes: List of patch sizes for each raster group.
    :param species: List of species identifiers.
    :param species_col: Column name for species identifiers.
    :param item_cols: List of columns defining the items (samples) in the data (typically, coordinates x and y).
    :param epsg_samples: EPSG code for the coordinate system of species samples.
    :param batch_size: Batch size for the DataLoaders.
    :param shuffle: Whether to shuffle the data.
    :param num_workers: Number of worker threads for data loading.
    :return: 
        - data_loader: PyTorch DataLoader object.
        - data: Dataset object.
    """

    data = InfospeciesDatasetRaster(df_path = data_file, raster_paths = raster_paths, patch_sizes=raster_sizes, species = species, species_col=species_col, item_cols=item_cols, epsg_samples=epsg_samples)
    data_loader = torch.utils.data.DataLoader(data, shuffle=shuffle, batch_size=batch_size, num_workers=num_workers)
    return data_loader, data
    
def multimodal_model_setup(run_name, modeldir, dev, train=True, val=True, test=False, other_data=None, model=True):
    """
    Sets up data loaders and model for training, validation, and testing.

    :param run_name: Name of the model run.
    :param modeldir: Directory where model configurations are stored.
    :param dev: Device to use (e.g., "cpu" or "cuda").
    :param train: Whether to set up the training DataLoader. Default is True.
    :param val: Whether to set up the validation DataLoader. Default is True.
    :param test: Whether to set up the testing DataLoader. Default is False.
    :param other_data: Path to additional data for evaluation. Default is None. 
    :param model: Whether to set up the model. Default is True.
    :return: 
        - train_loader: DataLoader for training data, or None if train is False.
        - val_loader: DataLoader for validation data, or None if val is False.
        - test_loader: DataLoader for testing data, or None if test is False.
        - other_data_loader: DataLoader for additional data, or None if other_data is None.
        - model: The model, or None if model is False.
        - species: List of species identifiers.
        - optimizer: Optimizer for training, or None if model is False.
        - optim: Optimizer object, or None if model is False.
        - loss_fn: Loss function for training, or None if model is False.
        - species_weights: Weights for species in the loss function, or None if model is False.
        - val_loss_fn: Loss function for validation, or None if model is False.
        - n_epochs: Number of epochs for training.
    """

    # Sets up the model and data loaders based on the configuration
    path_to_config = f"{modeldir}{run_name}/config.json"
    assert os.path.exists(path_to_config)

    train_data_file, val_data_file, test_data_file, species_file, item_cols, species_col, epsg_samples, covariates, patch_size, model_dict, n_epochs, batch_size, optimizer, learning_rate, weight_decay, seed = read_config(path_to_config)
    seed_everything(seed)

    print('setting up data')
    raster_paths = [[os.path.join(root, f) for f in files] for path in covariates.values() for root, _, files in os.walk(path)]
    if len(covariates) == 1 and len(raster_paths) != 1:
        raster_paths = [[x for sublist in raster_paths for x in sublist]]
    assert len(raster_paths) == len(covariates)
    raster_sizes = [patch_size] * len(raster_paths)

    species = pd.read_csv(species_file)[species_col].sort_values().to_list()
    
    if train:
        train_loader, train_data = data_loader_setup(train_data_file, raster_paths, raster_sizes, species, 
                                     species_col, item_cols, epsg_samples, batch_size, shuffle=True, num_workers=8)
        print("train", len(train_loader))
    else: train_loader = None
    if val:
        val_loader, val_data = data_loader_setup(val_data_file, raster_paths, raster_sizes, species, 
                                     species_col, item_cols, epsg_samples, batch_size, shuffle=False, num_workers=2)
        print("val", len(val_loader))
    else:
        val_loader = None
    if test:
        test_loader, test_data = data_loader_setup(test_data_file, raster_paths, raster_sizes, species, 
                                     species_col, item_cols, epsg_samples, batch_size, shuffle=False, num_workers=0)
        print("test", len(test_loader))
    else: 
        test_loader = None
    if other_data is None:
        other_data_loader = None
    else:
        other_data_loader, other_data = data_loader_setup(other_data, raster_paths, raster_sizes, species, 
                                     species_col, item_cols, epsg_samples, batch_size, shuffle=False, num_workers=2)
        print("other data", len(other_data_loader))

    if model:
        print('setting up model')
        nb_layers = train_data.nb_layers if train else (val_data.nb_layers if val else (test_data.nb_layers if test else other_data.nb_layers))
        model_list = []
        for in_c in nb_layers:
            assert model_dict['name'] == "MultiResolutionModel"
            model_list.append(MultiResolutionModel(
                in_channels = in_c,
                target_size = None, 
                backbone_params = model_dict['backbone_params'],
                spatial_params = model_dict['spatial_params']
            ))
        model_list = torch.nn.ModuleList(model_list)
        model = MultimodalModel(model_list, len(species)).to(dev)

        print('setting up optimizer')
        assert optimizer in ["SGD", "Adam", "AdamW", "SGDScheduleFee"]
        if optimizer == "SGD":
            optim = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay) 
        elif optimizer == "Adam":
            optim = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer == "AdamW":
            optim = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        elif optimizer == "SGDScheduleFee":
            optim = schedulefree.SGDScheduleFree(model.parameters(), lr=learning_rate)

        if train:
            loss_fn = weighted_loss
            species_weights = torch.tensor(train_data.species_weights).to(dev)
            val_loss_fn = torch.nn.BCELoss()
        else:
            loss_fn = None
            species_weights = None
            val_loss_fn = None

    else:
        model = None
        optimizer = None
        optim = None
        loss_fn = None
        species_weights = None
        val_loss_fn = None

    return train_loader, val_loader, test_loader, other_data_loader, model, species, optimizer, optim, loss_fn, species_weights, val_loss_fn, n_epochs
