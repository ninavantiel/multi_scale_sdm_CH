import numpy as np
import pandas as pd
import os
import rasterio
import pyproj
from torch.utils.data import Dataset

class RasterData(object):
    """
    Class to handle raster data and extract patches based on coordinates.
    """

    def __init__(self, raster_path, size, xy_cols, epsg_samples):
        """
        Initializes the RasterData object.

        :param raster_path: Path to the raster file.
        :param size: Size of the patches to extract.
        :param xy_cols: List of column names in the DataFrame that contain the x and y coordinates.
        :param epsg_samples: EPSG code for the coordinate system of the samples.
        :return: None
        """
        self.raster_path = raster_path
        self.patch_size = size
        self.xy_cols = xy_cols
        self.epsg_samples = epsg_samples
        self.name = os.path.basename(os.path.splitext(raster_path)[0])
        self.transformer = None

        with rasterio.open(self.raster_path) as src:
            self.data = src.read()
            self.nb_layers = src.count
            self.x_min = src.bounds.left # minimum longitude
            self.y_min = src.bounds.bottom # minimum latitude
            self.x_resolution = src.res[0]
            self.y_resolution = src.res[1]
            self.n_rows = src.height
            self.n_cols = src.width
            self.crs = src.crs

        if self.nb_layers > 1:
            self.bands_names = [self.name+'_'+str(i+1) for i in range(self.nb_layers)]
        else:
            self.bands_names = [self.name]

        self.epsg = self.crs.to_epsg()
        if self.epsg != self.epsg_samples:
            self.transformer = pyproj.Transformer.from_crs(f"epsg:{epsg_samples}", self.epsg, always_xy=True)

    def __getitem__(self, item):
        """
        Extracts a patch of data based on the provided coordinates.

        :param item: Dictionary containing the coordinates for the patch extraction.
        :return: A numpy array containing the patch data."""
        if self.transformer:
            lon, lat = self.transformer.transform(item[self.xy_cols[0]], item[self.xy_cols[1]])
            x = int(self.n_rows - (lat - self.y_min) / self.y_resolution)
            y = int((lon - self.x_min) / self.x_resolution)
        else:
            x, y = (item[self.xy_cols[1]], item[self.xy_cols[0]]) 

        if x - (self.patch_size // 2) < 0:
            patch_data = [self.data[i, 0: x + (self.patch_size // 2) + 1, y - (self.patch_size // 2): y + (self.patch_size // 2) + 1] for i in range(self.nb_layers)]
            patch_data = np.concatenate([patch[np.newaxis] for patch in patch_data])
            patch_data = np.concatenate([np.zeros((patch_data.shape[0], (self.patch_size // 2) - x, self.patch_size)), patch_data], axis=1)
        elif y - (self.patch_size // 2) < 0:
            patch_data = [self.data[i, x - (self.patch_size // 2): x + (self.patch_size // 2) + 1, 0: y + (self.patch_size // 2) + 1] for i in range(self.nb_layers)]
            patch_data = np.concatenate([patch[np.newaxis] for patch in patch_data])
            patch_data = np.concatenate([np.zeros((patch_data.shape[0], self.patch_size, (self.patch_size // 2) - y)), patch_data], axis=2)
        else:
            patch_data = [self.data[i, x - (self.patch_size // 2): x + (self.patch_size // 2) + 1, y - (self.patch_size // 2): y + (self.patch_size // 2) + 1] for i in range(self.nb_layers)]
            patch_data = np.concatenate([patch[np.newaxis] for patch in patch_data])
            if patch_data.shape[1] != self.patch_size:
                patch_data = np.concatenate([patch_data, np.zeros((patch_data.shape[0], self.patch_size - patch_data.shape[1], patch_data.shape[2]))], axis=1)
            if patch_data.shape[2] != self.patch_size:
                patch_data = np.concatenate([patch_data, np.zeros((patch_data.shape[0], patch_data.shape[1], self.patch_size - patch_data.shape[2]))], axis=2)

        return patch_data

class MultipleRasters(object):
    """
    Class to handle multiple raster datasets and extract patches from them.
    """

    def __init__(self, raster_paths, size, xy_cols, epsg_samples):
        """
        Initializes the MultipleRasters object.

        :param raster_paths: List of paths to the raster files.
        :param size: Size of the patches to extract.
        :param xy_cols: List of column names in the DataFrame that contain the x and y coordinates.
        :param epsg_samples: EPSG code for the coordinate system of the samples.
        :return: None
        """
        self.raster_paths = raster_paths
        self.patch_size = size
        self.xy_cols = xy_cols
        self.epsg_samples = epsg_samples

        self.rasters = [RasterData(path, self.patch_size, self.xy_cols, self.epsg_samples) for path in self.raster_paths]
        self.nb_layers = sum([raster.nb_layers for raster in self.rasters])
        self.band_names = np.array([raster.bands_names for raster in self.rasters]).flatten()

    def __getitem__(self, item):
        """
        Extracts patches from all rasters based on the provided coordinates.

        :param item: Dictionary containing the coordinates for the patch extraction.
        :return: A numpy array containing the concatenated patch data from all rasters.
        """
        return np.concatenate([raster[item] for raster in self.rasters])

class InfospeciesDatasetRaster(Dataset):
    """
    Dataset class for handling Infospecies data with raster patches.
    """

    def __init__(
        self, 
        df_path,
        raster_paths,
        patch_sizes,
        species=None,
        species_col='TAXONID',
        item_cols=['SWISSCOORDINATE_X','SWISSCOORDINATE_Y'],
        xy_cols=None,
        epsg_samples=21781
    ):
        """
        Initializes the InfospeciesDatasetRaster object.

        :param df_path: Path to the CSV file containing species data.
        :param raster_paths: List of paths to directories containing raster files.
        :param patch_sizes: List of patch sizes for each raster group.
        :param species: List of species identifiers. If None, will be extracted from the DataFrame.
        :param species_col: Column name for species identifiers in the DataFrame.      
        :param item_cols: List of columns defining the items (samples) in the data (typically, coordinates x and y).
        :param xy_cols: List of columns defining the x and y coordinates in the item_cols. If None, defaults to item_cols.
        :param epsg_samples: EPSG code for the coordinate system of species samples.
        :return: None
        """
        
        self.df_path = df_path
        self.raster_paths = raster_paths
        self.patch_sizes = patch_sizes
        self.species_col = species_col
        self.item_cols = item_cols
        self.xy_cols = item_cols if xy_cols is None else xy_cols
        self.epsg_samples = epsg_samples
        assert len(self.raster_paths) == len(self.patch_sizes)
        assert len(self.xy_cols) == 2
        assert set(self.xy_cols).issubset(set(self.item_cols))

        df = pd.read_csv(self.df_path)
        df[species_col] = df[species_col].apply(lambda l: eval(l))
        self.species = list(set([sps for sps_list in df[species_col].to_list() for sps in sps_list])) if species is None else species
        self.items = df
        
        self.nb_species = len(self.species)
        self.n_items = self.items.shape[0]

        self.species_counts = pd.Series([sps for sps_list in self.items[self.species_col] for sps in sps_list]).value_counts().sort_index()
        self.species_weights = (self.n_items / self.species_counts).values

        self.rasters = [MultipleRasters(paths, size, self.xy_cols, self.epsg_samples) for paths, size in zip(self.raster_paths, self.patch_sizes)]
        self.nb_layers = [r.nb_layers for r in self.rasters]
        self.patch_sizes = [r.patch_size for r in self.rasters]

    def __len__(self):
        """
        Returns the number of items in the dataset.

        :return: Number of items in the dataset.
        """
        return self.items.shape[0]
    
    def __getitem__(self, index):
        """
        Retrieves a patch and its corresponding labels for a given index.
        
        :param index: Index of the item to retrieve.
        :return: A tuple containing the patch data and labels.
        """
        
        item = self.items.iloc[index][self.item_cols].to_dict()
        labels = 1 * np.isin(self.species, self.items.iloc[index][self.species_col])
        patch = [raster[item] for raster in self.rasters]
        return patch, labels