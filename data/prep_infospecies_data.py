import pandas as pd
import numpy as np
import os
import rasterio
import pyproj
import verde as vd
import geopandas as gpd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

# read covariate raster to get metadata about crs and bounds
raster_path = 'normalized_rasters/sweco25/bioclim_1981_2010/bioclim_chclim25_present_1981_2010_bio1_normalized.tif'
with rasterio.open(raster_path) as src:
    data = src.read()
    x_min = src.bounds.left # minimum longitude
    y_min = src.bounds.bottom # minimum latitude
    x_resolution = src.res[0]
    y_resolution = src.res[1]
    n_rows = src.height
    n_cols = src.width
    crs = src.crs
epsg = crs.to_epsg()

print("--INFOFLORA---")
# read data from infoflora
flora_df = pd.read_csv('infospecies_data/raw_data/export_InfoFlora_DDD-727.tab', sep='\t', low_memory=False)
print(f"number of observations: {flora_df.shape[0]}, number of taxa: {flora_df.taxon_id.nunique()}")
# keep occurrences with introduction_status in [0, 1] ( Wild growing indigenous or achaeophytic plant, Officially reintroduced indigenous or archaeophytic plant)
flora_df = flora_df[flora_df.introduction_status.isin([0,1])]
# convert taxon_id to str so it matches the type of taxon_id for infofauna
flora_df.taxon_id = flora_df.taxon_id.astype(str)
# transform x,y coordinates from EPSG:21781 to EPSG:2056 and then to pixel indices corresponding to raster coordinates 
flora_df = flora_df.rename(columns={'x':'x_epsg21781', 'y':'y_epsg21781'})
transformer = pyproj.Transformer.from_crs("epsg:21781", epsg, always_xy=True)
def get_x_y_flora(row):
    lon ,lat = transformer.transform(row['x_epsg21781'], row['y_epsg21781'])
    x = int((lon - x_min) / x_resolution)
    y = int(n_rows - (lat - y_min) / y_resolution)
    return x, y
flora_df[['x','y']] = flora_df.apply(get_x_y_flora, axis=1, result_type="expand")
# drop duplicates in pixel indices (same taxon_id and same x,y indices)
flora_df = flora_df.drop_duplicates(['taxon_id','x','y'])
print(f"after prep: number of observations: {flora_df.shape[0]}, number of taxa: {flora_df.taxon_id.nunique()}")

print("---INFOFAUNA---")
# read data from infofauna
if os.path.exists('infospecies_data/raw_data/infofauna_merged.csv'):
    fauna_df = pd.read_csv('infospecies_data/raw_data/infofauna_merged.csv')
else:
    fauna_df_p0 = pd.read_excel('infospecies_data/raw_data/2025_D727_TDevis_ECEO, EPFL_20250314.xlsx', sheet_name=0, header=24, skiprows=[25])
    fauna_df_p1 = pd.read_excel('infospecies_data/raw_data/2025_D727_TDevis_ECEO, EPFL_20250314.xlsx', sheet_name=1, header=1, skiprows=[2])
    fauna_df_p2 = pd.read_excel('infospecies_data/raw_data/2025_D727_TDevis_ECEO, EPFL_20250314.xlsx', sheet_name=2, header=1, skiprows=[2])
    fauna_df_p3 = pd.read_excel('infospecies_data/raw_data/2025_D727_TDevis_ECEO, EPFL_20250314.xlsx', sheet_name=3, header=1, skiprows=[2])
    fauna_df = pd.concat([fauna_df_p0,fauna_df_p1,fauna_df_p2,fauna_df_p3]).rename(columns={'Id taxon':'taxon_id'})
    fauna_df.to_csv('infospecies_data/raw_data/infofauna_merged.csv', index=False)
# keep only observations for insects, mammals and amphibians
fauna_df = fauna_df[fauna_df['Groupe (classe)'].isin(['Insecta','Mammalia','Amphibia'])]
print(f"number of observations: {fauna_df.shape[0]}, number of taxa: {fauna_df.taxon_id.nunique()}")
# keep occurrences with status in ['INN', 'INM', 'INR', 'IEP', 'IEN'] (native species)
fauna_df = fauna_df[fauna_df['Indigénat CH'].isin(['INN', 'INM', 'INR', 'IEP', 'IEN'])]
# filter out occurrence with large location uncertainty or nan values in coordinates
fauna_df = fauna_df[(fauna_df.Rayon != '1000 - 2500') & (~np.isnan(fauna_df.Coordx)) & (~np.isnan(fauna_df.Coordy))]
# transform lat,lon (already in EPSG:2056) to pixel indices corresponding to raster coordinates 
def get_x_y_fauna(row):
    x = int((row['Coordx'] - x_min) / x_resolution)
    y = int(n_rows - (row['Coordy'] - y_min) / y_resolution)
    return x, y
fauna_df[['x','y']] = fauna_df.apply(get_x_y_fauna, axis=1, result_type="expand")
# drop duplicates in pixel indices (same taxon_id and same x,y indices)
fauna_df = fauna_df.drop_duplicates(['taxon_id','x','y'])
print(f"after prep: number of observations: {fauna_df.shape[0]}, number of taxa: {fauna_df.taxon_id.nunique()}")

print("---MERGING FAUNA + FLORA---")
merged_fauna_flora = pd.concat([flora_df[['x','y','taxon_id']], fauna_df[['x','y','taxon_id']]]) 
merged_fauna_flora = merged_fauna_flora[(merged_fauna_flora.x >= 0) & (merged_fauna_flora.y >= 0)]
print(f"number of observations: {merged_fauna_flora.shape[0]}, number of taxa: {merged_fauna_flora.taxon_id.nunique()}")

# aggregate occurrences by location (x,y indices)
df_agg = pd.DataFrame(merged_fauna_flora.groupby(['x','y']).taxon_id.agg(list)).reset_index()
print(f"number of locations after aggregation: {df_agg.shape[0]}")

print("---SPLIT INTO TRAIN/VAL/TEST---")
# make blocks to split data into train/val/test sets
_, labels = vd.block_split((np.array(df_agg.x), np.array(df_agg.y)), spacing=1000)
# compute number of samples per block
blocks = pd.DataFrame({'block_id': np.unique(labels)})
blocks['sample_counts'] = blocks['block_id'].apply(lambda b: np.sum(labels == b))
# shuffle blocks and compute cumulative sum
blocks = blocks.sample(frac=1, random_state=11).reset_index(drop=True)
blocks['cumulative_sum'] = np.cumsum(blocks['sample_counts'])
# find index to cutoff to get 70% of samples in train set
train_cutoff_idx = np.searchsorted(blocks['cumulative_sum'], blocks.sample_counts.sum() * 0.7) 
train_idx = blocks[:train_cutoff_idx].block_id.to_list()
# find index to cutoff to get 15% of samples in val set and last 15% in test set
val_cutoff_idx = np.searchsorted(blocks['cumulative_sum'], blocks.sample_counts.sum() * 0.85) 
val_idx = blocks[train_cutoff_idx:val_cutoff_idx].block_id.to_list()
test_idx = blocks[val_cutoff_idx:].block_id.to_list()
# assign locations to block label and to the split
df_agg['block'] = labels
df_agg['split'] = df_agg['block'].map({num: 'train' for num in train_idx} | {num: 'val' for num in val_idx} | {num: 'test' for num in test_idx})
# filter dataframe for each split
train_df = df_agg[df_agg.split == 'train'][['x','y','taxon_id']]
val_df = df_agg[df_agg.split == 'val'][['x','y','taxon_id']]
test_df = df_agg[df_agg.split == 'test'][['x','y','taxon_id']]

# compute species counts in each split
trains_sps_counts = pd.Series([s for sps_list in train_df.taxon_id for s in sps_list]).value_counts().sort_index()
train_sps = set(trains_sps_counts[trains_sps_counts >= 10].index)
val_sps_counts = pd.Series([s for sps_list in val_df.taxon_id for s in sps_list]).value_counts().sort_index()
val_sps = set(val_sps_counts[val_sps_counts >= 1].index)
test_sps_counts = pd.Series([s for sps_list in test_df.taxon_id for s in sps_list]).value_counts().sort_index()
test_sps = set(test_sps_counts[test_sps_counts >= 1].index)
# get list of species that have at least 10 counts in each split
intersection_sps = list(train_sps.intersection(val_sps).intersection(test_sps))
print(f"number of species that have >= 10 counts in train, >= 1 counts in val and test: {len(intersection_sps)}")

# save taxa names for these species
flora_sps = flora_df[['taxon_id','taxon']].drop_duplicates()
# flora_sps = flora_sps.merge(flora_info[['taxon_id','Rang','Famille']]).rename(columns={'Rang':'rank','Famille':'family'})
fauna_sps = fauna_df[['taxon_id','Taxon']].drop_duplicates().rename(columns={'Taxon':'taxon'})
sps = fauna_sps.merge(flora_sps, how='outer')
sps = sps[sps.taxon_id.isin(intersection_sps)]
sps.to_csv('infospecies_data/infospecies_data_prepped/taxa_names.csv', index=False)

# filter dataframe for each split to keep only species in list
def filter_sps(df, sps_list):
    sps_set = set(sps_list)
    df['taxon_id'] = df.taxon_id.apply(lambda x: list(set(x).intersection(sps_set)))
    return df[df.taxon_id.apply(lambda x: len(x)) != 0]
train_df = filter_sps(train_df, intersection_sps)
val_df = filter_sps(val_df, intersection_sps)
test_df = filter_sps(test_df, intersection_sps)
tot_samples = train_df.shape[0] + val_df.shape[0] + test_df.shape[0]
print(f"total number of location across splits: {tot_samples}")
print(f"split fractions: train = {round(train_df.shape[0]/df_agg.shape[0],3)}, val = {round(val_df.shape[0]/df_agg.shape[0],3)}, test = {round(test_df.shape[0]/df_agg.shape[0],3)}")

n_occ_train = train_df.taxon_id.apply(lambda x: len(x)).sum()
n_occ_val = val_df.taxon_id.apply(lambda x: len(x)).sum()
n_occ_test = test_df.taxon_id.apply(lambda x: len(x)).sum()
n_occ_tot = n_occ_train + n_occ_val + n_occ_test
print(f"total number of occurrences across splits: {n_occ_tot}")
print(f"percentage of occurrences per split: train: {round(n_occ_train/n_occ_tot,3)}, val: {round(n_occ_val/n_occ_tot,3)}, test: {round(n_occ_test/n_occ_tot,3)}")

train_df.to_csv('infospecies_data/infospecies_data_prepped/data_aggregated_train.csv', index=False)
val_df.to_csv('infospecies_data/infospecies_data_prepped/data_aggregated_val.csv', index=False)
test_df.to_csv('infospecies_data/infospecies_data_prepped/data_aggregated_test.csv', index=False)
pd.concat([train_df, val_df, test_df]).to_csv('infospecies_data/infospecies_data_prepped/data_aggregated_all.csv', index = False)

train_gdf = gpd.GeoDataFrame(train_df, geometry = gpd.points_from_xy(x = train_df.x, y = -train_df.y, crs="epsg:2056"))
val_gdf = gpd.GeoDataFrame(val_df, geometry = gpd.points_from_xy(x = val_df.x, y = -val_df.y, crs="epsg:2056"))
test_gdf = gpd.GeoDataFrame(test_df, geometry = gpd.points_from_xy(x = test_df.x, y = -test_df.y, crs="epsg:2056"))

# sample points from regular grid for explainability analyses
df_all = pd.read_csv('infospecies_data/infospecies_data_prepped/data_aggregated_all.csv')
df_all = df_all[df_all.x < 20000]
minx, maxx = df_all.x.min(), df_all.x.max()
miny, maxy = df_all.y.min(), df_all.y.max()
nx = 100
ny = 50
dx = (maxx-minx) / nx
dy = (maxy-miny) / ny
grid_points = [(minx + i*dx, miny + j*dy) for i in range(nx) for j in range(ny)]
_, indices = cKDTree(df_all[['x', 'y']].values).query(grid_points, k=1)
closest_points = df_all.iloc[indices].copy()
closest_points.to_csv('infospecies_data/infospecies_data_prepped/data_aggregated_5k_sample.csv', index=False)
