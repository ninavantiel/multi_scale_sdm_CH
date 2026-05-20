import argparse
import os
import rasterio
import numpy as np

if __name__ == "__main__": 
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--raster_dir", required=True, help="Path to directory containing rasters to preprocess")
    parser.add_argument("-o", "--output_dir", required=True)
    parser.add_argument("-s", "--select", default="all")
    parser.add_argument("-n", "--nan_value", default=0)

    args = parser.parse_args()
    raster_dir = args.raster_dir
    output_dir = args.output_dir
    select = args.select
    nan_value = args.nan_value

    raster_paths = [os.path.join(root, f) for root, _, files in os.walk(raster_dir) for f in files if ".tif" in f]
    if select != "all":
        select = select.split(',')
        raster_paths = [p for p in raster_paths if os.path.basename(p) in select]
    print(f"{len(raster_paths)} rasters to preprocess:\n{[os.path.basename(p) for p in raster_paths]}")

    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    for raster in raster_paths:
        print(raster)
        with rasterio.open(raster) as src:
            data = src.read()
            transform=src.transform
            data = data.astype(float)
            nodata_value = src.nodatavals
            nb_layers = src.count
            height=src.height
            width=src.width
            count=src.count
            crs=src.crs
        
        out_path = os.path.join(output_dir, f"{os.path.splitext(os.path.basename(raster))[0]}_normalized.tif")
        normalized_raster = rasterio.open(
            out_path, 'w', driver='GTiff', 
            height=height, width=width, count=count,
            dtype=data.dtype, crs=crs, transform=transform)
        for i in range(nb_layers):
            data[i] = np.where(data[i] == nodata_value[i], np.nan, data[i])
            data[i] = (data[i] - np.nanmean(data[i]))/np.nanstd(data[i])
            data[i] = np.where(np.isnan(data[i]), nan_value, data[i])
            normalized_raster.write(data[i], i+1)
        normalized_raster.close()


