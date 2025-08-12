import rasterio
import numpy as np
from rasterio.transform import from_origin
import matplotlib.pyplot as plt

def read_geotiff_with_rasterio(file_path):
    """
    Alternative to GDAL using rasterio
    """
    with rasterio.open(file_path) as src:
        # Read the data
        data = src.read()
        
        # Get geotransform information
        transform = src.transform
        crs = src.crs
        
        # Get metadata
        width = src.width
        height = src.height
        bands = src.count
        
        return {
            'data': data,
            'transform': transform,
            'crs': crs,
            'width': width,
            'height': height,
            'bands': bands
        }

def get_geotransform_info(file_path):
    """
    Get geotransform information using rasterio
    """
    with rasterio.open(file_path) as src:
        transform = src.transform
        
        # Extract geotransform parameters
        origin_x = transform[2]  # Top left X
        origin_y = transform[5]  # Top left Y
        pixel_width = transform[0]  # Pixel width
        pixel_height = transform[4]  # Pixel height
        
        return {
            'origin_x': origin_x,
            'origin_y': origin_y,
            'pixel_width': pixel_width,
            'pixel_height': pixel_height,
            'width': src.width,
            'height': src.height
        }

def world_to_pixel_coords(world_x, world_y, transform):
    """
    Convert world coordinates to pixel coordinates
    """
    from rasterio.transform import rowcol
    
    row, col = rowcol(transform, world_x, world_y)
    return int(col), int(row)

def pixel_to_world_coords(pixel_x, pixel_y, transform):
    """
    Convert pixel coordinates to world coordinates
    """
    from rasterio.transform import xy
    
    world_x, world_y = xy(transform, pixel_y, pixel_x)
    return world_x, world_y

# Example usage
if __name__ == "__main__":
    # Example file path (replace with your actual file)
    file_path = "example.tif"
    
    try:
        # Read geotiff
        info = read_geotiff_with_rasterio(file_path)
        print(f"Image dimensions: {info['width']} x {info['height']}")
        print(f"Number of bands: {info['bands']}")
        
        # Get geotransform info
        geo_info = get_geotransform_info(file_path)
        print(f"Origin: ({geo_info['origin_x']}, {geo_info['origin_y']})")
        print(f"Pixel size: {geo_info['pixel_width']} x {geo_info['pixel_height']}")
        
    except Exception as e:
        print(f"Error reading file: {e}") 