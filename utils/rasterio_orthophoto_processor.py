import os
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.transform import from_origin
import matplotlib.pyplot as plt
from PIL import Image

def read_orthophoto_with_rasterio(orthophoto_path):
    """
    Read orthophoto using rasterio instead of GDAL
    """
    with rasterio.open(orthophoto_path) as src:
        # Read the data
        data = src.read()
        
        # Get geotransform information
        transform = src.transform
        width = src.width
        height = src.height
        
        return {
            'data': data,
            'transform': transform,
            'width': width,
            'height': height
        }

def get_geotransform_info_rasterio(orthophoto_path):
    """
    Get geotransform information using rasterio
    """
    with rasterio.open(orthophoto_path) as src:
        transform = src.transform
        
        # Extract geotransform parameters (similar to GDAL)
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

def pixel2geocoor_rasterio(x, y, geo_info):
    """
    Convert pixel coordinates to geographic coordinates using rasterio
    """
    origin_x = geo_info['origin_x']
    origin_y = geo_info['origin_y']
    pixel_width = geo_info['pixel_width']
    pixel_height = geo_info['pixel_height']
    
    tile_min_longitude = origin_x + x * pixel_width
    tile_max_latitude = origin_y + y * pixel_height
    tile_max_longitude = tile_min_longitude + tile_size * pixel_width
    tile_min_latitude = tile_max_latitude + tile_size * pixel_height

    return tile_min_longitude, tile_min_latitude, tile_max_longitude, tile_max_latitude

def generate_tiles_from_ortho_rasterio(orthophoto_path, tile_size, base_path, classes_arr, objlist, objmap, objnamemap):
    """
    Generate tiles from orthophoto using rasterio instead of GDAL
    """
    # Get geotransform info
    geo_info = get_geotransform_info_rasterio(orthophoto_path)
    
    print("Ortho image dimension:", geo_info['width'], geo_info['height'])
    print("Origin x:", geo_info['origin_x'], "Origin y:", geo_info['origin_y'])
    print("Pixel width:", geo_info['pixel_width'], "Pixel height:", geo_info['pixel_height'])

    with rasterio.open(orthophoto_path) as src:
        # Read the first band as array
        ortho_image = src.read(1)
        
        height, width = ortho_image.shape
        count, black_count = 0, 0

        for y in range(0, height, int(tile_size * 0.25)):
            tile_height = tile_size if y + tile_size <= height else height - y
            if tile_height <= 0:
                continue

            for x in range(0, width, int(tile_size * 0.25)):
                tile_width = tile_size if x + tile_size <= width else width - x
                if tile_width <= 0:
                    continue

                block = ortho_image[y:y + tile_height, x:x + tile_width]

                geo_coords = pixel2geocoor_rasterio(x, y, geo_info)

                black_pixels = np.sum(block == 0)
                total_pixels = block.size
                if black_pixels / total_pixels > 0.80 and not save_tile_rasterio(geo_coords, classes_arr, objlist, objmap, objnamemap):
                    black_count += 1
                    print(f"Skipping tile at ({x}, {y}) - more than 80% black.")
                    continue

                if not save_tile_rasterio(geo_coords, classes_arr, objlist, objmap, objnamemap):
                    continue

                count += 1
                filename = ''

                for i in [1, 4, 6, 7, 8]:
                    if objnamemap[objlist[i]] == 1:
                        filename += f'_{objlist[i]}'
                        objnamemap[objlist[i]] = 0

                tile_path = f'tile_{geo_coords[0]}_{geo_coords[1]}_{x}_{y}{filename}.tif'
                print(f"{count}: Creating tile at ({x}, {y})")
                
                # Create tile using rasterio
                create_tile_rasterio(src, x, y, tile_width, tile_height, os.path.join(base_path, tile_path))

        print('Total tiles generated:', count)
        print('Total black tiles skipped:', black_count)
        for obj in objlist:
            print(obj, ':', objmap[obj])

def save_tile_rasterio(geo_info, classes_arr, objlist, objmap, objnamemap):
    """
    Check if tile contains objects of interest
    """
    def in_range(arr, geo_info):
        count = 0
        for d in arr:
            if geo_info[0] <= d[0] <= geo_info[2] and geo_info[1] <= d[1] <= geo_info[3]:
                count += 1
        return count

    classes = np.array([1, 4, 6, 7, 8])  # Classes to consider
    
    result = False
    for idx in classes:
        obj_count = in_range(classes_arr[idx], geo_info)
        if obj_count > 0:
            objmap[objlist[idx]] += obj_count
            objnamemap[objlist[idx]] = 1
            result = True
        obj_count = 0
    return result

def create_tile_rasterio(src, x, y, width, height, output_path):
    """
    Create a tile using rasterio
    """
    window = Window(x, y, width, height)
    
    # Read the data for the window
    data = src.read(window=window)
    
    # Create output dataset
    with rasterio.open(
        output_path,
        'w',
        driver='GTiff',
        height=height,
        width=width,
        count=src.count,
        dtype=src.dtypes[0],
        crs=src.crs,
        transform=rasterio.windows.transform(window, src.transform)
    ) as dst:
        dst.write(data)

def convert_tif_to_jpg_rasterio(tif_dir, jpg_dir):
    """
    Convert TIF files to JPG using PIL
    """
    os.makedirs(jpg_dir, exist_ok=True)

    # Loop through all files in the TIF directory
    for filename in os.listdir(tif_dir):
        if filename.endswith(".tif") or filename.endswith(".TIF"):
            tif_path = os.path.join(tif_dir, filename)
            image = Image.open(tif_path)

            rgb_image = image.convert("RGB")

            jpg_filename = os.path.splitext(filename)[0] + ".jpg"
            jpg_path = os.path.join(jpg_dir, jpg_filename)

            # Save the image as JPEG
            rgb_image.save(jpg_path, "JPEG")

    print("Conversion completed successfully.")

# Example usage
if __name__ == "__main__":
    # Example parameters
    orthophoto_path = "example_orthophoto.tif"
    tile_size = 2048
    base_path = "/kaggle/working/tiles/"
    
    # Initialize object tracking
    objmap = {}
    objnamemap = {}
    objlist = ['ac', 'flower_pot', 'glass_ware', 'green_coconut', 'open_tank', 'others', 'polythene', 'reservoir', 'tyres']
    
    for obj in objlist:
        objmap[obj] = 0
        objnamemap[obj] = 0
    
    # Example classes array (replace with your actual data)
    classes_arr = [np.array([]) for _ in range(9)]  # Placeholder
    
    # Generate tiles
    generate_tiles_from_ortho_rasterio(orthophoto_path, tile_size, base_path, classes_arr, objlist, objmap, objnamemap) 