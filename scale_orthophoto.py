#!/usr/bin/env python3
"""
Ground Truth Preprocessing - Essential Functions Only
Convert orthophoto to JPG and scale down for annotation
"""

import os
import cv2
import numpy as np
import rasterio
import rasterio.windows
import json
from pathlib import Path

def calculate_scale_factor_for_target_size(file_size_gb, target_size_mb=40, previous_result=None):
    """Calculate scale factor to achieve target file size with adaptive learning"""
    current_size_mb = file_size_gb * 1024
    
    if previous_result:
        # Learn from previous attempt
        prev_scale, prev_size_mb = previous_result
        # Calculate actual compression ratio achieved
        actual_compression = (current_size_mb * prev_scale * prev_scale) / prev_size_mb
        print(f"Learned compression ratio: {actual_compression:.2f}")
        compression_ratio = actual_compression
    else:
        # Conservative initial estimate based on typical orthophoto compression
        compression_ratio = 3.5  # More realistic for high-quality aerial imagery
    
    # Calculate what the uncompressed scaled image size should be
    target_uncompressed_mb = target_size_mb * compression_ratio
    
    # Calculate scale factor
    scale_factor = (target_uncompressed_mb / current_size_mb) ** 0.5
    
    # Make sure scale factor is reasonable (between 0.01 and 1.0)
    scale_factor = max(0.01, min(1.0, scale_factor))
    
    print(f"File size: {file_size_gb:.2f} GB")
    print(f"Target output: {target_size_mb} MB")
    print(f"Using compression ratio: {compression_ratio:.2f}")
    print(f"Calculated scale factor: {scale_factor:.4f}")
    
    return scale_factor

def convert_and_scale_orthophoto(orthophoto_path, target_size_mb=40, output_path=None, max_attempts=3):
    """Convert orthophoto to JPG and scale it down using memory-efficient chunked processing"""
    print(f"Converting and scaling orthophoto: {orthophoto_path}")
    
    file_size_bytes = os.path.getsize(orthophoto_path)
    file_size_gb = file_size_bytes / (1024**3)
    
    previous_result = None
    
    for attempt in range(max_attempts):
        if attempt > 0:
            print(f"\nAttempt {attempt + 1}: Adjusting scale factor based on previous result...")
        
        try:
            # Calculate appropriate scale factor
            scale_factor = calculate_scale_factor_for_target_size(file_size_gb, target_size_mb, previous_result)
            
            with rasterio.open(orthophoto_path) as src:
                height, width = src.height, src.width
                bands = src.count
                
                print(f"Original dimensions: {width} x {height} with {bands} bands")
                
                # Calculate new dimensions
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                
                print(f"Scaled dimensions: {new_width} x {new_height}")
                print(f"Estimated output size: ~{target_size_mb} MB")
                
                if output_path is None:
                    base_name = Path(orthophoto_path).stem
                    output_path = f"{base_name}_scaled_{scale_factor:.4f}.jpg"
                
                # Use chunked processing for large images
                chunk_size = 4096  # Process in 4096x4096 chunks
                
                # Create output image
                output_img = np.zeros((new_height, new_width, 3), dtype=np.uint8)
                
                # Determine which bands to read
                if bands >= 3:
                    band_indices = [1, 2, 3]  # RGB
                else:
                    band_indices = [1]  # Grayscale
                
                print(f"Processing image in chunks of {chunk_size}x{chunk_size}...")
                
                total_chunks_x = (width + chunk_size - 1) // chunk_size
                total_chunks_y = (height + chunk_size - 1) // chunk_size
                total_chunks = total_chunks_x * total_chunks_y
                
                chunk_count = 0
                
                for row_start in range(0, height, chunk_size):
                    for col_start in range(0, width, chunk_size):
                        chunk_count += 1
                        
                        if chunk_count % 10 == 0:
                            print(f"Processing chunk {chunk_count}/{total_chunks}")
                        
                        # Calculate chunk boundaries
                        row_end = min(row_start + chunk_size, height)
                        col_end = min(col_start + chunk_size, width)
                        
                        chunk_height = row_end - row_start
                        chunk_width = col_end - col_start
                        
                        # Create window for this chunk
                        window = rasterio.windows.Window(col_start, row_start, chunk_width, chunk_height)
                        
                        # Read chunk data
                        chunk_data = src.read(band_indices, window=window)
                        
                        # Process chunk
                        if len(band_indices) == 1:
                            # Grayscale - duplicate to RGB
                            chunk_rgb = np.stack([chunk_data[0], chunk_data[0], chunk_data[0]], axis=0)
                        else:
                            chunk_rgb = chunk_data
                        
                        # Normalize each band to 0-255
                        for i in range(3):
                            band = chunk_rgb[i]
                            band_min, band_max = band.min(), band.max()
                            if band_max > band_min:
                                chunk_rgb[i] = ((band - band_min) / (band_max - band_min) * 255).astype(np.uint8)
                            else:
                                chunk_rgb[i] = np.zeros_like(band, dtype=np.uint8)
                        
                        # Convert to HWC format for OpenCV
                        chunk_img = np.transpose(chunk_rgb, (1, 2, 0))
                        
                        # Calculate scaled chunk dimensions
                        scaled_chunk_width = int(chunk_width * scale_factor)
                        scaled_chunk_height = int(chunk_height * scale_factor)
                        
                        if scaled_chunk_width > 0 and scaled_chunk_height > 0:
                            # Resize chunk
                            scaled_chunk = cv2.resize(chunk_img, (scaled_chunk_width, scaled_chunk_height), 
                                                    interpolation=cv2.INTER_AREA)
                            
                            # Calculate position in output image
                            out_row_start = int(row_start * scale_factor)
                            out_col_start = int(col_start * scale_factor)
                            out_row_end = min(out_row_start + scaled_chunk_height, new_height)
                            out_col_end = min(out_col_start + scaled_chunk_width, new_width)
                            
                            # Place scaled chunk in output image
                            actual_height = out_row_end - out_row_start
                            actual_width = out_col_end - out_col_start
                            
                            if actual_height > 0 and actual_width > 0:
                                output_img[out_row_start:out_row_end, out_col_start:out_col_end] = \
                                    scaled_chunk[:actual_height, :actual_width]
                
                print("Saving image...")
                # Convert RGB to BGR for OpenCV
                output_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
                
                # Save with high quality JPEG compression
                cv2.imwrite(output_path, output_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                
                # Check actual file size
                actual_size_mb = os.path.getsize(output_path) / (1024**2)
                print(f"Actual output size: {actual_size_mb:.1f} MB")
                
                # Check if we need to retry with a smaller scale factor
                if actual_size_mb > 20.0 and attempt < max_attempts - 1:  # Strict 20MB limit
                    print(f"Output too large ({actual_size_mb:.1f} MB > 20.0 MB), will retry with smaller scale factor...")
                    previous_result = (scale_factor, actual_size_mb)
                    # Remove the oversized file
                    os.remove(output_path)
                    output_path = None  # Reset for next attempt
                    continue
                elif actual_size_mb <= 20.0:  # Within strict limit
                    print(f"✓ Output size {actual_size_mb:.1f} MB is under the 20 MB limit!")
                elif actual_size_mb > 20.0:
                    print(f"⚠ Warning: Output size {actual_size_mb:.1f} MB exceeds 20 MB limit after all attempts")
                
                print(f"Converted and scaled image saved: {output_path}")
                print(f"Final dimensions: {new_width} x {new_height}")
                
                # Return scaling info
                scaling_info = {
                    'original_width': width,
                    'original_height': height,
                    'scaled_width': new_width,
                    'scaled_height': new_height,
                    'scale_factor': scale_factor,
                    'file_size_mb': actual_size_mb
                }
                
                return output_path, scaling_info
                
        except Exception as e:
            print(f"Error converting orthophoto: {e}")
            import traceback
            traceback.print_exc()
            return None, None
    
    print(f"Failed to achieve target size after {max_attempts} attempts")
    return None, None

def scale_down_image(image_path, scale_factor=0.25, output_path=None, chunk_size=2048):
    """Scale down image by a constant factor using chunk-based processing for large images"""
    print(f"Scaling down image by factor {scale_factor}")
    
    try:
        # First, get image dimensions without loading the full image
        temp_img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if temp_img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        original_height, original_width = temp_img.shape[:2]
        channels = temp_img.shape[2] if len(temp_img.shape) > 2 else 1
        del temp_img  # Free memory
        
        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)
        
        print(f"Original: {original_width} x {original_height}")
        print(f"Target: {new_width} x {new_height}")
        
        # Check if we can load the full image into memory (rough estimate)
        estimated_size_gb = (original_width * original_height * channels * 3) / (1024**3)  # *3 for processing overhead
        
        if estimated_size_gb > 4.0:  # If estimated size > 4GB, use chunk processing
            print(f"Large image detected ({estimated_size_gb:.2f} GB), using chunk processing...")
            return scale_down_image_chunks(image_path, scale_factor, output_path, chunk_size)
        else:
            print("Using direct scaling...")
            img = cv2.imread(image_path)
            scaled_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            if output_path is None:
                base_name = Path(image_path).stem
                output_path = f"{base_name}_scaled_{scale_factor}.jpg"
            
            cv2.imwrite(output_path, scaled_img)
        
        scaling_info = {
            'original_width': original_width,
            'original_height': original_height,
            'scaled_width': new_width,
            'scaled_height': new_height,
            'scale_factor': scale_factor
        }
        
        print(f"Scaled image saved: {output_path}")
        print(f"Scaled: {new_width} x {new_height}")
        
        return output_path, scaling_info
        
    except Exception as e:
        print(f"Error scaling image: {e}")
        return None, None

def scale_down_image_chunks(image_path, scale_factor, output_path, chunk_size):
    """Scale down very large images using chunk-based processing"""
    
    # Get image info
    temp_img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    original_height, original_width = temp_img.shape[:2]
    channels = temp_img.shape[2] if len(temp_img.shape) > 2 else 1
    del temp_img
    
    new_width = int(original_width * scale_factor)
    new_height = int(original_height * scale_factor)
    
    if output_path is None:
        base_name = Path(image_path).stem
        output_path = f"{base_name}_scaled_{scale_factor}.jpg"
    
    # Calculate chunk dimensions for output
    chunk_width_scaled = int(chunk_size * scale_factor)
    chunk_height_scaled = int(chunk_size * scale_factor)
    
    # Create output image
    output_img = np.zeros((new_height, new_width, 3), dtype=np.uint8)
    
    total_chunks = ((original_height + chunk_size - 1) // chunk_size) * ((original_width + chunk_size - 1) // chunk_size)
    chunk_count = 0
    
    for y in range(0, original_height, chunk_size):
        for x in range(0, original_width, chunk_size):
            chunk_count += 1
            if chunk_count % 10 == 0:
                print(f"Processing chunk {chunk_count}/{total_chunks}")
            
            # Calculate chunk boundaries
            y_end = min(y + chunk_size, original_height)
            x_end = min(x + chunk_size, original_width)
            
            # Read chunk
            chunk_img = cv2.imread(image_path)[y:y_end, x:x_end]
            
            # Scale chunk
            chunk_height, chunk_width = chunk_img.shape[:2]
            scaled_chunk_width = int(chunk_width * scale_factor)
            scaled_chunk_height = int(chunk_height * scale_factor)
            
            if scaled_chunk_width > 0 and scaled_chunk_height > 0:
                scaled_chunk = cv2.resize(chunk_img, (scaled_chunk_width, scaled_chunk_height), interpolation=cv2.INTER_AREA)
                
                # Calculate position in output image
                y_out = int(y * scale_factor)
                x_out = int(x * scale_factor)
                y_out_end = min(y_out + scaled_chunk_height, new_height)
                x_out_end = min(x_out + scaled_chunk_width, new_width)
                
                # Place in output image
                actual_height = y_out_end - y_out
                actual_width = x_out_end - x_out
                
                if actual_height > 0 and actual_width > 0:
                    output_img[y_out:y_out_end, x_out:x_out_end] = scaled_chunk[:actual_height, :actual_width]
    
    print("Saving scaled image...")
    cv2.imwrite(output_path, output_img)
    return output_path

def scale_up_annotations(coco_json_path, scaling_info, output_path=None):
    """Scale up COCO JSON annotations back to original dimensions"""
    print(f"Scaling up annotations: {coco_json_path}")
    
    try:
        with open(coco_json_path, 'r') as f:
            coco_data = json.load(f)
        
        scale_factor = scaling_info['scale_factor']
        
        for annotation in coco_data.get('annotations', []):
            if 'bbox' in annotation:
                x, y, width, height = annotation['bbox']
                annotation['bbox'] = [
                    x / scale_factor,
                    y / scale_factor,
                    width / scale_factor,
                    height / scale_factor
                ]
            
            if 'segmentation' in annotation:
                if isinstance(annotation['segmentation'], list):
                    for polygon in annotation['segmentation']:
                        for i in range(0, len(polygon), 2):
                            polygon[i] = polygon[i] / scale_factor
                            polygon[i + 1] = polygon[i + 1] / scale_factor
        
        for image_info in coco_data.get('images', []):
            if 'width' in image_info and 'height' in image_info:
                image_info['width'] = int(image_info['width'] / scale_factor)
                image_info['height'] = int(image_info['height'] / scale_factor)
        
        if output_path is None:
            base_name = Path(coco_json_path).stem
            output_path = f"{base_name}_scaled_up.json"
        
        with open(output_path, 'w') as f:
            json.dump(coco_data, f, indent=2)
        
        print(f"Scaled annotations saved: {output_path}")
        print(f"Number of annotations: {len(coco_data.get('annotations', []))}")
        
        return output_path
        
    except Exception as e:
        print(f"Error scaling annotations: {e}")
        return None

def main():
    """Main preprocessing function"""
    print("Ground Truth Preprocessing")
    print("=" * 40)
    
    # UPDATE THIS PATH TO YOUR ORTHOPHOTO FILE
    orthophoto_path = "F:\\Dhanmondi\\Orthophoto\\Dhanmondi_RA_Orthophoto.tif"  # UPDATE THIS PATH

    if not os.path.exists(orthophoto_path):
        print(f"Orthophoto not found: {orthophoto_path}")
        print("Please update the orthophoto_path variable")
        return
    
    # Check available disk space
    try:
        import shutil
        free_space_gb = shutil.disk_usage(os.path.dirname(orthophoto_path)).free / (1024**3)
        print(f"Available disk space: {free_space_gb:.2f} GB")
    except:
        print("Could not check disk space")
    
    # Step 1: Convert and scale orthophoto in one step
    print("\nStep 1: Converting and scaling orthophoto")
    print("Note: This will automatically calculate the scale factor for <20MB output")
    
    target_size_mb = 18  # Target 18MB to ensure output is less than 20MB
    result = convert_and_scale_orthophoto(orthophoto_path, target_size_mb)
    
    if result is None or result[0] is None:
        print("Failed to convert and scale orthophoto")
        print("Try the following solutions:")
        print("1. Close other memory-intensive applications")
        print("2. Use a computer with more RAM")
        print("3. Reduce target_size_mb to a smaller value (e.g., 20-30 MB)")
        return
    
    scaled_path, scaling_info = result
    
    # Save scaling info
    scaling_info_path = "scaling_info.json"
    with open(scaling_info_path, 'w') as f:
        json.dump(scaling_info, f, indent=2)
    
    print("\nPreprocessing completed successfully!")
    print(f"Files created:")
    print(f"  - Scaled image for annotation: {scaled_path}")
    print(f"  - Scaling info: {scaling_info_path}")
    print(f"\nUpload this file to Roboflow for annotation: {scaled_path}")
    
    # Display scaling information
    print(f"\nScaling Information:")
    print(f"  - Original size: {scaling_info['original_width']} x {scaling_info['original_height']}")
    print(f"  - Scaled size: {scaling_info['scaled_width']} x {scaling_info['scaled_height']}")
    print(f"  - Scale factor: {scaling_info['scale_factor']:.4f}")
    print(f"  - Output file size: {scaling_info['file_size_mb']:.1f} MB")
    
    # Example of scaling up annotations (after you get COCO JSON from Roboflow)
    print(f"\nAfter getting COCO JSON from Roboflow, use:")
    print(f"scaled_annotations = scale_up_annotations('your_annotations.json', scaling_info)")
    print(f"Make sure to use the scaling_info.json file created above.")
    
    if scaling_info['file_size_mb'] < 15:
        print(f"\nNote: Output size is {scaling_info['file_size_mb']:.1f} MB. You could use a larger target size for better quality.")
    elif scaling_info['file_size_mb'] > 20:
        print(f"\n⚠ WARNING: Output size is {scaling_info['file_size_mb']:.1f} MB - EXCEEDS 20 MB LIMIT!")
    else:
        print(f"\n✓ SUCCESS: Output size {scaling_info['file_size_mb']:.1f} MB is under the 20 MB limit!")

if __name__ == "__main__":
    main()
