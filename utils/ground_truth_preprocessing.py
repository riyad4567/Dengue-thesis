#!/usr/bin/env python3
"""
Ground Truth Preprocessing for Dengue Breeding Site Detection
Handles orthophoto conversion and scaling for annotation preparation
"""

import os
import cv2
import numpy as np
import rasterio
from PIL import Image
import json
import matplotlib.pyplot as plt
from pathlib import Path

def convert_orthophoto_to_jpg(orthophoto_path, output_path=None, quality=95):
    """
    Convert orthophoto to JPG format for annotation
    
    Args:
        orthophoto_path (str): Path to the orthophoto file (.tif, .tiff, etc.)
        output_path (str): Output path for JPG file (optional)
        quality (int): JPEG quality (1-100)
    
    Returns:
        str: Path to the converted JPG file
    """
    print(f"🔄 Converting orthophoto to JPG: {orthophoto_path}")
    
    try:
        # Read the orthophoto using rasterio
        with rasterio.open(orthophoto_path) as src:
            # Read all bands
            data = src.read()
            
            # Handle different band configurations
            if data.shape[0] == 1:
                # Single band (grayscale)
                img = data[0]
                # Convert to 3-channel for consistency
                img = np.stack([img, img, img], axis=-1)
            elif data.shape[0] == 3:
                # RGB
                img = np.transpose(data, (1, 2, 0))
            elif data.shape[0] == 4:
                # RGBA - remove alpha channel
                img = np.transpose(data[:3], (1, 2, 0))
            else:
                # Multiple bands - use first 3
                img = np.transpose(data[:3], (1, 2, 0))
            
            # Normalize to 0-255 range
            if img.dtype != np.uint8:
                img = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
            
            # Convert BGR to RGB (OpenCV uses BGR)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Create output path if not provided
            if output_path is None:
                base_name = Path(orthophoto_path).stem
                output_path = f"{base_name}_converted.jpg"
            
            # Save as JPG
            cv2.imwrite(output_path, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), 
                       [cv2.IMWRITE_JPEG_QUALITY, quality])
            
            print(f"✅ Converted to JPG: {output_path}")
            print(f"   Image dimensions: {img_rgb.shape[1]} x {img_rgb.shape[0]}")
            
            return output_path
            
    except Exception as e:
        print(f"❌ Error converting orthophoto: {e}")
        return None

def scale_down_image(image_path, scale_factor=0.25, output_path=None, interpolation=cv2.INTER_AREA):
    """
    Scale down image by a constant factor
    
    Args:
        image_path (str): Path to the input image
        scale_factor (float): Scaling factor (0.0-1.0)
        output_path (str): Output path for scaled image (optional)
        interpolation (int): OpenCV interpolation method
    
    Returns:
        str: Path to the scaled image
        dict: Scaling information for later use
    """
    print(f"🔄 Scaling down image by factor {scale_factor}: {image_path}")
    
    try:
        # Read the image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Get original dimensions
        original_height, original_width = img.shape[:2]
        
        # Calculate new dimensions
        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)
        
        # Scale down the image
        scaled_img = cv2.resize(img, (new_width, new_height), interpolation=interpolation)
        
        # Create output path if not provided
        if output_path is None:
            base_name = Path(image_path).stem
            output_path = f"{base_name}_scaled_{scale_factor}.jpg"
        
        # Save the scaled image
        cv2.imwrite(output_path, scaled_img)
        
        # Create scaling information
        scaling_info = {
            'original_width': original_width,
            'original_height': original_height,
            'scaled_width': new_width,
            'scaled_height': new_height,
            'scale_factor': scale_factor,
            'interpolation': interpolation
        }
        
        print(f"✅ Scaled image saved: {output_path}")
        print(f"   Original size: {original_width} x {original_height}")
        print(f"   Scaled size: {new_width} x {new_height}")
        
        return output_path, scaling_info
        
    except Exception as e:
        print(f"❌ Error scaling image: {e}")
        return None, None

def scale_up_annotations(coco_json_path, scaling_info, output_path=None):
    """
    Scale up COCO JSON annotations back to original dimensions
    
    Args:
        coco_json_path (str): Path to COCO JSON file
        scaling_info (dict): Scaling information from scale_down_image
        output_path (str): Output path for scaled annotations (optional)
    
    Returns:
        str: Path to the scaled COCO JSON file
    """
    print(f"🔄 Scaling up annotations: {coco_json_path}")
    
    try:
        # Read COCO JSON
        with open(coco_json_path, 'r') as f:
            coco_data = json.load(f)
        
        # Get scaling factor
        scale_factor = scaling_info['scale_factor']
        
        # Scale up annotations
        for annotation in coco_data.get('annotations', []):
            # Scale bounding box
            if 'bbox' in annotation:
                x, y, width, height = annotation['bbox']
                annotation['bbox'] = [
                    x / scale_factor,
                    y / scale_factor,
                    width / scale_factor,
                    height / scale_factor
                ]
            
            # Scale segmentation
            if 'segmentation' in annotation:
                if isinstance(annotation['segmentation'], list):
                    # Polygon format
                    for polygon in annotation['segmentation']:
                        for i in range(0, len(polygon), 2):
                            polygon[i] = polygon[i] / scale_factor  # x coordinate
                            polygon[i + 1] = polygon[i + 1] / scale_factor  # y coordinate
                elif isinstance(annotation['segmentation'], dict):
                    # RLE format
                    if 'counts' in annotation['segmentation']:
                        # For RLE, we need to decode, scale, and re-encode
                        # This is more complex and may require pycocotools
                        print("⚠️ RLE segmentation scaling not implemented yet")
        
        # Scale image info
        for image_info in coco_data.get('images', []):
            if 'width' in image_info and 'height' in image_info:
                image_info['width'] = int(image_info['width'] / scale_factor)
                image_info['height'] = int(image_info['height'] / scale_factor)
        
        # Create output path if not provided
        if output_path is None:
            base_name = Path(coco_json_path).stem
            output_path = f"{base_name}_scaled_up.json"
        
        # Save scaled annotations
        with open(output_path, 'w') as f:
            json.dump(coco_data, f, indent=2)
        
        print(f"✅ Scaled annotations saved: {output_path}")
        
        return output_path
        
    except Exception as e:
        print(f"❌ Error scaling annotations: {e}")
        return None

def extract_segmentation_data(coco_json_path):
    """
    Extract segmentation data from COCO JSON
    
    Args:
        coco_json_path (str): Path to COCO JSON file
    
    Returns:
        dict: Extracted segmentation data
    """
    print(f"🔄 Extracting segmentation data: {coco_json_path}")
    
    try:
        with open(coco_json_path, 'r') as f:
            coco_data = json.load(f)
        
        segmentation_data = {
            'images': coco_data.get('images', []),
            'annotations': coco_data.get('annotations', []),
            'categories': coco_data.get('categories', [])
        }
        
        print(f"✅ Extracted {len(segmentation_data['annotations'])} annotations")
        print(f"   Images: {len(segmentation_data['images'])}")
        print(f"   Categories: {len(segmentation_data['categories'])}")
        
        return segmentation_data
        
    except Exception as e:
        print(f"❌ Error extracting segmentation data: {e}")
        return None

def prepare_ground_truth_pipeline(orthophoto_path, scale_factor=0.25, output_dir="./ground_truth_prep"):
    """
    Complete pipeline for ground truth preparation
    
    Args:
        orthophoto_path (str): Path to orthophoto
        scale_factor (float): Scaling factor for annotation
        output_dir (str): Output directory
    
    Returns:
        dict: Processing results and file paths
    """
    print("🚀 Starting Ground Truth Preparation Pipeline")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    results = {
        'orthophoto_path': orthophoto_path,
        'scale_factor': scale_factor,
        'output_dir': output_dir
    }
    
    # Step 1: Convert orthophoto to JPG
    print("\n📊 Step 1: Converting orthophoto to JPG")
    jpg_path = os.path.join(output_dir, "orthophoto_converted.jpg")
    converted_path = convert_orthophoto_to_jpg(orthophoto_path, jpg_path)
    
    if converted_path is None:
        print("❌ Failed to convert orthophoto")
        return None
    
    results['converted_jpg_path'] = converted_path
    
    # Step 2: Scale down for annotation
    print("\n📏 Step 2: Scaling down for annotation")
    scaled_path = os.path.join(output_dir, "orthophoto_scaled.jpg")
    scaled_image_path, scaling_info = scale_down_image(converted_path, scale_factor, scaled_path)
    
    if scaled_image_path is None:
        print("❌ Failed to scale image")
        return None
    
    results['scaled_image_path'] = scaled_image_path
    results['scaling_info'] = scaling_info
    
    # Save scaling info for later use
    scaling_info_path = os.path.join(output_dir, "scaling_info.json")
    with open(scaling_info_path, 'w') as f:
        json.dump(scaling_info, f, indent=2)
    
    results['scaling_info_path'] = scaling_info_path
    
    print("\n✅ Ground Truth Preparation Pipeline Completed!")
    print(f"\n📁 Output files:")
    print(f"   Converted JPG: {converted_path}")
    print(f"   Scaled JPG: {scaled_image_path}")
    print(f"   Scaling info: {scaling_info_path}")
    print(f"\n📋 Next steps:")
    print(f"   1. Upload {scaled_image_path} to Roboflow for annotation")
    print(f"   2. Export annotations as COCO JSON")
    print(f"   3. Use scale_up_annotations() to scale back to original size")
    
    return results

def visualize_preprocessing_results(results):
    """
    Visualize the preprocessing results
    
    Args:
        results (dict): Results from prepare_ground_truth_pipeline
    """
    if results is None:
        print("❌ No results to visualize")
        return
    
    try:
        # Load images
        original_img = cv2.imread(results['converted_jpg_path'])
        scaled_img = cv2.imread(results['scaled_image_path'])
        
        # Convert BGR to RGB for matplotlib
        original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        scaled_img_rgb = cv2.cvtColor(scaled_img, cv2.COLOR_BGR2RGB)
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        axes[0].imshow(original_img_rgb)
        axes[0].set_title(f'Original ({original_img.shape[1]} x {original_img.shape[0]})')
        axes[0].axis('off')
        
        axes[1].imshow(scaled_img_rgb)
        axes[1].set_title(f'Scaled ({scaled_img.shape[1]} x {scaled_img.shape[0]})')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(results['output_dir'], 'preprocessing_visualization.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Visualization saved: {os.path.join(results['output_dir'], 'preprocessing_visualization.png')}")
        
    except Exception as e:
        print(f"❌ Error creating visualization: {e}")

# Example usage
if __name__ == "__main__":
    # Example usage
    orthophoto_path = "path/to/your/orthophoto.tif"  # UPDATE THIS PATH
    
    # Run the complete pipeline
    results = prepare_ground_truth_pipeline(orthophoto_path, scale_factor=0.25)
    
    if results:
        # Visualize results
        visualize_preprocessing_results(results)
        
        # Example of scaling up annotations (after you get COCO JSON from Roboflow)
        # coco_json_path = "path/to/your/annotations.json"
        # scaled_annotations = scale_up_annotations(coco_json_path, results['scaling_info'])
        # segmentation_data = extract_segmentation_data(scaled_annotations) 