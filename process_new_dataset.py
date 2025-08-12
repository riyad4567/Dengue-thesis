#!/usr/bin/env python3
"""
Script to process new orthophoto dataset for dengue breeding site detection
"""

import os
import rasterio
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Import our utilities
from utils.gdal_alternative import *
from utils.rasterio_orthophoto_processor import *

def process_new_orthophoto(orthophoto_path, output_base_dir="/kaggle/working/"):
    """
    Process a new orthophoto dataset for inference
    """
    print("🚀 Starting processing of new orthophoto dataset...")
    
    # Step 1: Analyze the orthophoto
    print("\n📊 Step 1: Analyzing orthophoto...")
    try:
        orthophoto_info = read_geotiff_with_rasterio(orthophoto_path)
        print(f"✅ Orthophoto loaded successfully!")
        print(f"   Dimensions: {orthophoto_info['width']} x {orthophoto_info['height']}")
        print(f"   Number of bands: {orthophoto_info['bands']}")
        
        geo_info = get_geotransform_info(orthophoto_path)
        print(f"   Geographic info: Origin=({geo_info['origin_x']:.6f}, {geo_info['origin_y']:.6f})")
        
    except Exception as e:
        print(f"❌ Error reading orthophoto: {e}")
        return False
    
    # Step 2: Generate tiles for object detection (512x512, no overlap)
    print("\n🔍 Step 2: Generating tiles for object detection...")
    obj_detection_dir = os.path.join(output_base_dir, "obj_detection_tiles")
    os.makedirs(obj_detection_dir, exist_ok=True)
    
    try:
        # For object detection: 512x512 tiles, no overlap
        tile_size_obj = 512
        generate_tiles_from_ortho_rasterio(
            orthophoto_path, 
            tile_size_obj, 
            obj_detection_dir, 
            [], [], {}, {}  # Empty arrays since we're not filtering
        )
        
        # Convert to JPG
        obj_detection_jpg_dir = os.path.join(output_base_dir, "obj_detection_tiles_JPG")
        convert_tif_to_jpg_rasterio(obj_detection_dir, obj_detection_jpg_dir)
        print(f"✅ Object detection tiles created: {len(os.listdir(obj_detection_jpg_dir))} files")
        
    except Exception as e:
        print(f"❌ Error generating object detection tiles: {e}")
    
    # Step 3: Generate tiles for building segmentation (2048x2048, 50% overlap)
    print("\n🏢 Step 3: Generating tiles for building segmentation...")
    building_seg_dir = os.path.join(output_base_dir, "building_seg_tiles")
    os.makedirs(building_seg_dir, exist_ok=True)
    
    try:
        # For building segmentation: 2048x2048 tiles, 50% overlap
        tile_size_building = 2048
        generate_tiles_from_ortho_rasterio(
            orthophoto_path, 
            tile_size_building, 
            building_seg_dir, 
            [], [], {}, {}  # Empty arrays since we're not filtering
        )
        
        # Convert to JPG
        building_seg_jpg_dir = os.path.join(output_base_dir, "building_seg_tiles_JPG")
        convert_tif_to_jpg_rasterio(building_seg_dir, building_seg_jpg_dir)
        print(f"✅ Building segmentation tiles created: {len(os.listdir(building_seg_jpg_dir))} files")
        
    except Exception as e:
        print(f"❌ Error generating building segmentation tiles: {e}")
    
    # Step 4: Create summary report
    print("\n📋 Step 4: Creating summary report...")
    create_summary_report(output_base_dir, orthophoto_info, geo_info)
    
    print("\n🎉 Processing completed successfully!")
    print("\n📁 Output directories:")
    print(f"   Object Detection tiles: {obj_detection_jpg_dir}")
    print(f"   Building Segmentation tiles: {building_seg_jpg_dir}")
    
    return True

def create_summary_report(output_base_dir, orthophoto_info, geo_info):
    """
    Create a summary report of the processing
    """
    report_path = os.path.join(output_base_dir, "processing_report.txt")
    
    with open(report_path, 'w') as f:
        f.write("=== DENGUE BREEDING SITE DETECTION - PROCESSING REPORT ===\n\n")
        f.write(f"Orthophoto Dimensions: {orthophoto_info['width']} x {orthophoto_info['height']}\n")
        f.write(f"Number of Bands: {orthophoto_info['bands']}\n")
        f.write(f"Geographic Origin: ({geo_info['origin_x']:.6f}, {geo_info['origin_y']:.6f})\n")
        f.write(f"Pixel Size: {geo_info['pixel_width']} x {geo_info['pixel_height']}\n\n")
        
        # Count files in output directories
        obj_detection_jpg_dir = os.path.join(output_base_dir, "obj_detection_tiles_JPG")
        building_seg_jpg_dir = os.path.join(output_base_dir, "building_seg_tiles_JPG")
        
        if os.path.exists(obj_detection_jpg_dir):
            obj_count = len([f for f in os.listdir(obj_detection_jpg_dir) if f.endswith('.jpg')])
            f.write(f"Object Detection Tiles: {obj_count} files\n")
        
        if os.path.exists(building_seg_jpg_dir):
            building_count = len([f for f in os.listdir(building_seg_jpg_dir) if f.endswith('.jpg')])
            f.write(f"Building Segmentation Tiles: {building_count} files\n")
        
        f.write("\n=== NEXT STEPS ===\n")
        f.write("1. Use object detection tiles for YOLOv9 training/inference\n")
        f.write("2. Use building segmentation tiles for YOLOv8/YOLOv11 training/inference\n")
        f.write("3. Run post-processing with run.ipynb\n")
        f.write("4. Use seg_accuracy.m for final evaluation\n")
    
    print(f"✅ Summary report created: {report_path}")

def main():
    """
    Main function to process new dataset
    """
    # Update this path to your orthophoto file
    orthophoto_path = "/kaggle/input/your-dataset/orthophoto.tif"  # UPDATE THIS PATH
    
    # Process the dataset
    success = process_new_orthophoto(orthophoto_path)
    
    if success:
        print("\n✅ Dataset processing completed successfully!")
        print("\n📋 Next steps:")
        print("1. Upload object detection tiles to Roboflow for annotation (if training)")
        print("2. Upload building segmentation tiles to Roboflow for annotation (if training)")
        print("3. Use pre-trained models for inference (if testing)")
        print("4. Run run.ipynb for post-processing")
    else:
        print("\n❌ Dataset processing failed. Please check the error messages above.")

if __name__ == "__main__":
    main() 