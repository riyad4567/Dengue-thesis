#!/usr/bin/env python3
"""
Example script for ground truth preprocessing
Use this to prepare your orthophoto for annotation in Roboflow
"""

import os
import cv2
import numpy as np
from utils.ground_truth_preprocessing import *

def main():
    """
    Main function to demonstrate ground truth preprocessing
    """
    print("🚀 Ground Truth Preprocessing Example")
    print("=" * 50)
    
    # Update this path to your orthophoto file
    orthophoto_path = "/kaggle/input/your-dataset/orthophoto.tif"  # UPDATE THIS PATH
    
    # Check if file exists
    if not os.path.exists(orthophoto_path):
        print(f"❌ Orthophoto not found: {orthophoto_path}")
        print("Please update the orthophoto_path variable with your actual file path")
        return
    
    # Step 1: Convert orthophoto to JPG
    print("\n📊 Step 1: Converting orthophoto to JPG")
    converted_path = convert_orthophoto_to_jpg(orthophoto_path)
    
    if converted_path is None:
        print("❌ Failed to convert orthophoto")
        return
    
    # Step 2: Scale down for annotation
    print("\n📏 Step 2: Scaling down for annotation")
    scale_factor = 0.25  # You can adjust this (0.1 to 0.5 recommended)
    scaled_path, scaling_info = scale_down_image(converted_path, scale_factor)
    
    if scaled_path is None:
        print("❌ Failed to scale image")
        return
    
    # Step 3: Create output summary
    print("\n📋 Step 3: Creating summary")
    output_dir = "./ground_truth_prep"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save scaling info
    scaling_info_path = os.path.join(output_dir, "scaling_info.json")
    import json
    with open(scaling_info_path, 'w') as f:
        json.dump(scaling_info, f, indent=2)
    
    # Create summary report
    summary_path = os.path.join(output_dir, "preprocessing_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("=== GROUND TRUTH PREPROCESSING SUMMARY ===\n\n")
        f.write(f"Original orthophoto: {orthophoto_path}\n")
        f.write(f"Converted JPG: {converted_path}\n")
        f.write(f"Scaled JPG: {scaled_path}\n")
        f.write(f"Scaling factor: {scale_factor}\n")
        f.write(f"Scaling info: {scaling_info_path}\n\n")
        f.write("=== NEXT STEPS ===\n")
        f.write("1. Upload the scaled JPG to Roboflow for annotation\n")
        f.write("2. Annotate buildings with polygons\n")
        f.write("3. Export as COCO JSON format\n")
        f.write("4. Use scale_up_annotations() to scale back to original size\n")
    
    print("\n✅ Preprocessing completed successfully!")
    print(f"\n📁 Output files:")
    print(f"   Converted JPG: {converted_path}")
    print(f"   Scaled JPG: {scaled_path}")
    print(f"   Scaling info: {scaling_info_path}")
    print(f"   Summary: {summary_path}")
    
    print(f"\n📋 Next steps:")
    print(f"   1. Upload {scaled_path} to Roboflow")
    print(f"   2. Annotate buildings with polygons")
    print(f"   3. Export as COCO JSON")
    print(f"   4. Use the scaling info to scale annotations back")
    
    # Example of how to scale up annotations later
    print(f"\n💡 Example of scaling up annotations:")
    print(f"   # After you get COCO JSON from Roboflow:")
    print(f"   # coco_json_path = 'path/to/your/annotations.json'")
    print(f"   # scaled_annotations = scale_up_annotations(coco_json_path, scaling_info)")

def demonstrate_annotation_scaling():
    """
    Demonstrate how to scale up annotations after getting them from Roboflow
    """
    print("\n🔄 Annotation Scaling Example")
    print("=" * 40)
    
    # This is an example of how to scale up annotations
    # You would use this after getting COCO JSON from Roboflow
    
    # Example scaling info (this would come from your preprocessing)
    scaling_info = {
        'original_width': 16000,
        'original_height': 12000,
        'scaled_width': 4000,
        'scaled_height': 3000,
        'scale_factor': 0.25
    }
    
    # Example COCO JSON path (replace with your actual file)
    coco_json_path = "path/to/your/roboflow_annotations.json"
    
    if os.path.exists(coco_json_path):
        print(f"Scaling up annotations from: {coco_json_path}")
        scaled_annotations = scale_up_annotations(coco_json_path, scaling_info)
        
        if scaled_annotations:
            print(f"✅ Scaled annotations saved to: {scaled_annotations}")
            
            # Extract segmentation data
            segmentation_data = extract_segmentation_data(scaled_annotations)
            if segmentation_data:
                print(f"✅ Extracted {len(segmentation_data['annotations'])} annotations")
    else:
        print(f"⚠️ COCO JSON file not found: {coco_json_path}")
        print("This is expected - you need to get this from Roboflow first")

if __name__ == "__main__":
    # Run the main preprocessing
    main()
    
    # Demonstrate annotation scaling (commented out since you don't have annotations yet)
    # demonstrate_annotation_scaling() 