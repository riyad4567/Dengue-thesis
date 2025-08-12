import os
import numpy as np
from pathlib import Path

def segmentation_to_bbox(segmentation_points):
    """
    Convert segmentation points to axis-aligned bounding box format.
    
    Args:
        segmentation_points: List of normalized coordinates [x1, y1, x2, y2, ..., xn, yn]
    
    Returns:
        Tuple of (x_center, y_center, width, height) in normalized format
    """
    if len(segmentation_points) < 4 or len(segmentation_points) % 2 != 0:
        return None
    
    # Reshape points into (x, y) pairs
    points = np.array(segmentation_points).reshape(-1, 2)
    
    # Get min/max coordinates
    x_min = np.min(points[:, 0])
    x_max = np.max(points[:, 0])
    y_min = np.min(points[:, 1])
    y_max = np.max(points[:, 1])
    
    # Calculate center, width, height
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    width = x_max - x_min
    height = y_max - y_min
    
    return x_center, y_center, width, height

def convert_file(input_path, output_path):
    """
    Convert a single segmentation file to YOLOv9 bbox format.
    
    Args:
        input_path: Path to input segmentation file
        output_path: Path to output bbox file
    
    Returns:
        bool: True if conversion successful, False otherwise
    """
    try:
        with open(input_path, 'r') as f:
            lines = f.readlines()
        
        # Filter out empty lines
        lines = [line.strip() for line in lines if line.strip()]
        
        if not lines:
            return False  # Skip empty files
        
        converted_lines = []
        
        for line in lines:
            parts = line.split()
            
            if len(parts) < 3:  # Need at least class_id + 2 coordinates
                continue
                
            class_id = parts[0]
            coordinates = [float(x) for x in parts[1:]]
            
            # Convert segmentation to bbox
            bbox = segmentation_to_bbox(coordinates)
            
            if bbox is None:
                continue
                
            x_center, y_center, width, height = bbox
            
            # Format: class_id x_center y_center width height
            converted_line = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            converted_lines.append(converted_line)
        
        if not converted_lines:
            return False  # Skip if no valid conversions
        
        # Write converted data
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            f.write('\n'.join(converted_lines) + '\n')
        
        return True
        
    except Exception as e:
        print(f"Error processing {input_path}: {str(e)}")
        return False

def convert_directory(input_dir, output_dir="converted_bbox"):
    """
    Convert all segmentation files in a directory to YOLOv9 bbox format.
    
    Args:
        input_dir: Directory containing segmentation files
        output_dir: Directory to save converted files
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return
    
    # Get all text files in the directory
    txt_files = list(input_path.glob("*.txt"))
    
    if not txt_files:
        print(f"No .txt files found in '{input_dir}'")
        return
    
    successful_conversions = 0
    skipped_files = 0
    
    print(f"Found {len(txt_files)} files to process...")
    
    for txt_file in txt_files:
        output_file = output_path / txt_file.name
        
        if convert_file(txt_file, output_file):
            successful_conversions += 1
            print(f"✓ Converted: {txt_file.name}")
        else:
            skipped_files += 1
            print(f"⚠ Skipped (empty/invalid): {txt_file.name}")
    
    print(f"\nConversion complete!")
    print(f"Successfully converted: {successful_conversions} files")
    print(f"Skipped (empty/invalid): {skipped_files} files")
    print(f"Output directory: {output_path.absolute()}")

def main():
    """
    Main function to run the converter.
    Modify the input_directory path below to match your files location.
    """
    
    # Change this path to your input directory containing segmentation files
    output_directory = r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\ObjectTruth\segmentation_files'  # Replace with your directory path
    input_directory = r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\ObjectTruth\labels'        # Output folder name
    
    print("Segmentation to YOLOv9 BBox Converter")
    print("=" * 40)
    
    # Check if input directory exists
    if not os.path.exists(input_directory):
        print(f"Input directory '{input_directory}' not found.")
        print("Please update the 'input_directory' variable in the script with the correct path.")
        return
    
    # Convert all files
    convert_directory(input_directory, output_directory)

if __name__ == "__main__":
    main()