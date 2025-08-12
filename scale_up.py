# import json
# from pathlib import Path

# def scale_up_coco_annotations(
#     input_coco_json: str,
#     scaling_info_json: str,
#     output_coco_json: str = None
# ) -> dict:
#     """
#     Scale up COCO annotations (bbox & segmentation) by the inverse of the scale factor.
#     Returns the full COCO dict so you can inspect or extract fields afterwards.
#     """
#     # load scaling info
#     with open(scaling_info_json, 'r') as f:
#         scaling_info = json.load(f)
#     scale = scaling_info['scale_factor']
    
#     # load annotations
#     with open(input_coco_json, 'r') as f:
#         coco = json.load(f)
    
#     # scale up bboxes and segmentations
#     for ann in coco.get('annotations', []):
#         # bbox = [x, y, w, h]
#         if 'bbox' in ann:
#             x,y,w,h = ann['bbox']
#             ann['bbox'] = [x/scale, y/scale, w/scale, h/scale]
        
#         # segmentation = list of polygons
#         seg = ann.get('segmentation')
#         if isinstance(seg, list):
#             new_seg = []
#             for poly in seg:
#                 # poly is a flat list [x1,y1,x2,y2,...]
#                 new_seg.append([coord/scale for coord in poly])
#             ann['segmentation'] = new_seg
    
#     # also adjust image size metadata
#     for img in coco.get('images', []):
#         if 'width' in img and 'height' in img:
#             img['width']  = int(img['width']  / scale)
#             img['height'] = int(img['height'] / scale)
    
#     # write output JSON
#     if output_coco_json is None:
#         base = Path(input_coco_json).stem
#         output_coco_json = f"{base}_scaled_up.json"
#     with open(output_coco_json, 'w') as f:
#         json.dump(coco, f, indent=2)
    
#     print(f"✅  Scaled-up annotations saved to {output_coco_json}")
#     return coco

# if __name__ == "__main__":
#     # Paths—update these to your actual files
#     downscaled_json = r"F:\Dhanmondi-orthophoto.v4i.coco-segmentation\train\_annotations.coco.json"
#     scaling_info    = r"D:\Dev\Dengue-Breeding-Site-Identification\scaling_info.json"
#     output_json     = r"D:\Dev\Dengue-Breeding-Site-Identification\train_annotations_scaled_up.json"

#     coco_data = scale_up_coco_annotations(downscaled_json, scaling_info, output_json)
    
#     # Example: extract first 5 segmentation polygons
#     segs = [ann['segmentation'] for ann in coco_data['annotations'][:5]]
#     print("First 5 scaled-up segmentations:", segs)




# import json
# from pathlib import Path

# def extract_and_scale_segmentations(
#     coco_json_path: str,
#     scaling_info_path: str,
#     labels_txt_path: str = "labels.txt"
# ):
#     # load scaling info
#     with open(scaling_info_path) as f:
#         scaling_info = json.load(f)
#     scale = scaling_info["scale_factor"]

#     # load downscaled COCO JSON
#     with open(coco_json_path) as f:
#         coco = json.load(f)

#     lines = []
#     for ann in coco.get("annotations", []):
#         segs = ann.get("segmentation", [])
#         if not isinstance(segs, list):
#             # skip RLE or other formats
#             continue

#         # flatten all polygons for this annotation
#         for poly in segs:
#             # poly is [x1,y1,x2,y2,...]
#             scaled = [coord / scale for coord in poly]
#             # build line: "x1 y1 x2 y2 ..."
#             pts = " ".join(f"{p:.2f}" for p in scaled)
#             lines.append(pts)

#     # write labels.txt
#     with open(labels_txt_path, "w") as f:
#         f.write("\n".join(lines))

#     print(f"✅ Wrote {len(lines)} segmentation entries to {labels_txt_path}")

# if __name__ == "__main__":
#     downscaled_json = r"f:\Dhanmondi-orthophoto.v5i.coco-segmentation\train\_annotations.coco.json"
#     scaling_info    = r"d:\Dev\Dengue-Breeding-Site-Identification\scaling_info.json"
#     labels_out      = r"d:\Dev\Dengue-Breeding-Site-Identification\labels.txt"

#     extract_and_scale_segmentations(downscaled_json, scaling_info, labels_out)




import json
import numpy as np
from pathlib import Path
from typing import List, Tuple

def polygon_to_quadrilateral(polygon: List[float]) -> List[int]:
    """
    Convert a polygon to a quadrilateral (4 points) with integer coordinates.
    
    Args:
        polygon: List of coordinates [x1, y1, x2, y2, ..., xn, yn]
    
    Returns:
        List of 8 integers representing quadrilateral [x1, y1, x2, y2, x3, y3, x4, y4]
    """
    if len(polygon) < 6:  # Need at least 3 points (6 coordinates)
        return None
    
    # Reshape to points array
    points = np.array(polygon).reshape(-1, 2)
    
    if len(points) == 4:
        # Already a quadrilateral, just convert to int
        quad_points = points.flatten()
        return [int(round(coord)) for coord in quad_points]
    
    # Find the bounding rectangle corners
    x_coords = points[:, 0]
    y_coords = points[:, 1]
    
    min_x, max_x = np.min(x_coords), np.max(x_coords)
    min_y, max_y = np.min(y_coords), np.max(y_coords)
    
    # Create quadrilateral from bounding rectangle
    # Order: top-left, top-right, bottom-right, bottom-left
    quadrilateral = [
        int(round(min_x)), int(round(min_y)),  # top-left
        int(round(max_x)), int(round(min_y)),  # top-right
        int(round(max_x)), int(round(max_y)),  # bottom-right
        int(round(min_x)), int(round(max_y))   # bottom-left
    ]
    
    return quadrilateral

def polygon_to_quadrilateral_advanced(polygon: List[float]) -> List[int]:
    """
    Convert a polygon to quadrilateral using convex hull approach for better approximation.
    
    Args:
        polygon: List of coordinates [x1, y1, x2, y2, ..., xn, yn]
    
    Returns:
        List of 8 integers representing quadrilateral [x1, y1, x2, y2, x3, y3, x4, y4]
    """
    if len(polygon) < 6:  # Need at least 3 points (6 coordinates)
        return None
    
    # Reshape to points array
    points = np.array(polygon).reshape(-1, 2)
    
    if len(points) == 4:
        # Already a quadrilateral, just convert to int
        quad_points = points.flatten()
        return [int(round(coord)) for coord in quad_points]
    
    # Find the 4 extreme points (most distant in each direction)
    # This creates a better quadrilateral approximation than just bounding box
    
    # Find extreme points
    leftmost = points[np.argmin(points[:, 0])]
    rightmost = points[np.argmax(points[:, 0])]
    topmost = points[np.argmin(points[:, 1])]
    bottommost = points[np.argmax(points[:, 1])]
    
    # Create quadrilateral from extreme points
    # Order the points to form a proper quadrilateral
    extreme_points = np.array([leftmost, topmost, rightmost, bottommost])
    
    # Sort points to create a proper quadrilateral (clockwise from top-left)
    center = np.mean(extreme_points, axis=0)
    
    # Calculate angles from center to each point
    angles = np.arctan2(extreme_points[:, 1] - center[1], 
                       extreme_points[:, 0] - center[0])
    
    # Sort points by angle to get proper order
    sorted_indices = np.argsort(angles)
    sorted_points = extreme_points[sorted_indices]
    
    # Flatten and convert to integers
    quadrilateral = sorted_points.flatten()
    return [int(round(coord)) for coord in quadrilateral]

def extract_and_convert_to_quadrilaterals(
    coco_json_path: str,
    scaling_info_path: str,
    labels_txt_path: str = "quadrilateral_labels.txt",
    use_advanced_method: bool = False
):
    """
    Extract COCO segmentations and convert them to quadrilaterals with integer coordinates.
    
    Args:
        coco_json_path: Path to COCO JSON file
        scaling_info_path: Path to scaling info JSON
        labels_txt_path: Output file path
        use_advanced_method: If True, use advanced quadrilateral approximation
    """
    
    # Load scaling info
    try:
        with open(scaling_info_path) as f:
            scaling_info = json.load(f)
        scale = scaling_info["scale_factor"]
        print(f"Using scale factor: {scale}")
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        print(f"Warning: Could not load scaling info ({e}). Using scale = 1.0")
        scale = 1.0

    # Load downscaled COCO JSON
    try:
        with open(coco_json_path) as f:
            coco = json.load(f)
        print(f"Loaded COCO JSON with {len(coco.get('annotations', []))} annotations")
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error loading COCO JSON: {e}")
        return

    lines = []
    skipped_count = 0
    
    for i, ann in enumerate(coco.get("annotations", [])):
        segs = ann.get("segmentation", [])
        
        if not isinstance(segs, list):
            # Skip RLE or other formats
            skipped_count += 1
            continue

        # Process each polygon in the segmentation
        for poly in segs:
            if len(poly) < 6:  # Need at least 3 points
                skipped_count += 1
                continue
                
            # Scale the polygon coordinates
            scaled_poly = [coord / scale for coord in poly]
            
            # Convert to quadrilateral
            if use_advanced_method:
                quad = polygon_to_quadrilateral_advanced(scaled_poly)
            else:
                quad = polygon_to_quadrilateral(scaled_poly)
            
            if quad is None:
                skipped_count += 1
                continue
            
            # Format as space-separated integers
            line = " ".join(map(str, quad))
            lines.append(line)

    # Write quadrilateral labels
    try:
        with open(labels_txt_path, "w") as f:
            f.write("\n".join(lines))
        
        print(f"✅ Successfully converted {len(lines)} segmentations to quadrilaterals")
        print(f"📁 Output saved to: {labels_txt_path}")
        if skipped_count > 0:
            print(f"⚠️  Skipped {skipped_count} invalid/unsupported annotations")
            
    except Exception as e:
        print(f"Error writing output file: {e}")

def preview_conversion(coco_json_path: str, scaling_info_path: str, num_samples: int = 5):
    """
    Preview the conversion results for a few samples.
    """
    print("=" * 50)
    print("PREVIEW MODE - Showing first few conversions")
    print("=" * 50)
    
    # Load files
    try:
        with open(scaling_info_path) as f:
            scaling_info = json.load(f)
        scale = scaling_info["scale_factor"]
    except:
        scale = 1.0
    
    with open(coco_json_path) as f:
        coco = json.load(f)
    
    count = 0
    for ann in coco.get("annotations", []):
        if count >= num_samples:
            break
            
        segs = ann.get("segmentation", [])
        if not isinstance(segs, list):
            continue
            
        for poly in segs:
            if count >= num_samples:
                break
                
            if len(poly) < 6:
                continue
                
            scaled_poly = [coord / scale for coord in poly]
            quad = polygon_to_quadrilateral(scaled_poly)
            
            if quad is None:
                continue
                
            print(f"\nSample {count + 1}:")
            print(f"Original points: {len(poly)//2} points")
            print(f"Original (first 8 coords): {[f'{x:.2f}' for x in poly[:8]]}")
            print(f"Quadrilateral: {quad}")
            
            count += 1

if __name__ == "__main__":
    # Configuration
    downscaled_json = r"f:\Dhanmondi-orthophoto.v5i.coco-segmentation\train\_annotations.coco.json"
    scaling_info    = r"d:\Dev\Dengue-Breeding-Site-Identification\scaling_info.json"
    labels_out      = r"d:\Dev\Dengue-Breeding-Site-Identification\quadrilateral_labels.txt"
    
    # Show preview first
    print("Previewing conversion...")
    preview_conversion(downscaled_json, scaling_info, num_samples=3)
    
    # Ask user to proceed
    proceed = input("\nProceed with full conversion? (y/n): ").lower().strip()
    
    if proceed in ['y', 'yes']:
        # Choose method
        method_choice = input("Use advanced quadrilateral method? (y/n): ").lower().strip()
        use_advanced = method_choice in ['y', 'yes']
        
        # Run full conversion
        extract_and_convert_to_quadrilaterals(
            downscaled_json, 
            scaling_info, 
            labels_out,
            use_advanced_method=use_advanced
        )
    else:
        print("Conversion cancelled.")