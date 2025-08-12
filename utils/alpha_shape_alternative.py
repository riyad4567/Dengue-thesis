import numpy as np
from shapely.geometry import Point, Polygon
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt

def alpha_shape_alternative(points, alpha=2.0):
    """
    Alternative to alphashape using scipy and shapely
    Creates a convex hull or simplified boundary around points
    """
    if len(points) < 3:
        return None
    
    # Convert to numpy array
    points = np.array(points)
    
    # Create convex hull
    try:
        hull = ConvexHull(points)
        hull_points = points[hull.vertices]
        
        # Create polygon from hull points
        polygon = Polygon(hull_points)
        
        # Simplify the polygon to reduce complexity
        simplified_polygon = polygon.simplify(tolerance=alpha)
        
        return simplified_polygon
        
    except Exception as e:
        print(f"Error creating alpha shape: {e}")
        return None

def create_boundary_from_points(points, method='convex_hull'):
    """
    Create boundary from points using different methods
    """
    if method == 'convex_hull':
        return alpha_shape_alternative(points)
    elif method == 'simple_polygon':
        # Create simple polygon from points
        if len(points) >= 3:
            return Polygon(points)
    return None

# Example usage
if __name__ == "__main__":
    # Test with sample points
    sample_points = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)]
    boundary = alpha_shape_alternative(sample_points)
    print(f"Created boundary: {boundary}") 