import numpy as np
from scipy.spatial import ConvexHull

class SilhouetteFinder:
    """
    A reusable class to determine which 2D points lie on the convex hull (silhouette)
    of different point sets. No state is kept between calls.
    """
    
    def __init__(self):
        """Create a reusable silhouette finder object."""
        pass  # no state is stored
    
    def get_silhouette_mask(self, vertices: np.ndarray) -> np.ndarray:
        """
        Compute which points are on the convex hull (silhouette) of the given 2D points.
        
        Parameters
        ----------
        vertices : np.ndarray
            Shape (n, 2) array of 2D points (x, y coordinates)
            
        Returns
        -------
        np.ndarray
            Shape (n,) array of integers:
            1 = point is on the convex hull (silhouette)
            0 = point is inside / not on the hull
            
        Examples
        --------
        >>> finder = SilhouetteFinder()
        >>> points1 = np.array([[0,0], [1,0], [0,1], [0.5,0.5]])
        >>> mask1 = finder.get_silhouette_mask(points1)
        >>> print(mask1)           # e.g. [1, 1, 1, 0]
        
        >>> points2 = np.random.rand(100, 2) * 10
        >>> mask2 = finder.get_silhouette_mask(points2)  # works on completely different set
        """
        if not isinstance(vertices, np.ndarray):
            vertices = np.asarray(vertices, dtype=float)
            
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            raise ValueError("vertices must be a 2D array with shape (n, 2)")
            
        n = vertices.shape[0]
        
        if n < 3:
            # 0, 1 or 2 points → everything is "on the hull"
            return np.ones(n, dtype=np.int8)
        
        try:
            hull = ConvexHull(vertices, qhull_options='QJ')  # QJ helps with precision issues
            mask = np.zeros(n, dtype=np.int8)
            mask[hull.vertices] = 1
            return mask
            
        except Exception as e:
            # Common degenerate cases: collinear points, very flat distributions
            err_str = str(e).lower()
            if "degenerate" in err_str or "initial simplex" in err_str:
                # All points collinear or coplanar → treat as all on hull
                return np.ones(n, dtype=np.int8)
            else:
                raise RuntimeError(f"ConvexHull failed: {e}") from e


# ────────────────────────────────────────────────
# Example usage:
"""
if __name__ == "__main__":
    finder = SilhouetteFinder()

    # First set of points
    pts1 = np.array([
        [0, 0],
        [10, 0],
        [5, 8],
        [2, 3],
        [8, 4],
        [5, 1]
    ])
    mask1 = finder.get_silhouette_mask(pts1)
    print("Mask 1:", mask1)          # should mark the outer triangle

    # Completely different set
    pts2 = np.random.uniform(-5, 5, (200, 2))
    mask2 = finder.get_silhouette_mask(pts2)
    print("Number of hull points:", mask2.sum())
"""