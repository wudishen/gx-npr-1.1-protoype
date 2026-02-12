# obj_loader.py
import numpy as np
from typing import Optional, Tuple, List

class OBJLoader:
    """
    A simple OOP class to load vertex data (and optionally faces) from a .obj file
    into NumPy arrays.
    
    Supports:
    - Vertices (v)
    - Vertex normals (vn) - optional
    - Faces (f) - optional, assumes triangular or quad faces
    """
    
    def __init__(self, filename: str):
        self.filename = filename
        self.vertices: np.ndarray = np.array([])
        self.normals: Optional[np.ndarray] = None
        self.faces: Optional[np.ndarray] = None
        self._load()

    def _load(self):
        """Internal method to parse the OBJ file."""
        vertices_list: List[List[float]] = []
        normals_list: List[List[float]] = []
        faces_list: List[List[int]] = []
        
        has_normals = False

        with open(self.filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split()
                if parts[0] == 'v':
                    vertices_list.append([float(x) for x in parts[1:4]])
                
                elif parts[0] == 'vn':
                    normals_list.append([float(n) for n in parts[1:4]])
                    has_normals = True
                
                elif parts[0] == 'f':
                    face = []
                    for vert in parts[1:]:
                        v_idx = int(vert.split('/')[0]) - 1
                        face.append(v_idx)
                    faces_list.append(face)

        self.vertices = np.array(vertices_list, dtype=np.float32)
        
        if faces_list:
            self.faces = np.array(faces_list, dtype=np.int32)
        
        if has_normals and normals_list:
            self.normals = np.array(normals_list, dtype=np.float32)

    # ... (keep all the other properties and methods like num_vertices, get_vertex_data, etc.)