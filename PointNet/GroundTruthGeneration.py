import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
from scipy.interpolate import splprep, splev
from typing import Tuple, List