"""Digital OR: turn a real operating room into an interactive 3D scene with a robot overlay.

Pipeline stages (one module each):
    ingest          -> video to frames
    reconstruction  -> camera poses (SfM / COLMAP) and Gaussian Splatting training
    viewer          -> interactive 3D viewer
    robot           -> robot pose and overlay in the scene
    config          -> shared paths and parameters
"""

__version__ = "0.1.0"
