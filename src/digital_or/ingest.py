"""Ingest: turn multi-angle videos (or point clouds) into inputs for reconstruction.

TODO: extract frames from each video at a fixed rate (OpenCV or ffmpeg).
TODO: drop blurry or duplicate frames (e.g. variance of the Laplacian).
TODO: load point clouds (.ply / .pcd) with open3d as an alternative input.
"""
