###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Converters that write public datasets in the per-frame layout ``FrameFolder_Multi`` reads.

Layout: ``ROOT/<scene>/<sequence>/{NNNNNN_rgb.png, NNNNNN_depth.npy, NNNNNN_cam.npz}``. The depth is
float32 meters with 0 for invalid pixels. The cam file holds ``intrinsics`` (3x3) and ``pose`` (4x4
camera to world, OpenCV axes: x right, y down, z forward).
"""
