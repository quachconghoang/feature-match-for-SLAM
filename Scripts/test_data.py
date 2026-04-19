#%%
import os
import sys
from pathlib import Path

import numpy as np
import cv2 as cv
from skimage import io
import json
from matplotlib import pyplot as plt
from scipy.optimize import linear_sum_assignment

from SlamUtils.transformation import pos_quats2SEs, pos_quats2SE_matrices, pose2motion, SEs2ses, line2mat, tartan2kitti
from SlamUtils.Loader.TartanAir import rootDIR, getDataSequences, getDataLists, tartan_camExtr
from Scripts.script_gendata_json import genFullSequences


from third_party.SuperGluePretrainedNetwork.models.utils import (make_matching_plot_fast, frame2tensor)
from matchers.utils import camExtr, camIntr, getPoint3D
from matchers.image_proc_2D import matching, dnn_device, getSuperPoints_v2
from matchers.image_proc_3D import cal_Point_Project_TartanCam


# check tartanair_data.json is not available in rootDIR
if not Path(rootDIR + 'tartanair_data.json').is_file():
    print("tartanair_data.json does not exist")
    genFullSequences(rootDIR)


#%%
import gtsam
from gtsam import Point2, Point3, Rot3, Pose3, Cal3_S2, Values
from gtsam import PinholeCameraCal3_S2

# from config import camera, RGBDImage, PointCloud,  Image
K = Cal3_S2(320, 320, 0.0, 320, 240)
files_rgb_left, files_rgb_right, files_depth_left, poses_quad, poses_mat44 = [], [], [], [], []

#%%
# path = os.path.join(rootDIR,'carwelding','Hard', 'P002', '')
# files_rgb_left, files_rgb_right, files_depth_left, poses_quad = getDataLists(dir=path, skip=5)
# poses_mat44 = pos_quats2SE_matrices(poses_quad)

with open(rootDIR + 'tartanair_data.json', 'r') as fp:
    db = json.load(fp)

sce = 'office'
lv = 'Easy'
traj_name = db[sce][lv][0]
path = os.path.join(rootDIR, sce, lv, traj_name, '')

files_rgb_left, files_rgb_right, files_depth_left, poses_quad = getDataLists(dir=path, skip=5)
poses_mat44 = pos_quats2SE_matrices(poses_quad)

def getFrameInfo(id):
    frame = {   'color': io.imread(files_rgb_left[id]),
                'depth': np.load(files_depth_left[id]),
                'transform': poses_mat44[id],
                'intr': camIntr,
                'extr': camExtr     }
    return frame

#%%
source_id = 0
target_id = 4
source = getFrameInfo(source_id)
target = getFrameInfo(target_id)
source_cam = PinholeCameraCal3_S2(Pose3(source['transform']), K)
target_cam = PinholeCameraCal3_S2(Pose3(target['transform']), K)

src_gray = cv.cvtColor(source['color'], cv.COLOR_RGB2GRAY)
src_p3d = getPoint3D(source)
tar_gray = cv.cvtColor(target['color'], cv.COLOR_RGB2GRAY)

# FRAME 0
frame_tensor = frame2tensor(src_gray, dnn_device)
keys = ['keypoints', 'scores', 'descriptors']
last_data = matching.superpoint({'image': frame_tensor})
last_data = {k + '0': last_data[k] for k in keys}
last_data['image0'] = frame_tensor
last_frame = src_gray

# FRAME 1
frame_tensor_tar = frame2tensor(tar_gray, dnn_device)
current_data = matching.superpoint({'image': frame_tensor_tar})
current_data = {k + '1': current_data[k] for k in keys}
current_data['image1'] = frame_tensor_tar

from third_party.LightGlue.lightglue import LightGlue, SuperPoint
extractor = SuperPoint(max_num_keypoints=1024).eval().cuda()  # load the extractor
matcher = LightGlue(features='superpoint').eval().cuda()  # load the matcher
