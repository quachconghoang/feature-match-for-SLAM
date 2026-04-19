#%%
import os
import sys
from pathlib import Path

import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from skimage import io
import json

from SlamUtils.transformation import pos_quats2SEs, pos_quats2SE_matrices, pose2motion, SEs2ses, line2mat, tartan2kitti
from SlamUtils.Loader.TartanAir import rootDIR, getDataSequences, getDataLists, tartan_camExtr
from Scripts.script_gendata_json import genFullSequences

# from third_party.SuperGluePretrainedNetwork.models.utils import (make_matching_plot_fast, frame2tensor)
from matchers.utils import camExtr, camIntr, getPoint3D
# from matchers.image_proc_2D import matching, dnn_device, getSuperPoints_v2
from matchers.image_proc_3D import cal_Point_Project_TartanCam

from third_party.LightGlue.lightglue import LightGlue, SuperPoint
from third_party.LightGlue.lightglue.utils import load_image, rbd
from third_party.LightGlue.lightglue import viz2d

import gtsam
from gtsam import Point2, Point3, Rot3, Pose3, Cal3_S2, Values
from gtsam import PinholeCameraCal3_S2

# from config import camera, RGBDImage, PointCloud,  Image
K = Cal3_S2(320, 320, 0.0, 320, 240)
files_rgb_left, files_rgb_right, files_depth_left, poses_quad, poses_mat44 = [], [], [], [], []

# check tartanair_data.json is not available in rootDIR
if not Path(rootDIR + 'tartanair_data.json').is_file():
    print("tartanair_data.json does not exist")
    genFullSequences(rootDIR)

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

def getFrameInfo(id, use_tensor = False):
    frame = {   'color': io.imread(files_rgb_left[id]),
                # 'color_tensor': load_image(files_rgb_left[id]),
                'depth': np.load(files_depth_left[id]),
                'transform': poses_mat44[id],
                'intr': camIntr,
                'extr': camExtr     }
    if use_tensor:
        frame['color_tensor'] = load_image(files_rgb_left[id]).cuda()
    return frame

#%%
source_id = 20
target_id = 24

source = getFrameInfo(source_id, use_tensor=True)
target = getFrameInfo(target_id, use_tensor=True)

source_cam = PinholeCameraCal3_S2(Pose3(source['transform']), K)
target_cam = PinholeCameraCal3_S2(Pose3(target['transform']), K)

src_p3d = getPoint3D(source)

extractor = SuperPoint(max_num_keypoints=1024).eval().cuda()  # load the extractor
matcher = LightGlue(features='superpoint', depth_confidence=-1, width_confidence=-1).eval().cuda()  # load the matcher

#%%
def lightglue_match(img_src, img_tar):
    image0 = img_src
    image1 = img_tar
    feats0 = extractor.extract(image0)  # auto-resize the image, disable with resize=None
    feats1 = extractor.extract(image1)
    matches01 = matcher({"image0": feats0, "image1": feats1})
    feats0, feats1, matches01 = [
        rbd(x) for x in [feats0, feats1, matches01]
    ]  # remove batch dimension

    kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]

    # m_kpts0, m_kpts1 = kpts0[matches[..., 0]], kpts1[matches[..., 1]]
    # viz2d.plot_images([image0, image1])
    # viz2d.plot_matches(m_kpts0, m_kpts1, color="lime", lw=0.2)
    # plt.show()

    return kpts0.cpu().numpy(), kpts1.cpu().numpy(), matches.cpu().numpy()

def mutual_nn_match(desc1, desc2):
    """
    desc1: (N, D), float
    desc2: (M, D), float
    return:
        matches: list of (i, j, dist)
    """
    if len(desc1) == 0 or len(desc2) == 0:
        return []
    # pairwise L2 distance
    dists = np.linalg.norm(desc1[:, None, :] - desc2[None, :, :], axis=2)  # (N, M)

    nn12 = np.argmin(dists, axis=1)
    nn21 = np.argmin(dists, axis=0)
    matches = []
    for i, j in enumerate(nn12):
        if nn21[j] == i:
            matches.append((i, j, dists[i, j]))

    matches.sort(key=lambda x: x[2])
    return matches

def superpoint_NN(img_src, img_tar):
    image0 = img_src
    image1 = img_tar
    feats0 = extractor.extract(image0)  # auto-resize the image, disable with resize=None
    feats1 = extractor.extract(image1)
    kpts0 = feats0["keypoints"].cpu().numpy().squeeze()
    kpts1 = feats1["keypoints"].cpu().numpy().squeeze()
    desc0 = feats0["descriptors"].cpu().numpy().squeeze()
    desc1 = feats1["descriptors"].cpu().numpy().squeeze()

    matches_nn = mutual_nn_match(desc0, desc1)
    matches_nn = np.array(matches_nn, dtype=int)[:, :2]
    src_match_id = matches_nn[:, 0]
    tar_match_id = matches_nn[:, 1]
    matches = np.full((kpts0.shape[0]), -1, dtype=int)
    for id0 in range(kpts0.shape[0]):
        loc = np.where(src_match_id == id0)[0]
        if len(loc) > 0:
            tar_loc = matches_nn[loc, 1][0]
            matches[id0] = tar_loc

    return kpts0, kpts1, matches

def match_orb_ratio(img1, img2, ratio=0.75):
    orb = cv.ORB_create(nfeatures=1024)

    kpts1, desc1 = orb.detectAndCompute(img1, None)
    kpts2, desc2 = orb.detectAndCompute(img2, None)

    if desc1 is None or desc2 is None:
        return kpts1, kpts2, []

    bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)
    knn_matches = bf.knnMatch(desc1, desc2, k=2)

    good_matches = []
    for m, n in knn_matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    good_matches = sorted(good_matches, key=lambda m: m.distance)

    kp0, kp1 = [],[]
    matches01 = []
    for kp in kpts1:
        kp0.append(kp.pt)
    for kp in kpts2:
        kp1.append(kp.pt)
    for m in good_matches:
        matches01.append([m.queryIdx,m.trainIdx])

    kp0 = np.array(kp0, dtype=int)
    kp1 = np.array(kp1, dtype=int)

    matches01 = np.array(matches01)
    # return kpts1, kpts2, good_matches
    return kp0, kp1, matches01

#%% test SuperPointNN
kpts0, kpts1, matches = superpoint_NN(source['color_tensor'], target['color_tensor'])

#%% test ORB
kpts0, kpts1, good_matches = match_orb_ratio(source['color'], target['color'])

# viz2d.plot_images([source['color_tensor'], target['color_tensor']])
# m_kpts0 = kpts0[good_matches[:, 0]]
# m_kpts1 = kpts1[good_matches[:, 1]]
# viz2d.plot_matches(m_kpts0, m_kpts1, color="lime", lw=0.2)
# plt.show()

# fill for ground-truth
src_match_id = good_matches[:, 0]
tar_match_id = good_matches[:, 1]
matches = np.full((kpts0.shape[0]), -1, dtype=int)
for id0 in range(kpts0.shape[0]):
    loc = np.where(src_match_id == id0)[0]
    if len(loc) > 0:
        tar_loc = good_matches[loc, 1][0]
        matches[id0] = tar_loc

#%% LIGHTGLUE - fill -1 with non-match
kpts0, kpts1, matches_lg = lightglue_match(source['color_tensor'], target['color_tensor'])

src_match_id = matches_lg[:, 0]
tar_match_id = matches_lg[:, 1]
matches = np.full((kpts0.shape[0]), -1, dtype=int)
for id0 in range(kpts0.shape[0]):
    loc = np.where(src_match_id == id0)[0]
    if len(loc) > 0:
        tar_loc = matches_lg[loc, 1][0]
        matches[id0] = tar_loc
        # print(id0, 'is matched at ', tar_loc)

#%%
kpt0_gt = []
kpt0_valid = []

WIDTH = 640
HEIGHT = 480
for kp in kpts0:
    x, y = int(kp[0]), int(kp[1])
    p0w = Point3(src_p3d[int(y * WIDTH + x)])
    p0_target, d_prj = cal_Point_Project_TartanCam(target_cam, p0w)
    kpt0_gt.append(p0_target)
    if (0 < p0_target[0] < WIDTH) & (0 < p0_target[1] < HEIGHT):
        d_gt = target['depth'][p0_target[1], p0_target[0]]
        dif = abs(d_prj / d_gt)
        if (0.8 < dif < 1.25): # relative difference < 20%
            kpt0_valid.append(True)
        else:
            # print("WARNING DIFF: ", dif, d_gt)
            kpt0_valid.append(False)
    else:
        kpt0_valid.append(False)

# visualize the kp
# viz2d.plot_images([source['color'], target['color']])
# viz2d.plot_matches(kpts0, np.asarray(kpt0_gt), color="lime", lw=0.2)
# plt.show()

#%%
match_state = []
for id0, id1 in enumerate(matches):
    # print(id0, id1)
    p0 = kpts0[int(id0)]
    p0_gt = kpt0_gt[int(id0)]
    valid = kpt0_valid[int(id0)]

    if (id1 > -1):
        p1 = kpts1[int(id1)]
        dis = np.linalg.norm(p0_gt - p1)
        # print('p0_gt: ', p0_gt, '; p1: ', p1, '; dis: ', dis)
        if (dis < 8):
            match_state.append('TRUE')
        else:
            match_state.append('FALSE')
    else:
        if valid:
            match_state.append('SKIP_BUT_VALID')
        else:
            match_state.append('SKIP')

precision = 0
recall = 0
f1 = 0
if (match_state.count('TRUE') > 0):
    precision = match_state.count('TRUE') / (match_state.count('TRUE') + match_state.count('FALSE'))
    recall = match_state.count('TRUE') / (match_state.count('TRUE') + match_state.count('SKIP_BUT_VALID'))
    f1 = 2 * precision * recall / (precision + recall)

print('Precision = ', precision, '; Recall = ', recall,  '; F1 = ', f1)

# Conclusion: SuperPointNN has low precision but good recall, while ORB has better precision but very low recall.
# LightGlue is still under test, but it seems to be the best.