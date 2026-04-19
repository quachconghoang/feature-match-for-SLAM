#%%
import os
import sys
from pathlib import Path

import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import torch
from skimage import io
import json

from SlamUtils.transformation import pos_quats2SEs, pos_quats2SE_matrices, pose2motion, SEs2ses, line2mat, tartan2kitti
from SlamUtils.Loader.TartanAir import rootDIR, getDataSequences, getDataLists, tartan_camExtr
from Scripts.script_gendata_json import genFullSequences

from matchers.utils import camExtr, camIntr, getPoint3D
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

# set torch no grad
torch.set_grad_enabled(False)
extractor = SuperPoint(max_num_keypoints=1024).eval().cuda()  # load the extractor
matcher = LightGlue(features='superpoint', depth_confidence=-1, width_confidence=-1).eval().cuda()  # load the matcher

#%%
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

#%% run with torch no grad
@torch.no_grad()
def lightglue_match(img_src, img_tar):
    image0 = img_src
    image1 = img_tar
    feats0 = extractor.extract(image0)  # auto-resize the image, disable with resize=None
    feats1 = extractor.extract(image1)

    matches01 = matcher({"image0": feats0, "image1": feats1})
    feats0, feats1, matches01 = [rbd(x) for x in [feats0, feats1, matches01]]  # remove batch dimension

    kpts0, kpts1, matches = feats0["keypoints"], feats1["keypoints"], matches01["matches"]
    return kpts0.cpu().numpy(), kpts1.cpu().numpy(), matches.cpu().numpy()

# implement functions
@torch.no_grad()
def getMatchPrecision(source_id,target_id):
    source = getFrameInfo(source_id, use_tensor = True)
    target = getFrameInfo(target_id, use_tensor = True)
    source_cam = PinholeCameraCal3_S2(Pose3(source['transform']), K)
    target_cam = PinholeCameraCal3_S2(Pose3(target['transform']), K)
    src_p3d = getPoint3D(source)

    kpts0, kpts1, matches_lg = lightglue_match(source['color_tensor'], target['color_tensor'])
    src_match_id = matches_lg[:, 0]
    tar_match_id = matches_lg[:, 1]
    matches = np.full((kpts0.shape[0]), -1, dtype=int)
    for id0 in range(kpts0.shape[0]):
        loc = np.where(src_match_id == id0)[0]
        if len(loc) > 0:
            tar_loc = matches_lg[loc, 1][0]
            matches[id0] = tar_loc

    # get ground_truth from depth
    kpt0_gt, kpt0_valid = [],[]
    WIDTH, HEIGHT = 640,480
    for kp in kpts0:
        x, y = int(kp[0]), int(kp[1])
        p0w = Point3(src_p3d[int(y * WIDTH + x)])
        p0_target, d_prj = cal_Point_Project_TartanCam(target_cam, p0w)
        kpt0_gt.append(p0_target)
        if (0 < p0_target[0] < WIDTH) & (0 < p0_target[1] < HEIGHT):
            d_gt = target['depth'][p0_target[1], p0_target[0]]
            dif = abs(d_prj / d_gt)
            if (0.8 < dif < 1.25):  # relative difference < 20%
                kpt0_valid.append(True)
            else:
                # print("WARNING DIFF: ", dif, d_gt)
                kpt0_valid.append(False)
        else:
            kpt0_valid.append(False)

    # evaluate the matches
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

    precision, recall, f1 = 0,0,0

    if (match_state.count('TRUE') > 0):
        precision = match_state.count('TRUE') / (match_state.count('TRUE') + match_state.count('FALSE'))
        recall = match_state.count('TRUE') / (match_state.count('TRUE') + match_state.count('SKIP_BUT_VALID'))
        f1 = 2 * precision * recall / (precision + recall)
    else:
        return 0, 0, 0
    return precision, recall, f1


if __name__ == '__main__':
    with open(rootDIR + 'tartanair_data.json', 'r') as fp:
        db = json.load(fp)
    keys = db['keys']
    levels = db['levels']
    # sce = 'office'
    # sce = 'office2'
    sce = 'carwelding'

    for lv in levels:
        trajs = db[sce][lv]
        for traj_name in trajs:
            trajs = db[sce][lv]
            path = os.path.join(rootDIR, sce, lv, traj_name, '')
            files_rgb_left, files_rgb_right, files_depth_left, poses_quad = getDataLists(dir=path, skip=5)
            poses_mat44 = pos_quats2SE_matrices(poses_quad)
            print('Processing: ', sce, lv, traj_name, 'imgs number: ', len(files_rgb_left))

            step = 2
            src_id = 0
            last_id = len(files_rgb_left)
            total_rs = []
            while (src_id + 4) < last_id:
                p4, r4, f4 = getMatchPrecision(src_id, src_id + 4)
                rs = [p4, r4, f4]
                total_rs.append(rs)
                src_id += step

            rs_np = np.asarray(total_rs)
            p4 = rs_np[:, 0]
            r4 = rs_np[:, 1]
            f4 = rs_np[:, 2]

            print('%6f \t' % p4[p4 != 0].mean(), '%6f \t' % r4[r4 != 0].mean(), '%6f \t' % f4[f4 != 0].mean())
