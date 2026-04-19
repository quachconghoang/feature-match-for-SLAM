# feature-match-for-SLAM

Dataset (On going)
- TartanAIR
- EUROC, TUMVI (maybe)

Matching methods (On going)
- ORB - NN
- SuperPoint - NN
- SuperGlue (SuperPoint)
- LightGlue (SuperPoint - Aliked)
- ...

Evaluation Metrics
- F1 score (if depth map is available)
- Relative Rotation error (if there is only trajectory in gt)


Testing Configuration
- CondaForge
- Numpy 2 + gtsam-develop (4.3) (the olders may be got crashed)
- Python 3.11
- PyTorch 2.5.1 + CUDA 11.8
