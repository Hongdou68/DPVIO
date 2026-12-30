from yacs.config import CfgNode as CN

_C = CN()

# max number of keyframes
_C.BUFFER_SIZE = 4096

# bias patch selection towards high gradient regions?
_C.CENTROID_SEL_STRAT = 'RANDOM'

# VO config (increase for better accuracy)
_C.PATCHES_PER_FRAME = 80
_C.REMOVAL_WINDOW = 20
_C.OPTIMIZATION_WINDOW = 12
_C.PATCH_LIFETIME = 12

# threshold for keyframe removal
_C.KEYFRAME_INDEX = 4
_C.KEYFRAME_THRESH = 12.5

# camera motion model
_C.MOTION_MODEL = 'DAMPED_LINEAR'
_C.MOTION_DAMPING = 0.5

_C.MIXED_PRECISION = True

# Loop closure
_C.LOOP_CLOSURE = False
_C.BACKEND_THRESH = 64.0
_C.MAX_EDGE_AGE = 1000
_C.GLOBAL_OPT_FREQ = 15

# Classic loop closure
_C.CLASSIC_LOOP_CLOSURE = False
_C.LOOP_CLOSE_WINDOW_SIZE = 3
_C.LOOP_RETR_THRESH = 0.04

# 新增: IMU-相机外参与视觉惯性参数 (来自 EuRoC 标定)
# 是否启用 IMU
_C.ENALBE_IMU = True
# Ti1c: IMU/body -> 相机 (cam0) 的变换矩阵 T_imu_cam (EuRoC body_T_cam0), 4x4 行主序
_C.Ti1c = [1.0, 0.0, 0.0, 0.0,
           0.0, 1.0, 0.0, 0.0,
           0.0, 0.0, 1.0, 0.0,
           0.0, 0.0, 0.0, 1.0]
# 若传入的 Ti1c 实为 T_cam_imu (相机->IMU), 则设为 True 做逆变换
_C.ENALBE_INV = False
# IMU 噪声参数 (EuRoC ADIS16448)
_C.accel_noise_sigma = 2.0e-3
_C.gyro_noise_sigma = 1.6968e-4
_C.accel_bias_sigma = 3.0e-3
_C.gyro_bias_sigma = 1.9393e-5

# 新增: 数据集配置 (EuRoC ASL 格式)
_C.DATASET = CN()
_C.DATASET.TYPE = 'EUROC'
# mav0 根目录 (包含 cam0/, imu0/ 等)
_C.DATASET.ROOT = ''
# 相机内参文件 (对应 calib/euroc.txt)
_C.DATASET.CALIB = 'calib/euroc.txt'
# 左目相机 topic 目录名
_C.DATASET.CAM_TOPIC = 'cam0'

# 新增: IMU 配置
_C.IMU = CN()
_C.IMU.ENABLED = True
# EuRoC mav0 下 IMU 目录名
_C.IMU.TOPIC = 'imu0'
# IMU 频率 (Hz), EuRoC ADIS16448 为 200Hz
_C.IMU.FREQUENCY = 200.0
# EuRoC ADIS16448 官方标定噪声参数
_C.IMU.GYRO_NOISE_DENSITY = 1.48e-3
_C.IMU.GYRO_BIAS_RANDOM_WALK = 4.0e-6
_C.IMU.ACC_NOISE_DENSITY = 1.0e-2
_C.IMU.ACC_BIAS_RANDOM_WALK = 2.81e-3

cfg = _C
