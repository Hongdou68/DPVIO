import os
import cv2
import numpy as np
from multiprocessing import Process, Queue
from pathlib import Path
from itertools import chain

def image_stream(queue, imagedir, calib, stride, skip=0):
    """ image generator """

    calib = np.loadtxt(calib, delimiter=" ")
    fx, fy, cx, cy = calib[:4]

    K = np.eye(3)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy

    img_exts = ["*.png", "*.jpeg", "*.jpg"]
    image_list = sorted(chain.from_iterable(Path(imagedir).glob(e) for e in img_exts))[skip::stride]
    assert os.path.exists(imagedir), imagedir

    for t, imfile in enumerate(image_list):
        image = cv2.imread(str(imfile))
        if len(calib) > 4:
            image = cv2.undistort(image, K, calib[4:])

        if 0:
            image = cv2.resize(image, None, fx=0.5, fy=0.5)
            intrinsics = np.array([fx / 2, fy / 2, cx / 2, cy / 2])

        else:
            intrinsics = np.array([fx, fy, cx, cy])
            
        h, w, _ = image.shape
        image = image[:h-h%16, :w-w%16]

        queue.put((t, image, intrinsics))

    queue.put((-1, image, intrinsics))


def euroc_imu_reader(mav0, topic='imu0'):
    """读取 EuRoC (ASL 格式) IMU 数据: mav0/{topic}/data.csv

    CSV 格式: timestamp[ns], w_x, w_y, w_z [rad/s], a_x, a_y, a_z [m/s^2]
    返回 (N, 7) float64 数组: [t_sec, wx, wy, wz, ax, ay, az]
    """

    imu_file = Path(mav0) / topic / 'data.csv'
    assert imu_file.exists(), f"IMU file not found: {imu_file}"

    imu_data = np.loadtxt(imu_file, delimiter=',', skiprows=1, dtype=np.float64)
    imu_data[:, 0] *= 1e-9  # ns -> 秒
    return imu_data


def euroc_stream(queue, datadir, calib_file, stride=1, skip=0, imu_queue=None, cam_topic='cam0', imu_topic='imu0'):
    """ EuRoC (ASL 格式) 数据读取: 左目相机 cam0 + IMU imu0 """

    calib = np.loadtxt(calib_file, delimiter=" ")
    fx, fy, cx, cy = calib[:4]

    K = np.eye(3)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy

    intrinsics = np.array([fx, fy, cx, cy])

    mav0 = Path(datadir)
    # 兼容传入 mav0 目录本身或其上层目录
    if (mav0 / 'mav0').is_dir():
        mav0 = mav0 / 'mav0'
    assert (mav0 / cam_topic).is_dir(), f"EuRoC camera dir not found: {mav0 / cam_topic}"

    # 从 data.csv 读取 (timestamp[ns], filename), 保证时间戳真实有效
    cam0_csv = np.genfromtxt(
        mav0 / cam_topic / 'data.csv', delimiter=',', dtype=str, skip_header=1)
    timestamps = cam0_csv[:, 0].astype(np.float64) * 1e-9  # ns -> 秒
    filenames = [f.strip('"\'') for f in cam0_csv[:, 1]]
    cam0_dir = mav0 / cam_topic / 'data'

    # IMU 数据送入 imu_queue
    if imu_queue is not None:
        imu_data = euroc_imu_reader(mav0, imu_topic)
        for row in imu_data:
            imu_queue.put(tuple(row))
        imu_queue.put(None)  # 结束标记

    image = None
    for t, fname in zip(timestamps[skip::stride], filenames[skip::stride]):
        image = cv2.imread(str(cam0_dir / fname))
        assert image is not None, f"failed to read image: {cam0_dir / fname}"

        if len(calib) > 4:
            image = cv2.undistort(image, K, calib[4:])

        h, w, _ = image.shape
        image = image[:h-h%16, :w-w%16]

        queue.put((t, image, intrinsics))

    queue.put((-1, image, intrinsics))


def video_stream(queue, imagedir, calib, stride, skip=0):
    """ video generator """

    calib = np.loadtxt(calib, delimiter=" ")
    fx, fy, cx, cy = calib[:4]

    K = np.eye(3)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy

    assert os.path.exists(imagedir), imagedir
    cap = cv2.VideoCapture(imagedir)

    t = 0

    for _ in range(skip):
        ret, image = cap.read()

    while True:
        # Capture frame-by-frame
        for _ in range(stride):
            ret, image = cap.read()
            # if frame is read correctly ret is True
            if not ret:
                break

        if not ret:
            break

        if len(calib) > 4:
            image = cv2.undistort(image, K, calib[4:])

        image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        h, w, _ = image.shape
        image = image[:h-h%16, :w-w%16]

        intrinsics = np.array([fx*.5, fy*.5, cx*.5, cy*.5])
        queue.put((t, image, intrinsics))

        t += 1

    queue.put((-1, image, intrinsics))
    cap.release()

