import faulthandler
import math
import os

faulthandler.enable()
from multiprocessing import Process, Queue
from pathlib import Path

import cv2
import numpy as np
import torch
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface

from dpvo.config import cfg
from dpvo.dpvo import DPVO
from dpvo.lietorch import SE3
from dpvo.plot_utils import plot_trajectory, save_output_for_COLMAP, save_ply
from dpvo.stream import image_stream, video_stream, euroc_stream
from dpvo.utils import Timer

SKIP = 0

from get_d435i_data import D435iLiveStream

imu_idx = 0

def show_image(image, t=0):
    image = image.permute(1, 2, 0).cpu().numpy()
    cv2.imshow('image', image / 255.0)
    cv2.waitKey(t)


def show_trajectory(slam, image=None, win_name='trajectory', size=640):
    """用 OpenCV 窗口实时显示 x-y 平面轨迹 (自适应缩放), 右侧拼接当前图像, 左上角实时显示最新帧 XYZ"""
    n = slam.n
    if n < 2:
        return
    poses = SE3(slam.pg.poses_[:n]).inv().data.cpu().numpy()  # cam->world 位置
    xs = poses[:, 0]
    ys = poses[:, 1]

    margin = int(0.08 * size)
    xmin, xmax = xs.min(), xs.max()
    ymin, ymax = ys.min(), ys.max()
    span = max(xmax - xmin, ymax - ymin, 1e-3)
    scale = (size - 2 * margin) / span
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    px = ((xs - cx) * scale + size / 2.0).astype(int)
    py = (size / 2.0 - (ys - cy) * scale).astype(int)  # 图像 y 轴向下, 翻转

    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    for i in range(1, n):
        cv2.line(canvas, (px[i - 1], py[i - 1]), (px[i], py[i]), (0, 0, 255), 1)
    cv2.circle(canvas, (px[-1], py[-1]), 4, (255, 0, 0), -1)  # 当前位置

    # 左上角实时显示最新帧的真实 XYZ 坐标
    cur = poses[-1]
    text_lines = [
        f"X={cur[0]:+.3f} m",
        f"Y={cur[1]:+.3f} m",
        f"Z={cur[2]:+.3f} m",
    ]
    cv2.rectangle(canvas, (5, 5), (160, 15 + len(text_lines) * 20), (0, 0, 0), -1)
    for i, line in enumerate(text_lines):
        cv2.putText(canvas, line, (10, 22 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 右侧拼接当前图像
    if image is not None:
        img = image.detach().cpu().permute(1, 2, 0).numpy()  # H x W x C
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        new_h = size
        new_w = max(int(w * new_h / h), 1)
        img = cv2.resize(img, (new_w, new_h))
        canvas = np.hstack([canvas, img])

    cv2.imshow(win_name, canvas)
    cv2.waitKey(1)



def to_euroc_imu_array(imu_list, unit="s"):
    """
    将 get_frame_with_imu() 返回的 imu_list 转换为 EuRoC 标准 (N, 7) 数组：
    列顺序: [timestamp, gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z]
    
    参数:
        unit: "s" 返回秒级 float64 (DPVIO 内部预积分最常用)
              "ns" 返回 19位整数纳秒 int64 (与 EuRoC data.csv 原始数值一致)
    """
    if not imu_list:
        return np.empty((0, 7), dtype=np.float64 if unit == "s" else np.int64)

    rows = []
    for ts_str, gyro, accel in imu_list:
        ts_ns = float(ts_str)
        #ts_val = ts_ns * 1e-9 if unit == "s" else ts_ns
        rows.append([ts_ns, gyro[0], gyro[1], gyro[2], accel[0], accel[1], accel[2]])

    return np.array(rows, dtype=np.float64)


@torch.no_grad()
def run(cfg, network, calib, timeit=False, viz_traj=False):

    slam = None

    #read calib file 
    calib_p = np.loadtxt(calib, delimiter=" ")
    fx, fy, cx, cy = calib_p[:4]

    K = np.eye(3)
    K[0,0] = fx
    K[0,2] = cx
    K[1,1] = fy
    K[1,2] = cy

    intrinsics = np.array([fx, fy, cx, cy])
    
    stream = D435iLiveStream(width=640, height=480, fps=30, gyro_rate=200, accel_rate=200)
    stream.start()
    try:
        idx = 0
        while True:
            img_data, imu_list = stream.get_frame_with_imu()
            if img_data is None:
                continue
            idx += 1
            if imu_list:
                dt = (imu_list[-1][0] - imu_list[0][0]) * 1000
                #for i in range(len(imu_list)):
                #    print("imu time is ",imu_list[i][0])
                #rint(f"Frame {idx:04d} | ts={img_data['ts']:.4f}s | IMU={len(imu_list)}条 ({dt:.1f}ms)")
                t = img_data['ts']
                image = img_data['left']
                # D435i infrared 是 Y8 灰度 (H,W), DPVO 内部按 3 通道 (H,W,3) 处理, 转成 BGR
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                print(image.shape)

                if t < 0: break
                image = torch.from_numpy(image).permute(2,0,1).cuda()
                intrinsics_t = torch.from_numpy(intrinsics).cuda()  # 每帧独立构造, 不覆盖原 numpy

                # imu_list 是 Python list [(ts, g(3), a(3)), ...], 转成 EuRoC 标准 (N,7) numpy
                imu_segment = to_euroc_imu_array(imu_list, unit="s")
                print(imu_segment.shape)
                if imu_segment.shape[0] >= 2:
                    print(imu_segment[0])
                    print(f"the time of image is {t:.3f} the imu start time and end time is {imu_segment[0,0]:.3f} {imu_segment[-1,0]:.3f}")

                if slam is None:
                    _, H, W = image.shape
                    #print("DPVO init start")
                    slam = DPVO(cfg, network, ht=H, wd=W)
                    #print("DPVO init down")
                    #os._exit(0)

                with Timer("SLAM", enabled=timeit):
                    slam(t, image, intrinsics_t, imu_segment)

                if viz_traj and slam is not None:
                    show_trajectory(slam, image)

    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
    points = slam.pg.points_.cpu().numpy()[:slam.m]
    colors = slam.pg.colors_.view(-1, 3).cpu().numpy()[:slam.m]

    return slam.terminate(), (points, colors, (*intrinsics, H, W))





if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', type=str, default='dpvo.pth')
    parser.add_argument('--imagedir', type=str)
    parser.add_argument('--calib', type=str,default = "./calib/D435i.txt")
    parser.add_argument('--name', type=str, help='name your run', default='result')
    parser.add_argument('--config', default="config/D435I.yaml")
    parser.add_argument('--timeit', action='store_true')
    parser.add_argument('--viz', action="store_true")
    parser.add_argument('--viz_traj', action="store_true",default = True, help='用 OpenCV 窗口实时显示 x-y 轨迹')
    parser.add_argument('--plot', action="store_true")
    parser.add_argument('--opts', nargs='+', default=[])
    parser.add_argument('--save_ply', action="store_true")
    parser.add_argument('--save_colmap', action="store_true")
    parser.add_argument('--save_trajectory', action="store_true")
    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    cfg.merge_from_list(args.opts)

    print("Running with config...")
    print(cfg)




    
    if 1:
        (poses, tstamps), (points, colors, calib) = run(cfg, args.network,args.calib, args.timeit, args.viz_traj)
        trajectory = PoseTrajectory3D(positions_xyz=poses[:,:3], orientations_quat_wxyz=poses[:, [6, 3, 4, 5]], timestamps=tstamps)
        if args.save_trajectory:
            Path("saved_trajectories").mkdir(exist_ok=True)
            file_interface.write_tum_trajectory_file(f"saved_trajectories/{args.name}.txt", trajectory)

        if args.plot:
            Path("trajectory_plots").mkdir(exist_ok=True)
            plot_trajectory(trajectory, title=f"DPVO Trajectory Prediction for {args.name}", filename=f"trajectory_plots/{args.name}.pdf")

        

