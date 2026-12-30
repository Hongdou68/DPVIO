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

imu_idx = 0

def show_image(image, t=0):
    image = image.permute(1, 2, 0).cpu().numpy()
    cv2.imshow('image', image / 255.0)
    cv2.waitKey(t)


def show_trajectory(slam, image=None, win_name='trajectory', size=640):
    """用 OpenCV 窗口实时显示 x-y 平面轨迹 (自适应缩放), 右侧拼接当前图像"""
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

@torch.no_grad()
def run(cfg, network, imagedir, calib, stride=1, skip=0, viz=False, timeit=False, viz_traj=False):

    slam = None
    queue = Queue(maxsize=8)
    imu_queue = None
    cam_topic = cfg.DATASET.CAM_TOPIC

    if (Path(imagedir) / 'mav0' / cam_topic).is_dir() or (Path(imagedir) / cam_topic).is_dir():
        # EuRoC (ASL 格式): 左目 cam0 + IMU imu0
        imu_queue = Queue(maxsize=40000) if cfg.IMU.ENABLED else None
        reader = Process(target=euroc_stream, args=(queue, imagedir, calib, stride, skip),
                         kwargs={'imu_queue': imu_queue,
                                 'cam_topic': cam_topic,
                                 'imu_topic': cfg.IMU.TOPIC})
    elif os.path.isdir(imagedir):
        reader = Process(target=image_stream, args=(queue, imagedir, calib, stride, skip))
    else:
        reader = Process(target=video_stream, args=(queue, imagedir, calib, stride, skip))

    reader.start()

    # 读取 EuRoC IMU 数据 (mav0/imu0/data.csv)
    imu_data = None
    if imu_queue is not None:
        imu_rows = []
        while 1:
            row = imu_queue.get()
            if row is None: break
            imu_rows.append(row)
        imu_data = np.array(imu_rows, dtype=np.float64)
        imu_data[:,1:4] *= 180/math.pi
        print(f"Read IMU data: {len(imu_data)} samples "
              f"({imu_data[0,0]:.3f}s ~ {imu_data[-1,0]:.3f}s)")
        print(f"IMU config: gyro_nd={cfg.IMU.GYRO_NOISE_DENSITY}, "
              f"gyro_brw={cfg.IMU.GYRO_BIAS_RANDOM_WALK}, "
              f"acc_nd={cfg.IMU.ACC_NOISE_DENSITY}, "
              f"acc_brw={cfg.IMU.ACC_BIAS_RANDOM_WALK}")
    global_id = 0
    while 1:
        (t, image, intrinsics) = queue.get()
        if t < 0: break
        #t = round(t, 3)
        image = torch.from_numpy(image).permute(2,0,1).cuda()
        intrinsics = torch.from_numpy(intrinsics).cuda()

        #get imu data
        # 取所有时间戳 <= 当前帧 的 IMU 样本, 再补加紧随其后的一个 > 当前时间戳 的样本 (预积分边界)
        global imu_idx
        end = imu_idx
        while end < len(imu_data) and imu_data[end, 0] < t:
            end += 1
        # 补加一个大于当前时间戳的样本 (若还有数据)
        stop = min(end+1 , len(imu_data))
        imu_segment = imu_data[imu_idx:stop]
        imu_idx = end
        print(imu_segment.shape)
        print(f"the time of image is {t} the imu start time and end time is {imu_segment[0,0]:.3f} {imu_segment[-1,0]:.3f}")

        global_id += 1
        if global_id < 100:
            continue
        if slam is None:
            _, H, W = image.shape
            print("DPVO init start")
            slam = DPVO(cfg, network, ht=H, wd=W, viz=viz)
            print("DPVO init down")
            #os._exit(0)

        with Timer("SLAM", enabled=timeit):
            slam(t, image, intrinsics, imu_segment)

        if viz_traj and slam is not None:
            show_trajectory(slam, image)

    reader.join()

    points = slam.pg.points_.cpu().numpy()[:slam.m]
    colors = slam.pg.colors_.view(-1, 3).cpu().numpy()[:slam.m]

    return slam.terminate(), (points, colors, (*intrinsics, H, W))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--network', type=str, default='dpvo.pth')
    parser.add_argument('--imagedir', type=str)
    parser.add_argument('--calib', type=str)
    parser.add_argument('--name', type=str, help='name your run', default='result')
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--skip', type=int, default=0)
    parser.add_argument('--config', default="config/default.yaml")
    parser.add_argument('--timeit', action='store_true')
    parser.add_argument('--viz', action="store_true")
    parser.add_argument('--viz_traj', action="store_true", help='用 OpenCV 窗口实时显示 x-y 轨迹')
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

    (poses, tstamps), (points, colors, calib) = run(cfg, args.network, args.imagedir, args.calib, args.stride, args.skip, args.viz, args.timeit, args.viz_traj)
    trajectory = PoseTrajectory3D(positions_xyz=poses[:,:3], orientations_quat_wxyz=poses[:, [6, 3, 4, 5]], timestamps=tstamps)

    if args.save_ply:
        save_ply(args.name, points, colors)

    if args.save_colmap:
        save_output_for_COLMAP(args.name, trajectory, points, colors, *calib)

    if args.save_trajectory:
        Path("saved_trajectories").mkdir(exist_ok=True)
        file_interface.write_tum_trajectory_file(f"saved_trajectories/{args.name}.txt", trajectory)

    if args.plot:
        Path("trajectory_plots").mkdir(exist_ok=True)
        plot_trajectory(trajectory, title=f"DPVO Trajectory Prediction for {args.name}", filename=f"trajectory_plots/{args.name}.pdf")

    # 若存在 EuRoC 真值, 与估计轨迹时间同步+对齐后计算 ATE, 用于判断初始化/整体跟踪是否正确
    gt_candidates = [
        Path(args.imagedir) / "state_groundtruth_estimate0" / "data.csv",      # imagedir 直接指向 mav0
        Path(args.imagedir) / "mav0" / "state_groundtruth_estimate0" / "data.csv",  # imagedir 指向数据集根目录
    ]
    gt_path = next((p for p in gt_candidates if p.is_file()), None)
    if gt_path is not None:
        try:
            import copy
            from evo.core import sync

            def _path_len(pos):
                return float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))

            gt_raw = np.loadtxt(gt_path, delimiter=",", skiprows=1)
            gt_traj = PoseTrajectory3D(
                positions_xyz=gt_raw[:, 1:4],
                orientations_quat_wxyz=gt_raw[:, 4:8],
                timestamps=gt_raw[:, 0] / 1e9,   # EuRoC 真值时间戳是 ns
            )
            gt_a, est_a = sync.associate_trajectories(gt_traj, copy.deepcopy(trajectory))
            est_a.align(gt_a, correct_scale=True)
            err = est_a.positions_xyz - gt_a.positions_xyz
            ate_rmse = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
            ate_max = float(np.max(np.linalg.norm(err, axis=1)))
            print(f"[EVAL] 匹配 {gt_a.num_poses} 帧 | ATE(RMSE)={ate_rmse:.3f} m | ATE(max)={ate_max:.3f} m | "
                  f"估计路径长={_path_len(est_a.positions_xyz):.1f} m | 真值路径长={_path_len(gt_a.positions_xyz):.1f} m")
        except Exception as e:
            print(f"[EVAL] GT 对比失败: {e}")


        

