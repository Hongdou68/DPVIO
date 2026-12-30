import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from . import altcorr, fastba, lietorch
from . import projective_ops as pops
from .lietorch import SE3
from .net import VONet
from .patchgraph import PatchGraph
from .utils import *

from .multi_sensor import MultiSensorState
import gtsam
from gtsam.symbol_shorthand import B, V, X
import math
from scipy.spatial.transform import Rotation
import dpvo.geoFunc.trans as trans
import copy
import bisect

import os

mp.set_start_method('spawn', True)


autocast = torch.cuda.amp.autocast
Id = SE3.Identity(1, device="cuda")


def CustomHessianFactor(values: gtsam.Values, H: np.ndarray, v: np.ndarray):
    info_expand = np.zeros([H.shape[0]+1,H.shape[1]+1])
    info_expand[0:-1,0:-1] = H
    info_expand[0:-1,-1] = v
    info_expand[-1,-1] = 0.0 # This is meaningless.
    h_f = gtsam.HessianFactor(values.keys(),[6]*len(values.keys()),info_expand)
    l_c = gtsam.LinearContainerFactor(h_f,values)
    return l_c


class DPVO:

    def __init__(self, cfg, network, ht=480, wd=640, viz=False):
        self.cfg = cfg
        self.load_weights(network)
        self.is_initialized = False
        self.enable_timing = False
        torch.set_num_threads(2)

        self.M = self.cfg.PATCHES_PER_FRAME
        self.N = self.cfg.BUFFER_SIZE

        self.ht = ht    # image height
        self.wd = wd    # image width

        DIM = self.DIM
        RES = self.RES

        ### state attributes ###
        self.tlist = []
        self.counter = 0


        # keep track of global-BA calls
        self.ran_global_ba = np.zeros(100000, dtype=bool)

        ht = ht // RES
        wd = wd // RES

        # dummy image for visualization
        self.image_ = torch.zeros(self.ht, self.wd, 3, dtype=torch.uint8, device="cpu")

        ### network attributes ###
        if self.cfg.MIXED_PRECISION:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.half}
        else:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.float}

        ### frame memory size ###
        self.pmem = self.mem = 36 # 32 was too small given default settings
        if self.cfg.LOOP_CLOSURE:
            self.last_global_ba = -1000 # keep track of time since last global opt
            self.pmem = self.cfg.MAX_EDGE_AGE # patch memory

        self.imap_ = torch.zeros(self.pmem, self.M, DIM, **kwargs)
        self.gmap_ = torch.zeros(self.pmem, self.M, 128, self.P, self.P, **kwargs)

        self.pg = PatchGraph(self.cfg, self.P, self.DIM, self.pmem, **kwargs)


        #imu HD
        self.is_init = False
        self.imu_data = None
        self.vo_init_poses = None #纯视觉初始化完成时的轨迹位置, 用于与VI轨迹对比
        self.state = MultiSensorState()#位姿估计的状态
        self.last_t0 = 0 #上一帧的t0
        self.last_t1 = 0 #上一帧的t1
        self.cur_graph = None #当前gtsam维护的图
        self.cur_result = None #gtsam优化的结果
                ### 记录一下边缘化的矩阵
        self.marg_factor = None #这是marginalization的因子
        self.prior_factor_map = {} #用于存储先验地图？请见函数set_prior()
        self.cur_ii = None
        self.cur_jj = None
        self.cur_kk = None
        self.cur_target = None #存有当前window下的所有的光流
        self.cur_weight = None #存有当前window下的所有的光流的权重

        self.imu_enabled = False #初始化为false，初始化的时候不用imu直到满足一定条件的时候才开启（进行了视觉惯性对齐）
        self.ignore_imu = False

        # IMU-Camera Extrinsics外参：从配置文件读取 Ti1c (EuRoC body_T_cam0 = T_imu_cam)
        Ti1c = np.array(self.cfg.Ti1c, dtype=np.float64).reshape(4, 4)
        if self.cfg.ENALBE_INV:
            Ti1c = np.linalg.inv(Ti1c)  # 若传入的是 T_cam_imu 才取逆
        # 此时 Ti1c = T_imu_cam (IMU/body -> camera)
        self.Ti1c = Ti1c  # T_imu_cam, 用于 Twc = T_w_imu * T_imu_cam
        self.Tbc = gtsam.Pose3(gtsam.Rot3(Ti1c[:3, :3]), gtsam.Point3(Ti1c[:3, 3]))  # T_imu_cam
        self.tbg = None   # shape = (3) 这个估计是重力g到IMU的变换

        # 用配置文件里的噪声参数初始化 IMU 预积分噪声模型
        self.state.set_imu_params([
            self.cfg.accel_noise_sigma,
            self.cfg.gyro_noise_sigma,
            self.cfg.accel_bias_sigma,
            self.cfg.gyro_bias_sigma,
        ])

        self.reinit = False #是否重新初始化
        self.vi_init_time = 0.0 #视觉惯性初始化的时间
        self.vi_init_t1 = -1 #视觉惯性初始化的t1
        self.vi_warmup = 30 #视觉等待有12帧就开始初始化
        self.init_pose_sigma =np.array([0.1, 0.1, 0.0001, 0.0001,0.0001,0.0001])
        self.init_bias_sigma =np.array([1.0,1.0,1.0, 0.1, 0.1, 0.1])
        

        # classic backend
        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.load_long_term_loop_closure()

        self.fmap1_ = torch.zeros(1, self.mem, 128, ht // 1, wd // 1, **kwargs)
        self.fmap2_ = torch.zeros(1, self.mem, 128, ht // 4, wd // 4, **kwargs)

        # feature pyramid
        self.pyramid = (self.fmap1_, self.fmap2_)

        self.viewer = None
        if viz:
            self.start_viewer()

    # 用于设置prior_factor_map
    def set_prior(self, t0, t1):
        for i in range(t0,t0+2):
            self.prior_factor_map[i] = []
            init_pose_sigma = self.init_pose_sigma
            if len(self.init_pose_sigma.shape) > 1:
                init_pose_sigma = self.init_pose_sigma[i-t0]
            self.prior_factor_map[i].append(gtsam.PriorFactorPose3(X(i),\
                                         self.state.wTbs[i], \
                                         gtsam.noiseModel.Diagonal.Sigmas(init_pose_sigma)))
            if not self.ignore_imu:
                self.prior_factor_map[i].append(gtsam.PriorFactorConstantBias(B(i),\
                                             self.state.bs[i], \
                                             gtsam.noiseModel.Diagonal.Sigmas(self.init_bias_sigma)))
            self.last_t0 = t0
            self.last_t1 = t1
    

    def load_long_term_loop_closure(self):
        try:
            from .loop_closure.long_term import LongTermLoopClosure
            self.long_term_lc = LongTermLoopClosure(self.cfg, self.pg)
        except ModuleNotFoundError as e:
            self.cfg.CLASSIC_LOOP_CLOSURE = False
            print(f"WARNING: {e}")

    def load_weights(self, network):
        # load network from checkpoint file
        if isinstance(network, str):
            from collections import OrderedDict
            state_dict = torch.load(network)
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if "update.lmbda" not in k:
                    new_state_dict[k.replace('module.', '')] = v
            
            self.network = VONet()
            self.network.load_state_dict(new_state_dict)

        else:
            self.network = network

        # steal network attributes
        self.DIM = self.network.DIM
        self.RES = self.network.RES
        self.P = self.network.P

        self.network.cuda()
        self.network.eval()

    def start_viewer(self):
        from dpviewer import Viewer

        intrinsics_ = torch.zeros(1, 4, dtype=torch.float32, device="cuda")

        self.viewer = Viewer(
            self.image_,
            self.pg.poses_,
            self.pg.points_,
            self.pg.colors_,
            intrinsics_)

    @property
    def poses(self):
        return self.pg.poses_.view(1, self.N, 7)

    @property
    def patches(self):
        return self.pg.patches_.view(1, self.N*self.M, 3, 3, 3)

    @property
    def intrinsics(self):
        return self.pg.intrinsics_.view(1, self.N, 4)

    @property
    def ix(self):
        return self.pg.index_.view(-1)

    @property
    def imap(self):
        return self.imap_.view(1, self.pmem * self.M, self.DIM)

    @property
    def gmap(self):
        return self.gmap_.view(1, self.pmem * self.M, 128, 3, 3)

    @property
    def n(self):
        return self.pg.n

    @n.setter
    def n(self, val):
        self.pg.n = val

    @property
    def m(self):
        return self.pg.m

    @m.setter
    def m(self, val):
        self.pg.m = val

    def get_pose(self, t):
        if t in self.traj:
            return SE3(self.traj[t])

        t0, dP = self.pg.delta[t]
        return dP * self.get_pose(t0)

    def save_traj_pdf(self, filename, title="", ref=None, gt=False):
        """将当前轨迹画成 x-y 平面图并存为 PDF

        ref: 可选, 形状 (N,3) 的参考轨迹位置 (如纯视觉初始化轨迹), 用于对比;
             若提供, 先用 Umeyama(含尺度) 将参考轨迹对齐到当前轨迹重合段, 再叠加绘制。
             这样可消除 VI 对齐引入的尺度/旋转差异, 只留下"轨迹形状是否发散"的差异。
        """
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        if self.n < 2:
            return

        poses = SE3(self.pg.poses_[:self.n]).inv().data.cpu().numpy()
        xs, ys = poses[:, 0], poses[:, 1]

        plt.figure(figsize=(8, 6))
        if ref is not None and len(ref) >= 3:
            ref_plot = np.asarray(ref, dtype=np.float64)
            n_ov = min(len(ref_plot), len(poses))
            if n_ov >= 3:
                try:
                    # 用重合段(纯视觉初始化段)做 Umeyama 对齐, 求尺度 s / 旋转 R / 平移 t
                    from evo.core.geometry import umeyama_alignment
                    x = ref_plot[:n_ov].T.astype(np.float64)
                    y = poses[:n_ov, :3].T.astype(np.float64)
                    r, t, s = umeyama_alignment(x, y, with_scale=True)
                    ref_plot = (s * np.matmul(r, ref_plot.T) + t[:, None]).T
                except Exception as e:
                    print(f"align ref trajectory failed: {e}")
            plt.plot(ref_plot[:, 0], ref_plot[:, 1], '--', color='gray', label='Pure Visual (init, aligned)')

        if gt:
            # 叠加 EuRoC 真值轨迹: 先按时间戳同步到估计轨迹, 再用 Umeyama(含尺度) 对齐到估计坐标系
            from pathlib import Path
            _gt_candidates = [
                Path("../DPVO/datasets/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv"),
                Path("datasets/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv"),
            ]
            _gt_path = next((p for p in _gt_candidates if p.is_file()), None)
            if _gt_path is not None:
                _gt_raw = np.loadtxt(_gt_path, delimiter=",", skiprows=1)
                _gt_ts = _gt_raw[:, 0] / 1e9          # ns -> s
                _gt_pos = _gt_raw[:, 1:4]
                # 估计轨迹时间戳(与 poses 一一对应)
                _est_ts = np.array([self.tlist[int(self.pg.tstamps_[i])] for i in range(self.n)], dtype=np.float64)
                # 时间同步: 每个估计时间戳取最近的真值样本
                _gt_aligned = np.array([_gt_pos[np.argmin(np.abs(_gt_ts - _et))] for _et in _est_ts])
                try:
                    from evo.core.geometry import umeyama_alignment
                    # 只用开始一段(前 _n_align 帧)算平移+旋转对齐(不含尺度),
                    # 保留尺度差异, 这样若后续尺度崩, 绿色 GT 会与蓝色 VI 逐渐分开可见
                    _n_align = min(50, self.n)
                    _x = _gt_aligned[:_n_align].T.astype(np.float64)
                    _y = poses[:_n_align, :3].T.astype(np.float64)
                    _r, _t, _s = umeyama_alignment(_x, _y, with_scale=False)
                    _gt_aligned = (np.matmul(_r, _gt_aligned.T) + _t[:, None]).T
                except Exception as e:
                    print(f"align GT trajectory failed: {e}")
                plt.plot(_gt_aligned[:, 0], _gt_aligned[:, 1], '-', color='green', label='Ground Truth (aligned)')

        plt.plot(xs, ys, '-', color='blue', label='Current (VI)')
        plt.xlabel('x [m]')
        plt.ylabel('y [m]')
        plt.axis('equal')
        plt.grid(True)
        plt.legend()
        plt.title(title)
        plt.savefig(filename, bbox_inches='tight')
        plt.close()
        print(f"Saved trajectory to {filename}")

    def terminate(self):

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.terminate(self.n)

        if self.cfg.LOOP_CLOSURE:
            self.append_factors(*self.pg.edges_loop())

        for _ in range(12):
            self.ran_global_ba[self.n] = False
            self.update()

        """ interpolate missing poses """
        self.traj = {}
        for i in range(self.n):
            self.traj[self.pg.tstamps_[i]] = self.pg.poses_[i]

        poses = [self.get_pose(t) for t in range(self.counter)]
        poses = lietorch.stack(poses, dim=0)
        poses = poses.inv().data.cpu().numpy()
        tstamps = np.array(self.tlist, dtype=np.float64)
        if self.viewer is not None:
            self.viewer.join()

        # 保存完整最终轨迹 PDF (叠加纯视觉初始化轨迹 + 时间对齐的真值轨迹对比)
        self.save_traj_pdf("traj_all.pdf", "Final Trajectory", ref=self.vo_init_poses, gt=False)

        # Poses: x y z qx qy qz qw
        return poses, tstamps

    def corr(self, coords, indicies=None):
        """ local correlation volume """
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        ii1 = ii % (self.M * self.pmem)
        jj1 = jj % (self.mem)
        corr1 = altcorr.corr(self.gmap, self.pyramid[0], coords / 1, ii1, jj1, 3)
        corr2 = altcorr.corr(self.gmap, self.pyramid[1], coords / 4, ii1, jj1, 3)
        return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)

    def reproject(self, indicies=None):
        """ reproject patch k from i -> j """
        (ii, jj, kk) = indicies if indicies is not None else (self.pg.ii, self.pg.jj, self.pg.kk)
        coords = pops.transform(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk)
        return coords.permute(0, 1, 4, 2, 3).contiguous()

    def append_factors(self, ii, jj):
        self.pg.jj = torch.cat([self.pg.jj, jj])
        self.pg.kk = torch.cat([self.pg.kk, ii])
        self.pg.ii = torch.cat([self.pg.ii, self.ix[ii]])

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        self.pg.net = torch.cat([self.pg.net, net], dim=1)

    def remove_factors(self, m, store: bool):
        assert self.pg.ii.numel() == self.pg.weight.shape[1]
        if store:
            self.pg.ii_inac = torch.cat((self.pg.ii_inac, self.pg.ii[m]))
            self.pg.jj_inac = torch.cat((self.pg.jj_inac, self.pg.jj[m]))
            self.pg.kk_inac = torch.cat((self.pg.kk_inac, self.pg.kk[m]))
            self.pg.weight_inac = torch.cat((self.pg.weight_inac, self.pg.weight[:,m]), dim=1)
            self.pg.target_inac = torch.cat((self.pg.target_inac, self.pg.target[:,m]), dim=1)
        self.pg.weight = self.pg.weight[:,~m]
        self.pg.target = self.pg.target[:,~m]

        self.pg.ii = self.pg.ii[~m]
        self.pg.jj = self.pg.jj[~m]
        self.pg.kk = self.pg.kk[~m]
        self.pg.net = self.pg.net[:,~m]
        assert self.pg.ii.numel() == self.pg.weight.shape[1]

    def motion_probe(self):
        """ kinda hacky way to ensure enough motion for initialization """
        kk = torch.arange(self.m-self.M, self.m, device="cuda")
        jj = self.n * torch.ones_like(kk)
        ii = self.ix[kk]

        net = torch.zeros(1, len(ii), self.DIM, **self.kwargs)
        coords = self.reproject(indicies=(ii, jj, kk))

        with autocast(enabled=self.cfg.MIXED_PRECISION):
            corr = self.corr(coords, indicies=(kk, jj))
            ctx = self.imap[:,kk % (self.M * self.pmem)]
            net, (delta, weight, _) = \
                self.network.update(net, ctx, corr, None, ii, jj, kk)

        return torch.quantile(delta.norm(dim=-1).float(), 0.5)

    def motionmag(self, i, j):
        k = (self.pg.ii == i) & (self.pg.jj == j)
        ii = self.pg.ii[k]
        jj = self.pg.jj[k]
        kk = self.pg.kk[k]

        flow, _ = pops.flow_mag(SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk, beta=0.5)
        return flow.mean().item()

    # def keyframe(self):

    #     i = self.n - self.cfg.KEYFRAME_INDEX - 1
    #     j = self.n - self.cfg.KEYFRAME_INDEX + 1
    #     m = self.motionmag(i, j) + self.motionmag(j, i)
 
    #     if m / 2 < self.cfg.KEYFRAME_THRESH:
    #         k = self.n - self.cfg.KEYFRAME_INDEX
    #         t0 = self.pg.tstamps_[k-1]
    #         t1 = self.pg.tstamps_[k]

    #         dP = SE3(self.pg.poses_[k]) * SE3(self.pg.poses_[k-1]).inv()
    #         self.pg.delta[t1] = (t0, dP)

    #         to_remove = (self.pg.ii == k) | (self.pg.jj == k)
    #         self.remove_factors(to_remove, store=False)

    #         self.pg.kk[self.pg.ii > k] -= self.M
    #         self.pg.ii[self.pg.ii > k] -= 1
    #         self.pg.jj[self.pg.jj > k] -= 1

    #         for i in range(k, self.n-1):
    #             self.pg.tstamps_[i] = self.pg.tstamps_[i+1]
    #             self.pg.colors_[i] = self.pg.colors_[i+1]
    #             self.pg.poses_[i] = self.pg.poses_[i+1]
    #             self.pg.patches_[i] = self.pg.patches_[i+1]
    #             self.pg.intrinsics_[i] = self.pg.intrinsics_[i+1]

    #             self.imap_[i % self.pmem] = self.imap_[(i+1) % self.pmem]
    #             self.gmap_[i % self.pmem] = self.gmap_[(i+1) % self.pmem]
    #             self.fmap1_[0,i%self.mem] = self.fmap1_[0,(i+1)%self.mem]
    #             self.fmap2_[0,i%self.mem] = self.fmap2_[0,(i+1)%self.mem]

    #         # 同步删除 MultiSensorState 中被移除关键帧的状态, 保持 state 索引与 pg 窗口索引一致
    #         if not self.ignore_imu and len(self.state.wTbs) > k:
    #             # 把 k-1->k 与 k->k+1 两段IMU量测合并到 k-1 的预积分器, 再删除第 k 帧
    #             if k > 0:
    #                 merged = gtsam.PreintegratedCombinedMeasurements(self.state.params, self.state.bs[k-1])
    #                 merged_meas = self.state.preintegrations_meas[k-1] + self.state.preintegrations_meas[k]
    #                 for dd in merged_meas:
    #                     if dd[2] > 0:
    #                         merged.integrateMeasurement(dd[0], dd[1], dd[2])
    #                 self.state.preintegrations[k-1] = merged
    #                 self.state.preintegrations_meas[k-1] = merged_meas
    #             del self.state.timestamps[k]
    #             del self.state.wTbs[k]
    #             del self.state.vs[k]
    #             del self.state.bs[k]
    #             del self.state.preintegrations[k]
    #             del self.state.preintegrations_meas[k]
    #             del self.state.gnss_valid[k]
    #             del self.state.gnss_position[k]
    #             del self.state.odo_valid[k]
    #             del self.state.odo_vel[k]

    #         self.n -= 1
    #         self.m-= self.M

    #         if self.cfg.CLASSIC_LOOP_CLOSURE:
    #             self.long_term_lc.keyframe(k)

    #     to_remove = self.ix[self.pg.kk] < self.n - self.cfg.REMOVAL_WINDOW # Remove edges falling outside the optimization window
    #     if self.cfg.LOOP_CLOSURE:
    #         # ...unless they are being used for loop closure
    #         lc_edges = ((self.pg.jj - self.pg.ii) > 30) & (self.pg.jj > (self.n - self.cfg.OPTIMIZATION_WINDOW))
    #         to_remove = to_remove & ~lc_edges
    #     self.remove_factors(to_remove, store=True)

    def keyframe(self):
        
        i = self.n - self.cfg.KEYFRAME_INDEX - 1 #倒数第5帧
        j = self.n - self.cfg.KEYFRAME_INDEX + 1 #倒数第3帧
        m = self.motionmag(i, j) + self.motionmag(j, i)

        # print(f'the mition between {i} and {j} is {m/2}')

        # 时间守卫: k 与 k-1 间隔 >0.5s 时, 即使运动小也判为关键帧, 不删除
        k = self.n - self.cfg.KEYFRAME_INDEX#倒数第4帧
        t0 = self.pg.tstamps_[k-1]
        t1 = self.pg.tstamps_[k]

        TimeToLong = False
        if (t1 - t0) > 0.5:
            TimeToLong = True

        #if m / 2 < self.cfg.KEYFRAME_THRESH and not TimeToLong and self.imu_enabled:#如果运动小于阈值，就不是关键帧; init阶段(imu_enabled=False)不删帧
        if m / 2 < self.cfg.KEYFRAME_THRESH and not TimeToLong:
            k = self.n - self.cfg.KEYFRAME_INDEX#倒数第4帧
            t0 = self.pg.tstamps_[k-1]
            t1 = self.pg.tstamps_[k]


            dP = SE3(self.pg.poses_[k]) * SE3(self.pg.poses_[k-1]).inv()
            self.pg.delta[t1] = (t0, dP)

            to_remove = (self.pg.ii == k) | (self.pg.jj == k)
            self.remove_factors(to_remove, store=False)#此处是不会存的，因为运动不够，不是关键帧

            # 将k之后的索引都减掉
            self.pg.kk[self.pg.ii > k] -= self.M
            self.pg.ii[self.pg.ii > k] -= 1
            self.pg.jj[self.pg.jj > k] -= 1

            # 执行数据移动的操作（从k到当前帧）
            for i in range(k, self.n-1):
                self.pg.tstamps_[i] = self.pg.tstamps_[i+1]
                self.pg.colors_[i] = self.pg.colors_[i+1]
                self.pg.poses_[i] = self.pg.poses_[i+1]
                self.pg.patches_[i] = self.pg.patches_[i+1]
                #self.patches_gt_[i] = self.patches_gt_[i+1]
                self.pg.intrinsics_[i] = self.pg.intrinsics_[i+1]

                self.imap_[i % self.pmem] = self.imap_[(i+1) % self.pmem]
                self.gmap_[i % self.pmem] = self.gmap_[(i+1) % self.pmem]
                self.fmap1_[0,i%self.mem] = self.fmap1_[0,(i+1)%self.mem]
                self.fmap2_[0,i%self.mem] = self.fmap2_[0,(i+1)%self.mem]
                if i == k:
                    # 帧 k 被删: 预积分窗口 P[k](t[k]→t[k+1]) 应并入前一窗口 P[k-1](t[k-1]→t[k]),
                    # 形成连续段 t[k-1]→t[k+1]; 再统一 pop 索引 k 的所有状态。
                    # 用 P[k-1] 的 bias 重新线性化, 保证线性化点一致。
                    merged = gtsam.PreintegratedCombinedMeasurements(
                        self.state.params, self.state.bs[i])
                    for _src in (self.state.preintegrations_meas[i],
                                 self.state.preintegrations_meas[i+1]):
                        for dd in _src:   # dd = [acc, omega, dt, t]
                            if dd[2] > 0:
                                merged.integrateMeasurement(dd[0], dd[1], dd[2])
                    self.state.preintegrations_meas[i] = \
                        self.state.preintegrations_meas[i] + \
                        self.state.preintegrations_meas[i+1]
                    self.state.preintegrations[i] = merged
                    self.state.preintegrations.pop(i+1)
                    self.state.preintegrations_meas.pop(i+1)

                    self.state.wTbs.pop(i)
                    self.state.bs.pop(i)
                    self.state.vs.pop(i)
                    self.state.timestamps.pop(i)

            self.n -= 1 #由于删掉了一帧，所以往前挪一帧
            self.m-= self.M #减去这些patch获得总的patch数量

            if self.cfg.CLASSIC_LOOP_CLOSURE:
                self.long_term_lc.keyframe(k)

        # 当ii是当前帧之前的22帧时，去掉
        to_remove = self.ix[self.pg.kk] < self.n - self.cfg.REMOVAL_WINDOW # Remove edges falling outside the optimization window
        if self.cfg.LOOP_CLOSURE:
            # ...unless they are being used for loop closure
            lc_edges = ((self.pg.jj - self.pg.ii) > 30) & (self.pg.jj > (self.n - self.cfg.OPTIMIZATION_WINDOW))
            to_remove = to_remove & ~lc_edges
        self.remove_factors(to_remove, store=True) #此处则是要存的，因为是关键帧，只是滑动出了窗口


    def __run_global_BA(self):
        """ Global bundle adjustment
         Includes both active and inactive edges """
        full_target = torch.cat((self.pg.target_inac, self.pg.target), dim=1)
        full_weight = torch.cat((self.pg.weight_inac, self.pg.weight), dim=1)
        full_ii = torch.cat((self.pg.ii_inac, self.pg.ii))
        full_jj = torch.cat((self.pg.jj_inac, self.pg.jj))
        full_kk = torch.cat((self.pg.kk_inac, self.pg.kk))

        self.pg.normalize()
        lmbda = torch.as_tensor([1e-4], device="cuda")
        t0 = self.pg.ii.min().item()
        fastba.BA(self.poses, self.patches, self.intrinsics,
            full_target, full_weight, lmbda, full_ii, full_jj, full_kk, t0, self.n, M=self.M, iterations=2, eff_impl=True)
        self.ran_global_ba[self.n] = True

    # def update(self):
    #     with Timer("other", enabled=self.enable_timing):
    #         coords = self.reproject()

    #         with autocast(enabled=True):
    #             corr = self.corr(coords)
    #             ctx = self.imap[:, self.pg.kk % (self.M * self.pmem)]
    #             self.pg.net, (delta, weight, _) = \
    #                 self.network.update(self.pg.net, ctx, corr, None, self.pg.ii, self.pg.jj, self.pg.kk)

    #         lmbda = torch.as_tensor([1e-4], device="cuda")
    #         weight = weight.float()
    #         target = coords[...,self.P//2,self.P//2] + delta.float()

    #     self.pg.target = target
    #     self.pg.weight = weight

    #     with Timer("BA", enabled=self.enable_timing):
    #         try:
    #             # run global bundle adjustment if there exist long-range edges
    #             if (self.pg.ii < self.n - self.cfg.REMOVAL_WINDOW - 1).any() and not self.ran_global_ba[self.n]:
    #                 self.__run_global_BA()
    #             else:
    #                 t0 = self.n - self.cfg.OPTIMIZATION_WINDOW if self.is_initialized else 1
    #                 t0 = max(t0, 1)
    #                 fastba.BA(self.poses, self.patches, self.intrinsics, 
    #                     target, weight, lmbda, self.pg.ii, self.pg.jj, self.pg.kk, t0, self.n, M=self.M, iterations=2, eff_impl=False)
    #         except:
    #             print("Warning BA failed...")

    #         points = pops.point_cloud(SE3(self.poses), self.patches[:, :self.m], self.intrinsics, self.ix[:self.m])
    #         points = (points[...,1,1,:3] / points[...,1,1,3:]).reshape(-1, 3)
    #         self.pg.points_[:len(points)] = points[:]

    def __edges_forw(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - r), 0)
        t1 = self.M * max((self.n - 1), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(self.n-1, self.n, device="cuda"), indexing='ij')
    
    def __run_DBA(self, target, weight, lmbda, ii, jj, kk, t0, t1, eff_impl):
        """ 执行marginalization """
        #last_t1  last_t0 是上一次优化的起止帧
        #t0 t1是这次优化的
        if self.last_t1!=t1 or self.last_t0 != t0:#说明有帧被踢出了
            if self.cur_result is None:
                # 第一次联合优化: 尚无上一次的优化结果与边缘化信息(cur_result/cur_ii 都为None),
                # 无需也无法做 marginalization, 只更新窗口记录
                pass
            elif self.last_t0 >= t0: #新窗口的起始比之前还早
                if eff_impl==False : #若不做GBA
                    t0 = self.last_t0
            else: # self.last_t0 < t0 也就是上一个t0小于当前的t0  #窗口前移了
                # print(f"Marginalization!!!!!!!!!!!{self.tstamp[t1-1]}")
                marg_paras = []
                # Construct a temporary factor graph (related to the old states) to obtain the marginalization information
                graph = gtsam.NonlinearFactorGraph()#构建一个新的图用于存放marginalization的因子

                # 索取要marginalize的索引
                #这个是确定边缘化的边的序号
                marg_idx = torch.logical_and(self.last_t0<=self.cur_ii, self.cur_ii<t0)  # last_t0 <= ii < t0
                marg_idx2 = torch.logical_and(self.cur_ii<self.last_t1-2, self.cur_jj<self.last_t1-2) 
                marg_idx = torch.logical_and(marg_idx, marg_idx2)#获取要marginalize的索引
                #要边缘化的边是1：host帧在last_t0 和t0(不含)之间的边
                #2：再选择target 和host都不是最新两帧的边
                #边缘化的帧是取上面两者的交集
                # marg_idx = (self.cur_ii == self.last_t0)
                marg_ii = self.cur_ii[marg_idx]
                marg_jj = self.cur_jj[marg_idx]
                marg_kk = self.cur_kk[marg_idx]
                marg_t0 = self.last_t0 #上一个t0去掉
                marg_t1 = t0 + 1 #当前的t0+1
                if len(marg_ii) > 0:#有需要边缘化的信息
                    marg_t0 = self.last_t0 
                    marg_t1 = torch.max(marg_jj).item()+1
                    marg_result = gtsam.Values()
                    for i in range(self.last_t0,marg_t1):
                        if i < t0:
                            marg_paras.append(X(i)) #移除窗口的帧 加入待消元的列表
                        marg_result.insert(X(i), self.cur_result.atPose3(X(i))) 
                        #记录边缘化开始的线性化点

                    # 要marginalize的视觉因子
                    #marg的边的weight 和 target  算视觉Hessian
                    #因为要算边缘化信息  就得先构建边缘化帧和其他帧的误差和jacobian
                    #然后构建正规方程 并且把边缘化帧边缘化掉以后剩下的正规方程就是边缘化先验
                    #边缘化先验是这些帧的约束关系  虽然有些帧已经边缘化掉了 但是还是满足这个剩下的正规方程
                    marg_target = self.cur_target[:,marg_idx]
                    marg_weight = self.cur_weight[:,marg_idx]
                    
                    # 接下来添加marginalization的视觉因子
                    bafactor = fastba.BAFactor()#初始化类，准备用于构建视觉的因子
                    # 上面要确认获得的是marg_target, marg_weight,marg_ii, marg_jj, marg_t0, marg_t1,
                    bafactor.init(self.poses.data, self.patches, self.intrinsics,
                            marg_target, marg_weight, lmbda, marg_ii, marg_jj, marg_kk ,self.M, marg_t0, marg_t1, 2, eff_impl)
                    H = torch.zeros([(marg_t1-marg_t0)*6,(marg_t1-marg_t0)*6],dtype=torch.float64,device='cpu')
                    v = torch.zeros([(marg_t1-marg_t0)*6],dtype=torch.float64,device='cpu')
                    bafactor.hessian(H,v)#边缘化 算视觉部分的 H he v
                    
                    for i in range(6): H[i,i] += 0.00025  # for stability

                    # Hg,vg = BA2GTSAM(H,v,self.Tbc)
                    Hgg = gtsam.BA2GTSAM(H,v,self.Tbc)#将BA的Hessian和v转换为gtsam的Hessian和v
                    Hg = Hgg[0:(marg_t1-marg_t0)*6,0:(marg_t1-marg_t0)*6]
                    vg = Hgg[0:(marg_t1-marg_t0)*6,  (marg_t1-marg_t0)*6]
                    vis_factor = CustomHessianFactor(marg_result,Hg,vg)#构建视觉因子
                    #此时还没有消元

                    graph.push_back(vis_factor) # # #添加视觉因子到marginalization的图中

                # 添加其他因子到marginalization的图中
                for i in range(self.last_t0,marg_t1):
                    if i < t0:
                        if X(i) not in marg_paras:
                            marg_paras.append(X(i))
                        if not self.ignore_imu:#若不忽略imu
                            marg_paras.append(V(i))
                            marg_paras.append(B(i))
                            graph.push_back(gtsam.gtsam.CombinedImuFactor(\
                                        X(i),V(i),X(i+1),V(i+1),B(i),B(i+1),\
                                        self.state.preintegrations[i]))#添加IMU因子
                
                # 获取先验的地图
                keys = self.prior_factor_map.keys()#头部先验
                for i in sorted(keys):
                    if i < t0:
                        for iii in range(len(self.prior_factor_map[i])):
                            graph.push_back(self.prior_factor_map[i][iii])
                    del self.prior_factor_map[i]
                # 若有marg_factor则添加到图中
                #rhd
                if not self.marg_factor == None:   #上一轮额marg因子
                    graph.push_back(self.marg_factor)

                #优化获取marginalization的因子
                #把视觉因子   IMU因子 上一轮的marg 因子 以及pose先验因子都加进来得到新的marg因子
                self.marg_factor = gtsam.marginalizeOut(graph,self.cur_result,marg_paras)

                # covariance inflation of IMU biases
                if self.reinit == True:#如果重新初始化
                    all_keys = self.marg_factor.keys()
                    for i in range(len(all_keys)):
                        if all_keys[i] == B(t0):
                            all_keys[i] = B(0)
                    graph = gtsam.NonlinearFactorGraph()
                    graph.push_back(self.marg_factor.rekey(all_keys))
                    b_l = gtsam.BetweenFactorConstantBias(B(0),B(t0),gtsam.imuBias.ConstantBias(np.array([.0,.0,.0]),np.array([.0,.0,.0])),\
                                                        gtsam.noiseModel.Diagonal.Sigmas(self.init_bias_sigma))
                    graph.push_back(b_l)
                    result_tmp = self.marg_factor.linearizationPoint()
                    result_tmp.insert(B(0),result_tmp.atConstantBias(B(t0)))
                    self.marg_factor = gtsam.marginalizeOut(graph,result_tmp,[B(0)])
                    self.reinit = False

            # print(f'last_t0 :{self.last_t0},last_t1: {self.last_t1}; t0: {t0}, t1: {t1}; t0_temp: {t0_temp}, t1_temp: {t1_temp}')
            if eff_impl==False : #若有GBA不更新
                self.last_t0 = t0
            self.last_t1 = t1

        """ optimization多传感器联合后端优化 """
        self.cur_graph = gtsam.NonlinearFactorGraph() # 当前gtsam优化时维护的图（与上面marginalization命名一样，但是含义不一样~）
        params = gtsam.LevenbergMarquardtParams()#;params.setMaxIterations(1)

        # 诊断: 快照 VI 优化前的视觉位姿(DPVO pg.poses_, world->cam)相邻帧位移
        _vis_disp_pre = []
        for _i in range(t0+1, t1):
            _pi = self.pg.poses_[_i][:3].detach().cpu().numpy()
            _pj = self.pg.poses_[_i-1][:3].detach().cpu().numpy()
            _vis_disp_pre.append(float(np.linalg.norm(_pi - _pj)))

        # 接下来开始添加各种因子到gtsam图中
        # imu factor  加 IMU因子
        if not self.ignore_imu:
            for i in range(t0,t1):
                if i > t0:
                    imu_factor = gtsam.gtsam.CombinedImuFactor(\
                        X(i-1),V(i-1),X(i),V(i),B(i-1),B(i),\
                        self.state.preintegrations[i-1])
                    self.cur_graph.add(imu_factor)#把imu预积分添加
        
        # prior factor(此先验因子图感觉像是imu传入的) 加固定先验因子
        keys = self.prior_factor_map.keys()
        for i in sorted(keys):
            if i >= t0 and i < t1:
                for iii in range(len(self.prior_factor_map[i])):
                    self.cur_graph.push_back(self.prior_factor_map[i][iii])#添加先验因子
        
        # marginalization factor
        # if self.marg_factor is not None:  #加边缘化因子
        if eff_impl==False and self.marg_factor is not None: #没有GBA且有边缘化因子
            self.cur_graph.push_back(self.marg_factor) #添加前面marginalization算出来的的因子
        
        # 初始化一系列gtsam中的参数（部分在marginalization中用到的~）
        # active_index    = torch.logical_and(ii>=t0,jj>=t0)#ii与jj的最大值为t0+10.所以此处应该是大于等于t0的为active_index
        self.cur_ii     = ii#[active_index]
        self.cur_jj     = jj#[active_index]
        self.cur_kk     = kk#[active_index]
        self.cur_target = target#[:,active_index]
        self.cur_weight = weight#[:,active_index]

        # 接下来开始构建视觉的约束因子并放入gtsam图中
        H = torch.zeros([(t1-t0)*6,(t1-t0)*6],dtype=torch.float64,device='cpu')
        v = torch.zeros([(t1-t0)*6],dtype=torch.float64,device='cpu')
        dx = torch.zeros([(t1-t0)*6],dtype=torch.float64,device='cpu') #用于获取gtsam的结果然后更新dba的

        bafactor = fastba.BAFactor()#初始化类，准备用于构建视觉的因子
        #进行初始化
        # !下面对
        bafactor.init(self.poses.data, self.patches, self.intrinsics, 
            self.cur_target, self.cur_weight, lmbda, self.cur_ii, self.cur_jj, self.cur_kk, self.M, t0, t1, 2, eff_impl)
        
        """ multi-sensor DBA iterations """
        _pre_rot = _pre_vel = _pre_pos = None
        _post_rot = _post_vel = _post_pos = None
        for iter in range(2):
            if iter > 0:
                self.cur_graph.resize(self.cur_graph.size()-1)#图的size原本为16，resize为15
            bafactor.hessian(H,v) # camera frame
            Hgg = gtsam.BA2GTSAM(H,v,self.Tbc)
            Hg = Hgg[0:(t1-t0)*6,0:(t1-t0)*6]
            vg = Hgg[0:(t1-t0)*6,(t1-t0)*6]  #构建目前窗口内用于gtsam的Handv

            initial = gtsam.Values()
            for i in range(t0,t1):# 给状态初始值
                initial.insert(X(i), self.state.wTbs[i]) # the indice need to be handled
            initial_vis = copy.deepcopy(initial)
            vis_factor = CustomHessianFactor(initial_vis,Hg,vg)
            self.cur_graph.push_back(vis_factor)#基于droid的结果构建视觉的因子

            if not self.ignore_imu:#如果不忽略IMU就把bias加入
                for i in range(t0,t1):
                    initial.insert(B(i),self.state.bs[i])
                    initial.insert(V(i),self.state.vs[i])

            # 优化前 IMU 预积分残差
            if not self.ignore_imu and (self.counter % 10 == 0):
                _pre_rot, _pre_vel, _pre_pos = self._imu_residual(initial, t0, t1)

            optimizer = gtsam.LevenbergMarquardtOptimizer(self.cur_graph, initial, params)#初始化gtsam的优化器
            self.cur_result = optimizer.optimize()#使用gtsam进行优化

            # 优化后 IMU 预积分残差
            if not self.ignore_imu and (self.counter % 10 == 0):
                _post_rot, _post_vel, _post_pos = self._imu_residual(self.cur_result, t0, t1)

            # retraction and depth update  结果更新
            for i in range(t0,t1):
                p0 = initial.atPose3(X(i))
                p1 = self.cur_result.atPose3(X(i))
                xi = gtsam.Pose3.Logmap(p0.inverse()*p1)
                dx[(i-t0)*6:(i-t0)*6+6] = torch.tensor(xi)
                if not self.ignore_imu:
                    self.state.bs[i] = self.cur_result.atConstantBias(B(i))
                    self.state.vs[i] = self.cur_result.atVector(V(i))
                self.state.wTbs[i] = self.cur_result.atPose3(X(i))
            dx = torch.tensor(gtsam.GTSAM2BA(dx,self.Tbc))#姿态的变化
            _ = bafactor.retract(dx)# ! （需要double check） 对pose与patch进 行更新用于下一次的迭代
            gwp_TODO = 1; # TODO debug
        del bafactor #释放内存

        # 诊断日志: 对比 IMU deltaPij vs 视觉位移 vs VI优化后位移 (三者模长均为相邻帧物理位移)
        if self.imu_enabled and (self.counter % 10 == 0):
            _imu_disp, _opt_disp = [], []
            for _i in range(t0+1, t1):
                _imu_disp.append(float(np.linalg.norm(self.state.preintegrations[_i-1].deltaPij())))
                _wi = self.cur_result.atPose3(X(_i)).translation()
                _wj = self.cur_result.atPose3(X(_i-1)).translation()
                _opt_disp.append(float(np.linalg.norm(
                    np.array([_wi[0], _wi[1], _wi[2]]) - np.array([_wj[0], _wj[1], _wj[2]]))))
            print(f"[DIAG] imu_disp(med)={np.median(_imu_disp)*1000:.1f}mm | "
                  f"vis_disp(med)={np.median(_vis_disp_pre)*1000:.1f}mm | "
                  f"opt_disp(med)={np.median(_opt_disp)*1000:.1f}mm  (t0={t0}, t1={t1})")
            _bg = np.array(self.state.bs[t1-1].gyroscope(), dtype=np.float64)
            _ba = np.array(self.state.bs[t1-1].accelerometer(), dtype=np.float64)
            print(f"[DIAG-bias] bg=[{_bg[0]:.4f},{_bg[1]:.4f},{_bg[2]:.4f}] |bg|={np.linalg.norm(_bg):.4f} | "
                  f"ba=[{_ba[0]:.4f},{_ba[1]:.4f},{_ba[2]:.4f}] |ba|={np.linalg.norm(_ba):.4f}")
            if _pre_rot is not None and _post_rot is not None:
                for _k in range(len(_pre_rot)):
                    _i = t0 + _k
                    _meas = self.state.preintegrations_meas[_i] if _i < len(self.state.preintegrations_meas) else []
                    if len(_meas) > 0:
                        _imu_start = _meas[0][3]
                        _imu_end = _meas[-1][3]
                    else:
                        _imu_start = _imu_end = float('nan')
                    _imu_dt = self.state.preintegrations[_i].deltaTij() if _i < len(self.state.preintegrations) else float('nan')
                    print(f"[DIAG-imu_res] i={_i} imu=[{_imu_start:.3f},{_imu_end:.3f}] dt={_imu_dt:.3f} "
                          f"pre(P={_pre_pos[_k]:.4f},V={_pre_vel[_k]:.4f},Q={_pre_rot[_k]:.4f}) "
                          f"post(P={_post_pos[_k]:.4f},V={_post_vel[_k]:.4f},Q={_post_rot[_k]:.4f})")

    def _imu_residual(self, values, t0, t1):
        """计算每个 IMU 因子的 P/V/Q 残差, 返回 (rot_list, vel_list, pos_list)"""
        H1 = np.zeros([15, 6], order='F', dtype=np.float64)
        H2 = np.zeros([15, 3], order='F', dtype=np.float64)
        H3 = np.zeros([15, 6], order='F', dtype=np.float64)
        H4 = np.zeros([15, 3], order='F', dtype=np.float64)
        H5 = np.zeros([15, 6], order='F', dtype=np.float64)
        H6 = np.zeros([15, 6], order='F', dtype=np.float64)
        rot_res, vel_res, pos_res = [], [], []
        for i in range(t0, t1 - 1):
            imu_factor = gtsam.gtsam.CombinedImuFactor(0, 1, 2, 3, 4, 5, self.state.preintegrations[i])
            err = imu_factor.evaluateErrorCustom(
                values.atPose3(X(i)), values.atVector(V(i)),
                values.atPose3(X(i + 1)), values.atVector(V(i + 1)),
                values.atConstantBias(B(i)), values.atConstantBias(B(i + 1)),
                H1, H2, H3, H4, H5, H6)
            rot_res.append(float(np.linalg.norm(err[0:3])))  # Q 旋转
            vel_res.append(float(np.linalg.norm(err[3:6])))  # V 速度
            pos_res.append(float(np.linalg.norm(err[6:9])))  # P 位置
        return rot_res, vel_res, pos_res


    def update(self):
        coords = self.reproject()#进行重投影

        with autocast(enabled=True):
            corr = self.corr(coords) #计算相关性，获取当前帧与上一帧之间的特征匹配信息。
            ctx = self.imap[:, self.pg.kk % (self.M * self.pmem)]
            self.pg.net, (delta, weight, _) = \
                self.network.update(self.pg.net, ctx, corr, None, self.pg.ii, self.pg.jj, self.pg.kk)

        lmbda = torch.as_tensor([1e-4], device="cuda")
        weight = weight.float()
        target = coords[...,self.P//2,self.P//2] + delta.float()

        self.pg.target = target
        self.pg.weight = weight

        # Bundle adjustment进行BA优化
        with Timer("BA", enabled=self.enable_timing):
            try:
                if self.imu_enabled:#如果使用imu  只有VI联合优化后才行
                    t1=self.n
                    eff_impl_flag=False
                    t0 = self.n - self.cfg.OPTIMIZATION_WINDOW if self.is_initialized else 1
                    t0 = max(t0, 1)
                    full_target = self.pg.target
                    full_weight = self.pg.weight
                    full_ii =  self.pg.ii
                    full_jj = self.pg.jj
                    full_kk = self.pg.kk
                    eff_impl_flag=False #对于局部BA优化使用低效的实现

                    self.__run_DBA(target=full_target, weight=full_weight, lmbda=lmbda, ii=full_ii, jj=full_jj,kk=full_kk, t0=t0, t1=t1, eff_impl=eff_impl_flag)
                else:
                    #运行全局BA优化
                    # run global bundle adjustment if there exist long-range edges
                    if (self.pg.ii < self.n - self.cfg.REMOVAL_WINDOW - 1).any() and not self.ran_global_ba[self.n]:
                        # 如果ii中有小于n-REMOVAL_WINDOW-1的值（就是有回环匹配了），且当前帧没有运行过全局BA优化，则运行全局BA优化
                        self.__run_global_BA()
                    else:#运行局部BA优化
                        t0 = self.n - self.cfg.OPTIMIZATION_WINDOW if self.is_initialized else 1
                        t0 = max(t0, 1)
                        fastba.BA(self.poses, self.patches, self.intrinsics, 
                            target, weight, lmbda, self.pg.ii, self.pg.jj, self.pg.kk, t0, self.n, M=self.M, iterations=2, eff_impl=False)
                        # 额外需要进行记录的
                        self.last_t0 = t0 
                        self.last_t1 = self.n

            except Exception:
                import traceback
                print("Warning BA failed...")
                traceback.print_exc()
            
            # 更新点云
            points = pops.point_cloud(SE3(self.poses), self.patches[:, :self.m], self.intrinsics, self.ix[:self.m])
            points = (points[...,1,1,:3] / points[...,1,1,3:]).reshape(-1, 3)
            self.pg.points_[:len(points)] = points[:]

            # 视觉-惯性联合优化后, 保存当前VI轨迹 (叠加纯视觉轨迹做对比)
            #if self.imu_enabled and self.counter % 10 == 0:
             #   self.save_traj_pdf("traj_vi.pdf", "Visual-Inertial Trajectory", ref=self.vo_init_poses)



    def __initialize(self):
        """ initialize the DPVIO system """
        self.t0 = 0 #起始帧的索引
        self.t1 = self.n #结束帧的索引（应该也就是当前的输入数据的索引）

        # 下面进行图的更新
        self.imu_enabled = False #此处图的更新不使用imu
        for itr in range(12):
            self.update() #纯视觉的BA 得到的轨迹和真正的只有尺度和旋转的关系

        # # initialization complete标记初始化成功
        self.is_initialized = True # 初始化完成的标志位  但没有做视觉惯性对齐  第12帧做的 

        # 保存纯视觉初始化完成后的轨迹 (用于与VI联合优化轨迹对比)
        poses = SE3(self.pg.poses_[:self.n]).inv().data.cpu().numpy()
        self.vo_init_poses = poses[:, :3]
        #self.save_traj_pdf("traj_vo_init.pdf", "Pure Visual Trajectory (after init)")


    def __edges_back(self):
        r=self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - 1), 0)
        t1 = self.M * max((self.n - 0), 0)
        return flatmeshgrid(torch.arange(t0, t1, device="cuda"),
            torch.arange(max(self.n-r, 0), self.n, device="cuda"), indexing='ij')
    
    #- `ignore_lever=False` ：用完整外参（含平移），得到真实 body 位姿；
    #`ignore_lever=True` ：把外参的 平移部分清零 ，只保留旋转——相当于假设 camera 和 IMU 原点重合。
    def VisualIMUAlignment(self, t0, t1, ignore_lever, disable_scale = False):
        poses = SE3(self.pg.poses_) #获取pose world to cam0
        wTcs = poses.inv().matrix().cpu().numpy() # cam to cam0

        if not ignore_lever:
            wTbs = np.matmul(wTcs,self.Tbc.inverse().matrix())# body to cam0  no 平移
        else:
            T_tmp = self.Tbc.inverse().matrix()
            T_tmp[0:3,3] = 0.0
            wTbs = np.matmul(wTcs,T_tmp)
        cost = 0.0

        H1 =np.zeros([15,6], order='F', dtype=np.float64)
        H2 =np.zeros([15,3], order='F', dtype=np.float64)
        H3 =np.zeros([15,6], order='F', dtype=np.float64)
        H4 =np.zeros([15,3], order='F', dtype=np.float64)
        H5 =np.zeros([15,6], order='F', dtype=np.float64) # navstate wrt. bias
        H6 =np.zeros([15,6], order='F', dtype=np.float64)

        # 打印每帧图像时间戳 与 对应 IMU segment 的起止时间, 核对帧间预积分窗口是否正确
        print(f"  [TS] ignore_lever={ignore_lever} t0={t0} t1={t1}")
        print(f"  [TS] idx | img_t(i)      | img_t(i+1)   | img_dt | imu_start   | imu_end     | imu_dt  | n_meas")
        for i in range(t0, t1-1):
            _img_ti = self.state.timestamps[i] if i < len(self.state.timestamps) else float('nan')
            _img_tj = self.state.timestamps[i+1] if (i+1) < len(self.state.timestamps) else float('nan')
            _img_dt = _img_tj - _img_ti
            _meas_list = self.state.preintegrations_meas[i] if i < len(self.state.preintegrations_meas) else []
            if len(_meas_list) > 0:
                _imu_start = _meas_list[0][3]
                _imu_end = _meas_list[-1][3]
                _imu_dt = self.state.preintegrations[i].deltaTij() if i < len(self.state.preintegrations) else float('nan')
            else:
                _imu_start = _imu_end = _imu_dt = float('nan')
            _n_meas = len(_meas_list)
            print(f"  [TS] {i:3d} | {_img_ti:.6f} | {_img_tj:.6f} | {_img_dt:.4f} | {_imu_start:.6f} | {_imu_end:.6f} | {_imu_dt:.4f} | {_n_meas}")

        # solveGyroscopeBias
        A = np.zeros([3,3])
        b = np.zeros(3)
        for i in range(t0,t1-1):
            pose_i = gtsam.Pose3(wTbs[i])
            pose_j = gtsam.Pose3(wTbs[i+1])
            Rij = np.matmul(pose_i.rotation().matrix().T,pose_j.rotation().matrix())
            imu_factor = gtsam.gtsam.CombinedImuFactor(0,1,2,3,4,5,self.state.preintegrations[i])
            err = imu_factor.evaluateErrorCustom(pose_i,self.state.vs[i],\
                                                 pose_j,self.state.vs[i+1],\
                self.state.bs[i],self.state.bs[i+1],\
                    H1,H2,H3,H4,H5,H6)
            tmp_A = H5[0:3,3:6]
            tmp_b = err[0:3]
            _err_norm = np.linalg.norm(tmp_b)
            if 1:
                _dR_imu = self.state.preintegrations[i].deltaRij().matrix()
                _ang_imu = np.degrees(np.arccos(np.clip((np.trace(_dR_imu)-1)/2, -1, 1)))
                _ang_vis = np.degrees(np.arccos(np.clip((np.trace(Rij)-1)/2, -1, 1)))
                print(f"[TIS frame {i}] err={_err_norm:.4f} vis_rot={_ang_vis:.2f}deg imu_rot={_ang_imu:.2f}deg")
            print(f"before idx is {i} err norm is {_err_norm:.4f}")
            cost +=  np.dot(tmp_b,tmp_b)
            A += np.matmul(tmp_A.T,tmp_A)
            b += np.matmul(tmp_A.T,tmp_b)
        try:
            bg = -np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            print("[solveGyroBias] singular matrix, retry later")
            return False
        # 关键: 这里解出的是 bias 增量(δbg), 必须累加到当前 bias 上;
        # 否则每次重建都用增量覆盖, bg 会在真实值与 0 之间极限环振荡(日志 0.085↔0.008 交替)
        bg_prev = np.array(self.state.bs[t0].gyroscope(), dtype=np.float64)
        bg = bg_prev + bg
        bg_norm = np.linalg.norm(bg)

        for i in range(0,t1-1):
            pim = gtsam.PreintegratedCombinedMeasurements(self.state.params,\
                  gtsam.imuBias.ConstantBias(np.array([.0,.0,.0]),bg))
            for iii in range(len(self.state.preintegrations_meas[i])):
                dd = self.state.preintegrations_meas[i][iii]
                if dd[2] > 0: pim.integrateMeasurement(dd[0],dd[1],dd[2])
            self.state.preintegrations[i] = pim
            self.state.bs[i] = gtsam.imuBias.ConstantBias(np.array([.0,.0,.0]),bg)
        print(f'bg: {bg} bg_norm={bg_norm:.4f} rad/s (正常应 <~0.05, 逐帧乱跳说明预积分/时序有问题)')
        
        #cal error of imu factor
        if 0:
            for i in range(t0,t1-1):
                pose_i = gtsam.Pose3(wTbs[i])
                pose_j = gtsam.Pose3(wTbs[i+1])
                Rij = np.matmul(pose_i.rotation().matrix().T,pose_j.rotation().matrix())
                imu_factor = gtsam.gtsam.CombinedImuFactor(0,1,2,3,4,5,self.state.preintegrations[i])
                err = imu_factor.evaluateErrorCustom(pose_i,self.state.vs[i],\
                                                    pose_j,self.state.vs[i+1],\
                    self.state.bs[i],self.state.bs[i+1],\
                        H1,H2,H3,H4,H5,H6)
                tmp_A = H5[0:3,3:6]
                tmp_b = err[0:3]
                print(f"after idx is {i} err norm is {np.linalg.norm(tmp_b):.4f}")

        #先求解陀螺仪的bias 
        # linearAlignment
        all_frame_count = t1 - t0
        n_state = all_frame_count * 3 + 3 + 1
        A = np.zeros([n_state,n_state])
        b = np.zeros(n_state)
        # i_count 必须等于 (i - t0), 保证 velocity 行与下游 x[_ii*3:_ii*3+3] 提取对齐
        for i in range(t0,t1-1):
            pose_i = gtsam.Pose3(wTbs[i])
            pose_j = gtsam.Pose3(wTbs[i+1])
            R_i = pose_i.rotation().matrix()
            t_i = pose_i.translation()
            R_j = pose_j.rotation().matrix()
            t_j = pose_j.translation()
            pim = self.state.preintegrations[i]
            tic = self.Tbc.translation()

            tmp_A = np.zeros([6,10])
            tmp_b = np.zeros(6)
            dt = pim.deltaTij()
            tmp_A[0:3,0:3] = -dt * np.eye(3,3)
            tmp_A[0:3,6:9] = R_i.T * dt * dt / 2
            tmp_A[0:3,9] = np.matmul(R_i.T, t_j-t_i) / 100.0
            tmp_b[0:3] = pim.deltaPij()
            tmp_A[3:6,0:3] = -np.eye(3,3)
            tmp_A[3:6,3:6] = np.matmul(R_i.T, R_j)
            tmp_A[3:6,6:9] = R_i.T * dt
            tmp_b[3:6] = pim.deltaVij()

            r_A = np.matmul(tmp_A.T,tmp_A)
            r_b = np.matmul(tmp_A.T,tmp_b)

            i_count = i - t0  # 行槽位与 frame index 一一对应
            A[i_count*3:i_count*3+6,i_count*3:i_count*3+6] += r_A[0:6,0:6]
            b[i_count*3:i_count*3+6] += r_b[0:6]
            A[-4:,-4:] += r_A[-4:,-4:]
            b[-4:] += r_b[-4:]

            A[i_count*3:i_count*3+6,n_state-4:] += r_A[0:6,-4:]
            A[n_state-4:,i_count*3:i_count*3+6] += r_A[-4:,0:6]
        
        A = A * 1000.0
        b = b * 1000.0
        # 跳过 bad frame 后, 某些 velocity 行可能全零(连续 bad), 直接 inv 会奇异;
        # 加极小对角正则, 让欠定行解成 0 而不崩溃
        A += np.eye(n_state) * 1e-6
        try:
            x = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            print("[linearAlignment] singular matrix, retry later")
            return False
        s = x[n_state-1] / 100.0
        # 线性对齐残差: 用解出的 v/g/s 回代每个相邻帧的 6 维约束(真实最小二乘残差), 越小越一致
        g_hat = x[n_state-4:n_state-1]
        s_hat = x[n_state-1]
        _res_pos_sq = 0.0
        _res_vel_sq = 0.0
        _n_res = 0
        for i in range(t0, t1-1):
            _ii = i - t0
            _pi = gtsam.Pose3(wTbs[i]); _pj = gtsam.Pose3(wTbs[i+1])
            _Ri = _pi.rotation().matrix(); _ti = _pi.translation()
            _Rj = _pj.rotation().matrix(); _tj = _pj.translation()
            _pim = self.state.preintegrations[i]
            _dt = _pim.deltaTij()
            _A = np.zeros([6,10]); _b = np.zeros(6)
            _A[0:3,0:3] = -_dt*np.eye(3)
            _A[0:3,6:9] = _Ri.T*_dt*_dt/2
            _A[0:3,9] = np.matmul(_Ri.T, _tj-_ti)/100.0
            _b[0:3] = _pim.deltaPij()
            _A[3:6,0:3] = -np.eye(3)
            _A[3:6,3:6] = np.matmul(_Ri.T,_Rj)
            _A[3:6,6:9] = _Ri.T*_dt
            _b[3:6] = _pim.deltaVij()
            _p = np.zeros(10)
            _p[0:3] = x[_ii*3:_ii*3+3]
            _p[3:6] = x[(_ii+1)*3:(_ii+1)*3+3]
            _p[6:9] = g_hat
            _p[9] = s_hat
            _r = np.matmul(_A,_p) - _b
            _res_pos_sq += float(np.dot(_r[0:3],_r[0:3]))
            _res_vel_sq += float(np.dot(_r[3:6],_r[3:6]))
            _n_res += 1
        res_pos = float(np.sqrt(_res_pos_sq/max(_n_res,1)))
        res_vel = float(np.sqrt(_res_vel_sq/max(_n_res,1)))

        g = x[-4:-1]
        #线性对齐 求解重力 速度 尺度

        # RefineGravity
        g0 = g / np.linalg.norm(g) * 9.81
        lx = np.zeros(3)
        ly = np.zeros(3)
        n_state = all_frame_count * 3 + 2 + 1
        A = np.zeros([n_state,n_state])
        b = np.zeros(n_state)

        for k in range(4):
            aa = g / np.linalg.norm(g)
            tmp = np.array([.0,.0,1.0])

            bb = (tmp - np.dot(aa,tmp) * aa)
            bb /= np.linalg.norm(bb)
            cc = np.cross(aa,bb)
            bc = np.zeros([3,2])
            bc[0:3,0] = bb
            bc[0:3,1] = cc
            lxly = bc
            
            for i in range(t0,t1-1):
                pose_i = gtsam.Pose3(wTbs[i])
                pose_j = gtsam.Pose3(wTbs[i+1])
                R_i = pose_i.rotation().matrix()
                t_i = pose_i.translation()
                R_j = pose_j.rotation().matrix()
                t_j = pose_j.translation()
                tmp_A = np.zeros([6,9])
                tmp_b = np.zeros(6)
                pim = self.state.preintegrations[i]
                dt = pim.deltaTij()

                tmp_A[0:3,0:3] = -dt *np.eye(3,3)
                tmp_A[0:3,6:8] = np.matmul(R_i.T,lxly) * dt * dt /2
                tmp_A[0:3,8]   = np.matmul(R_i.T,t_j - t_i) / 100.0
                tmp_b[0:3] = pim.deltaPij() - np.matmul(R_i.T,g0) * dt * dt / 2

                tmp_A[3:6,0:3] = -np.eye(3)
                tmp_A[3:6,3:6] = np.matmul(R_i.T,R_j)
                tmp_A[3:6,6:8] = np.matmul(R_i.T,lxly) * dt
                tmp_b[3:6] = pim.deltaVij() - np.matmul(R_i.T,g0) * dt

                r_A = np.matmul(tmp_A.T,tmp_A)
                r_b = np.matmul(tmp_A.T,tmp_b)

                i_count = i - t0  # 与 linearAlignment 行槽位一致
                A[i_count*3:i_count*3+6,i_count*3:i_count*3+6] += r_A[0:6,0:6]
                b[i_count*3:i_count*3+6] += r_b[0:6]
                A[-3:,-3:] += r_A[-3:,-3:]
                b[-3:] += r_b[-3:]

                A[i_count*3:i_count*3+6,n_state-3:] += r_A[0:6,-3:]
                A[n_state-3:,i_count*3:i_count*3+6] += r_A[-3:,0:6]

            A = A * 1000.0
            b = b * 1000.0
            A += np.eye(n_state) * 1e-6
            x = np.matmul(np.linalg.inv(A),b)
            dg = x[-3:-1]
            g0 = g0 + np.matmul(lxly,dg)
            g0 = g0 / np.linalg.norm(g0) * 9.81
            s = x[-1] / 100.0
        #print(s,g0,x)

        if disable_scale:
            s = 1.0
            
        # print('g,s:',g,s)
        print(f'\033[31m the calculate g {g} and scaler {s} \033[0m ')
        g_norm = np.linalg.norm(g)
        try:
            vs_hat = x[0:(t1-t0)*3].reshape(-1,3)
            max_v = float(np.max(np.linalg.norm(vs_hat, axis=1)))
        except Exception:
            max_v = float('nan')
        # 对齐前视觉系任意朝向, g 方向无约束; 只需幅值接近重力且尺度合理
        print(f'[VI-init] | |g|={g_norm:.3f} m/s^2 | s={s:.4f} | '
              f'max|v|={max_v:.3f} m/s | res_pos={res_pos:.3f} m | res_vel={res_vel:.3f} m/s')
        if math.fabs(g_norm - 9.81) < 0.5 and s > 0:
            print('V-I successfully initialized!')
        else:
            # 重力幅值或尺度不合法, 不改动任何状态, 让上层下一帧重试
            print(f'V-I alignment failed (|g|={g_norm:.3f}, s={s:.4f}), retry later')
            return False

        # visualInitialAlign
        wTbs[:,0:3,3] *= s # !!!!!!!!!!!!!!!!!!!!!!!!
        for i in range(0, t1-t0):
            self.state.vs[i+t0] = np.matmul(wTbs[i+t0,0:3,0:3],x[i*3:i*3+3])
        
        # g2R
        ng1 = g0/ np.linalg.norm(g0)
        ng2 = np.array([0,0,1.0]) # g0 是 -g_w(天空方向), 旋转到 +z(天空在上), 与 gtsam n_gravity=[0,0,-9.807] 一致
        R0 = trans.FromTwoVectors(ng1,ng2)
        yaw = trans.R2ypr(R0)[0]
        R0 = np.matmul(trans.ypr2R(np.array([-yaw,0,0])),R0)


        g = np.matmul(R0,g0)
        for i in range(0,t1):
            wTbs[i,0:3,3] = np.matmul(R0,wTbs[i,0:3,3])
            wTbs[i,0:3,0:3] = np.matmul(R0,wTbs[i,0:3,0:3])
            self.state.vs[i] = np.matmul(R0, self.state.vs[i])
            self.state.wTbs[i] = gtsam.Pose3(wTbs[i])

        self.vi_init_t1 = t1
        self.vi_init_time = self.tlist[self.pg.tstamps_[t1-1]]

        if not ignore_lever:
            wTcs = np.matmul(wTbs,self.Tbc.matrix())
        else:
            T_tmp = self.Tbc.matrix()
            T_tmp[0:3,3] = 0.0
            wTcs = np.matmul(wTbs,T_tmp)
    
        for i in range(0,t1):
            TTT = np.linalg.inv(wTcs[i])
            q = torch.tensor(Rotation.from_matrix(TTT[:3, :3]).as_quat())
            t = torch.tensor(TTT[:3,3])
            self.pg.poses_[i] = torch.cat([t,q])
            # self.disps[i] /= s
            #self.patches_gt_[i,:,2] /= s #对所有的patch的深度进行改写
            self.pg.patches_[i,:,2] /= s

        return True
        
        # # 对于所有非关键帧的pose
        # s = torch.tensor(s).to(dtype=self.pg.poses_.dtype, device=self.pg.poses_.device)
        # for t, (t0, dP) in self.pg.delta.items():
        #     self.pg.delta[t] = (t0, dP.scale(s))
    
    #彻底VI的初始化 
    def init_VI(self):
        """ initialize the V-I system, referring to VIN-Fusion """
        # 滑动窗口: 需要足够多的好帧做线性对齐(skip bad frame 后至少剩 ~30 对)
        # 太短 (t1-12) 跳过 3-5 个 bad frame 后只剩 ~7 对, 尺度 s 欠定解成噪声
        t0_win = max(self.t0, self.t1 - 15)
        sum_g = np.zeros(3,dtype = np.float64)
        ccount = 0
        for i in range(t0_win ,self.t1-1):#t1-8
            dt = self.state.preintegrations[i].deltaTij()
            tmp_g = self.state.preintegrations[i].deltaVij()/dt
            sum_g += tmp_g
            ccount += 1
        aver_g = sum_g * 1.0 / ccount
        var_g = 0.0
        for i in range(t0_win ,self.t1-1):   #t1-8
            dt = self.state.preintegrations[i].deltaTij()
            tmp_g = self.state.preintegrations[i].deltaVij()/dt
            var_g += np.linalg.norm(tmp_g - aver_g)**2
        var_g =math.sqrt(var_g/ccount)
        #先计算加速度的方差  如果方差小 则激励不够 不进行初始化
        if var_g < 0.25: #若方差小于0.25,就证明IMU的激励不够
            print("IMU excitation not enough!",var_g)
        else:
            # 尺度 s 需要窗口内足够的相对平移位移, 否则线性对齐欠定(s 解成噪声, 不收敛到 1)
            # var_g 只反映旋转/加速度激励, 不足以判断尺度可观测性, 这里单独检查平移位移
            # 尺度 s 需要窗口内足够的平移位移; 用 IMU 预积分位移(米制)判断, 视觉位移是任意尺度无法定阈值
            # 用中值而非求和: 对 bad frame 离群值鲁棒, 且直接反映"典型帧对的平移激励"
            _deltaT_list = []
            for _i in range(t0_win, self.t1-1):
                _dp = np.linalg.norm(self.state.preintegrations[_i].deltaTij())
                _deltaT_list.append(_dp)
                print("deltaTij:",_dp, self.state.preintegrations[_i].deltaTij())
            _deltaT_med = float(np.median(_deltaT_list)) if _deltaT_list else 0.0
            if _deltaT_med < 0.1:   # 单位: 米; 典型帧对平移 < 0.1m 说明仍在悬停段, s 不可观
                print(f"translation excitation not enough! median(deltaTij)={_deltaT_med:.4f} m (<0.1)")
                #return
            #os._exit(0)
            poses = SE3(self.pg.poses_)
            # 记录纯视觉(初始化阶段, 尚未做 V-I 对齐)的完整轨迹, 供后续与 VI 联合优化轨迹在同一图里对齐对比
            self.vo_init_poses = SE3(self.pg.poses_[:self.t1]).inv().data.cpu().numpy()[:, :3]
            #breakpoint()
            for i in range(0,self.t1):
                ppp = np.matmul(poses[i].cpu().inv().matrix(),np.linalg.inv(self.Ti1c))[0:3,3]
            
            #`VisualIMUAlignment` 是做"视觉轨迹 ↔ IMU 轨迹"的对齐：解出尺度、重力、速度、陀螺 bias，并把尺度回写到位姿和 patch 深度上。
            # `ignore_lever=True` 表示 先忽略 camera-IMU 之间的杆臂平移 （把外参平移清零），避免初始阶段杆臂误差污染尺度/重力估计；
            # 等位姿经过一轮 BA 变准后，再用`ignore_lever=False` 引入完整杆臂精对齐。
            if 1:#如果有IMU
                if not self.VisualIMUAlignment(t0_win ,self.t1, ignore_lever= True):
                    print("VI alignment failed, will retry next frame")
                    return
                # 第1次对齐成功即立即开启 IMU 因子, 否则后续 self.update() 是纯视觉 BA,
                # 没有尺度锚点会把刚设好的米制尺度漂回任意尺度, 导致第2/3次对齐 s 飘到 1.9~2.1 永远过不了
                # 关键: 立即开启, 让下面 self.update() 走 VI 联合优化锁尺度 (而非纯视觉 BA 漂尺度)
                self.update()#更新图 (此时 imu_enabled=True, 用 VI 联合优化, 尺度被 IMU 因子锁住)
                # 以下两次是 refine (带完整杆臂), 失败也不回退 imu_enabled, 只是尺度不再精修
                self.VisualIMUAlignment(t0_win ,self.t1, ignore_lever= False)
                self.update()
                bo2 = self.VisualIMUAlignment(t0_win ,self.t1, ignore_lever= False)
                if bo2:
                    self.imu_enabled = True 
                    # VI 初始化完成: 立即保存 纯视觉轨迹 vs VI 联合优化轨迹 对比图
                    self.save_traj_pdf("traj_vo_vs_vi.pdf", "Pure Visual vs VI (after init)", ref=self.vo_init_poses)

            self.set_prior(self.last_t0,self.t1)  #给这些pose锁定先验
            #self.set_prior(self.t1-10,self.t1)  #给这些pose锁定先验

            for itr in range(1):
                self.update() #做一次VI优化

            


    def VIO_update(self):
        """ perform VIO/EIO update """
        self.t1 = self.n

        ## predict pose: 用 IMU 积分结果覆盖新帧视觉位姿, 让视觉位姿(pg.poses_)和 IMU 位姿(wTbs)从同一起点出发
        if self.imu_enabled:
            Twc = (self.state.wTbs[-1] * self.Tbc).matrix()   # body→world ∘ body→cam = world→cam
            TTT = np.linalg.inv(Twc)                          # cam→world
            q = torch.tensor(Rotation.from_matrix(TTT[:3, :3]).as_quat())
            t = torch.tensor(TTT[:3, 3])
            self.pg.poses_[self.t1-1] = torch.cat([t, q])
        

        #所以之前的问题是IMU的状态和视觉的状态不一致导致的  都需要用IMU预积分的结果

        self.update()#进行更新操作
        #如果已经VI联合优化后  则执行 边缘化 和  VI联合优化 
        #如果还没VI联合优化  即没彻底初始化 则执行纯视觉BA
        #视觉得有12帧才会开始彻底初始化  

        #VI联合优化
        #1：先计算新的边缘化信息 根据视觉因子  IMU因子 先验因子 上一帧的边缘化信息
        #2：重新在新的窗口优化  根据视觉因子  IMU因子 先验因子 边缘化信息

        # 将pose结果保存输出
        poses = SE3(self.pg.poses_)#获取pose
        TTT = np.matmul(poses[self.t1-1].cpu().inv().matrix(),np.linalg.inv(self.Ti1c))#获取最新一帧并且转换为body frame下
        # 若使用了imu或者只使用了视觉并且已经初始化了
        self.keyframe()#关键帧的管理
        self.t1=self.n#更新t1,因为前面关键帧处可能受到影响了！（此处应该主要影响初始化！！！）
        ## 尝试视觉惯性初始化.try initializing VI（vi_warmup为视觉初始化的帧数为12）
        if self.t1 > self.vi_warmup and self.vi_init_t1 < 0: #帧数大于12且初始化时间小于0
            if 1:
                self.init_VI() #只有当使用了IMU的时候才会进行视觉初始化
                print("init VI done")
                #if self.imu_enabled:
                if 0:
                    import matplotlib
                    #matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    from pathlib import Path
                    from evo.core import sync
                    from evo.core.trajectory import PoseTrajectory3D
                    from evo.core.geometry import umeyama_alignment

                    # 当前估计轨迹: cam->world 平移 + 对应时间戳
                    poses = SE3(self.pg.poses_[:self.t1])       # world->cam
                    wTcs = poses.inv().matrix().cpu().numpy()   # cam->world
                    est_pos = wTcs[:, :3, 3]
                    est_ts = np.array([self.tlist[self.pg.tstamps_[i]] for i in range(self.t1)])

                    # 读 EuRoC 真值(全部, 时间戳 ns->秒)
                    gt_candidates = [
                        Path("../DPVO/datasets/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv"),
                        Path("datasets/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv"),
                    ]
                    gt_ts = None
                    gt_pos = None
                    for _gp in gt_candidates:
                        if _gp.is_file():
                            _gt = np.loadtxt(_gp, delimiter=",", skiprows=1)
                            gt_ts = _gt[:, 0] / 1e9   # ns -> s
                            gt_pos = _gt[:, 1:4]
                            # 只保留 est 时间戳范围内的 GT 子集, 避免 28712 行全量关联
                            _mask = (gt_ts >= est_ts.min() - 0.1) & (gt_ts <= est_ts.max() + 0.1)
                            gt_ts = gt_ts[_mask]
                            gt_pos = gt_pos[_mask]
                            break

                    # 画图: 先按时间同步 est/gt, 再做 Umeyama 含尺度对齐
                    plt.figure(figsize=(8, 6))
                    if gt_pos is not None and len(gt_pos) >= 3:
                        _q = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(est_pos), 1))
                        _gq = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(gt_pos), 1))
                        est_traj = PoseTrajectory3D(positions_xyz=est_pos, orientations_quat_wxyz=_q, timestamps=est_ts)
                        gt_traj = PoseTrajectory3D(positions_xyz=gt_pos, orientations_quat_wxyz=_gq, timestamps=gt_ts)
                        gt_s, est_s = sync.associate_trajectories(gt_traj, est_traj)
                        # 只用旋转+平移对齐(保留尺度), 这样才能看出初始化尺度是否正确
                        r, t, s = umeyama_alignment(gt_s.positions_xyz.T, est_s.positions_xyz.T, with_scale=False)
                        gt_aligned = (np.matmul(r, gt_s.positions_xyz.T) + t[:, None]).T
                        plt.plot(gt_aligned[:, 0], gt_aligned[:, 1], '--', color='gray', label='GT (aligned)')
                        plt.plot(est_s.positions_xyz[:, 0], est_s.positions_xyz[:, 1], '-', color='blue', label='Est (VI init)')
                        # 量化尺度: 估计轨迹 vs GT 的路径长度比(1.0 表示尺度正确)
                        _len_est = float(np.sum(np.linalg.norm(np.diff(est_s.positions_xyz, axis=0), axis=1)))
                        _len_gt = float(np.sum(np.linalg.norm(np.diff(gt_s.positions_xyz, axis=0), axis=1)))
                        print(f"[SCALE] est path len={_len_est:.3f} m, gt path len={_len_gt:.3f} m, ratio(est/gt)={_len_est/max(_len_gt,1e-9):.4f}")
                    else:
                        plt.plot(est_pos[:, 0], est_pos[:, 1], '-', color='blue', label='Est (VI init)')
                    plt.xlabel('x [m]'); plt.ylabel('y [m]')
                    plt.axis('equal'); plt.grid(True); plt.legend()
                    plt.title('Estimated vs Ground-Truth (init window)')
                    plt.savefig("traj_est_vs_gt.pdf", bbox_inches='tight')
                    plt.close()
                    print(f"Saved traj_est_vs_gt.pdf (est {len(est_pos)} frames, gt {0 if gt_pos is None else len(gt_pos)} frames)")
                #@os._exit(0)
        #结束当前帧的处理



    def __call__(self, tstamp, image, intrinsics,imu_data):
        """ track new frame """
        #print("enter call funtion")
        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc(image, self.n)

        if (self.n+1) >= self.N:
            raise Exception(f'The buffer size is too small. You can increase it using "--opts BUFFER_SIZE={self.N*2}"')

        if self.viewer is not None:
            self.viewer.update_image(image.contiguous())

        image = 2 * (image[None,None] / 255.0) - 0.5  #-0.5到1.5
        
        with autocast(enabled=self.cfg.MIXED_PRECISION):
            fmap, gmap, imap, patches, _, clr = \
                self.network.patchify(image,
                    patches_per_image=self.cfg.PATCHES_PER_FRAME, 
                    centroid_sel_strat=self.cfg.CENTROID_SEL_STRAT, 
                    return_color=True)  #fmap imap gmap 提取  全图特征  每个patch特征 全图contxt

        ### update state attributes ###
        self.tlist.append(tstamp)
        self.pg.tstamps_[self.n] = self.counter
        self.pg.intrinsics_[self.n] = intrinsics / self.RES

        # color info for visualization
        clr = (clr[0,:,[2,1,0]] + 0.5) * (255.0 / 2)
        self.pg.colors_[self.n] = clr.to(torch.uint8)

        self.pg.index_[self.n + 1] = self.n + 1
        self.pg.index_map_[self.n + 1] = self.m + self.M

        #VI初始化之前可以用 但是VI初始化之后需要用IMU预积分出来的结果转到cam下 要不两者的优化的点不一致
        if self.n > 1:
            if self.cfg.MOTION_MODEL == 'DAMPED_LINEAR':
                P1 = SE3(self.pg.poses_[self.n-1])
                P2 = SE3(self.pg.poses_[self.n-2])
                # To deal with varying camera hz
                *_, a,b,c = [1]*3 + self.tlist
                fac = (c-b) / (b-a)
                xi = self.cfg.MOTION_DAMPING * fac * (P1 * P2.inv()).log()
                tvec_qvec = (SE3.exp(xi) * P1).data
                self.pg.poses_[self.n] = tvec_qvec
            else:
                tvec_qvec = self.poses[self.n-1]
                self.pg.poses_[self.n] = tvec_qvec
        # TODO better depth initialization
        #如果已经初始化 那用前两帧的深度中值
        #如果没有初始化 则用随机数做深度初始化
        patches[:,:,2] = torch.rand_like(patches[:,:,2,0,0,None,None])
        if self.is_initialized:
            s = torch.median(self.pg.patches_[self.n-3:self.n,:,2])
            patches[:,:,2] = s
        self.pg.patches_[self.n] = patches

        ### update network attributes ###
        #更新当前帧的imap gmap fmap
        self.imap_[self.n % self.pmem] = imap.squeeze()
        self.gmap_[self.n % self.pmem] = gmap.squeeze()
        self.fmap1_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 1, 1)
        self.fmap2_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 4, 4)

        #需要把Iinit_IMU 放到这个位置做  然后如果是关键帧了 再把预积分结果存进去 
        #因为现在不是一下读取所有IMU 而是把IMU和图像配对放进来
        #todo 
        self.imu_data = imu_data
        if not self.is_init:#如果是第一帧
            #初始化第一帧的state信息: 用 min(图像时间, 首个IMU时间) 作为初始时刻,
            #保证首帧 segment 里的 IMU 样本时间戳不早于初始时刻
            cur_t = min(tstamp, self.imu_data[0][0])
            self.state.init_first_state(cur_t,np.zeros(3),\
                                        np.eye(3),\
                                        np.zeros(3))#将状态初始化为0（除了时间）
            # 然后把首帧 segment 里所有 <= 当前帧时间的IMU样本都灌入预积分
            for row in self.imu_data:
                print(row[0],tstamp)
                if row[0] <= tstamp:
                    self.state.append_imu(row[0],\
                                            row[4:7],\
                                            row[1:4]/180*math.pi)
            self.is_init = True
            print("the cam time is ",tstamp)
            #os._exit(0)
        else:
            cur_t = tstamp
            imu_idx_c = 0
            while imu_idx_c < len(self.imu_data) and self.imu_data[imu_idx_c][0] < cur_t: #在当前时间之前的imu数据都加入
                self.state.append_imu(self.imu_data[imu_idx_c][0],\
                                        self.imu_data[imu_idx_c][4:7],\
                                        self.imu_data[imu_idx_c][1:4]/180*math.pi)
                imu_idx_c += 1
            #IMU数据耗尽时复用最后一个样本的量测积分到当前帧时间
            if imu_idx_c >= len(self.imu_data):
                imu_idx_c = len(self.imu_data) - 1
            self.state.append_imu(cur_t,\
                                        self.imu_data[imu_idx_c][4:7],\
                                       self.imu_data[imu_idx_c][1:4]/180*math.pi)#此处插入一次当前时间以及大于等于当前时间的IMU观测量，应该是为了保证连续性
            # 注意: append_img 不在这里调用, 而是等帧被窗口接受后(通过 motion_probe)再入列,
            # 保证 len(state)==n 与 pg 帧索引一致, 被丢弃帧的 IMU 量测自动并入下一帧预积分
        #至此搞定了 当前帧的IMU的预积分（当前帧之前 上一帧之后的所有的IMU） 以及当前帧的状态的初始化
        self.counter += 1
        if self.n > 0 :#and not self.is_initialized:
            if self.motion_probe() < 2:
                # 距上一关键帧超过 0.5s 则强行接受为关键帧, 避免长时间静止段无关键帧导致预积分窗口跨长
                _dt_since_last = (tstamp - self.state.timestamps[-1]) if self.state.timestamps else 0.0
                if _dt_since_last > 0.5:
                    print(f"[KF-force] dt_since_last={_dt_since_last:.3f}s > 0.5s, force accept keyframe (motion_probe={self.motion_probe():.2f})")
                else:
                    self.pg.delta[self.counter - 1] = (self.counter - 2, Id[0])
                    return
            

        # 帧被窗口接受后才入列 IMU 状态, 保持 len(state)==n 与 pg 帧索引一致
        # 首帧 (n==0) 已由 init_first_state 入列, 这里跳过
        #append img后会加个imu预积分因子  但这个此次优化是不用的  为的是下一次进来图像的时候用
        if self.n > 0:
            self.state.append_img(tstamp)#前面通过了筛选了

        self.n += 1
        self.m += self.M

        if self.cfg.LOOP_CLOSURE:
            if self.n - self.last_global_ba >= self.cfg.GLOBAL_OPT_FREQ:
                """ Add loop closure factors """
                lii, ljj = self.pg.edges_loop()
                if lii.numel() > 0:
                    self.last_global_ba = self.n
                    self.append_factors(lii, ljj)

        # Add forward and backward factors
        self.append_factors(*self.__edges_forw())
        self.append_factors(*self.__edges_back())

        if self.n == 8 and not self.is_initialized:
            self.__initialize()#进行视觉与惯性的初始化   还没有做视觉和IMU的惯性对齐之类的
            print("end init")
            #os._exit(0)
            

        elif self.is_initialized:
            self.VIO_update()#进行VIO的更新,同时包含了上面两个函数
            #self.update()
            #self.keyframe()

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.attempt_loop_closure(self.n)
            self.long_term_lc.lc_callback()
