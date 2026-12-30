import subprocess, pickle, threading, time
from collections import deque
import zmq, numpy as np

# 自动获取 WSL2 对应的 Windows 宿主机 IP
#WIN_IP = subprocess.check_output("ip route | awk '/default/ {print $3}'", shell=True).decode().strip()
WIN_IP = "127.0.0.1"
class D435iLiveStream:
    def __init__(self, port=5555,**kwargs):
        self.port = port
        self.running = False
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.gyro_buf = deque(maxlen=400000)
        self.accel_buf = deque(maxlen=400000)
        self.imu_synced = []
        self.img_queue = deque(maxlen=10)
        self.last_img_ts = None
        self.last_imu_emit = None

    def _recv_loop(self):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.connect(f"tcp://{WIN_IP}:{self.port}")
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        while self.running:
            if sock.poll(100):
                kind, ts_s, data = pickle.loads(sock.recv())
                with self.cond:
                    if kind == "img":
                        self.img_queue.append((ts_s, data))
                        self.cond.notify_all()
                    elif kind == "accel":
                        self.accel_buf.append((ts_s, data))
                    elif kind == "gyro":
                        self.gyro_buf.append((ts_s, data))
                        while self.gyro_buf and len(self.accel_buf) >= 2:
                            g_ts, g_val = self.gyro_buf[0]
                            if g_ts < self.accel_buf[0][0]:
                                self.gyro_buf.popleft(); continue
                            if g_ts > self.accel_buf[-1][0]:
                                break
                            while len(self.accel_buf) >= 2 and self.accel_buf[1][0] < g_ts:
                                self.accel_buf.popleft()
                            t0, a0 = self.accel_buf[0]; t1, a1 = self.accel_buf[1]
                            alpha = (g_ts - t0) / (t1 - t0) if t1 > t0 else 0.0
                            self.imu_synced.append((g_ts, g_val, a0 + alpha * (a1 - a0)))
                            self.gyro_buf.popleft()
                        self.cond.notify_all()

    @staticmethod
    def _interp_imu(t_target, s0, s1):
        alpha = (t_target - s0[0]) / (s1[0] - s0[0]) if s1[0] > s0[0] else 0.0
        return (t_target, s0[1] + alpha * (s1[1] - s0[1]), s0[2] + alpha * (s1[2] - s0[2]))

    def start(self):
        self.running = True
        threading.Thread(target=self._recv_loop, daemon=True).start()
        print(f"[WSL2] 已连接 Windows D435i 数据流 ({WIN_IP}:{self.port})")

    def get_frame_with_imu(self):
        with self.cond:
            while self.running and not self.img_queue:
                self.cond.wait(timeout=0.1)
            if not self.running:
                return None, []
            ts_curr, img_left = self.img_queue.popleft()
            if self.last_img_ts is not None and ts_curr <= self.last_img_ts:
                return None, []
            deadline = time.time() + 0.05
            while time.time() < deadline:
                if self.imu_synced and self.imu_synced[-1][0] >= ts_curr:
                    break
                self.cond.wait(timeout=0.002)
            if self.last_img_ts is None:
                while len(self.imu_synced) >= 2 and self.imu_synced[1][0] <= ts_curr:
                    self.imu_synced.pop(0)
                if len(self.imu_synced) >= 2 and self.imu_synced[0][0] <= ts_curr <= self.imu_synced[1][0]:
                    self.last_imu_emit = self._interp_imu(ts_curr, self.imu_synced[0], self.imu_synced[1])
                elif self.imu_synced:
                    self.last_imu_emit = (ts_curr, self.imu_synced[0][1], self.imu_synced[0][2])
                self.last_img_ts = ts_curr
                return {"ts": ts_curr, "left": img_left}, []
            imu_seg = [self.last_imu_emit] if self.last_imu_emit else []
            while self.imu_synced and self.imu_synced[0][0] <= ts_curr:
                s = self.imu_synced.pop(0)
                if s[0] > self.last_img_ts:
                    imu_seg.append(s)
            if imu_seg and self.imu_synced:
                end_imu = self._interp_imu(ts_curr, imu_seg[-1], self.imu_synced[0])
                imu_seg.append(end_imu); self.last_imu_emit = end_imu
            elif imu_seg:
                end_imu = (ts_curr, imu_seg[-1][1], imu_seg[-1][2])
                imu_seg.append(end_imu); self.last_imu_emit = end_imu
            self.last_img_ts = ts_curr
            return {"ts": ts_curr, "left": img_left}, imu_seg

    def stop(self):
        self.running = False
