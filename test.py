import time
import pyrealsense2 as rs

ctx = rs.context()
dev = ctx.query_devices()[0]

# 1. 测试 IMU 回调
motion = next(s for s in dev.sensors if s.is_motion_sensor())
g_prof = next(p.as_motion_stream_profile() for p in motion.get_stream_profiles() if p.stream_type() == rs.stream.gyro and p.fps() == 200)
a_prof = next(p.as_motion_stream_profile() for p in motion.get_stream_profiles() if p.stream_type() == rs.stream.accel and p.fps() == 200)
motion.open([g_prof, a_prof])
motion.start(lambda f: print(f"[IMU OK] {f.get_profile().stream_type()} ts={f.get_timestamp():.1f}"))

# 2. 测试左目红外流回调（注意：先测试不关闭 global_time 和 emitter，排除选项干扰）
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
pipe.start(cfg, lambda f: print(f"[CAM OK] type={type(f)} is_fs={f.is_frameset()} is_vf={f.is_video_frame()} ts={f.get_timestamp():.1f}"))

print("等待 3 秒观察输出...")
time.sleep(3)

motion.stop()
motion.close()
pipe.stop()
