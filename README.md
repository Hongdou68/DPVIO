# DPVIO — Deep Patch Visual-Inertial Odometry

DPVIO is a visual-inertial odometry system built on top of [DPVO](https://github.com/princeton-vl/DPVO) (Deep Patch Visual Odometry, Teed et al., NeurIPS 2023) and [DPV-SLAM](https://github.com/princeton-vl/DPV-SLAM) (Lipson et al., ECCV 2024). It extends the monocular deep VO backbone with **on-manifold IMU preintegration** and **VI initialization** via a [GTSAM](https://gtsam.org/) backend, enabling metric-scale trajectory estimation on datasets such as EuRoC MAV and the Intel RealSense D435i.

This repository is a research fork maintained by the DPVIO community. It is **not** the original Princeton-VL release — the VI stack (preintegration, alignment, joint visual-inertial optimization) is added on top of DPVO.

## Features

- **Deep learned patch-based VO** (DPVO backbone): learned feature matching + GPU bundle adjustment.
- **IMU preintegration**: `PreintegratedCombinedMeasurements` from GTSAM, with bias propagation.
- **VI initialization**: linear alignment of visual-only trajectory with IMU preintegration to recover scale, gravity direction, and initial gyro bias (`init_VI` / `VisualIMUAlignment`).
- **Joint VI optimization**: `CombinedImuFactor` + custom `HessianFactor` (visual BA linearization) inside a `LevenbergMarquardt` graph, with sliding-window marginalization via a custom `marginalizeOut`.
- **Live D435i support**: `demo-d435i.py` + `get_d435i_data.py` stream stereo infrared + IMU from a RealSense camera (typically bridged over ZMQ on WSL2).
- **Real-time visualization**: OpenCV window with 2D top-down trajectory + live XYZ readout, optional trajectory plots saved to PDF.

---

## 1. Hardware / OS Support

Tested on:

- Ubuntu 20.04 / 22.04 (native)
- WSL2 on Windows 11 (D435i bridged via `usbipd-win` — see note below)
- CUDA 11.8 / 12.1, cuDNN 8.x
- Python 3.10, PyTorch 2.3.1

> **WSL2 + D435i note**: the IMU (HID interrupt endpoint) is **not** reliably forwarded by `usbipd-win` in early 2.x releases. The recommended setup is to run the RealSense capture on Windows (using `pyrealsense2`) and stream frames + IMU over ZMQ to the DPVIO process running inside WSL2. See `get_d435i_data.py` for the receiver side; the Windows-side sender is out-of-tree but is a 30-line `pyrealsense2` PUB script.

---

## 2. Prerequisites

### 2.1 System packages (Ubuntu)

```bash
sudo apt-get update
sudo apt-get install -y \
    build-essential cmake git wget unzip \
    libgtk-3-dev libglew-dev libssl-dev \
    libopencv-dev \
    python3-dev python3-pip \
    nvidia-cuda-toolkit   # or use the official CUDA installer
```

Make sure `nvcc --version` matches your PyTorch CUDA version (e.g. CUDA 12.1 for `pytorch-cuda=12.1`).

### 2.2 Eigen 3.4

```bash
wget https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
unzip eigen-3.4.0.zip -d thirdparty
```

DPVO's CUDA extensions (`cuda_ba`, `lietorch_backends`) include Eigen from `thirdparty/eigen-3.4.0`.

---

## 3. Build GTSAM (with Python bindings)

DPVIO **requires GTSAM ≥ 4.2** because it uses `CombinedImuFactor`, `PreintegratedCombinedMeasurements`, `LevenbergMarquardt`, and a custom `marginalizeOut` extension.

### 3.1 Install GTSAM C++ (with Python wrapper)

```bash
# pick a version — 4.2 series is known to work with this fork
git clone --branch 4.2 https://github.com/borglab/gtsam.git
cd gtsam

mkdir -p build && cd build

# Configure: build Python wrapper, shared libs, no examples/tests to save time
cmake .. \
    -DGTSAM_BUILD_PYTHON=ON \
    -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
    -DGTSAM_BUILD_TESTS=OFF \
    -DGTSAM_WITH_TBB=OFF \
    -DGTSAM_USE_SYSTEM_EIGEN=OFF \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/usr/local

make -j$(nproc)
sudo make install
sudo ldconfig
```

> **Notes**
> - `GTSAM_USE_SYSTEM_EIGEN=OFF` is recommended so GTSAM uses its bundled Eigen 3.4 — this matches the Eigen version DPVO's CUDA extensions expect.
> - If you hit Python binding errors, make sure the active `conda` env's Python is the one `cmake` picks up. You may need `-DPYTHON_EXECUTABLE=$(which python)`.

### 3.2 Install the Python package

After `make install`:

```bash
# the Python wheel is generated under gtsam/build/python; install it
cd python
pip install .
```

Verify:

```bash
python -c "import gtsam; print(gtsam.__version__)"
# expected: 4.2.x
```

### 3.3 Custom `marginalizeOut` extension (REQUIRED for DPVIO)

DPVIO uses a **patched** `gtsam.marginalizeOut` that operates on a subset of variables (sliding-window marginalization). This patch is **not** in upstream GTSAM 4.2.

> The patched source lives at `thirdparty/gtsam_patch/CustomMarginalization.cpp` (or equivalent in your local tree). Apply it to `gtsam/gtsam/nonlinear/CustomMarginalization.cpp` **before** running `cmake` + `make`.

Concretely:

```bash
# from your gtsam source checkout:
cp /path/to/DPVIO/thirdparty/gtsam_patch/CustomMarginalization.cpp \
   /path/to/gtsam/gtsam/nonlinear/CustomMarginalization.cpp

# then rebuild
cd build
make -j$(nproc)
sudo make install
```

Verify the patched function is exposed:

```python
import gtsam
print(hasattr(gtsam, "marginalizeOut"))  # must be True
```

---

## 4. Build DPVIO

### 4.1 Create the conda environment

```bash
conda env create -f environment.yml
conda activate dpvo
```

`environment.yml` pins:

- Python 3.10
- PyTorch 2.3.1 + CUDA 12.1
- `pytorch-scatter`, `torchvision`
- `evo`, `opencv-python`, `yacs`, `pypose`, `kornia`, `numba`, `einops`

### 4.2 Install the DPVO CUDA extensions

```bash
# from the repo root, with conda env active
pip install .
```

This builds three CUDA extensions defined in `setup.py`:

| Extension | Sources | Purpose |
|---|---|---|
| `cuda_corr` | `dpvo/altcorr/correlation.cpp` + `correlation_kernel.cu` | learned patch correlation |
| `cuda_ba` | `dpvo/fastba/ba.cpp` + `ba_cuda.cu` + `block_e.cu` | GPU bundle adjustment |
| `lietorch_backends` | `dpvo/lietorch/src/lietorch.cpp` + `lietorch_gpu.cu` + `lietorch_cpu.cpp` | SE(3)/SO(3) Lie group ops |

If the build fails with "nvcc not found", make sure `CUDA_HOME` is set:

```bash
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=$CUDA_HOME/bin:$PATH
```

### 4.3 (Optional) Pangolin viewer

For the real-time 3D reconstruction window (separate from the OpenCV trajectory plot):

```bash
./Pangolin/scripts/install_prerequisites.sh recommended
mkdir Pangolin/build && cd Pangolin/build
cmake ..
make -j8
sudo make install
cd ../..

pip install ./DPViewer
```

### 4.4 Download pretrained model + sample data

```bash
./download_models_and_data.sh
# produces: dpvo.pth, datasets/TartanAir.pickle, movies/...
```

The pretrained `dpvo.pth` weights are the **original Princeton-VL** VO checkpoint; the VI layers (preintegration, alignment) are learned-free (analytic GTSAM factors).

---

## 5. Running DPVIO

### 5.1 EuRoC MAV (offline, recommended first test)

Download a sequence in ASL format, e.g. `V1_01_easy`:

```bash
# expected layout:
# datasets/V1_01_easy/mav0/
#   cam0/data.csv + data/
#   imu0/data.csv
#   state_groundtruth_estimate0/data.csv
```

Run:

```bash
python demo.py \
    --imagedir=datasets/V1_01_easy/mav0/ \
    --calib=calib/euroc.txt \
    --config=config/EUROC.yaml \
    --stride=2 \
    --viz_traj \
    --save_trajectory \
    --plot
```

Key flags:

| Flag | Effect |
|---|---|
| `--config=config/EUROC.yaml` | loads IMU noise sigmas + `Ti1c` extrinsic (body→cam0) |
| `--stride=2` | process every other image (EuRoC is 20 Hz → 10 Hz effective) |
| `--viz_traj` | OpenCV window: 2D trajectory + live XYZ readout |
| `--save_trajectory` | writes `saved_trajectories/result.txt` in TUM format |
| `--plot` | saves `trajectory_plots/<name>.pdf` |

### 5.2 Evaluate ATE against EuRoC ground truth

```bash
evo_ape euroc \
    datasets/V1_01_easy/mav0/state_groundtruth_estimate0/data.csv \
    saved_trajectories/result.txt \
    -a -v --plot_mode xyz
```

`-a` enables Umeyama alignment (rotation + translation + scale). On a healthy VI init, scale should land within 5% of 1.0.

### 5.3 RealSense D435i (live)

Two processes are involved:

1. **Windows side (sender)**: run a `pyrealsense2` PUB script that captures `infrared 1`, `infrared 2`, `gyro`, `accel` and publishes them as ZMQ messages (pickle-serialized tuples `(kind, ts_s, data)`).
2. **WSL2 side (receiver)**: `demo-d435i.py` uses `D435iLiveStream` (defined in `get_d435i_data.py`) to subscribe, sync IMU to image timestamps, and feed `DPVO`.

Run the receiver:

```bash
python demo-d435i.py \
    --calib=calib/D435i.txt \
    --config=config/D435I.yaml \
    --viz_traj
```

Config notes:

- `config/D435I.yaml` sets `Ti1c` to the D435i body→cam0 extrinsic (≈ identity with a small offset) and **`ENALBE_INV: True`** because most D435i calibration files ship `T_cam_imu`.
- `calib/D435i.txt` is `fx fy cx cy [distortion]`.

### 5.4 Other datasets (inherited from DPVO)

```bash
# TartanAir
python demo.py --imagedir=<path to image_left> --calib=calib/tartan.txt --stride=1 --plot --viz

# iPhone video
python demo.py --imagedir=movies/IMG_0492.MOV --calib=calib/iphone.txt --stride=5 --plot --viz
```

---

## 6. Configuration Reference

`config/EUROC.yaml` (and `D435I.yaml`) controls both VO and VI behavior:

```yaml
# --- VO ---
PATCHES_PER_FRAME: 96        # learned patches per frame (higher = more accurate, slower)
REMOVAL_WINDOW: 22
OPTIMIZATION_WINDOW: 10
PATCH_LIFETIME: 13
KEYFRAME_THRESH: 15.0        # keyframe selection threshold
MOTION_MODEL: 'DAMPED_LINEAR'
MOTION_DAMPING: 0.5
MIXED_PRECISION: True

# --- VI ---
ENALBE_IMU: True             # master switch for IMU preintegration
Ti1c: [...]                  # 4x4 body→cam0 extrinsic (row-major)
ENALBE_INV: False            # set True if your calibration is T_cam_imu
accel_noise_sigma: 2.0000e-3
gyro_noise_sigma: 1.6968e-4
accel_bias_sigma: 3.0000e-3
gyro_bias_sigma: 1.9393e-5
```

The noise sigmas above are the **EuRoC ADIS16448** values. For D435i (BMI055), use the manufacturer's datasheet values (typically `gyro_noise ≈ 1.7e-2`, `accel_noise ≈ 9.8e-2` — order-of-magnitude larger).

---

## 7. Repository Layout

```
DPVIO/
├── demo.py                 # offline demo (EuRoC / TartanAir / iPhone)
├── demo-d435i.py           # live D435i demo (ZMQ receiver)
├── get_d435i_data.py      # D435iLiveStream: ZMQ SUB + IMU/image sync
├── evaluate_euroc.py       # EuRoC ATE evaluation loop
├── environment.yml        # conda env spec
├── setup.py                # CUDA extension build (cuda_corr, cuda_ba, lietorch)
├── calib/                  # camera intrinsics for various datasets
├── config/                 # EUROC.yaml, D435I.yaml, default.yaml
├── datasets/               # ground-truth trajectories (EuRoC)
├── dpvo/
│   ├── dpvo.py             # main VIO class (init_VI, VisualIMUAlignment, __run_DBA)
│   ├── multi_sensor.py     # MultiSensorState: IMU preintegration bookkeeping
│   ├── stream.py            # image / IMU dataset readers
│   ├── fastba/             # GPU BA (CUDA) + BAFactor
│   ├── lietorch/           # SE(3)/SO(3) Lie group ops
│   ├── altcorr/            # learned patch correlation
│   ├── geoFunc/            # gravity alignment, rotation helpers
│   └── loop_closure/       # DPV-SLAM loop closure (optional)
├── DPViewer/               # Pangolin-based 3D viewer (optional)
└── DPRetrieval/            # DBoW2 image retrieval (optional)
```

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `import gtsam` fails | GTSAM not installed or Python wrapper missing | redo step 3.2 |
| `AttributeError: module 'gtsam' has no attribute 'marginalizeOut'` | custom patch not applied | apply `CustomMarginalization.cpp` patch, rebuild GTSAM |
| `nvcc not found` during `pip install .` | CUDA_HOME unset | `export CUDA_HOME=/usr/local/cuda-12.1` |
| Scale collapses to ~0.05 after VI init | IMU noise sigmas wrong, or `Ti1c` flipped | check `ENALBE_INV`, swap extrinsic direction |
| D435i IMU never arrives in WSL2 | usbipd interrupt endpoint dropped | run capture on Windows, stream via ZMQ |
| Trajectory drifts immediately after init | `ba` / `bg` exploded | print `state.bg` / `state.ba` after first VI optimization; check gravity alignment |
| OpenCV window freezes | `cv2.waitKey(1)` not called | make sure `--viz_traj` is set |

---

## 9. Citations

If you use this code, please cite the original DPVO / DPV-SLAM papers:

```bibtex
@article{teed2023deep,
  title={Deep Patch Visual Odometry},
  author={Teed, Zachary and Lipson, Lahav and Deng, Jia},
  journal={Advances in Neural Information Processing Systems},
  year={2023}
}

@inproceedings{lipson2024deep,
  author={Lipson, Lahav and Teed, Zachary and Deng, Jia},
  title={{Deep Patch Visual SLAM}},
  booktitle={European Conference on Computer Vision},
  year={2024}
}
```

The VI extension (preintegration, alignment, joint optimization on top of DPVO) is an independent research contribution — cite this repository if you build on it.

## 10. Acknowledgements

- DPVO / DPV-SLAM: Princeton Vision & Learning Lab (Zachary Teed, Lahav Lipson, Jia Deng)
- GTSAM: Borg Lab (Frank Dellaert et al.)
- EuRoC MAV dataset: ASL ETH Zürich
- Intel RealSense D435i: Intel
