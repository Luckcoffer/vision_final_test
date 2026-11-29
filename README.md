# RM 装甲板视觉识别与跟踪系统

基于 **ROS Noetic + OpenCV 4.2 + OpenVINO 2023.3** 的装甲板检测、姿态解算与卡尔曼跟踪流水线，面向 RoboMaster 目标识别任务。

支持**传统 HSV 灯条配对**与**神经网络关键点回归**两种检测模式，通过一条 launch 参数即可切换。

---

## 目录

- [功能特性](#功能特性)
- [系统架构](#系统架构)
- [目录结构](#目录结构)
- [环境依赖](#环境依赖)
- [编译](#编译)
- [运行](#运行)
- [话题接口](#话题接口)
- [参数配置](#参数配置)
- [算法流程](#算法流程)
- [模型协议](#模型协议)
- [性能](#性能)
- [已知限制](#已知限制)

---

## 功能特性

| 模块 | 能力 |
|---|---|
| **检测（传统）** | HSV 双阈值分割 → 轮廓粗筛（面积 / 长宽比 / 填充率 / 倾角）→ 灯条两两配对 → 凸包 + 四边形拟合 → 角点排序 |
| **检测（神经网络）** | YOLOv8 关键点模型，单次前向直接回归装甲板四角点与颜色 / 编号分类 |
| **后处理** | 置信度门槛 + 四点外接框 NMS 去重 |
| **位姿解算** | `solvePnPGeneric` + `SOLVEPNP_IPPE`，大 / 小装甲板使用各自物理尺寸；多解重投影误差筛选 + 帧间连续性选择，抑制平面目标双解翻转 |
| **跟踪** | 6 维卡尔曼（位置 + 速度），最近邻数据关联，新息马氏距离检验，速度限幅，失配自动重初始化 |
| **可视化** | `/ft/debug/image` 叠加检测框与坐标轴，`/ft/debug/marker` 球体显示预测点，`/tf` 广播最优装甲板位姿 |
| **可调参数** | 检测阈值走 dynamic_reconfigure 在线调节；跟踪与推理参数走 YAML |

---

## 系统架构

```mermaid
flowchart LR
    BAG["rosbag play<br/>(可选, --clock)"]
    DET["ft_detector<br/>检测 + PnP"]
    TRK["ft_tracker<br/>卡尔曼跟踪"]
    RIV["rqt_image_view"]
    RV["rviz"]

    BAG -->|"/hk_camera/image_raw/compressed"| DET
    BAG -->|"/hk_camera/camera_info"| DET
    DET -->|"/ft/detections"| TRK
    DET -->|"/ft/debug/image"| RIV
    TRK -->|"/ft/debug/marker"| RV
    TRK -->|"/ft/track"| OUT["下游 / 决策"]
```

**数据流**：图像 → 检测（像素坐标）→ PnP（相机系位姿）→ 数据关联 → 卡尔曼 → 预测点

---

## 目录结构

```
vision_final_test/
├── src/
│   ├── ft_detection/            # 消息包
│   │   └── msg/
│   │       ├── Detection.msg         # 单个装甲板检测结果
│   │       └── DetectionFrame.msg    # 一帧的全部检测
│   ├── ft_detector/             # 检测节点
│   │   ├── cfg/detector.cfg          # dynamic_reconfigure 参数
│   │   ├── config/detector.yaml      # HSV / 配对 / 模型参数
│   │   ├── include/ft_detector/
│   │   │   └── nn_detector.h         # 神经网络检测器接口
│   │   ├── launch/
│   │   │   ├── detector.launch       # 仅检测
│   │   │   └── full_system.launch    # 检测 + 跟踪（推荐）
│   │   ├── model/armor.onnx          # 关键点模型
│   │   └── src/
│   │       ├── detector_node.cpp     # 主节点（传统 + NN 双分支）
│   │       └── Nndetector.cpp        # OpenVINO 推理与解码
│   └── ft_tracker/              # 跟踪节点
│       ├── config/tracker.yaml       # 卡尔曼参数
│       ├── launch/tracker.launch
│       ├── msg/Track.msg             # 跟踪输出
│       └── src/tracker_node.cpp
├── docs/
│   ├── PERFORMANCE.md           # 性能测试与优化报告
│   └── AI_USAGE.md              # AI 工具使用说明
├── nn_model/                    # 模型素材与协议说明
│   └── README.md
└── tf/                          # 测试 bag（不入库）
```

---

## 环境依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| Ubuntu | 20.04 | |
| ROS | Noetic | `roscpp`, `cv_bridge`, `image_transport`, `tf2`, `dynamic_reconfigure` |
| OpenCV | 4.2 | 系统自带 |
| OpenVINO Runtime | 2023.3.0 | CPU 插件 + ONNX frontend |
| GCC | 9.4 | 需 **C++17**（OpenVINO 头文件要求）|

### 安装 OpenVINO

```bash
curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor -o /usr/share/keyrings/intel-sw-products.gpg

echo "deb [signed-by=/usr/share/keyrings/intel-sw-products.gpg] \
https://apt.repos.intel.com/openvino/2023 ubuntu20 main" \
  > /etc/apt/sources.list.d/intel-openvino-2023.list

apt-get update
apt-get install -y --no-install-recommends \
  openvino-libraries-2023.3.0 \
  openvino-libraries-dev-2023.3.0 \
  libopenvino-intel-cpu-plugin-2023.3.0 \
  libopenvino-ir-frontend-2023.3.0 \
  libopenvino-onnx-frontend-2023.3.0 \
  libopenvino-auto-plugin-2023.3.0
```

验证：

```bash
g++ -std=c++17 -x c++ - -o /tmp/ov_test -lopenvino <<'EOF'
#include <openvino/openvino.hpp>
int main(){ ov::Core c; for (auto& d : c.get_available_devices()) printf("%s ", d.c_str()); }
EOF
/tmp/ov_test
```

---

## 编译

```bash
cd ~/download/ros_project/vision_final_test
source /opt/ros/noetic/setup.bash

# 一次性配置（生成 compile_commands.json 供 VS Code IntelliSense 使用）
catkin config --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

catkin build
source devel/setup.bash
```

> **注意**：`ft_detector` 使用 `-std=c++17`，`ft_tracker` 使用默认标准，两者互不影响。

---

## 运行

### 一条命令启动完整流程（推荐）

```bash
source devel/setup.bash
roslaunch ft_detector full_system.launch
```

### 常用组合

```bash
# 传统 HSV 模式
roslaunch ft_detector full_system.launch nn_mode:=false

# 神经网络模式 + 自带 bag（自动加载 /clock）
roslaunch ft_detector full_system.launch \
    bag:=$(pwd)/tf/blue_1.bag \
    bag_rate:=0.5

# 只跑检测，不跟踪
roslaunch ft_detector detector.launch

# 只跑跟踪（需要外部提供 /ft/detections）
roslaunch ft_tracker tracker.launch
```

### 可视化

```bash
rqt_image_view /ft/debug/image     # 检测框 + 坐标轴
rosrun rviz rviz                   # Marker 球体（需先把 Fixed Frame 设为图像 frame_id）
rosrun rqt_reconfigure rqt_reconfigure   # 在线调 HSV / 配对参数
rqt_graph                          # 查看节点连接
```

### 查看数据

```bash
rostopic echo /ft/detections       # 检测结果（含位姿、角点、置信度）
rostopic echo /ft/track            # 跟踪结果（滤波位置、速度、是否锁定）
rostopic hz /ft/detections         # 帧率
```

---

## 话题接口

### 输入

| 话题 | 类型 | 说明 |
|---|---|---|
| `/hk_camera/image_raw/compressed` | `sensor_msgs/Image` | 相机图像，话题名与传输方式可配 |
| `/hk_camera/camera_info` | `sensor_msgs/CameraInfo` | 相机内参与畸变系数 |

### 输出

| 话题 | 类型 | 说明 |
|---|---|---|
| `/ft/detections` | `ft_detection/DetectionFrame` | 每帧全部检测结果 |
| `/ft/track` | `ft_tracker/Track` | 跟踪目标的滤波状态 |
| `/ft/debug/image` | `sensor_msgs/Image` | 带标注的调试图像 |
| `/ft/debug/mask` | `sensor_msgs/Image` | HSV 掩膜（仅传统模式有效）|
| `/ft/debug/marker` | `visualization_msgs/Marker` | 预测点球体 |
| `/tf` | `tf2_msgs/TFMessage` | 最优装甲板位姿（`armor_0`）|

### 消息定义

**`ft_detection/Detection.msg`**

```
uint32 id                    # 帧内编号
bool   is_red                # 红/蓝
bool   is_large_armor        # 大/小装甲板
float32 mean_err             # PnP 平均重投影误差（像素）
geometry_msgs/Pose pose      # 相机系位姿
geometry_msgs/Point32[4] corners   # 图像角点 TL,TR,BR,BL
float32 confidence           # 1/(1+mean_err)
```

**`ft_detection/DetectionFrame.msg`**

```
std_msgs/Header header
ft_detection/Detection[] detections
```

**`ft_tracker/Track.msg`**

```
std_msgs/Header header
uint32 id                    # 跟踪编号
bool   tracking              # 本帧是否成功关联
geometry_msgs/Point   position   # 卡尔曼滤波后位置
geometry_msgs/Vector3 velocity   # 速度
```

> 所有输出消息的时间戳均沿用**输入图像时间戳**，未使用 `ros::Time::now()`，可直接按 stamp 对齐。

---

## 参数配置

### `detector.yaml`

```yaml
# 输入
image_topic: /hk_camera/image_raw
camera_info_topic: /hk_camera/camera_info
transport: compressed
queue_size: 2
debug_topic: /ft/debug/image

# 装甲板物理尺寸（米）
w_big: 0.230
l_big: 0.127
w_small: 0.135
l_small: 0.127

# 神经网络
nn_mode: true
color_thr: 0.3          # 颜色分支置信度下限
num_thr: 0.3            # 编号分支置信度下限
score_thr: 0.06         # 总分（color × number）下限
nms_iou: 0.6            # 去重 IoU 阈值
large_aspect_thr: 3.0   # 大/小装甲板宽高比分界（当前值 3.0 会全部判为小装甲板，见下方说明）
ov_threads: 4           # OpenVINO 推理线程数（0 = AUTO）

# TF 目标锁定
tf_assoc_gate_m: 0.8

# HSV 阈值（H: 0~179, S/V: 0~255）
red_s_lo: 100
red_s_hi: 255
red_v_lo: 200
red_v_hi: 255
red1_h_lo: 0
red1_h_hi: 34
red2_h_lo: 170
red2_h_hi: 179
blue_h_lo: 78
blue_s_lo: 120
blue_v_lo: 80
blue_h_hi: 140
blue_s_hi: 255
blue_v_hi: 255

# 灯条粗筛（0 = 关闭该项）
bar_min_area: 10.0
bar_max_tilt: 40.0
bar_min_long_side: 0.0
bar_min_ratio: 0.0
bar_max_ratio: 0.0
bar_min_fill: 0.0
```

### `tracker.yaml`

```yaml
T: 0.1                  # 预测前视时间（秒）
R: 0.03                 # 观测噪声标准差（米）
Q: 3.0                  # 加速度过程噪声 PSD（m²/s³）

assoc_gate_m: 0.5       # 关联门限（米）

v_init_var: 10.0        # 速度初始方差
innovation_gate: 100    # 新息马氏距离²阈值（0 = 关闭）
vmax: 6.0               # 速度上限（m/s，0 = 关闭）
lost_reset_frames: 2    # 连续失配多少帧后重新初始化
```

### 调参速查

| 现象 | 调整 |
|---|---|
| 小球抖动 | `R` ↑ 或 `Q` ↓ |
| 小球滞后于目标 | `T` ↑ 或 `Q` ↑ |
| 目标机动后小球飞出 | `innovation_gate` ↓、`lost_reset_frames` ↓、`Q` ↑ |
| 横移时频繁丢失锁定 | `assoc_gate_m` ↑ |
| 跟踪跳变到旁边的板 | `assoc_gate_m` ↓，或给关联加颜色约束 |

---

## 算法流程

### 检测（神经网络）

```
BGR 图像
  → letterbox（等比缩放 640×480，居中补边 124）
  → BGR→RGB，/255，HWC→CHW
  → OpenVINO 推理（[1,3,480,640] → [1,21,6300]）
  → 逐候选解码：
      颜色 argmax（0~3）
      编号 argmax（4~12）
      四角点（13~20）逆映射回原图
  → 置信度筛选 → 四点外接框 NMS
```

### 检测（传统）

```
BGR → HSV → 红/蓝双阈值掩膜
  → findContours → minAreaRect
  → 灯条粗筛（面积 / 长宽比 / 填充率 / 倾角）
  → 两两配对（高度差 / 角度差 / 中心高差 / 间距比）
  → 凸包 → approxPolyDP → 四边形
  → 角点排序 TL,TR,BR,BL
```

### 位姿解算

```
solvePnPGeneric(IPPE) → 最多 2 个解
  → 剔除 tvec.z ≤ 0
  → 计算各解平均重投影误差
  → 保留 min_error + 0.5px 以内的候选
  → 有历史位姿：选旋转/平移变化最小的（连续性）
     无历史位姿：选重投影误差最小的
```

平面目标的 IPPE 天然存在双解歧义，单帧独立求解会来回翻转（表现为 z 轴跳动），连续性选择是必需的。

### 跟踪

```
predict(F(dt)) → statePre
  → 最近邻关联（门限 assoc_gate_m）
  → 新息检验（马氏距离² > innovation_gate → 丢弃该观测）
  → correct() → statePost
  → 速度限幅（vmax）
  → 输出 position / velocity，以及超前 T 秒的预测点给 marker
```

---

## 模型协议

详见 [`nn_model/README.md`](nn_model/README.md)。

| 项目 | 内容 |
|---|---|
| 输入 | `images`，`float32`，`NCHW [1, 3, 480, 640]` |
| 输出 | `output0`，`float32`，`[1, 21, 6300]`（最后一维为候选）|
| 预处理 | BGR 等比缩放至 640×480，居中补边 124，转 RGB，`/255` |
| 输出 0–3 | 颜色分数：0=蓝、1=红、2=熄灭、3=其他（可忽略）|
| 输出 4–12 | 编号分数：哨兵、1、2、3、4、5、前哨站、基地、基地 |
| 输出 13–20 | 四角点 `(x,y)`，单位是 640×480 画布像素，顺序为 **左上、左下、右下、右上** |
| 分数 | 已含 sigmoid，直接用于阈值 |

输出角点需按 letterbox 参数逆映射回原图，再重排为 `TL,TR,BR,BL` 供 PnP 使用。

---

## 性能

在 16 核 CPU、OpenVINO 2023.3 上的实测数据（详见 [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md)）：

| 指标 | 单线程推理 | 4 线程推理 |
|---|---|---|
| detector 单帧 mean | 159.8 ms | **73.0 ms** |
| detector P95 | 175.7 ms | 92.5 ms |
| tracker 单帧 mean | 0.25 ms | 0.23 ms |
| 端到端延迟 | 173 ms | **87 ms** |

**瓶颈**：推理占单帧耗时的 88%（141 ms / 160 ms）。关键的 `inference_num_threads` 参数见 `ov_threads`。

---

## 已知限制

1. **单目标跟踪**。卡尔曼只维护一条轨迹，画面中多块装甲板时只锁定关联成功的那一块。
2. **匀速模型**。目标急转向时预测会滞后，极端情况下需要等待 `lost_reset_frames` 后重新初始化。
3. **关联无类别约束**。红蓝两块板空间上靠近时可能选错（可通过 `is_red` 一致性检查改进）。
4. **字母板尺寸依赖 `ar` 阈值**。传统模式用 `ar > 0.3` 区分大小板，该阈值随距离变化，可靠性有限。
5. **`/ft/armor_markers` 未实际发布**，`marker_pub_` 只 advertise。
6. **`nn_model/` 与 `ft_detection/` 未纳入版本控制**（见 `.gitignore`），提交时需确认。

---

## 参考

- [OpenVINO 2023.3 文档](https://docs.openvino.ai/2023.3/)
- [OpenCV solvePnP / IPPE](https://docs.opencv.org/4.2.0/d9/d0c/group__calib3d.html)
- [RoboMaster 装甲板尺寸规范](https://www.robomaster.com/)
