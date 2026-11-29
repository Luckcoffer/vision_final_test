# RM 装甲板视觉识别与跟踪系统

基于 **ROS Noetic + OpenCV 4.2 + OpenVINO 2023.3** 的装甲板检测、位姿解算与卡尔曼跟踪流水线，对应视觉组最终考核的基础部分（70 分）。

支持**传统 HSV 灯条配对**与**神经网络四角点回归**两种检测模式，通过一条 launch 参数切换；两种模式共用 PnP、消息发布与跟踪链路。

> 提交 tag：`vision-final-test-submit`  
> AI 使用记录：[`ai_usage.md`](ai_usage.md)

---

## 目录

- [功能特性](#功能特性)
- [系统架构](#系统架构)
- [目录结构](#目录结构)
- [环境依赖](#环境依赖)
- [编译](#编译)
- [运行](#运行)
- [话题接口](#话题接口)
- [消息定义](#消息定义)
- [坐标系与 TF 约定](#坐标系与-tf-约定)
- [PnP 四点定义](#pnp-四点定义)
- [参数配置](#参数配置)
- [算法流程](#算法流程)
- [滤波模型与参数整定](#滤波模型与参数整定)
- [模型协议](#模型协议)
- [素材 Bag 兼容性](#素材-bag-兼容性)
- [性能](#性能)
- [验收对照](#验收对照)
- [已知限制](#已知限制)
- [提交信息](#提交信息)
- [参考](#参考)

---

## 功能特性

| 模块 | 能力 |
|---|---|
| **检测（传统）** | HSV 双阈值分割 → 轮廓粗筛（面积 / 长宽比 / 填充率 / 倾角）→ 灯条两两配对（高度差 / 角度差 / 中心高差 / 间距比）→ 凸包 + 四边形拟合 → 角点排序 |
| **检测（神经网络）** | YOLOv8 关键点模型，单次前向直接回归装甲板四角点与颜色 / 编号分类；OpenVINO CPU 推理 |
| **后处理** | 置信度门槛 + 四点外接框 NMS 去重；角点逆映射回原图并重排为 TL,TR,BR,BL |
| **位姿解算** | `solvePnPGeneric` + `SOLVEPNP_IPPE`，大 / 小装甲板使用各自物理尺寸；多解重投影误差筛选 + 帧间连续性选择，抑制平面目标双解翻转 |
| **跟踪** | 6 维卡尔曼（位置 + 速度），最近邻数据关联，新息马氏距离检验，速度限幅，失配超时重初始化 |
| **可视化** | `/ft/debug/image` 叠加检测框、角点、ID 与坐标轴；`/ft/debug/marker` 球体显示预测点；`/tf` 广播每块装甲板位姿 |
| **参数化** | 检测阈值走 YAML + dynamic_reconfigure 在线调节；跟踪与推理参数走 YAML |

---

## 系统架构

```mermaid
flowchart LR
    BAG["rosbag play<br/>(可选, --clock)"]
    DET["ft_detector<br/>图像接入 + 检测 + PnP"]
    TRK["ft_tracker<br/>卡尔曼跟踪 + 提前量"]
    RIV["rqt_image_view"]
    RV["RViz"]

    BAG -->|"/hk_camera/image_raw/compressed"| DET
    BAG -->|"/hk_camera/camera_info"| DET
    DET -->|"/ft/detection"| TRK
    DET -->|"/ft/debug/image"| RIV
    TRK -->|"/ft/track"| OUT["下游 / 决策"]
    TRK -->|"/ft/debug/marker"| RV
    DET -->|"/tf: camera_optical_frame → armor_<id>"| RV
```

**数据流**：图像 → 检测（像素坐标）→ PnP（相机系位姿）→ 数据关联 → 卡尔曼 → 预测点。

---

## 目录结构

```text
vision_final_test/
├── README.md
├── ai_usage.md                     # AI 使用记录（提交要求）
├── src/
│   ├── ft_detection/               # 共享消息包
│   │   ├── msg/
│   │   │   ├── Detection.msg
│   │   │   └── DetectionFrame.msg
│   │   ├── CMakeLists.txt
│   │   └── package.xml
│   ├── ft_detector/                # 检测节点
│   │   ├── cfg/detector.cfg        # dynamic_reconfigure
│   │   ├── config/detector.yaml    # HSV / 配对 / 模型参数
│   │   ├── include/ft_detector/
│   │   │   └── nn_detector.h       # 神经网络检测器
│   │   ├── launch/
│   │   │   ├── detector.launch     # 仅检测
│   │   │   └── full_system.launch  # 检测 + 跟踪（推荐）
│   │   ├── model/armor.onnx        # 关键点模型
│   │   └── src/
│   │       ├── detector_node.cpp   # 主节点（传统 + NN 双分支）
│   │       └── nn_detector.cpp     # OpenVINO 推理与解码
│   └── ft_tracker/                 # 跟踪节点
│       ├── config/tracker.yaml
│       ├── launch/tracker.launch
│       ├── msg/Track.msg
│       └── src/tracker_node.cpp
├── docs/
│   └── PERFORMANCE.md              # 性能测试与优化记录
├── nn_model/
│   └── README.md                   # 模型协议说明
└── tf/                             # 测试 bag（不入库）
```

> `ft_detection/` 和 `nn_model/` 必须随仓库提交，不能只放在本地；否则干净 clone 无法编译/推理。

---

## 环境依赖

| 依赖 | 版本 | 说明 |
|---|---|---|
| Ubuntu | 20.04 | |
| ROS | Noetic | `roscpp`、`cv_bridge`、`image_transport`、`tf2`、`dynamic_reconfigure` |
| OpenCV | 4.2 | 系统自带 |
| OpenVINO Runtime | 2023.3.0 | CPU 插件 + ONNX frontend |
| GCC | 9.4 | `ft_detector` 需 **C++17**（OpenVINO 头文件要求） |
| catkin_tools | 任意 | `catkin build` 需要 |

```bash
sudo apt install -y \
  ros-noetic-cv-bridge \
  ros-noetic-image-transport \
  ros-noetic-image-transport-plugins \
  ros-noetic-tf2-ros \
  ros-noetic-dynamic-reconfigure \
  ros-noetic-rviz \
  ros-noetic-rqt-image-view \
  ros-noetic-rqt-reconfigure \
  ros-noetic-rqt-graph \
  python3-catkin-tools
```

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
cd ~/vision_final_test
source /opt/ros/noetic/setup.bash

# 生成 compile_commands.json，供 VS Code IntelliSense 使用
catkin config --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
catkin build
source devel/setup.bash
```

也可以使用 `catkin_make`：

```bash
catkin_make -DCMAKE_BUILD_TYPE=Release
source devel/setup.bash
```

> `ft_detector` 使用 `-std=c++17`，`ft_tracker` 使用默认标准，两者互不影响。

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

# 神经网络模式 + 自带 bag（launch 内自动加 --clock）
roslaunch ft_detector full_system.launch \
    bag:=$(pwd)/tf/blue_1.bag \
    bag_rate:=0.5

# 只跑检测，不跟踪
roslaunch ft_detector detector.launch

# 只跑跟踪（需要外部提供 /ft/detection）
roslaunch ft_tracker tracker.launch
```

如果不用 launch 内置的 bag 播放：

```bash
roslaunch ft_detector full_system.launch
# 另一个终端
rosbag play --clock -l /path/to/blue_1.bag
```

### 可视化

```bash
# 检测框 + 角点 + 坐标轴
rosrun rqt_image_view rqt_image_view /ft/debug/image

# RViz：Fixed Frame 设为 odom 或 camera_optical_frame
rosrun rviz rviz

# 在线调 HSV / 配对参数
rosrun rqt_reconfigure rqt_reconfigure

# 节点/话题连接图
rqt_graph
```

### 查看数据

```bash
rostopic echo /ft/detection       # 检测结果（位姿、角点、置信度）
rostopic echo /ft/track           # 跟踪结果（滤波位置、速度、tracking）
rostopic hz /ft/detection         # 检测帧率
rosrun tf tf_echo camera_optical_frame armor_0
```

---

## 话题接口

### 输入

| 话题 | 类型 | 说明 |
|---|---|---|
| `/hk_camera/image_raw/compressed` | `sensor_msgs/CompressedImage` | bag 中的实际话题；节点通过 `image_transport` 的 compressed 传输订阅基话题 `/hk_camera/image_raw`，回调收到 `sensor_msgs/Image` |
| `/hk_camera/camera_info` | `sensor_msgs/CameraInfo` | 内参 K、畸变 D、尺寸、frame_id；缓存最新一份，参数变化时才重建 |

### 输出

| 话题 | 类型 | 说明 |
|---|---|---|
| `/ft/detection` | `ft_detection/DetectionFrame` | 每帧全部检测；没有目标也发布空数组，供跟踪节点推进丢检时间 |
| `/ft/track` | `ft_tracker/Track` | 跟踪状态；`header` 使用输入图像时间戳和相机 frame |
| `/ft/debug/image` | `sensor_msgs/Image` | 标注图：灯条、四角点、ID、大小、坐标轴 |
| `/ft/debug/mask` | `sensor_msgs/Image` | HSV 掩膜，仅传统模式有效 |
| `/ft/debug/marker` | `visualization_msgs/Marker` | 预测位置球体 |
| `/tf` | `tf2_msgs/TFMessage` | **每块检测**一个 `camera_optical_frame → armor_<id>` |

> 所有输出消息的 `header.stamp` 均使用输入图像时间戳，`frame_id` 使用 `camera_info.header.frame_id`；禁止用 `ros::Time::now()` 代替。

---

## 消息定义

### `ft_detection/Detection.msg`

```text
uint32 id                         # 帧内编号，唯一，不要求跨帧
bool   is_red                     # 红/蓝
bool   is_large_armor             # 大/小装甲板
float32 mean_err                  # PnP 平均重投影误差（像素）
geometry_msgs/Pose pose           # 相机系位姿：position=tvec（米），orientation=rvec 转四元数
geometry_msgs/Point32[4] corners  # 图像角点，顺序 TL,TR,BR,BL
float32 confidence                # 1/(1+mean_err)
```

### `ft_detection/DetectionFrame.msg`

```text
std_msgs/Header header
ft_detection/Detection[] detections
```

### `ft_tracker/Track.msg`

```text
std_msgs/Header header
uint32 id                 # 轨迹编号，轨迹存活期间保持不变
bool   tracking           # 当前帧有观测命中 = true；纯预测 = false
geometry_msgs/Point   position   # 滤波后的装甲板中心（米）
geometry_msgs/Vector3 velocity   # 滤波后的速度（m/s）
```

### 约定

- `header.stamp`、`header.frame_id` 一律来自输入图像；
- `id` 只在帧内唯一；`Track.id` 在轨迹存活期间稳定；
- 发布前过滤 NaN：`tvec`、四元数任一分量非有限就跳过该检测；
- 单位统一为米，禁止混用毫米；
- 没有检测时也要发 `DetectionFrame`（`detections` 为空），否则跟踪节点无法推进丢检时间。

---

## 坐标系与 TF 约定

- **图像坐标**：原点左上，x 向右，y 向下，单位像素。
- **相机光学系**：x 右、y 下、z 前，符合 REP-103 与 OpenCV 约定。
- **装甲板系**：x 沿上边向右（TL→TR），y 沿左边向下（TL→BL），z = x × y，垂直板面指向相机后方；**右手系**。
- **TF 父系**：`camera_info.header.frame_id`（本素材为 `camera_optical_frame`，`red_4` 为 `hk_camera_ca`），子系 `armor_<id>`。
- **每块检测都发布 TF**，`child_frame_id` 使用 `armor_0`、`armor_1`…，不能包含 `/` 或以数字开头。
- `header.stamp` 使用输入图像时间戳；TF 查询也用图像 stamp，不用 `now()`。

---

## PnP 四点定义

本仓库采用 是灯条端点：

- 图像点顺序固定为 **左上 → 右上 → 右下 → 左下**；；
- 整段 bag 顶点顺序不变，不随配对结果或解算结果跳变。

```cpp
// 单位：米
const float w = is_large ? 0.235f : 0.120f;
const float h = is_large ? 0.127f : 0.125f;

std::vector<cv::Point3f> object_points = {
  {-w/2, -h/2, 0.f},   // TL
  { w/2, -h/2, 0.f},   // TR
  { w/2,  h/2, 0.f},   // BR
  {-w/2,  h/2, 0.f}    // BL
};
```

如果后续改用“灯条四端点”，必须同时替换物体点的 W/L 和本节说明，两种定义不能混用。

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

# 装甲板物理尺寸（米）；PDF 标称 235×127 / 120×125
w_big: 0.235
l_big: 0.127
w_small: 0.120
l_small: 0.125

# 神经网络
nn_mode: true
color_thr: 0.3          # 颜色分支置信度下限
num_thr: 0.3            # 编号分支置信度下限
score_thr: 0.06         # 总分（color × number）下限
nms_iou: 0.6            # 四点外接框 NMS 阈值
large_aspect_thr: 1.4   # 大/小分界：大 ~1.85，小 ~0.96
ov_threads: 4           # OpenVINO 推理线程数（0 = AUTO）

# TF 发布门限（只影响发哪块板的 TF，不影响跟踪）
tf_publish_gate_m: 0.8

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

# 灯条配对（示例值，按实测调整）
pair_max_height_diff_ratio: 0.30
pair_max_angle_diff_deg: 12.0
pair_max_center_dy_ratio: 0.30
pair_min_gap_ratio: 0.60
pair_max_gap_ratio: 2.60
```

### `tracker.yaml`

```yaml
T: 0.1                  # 预测前视时间（秒）
R: 0.03                 # 观测噪声标准差 σ（米）；代码里用 σ² 构造 measurementNoiseCov
Q: 3.0                  # 白噪声加速度过程噪声 PSD（m²/s³）；按 dt 构造 6×6 processNoiseCov

assoc_gate_m: 0.5       # 关联门限（米）
max_lost_time_s: 0.5    # 连续丢检超过该时间删除轨迹

v_init_var: 10.0        # 速度初始方差
innovation_gate: 100    # 新息马氏距离²阈值（0 = 关闭）
vmax: 6.0               # 速度上限（m/s，0 = 关闭）
```

> 这里用的是 **`cv::KalmanFilter`（Q/R）**，不是 alpha-beta。Q/R 的物理含义、取值依据和整定过程见
> [滤波模型与参数整定](#滤波模型与参数整定)。

### dynamic_reconfigure

`rqt_reconfigure` 中暴露以下参数，默认值与 `detector.yaml` 保持一致：

| 参数组 | 内容 |
|---|---|
| 红色阈值 | `red1_h_lo/hi`、`red2_h_lo/hi`、`red_s_lo/hi`、`red_v_lo/hi` |
| 蓝色阈值 | `blue_h_lo/hi`、`blue_s_lo/hi`、`blue_v_lo/hi` |
| 轮廓筛选 | `bar_min_area` |
| 灯条配对 | `pair_max_gap_ratio`、`pair_max_angle_diff_deg` |

改 YAML 后重新 launch 生效；`rqt_reconfigure` 拖滑块实时生效。

### 调参速查

| 现象 | 调整 |
|---|---|
| 预测球抖动 | `R` ↑ 或 `Q` ↓ |
| 预测球滞后于目标 | `T` ↑ 或 `Q` ↑ |
| 目标机动后预测球飞出 | `innovation_gate` ↓、`Q` ↑ |
| 横移时频繁丢失锁定 | `assoc_gate_m` ↑ |
| 跟踪跳到旁边的板 | `assoc_gate_m` ↓，或给关联加颜色约束 |
| 红色漏检 | `red1_h_hi` / `red2_h_lo` 放宽，或 `red_v_lo` 降低 |
| 地板倒影误检 | 先调配对的高度差/间距比，不要只靠 V 阈值 |

---

## 算法流程

### 检测（神经网络）

```text
BGR 图像
  → letterbox（等比缩放 640×480，居中补边 124）
  → BGR→RGB，/255，HWC→CHW
  → OpenVINO 推理（[1,3,480,640] → [1,21,6300]）
  → 逐候选解码：
      颜色 argmax（0~3，跳过“熄灭/其他”）
      编号 argmax（4~12）
      四角点（13~20）逆映射回原图
  → 置信度筛选 → 四点外接框 NMS
  → 角点重排 TL,TR,BR,BL
```

### 检测（传统）

```text
BGR → HSV → 红/蓝双阈值掩膜
  → findContours → minAreaRect
  → 灯条粗筛（面积 / 长宽比 / 填充率 / 倾角）
  → 两两配对（高度差 / 角度差 / 中心高差 / 间距比）
  → 凸包 → approxPolyDP → 四边形
  → 角点排序 TL,TR,BR,BL
```

### 位姿解算

```text
solvePnPGeneric(IPPE) → 最多 2 个解
  → 剔除 tvec.z ≤ 0
  → 计算各解平均重投影误差
  → 保留 min_error + 0.5px 以内的候选
  → 有历史位姿：选旋转/平移变化最小的（连续性）
     无历史位姿：选重投影误差最小的
  → Rodrigues(rvec) → 旋转矩阵 → 四元数
```

平面目标的 IPPE 天然存在双解歧义，单帧独立求解会来回翻转（表现为 z 轴跳动），连续性选择是必需的。

### 跟踪

```text
predict(F(dt)) → statePre
  → 最近邻关联（门限 assoc_gate_m）
  → 新息检验（马氏距离² > innovation_gate → 丢弃该观测）
  → correct() → statePost
  → 速度限幅（vmax）
  → 输出 position / velocity
  → position_predict = position + velocity × T（给 marker）
  → 连续丢检超过 max_lost_time_s → 删除轨迹，重新捕获
```

---

## 滤波模型与参数整定

### 用的哪种滤波

本仓库使用 **`cv::KalmanFilter`（标准卡尔曼）**，**不使用 alpha-beta**。

| 项目 | 内容 |
|---|---|
| 状态 | 6 维：`[x, y, z, vx, vy, vz]` |
| 观测 | 3 维：`[x, y, z]`，来自 PnP 的 `tvec` |
| 运动模型 | 匀速（constant velocity），`F = [[I, dt·I], [0, I]]` |
| 观测矩阵 | `H = [I, 0]`，只观测位置 |
| 更新顺序 | 每帧 `predict()` → 有观测 `correct(z)`；丢检只 `predict()`，`tracking=false` |

为什么不用 alpha-beta：本仓库需要**马氏距离新息检验**和随 `dt` 变化的 `Q`，alpha-beta 没有协方差，做不了这两件事；它的固定增益也不适合 73 ms 这种较大的帧间隔。若改用 alpha-beta，需要重新整定 `α/β`，不能和 Q/R 混用。

### Q/R 的定义

| 参数 | 含义 | 单位 | 当前值 |
|---|---|---|---|
| `R` | 观测噪声**标准差**（PnP 位置抖动） | m | `0.03` |
| `Q` | 白噪声加速度的过程噪声 PSD | m²/s³ | `3.0` |

- `R` 在代码里转成方差 `σ² = 0.03² = 9e-4 m²`，构造：

```text
measurementNoiseCov = diag(σ², σ², σ²)
```

- `Q` 按白噪声加速度模型逐帧构造，三个轴相同，拼成 6×6 块对角：

```text
Q_axis = q · [ dt⁴/4   dt³/2 ]
             [ dt³/2   dt²   ]

q = 3.0，dt = 两帧 header.stamp 之差（秒）
```

`dt` 每帧变化，所以 `F` 和 `Q` 都要在 `predict()` 前重算；`dt <= 0` 或 `dt` 异常大时重置轨迹，不能直接除。

### R 怎么定

 'R'定义为观测噪声标准差

1. 让目标静止、相机不动，录一段 `/ft/detection`；
2. 对 `pose.position` 的 x/y/z 分别求标准差；
3. 取三轴中较大的标准差作为 `R`，再留 1.5~2 倍余量，覆盖深度方向的 PnP 抖动。


### Q 怎么定

`Q` 表示“模型允许目标有多大的未建模加速度”：

- `Q` 太小：太相信匀速，目标急转/变速时位置明显滞后；
- `Q` 太大：把噪声当机动，速度抖、预测球跳。

当前取 **3.0 m²/s³**：匀速段速度足够平滑，目标横向机动时预测球不会明显落后。整定顺序：

1. 先按实测把 `R` 定下来；
2. `Q` 从 1.0 起，跑匀速段，看 `/ft/track/velocity` 是否平滑；
3. 跑机动/遮挡段，逐步加 `Q`，直到位置滞后可接受；
4. 如果速度开始毛刺，回退一档。

### 关联门限为什么取 0.5 m

`assoc_gate_m` 是“预测位置与检测位置的最大距离”。取值依据是**单帧位移 + 噪声余量**：

```text
每帧位移 = 目标速度 × 检测间隔
```

NN 模式单帧约 73 ms，有效检测约 13 Hz；目标横向 3 m/s 时每帧移动约 **0.23 m**，再叠加 PnP 噪声（约 0.03 m）和预测误差：

- `0.5 m` 约等于“2 倍单帧位移 + 噪声余量”，能覆盖正常机动；
- 太小（0.2~0.3 m）会在横移/丢帧时频繁丢失锁定；
- 太大（>1 m）容易把旁边的装甲板吸进来，表现为 ID 不变但目标换了。

以后提高检测帧率，门限可以按 `最大速度 × dt × 2 + 3σ` 重新收紧。

### 其他跟踪参数

| 参数 | 当前值 | 作用 |
|---|---|---|
| `T` | 0.1 s | 提前量；端到端 87 ms + 控制余量 |
| `innovation_gate` | 100 | 马氏距离²阈值，挡明显飞点；正常观测不应被拒 |
| `vmax` | 6.0 m/s | 速度限幅，防止丢检时速度发散 |
| `max_lost_time_s` | 0.5 s | 连续丢检超过 0.5 s 删除轨迹 |
| `v_init_var` | 10.0 | 速度初始方差，表示“起始速度未知” |

提前量直接从后验状态算，**不要用 `predict()` 去算 T**：

```text
position_predict = position + velocity × T
```

`predict()` 会推进滤波器内部状态、改写 `statePre` 和协方差，拿来算 T 会打乱下一帧的 `correct()`。

### 整定记录

| 步骤 | 调整 | 现象 | 结论 |
|---|---|---|---|
| 1 | `R` 0.01 → 0.03 | 静止段速度毛刺减小，机动段略滞后 | 取 0.03，优先平滑 |
| 2 | `Q` 1.0 → 3.0 | 机动段预测球跟得上，匀速段仍可接受 | 取 3.0 |
| 3 | `assoc_gate_m` 0.3 → 0.5 | 横移丢锁减少，未出现明显串目标 | 取 0.5 |
| 4 | `T` 0.05 → 0.1 | 预测球更靠前，和 87 ms 端到端延迟匹配 | 取 0.1 |

> 上表是整定方向记录；具体数值以本机 `/ft/track/velocity` 曲线和 RViz 预测球为准，换帧率或分辨率后需要重测。

---

## 模型协议

详见 [`nn_model/README.md`](nn_model/README.md)。

| 项目 | 内容 |
|---|---|
| 输入 | `images`，`float32`，`NCHW [1, 3, 480, 640]` |
| 输出 | `output0`，`float32`，`[1, 21, 6300]`（最后一维为候选） |
| 预处理 | BGR 等比缩放至 640×480，居中补边 124，转 RGB，`/255` |
| 输出 0–3 | 颜色分数：0=蓝、1=红、2=熄灭、3=其他（可忽略） |
| 输出 4–12 | 编号分数：哨兵、1、2、3、4、5、前哨站、基地、基地 |
| 输出 13–20 | 四角点 `(x,y)`，单位是 640×480 画布像素，顺序为 **左上、左下、右下、右上** |
| 分数 | 已含 sigmoid，直接用于阈值 |

输出角点按 letterbox 参数逆映射回原图，再重排为 `TL,TR,BR,BL` 供 PnP 使用。

---

## 素材 Bag 兼容性

四段原始 bag 都是 1440×1080，但内参和 frame_id 不同，因此代码必须从 `camera_info` 读取，不能写死：

| Bag | `frame_id` | 分辨率 | `fx` | 备注 |
|---|---|---|---|---|
| `blue_1.bag` | `camera_optical_frame` | 1440×1080 | 1796.20 | |
| `blue_guard.bag` | `camera_optical_frame` | 1440×1080 | 1826.36 | |
| `red_1&3.bag` | `camera_optical_frame` | 1440×1080 | 1799.27 | |
| `red_4.bag` | **`hk_camera_ca`** | 1440×1080 | 1797.80 | frame 名不同，必须动态读取 |

所有 bag 都包含 `/hk_camera/image_raw/compressed` 和 `/hk_camera/camera_info`，`camera_info` 与图像基本 1:1。

---

## 性能

在 16 核 CPU、OpenVINO 2023.3 上的实测数据（详见 [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md)）：

| 指标 | 单线程推理 | 4 线程推理 |
|---|---|---|
| detector 单帧 mean | 159.8 ms | **73.0 ms** |
| detector P95 | 175.7 ms | 92.5 ms |
| tracker 单帧 mean | 0.25 ms | 0.23 ms |
| 端到端延迟 | 173 ms | **87 ms** |

**瓶颈**：推理占单帧耗时的 88%（141 ms / 160 ms），对应参数 `ov_threads`。

相机是 161 Hz（约 6.2 ms/帧），73 ms 的推理意味着一帧要跨约 12 帧。订阅队列为 2，处理不过来时丢弃旧帧，**有效检测帧率约 13 Hz**；`T=0.1 s` 是前视时间，不是相机帧间隔。

---

## 验收对照

| 考核项 | 证据 |
|---|---|
| 1 图像接入 | `/ft/debug/image` 有图；换 bag 不改代码；`camera_info` 读 K/D |
| 2 装甲板识别 | 红/蓝、大/小、多目标；`/ft/debug/image` 有框、角点、ID |
| 3 位姿与 TF | `rosrun tf tf_echo camera_optical_frame armor_0` 有输出；RViz 坐标轴贴板 |
| 4 消息发布 | `rostopic echo -n1 /ft/detection` 字段完整、无 NaN |
| 5 参数化 | `rosparam get` 能看到 YAML；`rqt_reconfigure` 拖滑块实时生效 |
| 6 跟踪 | `rostopic echo /ft/track` 有 position/velocity/tracking；marker 在预测点 |
| 7 跑通 | `roslaunch ft_detector full_system.launch` + `rosbag play --clock -l` + 2~3 分钟视频 |

---

## 已知限制

1. **单目标跟踪**：卡尔曼只维护一条轨迹，多块装甲板时只锁定关联成功的那一块。
2. **匀速模型**：目标急转向时预测会滞后，极端情况下需要等待 `max_lost_time_s` 后重新初始化。
3. **关联无类别约束**：红蓝两块板空间上靠近时可能选错，可通过 `is_red` 一致性检查改进。
4. **大/小分类依赖宽高比**：`large_aspect_thr` 在斜视时可靠性下降，必要时结合编号或历史尺寸。
5. **NN 有效帧率约 13 Hz**：73 ms/帧，低于相机 161 Hz，靠丢帧保证实时性。

---

## 提交信息

- 仓库：`<你的仓库 URL>`
- Tag：`vision-final-test-submit`
- 演示视频：`<视频链接>`
- AI 使用记录：[`ai_usage.md`](ai_usage.md)
- 模型：`nn_model/armor.onnx`（随仓库提交或提供下载脚本）

## 参考

- [OpenVINO 2023.3 文档](https://docs.openvino.ai/2023.3/)
- [OpenCV solvePnP / IPPE](https://docs.opencv.org/4.2.0/d9/d0c/group__calib3d.html)
- [RoboMaster 装甲板尺寸规范](https://www.robomaster.com/)