# 装甲板检测 + 跟踪 流水线性能测试与优化报告

> 测试日期：2026-11-29
> 测试数据：`tf/blue_1.bag`
> 工作空间：`/root/download/ros_project/vision_final_test`

---

## 1. 测试环境

| 项 | 值 |
|---|---|
| OS | Ubuntu 20.04 (dev container) |
| CPU | 16 逻辑核 |
| 推理框架 | OpenVINO Runtime 2023.3.0（CPU 插件） |
| 模型 | `armor.onnx`（Ultralytics YOLOv8 8.4.7，关键点回归）|
| 输入 | `[1, 3, 480, 640]` f32 |
| 输出 | `[1, 21, 6300]` f32 |
| OpenCV | 4.2.0 |

---

## 2. 测量方法

两个节点（`ft_detector` / `ft_tracker`）均在回调首尾埋点，滑窗统计 300 帧，每 2 秒输出一次。

```cpp
// 回调开头
const ros::WallTime t_begin = ros::WallTime::now();

// 回调结尾
recordStat((ros::WallTime::now() - t_begin).toSec() * 1000.0,        // proc
           (ros::Time::now()   - msg->header.stamp).toSec() * 1000.0); // delay
```

**两个指标的区别**

| 指标 | 含义 | 时钟类型 | 用途 |
|---|---|---|---|
| `proc` | 本节点处理一帧的耗时 | `ros::WallTime`（墙钟）| 定位本节点瓶颈 |
| `delay` | 从图像采集到处理完成的总延迟 | `ros::Time`（模拟时钟）| 反映端到端实时性 |

- **必须用 WallTime 测 proc**：`use_sim_time=true` 时 `ros::Time::now()` 跟随 bag 时钟，bag 暂停时不会前进，测不出真实耗时。
- **必须用 `ros::Time` 测 delay**：要与 `msg->header.stamp` 同源才能相减。
- **看 P95 而不只看 mean**：平均值会被快帧拉低，P95 反映"最差 5%"的水平，更接近实际体验。

---

## 3. 优化前后对比

| 指标 | 优化前 | 优化后 | 提升 |
|---|---|---|---|
| **detector 单帧 mean** | **159.82 ms** | **73.0 ms** | **2.19×** |
| detector P95 | 175.72 ms | 92.5 ms | 1.90× |
| detector max | 182.32 ms | 98.3 ms | 1.85× |
| **tracker 单帧 mean** | 0.25 ms | 0.23 ms | — |
| **pipeline delay (mean)** | **~173 ms** | **~87 ms** | **1.99×** |
| 理论帧率上限 | 6.3 FPS | 13.7 FPS | 2.19× |
| bag 播放帧率 | ~6.4 Hz | ~6.4 Hz | — |

实测日志：

```
# 优化前
[stat] proc mean=159.82 P95=175.72 max=182.32 ms | delay mean=174.2 ms | n=71
[stat] proc mean=0.246  P95=0.441  max=1.474  ms | delay mean=172.4 ms | n=62   ← tracker

# 优化后
[stat] proc mean=73.85  P95=92.25  max=98.33  ms | delay mean=88.4 ms | n=200
[stat] proc mean=0.227  P95=0.442  max=1.064  ms | delay mean=86.4 ms | n=170  ← tracker
```

---

## 4. 瓶颈定位

### 4.1 分段拆解

`detector` 的 160 ms 构成：

```
├─ OpenVINO 推理        141 ms   ← 88%
└─ 前后处理              19 ms   ← 12%
    ├─ letterbox（resize + copyTo）
    ├─ cvtColor（BGR→RGB）
    ├─ convertTo（8U→32F + /255）
    ├─ split（3 通道分离）
    └─ memcpy ×3（HWC→CHW）

tracker 整体             0.25 ms  ← 可忽略
```

### 4.2 纯推理基准测试

用独立程序（不含任何前后处理）对同一模型做 20 次推理取平均：

```cpp
// /tmp/ov_bench.cpp 核心逻辑
core.set_property("CPU", ov::hint::performance_mode(LATENCY));
core.set_property("CPU", ov::inference_num_threads(threads));
// warmup 3 次后计时 20 次
```

| 线程数 | 推理耗时 | 相对单线程 |
|---|---|---|
| **1（优化前设置）** | **141.36 ms** | 1.00× |
| 4（优化后设置） | 48.97 ms | 2.89× |
| AUTO（16 核） | 38.22 ms | 3.70× |

**结论：141 ms + 19 ms ≈ 160 ms**，与实际测量完全吻合，推理是唯一的主瓶颈。

---

## 5. 原因分析

### 5.1 直接原因：推理被强制设为单线程

优化前代码：

```cpp
core_.set_property("CPU", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
core_.set_property("CPU", ov::inference_num_threads(1));     // ← 元凶
```

`inference_num_threads(1)` 让 OpenVINO 的 CPU 插件只使用 1 个核心做卷积运算。

YOLOv8 + 480×640 输入在这种配置下需要 **141 ms**，而 16 核机器上完全是浪费。

### 5.2 为什么当初会设成 1

原代码注释写的是"单线程，延迟优先"，考虑的是：

- 节点要和 bag 播放、rviz、其他节点共存，怕抢占 CPU
- 单线程延迟更"稳定"（没有线程调度抖动）

**但这个权衡是错的**：单线程把延迟从 49 ms 拉到 141 ms，反而让端到端延迟增加近 3 倍，而 4 个线程远不足以影响其他节点。

### 5.3 次要因素：前后处理 19 ms

前处理链路存在冗余：

```cpp
cv::Mat resized;  cv::resize(...);                                  // 分配 1
cv::Mat canvas(480, 640, CV_8UC3, ...);                             // 分配 2
resized.copyTo(canvas(rect));

cv::Mat rgb;  cv::cvtColor(canvas, rgb, COLOR_BGR2RGB);             // 分配 3
rgb.convertTo(rgb, CV_32F, 1.0/255.0);                              // 分配 4（3.6 MB）

std::vector<cv::Mat> ch(3);  cv::split(rgb, ch);                    // 分配 3×1.2 MB
input_.resize(3 * 480 * 640);                                       // 分配 5（3.6 MB）
for (c...) std::memcpy(...);                                        // 3.6 MB 拷贝
```

单帧要做 **5 次堆分配**（合计约 11 MB）和 **2 遍全图遍历**（`convertTo` 一次、`split`+`memcpy` 一次）。

### 5.4 tracker 不是瓶颈

`ft_tracker` 单帧 0.23 ms，只做 6 维卡尔曼的 `predict` / `correct` 和几个矩阵乘法，占比 0.3%，无需优化。

---

## 6. 已实施的改动

### 6.1 推理线程数参数化

`nn_detector.h`

```cpp
bool load(const std::string& model_path,
          float color_thr        = 0.3f,
          float num_thr          = 0.3f,
          float score_thr        = 0.06f,
          float nms_iou          = 0.6f,
          float large_aspect_thr = 1.4f,
          int   ov_threads       = 4);     // 0 = AUTO
```

`Nndetector.cpp`

```cpp
core_.set_property("CPU", ov::inference_num_threads(ov_threads));
ROS_INFO("OpenVINO inference_num_threads = %d (0=AUTO)", ov_threads);
```

`detector.yaml`

```yaml
ov_threads: 4      # OpenVINO 推理线程数，0 = AUTO
```

### 6.2 为什么选 4 而不是 AUTO

| 方案 | 推理耗时 | CPU 占用 | 评价 |
|---|---|---|---|
| 1 | 141 ms | 1/16 | 太保守 |
| **4** | **49 ms** | 4/16 | 平衡点，留 12 核给 bag/rviz |
| AUTO | 38 ms | 16/16 | 会与其它节点争抢，延迟抖动大 |

4 线程已能跑满 13 FPS（超过 bag 的 6.4 Hz），继续加线程收益递减。

### 6.3 顺带修复的数据错误

`detector.yaml` 中键名重复导致大装甲板高度错误：

```yaml
# 修复前
w_big: 0.230
l_big: 0.060      # ← 6 cm，明显错误
w_small: 0.135
l_big: 0.06       # ← YAML 重复键，覆盖了上面

# 修复后
w_big: 0.230
l_big: 0.127
w_small: 0.135
l_small: 0.127
```

原配置下 `h_big_ = 0.06 m`，PnP 会解出偏大 2 倍的深度。

---

## 7. 进一步优化空间

### 7.1 前处理合并为单次遍历（预计省 10 ms）

把 `cvtColor + convertTo + split + memcpy` 合并成一次循环，直接写进 `ov::Tensor`：

```cpp
ov::Tensor input(ov::element::f32, {1, 3, 480, 640});
float* d = input.data<float>();
const size_t plane = 480 * 640;

for (int y = 0; y < 480; ++y) {
    const uchar* row = canvas.ptr<uchar>(y);
    for (int x = 0; x < 640; ++x) {
        d[0*plane + y*640 + x] = row[x*3 + 2] / 255.f;   // R ← canvas 的 B
        d[1*plane + y*640 + x] = row[x*3 + 1] / 255.f;   // G
        d[2*plane + y*640 + x] = row[x*3 + 0] / 255.f;   // B ← canvas 的 R
    }
}
```

- 省掉 4 次堆分配（约 7 MB）
- 省掉 `convertTo` 和 `split` 两遍遍历
- 通道顺序由下标控制，不再需要 `cvtColor`

### 7.2 复用 canvas 与输入缓冲

`canvas` 每帧 `new` 一个 480×640×3（900 KB）。可提升为成员，用 `setTo()` 重置：

```cpp
canvas_.setTo(cv::Scalar(114, 114, 114));
resized.copyTo(canvas_(rect));
```

### 7.3 清理逐帧日志

`ft_detector` / `ft_tracker` 中仍有大量 `ROS_INFO` 每帧输出：

```cpp
ROS_INFO("transporting susscessfully");   // detector，每帧
ROS_INFO("score: %f", c.score);           // detector，每候选
ROS_INFO("%ld", i);                       // tracker，每候选
ROS_INFO("locked x=..."); / ("pred x=..."); / ("v: %lf", vn);
```

rosconsole 同步写终端和文件，这部分开销会计入 `proc`。上线前应删除或改 `_THROTTLE`。

### 7.4 清理无用的发布

从 `rqt_graph` 抓到的实际连接：

| 话题 | 状态 |
|---|---|
| `/ft/armor_markers` | 只 `advertise`，从未 `publish` |
| `/ft/debug/mask` | NN 模式下 `mask_` 为空，发的是 0×0 图像 |
| `/ft/track` | 无订阅者 |

删除无用的 `advertise` 和发布可以省掉序列化开销。

---

## 8. 复现步骤

### 8.1 运行完整流程（含统计输出）

```bash
source /root/download/ros_project/vision_final_test/devel/setup.bash
roslaunch ft_detector full_system.launch \
    bag:=/root/download/ros_project/vision_final_test/tf/blue_1.bag
```

观察 `[stat]` 行：

```
[stat] proc mean=73.85 P95=92.25 max=98.33 ms | delay mean=88.4 ms | n=200
```

### 8.2 切换传统 / NN 模式

```bash
roslaunch ft_detector full_system.launch nn_mode:=false    # 传统 HSV
roslaunch ft_detector full_system.launch nn_mode:=true     # 神经网络
```

### 8.3 单独测推理耗时

```bash
g++ -O2 -std=c++17 /tmp/ov_bench.cpp -o /tmp/ov_bench -lopenvino
/tmp/ov_bench /root/download/ros_project/vision_final_test/src/ft_detector/model/armor.onnx
```

### 8.4 查看节点 / 话题连接

```bash
rosrun rqt_graph rqt_graph
```

---

## 9. 节点连接图（实测）

```mermaid
flowchart LR
    BAG["rosbag play<br/>(可选, --clock)"]
    DET["ft_detector<br/>73 ms/frame"]
    TRK["ft_tracker<br/>0.23 ms/frame"]
    RIV["rqt_image_view"]
    RV["rviz"]

    BAG -->|"/hk_camera/image_raw/compressed"| DET
    BAG -->|"/hk_camera/camera_info"| DET
    DET -->|"/ft/detections"| TRK
    DET -->|"/ft/debug/image"| RIV
    DET -->|"/ft/debug/mask"| X1["(无订阅)"]
    DET -.->|"/ft/armor_markers"| X2["(无订阅, 未发布)"]
    TRK -->|"/ft/debug/marker"| RV
    TRK -->|"/ft/track"| X3["(无订阅)"]
```

---

## 10. 结论

1. **唯一的主要瓶颈是 OpenVINO 推理线程数被设为 1**（141 ms / 160 ms = 88%）。
2. 改为 4 线程后单帧 160 → 73 ms，端到端延迟 173 → 87 ms，提升 2.19×。
3. 前后处理占 19~24 ms，可通过合并循环再优化约 10 ms。
4. `ft_tracker` 耗时 0.23 ms，完全不是瓶颈。
5. 剩余优化空间主要在前处理的内存分配和逐帧日志。
