# AGENTS.md

面向 AI 编码助手的项目约定。修改本项目前请先阅读。

---

## 项目性质

ROS Noetic 的 catkin 工作空间，三个包：

| 包 | 作用 | 关键文件 |
|---|---|---|
| `ft_detection` | 消息定义 | `msg/Detection.msg`、`msg/DetectionFrame.msg` |
| `ft_detector` | 装甲板检测 + PnP | `src/detector_node.cpp`（~1000 行）、`src/Nndetector.cpp` |
| `ft_tracker` | 卡尔曼跟踪 | `src/tracker_node.cpp`（~250 行） |

---

## 构建与运行

```bash
cd /root/download/ros_project/vision_final_test
source /opt/ros/noetic/setup.bash

catkin build                      # 全量构建
catkin build ft_detector          # 只编检测
catkin build ft_tracker           # 只编跟踪
source devel/setup.bash

# 完整流程（推荐）
roslaunch ft_detector full_system.launch

# 传统模式
roslaunch ft_detector full_system.launch nn_mode:=false

# 带 bag
roslaunch ft_detector full_system.launch bag:=$(pwd)/tf/blue_1.bag
```

**注意**：`roslaunch` 的输出在非 tty 下会被 Python 缓冲，被 `timeout` 杀掉时可能丢失。测日志请重定向到文件：

```bash
roslaunch ft_detector full_system.launch > /tmp/run.log 2>&1
grep "\[stat\]" /tmp/run.log
```

---

## 代码约定

### 技术标准

- **`ft_detector` 必须用 C++17**（`add_compile_options(-std=c++17)`）。OpenVINO 2023 的头文件需要，改成 C++14 会报大量模板错误。
- `ft_tracker` 可用默认标准。
- OpenVINO 头文件在 `/usr/include/openvino/`，无需额外 `-I`。

### 强制约束

| 约束 | 说明 |
|---|---|
| **禁止 `cv::imshow` / `cv::waitKey`** | 容器无 GUI，调试图像通过 `/ft/debug/image` 话题发布，用 `rqt_image_view` 查看 |
| **禁止硬编码路径** | 用 `ros::package::getPath("pkg")` 或 launch 里的 `$(find pkg)` |
| **时间戳必须沿用输入图像** | 所有输出消息用 `msg->header`，禁止用 `ros::Time::now()` |
| **测量耗时用 `ros::WallTime`** | `use_sim_time` 下 `ros::Time` 跟随 bag 时钟，测不出真实耗时 |
| **printf 风格日志必须类型匹配** | `double` 用 `%f`，`size_t` 用 `%zu`。`%d` 配 `double` 会打印垃圾值且不报错 |

### 参数外部化

新增参数一律走配置，不写死在代码里：

- 检测算法参数 → `config/detector.yaml`（`pnh_.param`）
- 需要在线的参数 → `cfg/detector.cfg`（dynamic_reconfigure）
- 跟踪参数 → `config/tracker.yaml`（**注意是全局 `nh_.param`**，见下）

**`tracker_node` 用全局 `NodeHandle` 读参数**，所以 `tracker.yaml` 必须在 launch 里加载到顶层，不能放进 `<node>`：

```xml
<rosparam command="load" file="$(find ft_tracker)/config/tracker.yaml"/>   <!-- 顶层 -->
<node pkg="ft_tracker" type="ft_tracker_node" name="ft_tracker"/>
```

---

## 数据结构

```cpp
// detector 内部
struct armor {
    bool is_large;
    bool is_red;
    std::array<cv::Point2f, 4> points;   // TL, TR, BR, BL
    cv::Mat rvec, tvec;                  // 3x1 CV_64F
    double mean_err;                     // 平均重投影误差（像素）
};

// 网络检测结果
struct NnArmor {
    std::array<cv::Point2f, 4> corners;  // TL, TR, BR, BL（已由 decode 重排）
    int   color;                         // 0 蓝, 1 红
    int   number;                        // 0 哨兵, 1~5, 6 前哨站, 7/8 基地
    float score;
    bool  is_large;
};
```

**角点顺序约定**：所有进入 PnP 的四点必须是 `TL, TR, BR, BL`（顺时针，从左上开始）。模型原生输出是 `TL, BL, BR, TR`，`decode()` 里已重排。

---

## 关键实现细节

### PnP

`FtDetecor::pnp()` 是唯一入口，签名：

```cpp
bool pnp(const std::array<cv::Point2f,4>& ordered,
         bool is_large,                    // 选 object_points_big_ / object_points_small_
         const cv::Mat& rvec_prev, const cv::Mat& tvec_prev, bool has_prev,
         cv::Mat* rvec, cv::Mat* tvec, double* mean_err = nullptr);
```

- 用 `cv::solvePnPGeneric` + `cv::SOLVEPNP_IPPE`
- 平面目标存在双解，**必须做连续性选择**，否则 z 轴会来回翻转
- 上一帧位姿由调用方传入，函数内不读写成员状态

### 卡尔曼

- 状态 `[x, y, z, vx, vy, vz]`，观测 `[x, y, z]`
- **关联用 `kf_.statePre`**（predict 之后），不能用 `predicted_`（那是带 `T_` 前瞻的）
- `correct()` 前做新息检验，`d² = yᵀ S⁻¹ y`，超过 `innovation_gate` 则丢弃该观测
- 失配累计到 `lost_reset_frames` 必须重置 `init_sign_`，否则会永久发散

### 推理

```cpp
core_.set_property("CPU", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
core_.set_property("CPU", ov::inference_num_threads(ov_threads));   // 默认 4，0=AUTO
```

**不要设成 1**：实测单线程 141 ms，4 线程 49 ms（详见 `docs/PERFORMANCE.md`）。

---

## 常见坑

| 现象 | 原因 |
|---|---|
| `#include <ft_detector/xxx.h>` 找不到 | 新建的 `.cpp` 没加进 `add_executable`，不在 `compile_commands.json` 里 |
| `find_package(catkin ... OpenVINO)` 报错 | `OpenVINO` 不是 catkin 包，必须单独 `find_package(OpenVINO REQUIRED)` |
| rviz 里 Marker 不显示 | Marker 的 `frame_id` 不在 TF 树中；把 Fixed Frame 设成同一个 frame 即可 |
| `rostopic echo` 报 `Cannot load message class` | 没 source `devel/setup.bash` |
| `roslaunch` 卡住 | `~/.ros/log` 过大，执行 `rosclean purge -y` |
| `rqt_reconfigure` command not found | 它是插件，用 `rosrun rqt_reconfigure rqt_reconfigure` |
| 小球飞出去 | 见 `docs/PERFORMANCE.md` 与 tracker 参数表；优先检查 `innovation_gate` 是否形同虚设（位置初始方差不能是 1.0） |

---

## 修改后的验证流程

1. `catkin build <pkg>`，确认无 error
2. `roslaunch ft_detector full_system.launch bag:=... > /tmp/run.log 2>&1`
3. 检查 `/tmp/run.log` 里的 `[stat]` 行（耗时）、`新息超限` / `速度超限`（保护机制触发频率）
4. `rostopic echo /ft/track` 确认 `tracking: true`
5. 有性能相关改动时，把数据补进 `docs/PERFORMANCE.md`
