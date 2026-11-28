# 单个跟踪目标的状态（ft_tracker 输出）
# 坐标系与 DetectionFrame.header.frame_id 一致（相机光学坐标系）
std_msgs/Header header

uint32 id                      # 跟踪编号
bool   tracking                # 本帧是否成功关联上检测
geometry_msgs/Point   position # 卡尔曼滤波后的位置，m
geometry_msgs/Vector3 velocity # 速度，m/s
