#pragma once
#include <array>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <openvino/openvino.hpp>

struct NnArmor {
    std::array<cv::Point2f, 4> corners;   // TL, TR, BR, BL（已重排）
    int   color;                          // 0 蓝, 1 红
    int   number;                         // 0 哨兵, 1~5, 6 前哨站, 7/8 基地
    float score;
    bool  is_large;
};

class NnDetector {
public:
    // 加载模型，同时配置全部阈值；不传则用默认值
    bool load(const std::string& model_path,
              float color_thr        = 0.3f,   // 颜色分支置信度下限
              float num_thr          = 0.3f,   // 编号分支置信度下限
              float score_thr        = 0.06f,  // 总分（color×number）下限
              float nms_iou          = 0.6f,   // 去重 IoU 阈值
              float large_aspect_thr = 1.4f,   // 大/小装甲板宽高比分界
              int   ov_threads       = 4);     // OpenVINO 推理线程数（0 = AUTO）

    std::vector<NnArmor> detect(const cv::Mat& bgr);

private:
    std::vector<NnArmor> decode(const float* out, float scale,
                                int pad_x, int pad_y, int img_w, int img_h);

    ov::Core         core_;
    ov::CompiledModel compiled_;
    ov::InferRequest  request_;
    std::vector<float> input_;

    float color_thr_        = 0.3f;
    float num_thr_          = 0.3f;
    float score_thr_        = 0.06f;  // 总分是 color×number 乘积，下限 = 0.3*0.3
    float nms_iou_          = 0.6f;  // 去重 IoU 阈值
    float large_aspect_thr_ = 1.4f;
};