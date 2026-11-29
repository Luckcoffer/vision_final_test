#include <ft_detector/nn_detector.h>
#include <ros/ros.h>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>

bool NnDetector::load(const std::string& model_path,
                      float color_thr,
                      float num_thr,
                      float score_thr,
                      float nms_iou,
                      float large_aspect_thr,
                      int   ov_threads){
        try
        {
            // 延迟优先，适合单帧实时
            core_.set_property("CPU",ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
            core_.set_property("CPU",ov::inference_num_threads(ov_threads));   // 0 = AUTO
            ROS_INFO("OpenVINO inference_num_threads = %d (0=AUTO)", ov_threads);

            auto model = core_.read_model(model_path);
            compiled_ = core_.compile_model(model, "CPU");      //编译
            request_ = compiled_.create_infer_request();

            color_thr_        = color_thr;
            num_thr_          = num_thr;
            score_thr_        = score_thr;
            nms_iou_          = nms_iou;
            large_aspect_thr_ = large_aspect_thr;

            return true;
        }
        catch(const ov::Exception& e)
        {
            ROS_ERROR("Openvino load failed: %s", e.what());
            return false;
        }
    }

std::vector<NnArmor> NnDetector::detect(const cv::Mat& bgr){
        // ---- letterbox ----
        const float scale = std::min(640.f / bgr.cols, 480.f / bgr.rows);
        const int nw = std::round(bgr.cols * scale);
        const int nh = std::round(bgr.rows * scale);
        const int pad_x = (640 - nw) / 2;
        const int pad_y = (480 - nh) / 2;

        cv::Mat resized;
        cv::resize(bgr, resized,cv::Size(nw, nh));

        cv::Mat canvas(480, 640, CV_8UC3, cv::Scalar(124, 124, 124));
        resized.copyTo(canvas(cv::Rect(pad_x, pad_y, nw, nh)));

        cv::Mat rgb;
        cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(rgb, CV_32F, 1.0/255.0);

        std::vector<cv::Mat> ch(3);
        cv::split(rgb, ch);
        input_.resize(3 * 480 * 640);
        for (int c = 0; c < 3; ++c) {
            std::memcpy(input_.data() + c * 480 * 640,
            ch[c].ptr<float>(), 480 * 640 * sizeof(float));
        }

        //-----推理----
        ov::Tensor input(ov::element::f32, {1, 3, 480, 640}, input_.data());
        request_.set_input_tensor(input);
        request_.infer();

        ov::Tensor output = request_.get_output_tensor(0);
        const float* out = output.data<const float>();

    return decode(out, scale, pad_x, pad_y, bgr.cols, bgr.rows);
}

std::vector<NnArmor> NnDetector::decode(const float* out, float scale,
                                        int pad_x, int pad_y, int img_w, int img_h){
        constexpr int N = 6300;
        std::vector<NnArmor> cands;

        for(int i = 0; i < N; ++i){

            // 颜色：0 蓝，1 红，2 熄灭，3 其他
            int color = 0;
            float color_score = out[0*N + i];
            for(int j = 1; j < 4; ++j){     
                const float s = out[j*N + i];
                if(s > color_score){
                    color = j;
                    color_score = s;
                }
            }
            if (color_score < color_thr_ || color == 2 || color == 3) continue;

            // 编号：0 哨兵，1~5，6 前哨站，7/8 基地
            int number = 0;
            float num_score = out[4 * N + i];
            for (int c = 5; c < 13; ++c) {
                const float s = out[c * N + i];
                if (s > num_score) {
                    num_score = s;
                    number = c - 4;
                }
            }
            if (num_score < num_thr_) continue;

            // 角点：模型顺序 TL, BL, BR, TR
            std::array<cv::Point2f, 4> p;
            for (int k = 0; k < 4; ++k) {
                float x = (out[(13 + 2 * k) * N + i] - pad_x) / scale;
                float y = (out[(14 + 2 * k) * N + i] - pad_y) / scale;

                // 映射回原图后 clamp，防止越界
                x = std::max(0.f, std::min(x, static_cast<float>(img_w - 1)));
                y = std::max(0.f, std::min(y, static_cast<float>(img_h - 1)));
                p[k] = {x, y};
            }

            NnArmor a;
            // 重排成 PnP 用的 TL, TR, BR, BL
            a.corners = {p[0], p[3], p[2], p[1]};
            a.color = color;
            a.number = number;
            a.score = color_score * num_score;

            // 宽高比粗分大小：大装甲板 ~1.8，小装甲板 ~1.0
            const float w = static_cast<float>(cv::norm(a.corners[1] - a.corners[0]));
            const float h = static_cast<float>(cv::norm(a.corners[3] - a.corners[0]));
            ROS_INFO("is_large: %f", w/h);
            a.is_large = (h > 1e-3f && (w / h) > large_aspect_thr_);

            cands.push_back(a);
        }

        // ---- 置信度筛选 + NMS 去重 ----
        // 同一个装甲板会被多个 anchor 命中，产生若干近似重复的候选，必须去重
        std::vector<NnArmor>  filtered;
        std::vector<cv::Rect> boxes;
        std::vector<float>    scores;

        for (const auto& c : cands) {
            ROS_INFO("score: %f", c.score);
            if (c.score < score_thr_) continue;

            // 4 角点的外接矩形作为 NMS 的 box
            float x1 = c.corners[0].x, x2 = c.corners[0].x;
            float y1 = c.corners[0].y, y2 = c.corners[0].y;
            for (int k = 1; k < 4; ++k) {
                x1 = std::min(x1, c.corners[k].x);
                x2 = std::max(x2, c.corners[k].x);
                y1 = std::min(y1, c.corners[k].y);
                y2 = std::max(y2, c.corners[k].y);
            }
            if (x2 - x1 < 1.0f || y2 - y1 < 1.0f) continue;

            filtered.push_back(c);
            boxes.emplace_back(cvRound(x1), cvRound(y1),
                               cvRound(x2 - x1), cvRound(y2 - y1));
            scores.push_back(c.score);
        }

        if (filtered.empty()) return {};

        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, score_thr_, nms_iou_, keep);

        std::vector<NnArmor> result;
        result.reserve(keep.size());
        for (int idx : keep) {
            result.push_back(filtered[idx]);
        }
        return result;
}