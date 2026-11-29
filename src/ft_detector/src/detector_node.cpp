#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/image_encodings.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>        //ROS和cv信息的桥梁
#include <opencv2/opencv.hpp>
#include <algorithm>   
#include <cmath>     
#include <array>  
#include <limits>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/transform_broadcaster.h>
#include <visualization_msgs/MarkerArray.h>
#include <ft_detection/Detection.h>
#include <ft_detection/DetectionFrame.h>
#include <dynamic_reconfigure/server.h>
#include <ft_detector/detectorConfig.h>
#include <ft_detector/nn_detector.h>
#include <ros/package.h>
#include <deque>
#include <vector>

class FtDetecor{
public:
    FtDetecor() : nh_(), pnh_("~"), it_(nh_){
        image_topic_ = pnh_.param<std::string>("image_topic","/hk_camera/image_raw/");
        camera_info_topic_ = pnh_.param<std::string>("camera_info_topic","/hk_camera/camera_info");
        transport_ = pnh_.param<std::string>("transport", "compressed");
        queue_size_ = pnh_.param<int>("queue_size", 2);
        debug_topic_ = pnh_.param<std::string>("debug_topic", "/ft/debug/image");

        nn_mode_ = pnh_.param<bool>("nn_mode",true);
        if(nn_mode_){
            const float color_thr        = pnh_.param<float>("color_thr",        0.3f);
            const float num_thr          = pnh_.param<float>("num_thr",          0.3f);
            const float score_thr        = pnh_.param<float>("score_thr",        0.06f);
            const float nms_iou          = pnh_.param<float>("nms_iou",          0.6f);
            const float large_aspect_thr = pnh_.param<float>("large_aspect_thr", 1.4f);
            const int   ov_threads       = pnh_.param<int>  ("ov_threads",       4);

            const std::string def_path =
                    ros::package::getPath("ft_detector") + "/model/armor.onnx";
            const std::string mp = pnh_.param<std::string>("model_path", def_path);

            if(!nn_.load(mp, color_thr, num_thr, score_thr, nms_iou, large_aspect_thr, ov_threads)){
                ROS_ERROR("model load false");
                nn_mode_ = false;
            }else{
                ROS_INFO("NN 模型已加载: %s", mp.c_str());
                ROS_INFO("NN 阈值: color>=%.2f num>=%.2f score>=%.2f nms_iou<=%.2f large_ar>%.2f",
                         color_thr, num_thr, score_thr, nms_iou, large_aspect_thr);
            }
        }

        // ① 启动时先读一次 yaml（静默，日志由下面的 dynconf 回调统一打印）
        loadColorConfig(false);
        loadBarFilterConfig(false);

        // ② 再挂 dynamic_reconfigure：其初值同样从 ~ 读取，所以等于 yaml 的值
        //    setCallback 会立即触发一次，把生效值打印出来
        dr_srv_.reset(new DrServer(pnh_));
        dr_srv_->setCallback([this](const ft_detector::detectorConfig& cfg, uint32_t level) {
            onDynParams(cfg, level);
        });

        w_big_ = pnh_.param<float>("w_big", 0.235f);
        h_big_ = pnh_.param<float>("l_big", 0.127f);

        object_points_big_ = {
            {-w_big_/2,  h_big_/2, 0.f},     //TL
            { w_big_/2,  h_big_/2, 0.f},     //TR
            { w_big_/2, -h_big_/2,  0.f},    //BR
            {-w_big_/2, -h_big_/2,  0.f}     //BL
        };

        // 小装甲板：140mm × 127mm
        w_small_ = pnh_.param<float>("w_small", 0.140f);
        h_small_ = pnh_.param<float>("l_small", 0.127f);

        object_points_small_ = {
            {-w_small_/2,  h_small_/2, 0.f},     //TL
            { w_small_/2,  h_small_/2, 0.f},     //TR
            { w_small_/2, -h_small_/2,  0.f},    //BR
            {-w_small_/2, -h_small_/2,  0.f}     //BL
        };

        // TF 锁定门限：与上一帧目标的最大距离，超过则重新选目标
        tf_assoc_gate_m_ = pnh_.param<double>("tf_assoc_gate_m", 0.8);

        ROS_INFO("armor size: big %.3f×%.3f m, small %.3f×%.3f m, tf gate %.2f m",
                 w_big_, h_big_, w_small_, h_small_, tf_assoc_gate_m_);

        marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>("/ft/armor_markers", 10);
        det_pub_ = nh_.advertise<ft_detection::DetectionFrame>("/ft/detections", 10);

        // //放大图像
        // zoom_ = pnh_.param<double>("debug_zoom", 1.0);
        // // ROS_INFO("%lf", zoom_);

        //订阅相机参数
        camera_info_sub = nh_.subscribe(camera_info_topic_,queue_size_,&FtDetecor::cameraInfoCallBack,this);

        //用什么传输
        image_transport::TransportHints hints(transport_, ros::TransportHints().tcpNoDelay(), pnh_);
        try
        {
            image_sub_ = it_.subscribe(image_topic_,queue_size_,&FtDetecor::imageRawCallBack, this, hints);
        }
        //接住异常
        catch(const image_transport::TransportLoadException& e)
        {
            ROS_ERROR("subscribe failed: %s", e.what());
            throw;  //抛出
        }

        image_debug_ = it_.advertise(debug_topic_,queue_size_);
        mask_pub_ = it_.advertise("ft/debug/mask", 2);
    }
private:
    struct armor{
        bool is_large;       //0:小，1:大
        bool is_red;
        std::array<cv::Point2f, 4> points;
        cv::Mat rvec;
        cv::Mat tvec;
        double  mean_err;
    };

    // 一段 HSV 阈值：{下界 (H,S,V), 上界 (H,S,V)}
    using HsvRange = std::pair<cv::Scalar, cv::Scalar>;

    //相机内参回调函数
    void cameraInfoCallBack(const sensor_msgs::CameraInfoConstPtr &msg){
        //ROS_INFO("b_x=%d", msg->binning_x);
        if(msg->height == 0 || msg->width == 0 || msg->K[0] <= 0){
            ROS_WARN_THROTTLE(5.0, "invalid camera_info");
            return;
        }       //即使return了，camera_info_会缓存最新的

        //可以来个判断前后info是否一样来决定是否重建

        //K就是相机的内参矩阵
        K_ = (cv::Mat_<double>(3,3) <<
                msg->K[0], msg->K[1], msg->K[2],
                msg->K[3], msg->K[4], msg->K[5],
                msg->K[6], msg->K[7], msg->K[8]
        );

        //D就是畸变参数
        //.size返回的是int_t无符号
        //D_ 是一个 1×n 的 double 行向量
        D_  = cv::Mat(1,static_cast<int>(msg->D.size()),CV_64F);
         for(size_t i=0; i < msg->D.size(); ++i){
            D_.at<double>(0,static_cast<int>(i)) = msg->D[i];
         }
        camera_info_ = msg;

    //     //test
    //      ROS_INFO("camera: %ux%u fx=%.2f fy=%.2f cx=%.2f cy=%.2f D=%zu frame=%s",
    //          msg->width, msg->height, K_.at<double>(0, 0), K_.at<double>(1, 1),
    //          K_.at<double>(0, 2), K_.at<double>(1, 2), msg->D.size(),
    //          msg->header.frame_id.c_str());
     }

    void imageRawCallBack(const sensor_msgs::ImageConstPtr &msg){
        const ros::WallTime t_begin = ros::WallTime::now();

        if(!camera_info_){
            ROS_WARN("null");
            return;
        }

        // //test
        ROS_INFO("transporting susscessfully");
        //ROS_INFO("%s",msg->encoding.c_str());

        if(msg->data.empty()) return;
        if(msg->header.stamp.isZero()){
            ROS_WARN_THROTTLE(5.0, "image stamp is zero, drop frame");      //节流
            return;
        }

        //msg->cv::Mat
        // bgr8 与消息 encoding 一致时 toCvShare 不拷贝；
        // 返回的 Mat 引用消息 buffer，只读，后面要画图必须 clone
        cv_bridge::CvImageConstPtr cv_ptr;
        try{
            cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
        }
        catch(const cv_bridge::Exception& e){
            ROS_ERROR_STREAM_THROTTLE(2.0, "cv_bridge: " << e.what());
            return;
        }
        const cv::Mat& bgr = cv_ptr->image;

        debug_ = bgr.clone();

        std::vector<armor> armors_;      // 两条分支共用，最终都填到这里

        //=====装甲板识别=====
        if(nn_mode_){

            // TODO: 神经网络推理，向 armors_ 里填充结果
            cv::Mat tvec, rvec;
            double mean_err;
            for(const auto& a : nn_.detect(bgr)){
                if(pnp(a.corners, a.is_large, last_tf_rvec_, last_tf_tvec_, have_last_tf_pose_, &rvec, &tvec,&mean_err)){
                     for (int k = 0; k < 4; ++k) {
                        cv::line(debug_, a.corners[k], a.corners[(k + 1) % 4],
                        cv::Scalar(0, 0, 255), 2);            // 红框
                    }
                    armors_.push_back({a.is_large, static_cast<bool>(a.color), a.corners, rvec, tvec, mean_err});
                }
            }

        }
        else{
        //传统识别
        //HSV
        cv::cvtColor(debug_,image_hsv_,cv::COLOR_BGR2HSV);

        //此处识别红色，不过灯条中间已经到橙色甚至黄色，地板倒影也有干扰
        // cv::inRange(image_hsv_,cv::Scalar(0, 100, 200),cv::Scalar(34, 255, 255),mask1_);
        // cv::inRange(image_hsv_,cv::Scalar(170, 100, 200),cv::Scalar(179, 255, 255),mask2_);
        // cv::bitwise_or(mask1_, mask2_, mask_);

        //扩增识别蓝色红色
        bool is_red = false;
        FtDetecor::colorMask(image_hsv_, red_ranges_, mask1_);
        FtDetecor::colorMask(image_hsv_, blue_ranges_, mask2_);
        if(cv::countNonZero(mask1_) > cv::countNonZero(mask2_)){
            is_red = true;
            mask_ = mask1_;
        }
        else{
            is_red = false;
            mask_ = mask2_;
        }

            //====画灯条轮廓====
        cv::findContours(mask_,contours_,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        //粗筛（不过视频挺好的，没什么干扰）
        //====要yaml，动态调参====
        int kept = 0;
        std::vector<LightBar> bars_;
        for(size_t i = 0; i < contours_.size(); ++i){
            ROS_INFO(" ");
            ROS_INFO("%ld",i);
            const auto& contour = contours_[i];
            //面积过滤
            const double area = cv::contourArea(contour);
            ROS_INFO("area: %lf", area);
            if(area < bar_min_area_) continue;

            //长宽高过滤，有比值，筛出细长的
            // const cv::Rect r = cv::boundingRect(contour);
            // if(r.width <= 0) continue;
            // const double ratio = static_cast<double>(r.height) / r.width;
            // if(r.height < 20 || ratio < 2.0) continue;
            //旋转矩形（不受倾斜影响）
            const cv::RotatedRect rr = cv::minAreaRect(contour);
            const float long_side  = std::max(rr.size.width,  rr.size.height);
            const float short_side = std::min(rr.size.height, rr.size.width);
            ROS_INFO("short_side: %f", short_side);
            ROS_INFO("long_side: %f", long_side);
            if (short_side < 1.0f) continue;      // 防除零，不可配置

            // 长边下限（0 = 关闭）
            if (bar_min_long_side_ > 0.0 && long_side < bar_min_long_side_) continue;

            // 长宽比上下限（0 = 关闭）
            const double ratio = static_cast<double>(long_side) / short_side;
            ROS_INFO("ratio: %f", ratio);
            if (bar_min_ratio_ > 0.0 && ratio < bar_min_ratio_) continue;
            if (bar_max_ratio_ > 0.0 && ratio > bar_max_ratio_) continue;

            // 填充率：排除 L 形、散点、锯齿（0 = 关闭）
            const double fill = area / static_cast<double>(long_side * short_side);
            ROS_INFO("fill: %f", fill);
            if (bar_min_fill_ > 0.0 && fill < bar_min_fill_) continue;

             //RotatedRect::angle 的语义在 OpenCV 版本间变过

            // int    idx    = 0;
            // float  maxlen = 0.0f;
            // for (int k = 0; k < 4; ++k) {
            //     const float len = std::hypot(p[(k + 1) % 4].x - p[k].x,
            //                          p[(k + 1) % 4].y - p[k].y);
            //     if (len > maxlen) { maxlen = len; idx = k; }
            // }
            // const float  dx   = p[(idx + 1) % 4].x - p[idx].x;
            // const float  dy   = p[(idx + 1) % 4].y - p[idx].y;
            // const double tilt = std::atan2(std::fabs(dx), std::fabs(dy)) * 180.0 / CV_PI;
            const float tilt = FtDetecor::barAngleDeg(rr);
            ROS_INFO("tilt: %f", tilt);
            float a = std::fabs(tilt);
            ROS_INFO("%f", a);
            ROS_INFO("%f", bar_max_tilt_);
            if (bar_max_tilt_ > 0.0 && (a > bar_max_tilt_)) continue;   // 0 = 关闭

            cv::Point2f p[4];       //向量
            rr.points(p);
            

            ++kept;
            //通过,存灯条
            ROS_INFO("1");
            bars_.push_back({rr, rr.center, long_side, short_side, barAngleDeg(rr)});
            
            //画图
            //cv::rectangle(debug_,r,cv::Scalar(0,255,0),2);      //绿色
            //只能用 cv::line 画，不能用 cv::rectangle：后者只接受轴对齐的 cv::Rect，画不出旋转框
            for(int k = 0; k < 4; ++k){
                cv::line(debug_, p[k], p[(k+1)%4], cv::Scalar(0,255,0),2);
            }
            //cv::drawContours(debug_, contours_, static_cast<int>(i), cv::Scalar(255, 0, 0), 1);     //蓝色
            char txt[64];
            std::snprintf(txt, sizeof(txt), "id=%ld", i);

            cv::putText(debug_, txt,
                        cv::Point(static_cast<int>(p[0].x) - 40, static_cast<int>(p[0].y) - 40),
                        cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 255, 255), 2);
        }
        //cv::drawContours(debug_, contours_, -1, cv::Scalar(255, 0, 0), 1);     //蓝色
        
        //====灯条配对====
        int id = 0;
        // std::vector<armor> armors_big;   // 每块装甲板的 4 角点（TL,TR,BR,BL）,定义1
        // std::vector<armor> armors_small;
        for(size_t i = 0; i < bars_.size(); ++i){
            for(size_t j = i + 1; j < bars_.size(); ++j){

                ROS_INFO(" ");
                ROS_INFO("%ld %ld",i, j);

                const auto& a = bars_[i];
                const auto& b = bars_[j];
            

                float avg_len = (a.length + b.length) * 0.5f;

                //高度差(长边)
                float h_diff = std::abs(a.length - b.length) / avg_len;
                ROS_INFO("h_diff: %f", h_diff);
                if (pair_max_h_diff_ > 0.0 && h_diff > pair_max_h_diff_) continue;

                //角度差
                float a_diff = std::abs(a.angle - b.angle);
                ROS_INFO("a_diff: %f", a_diff);
                if (pair_max_a_diff_ > 0.0 && a_diff > pair_max_a_diff_) continue;

                //中心高度差
                float dy = std::abs(a.center.y - b.center.y) / avg_len;
                ROS_INFO("dy: %f", dy);
                if (pair_max_dy_ > 0.0 && dy > pair_max_dy_) continue;

                //间距
                float gap = cv::norm(a.center - b.center);
                float gap_ratio = gap / avg_len;
                ROS_INFO("gap_ratio : %f", gap_ratio);
                if (pair_min_gap_ > 0.0 && gap_ratio < pair_min_gap_) continue;
                if (pair_max_gap_ > 0.0 && gap_ratio > pair_max_gap_) continue;

                //test
                //ROS_INFO("1");

                cv::Point2f pa[4],pb[4];
                a.rect.points(pa);
                b.rect.points(pb);

                std::vector<cv::Point2f> all(pa,pa+4);
                all.insert(all.end(), pb, pb + 4);

                std::vector<cv::Point2f> hull;
                cv::convexHull(all,hull);
                if(hull.size() < 4) continue;

                //ROS_INFO("2");

                // ---------- 6) 凸包 → 4 边形 ----------
                std::vector<cv::Point2f> quad;
                const double eps = pair_approx_eps_ * cv::arcLength(hull, true);
                cv::approxPolyDP(hull, quad, eps, true);
                if (quad.size() != 4) continue;

                //ROS_INFO("3");

                // ---------- 7) 排序成 TL, TR, BR, BL ----------
                const auto ordered = orderPointsByAngle(quad);
                if (ordered.size() != 4) continue;

                //ROS_INFO("4");

                // ---------- 8) 形状校验 ----------
                const float w = static_cast<float>(cv::norm(ordered[1] - ordered[0]));  // 上边长
                const float h = static_cast<float>(cv::norm(ordered[3] - ordered[0]));  // 左边长
                if (w < 1.0f || h < 1.0f) continue;

                const double ar = static_cast<double>(h) / w;      // 装甲板大致 1:1 ~ 1:2
                if (pair_min_ar_ > 0.0 && ar < pair_min_ar_) continue;
                if (pair_max_ar_ > 0.0 && ar > pair_max_ar_) continue;
                //初步观察ar0.3可以作为大小装甲板的阈值，但这个并不可靠，不过考核静态已经够用了，不过我怀疑动态误差会加大，其实可以来个，距离误差表
                const bool is_large = (ar > 0.3);

                // 按装甲板大小选物理点
                const std::vector<cv::Point3f>& obj_pts =
                        is_large ? object_points_big_ : object_points_small_;

                ROS_INFO("ar: %f",ar);

                //ROS_INFO("5");

                if (pair_min_area_ > 0.0 && cv::contourArea(ordered) < pair_min_area_) continue;


                // ---------- 9) 记录 + 画红框 ----------
                for (int k = 0; k < 4; ++k) {
                cv::line(debug_, ordered[k], ordered[(k + 1) % 4],
                     cv::Scalar(0, 0, 255), 2);            // 红框
                }
                const cv::Point2f ctr = (ordered[0] + ordered[1] + ordered[2] + ordered[3]) * 0.25f;
                cv::circle(debug_, ctr, 3, cv::Scalar(0, 255, 255), -1);   // 黄色中心点
                char txt[64];
                std::snprintf(txt, sizeof(txt), "id=%d big=%d", id, static_cast<int>(is_large));
                ++id;

                cv::putText(debug_, txt,
                            cv::Point(static_cast<int>(ctr.x) - 40, static_cast<int>(ctr.y) - 40),
                            cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0, 255, 255), 2);


                //====位姿解算与TF====
                std::vector<cv::Mat> rvecs;
                std::vector<cv::Mat> tvecs;
                const int solution_count = cv::solvePnPGeneric(
                    obj_pts, ordered, K_, D_, rvecs, tvecs,
                    false, cv::SOLVEPNP_IPPE);

                if (solution_count <= 0) {
                    ROS_WARN("solvePnPGeneric failed");
                    continue;
                }

                std::vector<double> errors(rvecs.size(), 0.0);
                double min_error = std::numeric_limits<double>::infinity();

                for (size_t k = 0; k < rvecs.size(); ++k) {
                    if (tvecs[k].at<double>(2) <= 0.0) {
                        errors[k] = std::numeric_limits<double>::infinity();
                        continue;
                    }

                    std::vector<cv::Point2f> projected;
                    cv::projectPoints(obj_pts, rvecs[k], tvecs[k], K_, D_, projected);

                    double sum_error = 0.0;
                    for (size_t i = 0; i < projected.size(); ++i) {
                        sum_error += cv::norm(projected[i] - ordered[i]);
                    }

                    errors[k] = sum_error / projected.size();
                    min_error = std::min(min_error, errors[k]);
                }

                int selected = -1;
                double best_continuity = std::numeric_limits<double>::infinity();

                for (size_t k = 0; k < rvecs.size(); ++k) {
                    if (!std::isfinite(errors[k]) || errors[k] > min_error + 0.5) {
                        continue;
                    }

                    if (!have_last_tf_pose_) {
                        selected = static_cast<int>(k);
                        break;
                    }

                    cv::Mat previous_rotation;
                    cv::Mat candidate_rotation;
                    cv::Rodrigues(last_tf_rvec_, previous_rotation);
                    cv::Rodrigues(rvecs[k], candidate_rotation);

                    cv::Mat relative_rotation =
                        previous_rotation.t() * candidate_rotation;
                    cv::Mat relative_rvec;
                    cv::Rodrigues(relative_rotation, relative_rvec);

                    const double angle_delta = cv::norm(relative_rvec);
                    const double dx = tvecs[k].at<double>(0) - last_tf_tvec_.at<double>(0);
                    const double dy = tvecs[k].at<double>(1) - last_tf_tvec_.at<double>(1);
                    const double dz = tvecs[k].at<double>(2) - last_tf_tvec_.at<double>(2);
                    const double position_delta = std::sqrt(dx*dx + dy*dy + dz*dz);

                    const double score =
                        position_delta * position_delta / (0.10 * 0.10) +
                        angle_delta * angle_delta / (0.15 * 0.15);

                    if (score < best_continuity) {
                        best_continuity = score;
                        selected = static_cast<int>(k);
                    }
                }

                if (selected < 0) {
                    continue;
                }

                cv::Mat rvec = rvecs[selected];
                cv::Mat tvec = tvecs[selected];
                const double mean_err = errors[selected];
                ROS_INFO_THROTTLE(1.0, "reproj: mean=%.2f px", mean_err);

                // 位姿不可信就丢弃（0 = 关闭）
                if (pair_max_reproj_ > 0.0 && mean_err > pair_max_reproj_) continue;

                armors_.push_back({is_large, is_red, {ordered[0], ordered[1], ordered[2], ordered[3]}, rvec, tvec, mean_err});

                // if(size == 0){
                //     armors_small.push_back({size, is_red, {ordered[0], ordered[1], ordered[2], ordered[3]}, rvec, tvec, mean_err});
                // }
                // else{
                //     armors_big.push_back({size, is_red, {ordered[0], ordered[1], ordered[2], ordered[3]}, rvec, tvec, mean_err});
                // }
            }
        }

        // /*一开始直接发布到tf，但tf并不适合表达动态变化的，所以我决定用MarkerArray
        //  *但我依然会采用最最优目标，不过这是为了更好预测
        // */
        // visualization_msgs::MarkerArray arr;

        }   // else：传统识别分支结束

        FtDetecor::publishDetections(armors_, msg->header);
        FtDetecor::publishTfMsg(armors_, msg, 0);


        //=====发布图像=====
        // if (zoom_ != 1.0) {
        //     cv::resize(debug_, out_img_, cv::Size(), zoom_, zoom_,
        //        cv::INTER_NEAREST);     // ← 关键：最近邻，像素边界锐利
        // } else {
        //     out_img_ = debug_;
        // }
        cv_bridge::CvImage out(msg->header,sensor_msgs::image_encodings::BGR8,debug_);
        cv_bridge::CvImage mask_out(msg->header,sensor_msgs::image_encodings::MONO8,mask_);
        image_debug_.publish(out.toImageMsg());
        mask_pub_.publish(mask_out.toImageMsg());

        // 处理耗时（墙钟） + pipeline 延迟（模拟时钟：图像 stamp → 现在）
        recordStat((ros::WallTime::now() - t_begin).toSec() * 1000.0,
                   (ros::Time::now() - msg->header.stamp).toSec() * 1000.0);

        // test
        // cv::imshow("1",bgr);
        // cv::waitKey(1);
    }

    //HSV掩膜函数
    static void colorMask(const cv::Mat& hsv, const std::vector<HsvRange>& ranges, cv::Mat& mask){
        cv::Mat temp;
        mask.create(hsv.size(), CV_8UC1);
        mask.setTo(0);
        for(const auto& r : ranges){
            cv::inRange(hsv, r.first, r.second, temp);
            cv::bitwise_or(mask, temp, mask);
        }
    }

    // 下界 > 上界会让掩膜恒为空 → 自动交换并告警
    static void fixRange(HsvRange& r, const std::string& tag)
    {
        for (int i = 0; i < 3; ++i) {
            if (r.first[i] > r.second[i]) {
                ROS_WARN("HSV 参数 %s 第 %d 通道：下界 %.0f > 上界 %.0f，已自动交换",
                         tag.c_str(), i, r.first[i], r.second[i]);
                std::swap(r.first[i], r.second[i]);
            }
        }
    }

    // 读一段完整的 HSV 阈值：prefix 形如 "blue"，对应 blue_h_lo / blue_s_lo / ... 共 6 个 key
    void loadRange(const std::string& prefix,
                   const cv::Scalar& def_lo,
                   const cv::Scalar& def_hi,
                   HsvRange& out)
    {
        auto g = [&](const char* suffix, double def) {
            return pnh_.param<double>(prefix + suffix, def);
        };

        out.first  = cv::Scalar(g("_h_lo", def_lo[0]), g("_s_lo", def_lo[1]), g("_v_lo", def_lo[2]));
        out.second = cv::Scalar(g("_h_hi", def_hi[0]), g("_s_hi", def_hi[1]), g("_v_hi", def_hi[2]));

        fixRange(out, prefix);

        // 范围校验（H 只有 0~179，S/V 只有 0~255）
        if (out.first[0] < 0.0 || out.second[0] > 179.0) {
            ROS_WARN("HSV 参数 %s 的 H 超出 0~179，OpenCV 会截断", prefix.c_str());
        }
        if (out.second[1] > 255.0 || out.second[2] > 255.0) {
            ROS_WARN("HSV 参数 %s 的 S/V 超出 0~255，OpenCV 会截断", prefix.c_str());
        }
    }

    // 读取全部 HSV 阈值；参数未提供时使用内置默认值（与原硬编码一致）
    // 红色：H 必须分两段（HSV 色环绕环），S/V 两段共用同一套阈值
    // verbose=false 时静默（启动阶段由 dynconf 回调统一打印）
    void loadColorConfig(bool verbose = true)
    {
        red_ranges_.clear();
        blue_ranges_.clear();

        // ---------- 红色：S / V 两段共用 ----------
        const double red_s_lo = pnh_.param<double>("red_s_lo", 100.0);
        const double red_s_hi = pnh_.param<double>("red_s_hi", 255.0);
        const double red_v_lo = pnh_.param<double>("red_v_lo", 200.0);
        const double red_v_hi = pnh_.param<double>("red_v_hi", 255.0);

        red_ranges_.resize(2);

        // 第 1 段：H 绕环低端（0 附近）
        red_ranges_[0].first  = cv::Scalar(pnh_.param<double>("red1_h_lo",   0.0), red_s_lo, red_v_lo);
        red_ranges_[0].second = cv::Scalar(pnh_.param<double>("red1_h_hi",  34.0), red_s_hi, red_v_hi);
        fixRange(red_ranges_[0], "red1");

        // 第 2 段：H 绕环高端（179 附近）
        red_ranges_[1].first  = cv::Scalar(pnh_.param<double>("red2_h_lo", 170.0), red_s_lo, red_v_lo);
        red_ranges_[1].second = cv::Scalar(pnh_.param<double>("red2_h_hi", 179.0), red_s_hi, red_v_hi);
        fixRange(red_ranges_[1], "red2");

        // ---------- 蓝色：单段，完整 6 个 key ----------
        blue_ranges_.resize(1);
        loadRange("blue", cv::Scalar(100, 120, 80), cv::Scalar(140, 255, 255), blue_ranges_[0]);

        if (!verbose) return;

        ROS_INFO("HSV red S/V (共用): S %.0f~%.0f  V %.0f~%.0f",
                 red_s_lo, red_s_hi, red_v_lo, red_v_hi);
        for (size_t i = 0; i < red_ranges_.size(); ++i) {
            const auto& r = red_ranges_[i];
            ROS_INFO("HSV red%zu : (%.0f,%.0f,%.0f) ~ (%.0f,%.0f,%.0f)",
                     i + 1,
                     r.first[0],  r.first[1],  r.first[2],
                     r.second[0], r.second[1], r.second[2]);
        }
        for (size_t i = 0; i < blue_ranges_.size(); ++i) {
            const auto& r = blue_ranges_[i];
            ROS_INFO("HSV blue%zu: (%.0f,%.0f,%.0f) ~ (%.0f,%.0f,%.0f)",
                     i + 1,
                     r.first[0],  r.first[1],  r.first[2],
                     r.second[0], r.second[1], r.second[2]);
        }
    }

    // 读取灯条粗筛阈值；0 表示关闭该项检查（与旧的注释状态等价）
    void loadBarFilterConfig(bool verbose = true)
    {
        bar_min_area_      = pnh_.param<double>("bar_min_area",      10.0);
        bar_max_tilt_      = pnh_.param<double>("bar_max_tilt",      40.0);
        bar_min_long_side_ = pnh_.param<double>("bar_min_long_side",  0.0);
        bar_min_ratio_     = pnh_.param<double>("bar_min_ratio",      0.0);
        bar_max_ratio_     = pnh_.param<double>("bar_max_ratio",      0.0);
        bar_min_fill_      = pnh_.param<double>("bar_min_fill",       0.0);

        if (!verbose) return;

        ROS_INFO("bar filter: area>=%.1f  tilt<=%.1f  long>=%.1f  ratio=[%.2f,%.2f]  fill>=%.2f  (0=off)",
                 bar_min_area_, bar_max_tilt_, bar_min_long_side_,
                 bar_min_ratio_, bar_max_ratio_, bar_min_fill_);
    }

    // dynamic_reconfigure 回调：HSV / 粗筛 / 配对参数统一在这里生效
    void onDynParams(const ft_detector::detectorConfig& cfg, uint32_t /*level*/)
    {
        // ---------- HSV ----------
        // 红色：H 两段各自独立，S/V 两段共用同一套
        red_ranges_.resize(2);
        red_ranges_[0].first  = cv::Scalar(cfg.red1_h_lo, cfg.red_s_lo, cfg.red_v_lo);
        red_ranges_[0].second = cv::Scalar(cfg.red1_h_hi, cfg.red_s_hi, cfg.red_v_hi);

        red_ranges_[1].first  = cv::Scalar(cfg.red2_h_lo, cfg.red_s_lo, cfg.red_v_lo);
        red_ranges_[1].second = cv::Scalar(cfg.red2_h_hi, cfg.red_s_hi, cfg.red_v_hi);

        blue_ranges_.resize(1);
        blue_ranges_[0].first  = cv::Scalar(cfg.blue_h_lo, cfg.blue_s_lo, cfg.blue_v_lo);
        blue_ranges_[0].second = cv::Scalar(cfg.blue_h_hi, cfg.blue_s_hi, cfg.blue_v_hi);

        // 上下界写反会让掩膜恒为空
        auto chk = [](const cv::Scalar& lo, const cv::Scalar& hi, const char* tag) {
            for (int i = 0; i < 3; ++i)
                if (lo[i] > hi[i])
                    ROS_WARN("%s 第 %d 通道 下界 %.0f > 上界 %.0f —— 掩膜将为空",
                             tag, i, lo[i], hi[i]);
        };
        chk(red_ranges_[0].first, red_ranges_[0].second, "red1");
        chk(red_ranges_[1].first, red_ranges_[1].second, "red2");
        chk(blue_ranges_[0].first, blue_ranges_[0].second, "blue");

        // ---------- 灯条粗筛 ----------
        bar_min_area_ = cfg.bar_min_area;

        // ---------- 灯条配对 ----------
        pair_max_h_diff_ = cfg.max_height_diff;
        pair_max_a_diff_ = cfg.max_angle_diff;
        pair_max_dy_     = cfg.max_dy;
        pair_min_gap_    = cfg.min_gap_ratio;
        pair_max_gap_    = cfg.max_gap_ratio;
        pair_min_ar_     = cfg.min_armor_ar;
        pair_max_ar_     = cfg.max_armor_ar;
        pair_min_area_   = cfg.min_armor_area;
        pair_approx_eps_ = cfg.approx_eps_ratio;
        pair_max_reproj_ = cfg.max_reproj_err;

        ROS_INFO("cfg | red1:(%.0f,%.0f,%.0f)~(%.0f,%.0f,%.0f) "
                 "red2:(%.0f,%.0f,%.0f)~(%.0f,%.0f,%.0f) "
                 "blue:(%.0f,%.0f,%.0f)~(%.0f,%.0f,%.0f) | bar_area>=%.0f | "
                 "pair h<=%.2f a<=%.1f dy<=%.2f gap=[%.2f,%.2f] ar=[%.2f,%.2f] area>=%.0f eps=%.3f reproj<=%.1f",
                 red_ranges_[0].first[0],  red_ranges_[0].first[1],  red_ranges_[0].first[2],
                 red_ranges_[0].second[0], red_ranges_[0].second[1], red_ranges_[0].second[2],
                 red_ranges_[1].first[0],  red_ranges_[1].first[1],  red_ranges_[1].first[2],
                 red_ranges_[1].second[0], red_ranges_[1].second[1], red_ranges_[1].second[2],
                 blue_ranges_[0].first[0],  blue_ranges_[0].first[1],  blue_ranges_[0].first[2],
                 blue_ranges_[0].second[0], blue_ranges_[0].second[1], blue_ranges_[0].second[2],
                 bar_min_area_,
                 pair_max_h_diff_, pair_max_a_diff_, pair_max_dy_,
                 pair_min_gap_, pair_max_gap_,
                 pair_min_ar_, pair_max_ar_,
                 pair_min_area_, pair_approx_eps_, pair_max_reproj_);
    }

    //返回的是竖直夹角
    float barAngleDeg(const cv::RotatedRect& rr) {
        cv::Point2f p[4];
        rr.points(p);

        float best = 0.f, max_len = -1.f;
        for (int i = 0; i < 4; ++i) {
        cv::Point2f d = p[(i + 1) % 4] - p[i];
        float l = std::hypot(d.x, d.y);
        if (l > max_len) {
            max_len = l;
            best = std::atan2(d.y, d.x) * 180.f / static_cast<float>(CV_PI);
        }
        }
        while (best >= 90.f)  best -= 180.f;
        while (best < -90.f)  best += 180.f;
        if(best >= 0.f) return 90.f - best;
        if(best < 0.f)  return -90.f - best;
        return best;
        // return 90.f - std::fabs(best);
    }

    //返会排序好的点，左上 → 右上 → 右下 → 左下
    std::vector<cv::Point2f> orderPointsByAngle(std::vector<cv::Point2f> pts){
        if(pts.size() != 4) return {};

         // 用四点均值作为中心（比最小外接矩形中心更稳）
        cv::Point2f c(0.0f, 0.0f);
        for (const auto& p : pts) c += p;
        c *= 1.0f / static_cast<float>(pts.size());

        // 图像坐标 y 向下 → atan2 递增 = 视觉顺时针
        std::sort(pts.begin(), pts.end(), [c](const cv::Point2f& a, const cv::Point2f& b) {
            return std::atan2(a.y - c.y, a.x - c.x) < std::atan2(b.y - c.y, b.x - c.x);
        });

        // 旋转序列，让"最左上"的那个点排第一
        int start = 0;
        float best_s = pts[0].x + pts[0].y;
        for (int k = 1; k < 4; ++k) {
            const float s = pts[k].x + pts[k].y;
            if (s < best_s) { best_s = s; start = k; }
        }
        std::rotate(pts.begin(), pts.begin() + start, pts.end());
        return pts;             
    }

    void publishTfMsg(const std::vector<FtDetecor::armor>& armors, const sensor_msgs::ImageConstPtr &msg, const int& id){
        if(armors.empty()) return;

        // ---- 锁定：优先选与上一帧目标距离最近的（跟踪器同款最近邻关联）----
        const FtDetecor::armor* best = nullptr;
        if (have_last_tf_pose_) {
            double best_d2 = std::numeric_limits<double>::infinity();
            for (const auto& a : armors) {
                const double dx = a.tvec.at<double>(0) - last_tf_tvec_.at<double>(0);
                const double dy = a.tvec.at<double>(1) - last_tf_tvec_.at<double>(1);
                const double dz = a.tvec.at<double>(2) - last_tf_tvec_.at<double>(2);
                const double d2 = dx*dx + dy*dy + dz*dz;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = &a;
                }
            }
            // 最近的那块也超出去了，说明目标已经丢失，本次不锁定
            if (best && tf_assoc_gate_m_ > 0.0 &&
                best_d2 > tf_assoc_gate_m_ * tf_assoc_gate_m_) {
                best = nullptr;
            }
        }

        // ---- 没有历史 / 超出门限：退回"重投影误差最小" ----
        if (!best) {
            best = &(*std::min_element(armors.begin(), armors.end(),
                [](const FtDetecor::armor& A, const FtDetecor::armor& B) {
                    return A.mean_err < B.mean_err;
                }));
        }

        cv::Mat R;
        cv::Rodrigues(best->rvec, R);
        tf2::Matrix3x3 m(
                    R.at<double>(0,0), R.at<double>(0,1), R.at<double>(0,2),   // 第 0 行
                    R.at<double>(1,0), R.at<double>(1,1), R.at<double>(1,2),   // 第 1 行
                    R.at<double>(2,0), R.at<double>(2,1), R.at<double>(2,2)    // 第 2 行
                );

        tf2::Quaternion q;
        m.getRotation(q);
        q.normalize();

        // 四元数符号连续性（q 与 -q 等价，但会诱发 rviz 突然翻转）
        static tf2::Quaternion q_prev;
        if (q_prev.length2() > 0.5 && q.dot(q_prev) < 0.0)
            q = tf2::Quaternion(-q.x(), -q.y(), -q.z(), -q.w());
        q_prev = q;

        geometry_msgs::TransformStamped ts;
        ts.header            = msg->header;          // 时间戳 + frame_id 一起沿用
        ts.child_frame_id    = "armor_" + std::to_string(id);         // ★ 固定名字，不编号
        ts.transform.translation.x = best->tvec.at<double>(0);
        ts.transform.translation.y = best->tvec.at<double>(1);
        ts.transform.translation.z = best->tvec.at<double>(2);
        ts.transform.rotation      = tf2::toMsg(q);

        tf_broadcaster_.sendTransform(ts);
        last_tf_rvec_ = best->rvec.clone();
        last_tf_tvec_ = best->tvec.clone();
        have_last_tf_pose_ = true;
        

        //画坐标轴
        std::vector<cv::Point3f> axes = {
            {0, 0, 0}, {0.3f, 0, 0}, {0, 0.3f, 0}, {0, 0, 0.3f}
        };
        std::vector<cv::Point2f> proj;
        cv::projectPoints(axes, best->rvec, best->tvec, K_, D_, proj);

        cv::line(debug_, proj[0], proj[1], cv::Scalar(0, 0, 255), 2);   // X 红
        cv::line(debug_, proj[0], proj[2], cv::Scalar(0, 255, 0), 2);   // Y 绿
        cv::line(debug_, proj[0], proj[3], cv::Scalar(255, 0, 0), 2);   // Z 蓝
    }

    void publishDetections(const std::vector<armor>& armors, const std_msgs::Header& header){
        ft_detection::DetectionFrame frame;
        frame.header = header;

        int number = armors.size();
        ROS_WARN("%d",number);
        uint32_t next_id = 0;
        for (const auto& a : armors) {
            ft_detection::Detection d;
            d.id             = next_id++;          // ★ 唯一编号
            d.is_red         = a.is_red;
            d.is_large_armor = a.is_large;
            d.mean_err       = a.mean_err;

            d.pose.position.x = a.tvec.at<double>(0);
            d.pose.position.y = a.tvec.at<double>(1);
            d.pose.position.z = a.tvec.at<double>(2);

            cv::Mat R;
            cv::Rodrigues(a.rvec, R);
            tf2::Matrix3x3 m(R.at<double>(0,0), R.at<double>(0,1), R.at<double>(0,2),
                             R.at<double>(1,0), R.at<double>(1,1), R.at<double>(1,2),
                             R.at<double>(2,0), R.at<double>(2,1), R.at<double>(2,2));
            tf2::Quaternion q;
            m.getRotation(q);
            q.normalize();

            static tf2::Quaternion q_prev;
            if (q_prev.length2() > 0.5 && q.dot(q_prev) < 0.0)
                q = tf2::Quaternion(-q.x(), -q.y(), -q.z(), -q.w());
            q_prev = q;
            d.pose.orientation = tf2::toMsg(q);    // ★ 每块板子自己的姿态

            for (int k = 0; k < 4; ++k) {
                d.corners[k].x = a.points[k].x;
                d.corners[k].y = a.points[k].y;
                d.corners[k].z = 0.0f;
            }
            d.confidence = static_cast<float>(1.0 / (1.0 + a.mean_err));

            frame.detections.push_back(d);
        }


        det_pub_.publish(frame);      // ★ 每帧只发一次（空也要发，让下游知道目标消失）
    }

    // IPPE 多解选择
    // ordered   : 图像角点 TL,TR,BR,BL
    // is_large  : true 用大装甲板物理尺寸，false 用小装甲板
    // rvec_prev / tvec_prev / has_prev : 上一帧位姿，用于连续性判断（由调用方提供）
    // mean_err  : 可选输出，最优解的平均重投影误差（像素）
    bool pnp(const std::array<cv::Point2f,4>& ordered,
             bool is_large,
             const cv::Mat& rvec_prev,
             const cv::Mat& tvec_prev,
             bool has_prev,
             cv::Mat* rvec,
             cv::Mat* tvec,
             double* mean_err = nullptr)
    {
        // 按装甲板大小选物理点，否则小板的 tvec.z 会系统性偏大
        const std::vector<cv::Point3f>& obj_pts =
                is_large ? object_points_big_ : object_points_small_;

        std::vector<cv::Mat> rvecs;
        std::vector<cv::Mat> tvecs;
        const int solution_count = cv::solvePnPGeneric(
                    obj_pts, ordered, K_, D_, rvecs, tvecs,
                    false, cv::SOLVEPNP_IPPE);

        if (solution_count <= 0) {
                ROS_WARN_THROTTLE(1.0, "solvePnPGeneric failed");
                return false;
        }

        std::vector<double> errors(rvecs.size(), std::numeric_limits<double>::infinity());
        double min_error = std::numeric_limits<double>::infinity();

        for (size_t k = 0; k < rvecs.size(); ++k) {
            if (tvecs[k].at<double>(2) <= 0.0) continue;

            std::vector<cv::Point2f> projected;
            cv::projectPoints(obj_pts, rvecs[k], tvecs[k], K_, D_, projected);

            double sum_error = 0.0;
            for (size_t i = 0; i < projected.size(); ++i) {
                sum_error += cv::norm(projected[i] - ordered[i]);
            }

            errors[k] = sum_error / static_cast<double>(projected.size());
            min_error = std::min(min_error, errors[k]);
        }

        if (!std::isfinite(min_error)) return false;      // 没有任何有效解

        int selected = -1;
        double best_continuity = std::numeric_limits<double>::infinity();

        for (size_t k = 0; k < rvecs.size(); ++k) {
            if (!std::isfinite(errors[k]) || errors[k] > min_error + 0.5) {
                continue;
            }

            // 没有上一帧位姿：取重投影误差最小的那个
            if (!has_prev) {
                if (selected < 0 || errors[k] < errors[selected]) {
                    selected = static_cast<int>(k);
                }
                continue;
            }

            cv::Mat previous_rotation;
            cv::Mat candidate_rotation;
            cv::Rodrigues(rvec_prev, previous_rotation);
            cv::Rodrigues(rvecs[k], candidate_rotation);

            cv::Mat relative_rotation =
                        previous_rotation.t() * candidate_rotation;
            cv::Mat relative_rvec;
            cv::Rodrigues(relative_rotation, relative_rvec);

            const double angle_delta = cv::norm(relative_rvec);
            const double dx = tvecs[k].at<double>(0) - tvec_prev.at<double>(0);
            const double dy = tvecs[k].at<double>(1) - tvec_prev.at<double>(1);
            const double dz = tvecs[k].at<double>(2) - tvec_prev.at<double>(2);
            const double position_delta = std::sqrt(dx*dx + dy*dy + dz*dz);

            const double score =
                        position_delta * position_delta / (0.10 * 0.10) +
                        angle_delta * angle_delta / (0.15 * 0.15);

            if (score < best_continuity) {
                        best_continuity = score;
                        selected = static_cast<int>(k);
            }
        }

        if (selected < 0) {
            return false;
        }

        const double err = errors[selected];
        // 位姿不可信就丢弃（0 = 关闭）—— 先校验，再写输出
        if (pair_max_reproj_ > 0.0 && err > pair_max_reproj_) return false;

        *rvec = rvecs[selected].clone();
        *tvec = tvecs[selected].clone();
        if (mean_err) *mean_err = err;

        ROS_INFO_THROTTLE(1.0, "reproj: mean=%.2f px", err);
        return true;
    }



    ros::NodeHandle nh_, pnh_;
    image_transport::ImageTransport it_;
    image_transport::Subscriber image_sub_;
    image_transport::Publisher image_debug_;
    image_transport::Publisher mask_pub_;
    ros::Subscriber camera_info_sub;

    std::string image_topic_, camera_info_topic_, transport_, debug_topic_;
    uint32_t queue_size_;

    sensor_msgs::CameraInfoConstPtr camera_info_;

    //====imageRawCallBack====
    cv::Mat K_,D_;
    cv::Mat debug_;
        //=====装甲板识别=====
    std::vector<HsvRange> red_ranges_, blue_ranges_;
    cv::Mat image_hsv_,mask_;
    cv::Mat mask1_,mask2_;
    //画灯条轮廓
    std::vector<std::vector<cv::Point>> contours_;
    //存放筛选后的灯条
    struct LightBar {
        cv::RotatedRect rect;
        cv::Point2f    center;
        float          length;
        float          width;
        float          angle;
    };

    //=====灯条粗筛阈值（0 = 关闭该项）=====
    double bar_min_area_, bar_max_tilt_;
    double bar_min_long_side_, bar_min_ratio_, bar_max_ratio_, bar_min_fill_;

    //=====dynamic_reconfigure 服务端=====
    typedef dynamic_reconfigure::Server<ft_detector::detectorConfig> DrServer;
    boost::shared_ptr<DrServer> dr_srv_;

    //=====灯条配对参数（0 = 关闭该项）=====
    double pair_max_h_diff_, pair_max_a_diff_, pair_max_dy_;
    double pair_min_gap_, pair_max_gap_;
    double pair_min_ar_, pair_max_ar_;
    double pair_min_area_, pair_approx_eps_, pair_max_reproj_;

    //装甲板实际大小，单位：米
    float w_big_;
    float h_big_;
    float w_small_;
    float h_small_;
    //物理点
    std::vector<cv::Point3f> object_points_big_;
    std::vector<cv::Point3f> object_points_small_;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
    cv::Mat last_tf_rvec_, last_tf_tvec_;
    bool have_last_tf_pose_ = false;
    double tf_assoc_gate_m_;    // 锁定门限，米（0 = 只按重投影误差选）

    ros::Publisher marker_pub_;
    ros::Publisher det_pub_;
    
    // //放大
    // double zoom_;
    // cv::Mat out_img_;    //没效果，数字大还会卡，待查

    bool nn_mode_;
    NnDetector nn_;
    float color_thr_        ;
    float num_thr_          ;
    float score_thr_        ;  // 总分是 color×number 乘积，下限 = 0.3*0.3
    float nms_iou_          ;  // 去重 IoU 阈值
    float large_aspect_thr_ ;

    // ===== 单帧耗时统计（滑窗 300 帧，每 2 秒打印一次）=====
    std::deque<double> proc_buf_, delay_buf_;
    ros::WallTime stat_t_ = ros::WallTime::now();

    void recordStat(double proc_ms, double delay_ms)
    {
        proc_buf_.push_back(proc_ms);
        delay_buf_.push_back(delay_ms);
        while (proc_buf_.size() > 300) { proc_buf_.pop_front(); delay_buf_.pop_front(); }

        if ((ros::WallTime::now() - stat_t_).toSec() < 2.0) return;
        stat_t_ = ros::WallTime::now();

        std::deque<double> sorted(proc_buf_);
        std::sort(sorted.begin(), sorted.end());

        double psum = 0.0, dsum = 0.0;
        for (double x : proc_buf_)  psum += x;
        for (double x : delay_buf_) dsum += x;

        const size_t n = sorted.size();
        const size_t i95 = std::min(n - 1, static_cast<size_t>(0.95 * static_cast<double>(n)));

        ROS_INFO("[stat] proc mean=%.2f P95=%.2f max=%.2f ms | delay mean=%.1f ms | n=%zu",
                 psum / n, sorted[i95], sorted.back(), dsum / n, n);
    }
};

int main(int argc, char** argv){
    ros::init(argc, argv, "ft_detector");
    FtDetecor node;
    ros::spin();
    return 0;
}