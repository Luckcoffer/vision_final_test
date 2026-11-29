#include  <ros/ros.h>
#include <ft_detection/Detection.h>
#include <ft_detection/DetectionFrame.h>
#include <ft_tracker/Track.h>
#include <geometry_msgs/Point.h>
#include <cmath>
#include <deque>
#include <algorithm>
#include <opencv2/video/tracking.hpp>
#include <visualization_msgs/Marker.h>

class Fttracker
{
public:
    Fttracker() : nh_(){
        detection_sub_ = nh_.subscribe("/ft/detections", 10, &Fttracker::detectionMsgCallBack,this);
        marker_pub_ = nh_.advertise<visualization_msgs::Marker>("ft/debug/marker",10);
        track_pub_ = nh_.advertise<ft_tracker::Track>("/ft/track", 10);

        T_ = nh_.param<double>("T",0.1);
        R_ = nh_.param<double>("R",0.02);
        Q_ = nh_.param<double>("Q", 1.0);
        assoc_gate_m_ = nh_.param<double>("assoc_gate_m", 0.3);

        v_init_var_        = nh_.param<double>("v_init_var",        4.0);
        innovation_gate_   = nh_.param<double>("innovation_gate",   9.0);
        vmax_              = nh_.param<double>("vmax",              6.0);
        lost_reset_frames_ = nh_.param<int>   ("lost_reset_frames", 3);

        ROS_INFO("tracker cfg: T=%.2f R=%.3f Q=%.2f gate=%.2f | v_init_var=%.1f innov_gate=%.1f vmax=%.1f lost_reset=%d",
                 T_, R_, Q_, assoc_gate_m_, v_init_var_, innovation_gate_, vmax_, lost_reset_frames_);

        last_stamp_.init();
        kf_.init(6, 3, 0, CV_64F);
        // H：只观测 x, y, z
        kf_.measurementMatrix = (cv::Mat_<double>(3, 6) <<
                                    1, 0, 0, 0, 0, 0,
                                    0, 1, 0, 0, 0, 0,
                                    0, 0, 1, 0, 0, 0);

        // R：观测噪声，PnP 位置抖动约 2 cm → 0.02²
        cv::setIdentity(kf_.measurementNoiseCov, cv::Scalar::all(R_*R_));

        // P：初始不确定度，速度给大一点
        cv::setIdentity(kf_.errorCovPost, cv::Scalar::all(1.0));

        // // 初始状态：第一帧观测，速度先给 0
        // kf_.statePost = (cv::Mat_<double>(6, 1) <<
        //             z[0], z[1], z[2], 0, 0, 0);

        tracking = false;
        init_sign_  = false; 
        lost_count_ = 0;
    }

private:
    ros::NodeHandle nh_;
    ros::Subscriber detection_sub_;
    ros::Time last_stamp_;
    ft_detection::Detection before_;
    ft_detection::Detection predicted_;
    ft_detection::Detection locked_;
    cv::KalmanFilter kf_;
    bool tracking;
    double T_,R_,Q_;   //单位：米
    bool init_sign_;
    double assoc_gate_m_;
    ros::Publisher marker_pub_;
    ros::Publisher track_pub_;
    int lost_count_ ;
    double v_init_var_;         // 速度初始方差
    double innovation_gate_;    // 新息检验阈值（马氏距离²）
    double vmax_;               // 速度上限 m/s
    int    lost_reset_frames_;  // 连续失配多少帧后重新初始化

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

        ROS_INFO("[stat] proc mean=%.3f P95=%.3f max=%.3f ms | delay mean=%.1f ms | n=%zu",
                 psum / n, sorted[i95], sorted.back(), dsum / n, n);
    }
    

    void detectionMsgCallBack(const ft_detection::DetectionFrameConstPtr &msg){
        const ros::WallTime t_begin = ros::WallTime::now();

        // if(msg->detections.size() > 1){
        //     const auto best = std::min_element(msg->detections.begin(), msg->detections.end(),
        //         [](const ft_detection::Detection& A, const ft_detection::Detection& B) { return A.mean_err < B.mean_err; });
        //     if(msg_before_.is_red )
        // }

        //丢帧处理
        if(msg->detections.empty()){
            ++lost_count_;
            if(lost_count_ > lost_reset_frames_){
                init_sign_ = false;
                lost_count_ = 0;
            }
        }
        // ① 首帧：初始化
        if(init_sign_ == false ){
            if(msg->detections.empty()) return;
            const auto best = std::min_element(msg->detections.begin(), msg->detections.end(),
                [](const ft_detection::Detection& A, const ft_detection::Detection& B) { return A.mean_err < B.mean_err; });
            locked_ = *best;
            kf_.statePost = (cv::Mat_<double>(6,1) <<
                     locked_.pose.position.x,
                     locked_.pose.position.y,
                     locked_.pose.position.z,
                     0, 0, 0);                     // 速度先给 0
            cv::setIdentity(kf_.errorCovPost, cv::Scalar::all(1.0));
            kf_.errorCovPost.at<double>(3,3) = v_init_var_;      // 速度不确定度
            kf_.errorCovPost.at<double>(4,4) = v_init_var_;
            kf_.errorCovPost.at<double>(5,5) = v_init_var_;
            init_sign_ = true;
            last_stamp_ = msg->header.stamp;
            predicted_ = locked_;
            publishMarker(msg->header, locked_.pose.position);

            const cv::Vec3d p0(locked_.pose.position.x,
                               locked_.pose.position.y,
                               locked_.pose.position.z);
            publishTrack(msg->header, p0, cv::Vec3d(0.0, 0.0, 0.0), true);

            return; //首帧只初始化，不做预测
        }

        //预测
        ros::Duration dt = msg->header.stamp - last_stamp_;
        last_stamp_ = msg->header.stamp;
        double dt_s = dt.toSec();
        if (dt_s <= 1e-6 || dt_s > 1.0) return;      // 首帧 / 时间倒流 / 断帧,保护
        kf_.transitionMatrix = (cv::Mat_<double>(6, 6) <<
                                            1,0,0,dt_s,0,0,
                                            0,1,0,0,dt_s,0,
                                            0,0,1,0,0,dt_s,
                                            0,0,0,1,0,0,
                                            0,0,0,0,1,0,
                                            0,0,0,0,0,1);
        Fttracker::setQ(dt_s);
        kf_.predict();

        //锁定
        // 关联参考：predict 之后的当前时刻估计（不能用 predicted_，它超前 T_ 秒）
        const double* xp = kf_.statePre.ptr<double>(0);
        const double px = xp[0];
        const double py = xp[1];
        const double pz = xp[2];

        int best_idx = -1; double best_d2 = 1e18;
        const double gate2 = assoc_gate_m_ * assoc_gate_m_;
        if(!msg->detections.empty()){
            for(size_t i = 0; i < msg->detections.size(); i++){
                ROS_INFO("%ld", i);
                double tx = msg->detections[i].pose.position.x - px;
                double ty = msg->detections[i].pose.position.y - py;
                double tz = msg->detections[i].pose.position.z - pz;
                const double d2 = tx*tx + ty*ty + tz*tz;
                if(d2 < gate2 && d2 < best_d2){
                    best_d2 = d2;
                    best_idx = static_cast<int>(i);
                }
            }
        }

        // 修正 
        bool matched = (best_idx >= 0);
        if(matched){
            const ft_detection::Detection& cand = msg->detections[best_idx];
            cv::Mat z_mat = (cv::Mat_<double>(3, 1) << cand.pose.position.x,
                                                       cand.pose.position.y,
                                                       cand.pose.position.z);

            // 新息检验：离群观测不参与修正，避免一步把状态拉飞
            if (innovation_gate_ > 0.0) {
                const cv::Mat y  = z_mat - kf_.statePre.rowRange(0, 3);          // 残差 3x1
                const cv::Mat S  = kf_.errorCovPre(cv::Rect(0, 0, 3, 3))
                                 + kf_.measurementNoiseCov;                      // 3x3
                const cv::Mat md2 = y.t() * S.inv() * y;                         // 1x1
                const double d2   = md2.at<double>(0, 0);
                if (d2 > innovation_gate_) {
                    ROS_WARN_THROTTLE(1.0, "新息超限 %.1f (>%.1f)，丢弃本次观测",
                                      d2, innovation_gate_);
                    matched = false;
                }
            }

            if (matched) {
                locked_ = cand;
                kf_.correct(z_mat);   // 修正 
                lost_count_ = 0;
                ROS_INFO("locked x=%.4f y=%.4f z=%.4f", locked_.pose.position.x,
                                                        locked_.pose.position.y,
                                                        locked_.pose.position.z);
            }
        }
        else{
            ++lost_count_;
            // 长时间关联失败 → 放弃当前轨迹，等有检测时重新初始化
            if(lost_count_ > lost_reset_frames_){
                init_sign_ = false;
                lost_count_ = 0;
            }
        }

        cv::Mat& xs = matched ? kf_.statePost : kf_.statePre;

        // 速度物理限幅：防止发散后 predict 一路外推
        if (vmax_ > 0.0) {
            const double vx = xs.at<double>(3);
            const double vy = xs.at<double>(4);
            const double vz = xs.at<double>(5);
            const double vn = std::sqrt(vx*vx + vy*vy + vz*vz);
            ROS_INFO("v: %lf", vn);
            if (vn > vmax_) {
                ROS_WARN_THROTTLE(1.0, "速度超限 %.1f (>%.1f)，丢弃本次观测", vn, vmax_);
                const double k = vmax_ / vn;
                xs.at<double>(3) *= k;
                xs.at<double>(4) *= k;
                xs.at<double>(5) *= k;
            }
        }

        cv::Vec3d p(xs.ptr<double>(0));
        cv::Vec3d v(xs.ptr<double>(3));

        cv::Vec3d p_lead = p + v * T_;   // T 默认 0.1 s
        predicted_.pose.position.x = p_lead[0];
        predicted_.pose.position.y = p_lead[1];
        predicted_.pose.position.z = p_lead[2];
        //geometry_msgs::Point speed_3D = Fttracker::speed(locked.pose, before_.pose, dt_s);
        before_ = locked_;

        //====Rsiz====
        publishMarker(msg->header, predicted_.pose.position);
        publishTrack(msg->header, p, v, matched);
        ROS_INFO("pred x=%.4f y=%.4f z=%.4f", predicted_.pose.position.x,
                                              predicted_.pose.position.y,
                                              predicted_.pose.position.z);

        recordStat((ros::WallTime::now() - t_begin).toSec() * 1000.0,
                   (ros::Time::now() - msg->header.stamp).toSec() * 1000.0);
    }

    //返回速度向量
    geometry_msgs::Point speed(const geometry_msgs::Pose &A, const geometry_msgs::Pose &B, double dt){
        double dx = A.position.x - B.position.x;
        double dy = A.position.y - B.position.y;
        double dz = A.position.z - B.position.z;
        geometry_msgs::Point speed;
        speed.x = dx/dt;
        speed.y = dy/dt;
        speed.z = dz/dt;
        return speed;
    }

    void setQ(double dt) {
        const double q = Q_;   // 加速度噪声 PSD，m²/s³

        cv::Mat Q = cv::Mat::zeros(6, 6, CV_64F);
        for (int i = 0; i < 3; ++i) {
            Q.at<double>(i, i)         = q * dt*dt*dt*dt / 4.0;
            Q.at<double>(i, i + 3)     = q * dt*dt*dt / 2.0;
            Q.at<double>(i + 3, i)     = q * dt*dt*dt / 2.0;
            Q.at<double>(i + 3, i + 3) = q * dt*dt;
        }
        kf_.processNoiseCov = Q;
    }

    void publishTrack(const std_msgs::Header& header,
                      const cv::Vec3d& position,
                      const cv::Vec3d& velocity,
                      bool matched)
    {
        ft_tracker::Track track;
        track.header   = header;
        track.id       = 0;              // 单目标，编号固定 0
        track.tracking = matched;

        track.position.x = position[0];
        track.position.y = position[1];
        track.position.z = position[2];

        track.velocity.x = velocity[0];
        track.velocity.y = velocity[1];
        track.velocity.z = velocity[2];

        track_pub_.publish(track);
    }

    void publishMarker(std_msgs::Header header, geometry_msgs::Point position){
        visualization_msgs::Marker m;
        m.header.stamp    = header.stamp;      // 用图像时间戳
        m.header.frame_id = header.frame_id;   // camera_optical_frame
        m.ns     = "ft_track";
        m.id     = 0;
        m.type   = visualization_msgs::Marker::SPHERE;
        m.action = visualization_msgs::Marker::ADD;

        m.pose.position.x = position.x;
        m.pose.position.y = position.y;
        m.pose.position.z = position.z;
        m.pose.orientation.w = 1.0;

        m.scale.x = m.scale.y = m.scale.z = 0.06;    // 直径 6 cm
        m.color.r = 1.0f;
        m.color.g = 0.2f;
        m.color.b = 0.2f;
        m.color.a = 0.8f;
        m.lifetime = ros::Duration(0.2);             // 0 表示永不过期

        marker_pub_.publish(m);
    }
};

int main(int argc, char** argv){
    ros::init(argc, argv, "ft_tracker");
    Fttracker node;
    ros::spin();
    return 0;
}

