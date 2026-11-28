#include  <ros/ros.h>
#include <ft_detection/Detection.h>
#include <ft_detection/DetectionFrame.h>
#include <ft_tracker/Track.h>
#include <geometry_msgs/Point.h>
#include <cmath>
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
    

    void detectionMsgCallBack(const ft_detection::DetectionFrameConstPtr &msg){
        // if(msg->detections.size() > 1){
        //     const auto best = std::min_element(msg->detections.begin(), msg->detections.end(),
        //         [](const ft_detection::Detection& A, const ft_detection::Detection& B) { return A.mean_err < B.mean_err; });
        //     if(msg_before_.is_red )
        // }

        //丢帧处理
        if(msg->detections.empty()){
            ++lost_count_;
            if(lost_count_ > 20){
                init_sign_ = false;
                lost_count_ = 0;
            }
        }
        // ① 首帧：初始化
        if(init_sign_ == false ){
            ROS_INFO("2");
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
            kf_.errorCovPost.at<double>(3,3) = 100.0;      // 速度很不确定
            kf_.errorCovPost.at<double>(4,4) = 100.0;
            kf_.errorCovPost.at<double>(5,5) = 100.0;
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
        int best_idx = -1; double best_d2 = 1e18;
        const double gate2 = assoc_gate_m_ * assoc_gate_m_;
        if(!msg->detections.empty()){
            for(size_t i = 0; i < msg->detections.size(); i++){
                double tx = msg->detections[i].pose.position.x - predicted_.pose.position.x;
                double ty = msg->detections[i].pose.position.y - predicted_.pose.position.y;
                double tz = msg->detections[i].pose.position.z - predicted_.pose.position.z;
                const double d2 = tx*tx + ty*ty + tz*tz;
                if(d2 < gate2 && d2 < best_d2){
                    best_d2 = d2;
                    best_idx = static_cast<int>(i);
                }
            }
        }

        // 修正 
        const bool matched = (best_idx >= 0);
        if(matched){
            locked_ = msg->detections[best_idx];
            cv::Mat z_mat = (cv::Mat_<double>(3, 1) << locked_.pose.position.x, 
                                                       locked_.pose.position.y,
                                                       locked_.pose.position.z);
            kf_.correct(z_mat);   // 修正 
            lost_count_ = 0;
        }
        else{
            ++lost_count_;
        }

        const cv::Mat& x = matched ? kf_.statePost : kf_.statePre;
        cv::Vec3d p(x.ptr<double>(0));
        cv::Vec3d v(x.ptr<double>(3));

        cv::Vec3d p_lead = p + v * T_;   // T 默认 0.1 s
        predicted_.pose.position.x = p_lead[0];
        predicted_.pose.position.y = p_lead[1];
        predicted_.pose.position.z = p_lead[2];
        //geometry_msgs::Point speed_3D = Fttracker::speed(locked.pose, before_.pose, dt_s);
        before_ = locked_;

        //====Rsiz====
        publishMarker(msg->header, predicted_.pose.position);
        publishTrack(msg->header, p, v, matched);
        ROS_INFO("1");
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

