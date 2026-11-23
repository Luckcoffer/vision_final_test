#include  <ros/ros.h>
#include <ft_detection/Detection.h>
#include <ft_detection/DetectionFrame.h>
#include <geometry_msgs/Point.h>
#include <cmath>
#include <opencv2/video/tracking.hpp>

class Fttracker
{
public:
    Fttracker() : nh_(){
        detection_sub_ = nh_.subscribe("/ft/detections", 10, &Fttracker::detectionMsgCallBack,this);

        T_ = nh_.param<double>("T",0.1);
        R_ = nh_.param<double>("R",0.02);
        Q_ = nh_.param<double>("Q", 1.0);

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
    }

private:
    ros::NodeHandle nh_;
    ros::Subscriber detection_sub_;
    ros::Time last_stamp_;
    ft_detection::Detection before_;
    ft_detection::Detection predicted_;
    cv::KalmanFilter kf_;
    bool tracking;
    double T_,R_,Q_;   //单位：米
    

    void detectionMsgCallBack(const ft_detection::DetectionFrameConstPtr &msg){
        // if(msg->detections.size() > 1){
        //     const auto best = std::min_element(msg->detections.begin(), msg->detections.end(),
        //         [](const ft_detection::Detection& A, const ft_detection::Detection& B) { return A.mean_err < B.mean_err; });
        //     if(msg_before_.is_red )
        // }

        ros::Duration dt = msg->header.stamp - last_stamp_;
        double dt_s = dt.toSec();
        ft_detection::Detection locked;
        kf_.transitionMatrix = (cv::Mat_<double>(6, 6) <<
                                            1,0,0,dt_s,0,0,
                                            0,1,0,0,dt_s,0,
                                            0,0,1,0,0,dt_s,
                                            0,0,0,1,0,0,
                                            0,0,0,0,1,0,
                                            0,0,0,0,0,1);
        Fttracker::setQ(dt_s);
        kf_.predict();
        //如果有可靠观测
        if(1){
            cv::Mat z_mat = (cv::Mat_<double>(3, 1) << locked.pose.position.x, 
                                                       locked.pose.position.y,
                                                       locked.pose.position.z);
            kf_.correct(z_mat);   // 修正
            tracking = true;
        }
        else{
            tracking = false;
        }
        cv::Vec3d p(kf_.statePost.at<double>(0),
            kf_.statePost.at<double>(1),
            kf_.statePost.at<double>(2));

        cv::Vec3d v(kf_.statePost.at<double>(3),
            kf_.statePost.at<double>(4),
            kf_.statePost.at<double>(5));

        cv::Vec3d p_lead = p + v * T_;   // T 默认 0.1 s
        geometry_msgs::Point speed_3D = Fttracker::speed(locked.pose, before_.pose, dt_s);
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
};

int main(int argc, char** argv){
    ros::init(argc, argv, "ft_tracker");
    Fttracker node;
    ros::spin();
    return 0;
}

