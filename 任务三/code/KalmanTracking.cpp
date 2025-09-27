/**
 * OpenCV卡尔曼滤波器实验 - 装甲板运动跟踪
 * 
 * 功能：
 * 1. 使用OpenCV内置的卡尔曼滤波器
 * 2. 4维状态量：(x, y, vx, vy)
 * 3. 2维观测量：(x, y)  
 * 4. 处理测量噪声和过程噪声
 * 5. 对比滤波前后的跟踪效果
 * 
 * 作者：GitHub Copilot
 * 日期：2024年9月13日
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <fstream>
#include <cmath>

// 运动数据结构
struct TrackingData {
    double time;
    cv::Point2f true_position;        // 真实位置
    cv::Point2f observed_position;    // 观测位置（带噪声）
    cv::Point2f kalman_position;      // 卡尔曼滤波估计位置
    cv::Point2f predicted_position;   // 卡尔曼预测位置
    cv::Point2f true_velocity;        // 真实速度
    cv::Point2f kalman_velocity;      // 卡尔曼估计速度
    double observation_error;         // 观测误差
    double kalman_error;              // 卡尔曼估计误差
};

class KalmanTracker {
private:
    cv::KalmanFilter kalman;
    
    // 仿真参数
    cv::Point2f initial_position;
    cv::Point2f initial_velocity;
    double dt;
    double observation_noise_std;
    double process_noise_std;
    
    // 随机数生成器
    std::random_device rd;
    std::mt19937 gen;
    
    // 统计数据
    std::vector<TrackingData> tracking_data;
    
public:
    KalmanTracker(cv::Point2f init_pos = cv::Point2f(0, 0), 
                  cv::Point2f init_vel = cv::Point2f(2, 3),
                  double time_step = 0.01,
                  double obs_noise = 0.5,
                  double proc_noise = 0.1) :
        initial_position(init_pos),
        initial_velocity(init_vel), 
        dt(time_step),
        observation_noise_std(obs_noise),
        process_noise_std(proc_noise),
        gen(rd()) {
        
        initializeKalmanFilter();
        printConfiguration();
    }
    
    void initializeKalmanFilter() {
        std::cout << "=== 初始化OpenCV卡尔曼滤波器 ===" << std::endl;
        
        // 创建卡尔曼滤波器：4个状态，2个测量，0个控制输入
        kalman.init(4, 2, 0, CV_32F);
        
        // 状态向量 [x, y, vx, vy]
        kalman.statePre = (cv::Mat_<float>(4, 1) << 
            initial_position.x, initial_position.y, 
            initial_velocity.x, initial_velocity.y);
        
        kalman.statePost = (cv::Mat_<float>(4, 1) << 
            initial_position.x, initial_position.y, 
            initial_velocity.x, initial_velocity.y);
        
        // 状态转移矩阵 F (恒速模型)
        kalman.transitionMatrix = (cv::Mat_<float>(4, 4) << 
            1, 0, dt, 0,
            0, 1, 0, dt,
            0, 0, 1, 0,
            0, 0, 0, 1);
        
        // 观测矩阵 H (只观测位置)
        kalman.measurementMatrix = (cv::Mat_<float>(2, 4) << 
            1, 0, 0, 0,
            0, 1, 0, 0);
        
        // 过程噪声协方差矩阵 Q
        float q = process_noise_std * process_noise_std;
        kalman.processNoiseCov = (cv::Mat_<float>(4, 4) << 
            q, 0, 0, 0,
            0, q, 0, 0,
            0, 0, q, 0,
            0, 0, 0, q);
        
        // 测量噪声协方差矩阵 R
        float r = observation_noise_std * observation_noise_std;
        kalman.measurementNoiseCov = (cv::Mat_<float>(2, 2) << 
            r, 0,
            0, r);
        
        // 误差协方差矩阵 P (初始不确定性)
        kalman.errorCovPost = cv::Mat::eye(4, 4, CV_32F) * 1.0;
        
        std::cout << "状态维度: 4 (x, y, vx, vy)" << std::endl;
        std::cout << "观测维度: 2 (x, y)" << std::endl;
        std::cout << "时间步长: " << dt << " 秒" << std::endl;
        std::cout << "过程噪声标准差: " << process_noise_std << std::endl;
        std::cout << "观测噪声标准差: " << observation_noise_std << std::endl;
        std::cout << "============================" << std::endl << std::endl;
    }
    
    void printConfiguration() {
        std::cout << "=== 卡尔曼滤波器配置 ===" << std::endl;
        std::cout << "状态转移矩阵 F:" << std::endl;
        std::cout << kalman.transitionMatrix << std::endl;
        std::cout << "观测矩阵 H:" << std::endl;
        std::cout << kalman.measurementMatrix << std::endl;
        std::cout << "过程噪声协方差 Q:" << std::endl;
        std::cout << kalman.processNoiseCov << std::endl;
        std::cout << "观测噪声协方差 R:" << std::endl;
        std::cout << kalman.measurementNoiseCov << std::endl;
        std::cout << "========================" << std::endl << std::endl;
    }
    
    // 生成噪声
    cv::Point2f generateNoise(double std_dev) {
        std::normal_distribution<double> noise_dist(0.0, std_dev);
        return cv::Point2f(noise_dist(gen), noise_dist(gen));
    }
    
    // 模拟真实运动（带过程噪声的运动）
    cv::Point2f simulateMotion(cv::Point2f current_pos, cv::Point2f& current_vel, double dt) {
        // 添加过程噪声到速度
        cv::Point2f vel_noise = generateNoise(process_noise_std);
        current_vel += vel_noise;
        
        // 更新位置
        current_pos.x += current_vel.x * dt;
        current_pos.y += current_vel.y * dt;
        
        return current_pos;
    }
    
    // 执行卡尔曼滤波跟踪
    void performTracking(double total_time) {
        std::cout << "=== 开始卡尔曼滤波跟踪 ===" << std::endl;
        std::cout << "总时间: " << total_time << " 秒" << std::endl;
        
        int num_steps = static_cast<int>(total_time / dt);
        std::cout << "预计步数: " << num_steps << std::endl << std::endl;
        
        // 初始状态
        cv::Point2f true_pos = initial_position;
        cv::Point2f true_vel = initial_velocity;
        
        tracking_data.clear();
        
        for (int step = 0; step < num_steps; step++) {
            double current_time = step * dt;
            
            // 1. 卡尔曼预测步骤
            cv::Mat predicted_state = kalman.predict();
            cv::Point2f predicted_pos(predicted_state.at<float>(0), predicted_state.at<float>(1));
            
            // 2. 模拟真实运动（恒速模型基础上的真实位置）
            cv::Point2f ideal_true_pos(
                initial_position.x + initial_velocity.x * current_time,
                initial_position.y + initial_velocity.y * current_time
            );
            
            // 3. 模拟实际运动（带过程噪声）
            if (step > 0) {
                true_pos = simulateMotion(true_pos, true_vel, dt);
            }
            
            // 4. 生成观测数据（真实位置 + 观测噪声）
            cv::Point2f obs_noise = generateNoise(observation_noise_std);
            cv::Point2f observed_pos = ideal_true_pos + obs_noise;
            
            // 5. 卡尔曼更新步骤
            cv::Mat measurement = (cv::Mat_<float>(2, 1) << observed_pos.x, observed_pos.y);
            cv::Mat estimated_state = kalman.correct(measurement);
            
            cv::Point2f kalman_pos(estimated_state.at<float>(0), estimated_state.at<float>(1));
            cv::Point2f kalman_vel(estimated_state.at<float>(2), estimated_state.at<float>(3));
            
            // 6. 记录数据
            TrackingData data;
            data.time = current_time;
            data.true_position = ideal_true_pos;
            data.observed_position = observed_pos;
            data.kalman_position = kalman_pos;
            data.predicted_position = predicted_pos;
            data.true_velocity = initial_velocity; // 理想速度
            data.kalman_velocity = kalman_vel;
            
            // 计算误差
            data.observation_error = cv::norm(observed_pos - ideal_true_pos);
            data.kalman_error = cv::norm(kalman_pos - ideal_true_pos);
            
            tracking_data.push_back(data);
            
            // 每隔一定时间输出进度
            if (step % (num_steps / 10) == 0 || step < 10) {
                std::cout << std::fixed << std::setprecision(3);
                std::cout << "时间:" << std::setw(6) << current_time 
                         << "s | 真实:(" << std::setw(6) << ideal_true_pos.x << "," << std::setw(6) << ideal_true_pos.y 
                         << ") | 观测:(" << std::setw(6) << observed_pos.x << "," << std::setw(6) << observed_pos.y
                         << ") | 卡尔曼:(" << std::setw(6) << kalman_pos.x << "," << std::setw(6) << kalman_pos.y
                         << ") | 观测误差:" << std::setw(5) << data.observation_error
                         << " | 卡尔曼误差:" << std::setw(5) << data.kalman_error << std::endl;
            }
        }
        
        std::cout << "\n跟踪完成！共生成 " << tracking_data.size() << " 个数据点" << std::endl;
    }
    
    // 统计分析
    void analyzePerformance() {
        if (tracking_data.empty()) return;
        
        std::cout << "\n=== 性能分析 ===" << std::endl;
        
        double obs_error_sum = 0, kalman_error_sum = 0;
        double obs_error_sq_sum = 0, kalman_error_sq_sum = 0;
        double max_obs_error = 0, max_kalman_error = 0;
        double min_obs_error = 1e6, min_kalman_error = 1e6;
        
        // 速度估计分析
        double vel_error_sum_x = 0, vel_error_sum_y = 0;
        double vel_error_sq_sum_x = 0, vel_error_sq_sum_y = 0;
        
        for (const auto& data : tracking_data) {
            // 位置误差统计
            obs_error_sum += data.observation_error;
            kalman_error_sum += data.kalman_error;
            obs_error_sq_sum += data.observation_error * data.observation_error;
            kalman_error_sq_sum += data.kalman_error * data.kalman_error;
            
            max_obs_error = std::max(max_obs_error, data.observation_error);
            max_kalman_error = std::max(max_kalman_error, data.kalman_error);
            min_obs_error = std::min(min_obs_error, data.observation_error);
            min_kalman_error = std::min(min_kalman_error, data.kalman_error);
            
            // 速度估计误差
            double vel_err_x = data.kalman_velocity.x - data.true_velocity.x;
            double vel_err_y = data.kalman_velocity.y - data.true_velocity.y;
            vel_error_sum_x += vel_err_x;
            vel_error_sum_y += vel_err_y;
            vel_error_sq_sum_x += vel_err_x * vel_err_x;
            vel_error_sq_sum_y += vel_err_y * vel_err_y;
        }
        
        int n = tracking_data.size();
        
        // 位置误差统计
        double obs_mean_error = obs_error_sum / n;
        double kalman_mean_error = kalman_error_sum / n;
        double obs_std_error = sqrt(obs_error_sq_sum / n - obs_mean_error * obs_mean_error);
        double kalman_std_error = sqrt(kalman_error_sq_sum / n - kalman_mean_error * kalman_mean_error);
        
        // 速度误差统计
        double vel_mean_x = vel_error_sum_x / n;
        double vel_mean_y = vel_error_sum_y / n;
        double vel_std_x = sqrt(vel_error_sq_sum_x / n - vel_mean_x * vel_mean_x);
        double vel_std_y = sqrt(vel_error_sq_sum_y / n - vel_mean_y * vel_mean_y);
        
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "位置跟踪精度分析:" << std::endl;
        std::cout << "  观测数据  - 均值误差: " << obs_mean_error << ", 标准差: " << obs_std_error 
                 << ", 范围: [" << min_obs_error << ", " << max_obs_error << "]" << std::endl;
        std::cout << "  卡尔曼滤波 - 均值误差: " << kalman_mean_error << ", 标准差: " << kalman_std_error
                 << ", 范围: [" << min_kalman_error << ", " << max_kalman_error << "]" << std::endl;
        
        double improvement = (obs_mean_error - kalman_mean_error) / obs_mean_error * 100;
        std::cout << "  精度提升: " << improvement << "%" << std::endl;
        
        std::cout << "\n速度估计精度分析:" << std::endl;
        std::cout << "  X方向速度 - 均值误差: " << vel_mean_x << ", 标准差: " << vel_std_x << std::endl;
        std::cout << "  Y方向速度 - 均值误差: " << vel_mean_y << ", 标准差: " << vel_std_y << std::endl;
        
        // 最终状态分析
        const auto& final_data = tracking_data.back();
        std::cout << "\n最终状态分析:" << std::endl;
        std::cout << "  真实位置: (" << final_data.true_position.x << ", " << final_data.true_position.y << ")" << std::endl;
        std::cout << "  观测位置: (" << final_data.observed_position.x << ", " << final_data.observed_position.y << ")" << std::endl;
        std::cout << "  卡尔曼位置: (" << final_data.kalman_position.x << ", " << final_data.kalman_position.y << ")" << std::endl;
        std::cout << "  真实速度: (" << final_data.true_velocity.x << ", " << final_data.true_velocity.y << ")" << std::endl;
        std::cout << "  卡尔曼速度: (" << final_data.kalman_velocity.x << ", " << final_data.kalman_velocity.y << ")" << std::endl;
    }
    
    // 创建可视化
    void createVisualization() {
        if (tracking_data.empty()) return;
        
        std::cout << "\n=== 创建轨迹可视化 ===" << std::endl;
        
        // 计算画布大小
        float min_x = 1e6, min_y = 1e6, max_x = -1e6, max_y = -1e6;
        for (const auto& data : tracking_data) {
            min_x = std::min({min_x, data.true_position.x, data.observed_position.x, data.kalman_position.x});
            min_y = std::min({min_y, data.true_position.y, data.observed_position.y, data.kalman_position.y});
            max_x = std::max({max_x, data.true_position.x, data.observed_position.x, data.kalman_position.x});
            max_y = std::max({max_y, data.true_position.y, data.observed_position.y, data.kalman_position.y});
        }
        
        // 画布边距
        float margin = 50;
        float scale = 20; // 像素/米
        int canvas_width = (max_x - min_x) * scale + 2 * margin;
        int canvas_height = (max_y - min_y) * scale + 2 * margin;
        
        cv::Mat canvas(canvas_height, canvas_width, CV_8UC3, cv::Scalar(255, 255, 255));
        
        // 坐标转换函数
        auto toPixel = [&](cv::Point2f pos) -> cv::Point {
            return cv::Point((pos.x - min_x) * scale + margin, 
                           canvas_height - ((pos.y - min_y) * scale + margin));
        };
        
        // 绘制轨迹
        std::vector<cv::Point> true_points, obs_points, kalman_points;
        for (const auto& data : tracking_data) {
            true_points.push_back(toPixel(data.true_position));
            obs_points.push_back(toPixel(data.observed_position));
            kalman_points.push_back(toPixel(data.kalman_position));
        }
        
        // 绘制线条
        if (true_points.size() > 1) {
            for (size_t i = 1; i < true_points.size(); i++) {
                cv::line(canvas, true_points[i-1], true_points[i], cv::Scalar(0, 255, 0), 2); // 绿色-真实
                cv::line(canvas, kalman_points[i-1], kalman_points[i], cv::Scalar(255, 0, 0), 2); // 蓝色-卡尔曼
            }
        }
        
        // 绘制观测点（散点）
        for (size_t i = 0; i < obs_points.size(); i += 5) { // 每5个点画一个，避免太密
            cv::circle(canvas, obs_points[i], 2, cv::Scalar(0, 0, 255), -1); // 红色-观测
        }
        
        // 绘制起点和终点
        cv::circle(canvas, true_points[0], 8, cv::Scalar(0, 255, 0), 3);
        cv::circle(canvas, true_points.back(), 8, cv::Scalar(0, 255, 0), -1);
        cv::circle(canvas, kalman_points[0], 8, cv::Scalar(255, 0, 0), 3);
        cv::circle(canvas, kalman_points.back(), 8, cv::Scalar(255, 0, 0), -1);
        
        // 添加图例
        int legend_y = 30;
        cv::line(canvas, cv::Point(20, legend_y), cv::Point(60, legend_y), cv::Scalar(0, 255, 0), 3);
        cv::putText(canvas, "True Trajectory", cv::Point(70, legend_y + 5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        
        legend_y += 25;
        cv::line(canvas, cv::Point(20, legend_y), cv::Point(60, legend_y), cv::Scalar(255, 0, 0), 3);
        cv::putText(canvas, "Kalman Filtered", cv::Point(70, legend_y + 5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        
        legend_y += 25;
        cv::circle(canvas, cv::Point(40, legend_y), 3, cv::Scalar(0, 0, 255), -1);
        cv::putText(canvas, "Observations", cv::Point(70, legend_y + 5), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        
        // 保存图像
        cv::imwrite("kalman_tracking_visualization.jpg", canvas);
        std::cout << "轨迹可视化已保存: kalman_tracking_visualization.jpg" << std::endl;
    }
    
    // 保存数据到文件
    void saveTrackingData(const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "无法创建文件: " << filename << std::endl;
            return;
        }
        
        file << "# 卡尔曼滤波跟踪数据" << std::endl;
        file << "# 时间, 真实X, 真实Y, 观测X, 观测Y, 卡尔曼X, 卡尔曼Y, 预测X, 预测Y, ";
        file << "真实VX, 真实VY, 卡尔曼VX, 卡尔曼VY, 观测误差, 卡尔曼误差" << std::endl;
        
        file << std::fixed << std::setprecision(6);
        for (const auto& data : tracking_data) {
            file << data.time << ", "
                 << data.true_position.x << ", " << data.true_position.y << ", "
                 << data.observed_position.x << ", " << data.observed_position.y << ", "
                 << data.kalman_position.x << ", " << data.kalman_position.y << ", "
                 << data.predicted_position.x << ", " << data.predicted_position.y << ", "
                 << data.true_velocity.x << ", " << data.true_velocity.y << ", "
                 << data.kalman_velocity.x << ", " << data.kalman_velocity.y << ", "
                 << data.observation_error << ", " << data.kalman_error
                 << std::endl;
        }
        
        file.close();
        std::cout << "跟踪数据已保存: " << filename << std::endl;
    }
};

// 主程序
int main() {
    std::cout << "OpenCV卡尔曼滤波器 - 装甲板跟踪实验" << std::endl;
    std::cout << "=======================================" << std::endl;
    
    try {
        // 创建卡尔曼跟踪器
        KalmanTracker tracker(
            cv::Point2f(0, 0),    // 初始位置
            cv::Point2f(2, 3),    // 初始速度
            0.01,                 // 时间步长
            0.5,                  // 观测噪声标准差
            0.1                   // 过程噪声标准差
        );
        
        // 获取仿真时间
        double simulation_time;
        std::cout << "请输入仿真时间 (秒): ";
        std::cin >> simulation_time;
        
        if (simulation_time <= 0) {
            std::cerr << "错误：时间必须大于0" << std::endl;
            return 1;
        }
        
        std::cout << "\n开始卡尔曼滤波跟踪仿真..." << std::endl;
        
        // 执行跟踪
        tracker.performTracking(simulation_time);
        
        // 分析性能
        tracker.analyzePerformance();
        
        // 创建可视化
        tracker.createVisualization();
        
        // 保存数据
        tracker.saveTrackingData("kalman_tracking_data.csv");
        
        std::cout << "\n" << std::string(50, '=') << std::endl;
        std::cout << "卡尔曼滤波跟踪实验完成！" << std::endl;
        std::cout << "输出文件:" << std::endl;
        std::cout << "  - kalman_tracking_data.csv (数据文件)" << std::endl;
        std::cout << "  - kalman_tracking_visualization.jpg (可视化)" << std::endl;
        std::cout << std::string(50, '=') << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "程序执行错误: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
