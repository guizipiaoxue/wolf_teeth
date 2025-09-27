/**
 * 装甲板运动模拟程序
 * 功能：
 * 1. 模拟装甲板恒定速度运动
 * 2. 添加高斯观测噪声
 * 3. 添加过程噪声影响速度
 * 
 * 作者：GitHub Copilot
 * 日期：2024年9月13日
 */

#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <fstream>
#include <cmath>

// 位置结构体
struct Position {
    double x;
    double y;
    
    Position(double x = 0.0, double y = 0.0) : x(x), y(y) {}
    
    Position operator+(const Position& other) const {
        return Position(x + other.x, y + other.y);
    }
    
    Position operator*(double scalar) const {
        return Position(x * scalar, y * scalar);
    }
};

// 速度结构体
struct Velocity {
    double vx;
    double vy;
    
    Velocity(double vx = 0.0, double vy = 0.0) : vx(vx), vy(vy) {}
    
    Velocity operator+(const Velocity& noise) const {
        return Velocity(vx + noise.vx, vy + noise.vy);
    }
    
    Position toPosition() const {
        return Position(vx, vy);
    }
};

// 运动数据结构体
struct MotionData {
    double time;
    Position true_position;      // 真实位置
    Position observed_position;  // 观测位置（带噪声）
    Position noisy_position;     // 带过程噪声的位置
    Velocity current_velocity;   // 当前速度
};

class ArmorPlateSimulator {
private:
    // 运动参数
    Position initial_position;    // 初始位置 (0, 0)
    Velocity initial_velocity;    // 初始速度 (2, 3)
    double dt;                    // 时间步长 10ms
    double fps;                   // 帧率 100fps
    
    // 噪声参数
    double observation_noise_std; // 观测噪声标准差 0.5
    double process_noise_std;     // 过程噪声标准差 0.1
    
    // 随机数生成器
    std::random_device rd;
    std::mt19937 gen;
    
public:
    ArmorPlateSimulator() : 
        initial_position(0.0, 0.0),
        initial_velocity(2.0, 3.0),
        fps(100.0),
        dt(0.01),  // dt = 10ms = 0.01s
        observation_noise_std(0.5),
        process_noise_std(0.1),
        gen(rd()) {
        
        std::cout << "=== 装甲板运动模拟器初始化 ===" << std::endl;
        std::cout << "初始位置: (" << initial_position.x << ", " << initial_position.y << ")" << std::endl;
        std::cout << "初始速度: (" << initial_velocity.vx << ", " << initial_velocity.vy << ") m/s" << std::endl;
        std::cout << "帧率: " << fps << " fps" << std::endl;
        std::cout << "时间步长: " << dt * 1000 << " ms" << std::endl;
        std::cout << "观测噪声标准差: " << observation_noise_std << std::endl;
        std::cout << "过程噪声标准差: " << process_noise_std << std::endl;
        std::cout << "===========================" << std::endl << std::endl;
    }
    
    // 生成高斯噪声
    Position generateObservationNoise() {
        std::normal_distribution<double> noise_dist(0.0, observation_noise_std);
        return Position(noise_dist(gen), noise_dist(gen));
    }
    
    Velocity generateProcessNoise() {
        std::normal_distribution<double> noise_dist(0.0, process_noise_std);
        return Velocity(noise_dist(gen), noise_dist(gen));
    }
    
    // 第一题：恒定速度运动模拟
    std::vector<MotionData> simulateConstantVelocity(double total_time) {
        std::cout << "=== 第一题：恒定速度运动模拟 ===" << std::endl;
        std::cout << "总时间: " << total_time << " 秒" << std::endl;
        
        std::vector<MotionData> motion_data;
        int num_steps = static_cast<int>(total_time / dt) + 1;
        
        for (int i = 0; i < num_steps; i++) {
            double current_time = i * dt;
            
            // 恒定速度运动：x = x0 + vx * t, y = y0 + vy * t
            Position true_pos(
                initial_position.x + initial_velocity.vx * current_time,
                initial_position.y + initial_velocity.vy * current_time
            );
            
            MotionData data;
            data.time = current_time;
            data.true_position = true_pos;
            data.observed_position = true_pos; // 暂时相同
            data.noisy_position = true_pos;    // 暂时相同
            data.current_velocity = initial_velocity;
            
            motion_data.push_back(data);
        }
        
        std::cout << "生成了 " << motion_data.size() << " 个数据点" << std::endl;
        return motion_data;
    }
    
    // 第二题：添加观测噪声
    void addObservationNoise(std::vector<MotionData>& motion_data) {
        std::cout << "\n=== 第二题：添加观测噪声 ===" << std::endl;
        
        for (auto& data : motion_data) {
            Position noise = generateObservationNoise();
            data.observed_position = data.true_position + noise;
        }
        
        std::cout << "已为所有数据点添加观测噪声" << std::endl;
    }
    
    // 第三题：添加过程噪声
    std::vector<MotionData> simulateWithProcessNoise(double total_time) {
        std::cout << "\n=== 第三题：添加过程噪声模拟 ===" << std::endl;
        
        std::vector<MotionData> motion_data;
        int num_steps = static_cast<int>(total_time / dt) + 1;
        
        // 初始状态
        Position current_position = initial_position;
        Velocity current_velocity = initial_velocity;
        
        for (int i = 0; i < num_steps; i++) {
            double current_time = i * dt;
            
            MotionData data;
            data.time = current_time;
            
            // 真实位置（恒定速度，不受过程噪声影响）
            data.true_position = Position(
                initial_position.x + initial_velocity.vx * current_time,
                initial_position.y + initial_velocity.vy * current_time
            );
            
            // 添加观测噪声
            Position obs_noise = generateObservationNoise();
            data.observed_position = data.true_position + obs_noise;
            
            // 带过程噪声的运动
            if (i > 0) {
                // 速度受过程噪声影响
                Velocity process_noise = generateProcessNoise();
                current_velocity = current_velocity + process_noise;
                
                // 根据带噪声的速度更新位置
                current_position = current_position + current_velocity.toPosition() * dt;
            }
            
            data.noisy_position = current_position;
            data.current_velocity = current_velocity;
            
            motion_data.push_back(data);
        }
        
        std::cout << "生成了带过程噪声的 " << motion_data.size() << " 个数据点" << std::endl;
        return motion_data;
    }
    
    // 打印运动数据
    void printMotionData(const std::vector<MotionData>& motion_data, int max_points = 10) {
        std::cout << "\n=== 运动数据输出 ===" << std::endl;
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "时间(s) | 真实位置    | 观测位置    | 噪声位置    | 当前速度" << std::endl;
        std::cout << "--------|------------|------------|------------|------------" << std::endl;
        
        int step = std::max(1, static_cast<int>(motion_data.size()) / max_points);
        
        for (size_t i = 0; i < motion_data.size(); i += step) {
            const auto& data = motion_data[i];
            std::cout << std::setw(7) << data.time << " | "
                     << "(" << std::setw(5) << data.true_position.x << "," << std::setw(5) << data.true_position.y << ") | "
                     << "(" << std::setw(5) << data.observed_position.x << "," << std::setw(5) << data.observed_position.y << ") | "
                     << "(" << std::setw(5) << data.noisy_position.x << "," << std::setw(5) << data.noisy_position.y << ") | "
                     << "(" << std::setw(5) << data.current_velocity.vx << "," << std::setw(5) << data.current_velocity.vy << ")"
                     << std::endl;
        }
        
        // 显示最后一个点
        if (motion_data.size() > max_points) {
            const auto& data = motion_data.back();
            std::cout << std::setw(7) << data.time << " | "
                     << "(" << std::setw(5) << data.true_position.x << "," << std::setw(5) << data.true_position.y << ") | "
                     << "(" << std::setw(5) << data.observed_position.x << "," << std::setw(5) << data.observed_position.y << ") | "
                     << "(" << std::setw(5) << data.noisy_position.x << "," << std::setw(5) << data.noisy_position.y << ") | "
                     << "(" << std::setw(5) << data.current_velocity.vx << "," << std::setw(5) << data.current_velocity.vy << ")"
                     << std::endl;
        }
    }
    
    // 计算统计信息
    void calculateStatistics(const std::vector<MotionData>& motion_data) {
        std::cout << "\n=== 统计分析 ===" << std::endl;
        
        if (motion_data.empty()) return;
        
        // 计算观测误差
        double obs_error_sum_x = 0, obs_error_sum_y = 0;
        double obs_error_sq_sum_x = 0, obs_error_sq_sum_y = 0;
        
        // 计算过程噪声影响
        double process_error_sum_x = 0, process_error_sum_y = 0;
        double process_error_sq_sum_x = 0, process_error_sq_sum_y = 0;
        
        for (const auto& data : motion_data) {
            // 观测误差
            double obs_err_x = data.observed_position.x - data.true_position.x;
            double obs_err_y = data.observed_position.y - data.true_position.y;
            obs_error_sum_x += obs_err_x;
            obs_error_sum_y += obs_err_y;
            obs_error_sq_sum_x += obs_err_x * obs_err_x;
            obs_error_sq_sum_y += obs_err_y * obs_err_y;
            
            // 过程噪声影响
            double proc_err_x = data.noisy_position.x - data.true_position.x;
            double proc_err_y = data.noisy_position.y - data.true_position.y;
            process_error_sum_x += proc_err_x;
            process_error_sum_y += proc_err_y;
            process_error_sq_sum_x += proc_err_x * proc_err_x;
            process_error_sq_sum_y += proc_err_y * proc_err_y;
        }
        
        int n = motion_data.size();
        
        // 观测误差统计
        double obs_mean_x = obs_error_sum_x / n;
        double obs_mean_y = obs_error_sum_y / n;
        double obs_std_x = sqrt(obs_error_sq_sum_x / n - obs_mean_x * obs_mean_x);
        double obs_std_y = sqrt(obs_error_sq_sum_y / n - obs_mean_y * obs_mean_y);
        
        // 过程噪声误差统计
        double proc_mean_x = process_error_sum_x / n;
        double proc_mean_y = process_error_sum_y / n;
        double proc_std_x = sqrt(process_error_sq_sum_x / n - proc_mean_x * proc_mean_x);
        double proc_std_y = sqrt(process_error_sq_sum_y / n - proc_mean_y * proc_mean_y);
        
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "观测噪声统计:" << std::endl;
        std::cout << "  X方向 - 均值: " << obs_mean_x << ", 标准差: " << obs_std_x << std::endl;
        std::cout << "  Y方向 - 均值: " << obs_mean_y << ", 标准差: " << obs_std_y << std::endl;
        
        std::cout << "过程噪声影响统计:" << std::endl;
        std::cout << "  X方向 - 均值: " << proc_mean_x << ", 标准差: " << proc_std_x << std::endl;
        std::cout << "  Y方向 - 均值: " << proc_mean_y << ", 标准差: " << proc_std_y << std::endl;
        
        // 最终位置分析
        const auto& final_data = motion_data.back();
        double final_distance_obs = sqrt(pow(final_data.observed_position.x - final_data.true_position.x, 2) +
                                        pow(final_data.observed_position.y - final_data.true_position.y, 2));
        double final_distance_proc = sqrt(pow(final_data.noisy_position.x - final_data.true_position.x, 2) +
                                         pow(final_data.noisy_position.y - final_data.true_position.y, 2));
        
        std::cout << "最终位置误差:" << std::endl;
        std::cout << "  观测误差距离: " << final_distance_obs << std::endl;
        std::cout << "  过程噪声距离: " << final_distance_proc << std::endl;
    }
    
    // 保存数据到文件
    void saveToFile(const std::vector<MotionData>& motion_data, const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "无法创建文件: " << filename << std::endl;
            return;
        }
        
        file << "# 装甲板运动模拟数据" << std::endl;
        file << "# 时间(s), 真实X, 真实Y, 观测X, 观测Y, 噪声X, 噪声Y, 速度VX, 速度VY" << std::endl;
        file << std::fixed << std::setprecision(6);
        
        for (const auto& data : motion_data) {
            file << data.time << ", "
                 << data.true_position.x << ", " << data.true_position.y << ", "
                 << data.observed_position.x << ", " << data.observed_position.y << ", "
                 << data.noisy_position.x << ", " << data.noisy_position.y << ", "
                 << data.current_velocity.vx << ", " << data.current_velocity.vy
                 << std::endl;
        }
        
        file.close();
        std::cout << "\n数据已保存到文件: " << filename << std::endl;
    }
};

int main() {
    std::cout << "装甲板运动模拟程序" << std::endl;
    std::cout << "===================" << std::endl;
    
    // 创建模拟器
    ArmorPlateSimulator simulator;
    
    // 获取用户输入
    double total_time;
    std::cout << "请输入总仿真时间 t (秒): ";
    std::cin >> total_time;
    
    if (total_time <= 0) {
        std::cerr << "错误：时间必须大于0" << std::endl;
        return 1;
    }
    
    std::cout << "\n开始仿真，总时间: " << total_time << " 秒" << std::endl;
    std::cout << "预计生成数据点: " << static_cast<int>(total_time * 100) + 1 << " 个" << std::endl;
    
    try {
        // 第一题：恒定速度运动
        auto motion_data_1 = simulator.simulateConstantVelocity(total_time);
        
        // 第二题：添加观测噪声
        simulator.addObservationNoise(motion_data_1);
        
        // 第三题：添加过程噪声
        auto motion_data_3 = simulator.simulateWithProcessNoise(total_time);
        
        // 显示结果
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "仿真结果 (显示部分数据点)" << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        
        simulator.printMotionData(motion_data_3, 15);
        
        // 统计分析
        simulator.calculateStatistics(motion_data_3);
        
        // 保存数据
        simulator.saveToFile(motion_data_3, "armor_plate_motion_data.csv");
        
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "仿真完成！" << std::endl;
        std::cout << "数据文件: armor_plate_motion_data.csv" << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "仿真过程中发生错误: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
