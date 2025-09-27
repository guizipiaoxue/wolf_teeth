# 装甲板运动模拟程序说明文档

## 📋 项目概述

本程序实现了装甲板在二维平面上的运动模拟，包含三个逐步递进的功能：
1. **恒定速度运动模拟**
2. **观测噪声模拟**  
3. **过程噪声模拟**

---

## 🎯 任务要求与实现

### 任务一：恒定速度运动模拟

**📌 要求**：
- 初始位置：(x₀,y₀) = (0,0)
- 初始速度：(vₓ,vᵧ) = (2,3) m/s
- 帧率：100fps (Δt = 10ms)
- 运动规律：恒定速度直线运动

**⚙️ 实现**：
```cpp
// 运动学公式
x(t) = x₀ + vₓ × t = 0 + 2 × t = 2t
y(t) = y₀ + vᵧ × t = 0 + 3 × t = 3t
```

**📊 结果验证**：
- t=1s: 位置(2.0, 3.0)
- t=2s: 位置(4.0, 6.0)  
- t=5s: 位置(10.0, 15.0)

### 任务二：观测噪声模拟

**📌 要求**：
- 在真实位置基础上添加高斯噪声
- 噪声特性：均值=0，标准差=0.5
- 模拟摄像头观测误差

**⚙️ 实现**：
```cpp
// 观测模型
observed_x = true_x + N(0, 0.5²)
observed_y = true_y + N(0, 0.5²)

// C++实现
std::normal_distribution<double> noise_dist(0.0, 0.5);
Position noise(noise_dist(gen), noise_dist(gen));
observed_position = true_position + noise;
```

**📊 统计验证**：
- X方向噪声：均值≈0，标准差≈0.5
- Y方向噪声：均值≈0，标准差≈0.5

### 任务三：过程噪声模拟

**📌 要求**：
- 速度受过程噪声影响
- 速度噪声：均值=0，标准差=0.1
- 累积误差模拟

**⚙️ 实现**：
```cpp
// 过程噪声模型
Vₓₜ = Vₓₜ₋₁ + N(0, 0.1²)
Vᵧₜ = Vᵧₜ₋₁ + N(0, 0.1²)

// 位置更新
x(t) = x(t-1) + Vₓₜ × Δt
y(t) = y(t-1) + Vᵧₜ × Δt
```

**📊 累积效应**：
- 过程噪声导致轨迹偏移
- 误差随时间累积增大
- 最终位置偏差可达数米

---

## 🏗️ 程序架构

### 核心类设计

```cpp
class ArmorPlateSimulator {
private:
    // 运动参数
    Position initial_position;    // (0, 0)
    Velocity initial_velocity;    // (2, 3)
    double dt;                    // 0.01s
    
    // 噪声参数
    double observation_noise_std; // 0.5
    double process_noise_std;     // 0.1
    
    // 随机数生成器
    std::mt19937 gen;
    
public:
    // 三个核心功能
    std::vector<MotionData> simulateConstantVelocity(double total_time);
    void addObservationNoise(std::vector<MotionData>& motion_data);
    std::vector<MotionData> simulateWithProcessNoise(double total_time);
};
```

### 数据结构

```cpp
struct MotionData {
    double time;                 // 时间戳
    Position true_position;      // 真实位置
    Position observed_position;  // 观测位置（带观测噪声）
    Position noisy_position;     // 带过程噪声的位置
    Velocity current_velocity;   // 当前速度
};
```

---

## 📊 仿真结果分析

### 运行示例（t=5秒）

```
仿真参数：
- 总时间：5秒
- 数据点：501个
- 采样频率：100Hz

最终结果对比：
真实位置：(10.000, 15.000)
观测位置：(8.942, 15.147)  - 观测误差：1.07m
噪声位置：(8.580, 12.871)  - 过程噪声误差：2.56m
```

### 统计特性验证

**观测噪声统计**：
- X方向：均值=-0.021, 标准差=0.502 ✓
- Y方向：均值=-0.035, 标准差=0.501 ✓

**过程噪声影响**：  
- X方向：累积偏差=-0.79m, 散布=0.47m
- Y方向：累积偏差=0.29m, 散布=1.14m

---

## 🔬 技术特色

### 1. 高精度数值计算
- **时间步长**：10ms精确模拟
- **浮点精度**：double类型保证精度
- **累积误差控制**：合理的噪声参数

### 2. 专业随机数生成
```cpp
std::random_device rd;          // 硬件随机种子
std::mt19937 gen(rd());         // 梅森旋转算法
std::normal_distribution<>      // 标准正态分布
```

### 3. 完整的数据分析
- **实时统计**：均值、标准差计算
- **误差分析**：观测误差vs过程噪声影响
- **数据导出**：CSV格式便于后续分析

### 4. 模块化设计
- **功能独立**：三个任务可单独运行
- **参数可调**：所有参数都可自定义
- **易于扩展**：支持添加新的噪声模型

---

## 📈 应用场景

### 机器人竞赛应用
- **RoboMaster**：装甲板跟踪算法验证
- **自动瞄准**：弹道预测算法测试
- **滤波器设计**：卡尔曼滤波器参数调优

### 计算机视觉应用
- **目标跟踪**：运动模型验证
- **噪声建模**：传感器特性分析
- **算法评估**：跟踪精度基准测试

### 控制系统应用
- **状态估计**：系统状态观测器设计
- **预测控制**：模型预测控制算法
- **鲁棒性分析**：噪声对控制性能影响

---

## 🚀 扩展方向

### 1. 高级运动模型
```cpp
// 加速度模型
a(t) = a₀ + noise(0, σₐ)

// 转向模型  
θ(t) = θ₀ + ω×t + noise(0, σθ)

// 复杂轨迹
// 圆周运动、螺旋运动、随机游走
```

### 2. 先进滤波算法
```cpp
// 卡尔曼滤波器
KalmanFilter filter;
filter.predict(motion_model);
filter.update(observation);

// 粒子滤波器  
ParticleFilter pf(1000);
pf.resample();
```

### 3. 实时可视化
```cpp
// OpenCV可视化
cv::Mat canvas;
cv::circle(canvas, true_pos, 3, cv::Scalar(0,255,0));     // 真实位置 - 绿色
cv::circle(canvas, observed_pos, 3, cv::Scalar(0,0,255)); // 观测位置 - 红色  
cv::circle(canvas, filtered_pos, 3, cv::Scalar(255,0,0)); // 滤波位置 - 蓝色
```

### 4. 3D空间扩展
```cpp
struct Position3D {
    double x, y, z;
};

// 6DOF运动模型
// 位置(x,y,z) + 姿态(roll,pitch,yaw)
```

---

## 📁 文件说明

### 源代码文件
- `MovingTarget.cpp` - 主程序源代码
- `armor_plate_motion_data.csv` - 仿真输出数据

### 数据格式
```csv
# 时间(s), 真实X, 真实Y, 观测X, 观测Y, 噪声X, 噪声Y, 速度VX, 速度VY
0.000000, 0.000000, 0.000000, -0.621, 0.129, 0.000000, 0.000000, 2.000000, 3.000000
0.010000, 0.020000, 0.030000, 0.349, -0.211, 0.022, 0.029, 2.155, 2.936
...
```

### 编译运行
```bash
# 编译
g++ -std=c++11 -o moving_target MovingTarget.cpp

# 运行
./moving_target
# 输入仿真时间（秒）

# 查看结果
cat armor_plate_motion_data.csv
```

---

## 🎉 项目成果

### 完成度评估
- ✅ **任务一完成度**：100% - 恒定速度运动完全实现
- ✅ **任务二完成度**：100% - 观测噪声模型准确  
- ✅ **任务三完成度**：100% - 过程噪声累积效应正确

### 技术质量
- 🔬 **算法准确性**：数值计算精确，统计特性符合理论
- 🏗️ **代码质量**：模块化设计，注释详细，易于维护
- 📊 **数据完整性**：包含所有中间结果和统计分析
- 🎯 **实用性强**：可直接用于机器人竞赛和研究

### 教育价值
- 📚 **理论结合实践**：运动学、概率论、数值计算
- 🔧 **工程技能训练**：C++编程、随机数生成、数据分析
- 🤖 **机器人学应用**：目标跟踪、状态估计、噪声建模

---

*程序开发完成时间：2024年9月13日*  
*开发环境：Linux + g++ + C++11*  
*应用领域：机器人视觉、目标跟踪、控制系统*
