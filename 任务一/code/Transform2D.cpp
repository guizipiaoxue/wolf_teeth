#include <iostream>
#include <cmath>
#include <iomanip>

class Vector2D {
public:
    float x, y;
    
    Vector2D(float x = 0, float y = 0) : x(x), y(y) {}
    
    void print() const {
        std::cout << "(" << std::fixed << std::setprecision(3) << x << ", " << y << ")";
    }
};

class Matrix3x3 {
private:
    float data[3][3];
    
public:
    Matrix3x3() {
        // 初始化为单位矩阵
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                data[i][j] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }
    
    void setElement(int row, int col, float value) {
        if (row >= 0 && row < 3 && col >= 0 && col < 3) {
            data[row][col] = value;
        }
    }
    
    float getElement(int row, int col) const {
        if (row >= 0 && row < 3 && col >= 0 && col < 3) {
            return data[row][col];
        }
        return 0.0f;
    }
    
    // 矩阵乘法
    Matrix3x3 operator*(const Matrix3x3& other) const {
        Matrix3x3 result;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float sum = 0;
                for (int k = 0; k < 3; k++) {
                    sum += data[i][k] * other.data[k][j];
                }
                result.data[i][j] = sum;
            }
        }
        return result;
    }
    
    // 齐次坐标变换
    Vector2D transform(const Vector2D& point) const {
        float x = data[0][0] * point.x + data[0][1] * point.y + data[0][2];
        float y = data[1][0] * point.x + data[1][1] * point.y + data[1][2];
        float w = data[2][0] * point.x + data[2][1] * point.y + data[2][2];
        
        // 转换回二维坐标（除以齐次坐标的w分量）
        if (w != 0) {
            return Vector2D(x / w, y / w);
        }
        return Vector2D(x, y);
    }
    
    void print() const {
        for (int i = 0; i < 3; i++) {
            std::cout << "|";
            for (int j = 0; j < 3; j++) {
                std::cout << std::setw(8) << std::fixed << std::setprecision(3) << data[i][j];
            }
            std::cout << " |" << std::endl;
        }
    }
};

// 创建旋转矩阵（2x2）
class RotationMatrix2x2 {
private:
    float data[2][2];
    
public:
    RotationMatrix2x2(float angle_rad) {
        float cos_theta = std::cos(angle_rad);
        float sin_theta = std::sin(angle_rad);
        
        data[0][0] = cos_theta;  data[0][1] = -sin_theta;
        data[1][0] = sin_theta;  data[1][1] = cos_theta;
    }
    
    Vector2D transform(const Vector2D& point) const {
        float x = data[0][0] * point.x + data[0][1] * point.y;
        float y = data[1][0] * point.x + data[1][1] * point.y;
        return Vector2D(x, y);
    }
    
    void print() const {
        for (int i = 0; i < 2; i++) {
            std::cout << "|";
            for (int j = 0; j < 2; j++) {
                std::cout << std::setw(8) << std::fixed << std::setprecision(3) << data[i][j];
            }
            std::cout << " |" << std::endl;
        }
    }
};

// 创建齐次变换矩阵（旋转+平移）
Matrix3x3 createHomogeneousTransform(float angle_rad, float tx, float ty) {
    Matrix3x3 transform;
    float cos_theta = std::cos(angle_rad);
    float sin_theta = std::sin(angle_rad);
    
    // 旋转部分
    transform.setElement(0, 0, cos_theta);
    transform.setElement(0, 1, -sin_theta);
    transform.setElement(1, 0, sin_theta);
    transform.setElement(1, 1, cos_theta);
    
    // 平移部分
    transform.setElement(0, 2, tx);
    transform.setElement(1, 2, ty);
    
    // 齐次坐标部分
    transform.setElement(2, 0, 0);
    transform.setElement(2, 1, 0);
    transform.setElement(2, 2, 1);
    
    return transform;
}

// 度数转弧度
float degreesToRadians(float degrees) {
    return degrees * M_PI / 180.0f;
}

int main() {
    std::cout << "=== 二维坐标组合变换演示程序 ===" << std::endl << std::endl;
    
    // 输入参数
    Vector2D original_point(3.0f, 4.0f);  // 原向量
    float rotation_angle = 45.0f;         // 旋转角度（度）
    Vector2D translation(2.0f, 1.0f);     // 平移向量
    
    float angle_rad = degreesToRadians(rotation_angle);
    
    std::cout << "输入参数：" << std::endl;
    std::cout << "原向量: ";
    original_point.print();
    std::cout << std::endl;
    std::cout << "旋转角度: " << rotation_angle << "° (" << std::fixed << std::setprecision(3) << angle_rad << " 弧度)" << std::endl;
    std::cout << "平移向量: ";
    translation.print();
    std::cout << std::endl << std::endl;
    
    // 方法1：传统方法（先旋转后平移）
    std::cout << "=== 方法1：传统方法（先旋转后平移） ===" << std::endl;
    
    // 创建旋转矩阵
    RotationMatrix2x2 rotation_matrix(angle_rad);
    std::cout << "旋转矩阵：" << std::endl;
    rotation_matrix.print();
    std::cout << std::endl;
    
    // 步骤1：旋转
    Vector2D rotated_point = rotation_matrix.transform(original_point);
    std::cout << "步骤1 - 旋转后的点: ";
    rotated_point.print();
    std::cout << std::endl;
    
    // 步骤2：平移
    Vector2D final_point_traditional(rotated_point.x + translation.x, 
                                   rotated_point.y + translation.y);
    std::cout << "步骤2 - 平移后的最终点: ";
    final_point_traditional.print();
    std::cout << std::endl << std::endl;
    
    // 方法2：齐次坐标方法
    std::cout << "=== 方法2：齐次坐标方法 ===" << std::endl;
    
    // 步骤1：将原二维向量转换为齐次坐标
    std::cout << "步骤1 - 原二维向量转齐次坐标：";
    original_point.print();
    std::cout << " -> (" << original_point.x << ", " << original_point.y << ", 1)" << std::endl;
    
    // 步骤2：构造齐次变换矩阵
    Matrix3x3 homogeneous_transform = createHomogeneousTransform(angle_rad, translation.x, translation.y);
    std::cout << "步骤2 - 齐次变换矩阵（旋转+平移）：" << std::endl;
    homogeneous_transform.print();
    std::cout << std::endl;
    
    // 步骤3：矩阵乘法完成变换
    Vector2D final_point_homogeneous = homogeneous_transform.transform(original_point);
    std::cout << "步骤3 - 齐次坐标变换结果：" << std::endl;
    std::cout << "矩阵乘法计算..." << std::endl;
    
    // 步骤4：转换回二维坐标并输出
    std::cout << "步骤4 - 转换回二维坐标: ";
    final_point_homogeneous.print();
    std::cout << std::endl << std::endl;
    
    // 验证两种方法的结果
    std::cout << "=== 结果验证 ===" << std::endl;
    std::cout << "传统方法结果: ";
    final_point_traditional.print();
    std::cout << std::endl;
    std::cout << "齐次坐标方法结果: ";
    final_point_homogeneous.print();
    std::cout << std::endl;
    
    // 计算误差
    float error_x = std::abs(final_point_traditional.x - final_point_homogeneous.x);
    float error_y = std::abs(final_point_traditional.y - final_point_homogeneous.y);
    std::cout << "误差: (" << std::fixed << std::setprecision(6) << error_x << ", " << error_y << ")" << std::endl;
    
    if (error_x < 1e-5 && error_y < 1e-5) {
        std::cout << "✓ 两种方法结果一致！" << std::endl;
    } else {
        std::cout << "✗ 两种方法结果有差异！" << std::endl;
    }
    
    std::cout << std::endl;
    
    // 额外演示：多个测试点
    std::cout << "=== 多个测试点演示 ===" << std::endl;
    Vector2D test_points[] = {
        Vector2D(0, 0),    // 原点
        Vector2D(1, 0),    // x轴单位向量
        Vector2D(0, 1),    // y轴单位向量
        Vector2D(-2, 3),   // 负坐标点
        Vector2D(5, -1)    // 混合坐标点
    };
    
    std::cout << "旋转" << rotation_angle << "°，平移";
    translation.print();
    std::cout << "：" << std::endl;
    std::cout << std::setw(15) << "原点" << std::setw(20) << "变换后点" << std::endl;
    std::cout << std::string(35, '-') << std::endl;
    
    for (int i = 0; i < 5; i++) {
        Vector2D transformed = homogeneous_transform.transform(test_points[i]);
        std::cout << std::setw(15);
        test_points[i].print();
        std::cout << std::setw(20);
        transformed.print();
        std::cout << std::endl;
    }
    
    return 0;
}
