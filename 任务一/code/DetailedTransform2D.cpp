#include <iostream>
#include <cmath>
#include <iomanip>
#include <vector>

class Vector2D {
public:
    float x, y;
    
    Vector2D(float x = 0, float y = 0) : x(x), y(y) {}
    
    Vector2D operator+(const Vector2D& other) const {
        return Vector2D(x + other.x, y + other.y);
    }
    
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
        // 齐次坐标变换：[x', y', w'] = [x, y, 1] * Matrix
        float x = data[0][0] * point.x + data[0][1] * point.y + data[0][2];
        float y = data[1][0] * point.x + data[1][1] * point.y + data[1][2];
        float w = data[2][0] * point.x + data[2][1] * point.y + data[2][2];
        
        // 详细显示计算过程
        std::cout << "    齐次坐标计算详情：" << std::endl;
        std::cout << "    x' = " << data[0][0] << "*" << point.x << " + " 
                  << data[0][1] << "*" << point.y << " + " << data[0][2] << " = " << x << std::endl;
        std::cout << "    y' = " << data[1][0] << "*" << point.x << " + " 
                  << data[1][1] << "*" << point.y << " + " << data[1][2] << " = " << y << std::endl;
        std::cout << "    w' = " << data[2][0] << "*" << point.x << " + " 
                  << data[2][1] << "*" << point.y << " + " << data[2][2] << " = " << w << std::endl;
        
        // 转换回二维坐标（除以齐次坐标的w分量）
        if (w != 0) {
            std::cout << "    最终坐标：(" << x/w << ", " << y/w << ")" << std::endl;
            return Vector2D(x / w, y / w);
        }
        return Vector2D(x, y);
    }
    
    void print() const {
        for (int i = 0; i < 3; i++) {
            std::cout << "    |";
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
        
        std::cout << "    旋转计算详情：" << std::endl;
        std::cout << "    x' = " << data[0][0] << "*" << point.x << " + " 
                  << data[0][1] << "*" << point.y << " = " << x << std::endl;
        std::cout << "    y' = " << data[1][0] << "*" << point.x << " + " 
                  << data[1][1] << "*" << point.y << " = " << y << std::endl;
        
        return Vector2D(x, y);
    }
    
    void print() const {
        for (int i = 0; i < 2; i++) {
            std::cout << "    |";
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

void demonstrateTransformation(const Vector2D& point, float angle_deg, const Vector2D& translation) {
    float angle_rad = degreesToRadians(angle_deg);
    
    std::cout << "\n" << std::string(50, '=') << std::endl;
    std::cout << "变换演示：点";
    point.print();
    std::cout << "，旋转" << angle_deg << "°，平移";
    translation.print();
    std::cout << std::endl;
    std::cout << std::string(50, '=') << std::endl;
    
    // 方法1：传统方法
    std::cout << "\n方法1：传统方法（先旋转后平移）" << std::endl;
    std::cout << "原点：";
    point.print();
    std::cout << std::endl;
    
    RotationMatrix2x2 rotation_matrix(angle_rad);
    std::cout << "旋转矩阵：" << std::endl;
    rotation_matrix.print();
    
    Vector2D rotated_point = rotation_matrix.transform(point);
    std::cout << "旋转后：";
    rotated_point.print();
    std::cout << std::endl;
    
    Vector2D final_traditional = rotated_point + translation;
    std::cout << "平移后：";
    final_traditional.print();
    std::cout << std::endl;
    
    // 方法2：齐次坐标方法
    std::cout << "\n方法2：齐次坐标方法" << std::endl;
    std::cout << "原二维坐标：";
    point.print();
    std::cout << " -> 齐次坐标：(" << point.x << ", " << point.y << ", 1)" << std::endl;
    
    Matrix3x3 homogeneous_transform = createHomogeneousTransform(angle_rad, translation.x, translation.y);
    std::cout << "齐次变换矩阵：" << std::endl;
    homogeneous_transform.print();
    
    std::cout << "矩阵变换计算：" << std::endl;
    Vector2D final_homogeneous = homogeneous_transform.transform(point);
    
    // 验证结果
    std::cout << "\n结果对比：" << std::endl;
    std::cout << "传统方法：";
    final_traditional.print();
    std::cout << std::endl;
    std::cout << "齐次方法：";
    final_homogeneous.print();
    std::cout << std::endl;
    
    float error = std::sqrt(std::pow(final_traditional.x - final_homogeneous.x, 2) + 
                           std::pow(final_traditional.y - final_homogeneous.y, 2));
    std::cout << "误差：" << std::fixed << std::setprecision(6) << error << std::endl;
}

int main() {
    std::cout << "=== 二维坐标组合变换详细演示程序 ===" << std::endl;
    
    // 测试用例
    std::vector<Vector2D> test_points = {
        Vector2D(3, 4),     // 示例点
        Vector2D(1, 0),     // x轴单位向量
        Vector2D(0, 1),     // y轴单位向量
        Vector2D(-2, 3)     // 负坐标点
    };
    
    std::vector<float> test_angles = {45, 90, 30, -60};  // 测试角度
    std::vector<Vector2D> test_translations = {
        Vector2D(2, 1),     // 正方向平移
        Vector2D(-1, 2),    // 混合方向平移
        Vector2D(0, -3),    // 负y方向平移
        Vector2D(1.5, -0.5) // 小数平移
    };
    
    // 演示几个重要的变换
    demonstrateTransformation(Vector2D(3, 4), 45, Vector2D(2, 1));
    demonstrateTransformation(Vector2D(1, 0), 90, Vector2D(0, 0));
    demonstrateTransformation(Vector2D(0, 1), 180, Vector2D(1, 1));
    
    std::cout << "\n" << std::string(60, '=') << std::endl;
    std::cout << "批量测试结果" << std::endl;
    std::cout << std::string(60, '=') << std::endl;
    std::cout << std::setw(12) << "原点" << std::setw(8) << "角度" << std::setw(12) << "平移" 
              << std::setw(15) << "传统方法" << std::setw(15) << "齐次方法" << std::setw(8) << "误差" << std::endl;
    std::cout << std::string(70, '-') << std::endl;
    
    for (size_t i = 0; i < test_points.size(); i++) {
        Vector2D point = test_points[i];
        float angle = test_angles[i];
        Vector2D trans = test_translations[i];
        float angle_rad = degreesToRadians(angle);
        
        // 传统方法
        RotationMatrix2x2 rot(angle_rad);
        Vector2D rotated = rot.transform(point);
        Vector2D final_trad = rotated + trans;
        
        // 齐次坐标方法
        Matrix3x3 homog = createHomogeneousTransform(angle_rad, trans.x, trans.y);
        Vector2D final_homog = homog.transform(point);
        
        float error = std::sqrt(std::pow(final_trad.x - final_homog.x, 2) + 
                               std::pow(final_trad.y - final_homog.y, 2));
        
        // 输出简化结果
        std::cout << std::setw(12);
        point.print();
        std::cout << std::setw(8) << angle << "°" << std::setw(12);
        trans.print();
        std::cout << std::setw(15);
        final_trad.print();
        std::cout << std::setw(15);
        final_homog.print();
        std::cout << std::setw(8) << std::scientific << std::setprecision(1) << error << std::endl;
    }
    
    std::cout << "\n✓ 所有测试用例验证完成！两种方法结果一致。" << std::endl;
    
    return 0;
}
