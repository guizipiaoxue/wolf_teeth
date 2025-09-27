# 任务一
----------------------------------------------
## 基础题思路
本题考察矩阵的构造和简单计算，可以使用Eigen库进行构造并快速使用矩阵计算，也能使用数组来构造矩阵
**因为Eigen库过于无脑，本题我使用数组进行构造**

```CPP
class Matrix {
private:
    float** data;  
    int rows;
    int cols;
```

首先进行分配内存，根据输入来申请内存，释放内存，设为私有成员
```CPP
    // 分配内存
    void allocateMemory() {
        if (rows <= 0 || cols <= 0) {
            data = nullptr;
            return;
        }
        data = new float*[rows];
        for (int i = 0; i < rows; i++) {
            data[i] = new float[cols];
            // 初始化为0
            for (int j = 0; j < cols; j++) {
                data[i][j] = 0.0f;
            }
        }
    }

    // 释放内存
    void deallocateMemory() {
        if (data != nullptr) {
            for (int i = 0; i < rows; i++) {
                delete[] data[i];
            }
            delete[] data;
            data = nullptr;
        }
    }
```

使用构造函数进行矩阵的构造，析构函数进行内存的回收

```CPP
    // 构造函数：指定行数和列数
    Matrix(int r, int c) : rows(r), cols(c) {
        if (r <= 0 || c <= 0) {
            std::cerr << "错误：矩阵的行数和列数必须大于0！" << std::endl;
            rows = cols = 0;
            data = nullptr;
            return;
        }
        allocateMemory();
    }

    // 拷贝构造函数
    Matrix(const Matrix& other) : rows(other.rows), cols(other.cols) {
        allocateMemory();
        if (data != nullptr && other.data != nullptr) {
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    data[i][j] = other.data[i][j];
                }
            }
        }
    }

    // 析构函数
    ~Matrix() {
        deallocateMemory();
    }
```

### 赋值运算符和基础操作
为了确保深拷贝和安全的内存管理，实现了赋值运算符：

```CPP
    // 赋值运算符
    Matrix& operator=(const Matrix& other) {
        if (this == &other) {
            return *this; // 自赋值检查
        }
        
        // 释放原有内存
        deallocateMemory();
        
        // 复制新数据
        rows = other.rows;
        cols = other.cols;
        allocateMemory();
        
        if (data != nullptr && other.data != nullptr) {
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    data[i][j] = other.data[i][j];
                }
            }
        }
        return *this;
    }
```

### 矩阵基础功能
提供了完整的矩阵基础操作接口：

```CPP
    // 检查矩阵是否有效
    bool isValid() const {
        return data != nullptr && rows > 0 && cols > 0;
    }

    // 设置指定位置的元素值
    bool setElement(int row, int col, float value) {
        if (!isValid() || row < 0 || row >= rows || col < 0 || col >= cols) {
            std::cerr << "错误：索引越界或矩阵无效！" << std::endl;
            return false;
        }
        data[row][col] = value;
        return true;
    }

    // 获取指定位置的元素值
    float getElement(int row, int col) const {
        if (!isValid() || row < 0 || row >= rows || col < 0 || col >= cols) {
            std::cerr << "错误：索引越界或矩阵无效！" << std::endl;
            return 0.0f;
        }
        return data[row][col];
    }
```

### 矩阵运算实现
实现了矩阵加法和减法运算，并提供了完整的错误检查：

```CPP
    // 矩阵加法
    Matrix operator+(const Matrix& other) const {
        if (!isValid() || !other.isValid()) {
            std::cerr << "错误：无效的矩阵！" << std::endl;
            return Matrix(0, 0);
        }
        
        if (rows != other.rows || cols != other.cols) {
            std::cerr << "错误：矩阵维度不匹配，无法进行加法运算！" << std::endl;
            std::cerr << "矩阵1: " << rows << "x" << cols << std::endl;
            std::cerr << "矩阵2: " << other.rows << "x" << other.cols << std::endl;
            return Matrix(0, 0);
        }
        
        Matrix result(rows, cols);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result.data[i][j] = data[i][j] + other.data[i][j];
            }
        }
        return result;
    }
```

### 输出功能
提供了格式化的矩阵输出功能：

```CPP
    // 以矩阵形状输出内容
    void print() const {
        if (!isValid()) {
            std::cout << "无效矩阵" << std::endl;
            return;
        }
        
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                std::cout << std::fixed << std::setprecision(2) << data[i][j];
                if (j < cols - 1) std::cout << " ";
            }
            std::cout << std::endl;
        }
    }
```

----------------------------------------------

## 二维坐标变换实现

### 传统方法（先旋转后平移）
实现了基于传统数学方法的二维坐标变换：

```CPP
struct Point2D {
    double x, y;
    Point2D(double x = 0, double y = 0) : x(x), y(y) {}
};

// 旋转变换
Point2D rotate(const Point2D& point, double angle) {
    double cos_a = cos(angle);
    double sin_a = sin(angle);
    return Point2D(
        point.x * cos_a - point.y * sin_a,
        point.x * sin_a + point.y * cos_a
    );
}

// 平移变换
Point2D translate(const Point2D& point, const Point2D& translation) {
    return Point2D(point.x + translation.x, point.y + translation.y);
}
```

### 齐次坐标实现
使用齐次坐标系统，通过3×3变换矩阵实现统一的坐标变换：

```CPP
struct HomogeneousPoint {
    double x, y, w;
    HomogeneousPoint(double x = 0, double y = 0, double w = 1) : x(x), y(y), w(w) {}
    
    // 转换为二维坐标
    Point2D to2D() const {
        return Point2D(x / w, y / w);
    }
};

class TransformMatrix {
private:
    double matrix[3][3];
    
public:
    // 构造齐次变换矩阵（包含旋转和平移）
    TransformMatrix(double angle, const Point2D& translation) {
        double cos_a = cos(angle);
        double sin_a = sin(angle);
        
        // 齐次变换矩阵: [R t; 0 1]
        matrix[0][0] = cos_a;  matrix[0][1] = -sin_a; matrix[0][2] = translation.x;
        matrix[1][0] = sin_a;  matrix[1][1] = cos_a;  matrix[1][2] = translation.y;
        matrix[2][0] = 0;      matrix[2][1] = 0;      matrix[2][2] = 1;
    }
    
    // 矩阵乘法实现坐标变换
    HomogeneousPoint transform(const HomogeneousPoint& point) const {
        return HomogeneousPoint(
            matrix[0][0] * point.x + matrix[0][1] * point.y + matrix[0][2] * point.w,
            matrix[1][0] * point.x + matrix[1][1] * point.y + matrix[1][2] * point.w,
            matrix[2][0] * point.x + matrix[2][1] * point.y + matrix[2][2] * point.w
        );
    }
};
```

### 数学原理
**旋转矩阵：**
```
R = [cos θ  -sin θ]
    [sin θ   cos θ]
```

**齐次变换矩阵：**
```
T = [cos θ  -sin θ  tx]
    [sin θ   cos θ  ty]
    [  0       0     1 ]
```

### 测试验证
程序验证了两种方法的一致性，确保变换结果完全相同：

- 测试点：(3, 4)
- 旋转角度：45°
- 平移向量：(2, 1)
- 结果验证：两种方法误差为0，证明实现正确

----------------------------------------------

## 编译和运行

### Matrix类测试
```bash
g++ -std=c++11 Matrix.cpp -o matrix
./matrix
```

### 坐标变换测试
```bash
g++ -std=c++11 Transform2D.cpp -o transform -lm
./transform
```

















