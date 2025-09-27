#include <iostream>
#include <iomanip>

class Matrix {
private:
    float** data;  
    int rows;
    int cols;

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

public:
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

    // 赋值运算符
    Matrix& operator=(const Matrix& other) {
        if (this != &other) {
            // 释放当前内存
            deallocateMemory();
            
            // 复制新的属性
            rows = other.rows;
            cols = other.cols;
            
            // 重新分配内存并复制数据
            allocateMemory();
            if (data != nullptr && other.data != nullptr) {
                for (int i = 0; i < rows; i++) {
                    for (int j = 0; j < cols; j++) {
                        data[i][j] = other.data[i][j];
                    }
                }
            }
        }
        return *this;
    }

    // 检查矩阵是否有效
    bool isValid() const {
        return rows > 0 && cols > 0 && data != nullptr;
    }

    // 设置指定位置的元素值
    bool setElement(int row, int col, float value) {
        if (!isValid()) {
            std::cerr << "错误：矩阵无效！" << std::endl;
            return false;
        }
        if (row < 0 || row >= rows || col < 0 || col >= cols) {
            std::cerr << "错误：索引超出矩阵范围！行索引应在[0," << rows-1 
                      << "]，列索引应在[0," << cols-1 << "]" << std::endl;
            return false;
        }
        data[row][col] = value;
        return true;
    }

    // 获取指定位置的元素值
    float getElement(int row, int col) const {
        if (!isValid()) {
            std::cerr << "错误：矩阵无效！" << std::endl;
            return 0.0f;
        }
        if (row < 0 || row >= rows || col < 0 || col >= cols) {
            std::cerr << "错误：索引超出矩阵范围！" << std::endl;
            return 0.0f;
        }
        return data[row][col];
    }

    // 获取行数
    int getRows() const { return rows; }

    // 获取列数
    int getCols() const { return cols; }

    // 矩阵加法
    Matrix operator+(const Matrix& other) const {
        if (!isValid() || !other.isValid()) {
            std::cerr << "错误：矩阵无效，无法进行加法运算！" << std::endl;
            return Matrix(0, 0);
        }
        
        if (rows != other.rows || cols != other.cols) {
            std::cerr << "错误：矩阵加法要求两个矩阵的维度相同！" 
                      << "当前矩阵：" << rows << "x" << cols 
                      << "，另一个矩阵：" << other.rows << "x" << other.cols << std::endl;
            return Matrix(0, 0);  // 返回无效矩阵
        }

        Matrix result(rows, cols);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result.data[i][j] = data[i][j] + other.data[i][j];
            }
        }
        return result;
    }

    // 矩阵减法
    Matrix operator-(const Matrix& other) const {
        if (!isValid() || !other.isValid()) {
            std::cerr << "错误：矩阵无效，无法进行减法运算！" << std::endl;
            return Matrix(0, 0);
        }
        
        if (rows != other.rows || cols != other.cols) {
            std::cerr << "错误：矩阵减法要求两个矩阵的维度相同！" 
                      << "当前矩阵：" << rows << "x" << cols 
                      << "，另一个矩阵：" << other.rows << "x" << other.cols << std::endl;
            return Matrix(0, 0);  // 返回无效矩阵
        }

        Matrix result(rows, cols);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                result.data[i][j] = data[i][j] - other.data[i][j];
            }
        }
        return result;
    }

    // 以矩阵形状输出内容
    void print() const {
        if (!isValid()) {
            std::cout << "无效矩阵" << std::endl;
            return;
        }

        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                std::cout << std::setw(8) << std::fixed << std::setprecision(2) 
                          << data[i][j];
                if (j < cols - 1) std::cout << " ";
            }
            std::cout << std::endl;
        }
    }

    // 重载输出运算符
    friend std::ostream& operator<<(std::ostream& os, const Matrix& matrix) {
        matrix.print();
        return os;
    }
};

int main() {
    std::cout << "=== C++ 矩阵类演示程序 ===" << std::endl << std::endl;

    // 创建两个矩阵
    std::cout << "1. 创建两个 3x3 矩阵：" << std::endl;
    Matrix matrix1(3, 3);
    Matrix matrix2(3, 3);

    // 为第一个矩阵赋值
    std::cout << "\n为第一个矩阵赋值：" << std::endl;
    matrix1.setElement(0, 0, 1.5f);
    matrix1.setElement(0, 1, 2.3f);
    matrix1.setElement(0, 2, 3.7f);
    matrix1.setElement(1, 0, 4.1f);
    matrix1.setElement(1, 1, 5.9f);
    matrix1.setElement(1, 2, 6.2f);
    matrix1.setElement(2, 0, 7.8f);
    matrix1.setElement(2, 1, 8.4f);
    matrix1.setElement(2, 2, 9.6f);

    // 为第二个矩阵赋值
    std::cout << "为第二个矩阵赋值：" << std::endl;
    matrix2.setElement(0, 0, 2.1f);
    matrix2.setElement(0, 1, 1.7f);
    matrix2.setElement(0, 2, 3.3f);
    matrix2.setElement(1, 0, 4.5f);
    matrix2.setElement(1, 1, 2.8f);
    matrix2.setElement(1, 2, 6.9f);
    matrix2.setElement(2, 0, 1.2f);
    matrix2.setElement(2, 1, 8.1f);
    matrix2.setElement(2, 2, 5.4f);

    // 输出原矩阵
    std::cout << "\n2. 原矩阵输出：" << std::endl;
    std::cout << "矩阵1：" << std::endl;
    matrix1.print();
    
    std::cout << "\n矩阵2：" << std::endl;
    matrix2.print();

    // 矩阵加法
    std::cout << "\n3. 矩阵加法运算：" << std::endl;
    Matrix sum = matrix1 + matrix2;
    if (sum.isValid()) {
        std::cout << "矩阵1 + 矩阵2 = " << std::endl;
        sum.print();
    }

    // 矩阵减法
    std::cout << "\n4. 矩阵减法运算：" << std::endl;
    Matrix diff = matrix1 - matrix2;
    if (diff.isValid()) {
        std::cout << "矩阵1 - 矩阵2 = " << std::endl;
        diff.print();
    }

    // 测试错误情况
    std::cout << "\n5. 错误处理测试：" << std::endl;
    
    // 测试索引越界
    std::cout << "测试索引越界：" << std::endl;
    matrix1.setElement(5, 5, 100.0f);
    
    // 测试不同维度矩阵运算
    std::cout << "\n测试不同维度矩阵运算：" << std::endl;
    Matrix matrix3(2, 4);
    Matrix invalidSum = matrix1 + matrix3;
    
    // 创建一个2x2矩阵进行演示
    std::cout << "\n6. 创建一个 2x2 矩阵进行演示：" << std::endl;
    Matrix matrix4(2, 2);
    matrix4.setElement(0, 0, 10.5f);
    matrix4.setElement(0, 1, 20.3f);
    matrix4.setElement(1, 0, 30.7f);
    matrix4.setElement(1, 1, 40.1f);
    
    std::cout << "2x2 矩阵：" << std::endl;
    matrix4.print();

    return 0;
}