#ifndef IMAGEPROCESSOR_H
#define IMAGEPROCESSOR_H

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <string>
#include <exception>
#include <vector>
#include <algorithm>
#include <iomanip>

// 自定义异常类
class ImageProcessException : public std::exception {
private:
    std::string message;
    
public:
    ImageProcessException(const std::string& msg) : message(msg) {}
    const char* what() const noexcept override {
        return message.c_str();
    }
};

// 图像处理工具类
class ImageProcessor {
private:
    cv::Mat image;
    std::string imagePath;
    bool isLoaded;
    
    // 验证图像是否已加载
    void checkImageLoaded() const;
    
    // 验证文件扩展名
    bool isValidImageFormat(const std::string& path) const;

public:
    // 构造函数和析构函数
    ImageProcessor();
    ImageProcessor(const std::string& path);
    ~ImageProcessor();
    
    // 基础功能
    bool loadImage(const std::string& path);
    cv::Size getImageSize() const;
    int getWidth() const;
    int getHeight() const;
    int getChannels() const;
    cv::Mat getPixelData() const;
    const cv::Mat& getImage() const;
    void printImageInfo() const;
    
    // 预处理功能
    cv::Mat convertToGray() const;
    cv::Mat applyMeanBlur(int kernelSize = 5) const;
    cv::Mat applyGaussianBlur(int kernelSize = 5, double sigmaX = 1.0, double sigmaY = 1.0) const;
    cv::Mat applyHistogramEqualization() const;
    
    // 灯条信息结构体
    struct LightStripInfo {
        cv::RotatedRect rotatedRect;      // 旋转矩形
        cv::Rect boundingRect;            // 外接矩形
        double area;                      // 面积
        double aspectRatio;               // 长宽比
        double angle;                     // 角度
        cv::Point2f center;               // 中心点
        int contourIndex;                 // 轮廓索引
    };
    
    // 灯条检测功能
    cv::Mat detectLightStrips(int brightThreshold = 200, 
                             const cv::Scalar& colorLower = cv::Scalar(0, 0, 200),
                             const cv::Scalar& colorUpper = cv::Scalar(180, 255, 255)) const;
    
    cv::Mat detectLightStripsAdvanced(int minArea = 100, int maxArea = 10000, 
                                     double minAspectRatio = 2.0, double maxAspectRatio = 10.0) const;
    
    // 装甲板检测核心功能
    std::vector<LightStripInfo> extractLightStripFeatures(const cv::Mat& binaryImage,
                                                          int minArea = 50, 
                                                          int maxArea = 20000,
                                                          double minAspectRatio = 1.5, 
                                                          double maxAspectRatio = 15.0,
                                                          double minAngle = -45.0,
                                                          double maxAngle = 45.0) const;
    
    cv::Mat visualizeLightStrips(const std::vector<LightStripInfo>& lightStrips,
                                bool showDetails = true,
                                const cv::Scalar& rectColor = cv::Scalar(0, 255, 0),
                                const cv::Scalar& centerColor = cv::Scalar(0, 0, 255),
                                const cv::Scalar& textColor = cv::Scalar(255, 255, 0)) const;
    
    cv::Mat processArmorPlateDetection(const std::string& outputPrefix = "armor_detection") const;
    
    void generateDetectionReport(const std::vector<LightStripInfo>& lightStrips) const;
    
    // 工具功能
    bool saveImage(const cv::Mat& img, const std::string& filename) const;
    void showImage(const std::string& windowName = "Image") const;
    void showImage(const cv::Mat& img, const std::string& windowName = "Image") const;
};

#endif // IMAGEPROCESSOR_H
